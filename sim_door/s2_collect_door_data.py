#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO / "pipeline"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from door_env import HingedFridgeEnv
from door_teacher import CloseFridgeTeacher, OpenFridgeTeacher
from hinged_fridge import DEFAULT_PROJECT
from m1_collect_data import _sample_shelf_case
from s2_handoff import OnboardDoorCloseDetector, OnboardDoorOpenDetector
from stage4_vla_common import JPEG_QUALITY, VLA4_ACT_DIM, VLA4_STATE_DIM

DEFAULT_REGION = DEFAULT_PROJECT / "full_task_demos_v1/outputs/spread_v1/region.json"

DOOR_BUCKET_OPEN_APPROACH = 0
DOOR_BUCKET_OPEN_PULL_PARK = 1
DOOR_BUCKET_CLOSE_STAGE = 2
DOOR_BUCKET_CLOSE_PUSH_PARK = 3


def phases_to_door_buckets(phases: list[str], goal_id: str) -> tuple[np.ndarray, np.ndarray]:
    n = len(phases)
    bkt = np.zeros(n, dtype=np.uint8)
    cnt = np.zeros(n, dtype=np.bool_)
    for i, ph in enumerate(phases):
        if goal_id == "open_fridge":
            if ph in ("open_pre_align", "open_reach_handle", "open_grasp_handle"):
                bkt[i] = DOOR_BUCKET_OPEN_APPROACH
                cnt[i] = ph == "open_grasp_handle"
            else:
                bkt[i] = DOOR_BUCKET_OPEN_PULL_PARK
                cnt[i] = ph == "open_pull_arc"
        else:
            if ph == "close_stage_outside":
                bkt[i] = DOOR_BUCKET_CLOSE_STAGE
                cnt[i] = False
            else:
                bkt[i] = DOOR_BUCKET_CLOSE_PUSH_PARK
                cnt[i] = ph == "close_push_arc"
    return bkt, cnt


def _collect_one(goal: str, shelf: str, slot: int, seed: int, region: dict, project_root: Path) -> dict | None:
    rng = np.random.default_rng(seed)
    case = _sample_shelf_case(region, shelf, seed)
    diam = int(case["diameter_mm"])
    env = HingedFridgeEnv(project_root=project_root, shelf=shelf, diameter_mm=diam, goal=goal, max_seconds=42.0)
    try:
        if goal == "open_fridge":
            bpose = np.array([
                float(rng.uniform(-0.10, 0.30)),
                float(rng.uniform(-0.46, -0.08)),
                float(rng.uniform(-1.72, -1.40)),
            ])
            jnts = np.array([
                float(rng.uniform(0.55, 0.85)),
                float(rng.uniform(0.01, 0.08)),
                0.0, 0.0, 0.0,
                float(rng.uniform(0.28, 0.40)),
            ])
            ang0 = float(rng.uniform(0.0, 2.0))
            teacher = OpenFridgeTeacher()
            detector = OnboardDoorOpenDetector(steady_steps=22)
            start_mode = "front_fridge"
        else:
            if slot % 2 == 0:
                start_mode = "post_counter"
                bpose = np.array([
                    float(rng.uniform(0.56, 0.88)),
                    float(rng.uniform(-0.14, 0.14)),
                    float(rng.uniform(-0.32, 0.32)),
                ])
                jnts = np.array([
                    float(rng.uniform(0.58, 0.84)),
                    float(rng.uniform(0.05, 0.22)),
                    0.0, 0.0, 0.0,
                    float(rng.uniform(0.32, 0.40)),
                ])
            else:
                start_mode = "front_fridge"
                bpose = np.array([
                    float(rng.uniform(-0.14, 0.32)),
                    float(rng.uniform(-0.46, -0.08)),
                    float(rng.uniform(-1.76, -1.35)),
                ])
                jnts = np.array([
                    float(rng.uniform(0.55, 0.88)),
                    float(rng.uniform(0.01, 0.08)),
                    0.0, 0.0, 0.0,
                    float(rng.uniform(0.26, 0.40)),
                ])
            ang0 = float(rng.uniform(84.0, 92.0))
            teacher = CloseFridgeTeacher()
            detector = OnboardDoorCloseDetector(steady_steps=22)

        s10 = env.reset(bottle_xy=tuple(case["bottle_xy"]), base_pose=bpose, joints=jnts, door_angle_deg=ang0)
        states, actions, phases, qposes = [], [], [], []
        info = {}
        onboard_done = False

        for _ in range(720):
            qposes.append(env.robot.data.qpos.copy().astype(np.float64))
            a6, ph = teacher.act(env)
            states.append(s10.astype(np.float32))
            actions.append(a6.astype(np.float32))
            phases.append(ph)
            s10, _, info = env.step(a6)
            if detector.update(s10):
                onboard_done = True
            parked_steps = int(getattr(teacher, "park_hold_steps", 0))
            if info["success"] and parked_steps >= 24 and onboard_done:
                break

        if not info.get("success") or not onboard_done or int(getattr(teacher, "park_hold_steps", 0)) < 24:
            return None
        if goal == "open_fridge":
            if info.get("door_angle_deg", 0.0) < 85.0 or info.get("bottle_tilt_deg", 99.0) > 5.0:
                return None
        else:
            if info.get("door_angle_deg", 99.0) > 4.0:
                return None

        bkt, cnt = phases_to_door_buckets(phases, goal)
        return {
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "contact": cnt,
            "buckets": bkt,
            "qpos": np.asarray(qposes, dtype=np.float64),
            "meta": {
                "goal_id": goal,
                "start_mode": start_mode,
                "accepted": True,
                "case": case,
                "start_door_deg": round(ang0, 2),
                "end_door_deg": info["door_angle_deg"],
                "bottle_tilt_deg": info["bottle_tilt_deg"],
                "max_door_force_N": info["max_door_force_N"],
                "onboard_detector_ok": onboard_done,
                "phase_counts": dict(Counter(phases)),
            },
        }
    finally:
        env.close()


def _worker(args_tuple):
    wid, specs, out_dir_str, reg_str, proj_str = args_tuple
    os.environ["MUJOCO_GL"] = "egl"
    out_dir = Path(out_dir_str)
    region = json.loads(Path(reg_str).read_text())
    proj = Path(proj_str)
    rows = []
    for goal, shelf, slot, seed_base in specs:
        ep_id = f"door_{goal}_{shelf}_{slot:03d}"
        dst = out_dir / ep_id
        if (dst / "meta.json").exists() and json.loads((dst / "meta.json").read_text()).get("accepted"):
            m = json.loads((dst / "meta.json").read_text())
            rows.append({"id": ep_id, "goal_id": goal, "shelf": shelf, "accepted": True, "skipped": True, "frames": m["frames"]})
            continue
        seed_cur = int(seed_base) + int(wid) * 5000 + int(slot) * 37
        saved = False
        for _ in range(12):
            seed_cur += 1
            res = _collect_one(goal, shelf, slot, seed_cur, region, proj)
            if res is None:
                continue
            dst.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dst / "traj.npz",
                state=res["states"],
                action=res["actions"],
                contact=res["contact"],
                phase_bucket=res["buckets"],
                qpos=res["qpos"],
            )
            meta = res["meta"]
            meta.update({
                "id": ep_id,
                "pair_id": ep_id,
                "source": f"s2_door_{goal}",
                "schema": "stage4_vla_episode_v1",
                "frames": int(len(res["states"])),
                "state_dim": VLA4_STATE_DIM,
                "action_dim": VLA4_ACT_DIM,
                "jpeg_quality": JPEG_QUALITY,
                "rendered": False,
            })
            (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            rows.append({
                "id": ep_id, "goal_id": goal, "shelf": shelf, "accepted": True,
                "frames": meta["frames"], "end_deg": meta["end_door_deg"], "start_mode": meta["start_mode"],
            })
            saved = True
            break
        if not saved:
            rows.append({"id": ep_id, "goal_id": goal, "shelf": shelf, "accepted": False})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/system2/data_door"))
    p.add_argument("--per-goal-shelf", type=int, default=40, help="40 -> 120 open + 120 close = 240 total")
    p.add_argument("--n-workers", type=int, default=9)
    p.add_argument("--seed-base", type=int, default=550000)
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--region", type=Path, default=DEFAULT_REGION)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for goal in ("open_fridge", "close_fridge"):
        for sh in ("lower", "middle", "upper"):
            for slot in range(args.per_goal_shelf):
                specs.append((goal, sh, slot, args.seed_base + (0 if goal == "open_fridge" else 100000)))

    t0 = time.time()
    n_w = max(1, min(args.n_workers, len(specs)))
    buckets = [specs[i::n_w] for i in range(n_w)]
    w_args = [(i, b, str(args.output_dir), str(args.region), str(args.project_root)) for i, b in enumerate(buckets) if b]

    all_rows = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(w_args), mp_context=ctx) as ex:
        futs = [ex.submit(_worker, wa) for wa in w_args]
        for f in concurrent.futures.as_completed(futs):
            part = f.result()
            all_rows.extend(part)
            ok_so_far = sum(1 for r in all_rows if r["accepted"])
            print(f"[door] progress {len(all_rows)}/{len(specs)} (accepted={ok_so_far}, elapsed={time.time()-t0:.1f}s)", flush=True)

    acc = [r for r in all_rows if r["accepted"]]
    summary = {
        "requested": len(specs),
        "accepted": len(acc),
        "open_fridge": sum(1 for r in acc if r["goal_id"] == "open_fridge"),
        "close_fridge": sum(1 for r in acc if r["goal_id"] == "close_fridge"),
        "total_frames": sum(int(r.get("frames", 0)) for r in acc),
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    print("DOOR COLLECTION SUMMARY:", json.dumps(summary, indent=2), flush=True)
    (args.output_dir / "collection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert summary["accepted"] == len(specs), f"Expected {len(specs)}, got {summary['accepted']}"


if __name__ == "__main__":
    main()
