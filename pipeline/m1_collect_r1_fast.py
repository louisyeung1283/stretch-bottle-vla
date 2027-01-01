#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch as th
from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from m1_collect_data import (
    _passes_gate,
    _sample_shelf_case,
    _save_physics_episode,
    phases_to_m1_buckets,
)
from m1_rl_compressed_teacher import (
    CompressedRLChainedTeacher,
    DEFAULT_ALPHA,
    DEFAULT_BC_MODEL,
    DEFAULT_MODELS_DIR,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_REGION_PATH,
    DEFAULT_RL_MODEL,
    TABLE_TOP_Z,
    _gentle_grip_keeper,
    _setup_sim_imports,
    run_single_episode,
)
from stage2_gate0_bc_ppo import custom_ppo_objects
from stage4_vla_common import vla4_proprio_state


def _run_perturbed_recovery(
    mode: str,
    case: dict,
    bc_model: PPO,
    rl_model: PPO,
    project_root: Path,
    models_dir: Path,
    rng: np.random.Generator,
) -> dict | None:
    _setup_sim_imports(project_root)
    import evaluate_household as eh

    pext = float(rng.uniform(0.24, 0.34))
    env = eh.make_env(case, models_dir, 115.0)
    try:
        eh.reset(env, case)
        robot = env.robot
        teacher = CompressedRLChainedTeacher(
            bc_model=bc_model, rl_model=rl_model, alpha=DEFAULT_ALPHA,
            placement_ext=pext, goal_id="place_counter",
        )

        done = False
        info = {}
        steps = 0
        while not done and not env.retrieved and steps < 1050:
            a6, _, _ = teacher.act(env, case["shelf"], int(case["diameter_mm"]))
            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0, 0, 0, a6[5]], dtype=np.float32)
            _, _, term, trunc, info = env.step(a9)
            steps += 1
            done = bool(term or trunc)
        if done or not env.retrieved or env.mon.dropped:
            return None
        if float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0)) > 0.0:
            return None

        if mode == "slip_catch_turn":
            target_f = float(rng.uniform(3.0, 4.1))
            for _ in range(35):
                fmin = float(np.min(env.mon.grip_forces))
                if fmin <= target_f:
                    break
                a9 = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0.05], dtype=np.float32)
                _, _, term, trunc, info = env.step(a9)
                if term or trunc or env.mon.dropped:
                    return None
        elif mode == "fridge_stall_escape":
            linger_n = int(rng.integers(25, 55))
            arm_drift = float(rng.uniform(-0.04, 0.04))
            for k in range(linger_n):
                g_keep = _gentle_grip_keeper(env.mon, target_lo=4.2, target_hi=6.0)
                a_arm = float(np.clip(arm_drift, -0.10, 0.10)) if k < 12 else 0.0
                a9 = np.array([0, 0, 0, 0, a_arm, 0, 0, 0, g_keep], dtype=np.float32)
                _, _, term, trunc, info = env.step(a9)
                if term or trunc or env.mon.dropped:
                    return None
        elif mode == "low_lift_counter":
            target_bx = float(rng.uniform(0.35, 0.68))
            yaw_jitter = float(rng.uniform(-0.22, 0.22))
            for _ in range(280):
                a6, ph, _ = teacher.act(env, case["shelf"], int(case["diameter_mm"]))
                bp = robot.base_pose()
                if bp[2] > -0.35 and bp[0] >= target_bx:
                    break
                if bp[2] > -0.45 and robot.actual_joints()[0] > 0.67 and bp[0] < 0.68:
                    a6[3] = -0.30
                if bp[2] > -0.35:
                    a6[2] = float(np.clip(a6[2] + 0.15 * yaw_jitter, -0.4, 0.4))
                a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0, 0, 0, a6[5]], dtype=np.float32)
                _, _, term, trunc, info = env.step(a9)
                if term or trunc or env.mon.dropped:
                    return None
            if float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0)) > 0.0:
                return None

        if env.mon.dropped or not env.mon.held:
            return None

        start_phase = teacher.sync_from_live_state(env)
        fix_start = float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0))
        over8_start = float(env.mon.force_over8_seconds)
        states, actions, phases, qposes = [], [], [], []
        peak_rec_F = 0.0

        while not done and len(actions) < 1100:
            s10 = vla4_proprio_state(robot)
            qposes.append(robot.data.qpos.copy().astype(np.float64))
            a6, ph, ov = teacher.act(env, case["shelf"], int(case["diameter_mm"]))
            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0, 0, 0, a6[5]], dtype=np.float32)
            states.append(s10)
            actions.append(a6.astype(np.float32))
            phases.append(ph)
            _, _, term, trunc, info = env.step(a9)
            peak_rec_F = max(peak_rec_F, float(np.max(env.mon.grip_forces)))
            done = bool(term or trunc or ov)

        fix_delta = float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0)) - fix_start
        over8_delta = float(env.mon.force_over8_seconds) - over8_start
        if not info.get("full_task_success") or env.mon.dropped or fix_delta > 0.0 or peak_rec_F > 7.8 or over8_delta > 0.005:
            return None

        bkt, cnt = phases_to_m1_buckets(phases, "place_counter")
        if mode == "fridge_stall_escape":
            bkt[:min(25, len(bkt))] = 3

        p_last = env.placement.last_result or {}
        off_cm = round(float(p_last.get("marker_center_offset_m", 0.0)) * 100.0, 2)
        return {
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "contact": cnt,
            "buckets": bkt,
            "qpos": np.asarray(qposes, dtype=np.float64),
            "meta": {
                "source": f"m1_r1_{mode}",
                "goal_id": "place_counter",
                "accepted": True,
                "case": case,
                "mode": mode,
                "start_phase": start_phase,
                "placement_ext": round(pext, 3),
                "peak_force_recovery_N": round(peak_rec_F, 3),
                "marker_offset_cm": off_cm,
                "phase_counts": dict(Counter(phases)),
            },
        }
    finally:
        env.close()


def _worker(worker_args):
    wid, specs, out_dir_str, proj_str, mod_str, reg_str, bc_str, rl_str = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    th.set_num_threads(1)
    out_dir = Path(out_dir_str)
    region = json.loads(Path(reg_str).read_text())
    bc_model = PPO.load(bc_str, device="cpu", custom_objects=custom_ppo_objects())
    bc_model.policy.set_training_mode(False)
    rl_model = PPO.load(rl_str, device="cpu", custom_objects=custom_ppo_objects())
    rl_model.policy.set_training_mode(False)

    rows = []
    for mode, shelf, slot, seed_base in specs:
        ep_id = f"r1_{mode}_{shelf}_{slot:03d}_place"
        dst = out_dir / ep_id
        if (dst / "meta.json").exists() and json.loads((dst / "meta.json").read_text()).get("accepted"):
            m = json.loads((dst / "meta.json").read_text())
            rows.append({"id": ep_id, "mode": mode, "shelf": shelf, "accepted": True, "skipped": True, "frames": m["frames"]})
            continue

        seed_cursor = int(seed_base) + int(wid) * 5000 + int(slot) * 40
        saved = False
        for attempt in range(1, 25):
            seed_cursor += 1
            case = _sample_shelf_case(region, shelf, seed_cursor)
            rng = np.random.default_rng(seed_cursor + 4242)
            try:
                if mode == "high_margin":
                    pext = float(rng.uniform(0.24, 0.34))
                    rec = run_single_episode(
                        case, "place_counter", bc_model, rl_model, Path(proj_str), Path(mod_str),
                        alpha=DEFAULT_ALPHA, placement_ext=pext, max_seconds=105.0, record_visual=False,
                    )
                    if not _passes_gate(rec, "place_counter", max_peak_force=9.5, max_over8_s=0.02):
                        continue
                    st, ac, ph, qp, _ = rec.pop("_data")
                    bkt, cnt = phases_to_m1_buckets(ph, "place_counter")
                    meta = {
                        "id": ep_id,
                        "pair_id": ep_id,
                        "source": "m1_r1_high_margin",
                        "goal_id": "place_counter",
                        "accepted": True,
                        "case": case,
                        "mode": mode,
                        "placement_ext": rec["placement_ext"],
                        "peak_force_N": rec["peak_force_N"],
                        "peak_force_transport_N": rec["peak_force_transport_N"],
                        "force_over8_s": rec["force_over8_s"],
                        "fixture_impulse_Ns": rec["fixture_impulse_Ns"],
                        "marker_offset_cm": rec["marker_offset_cm"],
                        "phase_counts": rec["phase_counts"],
                    }
                    _save_physics_episode(dst, meta, st, ac, cnt, bkt, qp)
                    row = {
                        "id": ep_id, "mode": mode, "shelf": shelf, "d": case["diameter_mm"],
                        "accepted": True, "att": attempt, "frames": len(st),
                        "F": rec["peak_force_N"], "transF": rec["peak_force_transport_N"], "off": rec["marker_offset_cm"],
                    }
                else:
                    res = _run_perturbed_recovery(mode, case, bc_model, rl_model, Path(proj_str), Path(mod_str), rng)
                    if res is None:
                        continue
                    meta = dict(res["meta"], id=ep_id, pair_id=ep_id)
                    _save_physics_episode(dst, meta, res["states"], res["actions"], res["contact"], res["buckets"], res["qpos"])
                    row = {
                        "id": ep_id, "mode": mode, "shelf": shelf, "d": case["diameter_mm"],
                        "accepted": True, "att": attempt, "frames": len(res["states"]),
                        "recF": meta["peak_force_recovery_N"], "off": meta["marker_offset_cm"],
                    }
                rows.append(row)
                print(json.dumps(row), flush=True)
                saved = True
                break
            except Exception:
                continue
        if not saved:
            rows.append({"id": ep_id, "mode": mode, "shelf": shelf, "accepted": False})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-high-margin", type=int, default=45)
    p.add_argument("--n-per-recovery", type=int, default=15, help="Per recovery mode (x3 modes = 45)")
    p.add_argument("--n-workers", type=int, default=9)
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--region", type=Path, default=DEFAULT_REGION_PATH)
    p.add_argument("--bc-model", type=Path, default=DEFAULT_BC_MODEL)
    p.add_argument("--rl-model", type=Path, default=DEFAULT_RL_MODEL)
    args = p.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    shelves = ("lower", "middle", "upper")
    all_specs = []
    for sh in shelves:
        for slot in range(args.n_high_margin // 3):
            all_specs.append(("high_margin", sh, slot, 83000))
    for mi, mode in enumerate(("slip_catch_turn", "low_lift_counter", "fridge_stall_escape")):
        for sh in shelves:
            for slot in range(args.n_per_recovery // 3):
                all_specs.append((mode, sh, slot, 84000 + mi * 2000))

    n_w = max(1, min(args.n_workers, len(all_specs)))
    chunks = [all_specs[i::n_w] for i in range(n_w)]
    tasks = [
        (i, ch, str(out_dir), str(args.project_root), str(args.models_dir),
         str(args.region), str(args.bc_model), str(args.rl_model))
        for i, ch in enumerate(chunks) if ch
    ]
    print(f"Launching {len(tasks)} CPU workers for {len(all_specs)} R1 surgical episodes -> {out_dir}", flush=True)
    rows = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for r in ex.map(_worker, tasks):
            rows.extend(r)

    ok = [r for r in rows if r.get("accepted")]
    summary = {
        "schema": "m1_r1_fast_surgical_v1",
        "requested": len(all_specs),
        "accepted": len(ok),
        "by_mode": dict(Counter(r["mode"] for r in ok)),
        "by_shelf": dict(Counter(r["shelf"] for r in ok)),
        "total_frames": int(sum(r.get("frames", 0) for r in ok)),
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("M1-R1 FAST SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
