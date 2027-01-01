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

from m1_rl_compressed_teacher import (
    DEFAULT_ALPHA,
    DEFAULT_BC_MODEL,
    DEFAULT_MODELS_DIR,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_REGION_PATH,
    DEFAULT_RL_MODEL,
    run_single_episode,
)
from stage2_gate0_bc_ppo import custom_ppo_objects
from stage4_vla_common import JPEG_QUALITY, VLA4_ACT_DIM, VLA4_STATE_DIM

M1_BUCKET_APPROACH = 0
M1_BUCKET_CONTACT_CLOSE = 1
M1_BUCKET_EXTRACT = 2
M1_BUCKET_BIFURCATION = 3
M1_BUCKET_CARRY_TRANSPORT = 4
M1_BUCKET_PLACE_RELEASE = 5

M1_BUCKET_NAMES = {
    0: "approach",
    1: "contact_close",
    2: "extract",
    3: "bifurcation",
    4: "carry_transport",
    5: "place_release",
}


def phases_to_m1_buckets(phases: list[str], goal_id: str) -> tuple[np.ndarray, np.ndarray]:
    n = len(phases)
    buckets = np.zeros(n, dtype=np.uint8)
    contact = np.zeros(n, dtype=np.bool_)
    carry_seen = 0
    for i, p in enumerate(phases):
        if p == "rl_approach":
            buckets[i] = M1_BUCKET_APPROACH
            contact[i] = False
        elif p == "rl_contact_close":
            buckets[i] = M1_BUCKET_CONTACT_CLOSE
            contact[i] = True
        elif p == "rl_extract":
            buckets[i] = M1_BUCKET_EXTRACT
            contact[i] = True
        elif p in ("retrieve_hold_dwell", "slow_hold_retract"):
            buckets[i] = M1_BUCKET_BIFURCATION
            contact[i] = True
        elif p == "carry_retract":
            carry_seen += 1
            buckets[i] = M1_BUCKET_BIFURCATION if (goal_id == "place_counter" and carry_seen <= 25) else M1_BUCKET_CARRY_TRANSPORT
            contact[i] = True
        elif p in ("turn_and_lift", "drive_and_lift", "extend_align"):
            buckets[i] = M1_BUCKET_CARRY_TRANSPORT
            contact[i] = True
        elif p == "lower_touch":
            buckets[i] = M1_BUCKET_PLACE_RELEASE
            contact[i] = True
        elif p in ("release", "withdraw_dwell"):
            buckets[i] = M1_BUCKET_PLACE_RELEASE
            contact[i] = False
        else:
            raise ValueError(f"Unknown M1 phase: {p!r}")
    return buckets, contact


def _sample_shelf_case(region: dict, shelf: str, seed: int) -> dict:
    rng = np.random.default_rng(int(seed))
    lo, hi = region["diameter_mm"]
    diameter = int(rng.integers(lo, hi + 1))
    r = region["shelves"][shelf]
    pts = np.asarray([p["xy"] for p in r["points"]], dtype=np.float64)
    ok = np.asarray([p["accepted"] for p in r["points"]], dtype=bool)
    for _ in range(10000):
        xy = np.array([rng.uniform(*r["x"]), rng.uniform(*r["y"])], dtype=np.float64)
        if ok[int(np.argmin(np.linalg.norm(pts - xy, axis=1)))]:
            break
    else:
        valid = pts[ok]
        xy = valid[int(rng.integers(len(valid)))].copy()
    return {
        "id": f"m1_{shelf}_{diameter}mm_s{seed}",
        "seed": int(seed),
        "shelf": str(shelf),
        "diameter_mm": int(diameter),
        "bottle_xy": [round(float(xy[0]), 5), round(float(xy[1]), 5)],
    }


def _passes_gate(rec: dict, goal_id: str, max_peak_force: float, max_over8_s: float = 0.02) -> bool:
    if rec["dropped"] or rec["fixture_impulse_Ns"] > 0.0:
        return False
    if rec["force_over8_s"] > max_over8_s or rec["peak_force_N"] > max_peak_force:
        return False
    if goal_id == "place_counter":
        if rec.get("peak_force_transport_N", 0.0) > 7.5:
            return False
        return bool(rec["full_task_success"] and rec["retrieved"])
    return bool(rec["retrieved"])


def _save_physics_episode(
    ep_dir: Path,
    meta: dict,
    states: np.ndarray,
    actions: np.ndarray,
    contact: np.ndarray,
    buckets: np.ndarray,
    qpos: np.ndarray,
) -> None:
    ep_dir.mkdir(parents=True, exist_ok=True)
    n = len(states)
    assert states.shape == (n, VLA4_STATE_DIM) and np.isfinite(states).all()
    assert actions.shape == (n, VLA4_ACT_DIM) and np.isfinite(actions).all()
    assert qpos.shape[0] == n and np.isfinite(qpos).all()
    np.savez_compressed(
        ep_dir / "traj.npz",
        state=states.astype(np.float32),
        action=actions.astype(np.float32),
        contact=contact.astype(np.bool_),
        phase_bucket=buckets.astype(np.uint8),
        qpos=qpos.astype(np.float64),
    )
    meta_out = dict(
        meta,
        schema="stage4_vla_episode_v1",
        frames=int(n),
        state_dim=VLA4_STATE_DIM,
        action_dim=VLA4_ACT_DIM,
        jpeg_quality=JPEG_QUALITY,
        rendered=False,
    )
    (ep_dir / "meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")


def _shelf_worker(worker_args):
    (
        worker_id,
        shelf,
        slot_indices,
        seed_base,
        max_peak_force,
        out_dir_str,
        project_root_str,
        models_dir_str,
        region_path_str,
        bc_model_str,
        rl_model_str,
    ) = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    th.set_num_threads(1)

    out_dir = Path(out_dir_str)
    project_root = Path(project_root_str)
    models_dir = Path(models_dir_str)
    region = json.loads(Path(region_path_str).read_text())

    bc_model = PPO.load(bc_model_str, device="cpu", custom_objects=custom_ppo_objects())
    bc_model.policy.set_training_mode(False)
    rl_model = PPO.load(rl_model_str, device="cpu", custom_objects=custom_ppo_objects())
    rl_model.policy.set_training_mode(False)

    results = []

    for slot in slot_indices:
        pair_id = f"m1_{shelf}_{slot:03d}"
        dir_place = out_dir / f"{pair_id}_place"
        dir_hold = out_dir / f"{pair_id}_hold"
        if (dir_place / "meta.json").exists() and (dir_hold / "meta.json").exists():
            mp_m = json.loads((dir_place / "meta.json").read_text())
            mh_m = json.loads((dir_hold / "meta.json").read_text())
            if mp_m.get("accepted") and mh_m.get("accepted"):
                results.append({
                    "pair_id": pair_id, "shelf": shelf, "accepted": True, "skipped": True,
                    "place_frames": mp_m["frames"], "hold_frames": mh_m["frames"],
                    "place_peak_F": mp_m.get("peak_force_N", 0.0), "hold_peak_F": mh_m.get("peak_force_N", 0.0),
                    "marker_off_cm": mp_m.get("marker_offset_cm", 0.0),
                })
                continue

        paired_ok = False
        attempts = 0
        seed_cursor = int(seed_base) + int(worker_id) * 10000 + int(slot) * 40
        for _ in range(30):
            seed_cursor += 1
            attempts += 1
            case = _sample_shelf_case(region, shelf, seed_cursor)
            rng_ext = np.random.default_rng(seed_cursor + 4242)
            pext = float(rng_ext.uniform(0.24, 0.34))

            try:
                rec_p = run_single_episode(
                    case, "place_counter", bc_model, rl_model, project_root, models_dir,
                    alpha=DEFAULT_ALPHA, placement_ext=pext, max_seconds=95.0, record_visual=False,
                )
            except Exception:
                continue
            if not _passes_gate(rec_p, "place_counter", max_peak_force):
                continue

            try:
                rec_h = run_single_episode(
                    case, "retrieve_hold", bc_model, rl_model, project_root, models_dir,
                    alpha=DEFAULT_ALPHA, placement_ext=pext, max_seconds=65.0, record_visual=False,
                )
            except Exception:
                continue
            if not _passes_gate(rec_h, "retrieve_hold", max_peak_force):
                continue

            st_p, ac_p, ph_p, qp_p, _ = rec_p.pop("_data")
            b_p, c_p = phases_to_m1_buckets(ph_p, "place_counter")
            meta_p = {
                "id": f"{pair_id}_place",
                "pair_id": pair_id,
                "source": "m1_rl_compressed",
                "goal_id": "place_counter",
                "accepted": True,
                "case": case,
                "placement_ext": rec_p["placement_ext"],
                "peak_force_N": rec_p["peak_force_N"],
                "peak_force_transport_N": rec_p["peak_force_transport_N"],
                "force_over8_s": rec_p["force_over8_s"],
                "fixture_impulse_Ns": rec_p["fixture_impulse_Ns"],
                "marker_offset_cm": rec_p["marker_offset_cm"],
                "ret_step": rec_p["ret_step"],
                "slow_hold_steps": rec_p["slow_hold_steps"],
                "phase_counts": rec_p["phase_counts"],
            }
            _save_physics_episode(dir_place, meta_p, st_p, ac_p, c_p, b_p, qp_p)

            st_h, ac_h, ph_h, qp_h, _ = rec_h.pop("_data")
            b_h, c_h = phases_to_m1_buckets(ph_h, "retrieve_hold")
            meta_h = {
                "id": f"{pair_id}_hold",
                "pair_id": pair_id,
                "source": "m1_rl_compressed",
                "goal_id": "retrieve_hold",
                "accepted": True,
                "case": case,
                "placement_ext": rec_h["placement_ext"],
                "peak_force_N": rec_h["peak_force_N"],
                "force_over8_s": rec_h["force_over8_s"],
                "fixture_impulse_Ns": rec_h["fixture_impulse_Ns"],
                "ret_step": rec_h["ret_step"],
                "phase_counts": rec_h["phase_counts"],
            }
            _save_physics_episode(dir_hold, meta_h, st_h, ac_h, c_h, b_h, qp_h)

            paired_ok = True
            row = {
                "pair_id": pair_id,
                "shelf": shelf,
                "diameter_mm": case["diameter_mm"],
                "seed": case["seed"],
                "accepted": True,
                "attempts": attempts,
                "place_frames": len(st_p),
                "hold_frames": len(st_h),
                "place_peak_F": rec_p["peak_force_N"],
                "hold_peak_F": rec_h["peak_force_N"],
                "marker_off_cm": rec_p["marker_offset_cm"],
            }
            results.append(row)
            print(json.dumps(row), flush=True)
            break

        if not paired_ok:
            row = {"pair_id": pair_id, "shelf": shelf, "accepted": False, "attempts": attempts}
            results.append(row)
            print(json.dumps(row), flush=True)

    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pairs-per-shelf", type=int, default=40, help="40/shelf = 120 pairs = 240 total episodes")
    p.add_argument("--n-workers", type=int, default=9, help="Total parallel CPU workers (multiple of 3)")
    p.add_argument("--seed-base", type=int, default=61000, help="Disjoint from Stage3(70k), dev(90k), unseen(95k)")
    p.add_argument("--max-peak-force", type=float, default=9.5)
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
    workers_per_shelf = max(1, args.n_workers // 3)
    tasks = []
    wid = 0
    for sh in shelves:
        all_slots = list(range(args.pairs_per_shelf))
        for k in range(workers_per_shelf):
            sub_slots = all_slots[k::workers_per_shelf]
            if not sub_slots:
                continue
            tasks.append((
                wid,
                sh,
                sub_slots,
                args.seed_base,
                float(args.max_peak_force),
                str(out_dir),
                str(args.project_root),
                str(args.models_dir),
                str(args.region),
                str(args.bc_model),
                str(args.rl_model),
            ))
            wid += 1

    print(f"Launching {len(tasks)} parallel physics workers for {args.pairs_per_shelf} pairs/shelf ({args.pairs_per_shelf*6} total eps) -> {out_dir}", flush=True)
    all_rows = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for res in ex.map(_shelf_worker, tasks):
            all_rows.extend(res)

    ok_rows = [r for r in all_rows if r.get("accepted")]
    summary = {
        "schema": "m1_paired_dataset_v1",
        "pairs_requested": args.pairs_per_shelf * 3,
        "pairs_accepted": len(ok_rows),
        "episodes_accepted": len(ok_rows) * 2,
        "per_shelf_pairs": dict(Counter(r["shelf"] for r in ok_rows)),
        "total_place_frames": int(sum(r.get("place_frames", 0) for r in ok_rows)),
        "total_hold_frames": int(sum(r.get("hold_frames", 0) for r in ok_rows)),
        "total_frames": int(sum(r.get("place_frames", 0) + r.get("hold_frames", 0) for r in ok_rows)),
        "max_peak_force_N": max([max(r.get("place_peak_F", 0.0), r.get("hold_peak_F", 0.0)) for r in ok_rows] or [0.0]),
        "max_marker_off_cm": max([r.get("marker_off_cm", 0.0) for r in ok_rows if r.get("marker_off_cm") is not None] or [0.0]),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "pairs": all_rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("COLLECTION SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "pairs"}), flush=True)


if __name__ == "__main__":
    main()
