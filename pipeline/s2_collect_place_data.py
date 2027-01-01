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

from m1_collect_data import _sample_shelf_case
from m1_rl_compressed_teacher import (
    CompressedRLChainedTeacher,
    DEFAULT_ALPHA,
    DEFAULT_BC_MODEL,
    DEFAULT_MODELS_DIR,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_REGION_PATH,
    DEFAULT_RL_MODEL,
    _gentle_grip_keeper,
    _setup_sim_imports,
)
from stage2_gate0_bc_ppo import custom_ppo_objects
from stage4_vla_common import JPEG_QUALITY, VLA4_ACT_DIM, VLA4_STATE_DIM, vla4_proprio_state

S2_BUCKET_CARRY_TURN = 0
S2_BUCKET_DRIVE_LIFT = 1
S2_BUCKET_ALIGN_LOWER = 2
S2_BUCKET_RELEASE_WITHDRAW = 3


def phases_to_s2_place_buckets(phases: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n = len(phases)
    bkt = np.full(n, S2_BUCKET_DRIVE_LIFT, dtype=np.uint8)
    cnt = np.zeros(n, dtype=np.bool_)
    low_idxs = []
    for i, ph in enumerate(phases):
        if ph in ("carry_retract", "turn_and_lift"):
            bkt[i] = S2_BUCKET_CARRY_TURN
            cnt[i] = True
        elif ph == "drive_and_lift":
            bkt[i] = S2_BUCKET_DRIVE_LIFT
            cnt[i] = True
        elif ph == "extend_align":
            bkt[i] = S2_BUCKET_ALIGN_LOWER
            cnt[i] = True
        elif ph == "lower_touch":
            bkt[i] = S2_BUCKET_ALIGN_LOWER
            cnt[i] = True
            low_idxs.append(i)
        elif ph in ("release", "withdraw_dwell"):
            bkt[i] = S2_BUCKET_RELEASE_WITHDRAW
            cnt[i] = (ph == "release")
        else:
            bkt[i] = S2_BUCKET_CARRY_TURN
            cnt[i] = True
    for i in low_idxs[-20:]:
        bkt[i] = S2_BUCKET_RELEASE_WITHDRAW
    return bkt, cnt


def _collect_one_skill2(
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

    pext = 0.28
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
            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float32)
            _, _, term, trunc, info = env.step(a9)
            steps += 1
            done = bool(term or trunc)
        if done or not env.retrieved or env.mon.dropped:
            return None
        if float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0)) > 0.0:
            return None

        if mode == "skill1_matched":
            tgt_bx = float(rng.uniform(-0.18, 0.22))
            tgt_by = float(rng.uniform(-0.22, 0.14))
            tgt_yaw = float(rng.uniform(-1.64, -1.40))
            tgt_arm = float(rng.uniform(0.00, 0.05))
            tgt_f = float(rng.uniform(2.6, 4.6) if rng.random() < 0.50 else rng.uniform(4.6, 7.6))
            for k in range(85):
                bp = robot.base_pose()
                aj = robot.actual_joints()
                err_xy = np.array([tgt_bx - bp[0], tgt_by - bp[1]], dtype=np.float64)
                err_yaw = float(np.arctan2(np.sin(tgt_yaw - bp[2]), np.cos(tgt_yaw - bp[2])))
                w_xy = np.clip(1.6 * err_xy, -0.14, 0.14)
                vyaw = float(np.clip(1.5 * err_yaw, -0.25, 0.25))
                bvel = np.asarray(robot.world_velocity_to_body(np.array([w_xy[0], w_xy[1], vyaw])), dtype=np.float64)
                bcmd = np.clip(bvel / np.array([0.3, 0.3, 1.0]), -0.6, 0.6)
                acmd = float(np.clip(6.0 * (tgt_arm - aj[1]), -0.5, 0.5))
                gcmd = _gentle_grip_keeper(env.mon, target_lo=max(2.4, tgt_f - 0.4), target_hi=min(7.8, tgt_f + 0.4))
                a9 = np.array([bcmd[0], bcmd[1], bcmd[2], 0.0, acmd, 0.0, 0.0, 0.0, gcmd], dtype=np.float32)
                _, _, term, trunc, info = env.step(a9)
                if term or trunc or env.mon.dropped:
                    return None
                if np.linalg.norm(err_xy) < 0.025 and abs(err_yaw) < 0.03 and abs(aj[1] - tgt_arm) < 0.015 and k >= 15:
                    break
            for _ in range(5):
                gcmd = _gentle_grip_keeper(env.mon, target_lo=max(2.4, tgt_f - 0.4), target_hi=min(7.8, tgt_f + 0.4))
                _, _, term, trunc, info = env.step(np.array([0, 0, 0, 0, 0, 0, 0, 0, gcmd], dtype=np.float32))
                if term or trunc or env.mon.dropped:
                    return None
        elif mode == "mid_recovery":
            teacher.sync_from_live_state(env)
            target_bx = float(rng.uniform(0.15, 0.58))
            yaw_jit = float(rng.uniform(-0.20, 0.20))
            low_lift = bool(rng.random() < 0.5)
            loosen_grip = bool(rng.random() < 0.55)
            for _ in range(240):
                a6, _, _ = teacher.act(env, case["shelf"], int(case["diameter_mm"]))
                bp = robot.base_pose()
                if bp[2] > -0.35 and bp[0] >= target_bx:
                    break
                if low_lift and bp[2] > -0.45 and robot.actual_joints()[0] > 0.66 and bp[0] < 0.58:
                    a6[3] = -0.28
                if bp[2] > -0.40:
                    a6[2] = float(np.clip(a6[2] + 0.14 * yaw_jit, -0.45, 0.45))
                a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0, 0, 0, a6[5]], dtype=np.float32)
                _, _, term, trunc, info = env.step(a9)
                if term or trunc or env.mon.dropped:
                    return None
            if loosen_grip:
                tgt_f = float(rng.uniform(2.8, 4.3))
                for _ in range(18):
                    if float(np.max(env.mon.grip_forces)) <= tgt_f + 0.3:
                        break
                    gcmd = _gentle_grip_keeper(env.mon, target_lo=max(2.5, tgt_f - 0.3), target_hi=tgt_f + 0.3)
                    _, _, term, trunc, info = env.step(np.array([0, 0, 0, 0, 0, 0, 0, 0, gcmd], dtype=np.float32))
                    if term or trunc or env.mon.dropped:
                        return None
        elif mode == "counter_recovery":
            teacher.sync_from_live_state(env)
            for _ in range(360):
                a6, ph, _ = teacher.act(env, case["shelf"], int(case["diameter_mm"]))
                a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0, 0, 0, a6[5]], dtype=np.float32)
                _, _, term, trunc, info = env.step(a9)
                if term or trunc or env.mon.dropped:
                    return None
                if ph == "extend_align":
                    break
            bp0 = robot.base_pose()
            aj0 = robot.actual_joints()
            tgt_bx = float(np.clip(bp0[0] + rng.uniform(-0.10, 0.08), 0.64, 0.86))
            tgt_by = float(np.clip(bp0[1] + rng.uniform(-0.10, 0.10), -0.14, 0.14))
            tgt_yaw = float(np.clip(bp0[2] + rng.uniform(-0.14, 0.14), -0.22, 0.25))
            tgt_arm = float(rng.uniform(0.06, 0.38))
            tgt_lift = float(np.clip(aj0[0] + rng.uniform(-0.025, 0.06), 0.67, 0.86))
            for k in range(55):
                bp = robot.base_pose()
                aj = robot.actual_joints()
                w_xy = np.clip(1.6 * np.array([tgt_bx - bp[0], tgt_by - bp[1]]), -0.12, 0.12)
                vyaw = float(np.clip(1.5 * np.arctan2(np.sin(tgt_yaw - bp[2]), np.cos(tgt_yaw - bp[2])), -0.20, 0.20))
                bvel = np.asarray(robot.world_velocity_to_body(np.array([w_xy[0], w_xy[1], vyaw])), dtype=np.float64)
                bcmd = np.clip(bvel / np.array([0.3, 0.3, 1.0]), -0.5, 0.5)
                lcmd = float(np.clip(5.0 * (tgt_lift - aj[0]), -0.45, 0.45))
                acmd = float(np.clip(6.0 * (tgt_arm - aj[1]), -0.55, 0.55))
                gcmd = _gentle_grip_keeper(env.mon, target_lo=5.4, target_hi=6.8)
                _, _, term, trunc, info = env.step(np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, 0, 0, 0, gcmd], dtype=np.float32))
                if term or trunc or env.mon.dropped:
                    return None
                if np.linalg.norm([tgt_bx - bp[0], tgt_by - bp[1]]) < 0.02 and abs(aj[1] - tgt_arm) < 0.015 and k >= 12:
                    break

        if env.mon.dropped or not env.mon.held:
            return None
        if float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0)) > 0.0:
            return None

        start_ph = teacher.sync_from_live_state(env)
        fix0 = float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0))
        over8_0 = float(env.mon.force_over8_seconds)
        ho_bp = robot.base_pose().copy()
        ho_aj = robot.actual_joints().copy()
        ho_f = float(np.max(env.mon.grip_forces))

        states, actions, phases, qposes = [], [], [], []
        peak_s2_f = 0.0
        while not done and len(actions) < 900:
            s10 = vla4_proprio_state(robot)
            qposes.append(robot.data.qpos.copy().astype(np.float64))
            a6, ph, ov = teacher.act(env, case["shelf"], int(case["diameter_mm"]))
            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float32)
            states.append(s10)
            actions.append(a6.astype(np.float32))
            phases.append(ph)
            _, _, term, trunc, info = env.step(a9)
            peak_s2_f = max(peak_s2_f, float(np.max(env.mon.grip_forces)))
            done = bool(term or trunc or ov)

        fix_d = float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0)) - fix0
        over8_d = float(env.mon.force_over8_seconds) - over8_0
        p_last = env.placement.last_result or {}
        off_cm = round(float(p_last.get("marker_center_offset_m", 99.0)) * 100.0, 2)

        if not info.get("full_task_success") or env.mon.dropped or fix_d > 0.0 or peak_s2_f > 8.2 or over8_d > 0.01 or off_cm > 5.5:
            return None

        bkt, cnt = phases_to_s2_place_buckets(phases)
        return {
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "contact": cnt,
            "buckets": bkt,
            "qpos": np.asarray(qposes, dtype=np.float64),
            "meta": {
                "goal_id": "place_counter",
                "mode": mode,
                "start_phase": start_ph,
                "accepted": True,
                "case": case,
                "placement_ext": round(pext, 3),
                "handoff_pose": [round(float(x), 3) for x in ho_bp],
                "handoff_lift_arm_F": [round(float(ho_aj[0]), 3), round(float(ho_aj[1]), 3), round(ho_f, 2)],
                "peak_force_s2_N": round(peak_s2_f, 3),
                "over8_s_s2": round(over8_d, 4),
                "marker_offset_cm": off_cm,
                "phase_counts": dict(Counter(phases)),
            },
        }
    finally:
        env.close()


def _worker(wargs):
    wid, specs, out_dir_str, proj_str, mod_str, reg_str, bc_str, rl_str = wargs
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
        ep_id = f"s2p_{mode}_{shelf}_{slot:03d}"
        dst = out_dir / ep_id
        if (dst / "meta.json").exists() and json.loads((dst / "meta.json").read_text()).get("accepted"):
            m = json.loads((dst / "meta.json").read_text())
            rows.append({"id": ep_id, "mode": mode, "shelf": shelf, "accepted": True, "skipped": True, "frames": m["frames"]})
            continue
        seed_cur = int(seed_base) + int(wid) * 7000 + int(slot) * 41
        saved = False
        for _ in range(20):
            seed_cur += 1
            case = _sample_shelf_case(region, shelf, seed_cur)
            rng = np.random.default_rng(seed_cur + 999)
            try:
                res = _collect_one_skill2(mode, case, bc_model, rl_model, Path(proj_str), Path(mod_str), rng)
            except Exception:
                continue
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
                "source": f"s2_place_{mode}",
                "schema": "stage4_vla_episode_v1",
                "frames": int(len(res["states"])),
                "state_dim": VLA4_STATE_DIM,
                "action_dim": VLA4_ACT_DIM,
                "jpeg_quality": JPEG_QUALITY,
                "rendered": False,
            })
            (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            rows.append({
                "id": ep_id, "mode": mode, "shelf": shelf, "accepted": True,
                "frames": meta["frames"], "peakF": meta["peak_force_s2_N"], "off_cm": meta["marker_offset_cm"],
            })
            saved = True
            break
        if not saved:
            rows.append({"id": ep_id, "mode": mode, "shelf": shelf, "accepted": False})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/system2/data_s2_place_v2"))
    p.add_argument("--n-matched-per-shelf", type=int, default=40, help="120 total skill1_matched (50% loose handoff)")
    p.add_argument("--n-recovery-per-shelf", type=int, default=20, help="60 total mid_recovery (55% loose grip)")
    p.add_argument("--n-counter-per-shelf", type=int, default=20, help="60 total counter_recovery (incl. over-extended arm)")
    p.add_argument("--n-workers", type=int, default=9)
    p.add_argument("--seed-base", type=int, default=730000)
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--region", type=Path, default=DEFAULT_REGION_PATH)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    mode_cfg = (
        ("skill1_matched", args.n_matched_per_shelf, args.seed_base),
        ("mid_recovery", args.n_recovery_per_shelf, args.seed_base + 100000),
        ("counter_recovery", args.n_counter_per_shelf, args.seed_base + 200000),
    )
    for mode, per_sh, sb in mode_cfg:
        for sh in ("lower", "middle", "upper"):
            for slot in range(per_sh):
                specs.append((mode, sh, slot, sb))

    t0 = time.time()
    n_w = max(1, min(args.n_workers, len(specs)))
    buckets = [specs[i::n_w] for i in range(n_w)]
    w_args = [
        (i, b, str(args.output_dir), str(args.project_root), str(args.models_dir),
         str(args.region), str(DEFAULT_BC_MODEL), str(DEFAULT_RL_MODEL))
        for i, b in enumerate(buckets) if b
    ]
    all_rows = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(w_args), mp_context=ctx) as ex:
        futs = [ex.submit(_worker, wa) for wa in w_args]
        for f in concurrent.futures.as_completed(futs):
            part = f.result()
            all_rows.extend(part)
            ok = sum(1 for r in all_rows if r["accepted"])
            print(f"[s2_place] progress {len(all_rows)}/{len(specs)} (accepted={ok}, elapsed={time.time()-t0:.1f}s)", flush=True)

    acc = [r for r in all_rows if r["accepted"]]
    summary = {
        "requested": len(specs),
        "accepted": len(acc),
        "by_mode": dict(Counter(r["mode"] for r in acc)),
        "by_shelf": dict(Counter(r["shelf"] for r in acc)),
        "total_frames": sum(int(r.get("frames", 0)) for r in acc),
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    print("SKILL 2 COLLECTION SUMMARY:", json.dumps(summary, indent=2), flush=True)
    (args.output_dir / "collection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert summary["accepted"] == len(specs), f"Expected {len(specs)}, got {summary['accepted']}"


if __name__ == "__main__":
    main()
