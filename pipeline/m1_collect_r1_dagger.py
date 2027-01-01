#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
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
    _setup_sim_imports,
    run_single_episode,
)
from stage2_gate0_bc_ppo import custom_ppo_objects
from stage4_eval_vla import _ask, _receive
from stage4_vla_common import JPEG_QUALITY, STAGE4_GOALS, VLA4_CAMERAS, jpeg_roundtrip_rgb, vla4_proprio_state


def _high_margin_worker(worker_args):
    wid, shelf, slots, seed_base, out_dir_str, proj_str, mod_str, reg_str, bc_str, rl_str = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    th.set_num_threads(1)
    out_dir = Path(out_dir_str)
    region = json.loads(Path(reg_str).read_text())
    bc_model = PPO.load(bc_str, device="cpu", custom_objects=custom_ppo_objects())
    bc_model.policy.set_training_mode(False)
    rl_model = PPO.load(rl_str, device="cpu", custom_objects=custom_ppo_objects())
    rl_model.policy.set_training_mode(False)

    rows = []
    for slot in slots:
        ep_id = f"r1hm_{shelf}_{slot:03d}_place"
        dst = out_dir / ep_id
        if (dst / "meta.json").exists() and json.loads((dst / "meta.json").read_text()).get("accepted"):
            m = json.loads((dst / "meta.json").read_text())
            rows.append({"id": ep_id, "shelf": shelf, "accepted": True, "skipped": True, "frames": m["frames"]})
            continue

        seed_cursor = int(seed_base) + int(wid) * 5000 + int(slot) * 40
        ok = False
        for attempt in range(1, 25):
            seed_cursor += 1
            case = _sample_shelf_case(region, shelf, seed_cursor)
            pext = float(np.random.default_rng(seed_cursor + 4242).uniform(0.24, 0.34))
            try:
                rec = run_single_episode(
                    case, "place_counter", bc_model, rl_model, Path(proj_str), Path(mod_str),
                    alpha=DEFAULT_ALPHA, placement_ext=pext, max_seconds=105.0, record_visual=False,
                )
            except Exception:
                continue
            if not _passes_gate(rec, "place_counter", max_peak_force=9.5, max_over8_s=0.02):
                continue
            st, ac, ph, qp, _ = rec.pop("_data")
            bkt, cnt = phases_to_m1_buckets(ph, "place_counter")
            meta = {
                "id": ep_id,
                "pair_id": f"r1hm_{shelf}_{slot:03d}",
                "source": "m1_r1_high_margin",
                "goal_id": "place_counter",
                "accepted": True,
                "case": case,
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
                "id": ep_id, "shelf": shelf, "diameter_mm": case["diameter_mm"],
                "accepted": True, "attempts": attempt, "frames": len(st),
                "peak_F": rec["peak_force_N"], "trans_F": rec["peak_force_transport_N"],
                "off_cm": rec["marker_offset_cm"],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            ok = True
            break
        if not ok:
            rows.append({"id": ep_id, "shelf": shelf, "accepted": False})
    return rows


def collect_live_dagger(args, out_dir: Path) -> list[dict]:
    _setup_sim_imports(args.project_root)
    import evaluate_household as eh
    from render import HEIGHT, WIDTH, camera_objects

    region = json.loads(args.region.read_text())
    bc_model = PPO.load(str(args.bc_model), device="cpu", custom_objects=custom_ppo_objects())
    bc_model.policy.set_training_mode(False)
    rl_model = PPO.load(str(args.rl_model), device="cpu", custom_objects=custom_ppo_objects())
    rl_model.policy.set_training_mode(False)

    ckpt = args.vla_model.resolve()
    if (ckpt / "pretrained_model").is_dir():
        ckpt = ckpt / "pretrained_model"
    worker_py = HERE / "stage4_vla_worker.py"

    per_shelf_target = args.n_dagger // 3
    shelves = ("lower", "middle", "upper")
    slot_plan = [(sh, slot) for slot in range(per_shelf_target) for sh in shelves]

    rows = []
    seed_cursor = int(args.dagger_seed_base)
    with tempfile.TemporaryDirectory() as td:
        obs_path = Path(td) / "obs.npz"
        worker = subprocess.Popen(
            [str(args.policy_python), str(worker_py), str(ckpt), str(args.processor), str(obs_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        ready = _receive(worker)
        assert ready.get("ready"), f"Worker failed: {ready}"
        print(json.dumps({"dagger_worker_ready": ready, "targets": len(slot_plan)}), flush=True)

        try:
            for sh, slot in slot_plan:
                ep_id = f"r1dg_{sh}_{slot:03d}_place"
                dst = out_dir / ep_id
                if (dst / "meta.json").exists() and json.loads((dst / "meta.json").read_text()).get("accepted"):
                    m = json.loads((dst / "meta.json").read_text())
                    rows.append({"id": ep_id, "shelf": sh, "accepted": True, "skipped": True, "frames": m["frames"]})
                    continue

                saved = False
                for attempt in range(1, 10):
                    seed_cursor += 1
                    case = _sample_shelf_case(region, sh, seed_cursor)
                    rng = np.random.default_rng(seed_cursor + 777)
                    pext = float(rng.uniform(0.24, 0.34))
                    instr = STAGE4_GOALS["place_counter"]["eval"][seed_cursor % 3]
                    rand_takeover_post = int(rng.integers(35, 280))

                    env = None
                    rend = None
                    try:
                        env = eh.make_env(case, args.models_dir, 115.0)
                        eh.reset(env, case)
                        _ask(worker, {"seed": int(case["seed"]), "instruction": instr})
                        robot = env.robot
                        m = robot.model
                        m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
                        m.vis.quality.offsamples = 0
                        cams, _ = camera_objects(m, VLA4_CAMERAS)
                        opt = mujoco.MjvOption()
                        opt.sitegroup[:] = 0
                        opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                        opt.geomgroup[5] = 1
                        rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

                        queue = []
                        done = False
                        info = {}
                        post_ret = 0
                        low_grip_streak = 0
                        takeover_reason = None
                        student_steps = 0

                        while not done and takeover_reason is None:
                            if not queue:
                                payload = {"state": vla4_proprio_state(robot)}
                                for cam in VLA4_CAMERAS:
                                    rend.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                                    payload[cam] = jpeg_roundtrip_rgb(rend.render().copy(), quality=JPEG_QUALITY)
                                np.savez(obs_path, **payload)
                                queue = _ask(worker, {"steps": args.replan, "instruction": instr})["actions"]
                            a6 = np.clip(np.asarray(queue.pop(0), dtype=np.float32), -1.0, 1.0)
                            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0, 0, 0, a6[5]], dtype=np.float32)
                            _, _, term, trunc, info = env.step(a9)
                            student_steps += 1
                            done = bool(term or trunc)
                            if done or env.mon.dropped:
                                break
                            if not env.retrieved and student_steps >= 1050:
                                break
                            if env.retrieved:
                                post_ret += 1
                                bp = robot.base_pose()
                                fmin = float(np.min(env.mon.grip_forces))
                                low_grip_streak = low_grip_streak + 1 if fmin < 4.6 else 0
                                if low_grip_streak >= 2 and post_ret >= 5:
                                    takeover_reason = "low_grip_slip_rescue"
                                elif bp[0] >= 0.32 and float(env.mon.lower[2]) < TABLE_TOP_Z + 0.055:
                                    takeover_reason = "low_lift_table_rescue"
                                elif post_ret >= 80 and bp[2] < -1.10:
                                    takeover_reason = "fridge_stall_rescue"
                                elif post_ret >= 420 and bp[0] >= 0.55:
                                    takeover_reason = "counter_stall_rescue"
                                elif post_ret >= rand_takeover_post:
                                    takeover_reason = "onpolicy_transport_sync"

                        if takeover_reason is None or done or env.mon.dropped or not env.retrieved:
                            continue

                        teacher = CompressedRLChainedTeacher(
                            bc_model=bc_model, rl_model=rl_model, alpha=DEFAULT_ALPHA,
                            placement_ext=pext, goal_id="place_counter",
                        )
                        start_phase = teacher.sync_from_live_state(env)
                        states, actions, phases, qposes = [], [], [], []
                        peak_rec_F = 0.0
                        rec_over8_start = float(env.mon.force_over8_seconds)
                        rec_fix_start = float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0))

                        while not done and len(actions) < 1200:
                            s10 = vla4_proprio_state(robot)
                            qposes.append(robot.data.qpos.copy().astype(np.float64))
                            a6, ph, ov = teacher.act(env, sh, int(case["diameter_mm"]))
                            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0, 0, 0, a6[5]], dtype=np.float32)
                            states.append(s10)
                            actions.append(a6.astype(np.float32))
                            phases.append(ph)
                            _, _, term, trunc, info = env.step(a9)
                            peak_rec_F = max(peak_rec_F, float(np.max(env.mon.grip_forces)))
                            done = bool(term or trunc or ov)

                        rec_fix_delta = float((env.mon.incidental_normal_impulse_Ns or {}).get("robot_fixture", 0.0)) - rec_fix_start
                        rec_over8_delta = float(env.mon.force_over8_seconds) - rec_over8_start
                        full_ok = bool(info.get("full_task_success", False))
                        if not full_ok or env.mon.dropped or rec_fix_delta > 0.0 or peak_rec_F > 7.9 or rec_over8_delta > 0.005:
                            continue

                        bkt, cnt = phases_to_m1_buckets(phases, "place_counter")
                        if takeover_reason == "fridge_stall_rescue":
                            bkt[:min(25, len(bkt))] = 3

                        p_last = env.placement.last_result or {}
                        off_cm = round(float(p_last.get("marker_center_offset_m", 0.0)) * 100.0, 2)
                        meta = {
                            "id": ep_id,
                            "pair_id": f"r1dg_{sh}_{slot:03d}",
                            "source": "m1_r1_dagger",
                            "goal_id": "place_counter",
                            "accepted": True,
                            "case": case,
                            "takeover_reason": takeover_reason,
                            "takeover_start_phase": start_phase,
                            "student_prefix_steps": student_steps,
                            "placement_ext": round(pext, 3),
                            "peak_force_recovery_N": round(peak_rec_F, 3),
                            "marker_offset_cm": off_cm,
                            "phase_counts": dict(Counter(phases)),
                        }
                        _save_physics_episode(
                            dst, meta,
                            np.asarray(states, dtype=np.float32),
                            np.asarray(actions, dtype=np.float32),
                            cnt, bkt,
                            np.asarray(qposes, dtype=np.float64),
                        )
                        row = {
                            "id": ep_id, "shelf": sh, "diameter_mm": case["diameter_mm"],
                            "accepted": True, "attempts": attempt, "frames": len(states),
                            "trigger": takeover_reason, "start_phase": start_phase,
                            "peak_rec_F": round(peak_rec_F, 2), "off_cm": off_cm,
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        saved = True
                        break
                    except Exception:
                        continue
                    finally:
                        if rend is not None:
                            try:
                                rend.close()
                            except Exception:
                                pass
                        if env is not None:
                            env.close()

                if not saved:
                    rows.append({"id": ep_id, "shelf": sh, "accepted": False})
        finally:
            try:
                worker.stdin.close()
                worker.wait(timeout=10)
            except Exception:
                worker.kill()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-high-margin", type=int, default=30)
    p.add_argument("--n-dagger", type=int, default=30)
    p.add_argument("--n-workers", type=int, default=6)
    p.add_argument("--hm-seed-base", type=int, default=83000)
    p.add_argument("--dagger-seed-base", type=int, default=82000)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--vla-model", type=Path, required=True)
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--policy-python", type=Path, required=True)
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--region", type=Path, default=DEFAULT_REGION_PATH)
    p.add_argument("--bc-model", type=Path, default=DEFAULT_BC_MODEL)
    p.add_argument("--rl-model", type=Path, default=DEFAULT_RL_MODEL)
    args = p.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    hm_rows = []
    if args.n_high_margin > 0:
        per_sh = args.n_high_margin // 3
        wps = max(1, args.n_workers // 3)
        tasks = []
        wid = 0
        for sh in ("lower", "middle", "upper"):
            slots = list(range(per_sh))
            for k in range(wps):
                sub = slots[k::wps]
                if sub:
                    tasks.append((
                        wid, sh, sub, args.hm_seed_base, str(out_dir),
                        str(args.project_root), str(args.models_dir), str(args.region),
                        str(args.bc_model), str(args.rl_model),
                    ))
                    wid += 1
        print(f"=== Collecting {args.n_high_margin} high-margin full demos ({len(tasks)} CPU workers) ===", flush=True)
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
            for r in ex.map(_high_margin_worker, tasks):
                hm_rows.extend(r)

    dg_rows = []
    if args.n_dagger > 0:
        print(f"=== Collecting {args.n_dagger} live on-policy DAgger rescues on local GPU ===", flush=True)
        dg_rows = collect_live_dagger(args, out_dir)

    ok_hm = [r for r in hm_rows if r.get("accepted")]
    ok_dg = [r for r in dg_rows if r.get("accepted")]
    summary = {
        "schema": "m1_r1_surgical_v1",
        "high_margin_accepted": len(ok_hm),
        "dagger_accepted": len(ok_dg),
        "total_accepted": len(ok_hm) + len(ok_dg),
        "total_frames": int(sum(r.get("frames", 0) for r in ok_hm + ok_dg)),
        "dagger_triggers": dict(Counter(r.get("trigger", "skipped") for r in ok_dg)),
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("M1-R1 SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
