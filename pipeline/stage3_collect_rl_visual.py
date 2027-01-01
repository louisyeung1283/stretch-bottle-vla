#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import torch as th
from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage2_gate0_bc_ppo import custom_ppo_objects
from stage2_residual_rl import ResidualStretchEnv
from stage2_rl_env import CURRICULUM_CONFIGS, _setup_sim_imports
from stage3_vla_common import (
    JPEG_QUALITY,
    VLA_ACT_DIM,
    VLA_CAMERAS,
    encode_jpeg_rgb,
    jpeg_roundtrip_rgb,
    save_visual_episode,
    vla_proprio_state,
)
from train_stage2a_rl import build_eval_cases


def _make_renderer_and_cams(robot, project_root: Path):
    _setup_sim_imports(project_root)
    from render import HEIGHT, WIDTH, camera_objects
    m = robot.model
    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
    m.vis.quality.offsamples = 0
    cams, _ = camera_objects(m, VLA_CAMERAS)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
    opt.geomgroup[5] = 1
    return mujoco.Renderer(m, height=HEIGHT, width=WIDTH), cams, opt


def _apply_high_margin_teacher(a_exec: np.ndarray, mon, high_margin_lift: bool) -> np.ndarray:
    if not high_margin_lift:
        return a_exec
    a = np.array(a_exec, dtype=np.float32, copy=True)
    fmax = float(np.max(mon.grip_forces))
    if mon.held:
        cz = float(mon.lower[2] - mon.shelf)
        cy = float(mon.lower[1] - mon.front)
        if cy > -0.10 and cz < 0.058:
            ramp = float(np.clip((0.058 - cz) / 0.015, 0.0, 1.0))
            a[3] = max(float(a[3]), 0.25 * ramp)
    if fmax > 6.8:
        a[5] = max(float(a[5]), float(np.clip(0.025 * (fmax - 6.8), 0.0, 0.08)))
    return np.clip(a, -1.0, 1.0)


def _teacher_collect_worker(args_tuple):
    (
        project_root, models_dir, region_path, bc_model_path, rl_model_path,
        curriculum, alpha, max_seconds, high_margin_lift, max_over8_s, max_peak_force, out_dir, cases,
    ) = args_tuple
    os.environ.setdefault("MUJOCO_GL", "egl")
    th.set_num_threads(1)
    env = ResidualStretchEnv(
        project_root=Path(project_root),
        models_dir=Path(models_dir),
        region_path=Path(region_path),
        bc_model_path=Path(bc_model_path),
        curriculum=curriculum,
        max_seconds=max_seconds,
        settle_seconds=2.0,
        alpha=alpha,
        contact_gated=False,
        seed=0,
    )
    rl = PPO.load(str(rl_model_path), device="cpu", custom_objects=custom_ppo_objects())
    rl.policy.set_training_mode(False)

    render_cache = {}
    out_root = Path(out_dir)
    results = []
    try:
        for c in cases:
            ep_dir = out_root / c["id"]
            if (ep_dir / "meta.json").exists():
                m_exist = json.loads((ep_dir / "meta.json").read_text())
                if m_exist.get("accepted"):
                    results.append(dict(id=c["id"], skipped=True, accepted=True, frames=m_exist["frames"]))
                    continue

            t0 = time.time()
            obs, _ = env.reset(
                seed=c["seed"],
                options=dict(
                    shelf=c["shelf"],
                    diameter_mm=c["diameter_mm"],
                    bottle_xy=c["bottle_xy"],
                    settle_seconds=2.0,
                    init_mode="standard",
                ),
            )
            robot = env.base_env.robot
            m_key = (c["shelf"], int(c["diameter_mm"]))
            if m_key not in render_cache:
                while len(render_cache) >= 2:
                    old_k, (old_r, _, _) = next(iter(render_cache.items()))
                    try:
                        old_r.close()
                    except Exception:
                        pass
                    del render_cache[old_k]
                if len(env.base_env._robot_cache) > 4:
                    for rk in list(env.base_env._robot_cache.keys()):
                        if rk != m_key and rk not in render_cache:
                            try:
                                env.base_env._robot_cache[rk].close()
                            except Exception:
                                pass
                            del env.base_env._robot_cache[rk]
                            env.base_env._limits_cache.pop(rk, None)
                render_cache[m_key] = _make_renderer_and_cams(robot, Path(project_root))
            renderer, cams, opt = render_cache[m_key]

            states, actions, contacts = [], [], []
            cam_jpegs = {cam: [] for cam in VLA_CAMERAS}
            in_contact_latched = False
            done = False
            info = {}

            while not done:
                st9 = vla_proprio_state(robot)
                for cam in VLA_CAMERAS:
                    renderer.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                    cam_jpegs[cam].append(encode_jpeg_rgb(renderer.render(), quality=JPEG_QUALITY))

                if not in_contact_latched and env._in_contact_phase(obs[:36]):
                    in_contact_latched = True
                if in_contact_latched:
                    a_res, _ = rl.predict(obs, deterministic=True)
                else:
                    a_res = np.zeros(VLA_ACT_DIM, dtype=np.float32)

                a_res_c = np.clip(np.asarray(a_res, dtype=np.float32), -1.0, 1.0)
                a_exec = np.clip(env._last_a_bc + env.alpha * a_res_c, -1.0, 1.0)
                a_exec = _apply_high_margin_teacher(a_exec, env.base_env.mon, high_margin_lift)

                states.append(st9)
                actions.append(a_exec)
                contacts.append(in_contact_latched)

                obs_36, _, term, trunc, info = env.base_env.step(a_exec)
                obs = env._augment(obs_36)
                done = term or trunc

            accepted = bool(info.get("is_success", False))
            if accepted and max_over8_s >= 0.0 and float(info.get("force_over8_s", 0.0)) > max_over8_s:
                accepted = False
            if accepted and max_peak_force > 0.0 and float(info.get("peak_force_N", 0.0)) > max_peak_force:
                accepted = False
            rec = dict(
                id=c["id"],
                source="rl_teacher_high_margin" if high_margin_lift else "rl_teacher",
                case=c,
                accepted=accepted,
                grasp=bool(info.get("grasp", False)),
                dropped=bool(info.get("dropped", False)),
                peak_force_N=float(info.get("peak_force_N", 0.0)),
                force_over8_s=float(info.get("force_over8_s", 0.0)),
                fixture_impulse_Ns=float(info.get("fixture_impulse_Ns", 0.0)),
                final_cz_mm=float(info.get("final_cz_mm", 0.0)),
                steps=int(info.get("steps", len(states))),
                reason=info.get("reason"),
                wall_s=round(time.time() - t0, 1),
            )
            if accepted:
                save_visual_episode(
                    ep_dir,
                    rec,
                    np.asarray(states, dtype=np.float32),
                    np.asarray(actions, dtype=np.float32),
                    np.asarray(contacts, dtype=np.bool_),
                    cam_jpegs,
                )
            results.append(rec)
            print(json.dumps({k: rec[k] for k in ("id", "accepted", "steps", "final_cz_mm", "peak_force_N", "force_over8_s", "wall_s")}), flush=True)
    finally:
        for r, _, _ in render_cache.values():
            try:
                r.close()
            except Exception:
                pass
        env.close()
    return results


def _receive_json(proc):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("VLA worker exited unexpectedly")
        s = line.strip()
        if s.startswith("{"):
            return json.loads(s)


def _ask_worker(proc, payload):
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    return _receive_json(proc)


def collect_dagger_recovery(args, alpha: np.ndarray, cases: list[dict]):
    th.set_num_threads(2)
    env = ResidualStretchEnv(
        project_root=args.project_root,
        models_dir=args.models_dir,
        region_path=args.region,
        bc_model_path=args.bc_model,
        curriculum=args.curriculum,
        max_seconds=args.max_seconds,
        settle_seconds=2.0,
        alpha=alpha,
        contact_gated=False,
        seed=args.seed,
    )
    rl = PPO.load(str(args.rl_model.resolve()), device="cpu", custom_objects=custom_ppo_objects())
    rl.policy.set_training_mode(False)

    worker_py = HERE / "stage3_vla_worker.py"
    render_cache = {}
    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed + 12345)
    results = []

    with tempfile.TemporaryDirectory() as tmpdir:
        obs_path = Path(tmpdir) / "obs.npz"
        worker = subprocess.Popen(
            [
                str(args.policy_python),
                str(worker_py),
                str(args.vla_model.resolve()),
                str(args.processor.resolve()),
                str(obs_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            ready = _receive_json(worker)
            if not ready.get("ready"):
                raise RuntimeError(f"VLA worker failed: {ready}")
            print(json.dumps({"dagger_vla_worker": ready}), flush=True)

            for c in cases:
                ep_dir = out_root / c["id"]
                if (ep_dir / "meta.json").exists():
                    m_exist = json.loads((ep_dir / "meta.json").read_text())
                    if m_exist.get("accepted"):
                        results.append(dict(id=c["id"], skipped=True, accepted=True, frames=m_exist["frames"]))
                        continue

                t0 = time.time()
                obs, _ = env.reset(
                    seed=c["seed"],
                    options=dict(
                        shelf=c["shelf"],
                        diameter_mm=c["diameter_mm"],
                        bottle_xy=c["bottle_xy"],
                        settle_seconds=2.0,
                        init_mode="standard",
                    ),
                )
                _ask_worker(worker, {"seed": int(c["seed"])})
                robot = env.base_env.robot
                m_key = (c["shelf"], int(c["diameter_mm"]))
                if m_key not in render_cache:
                    while len(render_cache) >= 2:
                        old_k, (old_r, _, _) = next(iter(render_cache.items()))
                        try:
                            old_r.close()
                        except Exception:
                            pass
                        del render_cache[old_k]
                    if len(env.base_env._robot_cache) > 4:
                        for rk in list(env.base_env._robot_cache.keys()):
                            if rk != m_key and rk not in render_cache:
                                try:
                                    env.base_env._robot_cache[rk].close()
                                except Exception:
                                    pass
                                del env.base_env._robot_cache[rk]
                                env.base_env._limits_cache.pop(rk, None)
                    render_cache[m_key] = _make_renderer_and_cams(robot, args.project_root)
                renderer, cams, opt = render_cache[m_key]

                takeover_step = int(rng.choice([100, 180, 280, 380, 480, 560, 640]))
                queue = []
                teacher_active = False
                actual_takeover_step = None
                takeover_reason = None
                in_contact_latched = False
                states, actions, contacts = [], [], []
                cam_jpegs = {cam: [] for cam in VLA_CAMERAS}
                done = False
                info = {}
                step_idx = 0

                while not done:
                    st9 = vla_proprio_state(robot)
                    if not in_contact_latched and env._in_contact_phase(obs[:36]):
                        in_contact_latched = True

                    rgbs = {}
                    for cam in VLA_CAMERAS:
                        renderer.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                        rgbs[cam] = renderer.render().copy()

                    if in_contact_latched:
                        a_res_t, _ = rl.predict(obs, deterministic=True)
                    else:
                        a_res_t = np.zeros(VLA_ACT_DIM, dtype=np.float32)
                    a_res_t = np.clip(np.asarray(a_res_t, dtype=np.float32), -1.0, 1.0)
                    a_teacher = np.clip(env._last_a_bc + env.alpha * a_res_t, -1.0, 1.0)

                    mon = env.base_env.mon
                    if not teacher_active:
                        fmax = float(np.max(mon.grip_forces))
                        fix_f = float(mon.incidental_normal_force_N.get("robot_fixture", 0.0))
                        dtk = mon.drop_tracker
                        pre_drop = float(dtk.relative_down_m) > 0.005 or float(dtk.unsupported_down_m) > 0.005
                        if step_idx >= takeover_step:
                            teacher_active, takeover_reason = True, "scheduled_prefix"
                        elif fmax > 8.5:
                            teacher_active, takeover_reason = True, "force_over_8.5N"
                        elif fix_f > 2.0:
                            teacher_active, takeover_reason = True, "fixture_contact"
                        elif pre_drop:
                            teacher_active, takeover_reason = True, "pre_drop_slip"
                        if teacher_active:
                            actual_takeover_step = step_idx
                            env.base_env.max_seconds = max(
                                float(env.base_env.max_seconds),
                                (float(robot.data.time) - float(env.base_env.started)) + 40.0,
                            )

                    if float(mon.incidental_normal_impulse_Ns.get("robot_fixture", 0.0)) > 15.0:
                        done = True
                        info = env.base_env._info()
                        info["reason"] = "dagger_fixture_abort"
                        break

                    if teacher_active:
                        dist_m = float(obs[21])
                        arm_q = float(robot.actual_joints()[1])
                        fix_now = float(mon.incidental_normal_force_N.get("robot_fixture", 0.0))
                        use_retract_reflex = (not in_contact_latched) and (dist_m >= 0.08) and (arm_q > 0.12 or fix_now > 2.0)
                        if use_retract_reflex:
                            a_exec = np.array([0.0, 0.0, 0.0, 0.0, -1.0, 0.2], dtype=np.float32)
                        else:
                            a_exec = _apply_high_margin_teacher(a_teacher, mon, args.high_margin_lift)
                        obs_36, _, term, trunc, info = env.base_env.step(a_exec)
                        obs = env._augment(obs_36)
                        for cam in VLA_CAMERAS:
                            cam_jpegs[cam].append(encode_jpeg_rgb(rgbs[cam], quality=JPEG_QUALITY))
                        states.append(st9)
                        actions.append(a_exec)
                        contacts.append(in_contact_latched)
                    else:
                        if not queue:
                            payload = {"state": st9}
                            for cam in VLA_CAMERAS:
                                payload[cam] = jpeg_roundtrip_rgb(rgbs[cam], quality=JPEG_QUALITY)
                            np.savez(obs_path, **payload)
                            queue = _ask_worker(worker, {"steps": args.replan})["actions"]
                        a_stu = np.clip(np.asarray(queue.pop(0), dtype=np.float32), -1.0, 1.0)
                        obs_36, _, term, trunc, info = env.base_env.step(a_stu)
                        obs = env._augment(obs_36)

                    step_idx += 1
                    done = term or trunc

                env.base_env.max_seconds = float(args.max_seconds)
                solo_success = bool(info.get("is_success", False) and not teacher_active)
                accepted = bool(info.get("is_success", False) and len(states) >= 20)
                rec = dict(
                    id=c["id"],
                    source="dagger_recovery",
                    case=c,
                    accepted=accepted,
                    student_solo_success=solo_success,
                    scheduled_takeover_step=int(takeover_step),
                    actual_takeover_step=int(actual_takeover_step) if actual_takeover_step is not None else -1,
                    takeover_reason=takeover_reason,
                    recovery_frames=len(states),
                    total_steps=int(info.get("steps", step_idx)),
                    peak_force_N=float(info.get("peak_force_N", 0.0)),
                    force_over8_s=float(info.get("force_over8_s", 0.0)),
                    reason=info.get("reason"),
                    wall_s=round(time.time() - t0, 1),
                )
                if accepted:
                    save_visual_episode(
                        ep_dir,
                        rec,
                        np.asarray(states, dtype=np.float32),
                        np.asarray(actions, dtype=np.float32),
                        np.asarray(contacts, dtype=np.bool_),
                        cam_jpegs,
                    )
                results.append(rec)
                print(json.dumps({k: rec[k] for k in ("id", "accepted", "scheduled_takeover_step", "actual_takeover_step", "takeover_reason", "recovery_frames", "peak_force_N", "wall_s")}), flush=True)
        finally:
            try:
                worker.stdin.close()
                worker.wait(timeout=10)
            except Exception:
                worker.kill()
            for r, _, _ in render_cache.values():
                try:
                    r.close()
                except Exception:
                    pass
            env.close()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("teacher", "dagger"), default="teacher")
    p.add_argument("--curriculum", choices=tuple(CURRICULUM_CONFIGS.keys()), default="all_shelves")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--bc-model", type=Path, required=True)
    p.add_argument("--rl-model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-episodes", type=int, default=120)
    p.add_argument("--seed0", type=int, default=70000, help="Disjoint from dev(90000) & unseen(95000)!")
    p.add_argument("--n-workers", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=50.0)
    p.add_argument("--alpha", type=str, default="0.08,0.08,0.04,0.60,0.60,0.50")
    p.add_argument("--high-margin-lift", action="store_true", help="Enable verified +58mm outside-overhang lift & >6.8N tactile compliance")
    p.add_argument("--max-over8-s", type=float, default=-1.0, help="Reject teacher eps with force_over8_s > threshold (-1 disables)")
    p.add_argument("--max-peak-force", type=float, default=-1.0, help="Reject teacher eps with peak_force_N > threshold (-1 disables)")
    p.add_argument("--vla-model", type=Path, default=None, help="Path to Student SmolVLA pretrained_model dir")
    p.add_argument("--processor", type=Path, default=None)
    p.add_argument("--policy-python", type=Path, default=None)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    alpha = np.array([float(x) for x in args.alpha.split(",")], dtype=np.float32)
    cases = build_eval_cases(args.region, args.curriculum, args.n_episodes, seed0=args.seed0)
    prefix = "rl" if args.mode == "teacher" else f"dg{args.seed0}"
    for i, c in enumerate(cases):
        c["id"] = f"{prefix}_{i:04d}_{c['shelf']}_{c['diameter_mm']}mm"

    args.output.resolve().mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.mode == "teacher":
        n_w = max(1, min(args.n_workers, len(cases)))
        chunks = [cases[i::n_w] for i in range(n_w)]
        tasks = [
            (
                str(args.project_root), str(args.models_dir), str(args.region),
                str(args.bc_model.resolve()), str(args.rl_model.resolve()),
                args.curriculum, alpha.tolist(), float(args.max_seconds),
                bool(args.high_margin_lift), float(args.max_over8_s), float(args.max_peak_force),
                str(args.output.resolve()), ch,
            )
            for ch in chunks if ch
        ]
        results = []
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
            for ch_res in ex.map(_teacher_collect_worker, tasks):
                results.extend(ch_res)
    else:
        if args.vla_model is None or args.processor is None or args.policy_python is None:
            raise SystemExit("--vla-model, --processor, and --policy-python are required for --mode dagger")
        results = collect_dagger_recovery(args, alpha, cases)

    accepted = sum(1 for r in results if r.get("accepted"))
    solo_ok = sum(1 for r in results if r.get("student_solo_success"))
    summary = dict(
        mode=args.mode,
        curriculum=args.curriculum,
        seed0=args.seed0,
        requested=len(cases),
        accepted=accepted,
        student_solo_success=solo_ok,
        accept_rate=round(accepted / max(len(cases), 1), 3),
        wall_min=round((time.time() - t0) / 60.0, 2),
        episodes=results,
    )
    (args.output.resolve() / "collection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("mode", "requested", "accepted", "student_solo_success", "accept_rate", "wall_min")}), flush=True)


if __name__ == "__main__":
    main()
