#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_teacher_ceiling import summarize
from stage2_rl_env import CURRICULUM_CONFIGS, StretchRetrievalRLEnv, _setup_sim_imports
from stage3_vla_common import JPEG_QUALITY, VLA_CAMERAS, jpeg_roundtrip_rgb, vla_proprio_state
from train_stage2a_rl import build_eval_cases


def _receive(proc):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("stage3_vla_worker exited unexpectedly")
        s = line.strip()
        if s.startswith("{"):
            return json.loads(s)


def _ask(proc, payload):
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    return _receive(proc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curriculum", choices=tuple(CURRICULUM_CONFIGS.keys()), default="all_shelves")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True, help="Stage 3 checkpoint dir containing pretrained_model/")
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--policy-python", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--seed0", type=int, default=90000)
    p.add_argument("--replan", type=int, default=5, help="Control steps executed per VLA chunk (5 = 4 Hz replanning)")
    p.add_argument("--max-seconds", type=float, default=50.0)
    p.add_argument("--no-jpeg-parity", action="store_true")
    p.add_argument("--blind-cameras", action="store_true", help="Zero all RGB frames (visual-servoing ablation check)")
    args = p.parse_args()

    _setup_sim_imports(args.project_root)
    from render import HEIGHT, WIDTH, camera_objects

    env = StretchRetrievalRLEnv(
        project_root=args.project_root,
        models_dir=args.models_dir,
        region_path=args.region,
        curriculum=args.curriculum,
        init_mode="standard",
        max_seconds=args.max_seconds,
        settle_seconds=2.0,
        seed=args.seed0,
    )
    cases = build_eval_cases(args.region, args.curriculum, args.episodes, seed0=args.seed0)
    worker_py = HERE / "stage3_vla_worker.py"
    ckpt = args.model_dir.resolve()
    if (ckpt / "pretrained_model").is_dir():
        ckpt = ckpt / "pretrained_model"

    render_cache = {}
    eps = []
    t_all = time.time()

    with tempfile.TemporaryDirectory() as tmpdir:
        obs_path = Path(tmpdir) / "obs.npz"
        worker = subprocess.Popen(
            [str(args.policy_python), str(worker_py), str(ckpt), str(args.processor.resolve()), str(obs_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            ready = _receive(worker)
            if not ready.get("ready"):
                raise RuntimeError(f"Worker failed: {ready}")
            print(json.dumps({"eval_worker": ready, "replan": args.replan}), flush=True)

            for c in cases:
                t0 = time.time()
                env.reset(
                    seed=c["seed"],
                    options=dict(
                        shelf=c["shelf"],
                        diameter_mm=c["diameter_mm"],
                        bottle_xy=c["bottle_xy"],
                        settle_seconds=2.0,
                        init_mode="standard",
                    ),
                )
                _ask(worker, {"seed": int(c["seed"])})
                robot = env.robot
                m_key = (c["shelf"], int(c["diameter_mm"]))
                if m_key not in render_cache:
                    while len(render_cache) >= 2:
                        old_k, (old_r, _, _) = next(iter(render_cache.items()))
                        try:
                            old_r.close()
                        except Exception:
                            pass
                        del render_cache[old_k]
                    if len(env._robot_cache) > 4:
                        for rk in list(env._robot_cache.keys()):
                            if rk != m_key and rk not in render_cache:
                                try:
                                    env._robot_cache[rk].close()
                                except Exception:
                                    pass
                                del env._robot_cache[rk]
                                env._limits_cache.pop(rk, None)
                    m = robot.model
                    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
                    m.vis.quality.offsamples = 0
                    cams, _ = camera_objects(m, VLA_CAMERAS)
                    opt = mujoco.MjvOption()
                    opt.sitegroup[:] = 0
                    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                    opt.geomgroup[5] = 1
                    render_cache[m_key] = (mujoco.Renderer(m, height=HEIGHT, width=WIDTH), cams, opt)
                renderer, cams, opt = render_cache[m_key]

                queue = []
                done = False
                info = {}
                while not done:
                    if not queue:
                        payload = {"state": vla_proprio_state(robot)}
                        for cam in VLA_CAMERAS:
                            if args.blind_cameras:
                                payload[cam] = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                            else:
                                renderer.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                                rgb = renderer.render().copy()
                                payload[cam] = rgb if args.no_jpeg_parity else jpeg_roundtrip_rgb(rgb, quality=JPEG_QUALITY)
                        np.savez(obs_path, **payload)
                        queue = _ask(worker, {"steps": args.replan})["actions"]
                    act = np.clip(np.asarray(queue.pop(0), dtype=np.float32), -1.0, 1.0)
                    _, _, term, trunc, info = env.step(act)
                    done = term or trunc

                info["id"] = c["id"]
                info["wall_s"] = round(time.time() - t0, 1)
                eps.append(info)
                print(
                    json.dumps({
                        k: info[k]
                        for k in ("id", "is_success", "grasp", "dropped", "steps", "peak_force_N", "force_over8_s", "fixture_impulse_Ns", "wall_s", "reason")
                    }),
                    flush=True,
                )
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

    res = summarize(eps)
    res["wall_min"] = round((time.time() - t_all) / 60.0, 2)
    res["replan"] = args.replan
    res["model"] = str(ckpt)
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(json.dumps(dict(summary=res, episodes=eps), indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
