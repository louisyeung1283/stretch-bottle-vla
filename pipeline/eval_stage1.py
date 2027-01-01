#!/usr/bin/env python3
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np


def setup_imports(project_root: Path):
    demos = project_root / "full_task_demos_v1"
    for p in (
        str(project_root / "full_sequence_rl_v1"),
        str(project_root / "diameter_placement_v1"),
        str(project_root),
        str(demos),
        str(demos / "spread_v1"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)
    return demos


def receive(worker):
    while True:
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError("Policy worker exited unexpectedly")
        s = line.strip()
        if s.startswith("{"):
            return json.loads(s)


def ask(worker, payload):
    worker.stdin.write(json.dumps(payload) + "\n")
    worker.stdin.flush()
    return receive(worker)


def summarize(episodes):
    valid = [e for e in episodes if e["valid"]]
    out = {}
    for shelf in ("lower", "middle", "upper", "all"):
        sub = [e for e in valid if shelf in ("all", e["shelf"])]
        n = len(sub)
        out[shelf] = dict(
            valid=n,
            grasp=sum(e["grasp"] for e in sub),
            retrieved=sum(e["retrieved"] for e in sub),
            success=sum(e["success"] for e in sub),
            median_peak_force_N=round(float(np.median([e["peak_force_N"] for e in sub])), 2) if n else None,
        )
    out["invalid"] = len(episodes) - len(valid)
    return out


def verify_parity(project_root: Path, demo_folder: Path, models: Path):
    import evaluate_household as eh
    from contract import robot_state

    meta = json.loads((demo_folder / "episode.json").read_text())
    case = meta["case"]
    with np.load(demo_folder / "trajectory.npz", allow_pickle=False) as z:
        acts, states = z["action"], z["state"]
    env = eh.make_env(case, models, 300.0)
    try:
        eh.reset(env, case)
        max_err = 0.0
        for i, a in enumerate(acts):
            st = robot_state(env.robot)
            max_err = max(max_err, float(np.max(np.abs(st - states[i]))))
            _, _, term, trunc, info = env.step(np.clip(a, -1.0, 1.0))
            if env.done:
                break
        res = dict(
            demo=case["id"],
            steps_replayed=i + 1,
            total_frames=len(acts),
            max_state_err=round(max_err, 5),
            full_task_success=bool(info.get("full_task_success")),
            retrieved=bool(info.get("retrieval_achieved_in_full_episode")),
            peak_force_N=round(float(np.max(info.get("peak_finger_force_N", [0]))), 2),
            passed=bool(max_err < 0.01 and info.get("full_task_success")),
        )
    finally:
        env.close()
    print(json.dumps({"parity_check": res}), flush=True)
    if not res["passed"]:
        raise SystemExit(f"Parity check failed: {res}")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=False)
    p.add_argument("--processor", type=Path, default=None)
    p.add_argument("--policy-python", type=Path, default=None)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True, help="Path to models/{lower,middle,upper}")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed0", type=int, default=80000)
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--replan", type=int, default=10)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--merge", type=int, default=0, help="Merge N shards into output/results.json")
    p.add_argument("--verify-parity", type=Path, default=None, help="Replay one demo dir to check env parity")
    args = p.parse_args()

    demos = setup_imports(args.project_root.resolve())
    if args.verify_parity is not None:
        verify_parity(args.project_root.resolve(), args.verify_parity.resolve(), args.models.resolve())
        return

    out = args.output.resolve()
    if args.merge:
        eps = []
        for k in range(args.merge):
            d = json.loads((out / f"shard{k}" / "results.json").read_text())
            eps.extend(d["episodes"])
        eps.sort(key=lambda x: x["order"])
        report = dict(status="completed", episodes=eps, summary=summarize(eps))
        (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["summary"], indent=2), flush=True)
        return

    import evaluate_household as eh
    import mujoco
    from contract import WRIST_CAMERAS, robot_state
    from render import HEIGHT, WIDTH, camera_objects

    os.environ.setdefault("POLICY_IMAGE_CRF", "22")
    os.environ.setdefault("POLICY_ZERO_NOISE", "1")

    model_dir = args.model_dir.resolve()
    processor = (args.processor or demos / "checkpoints/smolvla_base/processor").resolve()
    policy_py = Path(os.path.abspath(str(args.policy_python or demos / ".venv-vla/bin/python")))
    worker_py = Path(__file__).resolve().parent / "policy_worker.py"

    region = json.loads(args.region.read_text())
    shard_out = out / f"shard{args.shard}" if args.shards > 1 else out
    shard_out.mkdir(parents=True, exist_ok=True)

    indices = list(range(args.episodes))[args.shard::args.shards]
    results = []
    t_all = time.time()

    with ExitStack() as stack:
        obs_path = Path(stack.enter_context(TemporaryDirectory())) / "obs.npz"
        worker = subprocess.Popen(
            [str(policy_py), str(worker_py), str(model_dir / "pretrained_model"), str(processor), str(obs_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        stack.callback(worker.wait)
        stack.callback(worker.stdin.close)
        ready = receive(worker)
        if not ready.get("ready"):
            raise RuntimeError(f"Worker failed to start: {ready}")

        for idx in indices:
            case = eh.sample_case(idx, region, args.seed0)
            t0 = time.time()
            env = eh.make_env(case, args.models.resolve(), args.seconds)
            valid, info, steps, clipped = True, {}, 0, 0
            err = None
            try:
                eh.reset(env, case)
                ask(worker, {"seed": int(case["seed"])})
                robot = env.robot
                m = robot.model
                m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
                m.vis.quality.offsamples = 0
                cameras, _ = camera_objects(m, WRIST_CAMERAS)
                opt = mujoco.MjvOption()
                opt.sitegroup[:] = 0
                opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                opt.geomgroup[5] = 1
                queue = []
                with mujoco.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
                    while not env.done:
                        if not queue:
                            o = {"state": robot_state(robot)}
                            for name in WRIST_CAMERAS:
                                renderer.update_scene(robot.data, camera=cameras[name], scene_option=opt)
                                o[name] = renderer.render().copy()
                            np.savez(obs_path, **o)
                            queue = ask(worker, {"steps": args.replan})["actions"]
                        act = np.asarray(queue.pop(0), dtype=np.float32)
                        if np.max(np.abs(act)) > 1.0:
                            clipped += 1
                        _, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                        steps += 1
            except Exception as exc:
                valid = False
                err = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                grasp_seen = bool(getattr(env, "grasp_seen", False))
                warnings = list(getattr(env, "warnings", []))[:5]
                env.close()
            if warnings:
                valid = False
            rec = dict(
                order=idx,
                id=case["id"],
                shelf=case["shelf"],
                diameter_mm=case["diameter_mm"],
                valid=valid,
                grasp=grasp_seen,
                retrieved=bool(info.get("retrieval_achieved_in_full_episode")),
                success=bool(info.get("full_task_success")),
                reason=err or info.get("reason"),
                steps=steps,
                clipped_steps=clipped,
                peak_force_N=round(float(np.max(info.get("peak_finger_force_N", [0]))), 2),
                force_over8_s=round(float(info.get("force_over8_seconds", 0.0)), 2),
                wall_s=round(time.time() - t0, 1),
            )
            results.append(rec)
            print(json.dumps(rec), flush=True)

    report = dict(status="completed", inference=ready, episodes=results, summary=summarize(results),
                  wall_minutes=round((time.time() - t_all) / 60.0, 2))
    (shard_out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"shard": args.shard, "summary": report["summary"], "wall_min": report["wall_minutes"]}), flush=True)


if __name__ == "__main__":
    main()
