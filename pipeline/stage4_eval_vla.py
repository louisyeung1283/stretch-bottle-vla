#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import statistics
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

from stage4_vla_common import (
    JPEG_QUALITY,
    STAGE4_GOALS,
    VLA4_CAMERAS,
    jpeg_roundtrip_rgb,
    vla4_proprio_state,
)
from train_stage2a_rl import build_eval_cases


def _setup_sim_imports(project_root: Path):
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


def _receive(proc):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("stage4_vla_worker exited unexpectedly")
        s = line.strip()
        if s.startswith("{"):
            return json.loads(s)


def _ask(proc, payload):
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    return _receive(proc)


def _run_one_episode(worker, obs_path: Path, case: dict, models_dir: Path, goal_id: str, instruction: str, args) -> dict:
    import evaluate_household as eh
    from render import HEIGHT, WIDTH, camera_objects

    t0 = time.time()
    max_sec = float(args.hold_seconds if goal_id == "retrieve_hold" else args.max_seconds)
    env = eh.make_env(case, models_dir, max_sec)
    renderer = None
    try:
        eh.reset(env, case)
        _ask(worker, {"seed": int(case["seed"]), "instruction": instruction})
        robot = env.robot
        m = robot.model
        m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
        m.vis.quality.offsamples = 0
        cams, _ = camera_objects(m, VLA4_CAMERAS)
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 0
        opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
        opt.geomgroup[5] = 1
        renderer = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

        queue = []
        done = False
        info = {}
        post_ret_steps = 0
        bx_at_ret = None
        yaw_at_ret = None
        max_base_x_after_ret = -999.0
        max_abs_dbx_after_ret = 0.0
        max_abs_dyaw_after_ret = 0.0
        ever_grasped = False
        fixture_impulse = 0.0

        while not done:
            if not queue:
                payload = {"state": vla4_proprio_state(robot)}
                for cam in VLA4_CAMERAS:
                    if args.blind_cameras:
                        payload[cam] = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                    else:
                        renderer.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                        rgb = renderer.render().copy()
                        payload[cam] = rgb if args.no_jpeg_parity else jpeg_roundtrip_rgb(rgb, quality=JPEG_QUALITY)
                np.savez(obs_path, **payload)
                queue = _ask(worker, {"steps": args.replan, "instruction": instruction})["actions"]

            a6 = np.clip(np.asarray(queue.pop(0), dtype=np.float32), -1.0, 1.0)
            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float32)
            _, _, term, trunc, info = env.step(a9)
            done = bool(term or trunc)

            fl, fr = env.mon.grip_forces
            if (fl > 0.5 and fr > 0.5) or env.mon.grasp_awarded:
                ever_grasped = True
            if env.retrieved:
                post_ret_steps += 1
                bp = robot.base_pose()
                bx, yaw = float(bp[0]), float(bp[2])
                if bx_at_ret is None:
                    bx_at_ret = bx
                    yaw_at_ret = yaw
                max_base_x_after_ret = max(max_base_x_after_ret, bx)
                max_abs_dbx_after_ret = max(max_abs_dbx_after_ret, abs(bx - bx_at_ret))
                dyaw = abs(float(np.arctan2(np.sin(yaw - yaw_at_ret), np.cos(yaw - yaw_at_ret))))
                max_abs_dyaw_after_ret = max(max_abs_dyaw_after_ret, dyaw)
                if goal_id == "retrieve_hold" and post_ret_steps >= 300:
                    break

        pf = info.get("peak_finger_force_N", [0.0, 0.0])
        peak_f = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
        over8_s = float(info.get("force_over8_seconds", 0.0))
        retrieved = bool(info.get("retrieval_achieved_in_full_episode", False) or info.get("retrieval_success", False) or env.retrieved)
        placed = bool(info.get("placement_success", False))
        full_ok = bool(info.get("full_task_success", False))
        dropped = bool(info.get("drop", False) or env.mon.dropped)
        inc = info.get("incidental_impulse_Ns", {}) or env.mon.incidental_normal_impulse_Ns or {}
        fixture_impulse = float(inc.get("robot_fixture", 0.0))

        if goal_id == "retrieve_hold":
            goal_obeyed = bool(
                retrieved
                and not dropped
                and not placed
                and post_ret_steps >= 300
                and max_abs_dbx_after_ret < 0.15
                and max_abs_dyaw_after_ret < 0.25
            )
        else:
            goal_obeyed = bool(full_ok)

        rec = {
            "id": case["id"],
            "shelf": case["shelf"],
            "diameter_mm": int(case["diameter_mm"]),
            "goal_id": goal_id,
            "instruction": instruction,
            "grasp": ever_grasped,
            "retrieved": retrieved,
            "placed": placed,
            "full_task_success": full_ok,
            "goal_obeyed": goal_obeyed,
            "dropped": dropped,
            "clean_le8N": bool(goal_obeyed and over8_s == 0.0),
            "steps": int(info.get("steps", 0)),
            "post_ret_steps": int(post_ret_steps),
            "peak_force_N": round(peak_f, 3),
            "force_over8_s": round(over8_s, 3),
            "fixture_impulse_Ns": round(fixture_impulse, 4),
            "max_base_x_after_ret": round(max_base_x_after_ret, 3) if retrieved else None,
            "max_abs_dbx_after_ret": round(max_abs_dbx_after_ret, 3) if retrieved else None,
            "max_abs_dyaw_after_ret": round(max_abs_dyaw_after_ret, 3) if retrieved else None,
            "reason": str(info.get("reason", "unknown")),
            "wall_s": round(time.time() - t0, 1),
        }
        return rec
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
        env.close()


def summarize_stage4(eps: list[dict]) -> dict:
    n = len(eps)
    if n == 0:
        return {"episodes": 0}
    obeyed = sum(1 for e in eps if e["goal_obeyed"])
    ret = sum(1 for e in eps if e["retrieved"])
    full = sum(1 for e in eps if e["full_task_success"])
    grasp = sum(1 for e in eps if e["grasp"])
    drop = sum(1 for e in eps if e["dropped"])
    clean = sum(1 for e in eps if e["clean_le8N"])
    over8 = sum(1 for e in eps if e["force_over8_s"] > 0.0)
    per_shelf = {}
    for sh in ("lower", "middle", "upper"):
        se = [e for e in eps if e["shelf"] == sh]
        if se:
            per_shelf[sh] = {
                "episodes": len(se),
                "grasp": sum(1 for e in se if e["grasp"]),
                "retrieved": sum(1 for e in se if e["retrieved"]),
                "full_task_success": sum(1 for e in se if e["full_task_success"]),
                "goal_obeyed": sum(1 for e in se if e["goal_obeyed"]),
                "clean_le8N": sum(1 for e in se if e["clean_le8N"]),
                "med_F": round(statistics.median(e["peak_force_N"] for e in se), 2),
            }
    return {
        "episodes": n,
        "grasp": grasp,
        "retrieved": ret,
        "full_task_success": full,
        "goal_obeyed": obeyed,
        "goal_obeyed_rate": round(obeyed / n, 4),
        "full_task_rate": round(full / n, 4),
        "retrieval_rate": round(ret / n, 4),
        "dropped": drop,
        "clean_le8N": clean,
        "clean_rate": round(clean / n, 4),
        "over8_count": over8,
        "median_peak_force_N": round(statistics.median(e["peak_force_N"] for e in eps), 2),
        "mean_fix_Ns": round(sum(e["fixture_impulse_Ns"] for e in eps) / n, 4),
        "mean_steps": round(sum(e["steps"] for e in eps) / n, 1),
        "per_shelf": per_shelf,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--policy-python", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--goal", choices=("place_counter", "retrieve_hold"), default="place_counter")
    p.add_argument("--counterfactual", action="store_true", help="Run BOTH unseen goals on identical starts")
    p.add_argument("--paraphrase-idx", type=int, default=0, help="Held-out eval paraphrase index (0..2)")
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--seed0", type=int, default=90000)
    p.add_argument("--replan", type=int, default=2)
    p.add_argument("--max-seconds", type=float, default=135.0)
    p.add_argument("--hold-seconds", type=float, default=75.0)
    p.add_argument("--no-jpeg-parity", action="store_true")
    p.add_argument("--blind-cameras", action="store_true")
    args = p.parse_args()

    _setup_sim_imports(args.project_root.resolve())
    cases = build_eval_cases(args.region, "all_shelves", args.episodes, seed0=args.seed0)
    worker_py = HERE / "stage4_vla_worker.py"
    ckpt = args.model_dir.resolve()
    if (ckpt / "pretrained_model").is_dir():
        ckpt = ckpt / "pretrained_model"

    t_all = time.time()
    eps = []
    goals_to_run = ["retrieve_hold", "place_counter"] if args.counterfactual else [args.goal]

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
            print(json.dumps({"eval_worker": ready, "replan": args.replan, "goals": goals_to_run}), flush=True)

            for i, c in enumerate(cases):
                for gid in goals_to_run:
                    eval_pool = STAGE4_GOALS[gid]["eval"]
                    instr = eval_pool[(args.paraphrase_idx + i) % len(eval_pool)]
                    rec = _run_one_episode(worker, obs_path, c, args.models_dir.resolve(), gid, instr, args)
                    eps.append(rec)
                    print(json.dumps({
                        k: rec[k] for k in (
                            "id", "goal_id", "grasp", "retrieved", "full_task_success",
                            "goal_obeyed", "dropped", "peak_force_N", "force_over8_s", "steps", "wall_s", "reason",
                        )
                    }), flush=True)
        finally:
            try:
                worker.stdin.close()
                worker.wait(timeout=10)
            except Exception:
                worker.kill()

    summary = {"wall_min": round((time.time() - t_all) / 60.0, 2), "replan": args.replan, "model": str(ckpt)}
    if args.counterfactual:
        g1 = [e for e in eps if e["goal_id"] == "retrieve_hold"]
        g2 = [e for e in eps if e["goal_id"] == "place_counter"]
        paired_both = sum(1 for a, b in zip(g1, g2) if a["goal_obeyed"] and b["goal_obeyed"])
        summary["retrieve_hold"] = summarize_stage4(g1)
        summary["place_counter"] = summarize_stage4(g2)
        summary["counterfactual_paired_both_obeyed"] = f"{paired_both}/{len(g1)}"
        summary["counterfactual_paired_rate"] = round(paired_both / max(1, len(g1)), 4)
    else:
        summary.update(summarize_stage4(eps))

    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(json.dumps({"summary": summary, "episodes": eps}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
