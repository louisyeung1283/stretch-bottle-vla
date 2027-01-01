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
import torch as th
from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from m1_rl_compressed_teacher import (
    CompressedRLChainedTeacher,
    DEFAULT_ALPHA,
    DEFAULT_BC_MODEL,
    DEFAULT_RL_MODEL,
)
from s2_handoff import OnboardRetrieveHandoffDetector
from stage2_gate0_bc_ppo import custom_ppo_objects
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


def run_episode(worker, obs_path: Path, case: dict, models_dir: Path, instruction: str,
                bc_model, rl_model, args) -> dict:
    import evaluate_household as eh
    from render import HEIGHT, WIDTH, camera_objects

    t0 = time.time()
    env = eh.make_env(case, models_dir, float(args.max_seconds))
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

        detector = OnboardRetrieveHandoffDetector(
            steady_steps=args.steady_steps,
            v_th=args.v_th,
        )
        teacher = CompressedRLChainedTeacher(
            bc_model=bc_model, rl_model=rl_model, alpha=DEFAULT_ALPHA,
            placement_ext=0.28, goal_id="place_counter",
        )

        queue = []
        done = False
        info = {}
        mode = "skill1_vla"
        handoff_info = None
        ever_grasped = False
        ret_step_true = None
        peak_f_skill1 = 0.0
        over8_s_skill1 = 0.0
        steps_skill1 = 0

        while not done:
            s10 = vla4_proprio_state(robot)

            if mode == "skill1_vla":
                if detector.update(s10):
                    bp = robot.base_pose()
                    aj = robot.actual_joints()
                    gf = env.mon.grip_forces
                    _, br = robot.bottle_pose()
                    bottle_tilt_deg = float(np.degrees(np.arccos(np.clip(br[2, 2], -1.0, 1.0))))
                    pf = info.get("peak_finger_force_N", [0.0, 0.0]) if info else [0.0, 0.0]
                    peak_f_skill1 = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
                    over8_s_skill1 = float(info.get("force_over8_seconds", 0.0)) if info else 0.0
                    handoff_info = {
                        "step": steps_skill1,
                        "env_retrieved_at_handoff": bool(env.retrieved),
                        "true_ret_step": ret_step_true,
                        "lag_steps": (steps_skill1 - ret_step_true) if ret_step_true is not None else None,
                        "base_pose": [round(float(x), 4) for x in bp],
                        "lift_q": round(float(aj[0]), 4),
                        "arm_q": round(float(aj[1]), 4),
                        "grip_avg": round(float(0.5 * (aj[5] + aj[6])), 4),
                        "strain": [round(float(s10[8]), 3), round(float(s10[9]), 3)],
                        "grip_forces_N": [round(float(gf[0]), 3), round(float(gf[1]), 3)],
                        "bottle_bottom_z": round(float(env.mon.lower[2]), 4),
                        "bottle_tilt_deg": round(bottle_tilt_deg, 2),
                        "peak_force_before_handoff_N": round(peak_f_skill1, 3),
                        "over8_s_before_handoff": round(over8_s_skill1, 3),
                        "s10": [round(float(x), 4) for x in s10],
                    }
                    start_ph = teacher.sync_from_live_state(env)
                    handoff_info["teacher_start_phase"] = start_ph
                    mode = "skill2_oracle"
                    queue = []
                    continue

                if not queue:
                    payload = {"state": s10}
                    for cam in VLA4_CAMERAS:
                        renderer.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                        rgb = renderer.render().copy()
                        payload[cam] = jpeg_roundtrip_rgb(rgb, quality=JPEG_QUALITY)
                    np.savez(obs_path, **payload)
                    queue = _ask(worker, {"steps": args.replan, "instruction": instruction})["actions"]
                a6 = np.clip(np.asarray(queue.pop(0), dtype=np.float32), -1.0, 1.0)
                steps_skill1 += 1
                if steps_skill1 >= 1200:
                    break
            else:
                a6, _, done_override = teacher.act(env, case["shelf"], int(case["diameter_mm"]))
                if done_override:
                    break

            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float32)
            _, _, term, trunc, info = env.step(a9)
            done = bool(term or trunc)

            fl, fr = env.mon.grip_forces
            if (fl > 0.5 and fr > 0.5) or env.mon.grasp_awarded:
                ever_grasped = True
            if env.retrieved and ret_step_true is None:
                ret_step_true = int(info.get("steps", 0))

        pf = info.get("peak_finger_force_N", [0.0, 0.0]) if info else [0.0, 0.0]
        peak_f = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
        over8_s = float(info.get("force_over8_seconds", 0.0)) if info else 0.0
        retrieved = bool(info.get("retrieval_achieved_in_full_episode", False) or info.get("retrieval_success", False) or env.retrieved)
        full_ok = bool(info.get("full_task_success", False))
        dropped = bool(info.get("drop", False) or env.mon.dropped)
        inc = (info.get("incidental_impulse_Ns", {}) if info else {}) or env.mon.incidental_normal_impulse_Ns or {}
        fix_imp = float(inc.get("robot_fixture", 0.0))

        p_last = env.placement.last_result or {}
        end_bp = robot.base_pose()
        end_aj = robot.actual_joints()
        return {
            "id": case["id"],
            "shelf": case["shelf"],
            "diameter_mm": int(case["diameter_mm"]),
            "grasp": ever_grasped,
            "retrieved": retrieved,
            "handoff_fired": handoff_info is not None,
            "handoff_valid_retrieved": bool(handoff_info and handoff_info["env_retrieved_at_handoff"]),
            "full_task_success": full_ok,
            "dropped": dropped,
            "steps_total": int(info.get("steps", 0)),
            "steps_skill1": steps_skill1,
            "steps_skill2": int(info.get("steps", 0)) - steps_skill1 if handoff_info else 0,
            "peak_force_N": round(peak_f, 3),
            "force_over8_s": round(over8_s, 3),
            "fixture_impulse_Ns": round(fix_imp, 4),
            "reason": str(info.get("reason", "skill1_timeout")),
            "teacher_end_phase": teacher.phase if handoff_info else None,
            "end_base_pose": [round(float(x), 3) for x in end_bp],
            "end_lift_arm_grip": [round(float(end_aj[0]), 3), round(float(end_aj[1]), 3), round(float(0.5 * (end_aj[5] + end_aj[6])), 3)],
            "placement_unmet": p_last.get("unmet_conditions") if p_last else None,
            "marker_offset_cm": round(float(p_last.get("marker_center_offset_m", -1.0)) * 100.0, 2) if p_last else None,
            "handoff": handoff_info,
            "wall_s": round(time.time() - t0, 1),
        }
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    _def_proj = Path.home() / "ros2_projects/stretch4_mujoco/mobile_bc_teaching_v1"
    p.add_argument("--project-root", type=Path, default=_def_proj)
    p.add_argument("--models-dir", type=Path, default=_def_proj / "full_task_demos_v1/outputs/spread_v1/demos/models")
    p.add_argument("--region", type=Path, default=_def_proj / "full_task_demos_v1/outputs/spread_v1/region.json")
    p.add_argument("--model-dir", type=Path, default=Path("outputs/m1/vla_m1_450m_15k/checkpoints/step_015000_ema"))
    p.add_argument("--processor", type=Path, default=_def_proj / "full_task_demos_v1/checkpoints/smolvla_base/processor")
    p.add_argument("--policy-python", type=Path, default=_def_proj / "full_task_demos_v1/.venv-vla/bin/python")
    p.add_argument("--output", type=Path, default=Path("outputs/system2/skill1_handoff_audit_dev15.json"))
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--seed0", type=int, default=90000)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--steady-steps", type=int, default=32)
    p.add_argument("--v-th", type=float, default=0.0008)
    p.add_argument("--max-seconds", type=float, default=110.0)
    args = p.parse_args()

    _setup_sim_imports(args.project_root)
    th.set_num_threads(2)
    bc_model = PPO.load(str(DEFAULT_BC_MODEL), device="cpu", custom_objects=custom_ppo_objects())
    bc_model.policy.set_training_mode(False)
    rl_model = PPO.load(str(DEFAULT_RL_MODEL), device="cpu", custom_objects=custom_ppo_objects())
    rl_model.policy.set_training_mode(False)

    cases = build_eval_cases(args.region, "all_shelves", args.episodes, seed0=args.seed0)
    eval_prompts = STAGE4_GOALS["retrieve_hold"]["eval"]

    model_path = args.model_dir.resolve()
    if (model_path / "pretrained_model").is_dir():
        model_path = model_path / "pretrained_model"
    worker_py = HERE / "stage4_vla_worker.py"
    with tempfile.TemporaryDirectory(prefix="s2_audit_") as tmpd:
        obs_path = Path(tmpd) / "obs.npz"
        cmd = [
            str(args.policy_python), "-u", str(worker_py),
            str(model_path), str(args.processor.resolve()), str(obs_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            ready = _receive(proc)
            print(json.dumps({"worker": ready, "episodes": args.episodes, "replan": args.replan}), flush=True)
            rows = []
            for idx, case in enumerate(cases):
                instr = eval_prompts[idx % len(eval_prompts)]
                r = run_episode(proc, obs_path, case, args.models_dir, instr, bc_model, rl_model, args)
                rows.append(r)
                h = r["handoff"]
                h_str = (
                    f"HO@{h['step']}(ret={int(h['env_retrieved_at_handoff'])},lag={h['lag_steps']},"
                    f"bx={h['base_pose'][0]:.2f},by={h['base_pose'][1]:.2f},yaw={h['base_pose'][2]:.2f},"
                    f"lift={h['lift_q']:.2f},arm={h['arm_q']:.2f},F_ho={max(h['grip_forces_N']):.1f}N,"
                    f"pk1={h['peak_force_before_handoff_N']:.1f}N)"
                    if h else "NO_HO"
                )
                print(
                    f"[{idx+1:02d}/{len(cases):02d}] {r['id']:17s} ret={int(r['retrieved'])} "
                    f"full={int(r['full_task_success'])} drop={int(r['dropped'])} "
                    f"F={r['peak_force_N']:.2f}N >8s={r['force_over8_s']:.2f} fix={r['fixture_impulse_Ns']:.3f} "
                    f"{h_str} ({r['wall_s']}s)",
                    flush=True,
                )
        finally:
            try:
                proc.stdin.close()
                proc.wait(timeout=15)
            except Exception:
                proc.kill()

    n = len(rows)
    hos = [r["handoff"] for r in rows if r["handoff"] is not None]
    summary = {
        "episodes": n,
        "grasp": sum(1 for r in rows if r["grasp"]),
        "retrieved": sum(1 for r in rows if r["retrieved"]),
        "handoff_fired": len(hos),
        "handoff_true_positive": sum(1 for r in rows if r["handoff_valid_retrieved"]),
        "handoff_false_early": sum(1 for r in rows if r["handoff_fired"] and not r["handoff_valid_retrieved"]),
        "full_task_success": sum(1 for r in rows if r["full_task_success"]),
        "full_task_rate": round(sum(1 for r in rows if r["full_task_success"]) / max(n, 1), 4),
        "clean_le8N_full": sum(1 for r in rows if r["full_task_success"] and r["force_over8_s"] == 0.0),
        "median_peak_force_N": round(statistics.median(r["peak_force_N"] for r in rows), 2),
        "mean_fix_Ns": round(sum(r["fixture_impulse_Ns"] for r in rows) / max(n, 1), 4),
    }
    if hos:
        summary["handoff_envelope"] = {
            "base_x": [min(h["base_pose"][0] for h in hos), max(h["base_pose"][0] for h in hos)],
            "base_y": [min(h["base_pose"][1] for h in hos), max(h["base_pose"][1] for h in hos)],
            "base_yaw": [min(h["base_pose"][2] for h in hos), max(h["base_pose"][2] for h in hos)],
            "lift_q": [min(h["lift_q"] for h in hos), max(h["lift_q"] for h in hos)],
            "arm_q": [min(h["arm_q"] for h in hos), max(h["arm_q"] for h in hos)],
            "grip_force_at_ho_N": [min(max(h["grip_forces_N"]) for h in hos), max(max(h["grip_forces_N"]) for h in hos)],
            "lag_steps": [min(h["lag_steps"] for h in hos if h["lag_steps"] is not None), max(h["lag_steps"] for h in hos if h["lag_steps"] is not None)],
        }
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
