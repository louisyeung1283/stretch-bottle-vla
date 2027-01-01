#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(HERE), str(REPO / "sim_door")):
    if p not in sys.path:
        sys.path.insert(0, p)

from s2_handoff import (
    OnboardDoorCloseDetector,
    OnboardDoorOpenDetector,
    OnboardPlaceDoneDetector,
    OnboardRetrieveHandoffDetector,
)
from s2_planner import SKILL_INSTRUCTIONS, SceneState, System2Planner
from s2_train_skill import S2_SKILL_PROMPTS
from stage4_vla_common import (
    JPEG_QUALITY,
    STAGE4_GOALS,
    VLA4_ACT_DIM,
    VLA4_CAMERA_MAP,
    VLA4_CAMERAS,
    VLA4_STATE_DIM,
    jpeg_roundtrip_rgb,
    vla4_proprio_state,
)


def build_eval_cases(region_path: Path, _curriculum: str, n_episodes: int, seed0: int = 90000) -> list[dict]:
    region = json.loads(Path(region_path).read_text())
    shelves = ("lower", "middle", "upper")
    diams = tuple(range(50, 71))
    rng = np.random.default_rng(seed0)
    cases = []
    for i in range(n_episodes):
        shelf = shelves[i % len(shelves)]
        d = int(diams[int(rng.integers(len(diams)))])
        r_sh = region["shelves"][shelf]
        pts = np.asarray([p["xy"] for p in r_sh["points"]], dtype=np.float64)
        ok = np.asarray([p["accepted"] for p in r_sh["points"]], dtype=bool)
        for _ in range(10000):
            xy = np.array([rng.uniform(*r_sh["x"]), rng.uniform(*r_sh["y"])])
            if ok[int(np.argmin(np.linalg.norm(pts - xy, axis=1)))]:
                break
        cases.append(dict(id=f"e{i:03d}_{shelf}_{d}mm", seed=seed0 + i, shelf=shelf, diameter_mm=d, bottle_xy=xy.tolist()))
    return cases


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


class InProcessSmolVLA:

    def __init__(self, checkpoint_dir: Path, processor_dir: Path, device: str = "cuda", initial_cpu: bool = False):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        ckpt = Path(checkpoint_dir)
        if (ckpt / "pretrained_model").is_dir():
            ckpt = ckpt / "pretrained_model"
        assets = Path(processor_dir).resolve()
        self.ckpt = ckpt
        self.device = device
        cfg = PreTrainedConfig.from_pretrained(ckpt, local_files_only=True)
        cfg.vlm_model_name = str(assets)
        cfg.load_vlm_weights = False
        cfg.device = "cpu"
        # keep fp32 master weights; cast inside autocast to match training
        self.policy = SmolVLAPolicy.from_pretrained(ckpt, config=cfg, strict=True, local_files_only=True)
        if not initial_cpu:
            self.policy.to(device)
        self.policy.eval()
        cfg.device = device

        self.pre, self.post = make_pre_post_processors(
            cfg,
            pretrained_path=str(ckpt),
            preprocessor_overrides={
                "tokenizer_processor": {"tokenizer_name": str(assets)},
                "device_processor": {"device": device},
            },
        )
        self.camera_map = dict(VLA4_CAMERA_MAP)
        self.noise_shape = (1, cfg.chunk_size, cfg.max_action_dim)
        self.reset()

    def reset(self):
        self.policy.reset()

    def to(self, device: str):
        self.device = device
        self.policy.to(device)
        if device == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def act_chunk(self, s10: np.ndarray, imgs: dict[str, np.ndarray], instruction: str, steps: int = 5) -> list[np.ndarray]:
        inputs = {
            "task": [str(instruction)],
            "observation.state": torch.from_numpy(np.asarray(s10, dtype=np.float32).copy())[None],
        }
        for src_key, tgt_key in self.camera_map.items():
            cam = src_key.split(".")[-1]
            rgb = np.asarray(imgs[cam], dtype=np.uint8).copy()
            inputs[tgt_key] = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)[None]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            batch = self.pre(inputs)
            noise = torch.zeros(self.noise_shape, device=self.device, dtype=torch.float32)
            raw = self.policy.predict_action_chunk(batch, noise=noise)
            out = self.post(raw).float().cpu().numpy()[0]
        return [np.clip(out[i, :VLA4_ACT_DIM], -1.0, 1.0).astype(np.float32) for i in range(min(steps, len(out)))]


def _onboard_ready_trim_step(s10: np.ndarray) -> tuple[np.ndarray, bool]:
    bx, by_off, sy, cy, lift, arm, gl, gr = [float(x) for x in s10[:8]]
    by = by_off - 0.45
    yaw = math.atan2(sy, cy)
    ex, ey = 0.08742 - bx, -0.43332 - by
    eyaw = math.atan2(math.sin(-math.pi / 2.0 - yaw), math.cos(-math.pi / 2.0 - yaw))
    el, ea, eg = 0.65 - lift, 0.05 - arm, 0.30 - 0.5 * (gl + gr)
    done = (
        math.hypot(ex, ey) < 0.004
        and abs(eyaw) < 0.006
        and abs(el) < 0.005
        and abs(ea) < 0.005
        and abs(eg) < 0.008
    )
    wx = float(np.clip(2.0 * ex, -0.15, 0.15))
    wy = float(np.clip(2.0 * ey, -0.15, 0.15))
    bvx = cy * wx + sy * wy
    bvy = -sy * wx + cy * wy
    vyaw = float(np.clip(2.5 * eyaw, -0.40, 0.40))
    a6 = np.array([
        np.clip(bvx / 0.30, -0.6, 0.6),
        np.clip(bvy / 0.30, -0.6, 0.6),
        np.clip(vyaw / 1.0, -0.5, 0.5),
        np.clip(8.0 * el, -0.6, 0.6),
        np.clip(8.0 * ea, -0.6, 0.6),
        np.clip(10.0 * eg, -0.8, 0.8),
    ], dtype=np.float32)
    return a6, done


def _onboard_counter_backup_step(s10: np.ndarray, start_bx: float) -> tuple[np.ndarray, bool]:
    bx, arm = float(s10[0]), float(s10[5])
    need_arm = arm > 0.035
    need_back = bx > max(0.55, start_bx - 0.18)
    if not need_arm and not need_back:
        return np.zeros(6, dtype=np.float32), True
    acmd = float(np.clip(8.0 * (0.02 - arm), -0.65, 0.0)) if need_arm else 0.0
    bvx = -0.35 if (not need_arm and need_back) else 0.0
    return np.array([bvx, 0.0, 0.0, 0.0, acmd, 0.0], dtype=np.float32), False


def _onboard_strain_guard(a6: np.ndarray, s10: np.ndarray, releasing: bool) -> tuple[np.ndarray, bool]:
    a = np.array(a6, dtype=np.float32, copy=True)
    bx = float(s10[0])
    lift = float(s10[4])
    arm = float(s10[5])
    grip_avg = 0.5 * (float(s10[6]) + float(s10[7]))
    sl, sr = float(s10[8]), float(s10[9])
    # disengage transport grip guard once lowered at counter or VLA commands release
    at_counter_lower = (bx > 0.72 and arm > 0.20 and lift < 0.56)
    if releasing or at_counter_lower or (bx > 0.55 and float(a[5]) > 0.02) or grip_avg > 0.34:
        return a, True
    smin, smax = min(sl, sr), max(sl, sr)
    if smax > 0.68:
        a[5] = float(np.clip(0.20 * (smax - 0.64), 0.0, 0.22))
    elif smin < 0.48:
        a[5] = float(np.clip(-0.35 * (0.54 - smin), -0.25, 0.0))
    else:
        a[5] = 0.0
    return a, False


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 20):
    if not frames:
        return
    try:
        import av
        out_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames[0].shape[:2]
        with av.open(str(out_path), mode="w") as container:
            stream = container.add_stream("libx264", rate=fps)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "23", "preset": "fast"}
            for rgb in frames:
                vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        print(f"SAVED_VIDEO: {out_path} ({len(frames)} frames)", flush=True)
    except Exception as exc:
        print(f"VIDEO_WARN ({out_path.name}): {exc}", flush=True)


def _compose_3cam(imgs: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([imgs["overview"], imgs["fridge"], imgs["wrist"]], axis=1)


def _render_cams(renderer, data, cams, opt, jpeg_parity: bool = True) -> dict[str, np.ndarray]:
    out = {}
    for cam in VLA4_CAMERAS:
        renderer.update_scene(data, camera=cams[cam], scene_option=opt)
        rgb = renderer.render().copy()
        out[cam] = jpeg_roundtrip_rgb(rgb, quality=JPEG_QUALITY) if jpeg_parity else rgb
    return out


def _ensure_case_mjb(case: dict, models_dir: Path, project_root: Path):
    import mujoco
    sh = case["shelf"]
    diam = int(case["diameter_mm"])
    mjb_path = models_dir / sh / "verified_retrieval_build" / f"bottle_{diam}mm.mjb"
    if mjb_path.exists():
        return
    import fridge3
    mjb_path.parent.mkdir(parents=True, exist_ok=True)
    m = fridge3.compile_model(float(diam), sh)
    mujoco.mj_saveModel(m, str(mjb_path), None)


def _make_direct_env_cloud(case: dict, models_dir: Path, project_root: Path, max_seconds: float):
    import mujoco
    import evaluate_household as eh
    from environment import DirectBottleEnv

    _ensure_case_mjb(case, models_dir, project_root)
    nom_build = project_root / "diameter_placement_v1" / "verified_retrieval_build"
    if not (nom_build / "build_report.json").exists():
        import fridge3
        from stretch_mobile_robot import MobileRobot
        from stretch_mobile_task_v3 import MobileTaskMonitorV3
        from placement_monitor import PlacementMonitor
        from test_stretch_motion import MotionAbort

        mjb_path = models_dir / case["shelf"] / "verified_retrieval_build" / f"bottle_{int(case['diameter_mm'])}mm.mjb"
        import gymnasium as gym
        env = object.__new__(DirectBottleEnv)
        gym.Env.__init__(env)
        env.project = project_root
        env.setup = project_root / "diameter_placement_v1"
        env.build = mjb_path.parent
        env.Robot, env.Monitor, env.Placement, env.MotionAbort = MobileRobot, MobileTaskMonitorV3, PlacementMonitor, MotionAbort
        env.diameters = (int(case["diameter_mm"]),)
        env.reset_mode, env.full_fraction = "full", 1.0
        env.max_seconds = float(max_seconds)
        env.positions = ((0.035, -1.41),)
        env.bank, env.starts = None, []
        env.record_dir = None
        env.render_mode = env.viewer = None
        env.robot = env.mon = env.placement = None
        env.current_diameter, env.episode_index = None, 0
        env.warnings, env.episodes = [], []
        env.closed, env.done = False, True
        env.previous_warning = mujoco.get_mju_user_warning()
        env.warning_callback = lambda msg: env.warnings.append({"message": str(msg)})
        mujoco.set_mju_user_warning(env.warning_callback)
        DirectBottleEnv._owner = env
        return env
    return eh.make_env(case, models_dir, max_seconds)


def eval_s1_s2(args):
    import mujoco
    _setup_sim_imports(args.project_root)
    import evaluate_household as eh
    from environment import NumericalInvalid
    from render import HEIGHT, WIDTH, camera_objects

    s1 = InProcessSmolVLA(args.skill1_ckpt, args.processor, args.device)
    s2 = InProcessSmolVLA(args.skill2_ckpt, args.processor, args.device)
    cases = build_eval_cases(args.region, "all_shelves", args.episodes, seed0=args.seed0)
    s1_prompts = STAGE4_GOALS["retrieve_hold"]["eval"]
    s2_prompts = S2_SKILL_PROMPTS["place_counter"]["eval"]

    t_all = time.time()
    rows = []
    for idx, case in enumerate(cases):
        t0 = time.time()
        env = _make_direct_env_cloud(case, args.models_dir, args.project_root, args.max_seconds)
        rend = None
        try:
            eh.reset(env, case)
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

            s1.reset()
            s2.reset()
            ho_det = OnboardRetrieveHandoffDetector(steady_steps=32, v_th=0.0008)
            p1 = s1_prompts[idx % len(s1_prompts)]
            p2 = s2_prompts[idx % len(s2_prompts)]

            mode = "skill1"
            queue = []
            done = False
            info = {}
            valid = True
            ho_step = None
            ho_valid_ret = False
            ever_grasp = False
            steps_s1 = 0
            s2_releasing = False

            while not done:
                s10 = vla4_proprio_state(robot)
                if mode == "skill1" and ho_det.update(s10):
                    mode = "skill2"
                    ho_step = steps_s1
                    ho_valid_ret = bool(env.retrieved)
                    queue = []
                    s2_releasing = False

                if not queue:
                    imgs = _render_cams(rend, robot.data, cams, opt, jpeg_parity=True)
                    if mode == "skill1":
                        queue = s1.act_chunk(s10, imgs, p1, steps=args.replan)
                    else:
                        queue = s2.act_chunk(s10, imgs, p2, steps=args.replan)

                a6 = queue.pop(0)
                if mode == "skill2" and args.onboard_strain_guard:
                    a6, s2_releasing = _onboard_strain_guard(a6, s10, s2_releasing)
                a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float32)
                try:
                    _, _, term, trunc, info = env.step(a9)
                except NumericalInvalid as exc:
                    valid = False
                    info = {"reason": f"NumericalInvalid: {exc}"}
                    break
                if mode == "skill1":
                    steps_s1 += 1
                    if steps_s1 >= 1200:
                        break
                fl, fr = env.mon.grip_forces
                if (fl > 0.5 and fr > 0.5) or env.mon.grasp_awarded:
                    ever_grasp = True
                done = bool(term or trunc)

            pf = info.get("peak_finger_force_N", [0.0, 0.0]) if info else [0.0, 0.0]
            peak_f = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
            over8_s = float(info.get("force_over8_seconds", 0.0)) if info else 0.0
            ret = bool(info.get("retrieval_achieved_in_full_episode", False) or info.get("retrieval_success", False) or env.retrieved)
            full_ok = bool(valid and info.get("full_task_success", False))
            drop = bool(info.get("drop", False) or (env.mon.dropped if env.mon else False))
            inc = (info.get("incidental_impulse_Ns", {}) if info else {}) or (env.mon.incidental_normal_impulse_Ns if env.mon else {}) or {}
            fix_imp = float(inc.get("robot_fixture", 0.0))
            rec = {
                "id": case["id"], "shelf": case["shelf"], "diameter_mm": int(case["diameter_mm"]),
                "valid": valid, "grasp": ever_grasp, "retrieved": ret,
                "handoff_fired": ho_step is not None, "handoff_valid_ret": ho_valid_ret,
                "handoff_step": ho_step, "full_task_success": full_ok, "dropped": drop,
                "clean_le8N": bool(full_ok and over8_s == 0.0),
                "peak_force_N": round(peak_f, 3), "force_over8_s": round(over8_s, 3),
                "fixture_impulse_Ns": round(fix_imp, 4),
                "steps": int(info.get("steps", steps_s1)), "reason": str(info.get("reason", "unknown")),
                "wall_s": round(time.time() - t0, 1),
            }
            rows.append(rec)
            print(
                f"[S1->S2 {idx+1:02d}/{len(cases):02d}] {rec['id']:17s} valid={int(valid)} ret={int(ret)} "
                f"HO={ho_step}({int(ho_valid_ret)}) FULL={int(full_ok)} drop={int(drop)} "
                f"F={rec['peak_force_N']:.2f}N >8s={rec['force_over8_s']:.2f} fix={rec['fixture_impulse_Ns']:.3f} ({rec['wall_s']}s)",
                flush=True,
            )
        finally:
            if rend is not None:
                rend.close()
            env.close()

    n = len(rows)
    per_shelf = {}
    for sh in ("lower", "middle", "upper"):
        sub = [r for r in rows if r["shelf"] == sh]
        if sub:
            per_shelf[sh] = {
                "n": len(sub),
                "retrieved": sum(1 for r in sub if r["retrieved"]),
                "full_task_success": sum(1 for r in sub if r["full_task_success"]),
                "clean_le8N": sum(1 for r in sub if r["clean_le8N"]),
            }
    summary = {
        "mode": "s1_s2",
        "onboard_strain_guard": bool(args.onboard_strain_guard),
        "episodes": n,
        "valid": sum(1 for r in rows if r["valid"]),
        "grasp": sum(1 for r in rows if r["grasp"]),
        "retrieved": sum(1 for r in rows if r["retrieved"]),
        "handoff_fired": sum(1 for r in rows if r["handoff_fired"]),
        "handoff_true_positive": sum(1 for r in rows if r["handoff_valid_ret"]),
        "full_task_success": sum(1 for r in rows if r["full_task_success"]),
        "full_task_rate": round(sum(1 for r in rows if r["full_task_success"]) / max(n, 1), 4),
        "clean_le8N": sum(1 for r in rows if r["clean_le8N"]),
        "median_peak_force_N": round(statistics.median(r["peak_force_N"] for r in rows), 2),
        "mean_fix_Ns": round(sum(r["fixture_impulse_Ns"] for r in rows) / max(n, 1), 4),
        "wall_min": round((time.time() - t_all) / 60.0, 2),
        "per_shelf": per_shelf,
    }
    print("S1->S2 SUMMARY:", json.dumps(summary, indent=2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2) + "\n")


def eval_door_and_chain(args):
    import mujoco
    _setup_sim_imports(args.project_root)
    from door_env import HingedFridgeEnv
    from render import HEIGHT, WIDTH, camera_objects

    init_cpu = bool(args.mode == "chain4" and args.low_vram)
    door_vla = InProcessSmolVLA(args.door_ckpt, args.processor, args.device, initial_cpu=init_cpu)
    s1_vla = InProcessSmolVLA(args.skill1_ckpt, args.processor, args.device, initial_cpu=init_cpu) if args.mode == "chain4" else None
    s2_vla = InProcessSmolVLA(args.skill2_ckpt, args.processor, args.device, initial_cpu=init_cpu) if args.mode == "chain4" else None
    planner = System2Planner(backend="symbolic")

    cases = build_eval_cases(args.region, "all_shelves", args.episodes, seed0=args.seed0)
    results = {}

    if args.mode == "door":
        for goal in ("open_fridge", "close_fridge"):
            rows = []
            saved_vids = 0
            prompts = S2_SKILL_PROMPTS[goal]["eval"]
            for idx, case in enumerate(cases):
                t0 = time.time()
                rng = np.random.default_rng(int(case["seed"]) + (111 if goal == "open_fridge" else 222))
                env = HingedFridgeEnv(args.project_root, case["shelf"], int(case["diameter_mm"]), goal=goal, max_seconds=42.0)
                rend = None
                try:
                    if goal == "open_fridge":
                        bpose = np.array([float(rng.uniform(-0.08, 0.26)), float(rng.uniform(-0.45, -0.10)), float(rng.uniform(-1.68, -1.44))])
                        jnts = np.array([0.68, 0.04, 0, 0, 0, 0.34])
                        ang0 = float(rng.uniform(0.0, 1.5))
                    else:
                        if idx % 2 == 0:
                            bpose = np.array([float(rng.uniform(0.60, 0.84)), float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.25, 0.25))])
                            jnts = np.array([0.70, 0.12, 0, 0, 0, 0.38])
                        else:
                            bpose = np.array([float(rng.uniform(-0.10, 0.26)), float(rng.uniform(-0.45, -0.10)), float(rng.uniform(-1.70, -1.40))])
                            jnts = np.array([0.68, 0.04, 0, 0, 0, 0.30])
                        ang0 = float(rng.uniform(85.0, 91.5))
                    s10 = env.reset(bottle_xy=tuple(case["bottle_xy"]), base_pose=bpose, joints=jnts, door_angle_deg=ang0)
                    m = env.robot.model
                    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
                    m.vis.quality.offsamples = 0
                    cams, _ = camera_objects(m, VLA4_CAMERAS)
                    opt = mujoco.MjvOption()
                    opt.sitegroup[:] = 0
                    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                    opt.geomgroup[5] = 1
                    rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

                    door_vla.reset()
                    instr = prompts[idx % len(prompts)]
                    queue = []
                    done = False
                    info = {}
                    rec_frames = [] if (args.record_video_dir is not None and saved_vids < 1) else None
                    while not done:
                        if not queue:
                            imgs = _render_cams(rend, env.robot.data, cams, opt, jpeg_parity=True)
                            if rec_frames is not None:
                                rec_frames.append(_compose_3cam(imgs))
                            queue = door_vla.act_chunk(s10, imgs, instr, steps=args.replan)
                        s10, done, info = env.step(queue.pop(0))
                    if rec_frames is not None and bool(info["success"]):
                        _write_mp4(rec_frames, args.record_video_dir / f"demo_{goal}_{case['id']}.mp4", fps=8)
                        saved_vids += 1
                    rec = {
                        "id": case["id"], "shelf": case["shelf"], "diameter_mm": int(case["diameter_mm"]),
                        "goal": goal, "success": bool(info["success"]),
                        "end_door_deg": info["door_angle_deg"], "bottle_tilt_deg": info["bottle_tilt_deg"],
                        "steps": info["steps"], "wall_s": round(time.time() - t0, 1),
                    }
                    rows.append(rec)
                    print(f"[DOOR {goal:12s} {idx+1:02d}/{len(cases):02d}] {rec['id']:17s} ok={int(rec['success'])} deg={rec['end_door_deg']:5.1f} steps={rec['steps']} ({rec['wall_s']}s)", flush=True)
                finally:
                    if rend is not None:
                        rend.close()
                    env.close()
            ok = sum(1 for r in rows if r["success"])
            results[goal] = {"episodes": len(rows), "success": ok, "rate": round(ok / max(len(rows), 1), 4), "rows": rows}
        print("DOOR EVAL SUMMARY:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in results.items()}, indent=2), flush=True)
    else:
        user_cmd = "Open the fridge, put the blue bottle upright on the counter, and close the fridge door."
        plan = planner.plan(user_cmd, SceneState(door_open=False, holding_bottle=False))
        assert plan.validated_skills == ["open_fridge", "retrieve_bottle", "place_counter", "close_fridge"]
        rows = []
        saved_vids = 0
        for idx, case in enumerate(cases):
            t0 = time.time()
            env = HingedFridgeEnv(args.project_root, case["shelf"], int(case["diameter_mm"]), goal="full_chain", max_seconds=200.0)
            rend = None
            try:
                s10 = env.reset(
                    bottle_xy=tuple(case["bottle_xy"]),
                    base_pose=np.array([0.08742, -0.43332, -math.pi / 2.0]),
                    joints=np.array([0.65, 0.05, 0, 0, 0, 0.30]),
                    door_angle_deg=0.0,
                )
                m = env.robot.model
                m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
                m.vis.quality.offsamples = 0
                cams, _ = camera_objects(m, VLA4_CAMERAS)
                opt = mujoco.MjvOption()
                opt.sitegroup[:] = 0
                opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                opt.geomgroup[5] = 1
                rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

                detectors = {
                    "open_fridge": OnboardDoorOpenDetector(steady_steps=16, v_th=0.0045),
                    "retrieve_bottle": OnboardRetrieveHandoffDetector(steady_steps=32, v_th=0.0008),
                    "place_counter": OnboardPlaceDoneDetector(dwell_steps=68),
                    "close_fridge": OnboardDoorCloseDetector(steady_steps=28, v_th=0.0022),
                }
                vlas = {
                    "open_fridge": door_vla,
                    "retrieve_bottle": s1_vla,
                    "place_counter": s2_vla,
                    "close_fridge": door_vla,
                }
                max_skill_steps = {"open_fridge": 760, "retrieve_bottle": 1150, "place_counter": 950, "close_fridge": 650}

                skill_idx = 0
                skill_steps = 0
                queue = []
                done = False
                valid = True
                info = {}
                s2_releasing = False
                active_vla = None
                rec_frames = [] if (args.record_video_dir is not None and saved_vids < 3) else None
                for v in set(vlas.values()):
                    v.reset()
                    if args.low_vram:
                        v.to("cpu")

                def _activate(sk: str):
                    nonlocal active_vla
                    target = vlas[sk]
                    if active_vla is target:
                        return
                    if args.low_vram and active_vla is not None:
                        active_vla.to("cpu")
                    if args.low_vram:
                        target.to(args.device)
                    target.reset()
                    active_vla = target

                _activate(plan.validated_skills[0])

                while not done and skill_idx < len(plan.validated_skills):
                    cur_skill = plan.validated_skills[skill_idx]
                    det = detectors[cur_skill]
                    if det.update(s10) or skill_steps >= max_skill_steps[cur_skill]:
                        print(
                            f"    [SKILL {cur_skill:15s}] steps={skill_steps:4d} trig={int(det.triggered)} "
                            f"bx={float(s10[0]):+.2f} by={float(s10[1]-0.45):+.2f} arm={float(s10[5]):.2f} "
                            f"door={float(info.get('door_angle_deg', 0.0)):4.1f} open={int(env.door_opened)} ret={int(env.retrieved)} place={int(env.placed)}",
                            flush=True,
                        )
                        if cur_skill == "open_fridge" and (det.triggered or det.saw_open_arc):
                            for tk in range(120):
                                a_trim, trimmed = _onboard_ready_trim_step(s10)
                                s10, done, info = env.step(a_trim)
                                if rec_frames is not None and tk % args.replan == 0:
                                    rec_frames.append(_compose_3cam(_render_cams(rend, env.robot.data, cams, opt, jpeg_parity=False)))
                                if trimmed or done:
                                    break
                        elif cur_skill == "retrieve_bottle" and not det.triggered:
                            break
                        elif cur_skill == "place_counter" and (det.triggered or det.opened_at_counter):
                            start_bx = float(s10[0])
                            for bk in range(110):
                                a_bak, backed = _onboard_counter_backup_step(s10, start_bx)
                                s10, done, info = env.step(a_bak)
                                if rec_frames is not None and bk % args.replan == 0:
                                    rec_frames.append(_compose_3cam(_render_cams(rend, env.robot.data, cams, opt, jpeg_parity=False)))
                                if backed or done:
                                    break
                            if not det.triggered and not done:
                                for dw in range(45):
                                    s10, done, info = env.step(np.zeros(6, dtype=np.float32))
                                    if rec_frames is not None and dw % args.replan == 0:
                                        rec_frames.append(_compose_3cam(_render_cams(rend, env.robot.data, cams, opt, jpeg_parity=False)))
                                    if done:
                                        break
                        skill_idx += 1
                        skill_steps = 0
                        queue = []
                        s2_releasing = False
                        if skill_idx >= len(plan.validated_skills) or done:
                            break
                        _activate(plan.validated_skills[skill_idx])
                        continue

                    if not queue:
                        imgs = _render_cams(rend, env.robot.data, cams, opt, jpeg_parity=True)
                        if rec_frames is not None:
                            rec_frames.append(_compose_3cam(imgs))
                        queue = vlas[cur_skill].act_chunk(s10, imgs, SKILL_INSTRUCTIONS[cur_skill], steps=args.replan)
                    a6 = queue.pop(0)
                    if cur_skill == "place_counter" and args.onboard_strain_guard:
                        a6, s2_releasing = _onboard_strain_guard(a6, s10, s2_releasing)
                    try:
                        s10, done, info = env.step(a6)
                    except Exception as exc:
                        valid = False
                        info = {"reason": f"MotionAbort: {exc}"}
                        break
                    skill_steps += 1
                    if env.mon.dropped:
                        break

                full4 = bool(valid and env.door_opened and env.retrieved and env.placed and env.door_closed)
                if rec_frames is not None and full4:
                    _write_mp4(rec_frames, args.record_video_dir / f"demo_chain4_{case['id']}.mp4", fps=8)
                    saved_vids += 1
                rec = {
                    "id": case["id"], "shelf": case["shelf"], "diameter_mm": int(case["diameter_mm"]),
                    "valid": valid,
                    "door_opened": bool(env.door_opened), "retrieved": bool(env.retrieved),
                    "placed": bool(env.placed), "door_closed": bool(env.door_closed),
                    "full_4skill_success": full4,
                    "dropped": bool(env.mon.dropped),
                    "steps": int(env.steps), "wall_s": round(time.time() - t0, 1),
                }
                rows.append(rec)
                print(
                    f"[CHAIN4 {idx+1:02d}/{len(cases):02d}] {rec['id']:17s} open={int(rec['door_opened'])} "
                    f"ret={int(rec['retrieved'])} place={int(rec['placed'])} close={int(rec['door_closed'])} "
                    f"ALL4={int(rec['full_4skill_success'])} steps={rec['steps']} ({rec['wall_s']}s)",
                    flush=True,
                )
            finally:
                if rend is not None:
                    rend.close()
                env.close()

        n = len(rows)
        results = {
            "mode": "chain4",
            "instruction": user_cmd,
            "plan": plan.validated_skills,
            "episodes": n,
            "door_opened": sum(1 for r in rows if r["door_opened"]),
            "retrieved": sum(1 for r in rows if r["retrieved"]),
            "placed": sum(1 for r in rows if r["placed"]),
            "door_closed": sum(1 for r in rows if r["door_closed"]),
            "full_4skill_success": sum(1 for r in rows if r["full_4skill_success"]),
            "full_4skill_rate": round(sum(1 for r in rows if r["full_4skill_success"]) / max(n, 1), 4),
            "rows": rows,
        }
        print("CHAIN4 SUMMARY:", json.dumps({k: v for k, v in results.items() if k != "rows"}, indent=2), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("s1_s2", "door", "chain4"), required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--skill1-ckpt", type=Path, default=None)
    p.add_argument("--skill2-ckpt", type=Path, default=None)
    p.add_argument("--door-ckpt", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--seed0", type=int, default=90000)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--max-seconds", type=float, default=110.0)
    p.add_argument("--onboard-strain-guard", action="store_true", help="Enable 100% onboard s10[6:10] tactile strain guard during Skill 2 transport")
    p.add_argument("--low-vram", action="store_true", help="Keep only active 450M skill on GPU during chain4 (safe for 8 GB laptop GPUs)")
    p.add_argument("--record-video-dir", type=Path, default=None, help="Optional directory to save 3-cam H.264 MP4 demo rollouts")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    if args.mode == "s1_s2":
        eval_s1_s2(args)
    else:
        eval_door_and_chain(args)


if __name__ == "__main__":
    main()
