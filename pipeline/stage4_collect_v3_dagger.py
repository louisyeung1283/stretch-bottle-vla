#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage4_vla_common import (
    BUCKET_V3_APPROACH,
    BUCKET_V3_BIFURCATION,
    BUCKET_V3_CARRY_LOWER,
    BUCKET_V3_CLOSE,
    BUCKET_V3_LIFT_EXTRACT,
    BUCKET_V3_RELEASE_WITHDRAW,
    JPEG_QUALITY,
    STAGE4_GOALS,
    VLA4_CAMERAS,
    encode_jpeg_rgb,
    jpeg_roundtrip_rgb,
    phase_names_to_buckets_v3,
    save_stage4_episode,
    vla4_proprio_state,
)


def _setup_sim_imports(project_root: Path):
    demos = project_root / "full_task_demos_v1"
    for p in (
        str(HERE),
        str(project_root / "full_sequence_rl_v1"),
        str(project_root / "diameter_placement_v1"),
        str(project_root),
        str(demos),
        str(demos / "spread_v1"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def _patch_placement_extension(env, target_ext: float) -> None:
    fn = env._post_action
    if fn.__closure__:
        for cell, var_name in zip(fn.__closure__, fn.__code__.co_freevars):
            if var_name == "placement_extension":
                cell.cell_contents = float(target_ext)
                return
    raise RuntimeError("Could not patch placement_extension in use_near_side_route closure!")


def _sync_carry_prepare_handoff(env) -> None:
    robot = env.robot
    gp, rot = robot.grasp_pose()
    bpos, _ = robot.bottle_pose()
    env.image_offset = (rot.T @ (bpos - gp)).astype(float).copy()
    env.image_offset_time = float(robot.data.time)
    env.retrieved = True
    env.released = False
    env.phase = "carry_prepare"
    env.base_goal = robot.base_pose().copy()
    env.joint_goal = robot.targets.copy()
    env.joint_goal[:5] = [0.75, 0.10, 0.0, 0.0, 0.0]
    env.stage_started = float(robot.data.time)
    env.stable = 0


def _sync_counter_direct_align_handoff(env, target_ext: float) -> None:
    robot = env.robot
    gp, rot = robot.grasp_pose()
    bpos, _ = robot.bottle_pose()
    env.image_offset = (rot.T @ (bpos - gp)).astype(float).copy()
    env.image_offset_time = float(robot.data.time)
    env.retrieved = True
    env.released = False
    env.phase = "extend"
    bp = robot.base_pose().copy()
    env.base_goal = np.array([bp[0], bp[1], 0.0], dtype=float)
    env.joint_goal = robot.targets.copy()
    env.joint_goal[:5] = [0.75, float(target_ext), 0.0, 0.0, 0.0]
    env.stage_started = float(robot.data.time)
    env.stable = 0


def _make_renderer(robot):
    import mujoco
    from render import HEIGHT, WIDTH, camera_objects
    m = robot.model
    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
    m.vis.quality.offsamples = 0
    cams, _ = camera_objects(m, VLA4_CAMERAS)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
    opt.geomgroup[5] = 1
    rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
    return rend, cams, opt


def _gentle_step_to(env, robot, target_bx, target_by, target_yaw, target_lift, target_arm, max_steps=160) -> bool:
    from contract import DT
    for _ in range(max_steps):
        bp = robot.base_pose()
        aj = robot.actual_joints()
        err_x = target_bx - bp[0]
        err_y = target_by - bp[1]
        err_yaw = float(np.arctan2(np.sin(target_yaw - bp[2]), np.cos(target_yaw - bp[2])))
        err_lift = target_lift - aj[0]
        err_arm = target_arm - aj[1]
        if (abs(err_x) < 0.008 and abs(err_y) < 0.008 and abs(err_yaw) < 0.02
                and abs(err_lift) < 0.008 and abs(err_arm) < 0.008):
            return True
        world = np.clip([1.4 * err_x, 1.4 * err_y, 1.2 * err_yaw], [-0.07, -0.07, -0.18], [0.07, 0.07, 0.18])
        vel = robot.world_velocity_to_body(world)
        goal = robot.targets.copy()
        goal[0] = target_lift
        goal[1] = target_arm
        goal[2:5] = 0.0
        rates = np.array([0.04, 0.06, 0.2, 0.2, 0.2, 0.05])
        delta = np.clip(goal - robot.targets, -rates * DT, rates * DT)
        fmax = float(np.max(env.raw.monitor.grip_forces))
        if fmax > 6.6:
            delta[5] = float(np.clip(0.0003 * (fmax - 6.0), 0.0, 0.0008))
        elif fmax < 4.5:
            delta[5] = -0.0002
        else:
            delta[5] = 0.0
        targets = np.clip(robot.targets + delta, env.raw.target_low, env.raw.target_high)
        robot.step(vel, targets, DT, substep_callback=env._post_callback)
        if env.raw.monitor.dropped or float(np.max(env.raw.monitor.grip_forces)) > 7.9:
            return False
    return not env.raw.monitor.dropped and float(np.max(env.raw.monitor.grip_forces)) <= 7.9


def _record_teacher_tail(env, rend, cams, opt, max_steps=2600):
    from contract import DT, executed_action
    robot = env.robot
    original_step = robot.step
    captured = []

    def cap_step(velocity, targets, dt=DT, substep_callback=None):
        captured.append((np.asarray(velocity).copy(), robot.targets.copy(), np.asarray(targets).copy()))
        return original_step(velocity, targets, dt, substep_callback=substep_callback)

    robot.step = cap_step
    states_rec, acts_rec, phases_rec = [], [], []
    cam_jpegs = {c: [] for c in VLA4_CAMERAS}
    info = {}
    try:
        for _ in range(max_steps):
            ph = env.phase if env.phase != "pickup" else ("pickup/" + env.context.phase)
            s10 = vla4_proprio_state(robot)
            f_jpegs = {}
            for c in VLA4_CAMERAS:
                rend.update_scene(robot.data, camera=cams[c], scene_option=opt)
                f_jpegs[c] = encode_jpeg_rgb(rend.render(), quality=JPEG_QUALITY)
            captured.clear()
            _, _, term, trunc, info = env.step(np.zeros(9, dtype=np.float32))
            if captured:
                vel, prev_tgt, tgt = captured[0]
                a9 = executed_action(vel, prev_tgt, tgt)
                states_rec.append(s10)
                acts_rec.append(a9[[0, 1, 2, 3, 4, 8]].astype(np.float32))
                phases_rec.append(ph)
                for c in VLA4_CAMERAS:
                    cam_jpegs[c].append(f_jpegs[c])
            if term or trunc:
                break
    finally:
        robot.step = original_step
    return states_rec, acts_rec, phases_rec, cam_jpegs, info


def _cpu_dagger_worker(worker_args):
    shard_id, specs, out_dir_str, models_dir_str, region_path_str, project_root_str = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    _setup_sim_imports(Path(project_root_str))
    from collect_spread import sample_case
    from contract import DT, executed_action
    from wide_teacher import make_wide_teacher

    out_dir = Path(out_dir_str)
    models_root = Path(models_dir_str).parent
    region = json.loads(Path(region_path_str).read_text())
    results = []

    for mode, slot_idx, target_shelf, seed_base in specs:
        ep_name = f"dag_{mode}_{slot_idx:04d}_{target_shelf}"
        dst = out_dir / ep_name
        if (dst / "meta.json").exists():
            results.append((ep_name, True, "skipped"))
            continue

        accepted = False
        last_reason = "no_attempt"
        for attempt in range(10):
            seed = seed_base + attempt * 97
            rng = np.random.default_rng(seed + 17)
            c = None
            for k in range(50):
                cand = sample_case(seed + k, region, 85000)
                if cand["shelf"] == target_shelf:
                    c = cand
                    break
            assert c is not None
            c["id"] = f"{ep_name}_a{attempt}"
            c["seed"] = seed
            target_ext = float(rng.uniform(0.20, 0.34))

            env = make_wide_teacher(c, models_root, open_target=0.40, vary_standoff=True)
            _patch_placement_extension(env, target_ext)
            rend = None
            try:
                env.reset(seed=seed, options={"bottle_xy": c["bottle_xy"]})
                robot = env.robot
                rend, cams, opt = _make_renderer(robot)

                if mode == "a1_ghost":
                    reached_cp = False
                    for _ in range(1600):
                        _, _, term, trunc, info = env.step(np.zeros(9, dtype=np.float32))
                        if env.phase == "carry_prepare":
                            reached_cp = True
                            break
                        if term or trunc:
                            break
                    if not reached_cp or env.force_over8 > 0.0:
                        last_reason = f"pre_cp_fail(cp={reached_cp},o8={env.force_over8:.3f})"
                        continue

                    bp = robot.base_pose()
                    aj = robot.actual_joints()
                    if slot_idx % 2 == 0:
                        t_arm = float(rng.uniform(0.00, 0.03))
                        t_by = float(rng.uniform(-0.25, 0.00))
                        t_lift = float(aj[0])
                        subtag = "ghost_arm0"
                    else:
                        t_arm = float(rng.uniform(0.02, 0.06))
                        t_by = float(rng.uniform(-0.36, -0.20))
                        t_lift = float(rng.uniform(0.72, 0.78))
                        subtag = "post_cp_stall"

                    ok_pert = _gentle_step_to(env, robot, float(bp[0]), t_by, float(bp[2]), t_lift, t_arm, max_steps=180)
                    if not ok_pert or env.force_over8 > 0.0:
                        last_reason = f"pert_fail(ok={ok_pert},o8={env.force_over8:.3f})"
                        continue

                    env.force_over8 = 0.0
                    _sync_carry_prepare_handoff(env)
                    st_rec, ac_rec, ph_rec, cam_jpegs, info = _record_teacher_tail(env, rend, cams, opt)
                    source_tag = "stage4_v3_post_ret_dagger"

                elif mode == "b1_slip":
                    reached_ext = False
                    ext_ticks = 0
                    for _ in range(1400):
                        _, _, term, trunc, info = env.step(np.zeros(9, dtype=np.float32))
                        if env.phase == "pickup" and env.context.phase == "extract":
                            ext_ticks += 1
                            if ext_ticks >= 15:
                                reached_ext = True
                                break
                        if term or trunc or env.phase != "pickup":
                            break
                    if not reached_ext or env.force_over8 > 0.0:
                        last_reason = f"pre_ext_fail(ext={reached_ext},o8={env.force_over8:.3f})"
                        continue

                    dipped = False
                    for _ in range(30):
                        fmax = float(np.max(env.raw.monitor.grip_forces))
                        if fmax <= 3.6:
                            dipped = fmax >= 1.5
                            break
                        targets = robot.targets.copy()
                        targets[5] = float(np.clip(targets[5] + 0.00045, env.raw.target_low[5], env.raw.target_high[5]))
                        robot.step(np.zeros(3), targets, DT, substep_callback=env._post_callback)
                        if env.raw.monitor.dropped:
                            break
                    if not dipped or env.raw.monitor.dropped:
                        last_reason = "dip_fail"
                        continue

                    env.force_over8 = 0.0
                    st_rec, ac_rec, ph_rec = [], [], []
                    cam_jpegs = {c_name: [] for c_name in VLA4_CAMERAS}
                    regrip_ok = True
                    for _ in range(25):
                        fmax = float(np.max(env.raw.monitor.grip_forces))
                        s10 = vla4_proprio_state(robot)
                        f_jpegs = {}
                        for c_name in VLA4_CAMERAS:
                            rend.update_scene(robot.data, camera=cams[c_name], scene_option=opt)
                            f_jpegs[c_name] = encode_jpeg_rgb(rend.render(), quality=JPEG_QUALITY)
                        prev_tgt = robot.targets.copy()
                        tgt = prev_tgt.copy()
                        if fmax < 5.6:
                            dg = -float(np.clip(0.00025 * (6.2 - fmax), 0.0001, 0.00055))
                        elif fmax > 6.8:
                            dg = float(np.clip(0.00025 * (fmax - 6.2), 0.0, 0.0004))
                        else:
                            dg = 0.0
                        tgt[5] = float(np.clip(prev_tgt[5] + dg, env.raw.target_low[5], env.raw.target_high[5]))
                        robot.step(np.zeros(3), tgt, DT, substep_callback=env._post_callback)
                        a9 = executed_action(np.zeros(3), prev_tgt, tgt)
                        st_rec.append(s10)
                        ac_rec.append(a9[[0, 1, 2, 3, 4, 8]].astype(np.float32))
                        ph_rec.append("pickup/lift")
                        for c_name in VLA4_CAMERAS:
                            cam_jpegs[c_name].append(f_jpegs[c_name])
                        if env.raw.monitor.dropped or float(np.max(env.raw.monitor.grip_forces)) > 7.9:
                            regrip_ok = False
                            break
                        if fmax >= 5.6:
                            break
                    if not regrip_ok:
                        last_reason = "regrip_fail"
                        continue

                    st2, ac2, ph2, cj2, info = _record_teacher_tail(env, rend, cams, opt)
                    for i_f, ph_s in enumerate(ph2):
                        if ph_s == "pickup/hold":
                            continue
                        st_rec.append(st2[i_f])
                        ac_rec.append(ac2[i_f])
                        ph_rec.append(ph_s)
                        for c_name in VLA4_CAMERAS:
                            cam_jpegs[c_name].append(cj2[c_name][i_f])
                    source_tag = "stage4_v3_onpolicy_dagger"
                    subtag = "slip_catch_regrip"

                elif mode == "b2_counter":
                    reached_ext = False
                    for _ in range(2200):
                        _, _, term, trunc, info = env.step(np.zeros(9, dtype=np.float32))
                        if env.phase == "extend":
                            reached_ext = True
                            break
                        if term or trunc:
                            break
                    if not reached_ext or env.force_over8 > 0.0:
                        last_reason = f"pre_cnt_ext_fail(ext={reached_ext},o8={env.force_over8:.3f})"
                        continue

                    bp = robot.base_pose()
                    aj = robot.actual_joints()
                    t_bx = float(np.clip(bp[0] + rng.uniform(-0.08, 0.05), 0.66, 0.88))
                    t_by = float(np.clip(bp[1] + rng.uniform(-0.10, 0.10), -0.30, 0.10))
                    t_yaw = float(bp[2] + rng.uniform(-0.10, 0.10))
                    t_arm = float(rng.uniform(0.08, 0.24))
                    ok_pert = _gentle_step_to(env, robot, t_bx, t_by, t_yaw, float(aj[0]), t_arm, max_steps=140)
                    if not ok_pert or env.force_over8 > 0.0:
                        last_reason = f"cnt_pert_fail(ok={ok_pert},o8={env.force_over8:.3f})"
                        continue

                    env.force_over8 = 0.0
                    gp, rot = robot.grasp_pose()
                    bpos, _ = robot.bottle_pose()
                    dx_need = float(1.5 - bpos[0])
                    new_ext = float(np.clip(robot.actual_joints()[1] + dx_need, 0.18, 0.36))
                    _sync_counter_direct_align_handoff(env, new_ext)
                    st_rec, ac_rec, ph_rec, cam_jpegs, info = _record_teacher_tail(env, rend, cams, opt, max_steps=1400)
                    source_tag = "stage4_v3_onpolicy_dagger"
                    subtag = "counter_direct_align"
                else:
                    raise ValueError(f"Unknown CPU mode: {mode}")

                full_ok = bool(info.get("full_task_success", False))
                over8_s = float(info.get("force_over8_seconds", 1.0))
                dropped = bool(info.get("drop", False) or env.raw.monitor.dropped)
                fix_imp = float(getattr(env.raw.monitor, "incidental_normal_impulse_Ns", {}).get("robot_fixture", 0.0))
                if full_ok and not dropped and over8_s == 0.0 and fix_imp <= 0.05 and len(st_rec) >= 80:
                    st_arr = np.asarray(st_rec, dtype=np.float32)
                    ac_arr = np.asarray(ac_rec, dtype=np.float32)
                    ph_arr = np.asarray(ph_rec, dtype=object)
                    buckets, contact = phase_names_to_buckets_v3(ph_arr, goal_id="place_counter")
                    max_da = float(np.abs(np.diff(ac_arr, axis=0)).max()) if len(ac_arr) > 1 else 0.0
                    pf = info.get("peak_finger_force_N", [0.0, 0.0])
                    peak_f = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
                    meta = dict(
                        case=c,
                        accepted=True,
                        schema="stage4_vla_episode_v3",
                        goal_id="place_counter",
                        source=source_tag,
                        dagger_submode=subtag,
                        placement_extension=round(float(target_ext), 4),
                        is_backoff=False,
                        retrieved=True,
                        full_task_success=True,
                        dropped=False,
                        peak_force_N=round(peak_f, 3),
                        force_over8_s=0.0,
                        fixture_impulse_Ns=round(fix_imp, 4),
                        max_action_step_delta=round(max_da, 3),
                    )
                    save_stage4_episode(dst, meta, st_arr, ac_arr, contact, buckets, cam_jpegs=cam_jpegs)
                    results.append((ep_name, True, f"{subtag} fr={len(st_arr)} F={peak_f:.1f}N fix={fix_imp:.3f} max_da={max_da:.2f}"))
                    accepted = True
                    break
                else:
                    last_reason = f"reject(full={full_ok},o8={over8_s:.3f},drop={dropped},fix={fix_imp:.3f},fr={len(st_rec)},r={info.get('reason')})"
            except Exception as exc:
                last_reason = f"exc:{exc}"
            finally:
                if rend is not None:
                    rend.close()
                env.close()

        if not accepted:
            results.append((ep_name, False, last_reason))
    return results


def _collect_live_onpolicy_dagger(
    model_dir: Path,
    processor: Path,
    policy_python: Path,
    models_dir: Path,
    region_path: Path,
    project_root: Path,
    out_dir: Path,
    target_eps: int,
    seed0: int,
    replan: int,
) -> int:
    _setup_sim_imports(project_root)
    import mujoco
    from collect_spread import sample_case
    import evaluate_household as eh
    from stage4_eval_vla import _ask, _receive
    from wide_teacher import make_wide_teacher

    models_root = models_dir.parent
    region = json.loads(region_path.read_text())
    cases = []
    for i in range(max(target_eps * 3, 36)):
        sh_tgt = ("lower", "middle", "upper")[i % 3]
        for k in range(60):
            cand = sample_case(seed0 + i * 97 + k, region, seed0)
            if cand["shelf"] == sh_tgt:
                cand["id"] = f"live_{i:03d}_{sh_tgt}_{cand['diameter_mm']}mm"
                cand["seed"] = seed0 + i * 97 + k
                cases.append(cand)
                break
    ckpt = model_dir.resolve()
    if (ckpt / "pretrained_model").is_dir():
        ckpt = ckpt / "pretrained_model"

    ok = 0
    with tempfile.TemporaryDirectory() as td:
        obs_p = Path(td) / "obs.npz"
        worker = subprocess.Popen(
            [str(policy_python), str(HERE / "stage4_vla_worker.py"), str(ckpt), str(processor.resolve()), str(obs_p)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        try:
            assert _receive(worker).get("ready")
            for idx, c in enumerate(cases):
                if ok >= target_eps:
                    break
                ep_name = f"dag_live_{idx:04d}_{c['shelf']}"
                dst = out_dir / ep_name
                if (dst / "meta.json").exists():
                    ok += 1
                    continue

                instr = STAGE4_GOALS["place_counter"]["train"][idx % len(STAGE4_GOALS["place_counter"]["train"])]
                env_vla = eh.make_env(c, models_dir, 90.0)
                rend_vla = None
                trigger_kind = None
                snap = None
                try:
                    eh.reset(env_vla, c)
                    _ask(worker, {"seed": int(c["seed"]), "instruction": instr})
                    robot = env_vla.robot
                    rend_vla, cams, opt = _make_renderer(robot)
                    q = []
                    hist_xy = []
                    hist_lift = []
                    for step_i in range(1700):
                        if not q:
                            pl = {"state": vla4_proprio_state(robot)}
                            for cam in VLA4_CAMERAS:
                                rend_vla.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                                pl[cam] = jpeg_roundtrip_rgb(rend_vla.render().copy(), quality=JPEG_QUALITY)
                            np.savez(obs_p, **pl)
                            q = _ask(worker, {"steps": replan, "instruction": instr})["actions"]
                        a6 = np.clip(np.asarray(q.pop(0), dtype=np.float32), -1.0, 1.0)
                        a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float32)
                        _, _, term, trunc, info = env_vla.step(a9)
                        if term or trunc or env_vla.mon.dropped:
                            break
                        bp = robot.base_pose()
                        aj = robot.actual_joints()
                        fmax = float(np.max(env_vla.mon.grip_forces))
                        hist_xy.append(bp[:2].copy())
                        hist_lift.append(float(aj[0]))
                        if env_vla.retrieved and fmax <= 7.8:
                            stalled = (
                                len(hist_xy) >= 25
                                and float(np.linalg.norm(hist_xy[-1] - hist_xy[-25])) < 0.015
                                and abs(hist_lift[-1] - hist_lift[-25]) < 0.01
                            )
                            if np.sin(bp[2]) < -0.65 and (aj[1] < 0.042 or bp[1] > -0.25 or stalled):
                                trigger_kind = "live_post_ret_stall"
                                snap = (robot.data.qpos.copy(), robot.data.qvel.copy(), robot.targets.copy())
                                break
                            if np.cos(bp[2]) > 0.70 and bp[0] > 0.58 and stalled:
                                trigger_kind = "live_counter_stall"
                                snap = (robot.data.qpos.copy(), robot.data.qvel.copy(), robot.targets.copy())
                                break
                finally:
                    if rend_vla is not None:
                        rend_vla.close()
                    env_vla.close()

                if snap is None:
                    print(json.dumps({"live_dagger": ep_name, "ok": False, "info": "no_trigger_or_dropped"}), flush=True)
                    continue

                rng = np.random.default_rng(int(c["seed"]) + 77)
                target_ext = float(rng.uniform(0.20, 0.34))
                env_t = make_wide_teacher(c, models_root, open_target=0.40, vary_standoff=True)
                _patch_placement_extension(env_t, target_ext)
                rend_t = None
                try:
                    env_t.reset(seed=int(c["seed"]), options={"bottle_xy": c["bottle_xy"]})
                    r_t = env_t.robot
                    r_t.data.qpos[:] = snap[0]
                    r_t.data.qvel[:] = snap[1]
                    r_t.targets[:] = snap[2]
                    mujoco.mj_forward(r_t.model, r_t.data)
                    env_t.raw.monitor.check(r_t.data)
                    env_t.force_over8 = 0.0
                    rend_t, cams_t, opt_t = _make_renderer(r_t)
                    if trigger_kind == "live_post_ret_stall":
                        _sync_carry_prepare_handoff(env_t)
                        source_tag = "stage4_v3_post_ret_dagger"
                    else:
                        bpos, _ = r_t.bottle_pose()
                        new_ext = float(np.clip(r_t.actual_joints()[1] + (1.5 - bpos[0]), 0.18, 0.36))
                        _sync_counter_direct_align_handoff(env_t, new_ext)
                        source_tag = "stage4_v3_onpolicy_dagger"

                    st_rec, ac_rec, ph_rec, cam_jpegs, info = _record_teacher_tail(env_t, rend_t, cams_t, opt_t)
                    full_ok = bool(info.get("full_task_success", False))
                    over8_s = float(info.get("force_over8_seconds", 1.0))
                    dropped = bool(info.get("drop", False) or env_t.raw.monitor.dropped)
                    fix_imp = float(getattr(env_t.raw.monitor, "incidental_normal_impulse_Ns", {}).get("robot_fixture", 0.0))
                    if full_ok and not dropped and over8_s == 0.0 and fix_imp <= 0.05 and len(st_rec) >= 80:
                        st_arr = np.asarray(st_rec, dtype=np.float32)
                        ac_arr = np.asarray(ac_rec, dtype=np.float32)
                        ph_arr = np.asarray(ph_rec, dtype=object)
                        buckets, contact = phase_names_to_buckets_v3(ph_arr, goal_id="place_counter")
                        pf = info.get("peak_finger_force_N", [0.0, 0.0])
                        peak_f = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
                        meta = dict(
                            case=c, accepted=True, schema="stage4_vla_episode_v3",
                            goal_id="place_counter", source=source_tag, dagger_submode=trigger_kind,
                            placement_extension=round(target_ext, 4), is_backoff=False,
                            retrieved=True, full_task_success=True, dropped=False,
                            peak_force_N=round(peak_f, 3), force_over8_s=0.0, fixture_impulse_Ns=round(fix_imp, 4),
                        )
                        save_stage4_episode(dst, meta, st_arr, ac_arr, contact, buckets, cam_jpegs=cam_jpegs)
                        ok += 1
                        print(json.dumps({"live_dagger": ep_name, "ok": True, "info": f"{trigger_kind} fr={len(st_arr)} F={peak_f:.1f}N fix={fix_imp:.3f}"}), flush=True)
                    else:
                        print(json.dumps({"live_dagger": ep_name, "ok": False, "info": f"{trigger_kind} reject(full={full_ok},o8={over8_s:.3f},drop={dropped},fix={fix_imp:.3f})"}), flush=True)
                except Exception as exc:
                    print(json.dumps({"live_dagger": ep_name, "ok": False, "info": f"exc:{exc}"}), flush=True)
                finally:
                    if rend_t is not None:
                        rend_t.close()
                    env_t.close()
        finally:
            worker.stdin.close()
            worker.wait(timeout=10)
    return ok


def verify_dagger_dir(out_dir: Path) -> dict:
    by_src, by_sub, by_shelf = Counter(), Counter(), Counter()
    total_frames = over8 = bad_cnt = 0
    bad = []
    for mp in sorted(out_dir.glob("*/meta.json")):
        ep = mp.parent
        m = json.loads(mp.read_text())
        if not m.get("accepted"):
            continue
        if float(m.get("force_over8_s", 1.0)) != 0.0 or float(m.get("fixture_impulse_Ns", 1.0)) > 0.05:
            over8 += 1
        with np.load(ep / "traj.npz", allow_pickle=False) as z:
            st, ac = z["state"], z["action"]
            if st.shape[1] != 10 or ac.shape[1] != 6 or not np.isfinite(st).all() or not np.isfinite(ac).all():
                bad.append(ep.name)
                continue
            for c in VLA4_CAMERAS:
                if int(z[f"off_{c}"][-1]) != (ep / f"cam_{c}.bin").stat().st_size:
                    bad.append(f"{ep.name}:{c}")
                    break
            total_frames += len(st)
            by_src[m.get("source", "unk")] += 1
            by_sub[m.get("dagger_submode", "unk")] += 1
            by_shelf[m["case"]["shelf"]] += 1
    manifest = {
        "schema": "stage4_dataset_manifest_v3_dagger",
        "episodes_total": int(sum(by_src.values())),
        "total_frames": int(total_frames),
        "by_source": dict(by_src),
        "by_submode": dict(by_sub),
        "by_shelf": dict(by_shelf),
        "over8_or_fixture_violations": int(over8),
        "bad_episodes": bad,
        "verified_ok": bool(len(bad) == 0 and over8 == 0 and sum(by_src.values()) > 0),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    if not manifest["verified_ok"]:
        raise SystemExit("DAgger verification FAILED!")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--a1-per-shelf", type=int, default=8, help="Ghost/stall perturbed recoveries per shelf (3*8=24)")
    p.add_argument("--b1-per-shelf", type=int, default=7, help="Slip-catch re-grip recoveries per shelf (3*7=21)")
    p.add_argument("--b2-per-shelf", type=int, default=5, help="Counter direct-align recoveries per shelf (3*5=15)")
    p.add_argument("--live-target", type=int, default=0, help="Live step_004000_ema on-policy takeovers")
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--processor", type=Path, default=None)
    p.add_argument("--policy-python", type=Path, default=None)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--unit-test", action="store_true", help="Run 1/shelf (3 eps) per CPU generator to verify handoffs")
    args = p.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    a1_n = 1 if args.unit_test else args.a1_per_shelf
    b1_n = 1 if args.unit_test else args.b1_per_shelf
    b2_n = 1 if args.unit_test else args.b2_per_shelf

    specs = []
    idx = 0
    for mode, n_sh, s_off in (("a1_ghost", a1_n, 85000), ("b1_slip", b1_n, 86000), ("b2_counter", b2_n, 87000)):
        for sh in ("lower", "middle", "upper"):
            for k in range(n_sh):
                specs.append((mode, idx, sh, s_off + idx * 193))
                idx += 1

    if specs:
        t0 = time.time()
        shards = [specs[w::args.workers] for w in range(args.workers)]
        print(json.dumps({"cpu_dagger_start": {"total_specs": len(specs), "workers": args.workers, "unit_test": args.unit_test}}), flush=True)
        ok = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(_cpu_dagger_worker, (w, sh_sp, str(out), str(args.models_dir.resolve()), str(args.region.resolve()), str(args.project_root.resolve())))
                for w, sh_sp in enumerate(shards) if sh_sp
            ]
            for fut in as_completed(futs):
                for nm, good, msg in fut.result():
                    if good:
                        ok += 1
                    print(json.dumps({"cpu_dagger": nm, "ok": good, "info": msg}), flush=True)
        print(json.dumps({"cpu_dagger_done": {"ok": ok, "target": len(specs), "wall_min": round((time.time() - t0) / 60.0, 2)}}), flush=True)

    if args.live_target > 0 and not args.unit_test:
        assert args.model_dir and args.processor and args.policy_python
        _collect_live_onpolicy_dagger(
            args.model_dir, args.processor, args.policy_python,
            args.models_dir.resolve(), args.region.resolve(), args.project_root.resolve(),
            out, args.live_target, seed0=88000, replan=args.replan,
        )

    verify_dagger_dir(out)


if __name__ == "__main__":
    main()
