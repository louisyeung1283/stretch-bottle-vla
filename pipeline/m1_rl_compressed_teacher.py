#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import torch as th
from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage2_gate0_bc_ppo import custom_ppo_objects
from stage2_rl_env import ACT_DIM, BASE_SCALE, DT, OBS_DIM, SHELF_TOPS, TARGET_RATE
from stage4_vla_common import (
    JPEG_QUALITY,
    VLA4_CAMERAS,
    encode_jpeg_rgb,
    vla4_proprio_state,
)
from train_stage2a_rl import build_eval_cases

DEFAULT_PROJECT_ROOT = Path.home() / "ros2_projects/stretch4_mujoco/mobile_bc_teaching_v1"
DEFAULT_MODELS_DIR = DEFAULT_PROJECT_ROOT / "full_task_demos_v1/outputs/spread_v1/demos/models"
DEFAULT_REGION_PATH = DEFAULT_PROJECT_ROOT / "full_task_demos_v1/outputs/spread_v1/region.json"
DEFAULT_BC_MODEL = Path.home() / "ros2_projects/stretch4-hierarchical-vla/outputs/stage2a_v3b_gate0_all3/bc_model.zip"
DEFAULT_RL_MODEL = Path.home() / "ros2_projects/stretch4-hierarchical-vla/outputs/stage2a_v3b_contact_res_ppo_all3_polish/final_model.zip"
DEFAULT_ALPHA = np.array([0.08, 0.08, 0.04, 0.60, 0.60, 0.50], dtype=np.float32)

MARKER_XY = np.array([1.5, 0.0], dtype=np.float64)
TABLE_TOP_Z = 0.720
JOINT_NAMES = ("lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll",
               "gripper_left_finger", "gripper_right_finger")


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


def build_obs36(robot, mon, shelf: str, diameter_mm: int) -> np.ndarray:
    m, d = robot.model, robot.data
    pose = robot.base_pose()
    bv = np.zeros(6)
    bv_obj = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, robot.base_body, bv, 1)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, robot.bottle_body, bv_obj, 0)

    actual = robot.actual_joints()
    qv = [
        sum(c * d.qvel[m.jnt_dofadr[j]] for j, c in zip(robot.maps[n].joints, robot.maps[n].coefficients))
        for n in JOINT_NAMES
    ]
    lift_q, arm_q = float(actual[0]), float(actual[1])
    grip_l, grip_r = float(actual[5]), float(actual[6])
    grip_avg = 0.5 * (grip_l + grip_r)
    grip_tgt = float(robot.targets[5])
    defl_l = (grip_l - grip_tgt) / 0.002
    defl_r = (grip_r - grip_tgt) / 0.002

    gp, _ = robot.grasp_pose()
    bp, _ = robot.bottle_pose()
    rel_w = bp - gp
    c, s = np.cos(pose[2]), np.sin(pose[2])
    rel_base = np.array([c * rel_w[0] + s * rel_w[1], -s * rel_w[0] + c * rel_w[1], rel_w[2]], dtype=np.float64)
    dist = float(np.linalg.norm(rel_w))

    shelf_top = SHELF_TOPS[shelf]
    clear_z = float(mon.lower[2] - mon.shelf)
    clear_y = float(mon.lower[1] - mon.front)
    gf = mon.grip_forces
    bilateral = float(np.all(gf > 0.5))
    hold_prog = float(np.clip(mon.stable_hold_seconds / mon.REQUIRED_STABLE_HOLD, 0.0, 1.0))
    fix_f = float(mon.incidental_normal_force_N.get("robot_fixture", 0.0))
    dyaw = float(np.arctan2(np.sin(pose[2] + np.pi / 2.0), np.cos(pose[2] + np.pi / 2.0)))

    obs = np.array(
        [
            pose[0] / 0.5, (pose[1] + 0.45) / 0.5, dyaw / 0.5, np.cos(dyaw) - 1.0,
            bv[3] / 0.3, bv[4] / 0.3, bv[2] / 1.0,
            lift_q, arm_q / 0.5, grip_avg / 0.4, defl_l, defl_r,
            qv[0] / 0.1, qv[1] / 0.1, 0.5 * (qv[5] + qv[6]) / 0.05,
            float(robot.targets[0]), float(robot.targets[1]) / 0.5, grip_tgt / 0.4,
            rel_base[0] / 0.5, rel_base[1] / 0.5, rel_base[2] / 0.5, dist,
            clear_z / 0.05, clear_y / 0.5,
            (float(diameter_mm) - 60.0) / 10.0, shelf_top,
            bv_obj[3] / 0.1, bv_obj[4] / 0.1, bv_obj[5] / 0.1,
            float(gf[0]) / 8.0, float(gf[1]) / 8.0,
            bilateral, float(mon.held), float(mon.grasp_awarded), hold_prog,
            min(fix_f / 20.0, 2.0),
        ],
        dtype=np.float32,
    )
    return np.clip(obs, -10.0, 10.0)


def _in_contact_phase(obs_36: np.ndarray) -> bool:
    return bool(
        obs_36[21] < 0.08
        or obs_36[29] > 0.025
        or obs_36[30] > 0.025
        or obs_36[32] > 0.5
        or obs_36[33] > 0.5
    )


def _apply_high_margin_rl(a_exec: np.ndarray, mon) -> np.ndarray:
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


def _gentle_grip_keeper(mon, target_lo: float = 5.6, target_hi: float = 6.8) -> float:
    gf = mon.grip_forces
    fmax = float(np.max(gf))
    fmin = float(np.min(gf))
    if fmax > target_hi:
        return float(np.clip(0.06 * (fmax - (target_hi - 0.3)), 0.0, 0.22))
    if fmin < target_lo:
        return float(np.clip(-0.09 * (target_lo + 0.5 - fmin), -0.28, 0.0))
    return 0.0


def _wrap_angle(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


def _near_side_pose(base: np.ndarray, bottle_xy: np.ndarray, arm_q: float, placement_ext: float, marker_xy: np.ndarray) -> np.ndarray:
    def rot(yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    reach = rot(-base[2]) @ (bottle_xy - base[:2])
    reach[0] += placement_ext - arm_q
    delta = marker_xy - base[:2]
    yaw = float(np.arctan2(delta[1], delta[0]) - np.arctan2(reach[1], reach[0]))
    xy = marker_xy - rot(yaw) @ reach
    return np.array([xy[0], xy[1], yaw], dtype=np.float64)


class CompressedRLChainedTeacher:

    def __init__(
        self,
        bc_model: PPO,
        rl_model: PPO,
        alpha: np.ndarray = DEFAULT_ALPHA,
        placement_ext: float = 0.28,
        goal_id: str = "place_counter",
        hold_tail_steps: int = 100,
    ):
        self.bc_model = bc_model
        self.rl_model = rl_model
        self.alpha = np.asarray(alpha, dtype=np.float32)
        self.placement_ext = float(placement_ext)
        self.goal_id = str(goal_id)
        self.hold_tail_steps = int(hold_tail_steps)
        self.reset()

    def reset(self):
        self.phase = "rl_approach"
        self.in_contact_latched = False
        self.hold_steps = 0
        self.phase_steps = 0
        self.approach_pose = None
        self.bottle_to_lift_dz = 0.0
        self.carry_arm_target = 0.08
        self.safe_clear_lift = 0.78
        self.place_hover_lift = 0.78
        self.prev_base_cmd = np.zeros(3, dtype=np.float64)
        self.prev_lift_cmd = 0.0
        self.prev_arm_cmd = 0.0
        self.withdraw_start_arm = None

    def _smooth_base(self, world_vel: np.ndarray, robot, max_accel_norm: np.ndarray) -> np.ndarray:
        body_vel = np.asarray(robot.world_velocity_to_body(world_vel), dtype=np.float64)
        cmd = np.clip(body_vel / BASE_SCALE, -1.0, 1.0)
        delta = np.clip(cmd - self.prev_base_cmd, -max_accel_norm, max_accel_norm)
        self.prev_base_cmd = self.prev_base_cmd + delta
        return self.prev_base_cmd.copy()

    def _lift_cmd(self, robot, target_lift: float, max_speed_frac: float = 0.70, gain: float = 8.0, max_accel: float = 0.10) -> float:
        err = float(target_lift - robot.actual_joints()[0])
        raw = float(np.clip(gain * err, -max_speed_frac, max_speed_frac))
        self.prev_lift_cmd = float(self.prev_lift_cmd + np.clip(raw - self.prev_lift_cmd, -max_accel, max_accel))
        return self.prev_lift_cmd

    def _arm_cmd(self, robot, target_arm: float, max_speed_frac: float = 0.75, gain: float = 8.0, max_accel: float = 0.12) -> float:
        err = float(target_arm - robot.actual_joints()[1])
        raw = float(np.clip(gain * err, -max_speed_frac, max_speed_frac))
        self.prev_arm_cmd = float(self.prev_arm_cmd + np.clip(raw - self.prev_arm_cmd, -max_accel, max_accel))
        return self.prev_arm_cmd

    def act(self, env, shelf: str, diameter_mm: int) -> tuple[np.ndarray, str, bool]:
        robot = env.robot
        mon = env.mon
        self.phase_steps += 1

        if self.phase in ("rl_approach", "rl_contact_close", "rl_extract"):
            obs_36 = build_obs36(robot, mon, shelf, diameter_mm)
            if not self.in_contact_latched and _in_contact_phase(obs_36):
                self.in_contact_latched = True
                self.phase = "rl_contact_close"
                self.phase_steps = 0

            with th.no_grad():
                a_bc, _ = self.bc_model.predict(obs_36, deterministic=True)
            a_bc = np.clip(np.asarray(a_bc, dtype=np.float32), -1.0, 1.0)

            if self.in_contact_latched:
                obs_42 = np.concatenate([obs_36, a_bc], axis=0).astype(np.float32)
                with th.no_grad():
                    a_res, _ = self.rl_model.predict(obs_42, deterministic=True)
                a_res = np.clip(np.asarray(a_res, dtype=np.float32), -1.0, 1.0)
                a6 = np.clip(a_bc + self.alpha * a_res, -1.0, 1.0)
                a6 = _apply_high_margin_rl(a6, mon)
            else:
                a6 = a_bc

            cz = float(mon.lower[2] - mon.shelf)
            cy = float(mon.lower[1] - mon.front)
            if self.phase == "rl_contact_close" and mon.held and cz >= 0.015:
                self.phase = "rl_extract"
                self.phase_steps = 0

            if self.goal_id == "retrieve_hold":
                if env.retrieved:
                    self.phase = "retrieve_hold_dwell"
                    self.phase_steps = 0
                    self.hold_steps = 0
                    self.prev_base_cmd[:] = 0.0
            else:
                if env.retrieved:
                    self._enter_carry_retract(robot, mon)
                elif mon.held_clear() and cz >= 0.036 and cy >= 0.025 and float(np.max(mon.grip_forces)) <= 7.6:
                    self.phase = "slow_hold_retract"
                    self.phase_steps = 0
                    self.prev_base_cmd[:] = 0.0

            return a6, self.phase, False

        if self.phase == "retrieve_hold_dwell":
            self.hold_steps += 1
            a6 = np.zeros(6, dtype=np.float32)
            a6[5] = _gentle_grip_keeper(mon)
            done_now = self.hold_steps >= self.hold_tail_steps
            return a6, self.phase, done_now

        if self.phase == "slow_hold_retract":
            if env.retrieved:
                self._enter_carry_retract(robot, mon)
            else:
                a6 = np.zeros(6, dtype=np.float32)
                aj = robot.actual_joints()
                if aj[1] > 0.035:
                    a6[4] = -0.11
                else:
                    a6[3] = 0.18
                a6[5] = _gentle_grip_keeper(mon)
                return a6, self.phase, False

        bp = robot.base_pose()
        aj = robot.actual_joints()
        grip_act = _gentle_grip_keeper(mon)

        if self.phase == "carry_retract":
            w_vx = float(np.clip(1.2 * max(0.0, -0.08 - bp[0]), 0.0, 0.12))
            w_vy = float(np.clip(1.2 * max(0.0, -0.36 - bp[1]), 0.0, 0.12))
            base_cmd = self._smooth_base(np.array([w_vx, w_vy, 0.0]), robot, np.array([0.05, 0.05, 0.04]))
            lift_cmd = self._lift_cmd(robot, self.safe_clear_lift, max_speed_frac=0.70)
            arm_cmd = self._arm_cmd(robot, self.carry_arm_target, max_speed_frac=0.75)

            if aj[1] <= self.carry_arm_target + 0.015 and bp[0] >= -0.12 and bp[1] >= -0.40:
                bottle_xy = robot.bottle_pose()[0][:2]
                self.approach_pose = _near_side_pose(bp, bottle_xy, aj[1], self.placement_ext, MARKER_XY)
                self.phase = "turn_and_lift"
                self.phase_steps = 0

            return np.array([base_cmd[0], base_cmd[1], base_cmd[2], lift_cmd, arm_cmd, grip_act], dtype=np.float32), "carry_retract", False

        if self.phase == "turn_and_lift":
            err_yaw = _wrap_angle(self.approach_pose[2] - bp[2])
            vyaw = float(np.clip(1.8 * err_yaw, -0.42, 0.42))
            base_cmd = self._smooth_base(np.array([0.0, 0.0, vyaw]), robot, np.array([0.05, 0.05, 0.04]))
            lift_cmd = self._lift_cmd(robot, self.safe_clear_lift, max_speed_frac=0.75)
            arm_cmd = self._arm_cmd(robot, self.carry_arm_target, max_speed_frac=0.50)

            bottle_high_enough = float(mon.lower[2]) >= TABLE_TOP_Z + 0.060
            if abs(err_yaw) < 0.035 and bottle_high_enough:
                bottle_xy = robot.bottle_pose()[0][:2]
                self.approach_pose = _near_side_pose(bp, bottle_xy, aj[1], self.placement_ext, MARKER_XY)
                self.phase = "drive_and_lift"
                self.phase_steps = 0

            return np.array([base_cmd[0], base_cmd[1], base_cmd[2], lift_cmd, arm_cmd, grip_act], dtype=np.float32), "turn_and_lift", False

        if self.phase == "drive_and_lift":
            delta_xy = self.approach_pose[:2] - bp[:2]
            dist_xy = float(np.linalg.norm(delta_xy))
            err_yaw = _wrap_angle(self.approach_pose[2] - bp[2])
            bottle_z_safe = float(mon.lower[2]) >= TABLE_TOP_Z + 0.065
            if not bottle_z_safe and bp[0] >= 0.38:
                w_xy = np.zeros(2)
            else:
                speed = float(min(0.22, max(0.03, 1.3 * dist_xy)))
                w_xy = (delta_xy / max(dist_xy, 1e-6)) * speed if dist_xy > 0.005 else np.zeros(2)
            vyaw = float(np.clip(1.8 * err_yaw, -0.30, 0.30))
            base_cmd = self._smooth_base(np.array([w_xy[0], w_xy[1], vyaw]), robot, np.array([0.05, 0.05, 0.04]))
            lift_cmd = self._lift_cmd(robot, self.place_hover_lift, max_speed_frac=0.75)
            arm_cmd = self._arm_cmd(robot, self.carry_arm_target, max_speed_frac=0.45)

            bottle_z_ok = float(mon.lower[2]) >= TABLE_TOP_Z + 0.060
            if dist_xy < 0.025 and abs(err_yaw) < 0.03 and bottle_z_ok:
                self.phase = "extend_align"
                self.phase_steps = 0

            return np.array([base_cmd[0], base_cmd[1], base_cmd[2], lift_cmd, arm_cmd, grip_act], dtype=np.float32), "extend_align" if self.phase == "extend_align" else "drive_and_lift", False

        if self.phase == "extend_align":
            bottle_xy = robot.bottle_pose()[0][:2]
            err_xy = MARKER_XY - bottle_xy
            arm_err = self.placement_ext - aj[1]
            c, s = np.cos(bp[2]), np.sin(bp[2])
            rem_arm_world = np.array([c * arm_err, s * arm_err], dtype=np.float64)
            base_err_xy = err_xy - rem_arm_world
            w_xy = np.clip(1.8 * base_err_xy, -0.14, 0.14)
            err_yaw = _wrap_angle(self.approach_pose[2] - bp[2])
            vyaw = float(np.clip(1.8 * err_yaw, -0.25, 0.25))
            base_cmd = self._smooth_base(np.array([w_xy[0], w_xy[1], vyaw]), robot, np.array([0.08, 0.08, 0.06]))
            arm_cmd = self._arm_cmd(robot, self.placement_ext, max_speed_frac=0.75)
            lift_cmd = self._lift_cmd(robot, self.place_hover_lift, max_speed_frac=0.75)

            xy_err_norm = float(np.linalg.norm(err_xy))
            if abs(arm_err) < 0.012 and xy_err_norm < 0.012 and abs(err_yaw) < 0.03:
                self.phase = "lower_touch"
                self.phase_steps = 0
                self.prev_base_cmd[:] = 0.0

            return np.array([base_cmd[0], base_cmd[1], base_cmd[2], lift_cmd, arm_cmd, grip_act], dtype=np.float32), "extend_align", False

        if self.phase == "lower_touch":
            p_res = env.placement.last_result
            tbl_f = float(p_res["frame"]["table_support_force_n"]) if p_res else 0.0
            height_above_table = float(mon.lower[2] - TABLE_TOP_Z)

            if tbl_f >= 2.6 or (tbl_f >= 1.2 and height_above_table <= 0.0015):
                self.phase = "release"
                self.phase_steps = 0
                self.prev_base_cmd[:] = 0.0
                return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.25], dtype=np.float32), "release", False

            if height_above_table > 0.020:
                lift_cmd = -0.55
            elif height_above_table > 0.008:
                lift_cmd = -0.25
            else:
                lift_cmd = -0.10
            touch_grip = _gentle_grip_keeper(mon, target_lo=2.8, target_hi=5.0) if height_above_table <= 0.012 else grip_act
            if height_above_table > 0.008:
                err_xy = MARKER_XY - robot.bottle_pose()[0][:2]
                w_xy = np.clip(1.2 * err_xy, -0.04, 0.04)
                base_cmd = self._smooth_base(np.array([w_xy[0], w_xy[1], 0.0]), robot, np.array([0.04, 0.04, 0.04]))
            else:
                base_cmd = self._smooth_base(np.zeros(3), robot, np.array([0.08, 0.08, 0.08]))
            return np.array([base_cmd[0], base_cmd[1], base_cmd[2], lift_cmd, 0.0, touch_grip], dtype=np.float32), "lower_touch", False

        if self.phase == "release":
            a6 = np.zeros(6, dtype=np.float32)
            actual_open = min(float(aj[5]), float(aj[6]))
            if float(robot.targets[5]) < 0.495 or actual_open < 0.475 or self.phase_steps < 16:
                a6[5] = 0.28 if self.phase_steps <= 10 else 0.90
            else:
                self.phase = "withdraw_dwell"
                self.phase_steps = 0
                self.withdraw_start_arm = float(aj[1])
            return a6, "release", False

        if self.phase == "withdraw_dwell":
            target_arm = max(0.02, float(self.withdraw_start_arm) - 0.16)
            arm_cmd = self._arm_cmd(robot, target_arm, max_speed_frac=0.55) if aj[1] > target_arm + 0.006 else 0.0
            grip_open = 0.50 if float(robot.targets[5]) < 0.495 else 0.0
            a6 = np.array([0.0, 0.0, 0.0, 0.0, arm_cmd, grip_open], dtype=np.float32)
            return a6, "withdraw_dwell", False

        raise RuntimeError(f"Unknown phase: {self.phase}")

    def _enter_carry_retract(self, robot, mon):
        aj = robot.actual_joints()
        self.bottle_to_lift_dz = float(mon.lower[2] - aj[0])
        self.safe_clear_lift = float(np.clip(TABLE_TOP_Z + 0.110 - self.bottle_to_lift_dz, 0.25, 1.08))
        self.place_hover_lift = float(np.clip(TABLE_TOP_Z + 0.075 - self.bottle_to_lift_dz, 0.25, 1.08))
        self.phase = "carry_retract"
        self.phase_steps = 0
        self.prev_base_cmd[:] = 0.0
        self.prev_lift_cmd = 0.0
        self.prev_arm_cmd = 0.0

    def sync_from_live_state(self, env) -> str:
        robot = env.robot
        mon = env.mon
        bp = robot.base_pose()
        aj = robot.actual_joints()
        self.in_contact_latched = True
        self.bottle_to_lift_dz = float(mon.lower[2] - aj[0])
        self.safe_clear_lift = float(np.clip(TABLE_TOP_Z + 0.110 - self.bottle_to_lift_dz, 0.25, 1.08))
        self.place_hover_lift = float(np.clip(TABLE_TOP_Z + 0.075 - self.bottle_to_lift_dz, 0.25, 1.08))
        self.prev_base_cmd[:] = 0.0
        self.prev_lift_cmd = 0.0
        self.prev_arm_cmd = 0.0
        self.phase_steps = 0

        bottle_xy = robot.bottle_pose()[0][:2]
        if bp[2] < -0.90:
            self.phase = "carry_retract"
        elif bp[0] < 0.55:
            self.approach_pose = _near_side_pose(bp, bottle_xy, aj[1], self.placement_ext, MARKER_XY)
            err_yaw = abs(_wrap_angle(self.approach_pose[2] - bp[2]))
            if err_yaw > 0.12 or float(mon.lower[2]) < TABLE_TOP_Z + 0.060:
                self.phase = "turn_and_lift"
            else:
                self.phase = "drive_and_lift"
        else:
            self.approach_pose = _near_side_pose(bp, bottle_xy, aj[1], self.placement_ext, MARKER_XY)
            self.phase = "extend_align"
        return self.phase


def run_single_episode(
    case: dict,
    goal_id: str,
    bc_model: PPO,
    rl_model: PPO,
    project_root: Path,
    models_dir: Path,
    alpha: np.ndarray = DEFAULT_ALPHA,
    placement_ext: float = 0.28,
    max_seconds: float = 120.0,
    record_visual: bool = False,
) -> dict:
    _setup_sim_imports(project_root)
    import evaluate_household as eh
    from render import HEIGHT, WIDTH, camera_objects

    t0 = time.time()
    env = eh.make_env(case, models_dir, max_seconds)
    rend = None
    try:
        eh.reset(env, case)
        robot = env.robot
        if record_visual:
            m = robot.model
            m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
            m.vis.quality.offsamples = 0
            cams, _ = camera_objects(m, VLA4_CAMERAS)
            opt = mujoco.MjvOption()
            opt.sitegroup[:] = 0
            opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
            opt.geomgroup[5] = 1
            rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

        teacher = CompressedRLChainedTeacher(
            bc_model=bc_model,
            rl_model=rl_model,
            alpha=alpha,
            placement_ext=placement_ext,
            goal_id=goal_id,
        )

        phase_counts = Counter()
        states, actions, phases, qposes = [], [], [], []
        cam_jpegs = {c: [] for c in VLA4_CAMERAS} if record_visual else None
        done = False
        info = {}
        ret_step = None
        slow_hold_steps = 0
        peak_force_transport = 0.0

        while not done:
            s10 = vla4_proprio_state(robot)
            qposes.append(robot.data.qpos.copy().astype(np.float64))
            if record_visual:
                for c in VLA4_CAMERAS:
                    rend.update_scene(robot.data, camera=cams[c], scene_option=opt)
                    cam_jpegs[c].append(encode_jpeg_rgb(rend.render(), quality=JPEG_QUALITY))

            a6, ph, done_override = teacher.act(env, case["shelf"], int(case["diameter_mm"]))
            a9 = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float32)

            states.append(s10)
            actions.append(a6.astype(np.float32))
            phases.append(ph)
            phase_counts[ph] += 1
            if ph == "slow_hold_retract":
                slow_hold_steps += 1

            _, _, term, trunc, info = env.step(a9)
            if ret_step is not None:
                peak_force_transport = max(peak_force_transport, float(np.max(env.mon.grip_forces)))
            if env.retrieved and ret_step is None:
                ret_step = len(actions)
            if ret_step is None and len(actions) >= 1050:
                done = True
            else:
                done = bool(term or trunc or done_override)

        pf = info.get("peak_finger_force_N", [0.0, 0.0])
        peak_f = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
        over8_s = float(info.get("force_over8_seconds", 0.0))
        retrieved = bool(info.get("retrieval_achieved_in_full_episode", False) or info.get("retrieval_success", False) or env.retrieved)
        placed = bool(info.get("placement_success", False))
        full_ok = bool(info.get("full_task_success", False))
        dropped = bool(info.get("drop", False) or env.mon.dropped)
        inc = info.get("incidental_impulse_Ns", {}) or env.mon.incidental_normal_impulse_Ns or {}
        fix_imp = float(inc.get("robot_fixture", 0.0))
        p_last = env.placement.last_result or {}
        marker_off = float(p_last.get("marker_center_offset_m", -1.0))

        rec = {
            "id": case["id"],
            "shelf": case["shelf"],
            "diameter_mm": int(case["diameter_mm"]),
            "goal_id": goal_id,
            "placement_ext": round(float(placement_ext), 3),
            "retrieved": retrieved,
            "placed": placed,
            "full_task_success": full_ok,
            "dropped": dropped,
            "steps": len(actions),
            "ret_step": ret_step,
            "transport_steps": (len(actions) - ret_step) if ret_step is not None else None,
            "slow_hold_steps": slow_hold_steps,
            "peak_force_N": round(peak_f, 3),
            "peak_force_transport_N": round(peak_force_transport, 3),
            "force_over8_s": round(over8_s, 3),
            "fixture_impulse_Ns": round(fix_imp, 5),
            "marker_offset_cm": round(marker_off * 100.0, 2) if marker_off >= 0 else None,
            "end_phase": teacher.phase,
            "reason": str(info.get("reason", "completed" if goal_id == "retrieve_hold" else "unknown")),
            "phase_counts": dict(phase_counts),
            "wall_s": round(time.time() - t0, 2),
        }
        rec["_data"] = (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
            phases,
            np.asarray(qposes, dtype=np.float64),
            cam_jpegs,
        )
        return rec
    finally:
        if rend is not None:
            try:
                rend.close()
            except Exception:
                pass
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--region", type=Path, default=DEFAULT_REGION_PATH)
    p.add_argument("--bc-model", type=Path, default=DEFAULT_BC_MODEL)
    p.add_argument("--rl-model", type=Path, default=DEFAULT_RL_MODEL)
    p.add_argument("--n-cases", type=int, default=9, help="Cases to smoke-test (cycles lower/middle/upper)")
    p.add_argument("--seed0", type=int, default=77000)
    p.add_argument("--goal", choices=("place_counter", "retrieve_hold", "both"), default="both")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    th.set_num_threads(2)
    bc_model = PPO.load(str(args.bc_model), device="cpu", custom_objects=custom_ppo_objects())
    bc_model.policy.set_training_mode(False)
    rl_model = PPO.load(str(args.rl_model), device="cpu", custom_objects=custom_ppo_objects())
    rl_model.policy.set_training_mode(False)

    cases = build_eval_cases(args.region, "all_shelves", args.n_cases, seed0=args.seed0)
    goals = ("place_counter", "retrieve_hold") if args.goal == "both" else (args.goal,)

    all_results = {}
    for g in goals:
        print(f"\n=== Smoke test goal={g} ({len(cases)} cases across lower/middle/upper) ===", flush=True)
        rows = []
        for idx, c in enumerate(cases):
            rng = np.random.default_rng(c["seed"] + 4242)
            pext = float(rng.uniform(0.24, 0.34))
            r = run_single_episode(
                c, g, bc_model, rl_model, args.project_root, args.models_dir,
                alpha=DEFAULT_ALPHA, placement_ext=pext,
            )
            rows.append(r)
            ok = r["full_task_success"] if g == "place_counter" else (r["retrieved"] and not r["dropped"])
            print(
                f"  [{idx+1:02d}/{len(cases):02d}] {r['id']} ({r['shelf']:6s} {r['diameter_mm']}mm): "
                f"ok={int(ok)} ret={int(r['retrieved'])} full={int(r['full_task_success'])} drop={int(r['dropped'])} "
                f"steps={r['steps']} (ret@{r['ret_step']}, trans={r['transport_steps']}, slow_hold={r['slow_hold_steps']}) "
                f"F={r['peak_force_N']:.2f}N (transF={r['peak_force_transport_N']:.2f}N, >8s={r['force_over8_s']:.2f}) fix={r['fixture_impulse_Ns']:.4f}Ns "
                f"off={r['marker_offset_cm']}cm end={r['end_phase']} ({r['wall_s']}s)",
                flush=True,
            )

        n = len(rows)
        ok_cnt = sum(1 for r in rows if (r["full_task_success"] if g == "place_counter" else (r["retrieved"] and not r["dropped"])))
        ret_cnt = sum(1 for r in rows if r["retrieved"])
        clean_cnt = sum(1 for r in rows if (r["full_task_success"] if g == "place_counter" else (r["retrieved"] and not r["dropped"])) and r["force_over8_s"] == 0.0 and r["fixture_impulse_Ns"] == 0.0)
        med_steps = int(np.median([r["steps"] for r in rows]))
        med_trans = int(np.median([r["transport_steps"] for r in rows if r["transport_steps"] is not None])) if any(r["transport_steps"] is not None for r in rows) else None
        summary = {
            "goal": g,
            "n": n,
            "ok": ok_cnt,
            "retrieved": ret_cnt,
            "clean_le8N_0fix": clean_cnt,
            "median_steps": med_steps,
            "median_transport_steps": med_trans,
            "max_peak_force_N": max(r["peak_force_N"] for r in rows),
            "max_fixture_Ns": max(r["fixture_impulse_Ns"] for r in rows),
        }
        print("SUMMARY:", json.dumps(summary), flush=True)
        all_results[g] = {"summary": summary, "episodes": rows}

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(all_results, indent=2) + "\n")


if __name__ == "__main__":
    main()
