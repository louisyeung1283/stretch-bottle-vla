#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from door_env import BASE_SCALE, HingedFridgeEnv
from hinged_fridge import HINGE_WORLD_XY, door_angle_rad, door_handle_world_pos

SKILL1_PARK_POSE = np.array([0.08742, -0.43332, -math.pi / 2.0], dtype=np.float64)
SKILL1_PARK_LIFT = 0.65
SKILL1_PARK_ARM = 0.05
SKILL1_PARK_GRIP = 0.30

CLOSE_PARK_POSE = np.array([0.12, -0.25, -math.pi / 2.0], dtype=np.float64)


def _wrap(a: float) -> float:
    return float(math.atan2(math.sin(a), math.cos(a)))


class _SmoothBaseHelper:
    def __init__(self):
        self.prev_base = np.zeros(3, dtype=np.float64)
        self.prev_lift = 0.0
        self.prev_arm = 0.0

    def reset(self):
        self.prev_base[:] = 0.0
        self.prev_lift = 0.0
        self.prev_arm = 0.0

    def base_cmd(self, robot, w_vel: np.ndarray, accel=(0.08, 0.08, 0.08)) -> np.ndarray:
        bvel = np.asarray(robot.world_velocity_to_body(w_vel), dtype=np.float64)
        cmd = np.clip(bvel / BASE_SCALE, -1.0, 1.0)
        acc = np.asarray(accel, dtype=np.float64)
        self.prev_base = self.prev_base + np.clip(cmd - self.prev_base, -acc, acc)
        return self.prev_base.copy()

    def lift_cmd(self, robot, target: float, vmax: float = 0.75) -> float:
        raw = float(np.clip(8.0 * (target - float(robot.actual_joints()[0])), -vmax, vmax))
        self.prev_lift += float(np.clip(raw - self.prev_lift, -0.15, 0.15))
        return self.prev_lift

    def arm_cmd(self, robot, target: float, vmax: float = 0.80) -> float:
        raw = float(np.clip(8.0 * (target - float(robot.actual_joints()[1])), -vmax, vmax))
        self.prev_arm += float(np.clip(raw - self.prev_arm, -0.18, 0.18))
        return self.prev_arm


class OpenFridgeTeacher:

    def __init__(self):
        self.h = _SmoothBaseHelper()
        self.reset()

    def reset(self):
        self.h.reset()
        self.phase = "pre_align"
        self.phase_steps = 0
        self.lift_handle_offset = None

    def act(self, env: HingedFridgeEnv) -> tuple[np.ndarray, str]:
        robot = env.robot
        m, d = robot.model, robot.data
        bp = robot.base_pose()
        aj = robot.actual_joints()
        gp, _ = robot.grasp_pose()
        hpos = door_handle_world_pos(m, d)
        ang = door_angle_rad(m, d)
        self.phase_steps += 1

        if self.lift_handle_offset is None:
            self.lift_handle_offset = float(gp[2] - aj[0])
        target_lift = float(np.clip(hpos[2] - self.lift_handle_offset, 0.25, 1.05))

        c, s = math.cos(bp[2]), math.sin(bp[2])
        rel_g = gp[:2] - bp[:2]
        g_body = np.array([c * rel_g[0] + s * rel_g[1], -s * rel_g[0] + c * rel_g[1]], dtype=np.float64)

        if self.phase == "pre_align":
            des_yaw = -math.pi / 2.0
            des_arm = 0.12
            des_g_xy = np.array([hpos[0], hpos[1] + 0.11], dtype=np.float64)
            fwd_at_des = g_body[0] + (des_arm - aj[1])
            lat_at_des = g_body[1]
            cd, sd = math.cos(des_yaw), math.sin(des_yaw)
            g_off_w = np.array([cd * fwd_at_des - sd * lat_at_des, sd * fwd_at_des + cd * lat_at_des])
            des_base = des_g_xy - g_off_w

            err_xy = des_base - bp[:2]
            err_yaw = _wrap(des_yaw - bp[2])
            w_xy = np.clip(2.0 * err_xy, -0.22, 0.22)
            vyaw = float(np.clip(2.2 * err_yaw, -0.55, 0.55))
            bcmd = self.h.base_cmd(robot, np.array([w_xy[0], w_xy[1], vyaw]))
            lcmd = self.h.lift_cmd(robot, target_lift)
            acmd = self.h.arm_cmd(robot, des_arm)
            gcmd = float(np.clip(10.0 * (0.28 - robot.targets[5]), -1.0, 1.0))

            if np.linalg.norm(err_xy) < 0.020 and abs(err_yaw) < 0.03 and abs(gp[2] - hpos[2]) < 0.025 and 0.24 < aj[5] < 0.34:
                self.phase = "reach_handle"
                self.phase_steps = 0
            return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "open_pre_align"

        if self.phase == "reach_handle":
            err_x = float(hpos[0] - gp[0])
            err_y = float(hpos[1] - gp[1])
            des_arm = float(np.clip(aj[1] - err_y + 0.005, 0.05, 0.45))
            w_xy = np.array([np.clip(2.2 * err_x, -0.10, 0.10), 0.0])
            vyaw = float(np.clip(2.0 * _wrap(-math.pi / 2.0 - bp[2]), -0.3, 0.3))
            bcmd = self.h.base_cmd(robot, np.array([w_xy[0], w_xy[1], vyaw]))
            lcmd = self.h.lift_cmd(robot, target_lift)
            acmd = self.h.arm_cmd(robot, des_arm, vmax=0.55)
            gcmd = float(np.clip(8.0 * (0.28 - robot.targets[5]), -1.0, 1.0))

            if abs(err_x) < 0.012 and abs(err_y) < 0.008:
                self.phase = "grasp_handle"
                self.phase_steps = 0
            return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "open_reach_handle"

        if self.phase == "grasp_handle":
            bcmd = self.h.base_cmd(robot, np.zeros(3))
            lcmd = self.h.lift_cmd(robot, target_lift, vmax=0.2)
            acmd = 0.0
            sl = max(0.0, float(aj[5]) - float(robot.targets[5]))
            sr = max(0.0, float(aj[6]) - float(robot.targets[5]))
            if (sl > 0.006 and sr > 0.006 and float(aj[5]) < 0.23) or float(robot.targets[5]) <= 0.04 or self.phase_steps >= 100:
                self.phase = "pull_arc"
                self.phase_steps = 0
                gcmd = 0.0
            else:
                gcmd = -1.0
            return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "open_grasp_handle"

        if self.phase == "pull_arc":
            if math.degrees(ang) >= 88.5 or self.phase_steps >= 160:
                self.phase = "release_handle"
                self.phase_steps = 0
                return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), "open_release_handle"

            hinge = np.array(HINGE_WORLD_XY, dtype=np.float64)
            r_vec = hpos[:2] - hinge
            r_norm = max(float(np.linalg.norm(r_vec)), 0.1)
            tang = np.array([-r_vec[1], r_vec[0]], dtype=np.float64) / r_norm
            pull_v = 0.24 * tang
            des_yaw = -math.pi / 2.0 + 0.65 * ang
            vyaw = float(np.clip(1.6 * _wrap(des_yaw - bp[2]), -0.45, 0.45))
            g_off = gp[:2] - bp[:2]
            yaw_vel_at_g = np.array([-vyaw * g_off[1], vyaw * g_off[0]], dtype=np.float64)
            track_err = hpos[:2] - gp[:2]
            w_xy = np.clip(pull_v - yaw_vel_at_g + 3.0 * track_err, -0.28, 0.28)
            bcmd = self.h.base_cmd(robot, np.array([w_xy[0], w_xy[1], vyaw]))
            lcmd = self.h.lift_cmd(robot, target_lift, vmax=0.25)
            acmd = self.h.arm_cmd(robot, 0.22, vmax=0.25)
            sl = max(0.0, float(aj[5]) - float(robot.targets[5]))
            sr = max(0.0, float(aj[6]) - float(robot.targets[5]))
            gcmd = -0.45 if min(sl, sr) < 0.005 else (0.10 if max(sl, sr) > 0.015 else 0.0)
            return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "open_pull_arc"

        if self.phase == "release_handle":
            bcmd = self.h.base_cmd(robot, np.zeros(3))
            lcmd = 0.0
            gcmd = float(np.clip(10.0 * (0.40 - robot.targets[5]), -1.0, 1.0))
            acmd = self.h.arm_cmd(robot, 0.05, vmax=0.75) if float(aj[5]) > 0.26 else 0.0
            if float(aj[5]) > 0.34 and float(aj[1]) < 0.08:
                self.phase = "park_for_skill1"
                self.phase_steps = 0
            return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "open_release_handle"

        if bp[0] < 0.06 and bp[1] > -0.28:
            des_xy = np.array([0.12, 0.34], dtype=np.float64)
            des_yaw = 0.0
            at_park = False
        else:
            des_xy = SKILL1_PARK_POSE[:2]
            des_yaw = SKILL1_PARK_POSE[2]
            at_park = (
                np.linalg.norm(des_xy - bp[:2]) < 0.025
                and abs(_wrap(des_yaw - bp[2])) < 0.04
                and abs(float(aj[0]) - SKILL1_PARK_LIFT) < 0.025
                and abs(float(aj[1]) - SKILL1_PARK_ARM) < 0.02
            )
        err_xy = des_xy - bp[:2]
        err_yaw = _wrap(des_yaw - bp[2])
        if at_park:
            w_xy = np.zeros(2)
            vyaw = 0.0
            self.park_hold_steps = getattr(self, "park_hold_steps", 0) + 1
        else:
            w_xy = np.clip(1.8 * err_xy, -0.26, 0.26)
            vyaw = float(np.clip(2.0 * err_yaw, -0.65, 0.65))
            self.park_hold_steps = 0
        bcmd = self.h.base_cmd(robot, np.array([w_xy[0], w_xy[1], vyaw]))
        lcmd = self.h.lift_cmd(robot, SKILL1_PARK_LIFT, vmax=0.75)
        acmd = self.h.arm_cmd(robot, SKILL1_PARK_ARM, vmax=0.75)
        gcmd = float(np.clip(8.0 * (SKILL1_PARK_GRIP - robot.targets[5]), -0.8, 0.8))
        return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "open_park_skill1"


class CloseFridgeTeacher:

    def __init__(self):
        self.h = _SmoothBaseHelper()
        self.reset()

    def reset(self):
        self.h.reset()
        self.phase = "stage_outside"
        self.phase_steps = 0

    def act(self, env: HingedFridgeEnv) -> tuple[np.ndarray, str]:
        robot = env.robot
        m, d = robot.model, robot.data
        bp = robot.base_pose()
        aj = robot.actual_joints()
        gp, _ = robot.grasp_pose()
        ang = door_angle_rad(m, d)
        self.phase_steps += 1

        hinge = np.array(HINGE_WORLD_XY, dtype=np.float64)
        ca, sa = math.cos(ang), math.sin(ang)
        r_push = 0.65
        push_pt = hinge + np.array([ca * r_push - sa * 0.065, sa * r_push + ca * 0.065], dtype=np.float64)
        out_norm = np.array([-sa, ca], dtype=np.float64)
        close_dir = -out_norm

        if self.phase == "stage_outside":
            if bp[1] < 0.05 and bp[0] > -0.45:
                des_xy = np.array([min(bp[0], 0.25), 0.18], dtype=np.float64)
                des_yaw = -0.35
                stage_done = False
            elif bp[0] > -0.62:
                des_xy = np.array([-0.76, 0.14], dtype=np.float64)
                des_yaw = -0.35
                stage_done = False
            else:
                des_xy = np.array([-0.82, -0.28], dtype=np.float64)
                des_yaw = -0.10
                stage_done = (np.linalg.norm(des_xy - bp[:2]) < 0.05 and abs(_wrap(des_yaw - bp[2])) < 0.08)

            err_xy = des_xy - bp[:2]
            err_yaw = _wrap(des_yaw - bp[2])
            w_xy = np.clip(1.8 * err_xy, -0.26, 0.26)
            vyaw = float(np.clip(2.0 * err_yaw, -0.65, 0.65))
            bcmd = self.h.base_cmd(robot, np.array([w_xy[0], w_xy[1], vyaw]))
            lcmd = self.h.lift_cmd(robot, 0.78, vmax=0.75)
            acmd = self.h.arm_cmd(robot, 0.05, vmax=0.75)
            gcmd = float(np.clip(8.0 * (0.06 - robot.targets[5]), -0.85, 0.85))

            if stage_done:
                self.phase = "push_close"
                self.phase_steps = 0
            return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "close_stage_outside"

        if self.phase == "push_close":
            if math.degrees(ang) <= 2.0 or self.phase_steps >= 160:
                self.phase = "withdraw_park"
                self.phase_steps = 0
                return np.array([0.0, 0.0, 0.0, 0.0, -0.8, 0.5], dtype=np.float32), "close_withdraw_park"

            des_yaw = _wrap(math.atan2(close_dir[1], close_dir[0]))
            des_gp = push_pt + 0.035 * close_dir
            des_arm = 0.24
            cd, sd = math.cos(des_yaw), math.sin(des_yaw)
            c, s = math.cos(bp[2]), math.sin(bp[2])
            rel_g = gp[:2] - bp[:2]
            g_body = np.array([c * rel_g[0] + s * rel_g[1], -s * rel_g[0] + c * rel_g[1]])
            fwd = g_body[0] + (des_arm - aj[1])
            lat = g_body[1]
            g_off_w = np.array([cd * fwd - sd * lat, sd * fwd + cd * lat])
            des_base = des_gp - g_off_w

            err_xy = des_base - bp[:2]
            err_yaw = _wrap(des_yaw - bp[2])
            w_xy = np.clip(2.0 * err_xy + 0.14 * close_dir, -0.24, 0.24)
            vyaw = float(np.clip(2.0 * err_yaw, -0.55, 0.55))
            bcmd = self.h.base_cmd(robot, np.array([w_xy[0], w_xy[1], vyaw]))
            lcmd = self.h.lift_cmd(robot, 0.78, vmax=0.40)
            acmd = self.h.arm_cmd(robot, des_arm, vmax=0.60)
            gcmd = float(np.clip(8.0 * (0.06 - robot.targets[5]), -0.85, 0.85))
            return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "close_push_arc"

        err_xy = CLOSE_PARK_POSE[:2] - bp[:2]
        err_yaw = _wrap(CLOSE_PARK_POSE[2] - bp[2])
        at_park = np.linalg.norm(err_xy) < 0.030 and abs(err_yaw) < 0.05 and float(aj[1]) < 0.08
        if at_park:
            w_xy = np.zeros(2)
            vyaw = 0.0
            self.park_hold_steps = getattr(self, "park_hold_steps", 0) + 1
        else:
            w_xy = np.clip(1.8 * err_xy, -0.24, 0.24)
            vyaw = float(np.clip(2.0 * err_yaw, -0.60, 0.60))
            self.park_hold_steps = 0
        bcmd = self.h.base_cmd(robot, np.array([w_xy[0], w_xy[1], vyaw]))
        lcmd = self.h.lift_cmd(robot, 0.70, vmax=0.60)
        acmd = self.h.arm_cmd(robot, 0.05, vmax=0.80)
        gcmd = float(np.clip(8.0 * (0.30 - robot.targets[5]), -0.8, 0.8))
        return np.array([bcmd[0], bcmd[1], bcmd[2], lcmd, acmd, gcmd], dtype=np.float32), "close_withdraw_park"


def smoke_test(n_cases: int = 6):
    shelves = ("lower", "middle", "upper")
    for goal in ("open_fridge", "close_fridge"):
        print(f"\n=== Door Teacher Smoke Test: {goal} ({n_cases} cases) ===", flush=True)
        ok_cnt = 0
        for i in range(n_cases):
            rng = np.random.default_rng(5000 + i * 17)
            sh = shelves[i % 3]
            diam = int(rng.integers(50, 71))
            env = HingedFridgeEnv(shelf=sh, diameter_mm=diam, goal=goal, max_seconds=35.0)
            try:
                if goal == "open_fridge":
                    bx = float(rng.uniform(-0.08, 0.30))
                    by = float(rng.uniform(-0.45, -0.10))
                    yaw = float(rng.uniform(-1.72, -1.42))
                    bpose = np.array([bx, by, yaw])
                    jnts = np.array([float(rng.uniform(0.55, 0.85)), float(rng.uniform(0.02, 0.08)), 0, 0, 0, 0.35])
                    ang0 = float(rng.uniform(0.0, 2.0))
                    teacher = OpenFridgeTeacher()
                else:
                    if i % 2 == 0:
                        bpose = np.array([float(rng.uniform(0.60, 0.86)), float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.30, 0.30))])
                        jnts = np.array([float(rng.uniform(0.60, 0.82)), float(rng.uniform(0.06, 0.20)), 0, 0, 0, 0.38])
                    else:
                        bpose = np.array([float(rng.uniform(-0.12, 0.30)), float(rng.uniform(-0.45, -0.10)), float(rng.uniform(-1.75, -1.35))])
                        jnts = np.array([float(rng.uniform(0.55, 0.85)), float(rng.uniform(0.02, 0.08)), 0, 0, 0, 0.30])
                    ang0 = float(rng.uniform(84.0, 91.5))
                    teacher = CloseFridgeTeacher()

                t0 = time.time()
                env.reset(base_pose=bpose, joints=jnts, door_angle_deg=ang0)
                done = False
                info = {}
                ph = ""
                while not done:
                    a6, ph = teacher.act(env)
                    _, done, info = env.step(a6)
                ok_cnt += int(info["success"])
                bp_end = env.robot.base_pose()
                print(
                    f"  [{i+1:02d}/{n_cases:02d}] {sh:6s} {diam}mm start={bpose.round(2).tolist()} -> "
                    f"ok={int(info['success'])} ang={info['door_angle_deg']:5.1f}deg steps={info['steps']:3d} "
                    f"F_door={info['max_door_force_N']:5.1f}N tilt={info['bottle_tilt_deg']:.1f}deg "
                    f"end_bp={bp_end.round(2).tolist()} ph={ph} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            finally:
                env.close()
        print(f"SUMMARY {goal}: {ok_cnt}/{n_cases} passed.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-cases", type=int, default=6)
    args = p.parse_args()
    smoke_test(args.n_cases)
