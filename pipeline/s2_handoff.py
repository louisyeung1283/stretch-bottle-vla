#!/usr/bin/env python3
from __future__ import annotations

import math
import numpy as np


class OnboardRetrieveHandoffDetector:

    def __init__(
        self,
        steady_steps: int = 32,
        v_th: float = 0.0008,
        yaw_th: float = 0.004,
        ee_y_min: float = -0.95,
        grip_min: float = 0.10,
        grip_max: float = 0.34,
        min_strain_steps: int = 5,
    ):
        self.steady_steps = int(steady_steps)
        self.v_th = float(v_th)
        self.yaw_th = float(yaw_th)
        self.ee_y_min = float(ee_y_min)
        self.grip_min = float(grip_min)
        self.grip_max = float(grip_max)
        self.min_strain_steps = int(min_strain_steps)
        self.reset()

    def reset(self):
        self.prev_s10: np.ndarray | None = None
        self.strain_count = 0
        self.steady_streak = 0
        self.triggered = False
        self.trigger_step: int | None = None
        self.steps = 0

    def update(self, s10: np.ndarray) -> bool:
        s = np.asarray(s10, dtype=np.float64)
        self.steps += 1
        if self.triggered:
            return True

        # s10: [bx, by+0.45, sin(yaw), cos(yaw), lift, arm, grip_l, grip_r, strain_l, strain_r]
        bx, by_off, sy, cy, lift, arm, gl, gr, sl, sr = s
        by = by_off - 0.45
        ee_y = by + sy * (0.45 + arm)
        grip_avg = 0.5 * (gl + gr)

        if sl > 0.10 and sr > 0.10:
            self.strain_count += 1

        if self.prev_s10 is None:
            self.prev_s10 = s.copy()
            return False

        p = self.prev_s10
        db = math.hypot(bx - p[0], by_off - p[1])
        da = abs(arm - p[5])
        dl = abs(lift - p[4])
        dyaw = abs(math.atan2(sy * p[3] - cy * p[2], cy * p[3] + sy * p[2]))
        self.prev_s10 = s.copy()

        holding_aperture = (self.grip_min < grip_avg < self.grip_max) and (self.strain_count >= self.min_strain_steps)
        clear_of_fridge = ee_y > self.ee_y_min
        steady = (db < self.v_th) and (da < self.v_th) and (dl < self.v_th) and (dyaw < self.yaw_th)

        if holding_aperture and clear_of_fridge and steady:
            self.steady_streak += 1
            if self.steady_streak >= self.steady_steps:
                self.triggered = True
                self.trigger_step = self.steps
                return True
        else:
            self.steady_streak = 0
        return False


class OnboardPlaceDoneDetector:

    def __init__(self, dwell_steps: int = 45, v_th: float = 0.0015):
        self.dwell_steps = int(dwell_steps)
        self.v_th = float(v_th)
        self.reset()

    def reset(self):
        self.prev_s10: np.ndarray | None = None
        self.max_arm_at_counter = 0.0
        self.opened_at_counter = False
        self.dwell_streak = 0
        self.triggered = False
        self.steps = 0

    def update(self, s10: np.ndarray) -> bool:
        s = np.asarray(s10, dtype=np.float64)
        self.steps += 1
        if self.triggered:
            return True

        # s10: [bx, by+0.45, sin(yaw), cos(yaw), lift, arm, grip_l, grip_r, strain_l, strain_r]
        bx, by_off, sy, cy, lift, arm, gl, gr, sl, sr = s
        grip_avg = 0.5 * (gl + gr)
        at_counter = bx > 0.55
        if at_counter:
            self.max_arm_at_counter = max(self.max_arm_at_counter, arm)
            if grip_avg > 0.34 and sl < 0.05 and sr < 0.05:
                self.opened_at_counter = True

        if self.prev_s10 is None:
            self.prev_s10 = s.copy()
            return False

        p = self.prev_s10
        db = math.hypot(bx - p[0], by_off - p[1])
        da = abs(arm - p[5])
        dl = abs(lift - p[4])
        self.prev_s10 = s.copy()

        withdrawn = (self.max_arm_at_counter - arm) >= 0.06
        steady = (db < self.v_th) and (da < self.v_th) and (dl < self.v_th)
        if at_counter and self.opened_at_counter and withdrawn and grip_avg > 0.34 and steady:
            self.dwell_streak += 1
            if self.dwell_streak >= self.dwell_steps:
                self.triggered = True
                return True
        else:
            self.dwell_streak = 0
        return False


class OnboardDoorOpenDetector:

    def __init__(self, steady_steps: int = 22, v_th: float = 0.0025):
        self.steady_steps = int(steady_steps)
        self.v_th = float(v_th)
        self.reset()

    def reset(self):
        self.prev_s10: np.ndarray | None = None
        self.saw_open_arc = False
        self.steady_streak = 0
        self.triggered = False

    def update(self, s10: np.ndarray) -> bool:
        s = np.asarray(s10, dtype=np.float64)
        if self.triggered:
            return True
        # s10: [bx, by+0.45, sin(yaw), cos(yaw), lift, arm, grip_l, grip_r, strain_l, strain_r]
        bx, by_off, sy, cy, lift, arm, gl, gr, sl, sr = s
        by = by_off - 0.45
        grip_avg = 0.5 * (gl + gr)
        if bx < -0.55:
            self.saw_open_arc = True

        if self.prev_s10 is None:
            self.prev_s10 = s.copy()
            return False
        p = self.prev_s10
        db = math.hypot(bx - p[0], by_off - p[1])
        da = abs(arm - p[5])
        dl = abs(lift - p[4])
        self.prev_s10 = s.copy()

        in_park = (abs(bx - 0.09) < 0.18) and (abs(by + 0.43) < 0.20) and (sy < -0.90) and (arm < 0.11) and (grip_avg > 0.22)
        steady = (db < self.v_th) and (da < self.v_th) and (dl < self.v_th)
        if self.saw_open_arc and in_park and steady:
            self.steady_streak += 1
            if self.steady_streak >= self.steady_steps:
                self.triggered = True
                return True
        else:
            self.steady_streak = 0
        return False


class OnboardDoorCloseDetector:

    def __init__(self, steady_steps: int = 22, v_th: float = 0.0025):
        self.steady_steps = int(steady_steps)
        self.v_th = float(v_th)
        self.reset()

    def reset(self):
        self.prev_s10: np.ndarray | None = None
        self.saw_push_side = False
        self.steady_streak = 0
        self.triggered = False

    def update(self, s10: np.ndarray) -> bool:
        s = np.asarray(s10, dtype=np.float64)
        if self.triggered:
            return True
        # s10: [bx, by+0.45, sin(yaw), cos(yaw), lift, arm, grip_l, grip_r, strain_l, strain_r]
        bx, by_off, sy, cy, lift, arm, gl, gr, sl, sr = s
        by = by_off - 0.45
        grip_avg = 0.5 * (gl + gr)
        if bx < -0.55:
            self.saw_push_side = True

        if self.prev_s10 is None:
            self.prev_s10 = s.copy()
            return False
        p = self.prev_s10
        db = math.hypot(bx - p[0], by_off - p[1])
        da = abs(arm - p[5])
        dl = abs(lift - p[4])
        self.prev_s10 = s.copy()

        in_park = (bx > -0.25) and (by > -0.45) and (sy < -0.85) and (arm < 0.12) and (grip_avg > 0.22)
        steady = (db < self.v_th) and (da < self.v_th) and (dl < self.v_th)
        if self.saw_push_side and in_park and steady:
            self.steady_streak += 1
            if self.steady_streak >= self.steady_steps:
                self.triggered = True
                return True
        else:
            self.steady_streak = 0
        return False
