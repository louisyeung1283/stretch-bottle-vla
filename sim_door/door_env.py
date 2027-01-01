#!/usr/bin/env python3
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO / "pipeline"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hinged_fridge import (
    DEFAULT_PROJECT,
    DoorTaskMonitor,
    compile_hinged_fridge_model,
    door_angle_rad,
    door_handle_world_pos,
    set_door_angle,
)
from stage4_vla_common import VLA4_CAMERAS, vla4_proprio_state

DT = 0.05
BASE_SCALE = np.array([0.3, 0.3, 1.0], dtype=np.float64)
TARGET_RATE = np.array([0.06, 0.10, 0.4, 0.4, 0.4, 0.05], dtype=np.float64)
JOINTS = (
    "lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll",
    "gripper_left_finger", "gripper_right_finger",
)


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


class HingedFridgeEnv:

    def __init__(
        self,
        project_root: Path = DEFAULT_PROJECT,
        shelf: str = "middle",
        diameter_mm: int = 60,
        goal: str = "open_fridge",
        max_seconds: float = 45.0,
    ):
        assert goal in ("open_fridge", "close_fridge", "full_chain")
        self.project_root = Path(project_root)
        self.shelf = str(shelf)
        self.diameter_mm = int(diameter_mm)
        self.goal = str(goal)
        self.max_seconds = float(max_seconds)
        _setup_sim_imports(self.project_root)

        from placement_monitor import PlacementMonitor
        from stretch_mobile_robot import MobileRobot
        from stretch_mobile_task_v3 import MobileTaskMonitorV3

        self._MobileRobot = MobileRobot
        self._RetrievalMon = MobileTaskMonitorV3
        self._PlacementMon = PlacementMonitor

        model = compile_hinged_fridge_model(float(self.diameter_mm), self.shelf, self.project_root)

        class _CompiledSpec:
            @classmethod
            def from_file(cls, _filename):
                return cls()

            def compile(self):
                return model

        with patch.object(mujoco, "MjSpec", _CompiledSpec):
            self.robot = MobileRobot(scene=Path("hinged_in_memory.xml"))

        lo, hi = [], []
        for names in (("lift",), ("arm",), ("wrist_yaw",), ("wrist_pitch",), ("wrist_roll",), JOINTS[-2:]):
            a, b = -np.inf, np.inf
            for name in names:
                mp = self.robot.maps[name]
                m = self.robot.model
                lim = m.actuator_ctrlrange[mp.actuator] / mp.gear
                a, b = max(a, min(lim)), min(b, max(lim))
                if all(m.jnt_limited[j] for j in mp.joints):
                    ends = [c * m.jnt_range[j] for j, c in zip(mp.joints, mp.coefficients)]
                    a, b = max(a, sum(min(e) for e in ends)), min(b, sum(max(e) for e in ends))
            lo.append(a)
            hi.append(b)
        self.target_low = np.array(lo, dtype=np.float64)
        self.target_high = np.array(hi, dtype=np.float64)

        self.door_mon_open = DoorTaskMonitor(self.robot.model, "open_fridge")
        self.door_mon_close = DoorTaskMonitor(self.robot.model, "close_fridge")
        self.mon = None
        self.placement = None
        self.steps = 0
        self.max_steps = int(round(self.max_seconds / DT))
        self.grasp_seen = False
        self.retrieved = False
        self.door_opened = False
        self.door_closed = False
        self.placed = False
        self.done = False

    def reset(
        self,
        *,
        bottle_xy: tuple[float, float] | None = None,
        base_pose: np.ndarray | None = None,
        joints: np.ndarray | None = None,
        door_angle_deg: float | None = None,
    ) -> np.ndarray:
        if door_angle_deg is None:
            door_angle_deg = 90.0 if self.goal == "close_fridge" else 0.0
        b_xy = None if bottle_xy is None else np.asarray(bottle_xy, dtype=np.float64)
        self.robot.reset(bottle_xyz=b_xy, base_pose=base_pose, joints=joints, settle_seconds=0.5)
        set_door_angle(self.robot.model, self.robot.data, math.radians(float(door_angle_deg)))
        for _ in range(50):
            self.robot._substep(np.zeros(3), self.robot.targets, None)

        self.door_mon_open.reset()
        self.door_mon_close.reset()
        self.mon = self._RetrievalMon(self.robot.model, self.robot.data)
        self.mon.check(self.robot.data)
        self.placement = self._PlacementMon(self.robot.model)
        self.steps = 0
        self.grasp_seen = False
        self.retrieved = False
        self.door_opened = False
        self.door_closed = False
        self.placed = False
        self.done = False
        return vla4_proprio_state(self.robot)

    def _substep_cb(self, data, prev_t):
        if self.goal == "full_chain":
            self.mon.check(data, prev_t)
            self.grasp_seen = self.grasp_seen or bool(self.mon.grasp_awarded)
            self.retrieved = self.retrieved or bool(self.mon.success)
            opened = self.grasp_seen and bool(self.robot.targets[5] >= 0.25)
            self.placement.check(data, release_requested=opened, retrieval_success=self.retrieved)
            if self.placement.last_result and self.placement.last_result.get("full_task_success"):
                self.placed = True
        if self.goal in ("open_fridge", "full_chain"):
            r = self.door_mon_open.update(data)
            self.door_opened = self.door_opened or bool(r["success"])
        # only credit door_closed in full_chain after placement succeeds
        if self.goal == "close_fridge" or (self.goal == "full_chain" and self.placed):
            r = self.door_mon_close.update(data)
            self.door_closed = self.door_closed or bool(r["success"])

    def step(self, a6: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        a6 = np.clip(np.asarray(a6, dtype=np.float64), -1.0, 1.0)
        base_vel = a6[:3] * BASE_SCALE
        d_tgt = np.array([a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float64) * TARGET_RATE * DT
        new_tgt = np.clip(self.robot.targets + d_tgt, self.target_low, self.target_high)
        self.robot.step(base_vel, new_tgt, dt=DT, substep_callback=self._substep_cb)
        self.steps += 1

        ang_deg = math.degrees(door_angle_rad(self.robot.model, self.robot.data))
        if self.goal == "open_fridge":
            success = self.door_opened
        elif self.goal == "close_fridge":
            success = self.door_closed
        else:
            success = bool(self.door_opened and self.retrieved and self.placed and self.door_closed)

        timeout = self.steps >= self.max_steps
        self.done = bool(success or timeout)
        info = {
            "steps": self.steps,
            "goal": self.goal,
            "door_angle_deg": round(ang_deg, 2),
            "door_opened": self.door_opened,
            "door_closed": self.door_closed,
            "retrieved": self.retrieved,
            "placed": self.placed,
            "success": success,
            "timeout": timeout,
            "bottle_tilt_deg": round(self.door_mon_open.last_bottle_tilt_deg, 2),
            "max_door_force_N": round(
                max(self.door_mon_open.max_door_contact_force_N, self.door_mon_close.max_door_contact_force_N), 2
            ),
        }
        return vla4_proprio_state(self.robot), self.done, info

    def close(self):
        if self.robot is not None:
            self.robot.close()
            self.robot = None
