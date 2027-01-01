#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

DT = 0.05
GAMMA = 0.997
REWARD_VERSION = "stage2a_v3_20hz_clean"
BASE_SCALE = np.array([0.3, 0.3, 1.0], dtype=np.float64)
TARGET_RATE = np.array([0.06, 0.10, 0.40, 0.40, 0.40, 0.05], dtype=np.float64)
SHELF_TOPS = {"lower": 0.40, "middle": 0.72, "upper": 1.15}
OBS_DIM = 36
ACT_DIM = 6

CURRICULUM_CONFIGS = {
    "single": dict(shelves=("middle",), diameters=(60,)),
    "multi_diameter": dict(shelves=("middle",), diameters=tuple(range(50, 71))),
    "all_shelves": dict(shelves=("lower", "middle", "upper"), diameters=tuple(range(50, 71))),
}


def _setup_sim_imports(project_root: Path):
    project_root = project_root.resolve()
    setup_dir = project_root / "diameter_placement_v1"
    demos_dir = project_root / "full_task_demos_v1"
    for p in (project_root, setup_dir, demos_dir, demos_dir / "spread_v1"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


class StretchRetrievalRLEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        project_root: str | Path,
        models_dir: str | Path,
        region_path: str | Path,
        curriculum: str = "single",
        init_mode: str = "standard",
        max_seconds: float = 50.0,
        settle_seconds: float = 0.5,
        seed: int = 0,
        phased_lift_margin: bool = False,
    ):
        super().__init__()
        if curriculum not in CURRICULUM_CONFIGS:
            raise ValueError(f"Unknown curriculum {curriculum}; choose from {list(CURRICULUM_CONFIGS)}")
        if init_mode not in ("standard", "near_fridge", "mixed"):
            raise ValueError(f"Unknown init_mode {init_mode}; choose from ('standard', 'near_fridge', 'mixed')")

        self.project_root = Path(project_root).resolve()
        self.models_dir = Path(models_dir).resolve()
        self.region = json.loads(Path(region_path).read_text())
        self.curriculum = curriculum
        self.init_mode = init_mode
        self.max_seconds = float(max_seconds)
        self.settle_seconds = float(settle_seconds)
        self.phased_lift_margin = bool(phased_lift_margin)

        cfg = CURRICULUM_CONFIGS[curriculum]
        self.shelves = cfg["shelves"]
        self.diameters = cfg["diameters"]

        _setup_sim_imports(self.project_root)
        from stretch_mobile_robot import JOINT_NAMES, MobileRobot, TARGET_NAMES
        from stretch_mobile_task_v3 import MobileTaskMonitorV3
        from test_stretch_motion import MotionAbort

        self._MobileRobot = MobileRobot
        self._Monitor = MobileTaskMonitorV3
        self._MotionAbort = MotionAbort
        self._JOINT_NAMES = tuple(JOINT_NAMES)
        self._TARGET_NAMES = tuple(TARGET_NAMES)

        self._robot_cache: dict[tuple[str, int], Any] = {}
        self._limits_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        self._feasible_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for shelf in self.shelves:
            r_sh = self.region["shelves"][shelf]
            pts = np.asarray([p["xy"] for p in r_sh["points"]], dtype=np.float64)
            ok = np.asarray([p["accepted"] for p in r_sh["points"]], dtype=bool)
            self._feasible_cache[shelf] = (pts, ok, r_sh["x"], r_sh["y"])

        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self.robot = None
        self.mon = None
        self.target_low = None
        self.target_high = None
        self.current_shelf = None
        self.current_diameter = None
        self.case_xy = None
        self.steps = 0
        self.started = 0.0
        self.done = True
        self.reason = None
        self.grasp_awarded_paid = False
        self.prev_potential = 0.0
        self.return_total = 0.0
        self._step_force_pen = 0.0
        self._step_fixture_pen = 0.0
        self._step_max_force = 0.0

    def _get_robot(self, shelf: str, diameter_mm: int):
        key = (shelf, int(diameter_mm))
        if key not in self._robot_cache:
            mjb = self.models_dir / shelf / "verified_retrieval_build" / f"bottle_{int(diameter_mm)}mm.mjb"
            if not mjb.exists():
                raise FileNotFoundError(f"Missing verified household fridge model: {mjb}")
            class _BinarySpec:
                @classmethod
                def from_file(cls, filename):
                    return cls()

                def compile(self):
                    return mujoco.MjModel.from_binary_path(str(mjb))

            with patch.object(mujoco, "MjSpec", _BinarySpec):
                r = self._MobileRobot(scene=mjb)
            lo, hi = [], []
            for names in (("lift",), ("arm",), ("wrist_yaw",), ("wrist_pitch",), ("wrist_roll",), self._JOINT_NAMES[-2:]):
                a, b = -np.inf, np.inf
                for n in names:
                    mp, m = r.maps[n], r.model
                    lims = m.actuator_ctrlrange[mp.actuator] / mp.gear
                    a, b = max(a, float(min(lims))), min(b, float(max(lims)))
                    if all(m.jnt_limited[j] for j in mp.joints):
                        ends = [c * m.jnt_range[j] for j, c in zip(mp.joints, mp.coefficients)]
                        a = max(a, float(sum(min(e) for e in ends)))
                        b = min(b, float(sum(max(e) for e in ends)))
                lo.append(a)
                hi.append(b)
            self._robot_cache[key] = r
            self._limits_cache[key] = (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
        return self._robot_cache[key], self._limits_cache[key]

    def _sample_feasible_xy(self, shelf: str, rng: np.random.Generator) -> np.ndarray:
        pts, ok, xr, yr = self._feasible_cache[shelf]
        for _ in range(10000):
            xy = np.array([rng.uniform(*xr), rng.uniform(*yr)], dtype=np.float64)
            if ok[int(np.argmin(np.linalg.norm(pts - xy, axis=1)))]:
                return xy
        valid_pts = pts[ok]
        return valid_pts[int(rng.integers(len(valid_pts)))].copy()

    def _callback(self, data, previous):
        self.mon.check(data, previous)
        dt = max(0.0, float(data.time - previous))
        if not self.mon.force_sample_complete:
            raise RuntimeError("Incomplete physics-step force sample")
        fmax = float(np.max(self.mon.grip_forces))
        if fmax > self._step_max_force:
            self._step_max_force = fmax
        if fmax > 7.5:
            self._step_force_pen += dt * min(0.08 * (fmax - 7.5), 0.30)
        fix_f = float(self.mon.incidental_normal_force_N.get("robot_fixture", 0.0))
        if fix_f > 0.0:
            self._step_fixture_pen += dt * 0.01 * min(fix_f, 20.0)

    def _potential(self) -> float:
        r, mon = self.robot, self.mon
        gp, _ = r.grasp_pose()
        bp, _ = r.bottle_pose()
        dist = float(np.linalg.norm(bp - gp))
        p_reach = 0.75 * np.exp(-dist / 0.35) + 0.75 * np.exp(-dist / 0.08)
        grip_avg = 0.5 * float(r.actual_joints()[5] + r.actual_joints()[6])
        if dist > 0.06:
            p_open = 0.20 * float(np.clip((grip_avg - 0.25) / 0.15, 0.0, 1.0))
        else:
            p_open = 0.20

        gf = mon.grip_forces
        fmax = float(np.max(gf))
        force_ok = float(np.clip((9.5 - fmax) / 2.0, 0.0, 1.0))
        bilateral = bool(np.all(gf > 0.5))
        p_contact = 0.60 * force_ok if bilateral else 0.0

        if mon.held:
            cz = float(mon.lower[2] - mon.shelf)
            cy = float(mon.lower[1] - mon.front)
            ext_clear = float(np.clip((mon.lower[1] - (mon.front - 0.50)) / 0.52, 0.0, 1.0))
            hold_prog = float(np.clip(mon.stable_hold_seconds / mon.REQUIRED_STABLE_HOLD, 0.0, 1.0))
            if self.phased_lift_margin:
                lift_break = float(np.clip(cz / 0.010, 0.0, 1.0))
                outside = float(np.clip((cy + 0.12) / 0.12, 0.0, 1.0))
                lift_margin = float(np.clip((cz - 0.010) / 0.050, 0.0, 1.0))
                p_lift = force_ok * (0.90 * lift_break + 1.30 * lift_break * ext_clear + 1.00 * outside * lift_margin) + 0.80 * hold_prog
            else:
                lift_clear = float(np.clip(cz / 0.04, 0.0, 1.0))
                p_lift = force_ok * (1.20 * lift_clear + 1.50 * lift_clear * ext_clear) + 1.00 * hold_prog
        else:
            p_lift = 0.0
        return float(p_reach + p_open + p_contact + p_lift)

    def _get_obs(self) -> np.ndarray:
        r, mon = self.robot, self.mon
        m, d = r.model, r.data
        pose = r.base_pose()
        bv = np.zeros(6)
        bv_obj = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, r.base_body, bv, 1)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, r.bottle_body, bv_obj, 0)

        actual = r.actual_joints()
        qv = [
            sum(c * d.qvel[m.jnt_dofadr[j]] for j, c in zip(r.maps[n].joints, r.maps[n].coefficients))
            for n in self._JOINT_NAMES
        ]
        lift_q, arm_q = float(actual[0]), float(actual[1])
        grip_l, grip_r = float(actual[5]), float(actual[6])
        grip_avg = 0.5 * (grip_l + grip_r)
        grip_tgt = float(r.targets[5])
        defl_l = (grip_l - grip_tgt) / 0.002
        defl_r = (grip_r - grip_tgt) / 0.002

        gp, _ = r.grasp_pose()
        bp, _ = r.bottle_pose()
        rel_w = bp - gp
        c, s = np.cos(pose[2]), np.sin(pose[2])
        rel_base = np.array([c * rel_w[0] + s * rel_w[1], -s * rel_w[0] + c * rel_w[1], rel_w[2]], dtype=np.float64)
        dist = float(np.linalg.norm(rel_w))

        shelf_top = SHELF_TOPS[self.current_shelf]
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
                float(r.targets[0]), float(r.targets[1]) / 0.5, grip_tgt / 0.4,
                rel_base[0] / 0.5, rel_base[1] / 0.5, rel_base[2] / 0.5, dist,
                clear_z / 0.05, clear_y / 0.5,
                (float(self.current_diameter) - 60.0) / 10.0, shelf_top,
                bv_obj[3] / 0.1, bv_obj[4] / 0.1, bv_obj[5] / 0.1,
                float(gf[0]) / 8.0, float(gf[1]) / 8.0,
                bilateral, float(mon.held), float(mon.grasp_awarded), hold_prog,
                min(fix_f / 20.0, 2.0),
            ],
            dtype=np.float32,
        )
        obs = np.clip(obs, -10.0, 10.0)
        assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all(), f"Bad obs: {obs.shape}"
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        opts = options or {}

        shelf = opts.get("shelf", str(self.shelves[int(self._rng.integers(len(self.shelves)))]))
        diam = int(opts.get("diameter_mm", int(self.diameters[int(self._rng.integers(len(self.diameters)))])))
        xy = np.asarray(opts["bottle_xy"], dtype=np.float64) if "bottle_xy" in opts else self._sample_feasible_xy(shelf, self._rng)
        settle = float(opts.get("settle_seconds", self.settle_seconds))
        init_mode = opts.get("init_mode", self.init_mode)

        self.current_shelf = shelf
        self.current_diameter = diam
        self.case_xy = xy.copy()
        self.robot, (self.target_low, self.target_high) = self._get_robot(shelf, diam)

        base_pose = None
        joints = None
        use_near = (init_mode == "near_fridge") or (init_mode == "mixed" and self._rng.random() < 0.5)
        if use_near:
            bx = float(np.clip(xy[0] + self._rng.uniform(-0.10, 0.10), -0.24, 0.30))
            by = float(self._rng.uniform(-0.50, -0.42))
            byaw = float(-np.pi / 2.0 + self._rng.uniform(-0.08, 0.08))
            base_pose = np.array([bx, by, byaw], dtype=np.float64)
            shelf_z = SHELF_TOPS[shelf]
            lift_init = float(np.clip(shelf_z - 0.04 + self._rng.uniform(-0.05, 0.07), 0.36, 1.05))
            joints = np.array([lift_init, 0.03, 0.0, 0.0, 0.0, 0.38], dtype=np.float64)

        self.robot.reset(bottle_xyz=self.case_xy, base_pose=base_pose, joints=joints, settle_seconds=settle)
        self.mon = self._Monitor(self.robot.model, self.robot.data)
        try:
            self.mon.check(self.robot.data)
        except self._MotionAbort:
            self.robot.reset(bottle_xyz=self.case_xy, base_pose=None, joints=None, settle_seconds=settle)
            self.mon = self._Monitor(self.robot.model, self.robot.data)
            self.mon.check(self.robot.data)

        self.steps = 0
        self.started = float(self.robot.data.time)
        self.done = False
        self.reason = None
        self.grasp_awarded_paid = False
        self.return_total = 0.0
        self.prev_potential = self._potential()
        return self._get_obs(), self._info()

    @staticmethod
    def map_action_6_to_9(action_6: np.ndarray) -> np.ndarray:
        a6 = np.clip(np.asarray(action_6, dtype=np.float64), -1.0, 1.0)
        return np.array([a6[0], a6[1], a6[2], a6[3], a6[4], 0.0, 0.0, 0.0, a6[5]], dtype=np.float64)

    @staticmethod
    def map_action_9_to_6(action_9: np.ndarray) -> np.ndarray:
        a9 = np.asarray(action_9, dtype=np.float32)
        return np.array([a9[0], a9[1], a9[2], a9[3], a9[4], a9[8]], dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset() before step()")
        a9 = self.map_action_6_to_9(action)
        targets = np.clip(self.robot.targets + a9[3:] * TARGET_RATE * DT, self.target_low, self.target_high)

        self._step_force_pen = 0.0
        self._step_fixture_pen = 0.0
        self._step_max_force = 0.0
        failed = False
        try:
            self.robot.step(a9[:3] * BASE_SCALE, targets, DT, substep_callback=self._callback)
        except self._MotionAbort as exc:
            failed = True
            self.reason = str(exc)

        self.steps += 1
        success = bool(not failed and self.mon.success)
        terminated = bool(success or failed)
        truncated = bool(not terminated and (float(self.robot.data.time) - self.started) >= self.max_seconds - 1e-8)
        if success:
            self.reason = "retrieval_success"
        elif truncated:
            self.reason = "time_limit"

        if failed:
            new_pot = 0.0
        elif success:
            new_pot = self.prev_potential
        else:
            new_pot = self._potential()
        r_progress = new_pot - self.prev_potential
        self.prev_potential = new_pot

        r_grasp_once = 0.0
        if not failed and self.mon.grasp_awarded and not self.grasp_awarded_paid:
            r_grasp_once = 5.0
            self.grasp_awarded_paid = True

        r_drag = 0.0
        if self.phased_lift_margin and not failed and self.mon.held:
            cz_now = float(self.mon.lower[2] - self.mon.shelf)
            cy_now = float(self.mon.lower[1] - self.mon.front)
            if cy_now <= -0.10 and cz_now < 0.004 and (float(a9[0]) < -0.05 or float(a9[4]) < -0.05):
                r_drag = -0.02

        if success:
            r_terminal = 50.0 if float(self.mon.force_over8_seconds) <= 0.0 else 35.0
            if self.phased_lift_margin:
                cz_end = float(self.mon.lower[2] - self.mon.shelf)
                r_terminal += 12.0 * float(np.clip((cz_end - 0.030) / 0.025, 0.0, 1.0))
        elif failed:
            r_terminal = -2.0
        else:
            r_terminal = 0.0
        r_time = -0.01

        reward = float(
            r_progress + r_grasp_once + r_terminal + r_time + r_drag
            - self._step_force_pen - self._step_fixture_pen
        )
        self.return_total += reward
        self.done = terminated or truncated

        info = self._info()
        info["reward_parts"] = dict(
            progress=round(r_progress, 4),
            grasp_once=r_grasp_once,
            terminal=r_terminal,
            force_pen=round(-self._step_force_pen, 4),
            fixture_pen=round(-self._step_fixture_pen, 4),
        )
        return self._get_obs(), reward, terminated, truncated, info

    def _info(self) -> dict[str, Any]:
        mon = self.mon
        return dict(
            shelf=self.current_shelf,
            diameter_mm=int(self.current_diameter),
            bottle_xy=[round(float(self.case_xy[0]), 4), round(float(self.case_xy[1]), 4)],
            steps=int(self.steps),
            simulated_seconds=round(float(self.robot.data.time) - self.started, 2),
            grasp=bool(mon.grasp_awarded),
            held=bool(mon.held),
            retrieved=bool(mon.success),
            is_success=bool(self.reason == "retrieval_success"),
            dropped=bool(mon.dropped),
            peak_force_N=round(float(np.max(mon.peak_grip_forces)), 2),
            force_over8_s=round(float(mon.force_over8_seconds), 3),
            fixture_impulse_Ns=round(float(mon.incidental_normal_impulse_Ns.get("robot_fixture", 0.0)), 3),
            stable_hold_s=round(float(mon.stable_hold_seconds), 2),
            final_cz_mm=round(float(mon.lower[2] - mon.shelf) * 1000.0, 1),
            final_cy_mm=round(float(mon.lower[1] - mon.front) * 1000.0, 1),
            return_total=round(float(self.return_total), 3),
            reason=self.reason,
        )

    def close(self):
        for r in self._robot_cache.values():
            try:
                r.close()
            except Exception:
                pass
        self._robot_cache.clear()
        self._limits_cache.clear()
        self.robot = None
        super().close()


def replay_demos_for_rlpd(
    env: StretchRetrievalRLEnv,
    demos_raw_dir: Path,
    max_demos: int = 30,
    shelves: tuple[str, ...] | None = None,
    diameters: tuple[int, ...] | None = None,
):
    transitions = []
    stats = dict(attempted=0, retrieved=0, transitions=0)
    shelf_set = set(shelves) if shelves else set(env.shelves)
    diam_set = set(diameters) if diameters else set(env.diameters)

    for ep_dir in sorted(demos_raw_dir.glob("w*")):
        if stats["attempted"] >= max_demos:
            break
        meta_p = ep_dir / "episode.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        if not meta.get("accepted"):
            continue
        case = meta["case"]
        if case["shelf"] not in shelf_set or int(case["diameter_mm"]) not in diam_set:
            continue
        stats["attempted"] += 1
        with np.load(ep_dir / "trajectory.npz", allow_pickle=False) as z:
            acts = z["action"]
        obs, _ = env.reset(
            seed=int(case["seed"]),
            options=dict(
                shelf=case["shelf"],
                diameter_mm=int(case["diameter_mm"]),
                bottle_xy=case["bottle_xy"],
                settle_seconds=2.0,
                init_mode="standard",
            ),
        )
        ep_trans = []
        ok = False
        for a9 in acts:
            a6 = env.map_action_9_to_6(a9)
            nobs, rew, term, trunc, info = env.step(a6)
            ep_trans.append((obs.copy(), a6.copy(), float(rew), nobs.copy(), bool(term)))
            obs = nobs
            if term or trunc:
                ok = bool(info["is_success"])
                break
        if ok:
            stats["retrieved"] += 1
            transitions.extend(ep_trans)
    stats["transitions"] = len(transitions)
    return transitions, stats


def _replay_demo_chunk(args_tuple):
    project_root, models_dir, region_path, curriculum, max_seconds, ep_dirs = args_tuple
    env = StretchRetrievalRLEnv(
        project_root=Path(project_root),
        models_dir=Path(models_dir),
        region_path=Path(region_path),
        curriculum=curriculum,
        init_mode="standard",
        max_seconds=max_seconds,
        settle_seconds=2.0,
        seed=0,
    )
    out = []
    attempted = 0
    retrieved = 0
    try:
        for ep_dir_str in ep_dirs:
            ep_dir = Path(ep_dir_str)
            meta = json.loads((ep_dir / "episode.json").read_text())
            case = meta["case"]
            attempted += 1
            with np.load(ep_dir / "trajectory.npz", allow_pickle=False) as z:
                acts = z["action"]
            obs, _ = env.reset(
                seed=int(case["seed"]),
                options=dict(
                    shelf=case["shelf"],
                    diameter_mm=int(case["diameter_mm"]),
                    bottle_xy=case["bottle_xy"],
                    settle_seconds=2.0,
                    init_mode="standard",
                ),
            )
            ep_trans = []
            ok = False
            for a9 in acts:
                a6 = env.map_action_9_to_6(a9)
                nobs, rew, term, trunc, info = env.step(a6)
                ep_trans.append((obs.copy(), a6.copy(), float(rew), nobs.copy(), bool(term)))
                obs = nobs
                if term or trunc:
                    ok = bool(info["is_success"])
                    break
            if ok:
                retrieved += 1
                out.append(ep_trans)
    finally:
        env.close()
    return out, attempted, retrieved


def replay_demos_parallel(
    project_root: Path,
    models_dir: Path,
    region_path: Path,
    curriculum: str,
    demos_raw_dir: Path,
    max_demos: int = 50,
    max_seconds: float = 50.0,
    n_workers: int = 8,
):
    import concurrent.futures
    import multiprocessing as mp

    cfg = CURRICULUM_CONFIGS[curriculum]
    shelf_set = set(cfg["shelves"])
    diam_set = set(cfg["diameters"])

    matched: list[str] = []
    for ep_dir in sorted(demos_raw_dir.glob("w*")):
        if len(matched) >= max_demos:
            break
        meta_p = ep_dir / "episode.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        if not meta.get("accepted"):
            continue
        case = meta["case"]
        if case["shelf"] not in shelf_set or int(case["diameter_mm"]) not in diam_set:
            continue
        matched.append(str(ep_dir))

    if not matched:
        return [], dict(attempted=0, retrieved=0, transitions=0)

    n_w = max(1, min(int(n_workers), len(matched)))
    chunks = [matched[i::n_w] for i in range(n_w)]
    tasks = [
        (str(project_root), str(models_dir), str(region_path), curriculum, float(max_seconds), ch)
        for ch in chunks
        if ch
    ]

    transitions = []
    attempted = 0
    retrieved = 0
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for ep_list, att, ret in ex.map(_replay_demo_chunk, tasks):
            attempted += att
            retrieved += ret
            for ep_trans in ep_list:
                transitions.extend(ep_trans)

    stats = dict(attempted=attempted, retrieved=retrieved, transitions=len(transitions), workers=len(tasks))
    return transitions, stats
