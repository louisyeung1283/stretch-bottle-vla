import numpy as np


def wide_varied_goal_manager(base_cls, open_target=0.40, standoff_range=(0.045, 0.105), seed=0):
    rng = np.random.default_rng(int(seed) + 31337)
    standoff_m = float(rng.uniform(*standoff_range)) if standoff_range else 0.07

    class WideVariedGoalManager(base_cls):
        def reset(self, observation):
            super().reset(observation)
            self.joint_goal[5] = float(open_target)

        def step(self, observation):
            prev = self.phase
            ctx = super().step(observation)
            if prev == "wrist_align" and self.phase == "pregrasp":
                ext = float(self.plan["extension"])
                self.joint_goal[1] = float(np.clip(ext - standoff_m, 0.02, 0.48))
                self.joint_goal[5] = float(open_target)
                self.last_diagnostics["standoff_m"] = round(standoff_m, 4)
                self.last_diagnostics["open_target"] = float(open_target)
                ctx = self._context(self._validate(observation), fresh=True)
            return ctx

        @staticmethod
        def _grip_delta(obs, close=False):
            deflection = obs[19:21] - obs[33]
            if close and np.max(deflection) < 0.0004:
                return -0.0022
            if close and np.max(deflection) < 0.0010:
                return -0.0008
            desired_deflection = 0.0021
            return float(np.clip(0.5 * (np.mean(deflection) - desired_deflection), -0.00015, 0.00015))

    WideVariedGoalManager.__name__ = "WideVariedGoalManager"
    return WideVariedGoalManager, standoff_m


def make_wide_teacher(case, models_root, open_target=0.40, vary_standoff=True, standoff_range=(0.045, 0.105)):
    from feasibility_map import make_teacher
    from teacher_patches import GoalManagerModule

    env = make_teacher(case, models_root)
    gm = env.goal_manager
    srange = standoff_range if vary_standoff else None
    cls, standoff_m = wide_varied_goal_manager(
        gm.ObservationGoalManager, open_target=open_target, standoff_range=srange, seed=case["seed"]
    )
    env.goal_manager = GoalManagerModule(gm._module, cls)
    env._wide_meta = dict(open_target=float(open_target), standoff_m=round(standoff_m, 4))
    return env
