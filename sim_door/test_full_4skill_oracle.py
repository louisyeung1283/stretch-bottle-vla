#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch as th
from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO / "pipeline"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from door_env import HingedFridgeEnv
from door_teacher import CloseFridgeTeacher, OpenFridgeTeacher
from m1_rl_compressed_teacher import (
    CompressedRLChainedTeacher,
    DEFAULT_ALPHA,
    DEFAULT_BC_MODEL,
    DEFAULT_RL_MODEL,
)
from s2_handoff import (
    OnboardDoorCloseDetector,
    OnboardDoorOpenDetector,
    OnboardPlaceDoneDetector,
    OnboardRetrieveHandoffDetector,
)
from s2_planner import SceneState, System2Planner
from stage2_gate0_bc_ppo import custom_ppo_objects


def run_4skill_test():
    th.set_num_threads(2)
    bc = PPO.load(str(DEFAULT_BC_MODEL), device="cpu", custom_objects=custom_ppo_objects())
    bc.policy.set_training_mode(False)
    rl = PPO.load(str(DEFAULT_RL_MODEL), device="cpu", custom_objects=custom_ppo_objects())
    rl.policy.set_training_mode(False)

    planner = System2Planner(backend="symbolic")
    cmd = "Open the fridge, put the blue bottle upright on the counter, and close the fridge door."
    plan = planner.plan(cmd, SceneState(door_open=False, holding_bottle=False))
    print(f"System 2 Plan for {cmd!r}: {plan.validated_skills}", flush=True)
    assert plan.validated_skills == ["open_fridge", "retrieve_bottle", "place_counter", "close_fridge"]

    test_cases = [
        ("lower", 58, (-0.08, -1.35)),
        ("middle", 62, (0.04, -1.38)),
        ("upper", 55, (-0.05, -1.34)),
    ]
    rows = []
    for sh, diam, bxy in test_cases:
        t0 = time.time()
        env = HingedFridgeEnv(shelf=sh, diameter_mm=diam, goal="full_chain", max_seconds=160.0)
        try:
            s10 = env.reset(
                bottle_xy=bxy,
                base_pose=np.array([0.08742, -0.43332, -math.pi / 2.0]),
                joints=np.array([0.65, 0.05, 0, 0, 0, 0.30]),
                door_angle_deg=0.0,
            )
            t_open = OpenFridgeTeacher()
            t_ret = CompressedRLChainedTeacher(bc, rl, DEFAULT_ALPHA, placement_ext=0.28, goal_id="retrieve_hold", hold_tail_steps=200)
            t_place = CompressedRLChainedTeacher(bc, rl, DEFAULT_ALPHA, placement_ext=0.28, goal_id="place_counter")
            t_close = CloseFridgeTeacher()

            dets = {
                "open_fridge": OnboardDoorOpenDetector(steady_steps=22),
                "retrieve_bottle": OnboardRetrieveHandoffDetector(steady_steps=32, v_th=0.0008),
                "place_counter": OnboardPlaceDoneDetector(dwell_steps=45),
                "close_fridge": OnboardDoorCloseDetector(steady_steps=22),
            }
            skill_idx = 0
            skill_steps = 0
            handoffs = {}
            done = False
            info = {}

            while not done and skill_idx < len(plan.validated_skills):
                sk = plan.validated_skills[skill_idx]
                if dets[sk].update(s10):
                    handoffs[sk] = {"step": env.steps, "door_deg": info.get("door_angle_deg"), "opened": env.door_opened, "ret": env.retrieved, "placed": env.placed, "closed": env.door_closed}
                    skill_idx += 1
                    skill_steps = 0
                    if skill_idx < len(plan.validated_skills) and plan.validated_skills[skill_idx] == "place_counter":
                        t_place.sync_from_live_state(env)
                    continue

                if sk == "open_fridge":
                    a6, _ = t_open.act(env)
                elif sk == "retrieve_bottle":
                    a6, _, _ = t_ret.act(env, sh, diam)
                elif sk == "place_counter":
                    a6, _, _ = t_place.act(env, sh, diam)
                else:
                    a6, _ = t_close.act(env)

                s10, done, info = env.step(a6)
                skill_steps += 1
                if skill_steps >= 1100 or env.mon.dropped:
                    break

            rec = {
                "shelf": sh, "diameter_mm": diam,
                "door_opened": bool(env.door_opened),
                "retrieved": bool(env.retrieved),
                "placed": bool(env.placed),
                "door_closed": bool(env.door_closed),
                "all4_ok": bool(env.door_opened and env.retrieved and env.placed and env.door_closed),
                "steps": int(env.steps),
                "handoffs": handoffs,
                "wall_s": round(time.time() - t0, 1),
            }
            rows.append(rec)
            print(json.dumps(rec), flush=True)
        finally:
            env.close()

    ok = sum(1 for r in rows if r["all4_ok"])
    print(f"FULL 4-SKILL CONTINUOUS ORACLE CHAIN: {ok}/{len(rows)} passed!", flush=True)
    assert ok == len(rows)


if __name__ == "__main__":
    run_4skill_test()
