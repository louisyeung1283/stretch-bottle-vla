#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage2_rl_env import CURRICULUM_CONFIGS, SHELF_TOPS, StretchRetrievalRLEnv, _setup_sim_imports
from train_stage2a_rl import build_eval_cases
from wide_teacher import make_wide_teacher


def _teacher_worker(args_tuple):
    project_root, models_dir, region_path, curriculum, max_seconds, cases = args_tuple
    _setup_sim_imports(Path(project_root))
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
    from contract import DT, executed_action
    eps = []
    try:
        for c in cases:
            t_case = dict(
                id=c["id"],
                shelf=c["shelf"],
                shelf_top_m=float(SHELF_TOPS[c["shelf"]]),
                diameter_mm=int(c["diameter_mm"]),
                bottle_xy=c["bottle_xy"],
                seed=int(c["seed"]),
            )
            t_env = make_wide_teacher(t_case, Path(models_dir).parent, open_target=0.40, vary_standoff=False)
            try:
                t_env.reset(seed=int(c["seed"]), options={"bottle_xy": c["bottle_xy"]})
            except Exception:
                pass
            t_robot = t_env.robot
            orig_step = t_robot.step
            captured = []

            def cap_step(velocity, targets, dt=DT, substep_callback=None):
                captured.append((np.asarray(velocity).copy(), np.asarray(targets).copy()))
                return orig_step(velocity, targets, dt, substep_callback=substep_callback)

            t_robot.step = cap_step
            obs, _ = env.reset(
                seed=int(c["seed"]),
                options=dict(
                    shelf=c["shelf"],
                    diameter_mm=int(c["diameter_mm"]),
                    bottle_xy=c["bottle_xy"],
                    settle_seconds=2.0,
                    init_mode="standard",
                ),
            )
            done = False
            info = {}
            while not done:
                captured.clear()
                t_before = t_robot.targets.copy()
                try:
                    _, _, t_term, t_trunc, _ = t_env.step(np.zeros(9, np.float32))
                except Exception:
                    t_term, t_trunc = True, False
                if captured:
                    vel, tgts = captured[0]
                    a9 = executed_action(vel, t_before, tgts)
                else:
                    a9 = np.zeros(9, dtype=np.float64)
                a6 = env.map_action_9_to_6(a9)
                obs, _, term, trunc, info = env.step(a6)
                done = term or trunc or t_term or t_trunc
            t_robot.step = orig_step
            t_env.close()
            info["id"] = c["id"]
            eps.append(info)
    finally:
        env.close()
    return eps


def summarize(eps: list[dict]) -> dict:
    n = len(eps)
    out = dict(
        episodes=n,
        grasp=sum(e["grasp"] for e in eps),
        retrieved=sum(e["is_success"] for e in eps),
        dropped=sum(e["dropped"] for e in eps),
        grasp_rate=round(sum(e["grasp"] for e in eps) / max(n, 1), 3),
        success_rate=round(sum(e["is_success"] for e in eps) / max(n, 1), 3),
        median_peak_force_N=round(float(np.median([e["peak_force_N"] for e in eps])), 2) if n else 0.0,
        over8_count=sum(e["force_over8_s"] > 0.0 for e in eps),
        clean_success=sum(e["is_success"] and e["force_over8_s"] <= 0.0 for e in eps),
        mean_return=round(float(np.mean([e["return_total"] for e in eps])), 2) if n else 0.0,
        mean_steps=round(float(np.mean([e["steps"] for e in eps])), 1) if n else 0.0,
        mean_fix_Ns=round(float(np.mean([e["fixture_impulse_Ns"] for e in eps])), 3) if n else 0.0,
    )
    shelves = sorted({e["shelf"] for e in eps})
    if len(shelves) > 1:
        per_shelf = {}
        for sh in shelves:
            sub = [e for e in eps if e["shelf"] == sh]
            per_shelf[sh] = dict(
                episodes=len(sub),
                grasp=sum(e["grasp"] for e in sub),
                retrieved=sum(e["is_success"] for e in sub),
                clean_success=sum(e["is_success"] and e["force_over8_s"] <= 0.0 for e in sub),
                over8=sum(e["force_over8_s"] > 0.0 for e in sub),
                med_F=round(float(np.median([e["peak_force_N"] for e in sub])), 2),
                mean_steps=round(float(np.mean([e["steps"] for e in sub])), 1),
            )
        out["per_shelf"] = per_shelf
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curriculum", choices=tuple(CURRICULUM_CONFIGS.keys()), default="all_shelves")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--n-episodes", type=int, default=30)
    p.add_argument("--seed0", type=int, default=90000)
    p.add_argument("--max-seconds", type=float, default=50.0)
    p.add_argument("--n-workers", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    cases = build_eval_cases(args.region, args.curriculum, args.n_episodes, seed0=args.seed0)
    n_w = max(1, min(args.n_workers, len(cases)))
    chunks = [cases[i::n_w] for i in range(n_w)]
    tasks = [
        (str(args.project_root), str(args.models_dir), str(args.region), args.curriculum, float(args.max_seconds), ch)
        for ch in chunks if ch
    ]
    all_eps = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for ch_eps in ex.map(_teacher_worker, tasks):
            all_eps.extend(ch_eps)
    all_eps.sort(key=lambda e: e["id"])
    res = summarize(all_eps)
    res["wall_s"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=res, episodes=all_eps), indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
