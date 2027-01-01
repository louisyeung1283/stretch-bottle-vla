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

from eval_teacher_ceiling import _teacher_worker, summarize as teacher_summarize
from stage2_residual_rl import evaluate_residual_parallel
from train_stage2a_rl import build_eval_cases


def eval_teacher(project_root: Path, models_dir: Path, region: Path, cases: list[dict], n_workers: int = 5):
    n_w = max(1, min(n_workers, len(cases)))
    chunks = [cases[i::n_w] for i in range(n_w)]
    tasks = [
        (str(project_root), str(models_dir), str(region), "all_shelves", 50.0, ch)
        for ch in chunks if ch
    ]
    eps = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for ch_eps in ex.map(_teacher_worker, tasks):
            eps.extend(ch_eps)
    eps.sort(key=lambda e: e["id"])
    return teacher_summarize(eps), eps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--bc-model", type=Path, required=True)
    p.add_argument("--rl-model", type=Path, required=True)
    p.add_argument("--alpha", type=str, default="0.08,0.08,0.04,0.60,0.60,0.50")
    p.add_argument("--n-workers", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    alpha = np.array([float(x) for x in args.alpha.split(",")], dtype=np.float32)
    t0 = time.time()

    unseen_cases = build_eval_cases(args.region, "all_shelves", 30, seed0=95000)
    dev_cases = build_eval_cases(args.region, "all_shelves", 30, seed0=90000)

    print("=== Evaluating UNSEEN 30-case 3-shelf test set (seed0=95000) ===", flush=True)
    t_unseen, t_unseen_eps = eval_teacher(args.project_root, args.models_dir, args.region, unseen_cases, args.n_workers)
    print(json.dumps({"unseen30_teacher": t_unseen}), flush=True)

    bc_unseen, bc_unseen_eps = evaluate_residual_parallel(
        args.project_root, args.models_dir, args.region, args.bc_model.resolve(),
        "all_shelves", 50.0, alpha, True, "ppo", None, unseen_cases, n_workers=args.n_workers,
    )
    print(json.dumps({"unseen30_bc": bc_unseen}), flush=True)

    rl_unseen, rl_unseen_eps = evaluate_residual_parallel(
        args.project_root, args.models_dir, args.region, args.bc_model.resolve(),
        "all_shelves", 50.0, alpha, True, "ppo", args.rl_model.resolve(), unseen_cases, n_workers=args.n_workers,
    )
    print(json.dumps({"unseen30_rl": rl_unseen}), flush=True)

    rl_dev, rl_dev_eps = evaluate_residual_parallel(
        args.project_root, args.models_dir, args.region, args.bc_model.resolve(),
        "all_shelves", 50.0, alpha, True, "ppo", args.rl_model.resolve(), dev_cases, n_workers=args.n_workers,
    )
    bc_dev, bc_dev_eps = evaluate_residual_parallel(
        args.project_root, args.models_dir, args.region, args.bc_model.resolve(),
        "all_shelves", 50.0, alpha, True, "ppo", None, dev_cases, n_workers=args.n_workers,
    )
    t_dev_path = args.output.parent / "teacher_ceiling_all3_30.json"
    if t_dev_path.exists():
        t_dev_raw = json.loads(t_dev_path.read_text())
        t_dev, t_dev_eps = t_dev_raw["summary"], t_dev_raw["episodes"]
    else:
        t_dev, t_dev_eps = eval_teacher(args.project_root, args.models_dir, args.region, dev_cases, args.n_workers)

    def combine60(e1, e2):
        return teacher_summarize(e1 + e2)

    out_data = dict(
        rl_model=str(args.rl_model.resolve()),
        wall_s=round(time.time() - t0, 1),
        dev30=dict(teacher=t_dev, bc=bc_dev, rl=rl_dev),
        unseen30=dict(teacher=t_unseen, bc=bc_unseen, rl=rl_unseen),
        combined60=dict(
            teacher=combine60(t_dev_eps, t_unseen_eps),
            bc=combine60(bc_dev_eps, bc_unseen_eps),
            rl=combine60(rl_dev_eps, rl_unseen_eps),
        ),
        episodes=dict(
            unseen30_teacher=t_unseen_eps,
            unseen30_bc=bc_unseen_eps,
            unseen30_rl=rl_unseen_eps,
            dev30_rl=rl_dev_eps,
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_data, indent=2) + "\n")
    print("=== COMBINED 60-CASE 3-SHELF PROOF (30 dev + 30 brand-new unseen) ===", flush=True)
    print(json.dumps(out_data["combined60"], indent=2), flush=True)


if __name__ == "__main__":
    main()
