#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np


def setup_imports(project_root: Path):
    demos = project_root / "full_task_demos_v1"
    spread = demos / "spread_v1"
    here = Path(__file__).resolve().parent
    for p in (str(here), str(spread), str(demos)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return demos


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True, help="Path to mobile_bc_teaching_v1")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--models-root", type=Path, default=None, help="Parent dir containing models/{lower,middle,upper}")
    p.add_argument("--target", type=int, default=250)
    p.add_argument("--max-cases", type=int, default=350)
    p.add_argument("--seed0", type=int, default=65000)
    p.add_argument("--open-target", type=float, default=0.40)
    p.add_argument("--no-vary-standoff", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--build-models-only", action="store_true")
    p.add_argument("--finalize", action="store_true")
    args = p.parse_args()

    demos = setup_imports(args.project_root.resolve())
    import mujoco
    if mujoco.__version__ != "3.5.0":
        raise SystemExit(f"Expected MuJoCo 3.5.0, got {mujoco.__version__}")

    from collect import collect_case
    from collect_spread import accepted_count, check_render, sample_case, sources
    from contract import WRIST_CAMERAS, save_json
    from counter30 import COMMAND
    from feasibility_map import build_models
    from wide_teacher import make_wide_teacher

    out = args.output.resolve()
    raw, renders = out / "raw", out / "renders"
    models_root = (args.models_root or out).resolve()
    region = json.loads(args.region.read_text())

    if args.build_models_only:
        lo, hi = region["diameter_mm"]
        build_models(models_root / "models", list(range(lo, hi + 1)))
        print(json.dumps({"models_built": str(models_root / "models"), "diameters": [lo, hi]}), flush=True)
        return

    if args.finalize:
        metas = []
        for f in sorted(raw.glob("*/episode.json")):
            m = json.loads(f.read_text())
            if m.get("accepted"):
                r = renders / m["case"]["id"]
                if not (r / "render.json").exists() or not check_render(r, m):
                    raise RuntimeError(f"Missing or invalid render for {m['case']['id']}")
                metas.append(m)
        if len(metas) < args.target:
            raise RuntimeError(f"Only {len(metas)} accepted demos, need {args.target}")
        kept = metas[:args.target]
        src = sources()
        collection = dict(
            schema="wide_household_collection_v1",
            task="household_fridge_wide",
            status="completed",
            target=args.target,
            accepted=len(kept),
            total_attempts=len(list(raw.glob("*/episode.json"))),
            open_target=args.open_target,
            vary_standoff=not args.no_vary_standoff,
            seed0=args.seed0,
            cameras=list(WRIST_CAMERAS),
            sources_unchanged=True,
            source_hashes=src,
            episodes=kept,
        )
        save_json(raw / "collection.json", collection)
        save_json(raw / "source_hashes.json", src)
        by_shelf = {}
        for m in kept:
            s = m["case"]["shelf"]
            by_shelf[s] = by_shelf.get(s, 0) + 1
        print(json.dumps(dict(status="finalized", accepted=len(kept), by_shelf=by_shelf,
                              frames=sum(m["frames"] for m in kept))), flush=True)
        return

    raw.mkdir(parents=True, exist_ok=True)
    renders.mkdir(parents=True, exist_ok=True)
    if not (models_root / "models/lower/verified_retrieval_build").exists():
        lo, hi = region["diameter_mm"]
        build_models(models_root / "models", list(range(lo, hi + 1)))

    for i in range(args.shard, args.max_cases, args.shards):
        if accepted_count(raw) >= args.target:
            break
        case = sample_case(i, region, args.seed0)
        case["id"] = f"w{i:04d}_{case['shelf']}_{case['diameter_mm']}mm"
        folder = raw / case["id"]
        render_dir = renders / case["id"]
        if (folder / "episode.json").exists():
            meta = json.loads((folder / "episode.json").read_text())
        else:
            if folder.exists():
                raise RuntimeError(f"Interrupted episode folder: {folder}")
            env = make_wide_teacher(
                case, models_root, open_target=args.open_target, vary_standoff=not args.no_vary_standoff
            )
            wide_meta = dict(env._wide_meta)
            try:
                meta = collect_case(env, case, folder, 4500, COMMAND)
            finally:
                env.close()
            meta["wide_teacher"] = wide_meta
            save_json(folder / "episode.json", meta)

        if meta.get("accepted") and not (render_dir / "render.json").exists():
            subprocess.run(
                [
                    sys.executable,
                    str(demos / "render.py"),
                    "--episode", str(folder),
                    "--setup-dir", str(models_root / "models" / case["shelf"]),
                    "--third-camera", "wrist",
                    "--output", str(render_dir),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            if not check_render(render_dir, meta):
                raise RuntimeError(f"Render coverage check failed for {case['id']}")

        print(json.dumps(dict(
            shard=args.shard, case=case["id"], accepted=bool(meta.get("accepted")),
            frames=meta.get("frames", 0), reason=meta.get("reason"),
            standoff_m=meta.get("wide_teacher", {}).get("standoff_m"),
            total_accepted=accepted_count(raw),
        )), flush=True)


if __name__ == "__main__":
    main()
