#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile
import time

DEFAULT_REPO = Path.home() / "ros2_projects/stretch4-hierarchical-vla"
DEFAULT_SIM = Path.home() / "ros2_projects/stretch4_mujoco/mobile_bc_teaching_v1"

SIM_KIT_GLOBS = (
    "*.py",
    "diameter_placement_v1/*.py",
    "diameter_placement_v1/source/nominal_inputs.zip",
    "full_sequence_rl_v1/*.py",
    "full_task_demos_v1/contract.py",
    "full_task_demos_v1/render.py",
    "full_task_demos_v1/spread_v1/evaluate_household.py",
    "full_task_demos_v1/spread_v1/fridge3.py",
    "full_task_demos_v1/stage_v1/grip_reflex.py",
    "full_task_demos_v1/outputs/spread_v1/region.json",
)


def _add_filtered_dir(tar: tarfile.TarFile, src: Path, arc_prefix: str):
    for p in sorted(src.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if p.is_file():
            rel = p.relative_to(src)
            tar.add(p, arcname=str(Path(arc_prefix) / rel))


def _add_qpos_dataset(tar: tarfile.TarFile, data_dir: Path, arc_name: str, expected_min: int) -> int:
    n = 0
    for mp in sorted(data_dir.glob("*/meta.json")):
        meta = json.loads(mp.read_text())
        if not meta.get("accepted"):
            continue
        ep = mp.parent
        npz = ep / "traj.npz"
        assert npz.exists(), f"Missing {npz}"
        tar.add(mp, arcname=f"{arc_name}/{ep.name}/meta.json")
        tar.add(npz, arcname=f"{arc_name}/{ep.name}/traj.npz")
        n += 1
    assert n >= expected_min, f"{data_dir}: found only {n} accepted episodes (expected >= {expected_min})"
    cs = data_dir / "collection_summary.json"
    if cs.exists():
        tar.add(cs, arcname=f"{arc_name}/collection_summary.json")
    return n


def build_place_bundle(repo: Path, sim_root: Path, data_place: Path, out_tar: Path) -> dict:
    t0 = time.time()
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    models_root = sim_root / "full_task_demos_v1/outputs/spread_v1/demos/models"

    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tar:
        n_eps = _add_qpos_dataset(tar, data_place, "data_s2_place", expected_min=200)
        for sh in ("lower", "middle", "upper"):
            mjb = models_root / sh / "verified_retrieval_build/bottle_60mm.mjb"
            assert mjb.exists(), f"Missing {mjb}"
            tar.add(mjb, arcname=f"models_3mjb/{sh}_bottle_60mm.mjb")
        sim_files = 0
        for pat in SIM_KIT_GLOBS:
            for p in sorted(sim_root.glob(pat)):
                if p.is_file():
                    rel = p.relative_to(sim_root)
                    tar.add(p, arcname=str(Path("sim_kit/mobile_bc_teaching_v1") / rel))
                    sim_files += 1
        for sub in ("pipeline", "sim_door", "cloud"):
            _add_filtered_dir(tar, repo / sub, sub)

    size_mb = round(out_tar.stat().st_size / (1024 * 1024), 2)
    return {
        "bundle": str(out_tar),
        "episodes": n_eps,
        "sim_kit_files": sim_files,
        "size_mb": size_mb,
        "wall_s": round(time.time() - t0, 1),
    }


def build_door_bundle(data_door: Path, out_tar: Path) -> dict:
    t0 = time.time()
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tar:
        n_eps = _add_qpos_dataset(tar, data_door, "data_door_240", expected_min=200)
    size_mb = round(out_tar.stat().st_size / (1024 * 1024), 2)
    return {
        "bundle": str(out_tar),
        "episodes": n_eps,
        "size_mb": size_mb,
        "wall_s": round(time.time() - t0, 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    p.add_argument("--sim-root", type=Path, default=DEFAULT_SIM)
    p.add_argument("--data-place", type=Path, default=Path("outputs/system2/data_s2_place"))
    p.add_argument("--data-door", type=Path, default=Path("outputs/system2/data_door_240"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/system2"))
    p.add_argument("--which", choices=("both", "place", "door"), default="both")
    args = p.parse_args()

    out = {}
    if args.which in ("both", "place"):
        out["place"] = build_place_bundle(args.repo, args.sim_root, args.data_place, args.out_dir / "s2_place_bundle.tar.gz")
    if args.which in ("both", "door"):
        out["door"] = build_door_bundle(args.data_door, args.out_dir / "s2_door_bundle.tar.gz")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
