#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(HERE), str(REPO / "sim_door")):
    if p not in sys.path:
        sys.path.insert(0, p)

from s2_eval_cloud import _make_direct_env_cloud, _render_cams, _setup_sim_imports
from stage4_vla_common import VLA4_CAMERAS


def _read_saved_frame(ep_dir: Path, z, cam: str, t: int) -> np.ndarray:
    off = z[f"off_{cam}"]
    with (ep_dir / f"cam_{cam}.bin").open("rb") as f:
        f.seek(int(off[t]))
        raw = f.read(int(off[t + 1] - off[t]))
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)


def verify_dataset(
    mode: str,
    data_dir: Path,
    project_root: Path,
    models_dir: Path | None,
    n_eps: int = 3,
    max_abs_diff: float = 2.0,
) -> dict:
    _setup_sim_imports(project_root)
    from render import HEIGHT, WIDTH, camera_objects

    eps = []
    for mp in sorted(data_dir.glob("*/meta.json")):
        m = json.loads(mp.read_text())
        if m.get("accepted") and m.get("rendered"):
            eps.append((mp.parent, m))
    assert eps, f"No accepted rendered episodes in {data_dir}"
    picked = []
    for sh in ("lower", "middle", "upper"):
        for ep, meta in eps:
            if meta.get("case", {}).get("shelf") == sh:
                picked.append((ep, meta))
                break
    for item in eps:
        if len(picked) >= n_eps:
            break
        if item not in picked:
            picked.append(item)
    picked = picked[:n_eps]

    results = []
    for ep, meta in picked:
        case = meta["case"]
        z = np.load(ep / "traj.npz", allow_pickle=False)
        has_qpos = "qpos" in z.files
        n_frames = len(z["state"])
        check_ts = [0, min(n_frames - 1, n_frames // 2), n_frames - 1] if has_qpos else [0]

        if mode == "door":
            from door_env import HingedFridgeEnv
            g = str(meta.get("goal_id", "open_fridge"))
            if g not in ("open_fridge", "close_fridge", "full_chain"):
                g = "full_chain"
            env = HingedFridgeEnv(project_root, case["shelf"], int(case["diameter_mm"]), goal=g)
            env.reset(bottle_xy=tuple(case["bottle_xy"]), door_angle_deg=0.0)
        else:
            import evaluate_household as eh
            assert models_dir is not None
            env = _make_direct_env_cloud(case, models_dir, project_root, 60.0)
            eh.reset(env, case)

        rend = None
        try:
            m = env.robot.model
            d = env.robot.data
            m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
            m.vis.quality.offsamples = 0
            cams, _ = camera_objects(m, VLA4_CAMERAS)
            opt = mujoco.MjvOption()
            opt.sitegroup[:] = 0
            opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
            opt.geomgroup[5] = 1
            rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

            for t in check_ts:
                cam_report = {}
                if has_qpos:
                    d.qpos[:] = z["qpos"][t]
                    mujoco.mj_forward(m, d)
                    live = _render_cams(rend, d, cams, opt, jpeg_parity=True)
                else:
                    live = None

                for c in VLA4_CAMERAS:
                    saved = _read_saved_frame(ep, z, c, t)
                    s_mean = float(saved.mean())
                    s_std = float(saved.std())
                    assert s_std > 8.0, (
                        f"PIXEL SANITY FAILED ({mode} {ep.name} t={t} {c}): "
                        f"constant/blank frame mean={s_mean:.1f} std={s_std:.1f}"
                    )
                    assert live is not None, (
                        f"PIXEL PARITY REQUIRES qpos ({mode} {ep.name}) for exact live MuJoCo comparison!"
                    )
                    diff = float(np.mean(np.abs(saved.astype(np.float32) - live[c].astype(np.float32))))
                    assert diff <= max_abs_diff, (
                        f"PIXEL PARITY FAILED ({mode} {ep.name} t={t} {c}): "
                        f"mean_abs_diff={diff:.2f} > {max_abs_diff} "
                        f"(saved_mean={saved.mean(axis=(0,1)).round(1)} live_mean={live[c].mean(axis=(0,1)).round(1)})"
                    )
                    cam_report[c] = {"mean": round(s_mean, 1), "std": round(s_std, 1), "abs_diff": round(diff, 3)}
                results.append({"ep": ep.name, "t": t, "has_qpos": has_qpos, "cams": cam_report})
        finally:
            if rend is not None:
                rend.close()
            env.close()

    summary = {"mode": mode, "checked_frames": len(results), "passed": True, "details": results}
    print(f"PIXEL_PARITY_OK ({mode}):", json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("place", "door"), required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-abs-diff", type=float, default=2.0)
    args = p.parse_args()
    verify_dataset(args.mode, args.data_dir, args.project_root, args.models_dir, args.episodes, args.max_abs_diff)


if __name__ == "__main__":
    main()
