#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hinged_fridge import DEFAULT_PROJECT, compile_hinged_fridge_model

WIDTH, HEIGHT = 320, 240
JPEG_QUALITY = 90
VLA4_CAMERAS = ("fridge", "overview", "wrist")
CAMERA_CONFIG = {
    "wrist": {"model_camera": "gripper_camera_left_rgb"},
    "fridge": {"model_camera": "mobile_bottle_left"},
    "overview": {"lookat": [0.65, -0.45, 0.8], "distance": 3.5, "azimuth": 180.0, "elevation": -45.0},
}


def _camera_objects():
    cams = {}
    for name in VLA4_CAMERAS:
        cfg = CAMERA_CONFIG[name]
        if "model_camera" in cfg:
            cams[name] = cfg["model_camera"]
        else:
            c = mujoco.MjvCamera()
            c.type = mujoco.mjtCamera.mjCAMERA_FREE
            c.lookat[:] = cfg["lookat"]
            c.distance, c.azimuth, c.elevation = cfg["distance"], cfg["azimuth"], cfg["elevation"]
            cams[name] = c
    return cams


def _encode_jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def _render_worker(worker_args):
    wid, ep_dirs, mjb_dir_str, keep_qpos = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    mjb_dir = Path(mjb_dir_str)
    items = []
    for d_str in ep_dirs:
        p = Path(d_str)
        meta = json.loads((p / "meta.json").read_text())
        if meta.get("rendered"):
            continue
        items.append((meta["case"]["shelf"], int(meta["case"]["diameter_mm"]), p, meta))
    items.sort(key=lambda x: (x[0], x[1], x[2].name))

    cur_shelf = None
    m = d = rend = cams = opt = None
    g_body = g_cap = g_lab = None
    frames_done = 0
    eps_done = 0

    try:
        for shelf, diam, ep_dir, meta in items:
            if shelf != cur_shelf:
                if rend is not None:
                    rend.close()
                m = mujoco.MjModel.from_binary_path(str(mjb_dir / f"hinged_{shelf}_60mm.mjb"))
                m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
                m.vis.quality.offsamples = 0
                d = mujoco.MjData(m)
                rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
                cams = _camera_objects()
                opt = mujoco.MjvOption()
                opt.sitegroup[:] = 0
                opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                opt.geomgroup[5] = 1
                g_body = m.geom("drink_body").id
                g_cap = m.geom("drink_cap").id
                g_lab = m.geom("drink_label").id
                cur_shelf = shelf

            rad = float(diam) / 2000.0
            m.geom_size[g_body, 0] = rad
            m.geom_size[g_cap, 0] = rad
            m.geom_size[g_lab, 0] = rad + 0.0002

            with np.load(ep_dir / "traj.npz", allow_pickle=False) as z:
                z_dict = {k: z[k] for k in z.files}
            qpos = z_dict["qpos"]
            n = len(qpos)
            # splice open hinge angle at qpos[24] when rendering 31-dim doorless trajectories
            if qpos.shape[1] == m.nq - 1:
                door_adr = int(m.jnt_qposadr[m.joint("fridge_door_hinge").id])
                assert door_adr == 24, f"Expected fridge_door_hinge at qpos[24], got {door_adr}"
                rng = np.random.default_rng(abs(hash(ep_dir.name)) % (2**32))
                door_rad = float(np.radians(rng.uniform(84.0, 93.0)))
                q32 = np.empty((n, m.nq), dtype=np.float64)
                q32[:, :door_adr] = qpos[:, :door_adr]
                q32[:, door_adr] = door_rad
                q32[:, door_adr + 1:] = qpos[:, door_adr:]
                qpos = q32
            assert qpos.shape[1] == m.nq, f"{ep_dir.name}: qpos dim {qpos.shape[1]} != model.nq {m.nq}"

            cam_jpegs = {c: [] for c in VLA4_CAMERAS}
            for t in range(n):
                d.qpos[:] = qpos[t]
                # mj_forward (not mj_kinematics) so moving cameras and lights update
                mujoco.mj_forward(m, d)
                for c in VLA4_CAMERAS:
                    rend.update_scene(d, camera=cams[c], scene_option=opt)
                    cam_jpegs[c].append(_encode_jpeg(rend.render()))

            offs = {}
            for c in VLA4_CAMERAS:
                arr = np.zeros(n + 1, dtype=np.int64)
                with (ep_dir / f"cam_{c}.bin").open("wb") as f:
                    cur = 0
                    for i, b in enumerate(cam_jpegs[c]):
                        f.write(b)
                        cur += len(b)
                        arr[i + 1] = cur
                offs[f"off_{c}"] = arr

            save_kw = dict(
                state=z_dict["state"],
                action=z_dict["action"],
                contact=z_dict["contact"],
                phase_bucket=z_dict["phase_bucket"],
                **offs,
            )
            if keep_qpos:
                save_kw["qpos"] = qpos
            np.savez_compressed(ep_dir / "traj.npz", **save_kw)
            meta["rendered"] = True
            (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            frames_done += n
            eps_done += 1
    finally:
        if rend is not None:
            rend.close()
    return {"wid": wid, "eps": eps_done, "frames": frames_done}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--mjb-dir", type=Path, default=None, help="Directory with hinged_{shelf}_60mm.mjb (built automatically if missing)")
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--keep-qpos", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    mjb_dir = args.mjb_dir or (args.data_dir / "_hinged_mjb_cache")
    mjb_dir.mkdir(parents=True, exist_ok=True)
    for sh in ("lower", "middle", "upper"):
        mp_path = mjb_dir / f"hinged_{sh}_60mm.mjb"
        if not mp_path.exists():
            compile_hinged_fridge_model(60.0, sh, args.project_root, save_mjb=mp_path)

    eps = sorted([
        str(p.parent) for p in args.data_dir.glob("*/meta.json")
        if json.loads(p.read_text()).get("accepted") and not json.loads(p.read_text()).get("rendered")
    ])
    print(f"Rendering {len(eps)} hinged-door episodes across {args.n_workers} workers...", flush=True)
    if not eps:
        return

    n_w = max(1, min(args.n_workers, len(eps)))
    chunks = [eps[i::n_w] for i in range(n_w)]
    w_args = [(i, ch, str(mjb_dir), args.keep_qpos) for i, ch in enumerate(chunks) if ch]
    tot_eps = tot_frames = 0
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(w_args), mp_context=ctx) as ex:
        for res in ex.map(_render_worker, w_args):
            tot_eps += res["eps"]
            tot_frames += res["frames"]
    dt = max(time.time() - t0, 1e-6)
    print(json.dumps({
        "rendered_episodes": tot_eps,
        "rendered_frames": tot_frames,
        "images_per_sec": round(tot_frames * 3 / dt, 1),
        "wall_min": round(dt / 60.0, 2),
    }), flush=True)


if __name__ == "__main__":
    main()
