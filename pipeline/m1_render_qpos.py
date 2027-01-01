#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

WIDTH, HEIGHT = 320, 240
JPEG_QUALITY = 90
VLA4_CAMERAS = ("fridge", "overview", "wrist")
CAMERA_CONFIG = {
    "wrist": {"model_camera": "gripper_camera_left_rgb"},
    "fridge": {"model_camera": "mobile_bottle_left"},
    "overview": {"lookat": [0.65, -0.45, 0.8], "distance": 3.5, "azimuth": 180.0, "elevation": -45.0},
}


def _camera_objects(model):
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


def _find_shelf_mjb(models_dir: Path, shelf: str) -> Path:
    for cand in (
        models_dir / f"{shelf}_bottle_60mm.mjb",
        models_dir / shelf / "bottle_60mm.mjb",
        models_dir / shelf / "verified_retrieval_build" / "bottle_60mm.mjb",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not locate 60mm base .mjb for shelf={shelf} under {models_dir}")


def _write_episode_cams(ep_dir: Path, z_dict: dict, cam_jpegs: dict[str, list[bytes]], meta: dict, keep_qpos: bool):
    n = len(z_dict["state"])
    offs_dict = {}
    for cam in VLA4_CAMERAS:
        blobs = cam_jpegs[cam]
        assert len(blobs) == n, f"{ep_dir.name} cam {cam} len {len(blobs)} != {n}"
        offs = np.zeros(n + 1, dtype=np.int64)
        with (ep_dir / f"cam_{cam}.bin").open("wb") as f:
            cur = 0
            for i, b in enumerate(blobs):
                f.write(b)
                cur += len(b)
                offs[i + 1] = cur
        offs_dict[f"off_{cam}"] = offs

    save_kw = dict(
        state=z_dict["state"],
        action=z_dict["action"],
        contact=z_dict["contact"],
        phase_bucket=z_dict["phase_bucket"],
        **offs_dict,
    )
    if keep_qpos and "qpos" in z_dict:
        save_kw["qpos"] = z_dict["qpos"]
    np.savez_compressed(ep_dir / "traj.npz", **save_kw)
    meta["rendered"] = True
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _render_worker(worker_args):
    worker_id, entries, models_dir_str, keep_qpos = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    models_dir = Path(models_dir_str)
    entries = sorted(entries, key=lambda x: (x["shelf"], x["diameter_mm"], x["pair_id"]))

    cur_key = None
    m = d = rend = cams = opt = None
    rendered_frames = 0
    reused_frames = 0
    t0 = time.time()

    try:
        for entry in entries:
            dir_p = Path(entry["dir_place"]) if "dir_place" in entry else None
            dir_h = Path(entry["dir_hold"]) if "dir_hold" in entry else None
            mp_m = json.loads((dir_p / "meta.json").read_text()) if dir_p else None
            mh_m = json.loads((dir_h / "meta.json").read_text()) if dir_h else None
            if (mp_m is None or mp_m.get("rendered")) and (mh_m is None or mh_m.get("rendered")):
                continue

            shelf = entry["shelf"]
            diam = int(entry["diameter_mm"])
            key = (shelf, diam)
            if key != cur_key:
                if rend is not None:
                    rend.close()
                mjb = _find_shelf_mjb(models_dir, shelf)
                m = mujoco.MjModel.from_binary_path(str(mjb))
                for gname in ("drink_body", "drink_cap", "drink_label"):
                    m.geom_size[m.geom(gname).id, 0] = diam / 2000.0 + (0.0002 if gname == "drink_label" else 0.0)
                m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
                m.vis.quality.offsamples = 0
                d = mujoco.MjData(m)
                cams = _camera_objects(m)
                opt = mujoco.MjvOption()
                opt.sitegroup[:] = 0
                opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                opt.geomgroup[5] = 1
                rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
                cur_key = key

            def _render_range(qpos_arr, start_i, end_i):
                out_c = {c: [] for c in VLA4_CAMERAS}
                for t in range(start_i, end_i):
                    d.qpos[:] = qpos_arr[t]
                    mujoco.mj_forward(m, d)
                    for c in VLA4_CAMERAS:
                        rend.update_scene(d, camera=cams[c], scene_option=opt)
                        out_c[c].append(_encode_jpeg(rend.render()))
                return out_c

            if dir_p and dir_h:
                with np.load(dir_p / "traj.npz", allow_pickle=False) as zp:
                    dp = {k: zp[k] for k in zp.files}
                with np.load(dir_h / "traj.npz", allow_pickle=False) as zh:
                    dh = {k: zh[k] for k in zh.files}
                qp_p, qp_h = dp["qpos"], dh["qpos"]
                n_min = min(len(qp_p), len(qp_h))
                diff = np.max(np.abs(qp_p[:n_min] - qp_h[:n_min]), axis=1)
                mismatch = np.where(diff > 1e-12)[0]
                shared_len = int(mismatch[0]) if len(mismatch) > 0 else n_min
                shared_cams = _render_range(qp_p, 0, shared_len)
                tail_p = _render_range(qp_p, shared_len, len(qp_p))
                tail_h = _render_range(qp_h, shared_len, len(qp_h))
                _write_episode_cams(dir_p, dp, {c: shared_cams[c] + tail_p[c] for c in VLA4_CAMERAS}, mp_m, keep_qpos)
                _write_episode_cams(dir_h, dh, {c: shared_cams[c] + tail_h[c] for c in VLA4_CAMERAS}, mh_m, keep_qpos)
                rendered_frames += len(qp_p) + len(qp_h) - shared_len
                reused_frames += shared_len
            else:
                ep_d, meta_m = (dir_p, mp_m) if dir_p else (dir_h, mh_m)
                with np.load(ep_d / "traj.npz", allow_pickle=False) as z:
                    dd = {k: z[k] for k in z.files}
                qp = dd["qpos"]
                cams_full = _render_range(qp, 0, len(qp))
                _write_episode_cams(ep_d, dd, cams_full, meta_m, keep_qpos)
                rendered_frames += len(qp)
    finally:
        if rend is not None:
            rend.close()

    return {
        "worker_id": worker_id,
        "entries": len(entries),
        "rendered_frames": rendered_frames,
        "reused_frames": reused_frames,
        "wall_s": round(time.time() - t0, 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--n-workers", type=int, default=6)
    p.add_argument("--keep-qpos", action="store_true")
    args = p.parse_args()

    data_dir = args.data_dir.resolve()
    pairs: dict[str, dict] = {}
    for ep_dir in sorted(data_dir.iterdir()):
        mp_f = ep_dir / "meta.json"
        if not ep_dir.is_dir() or not mp_f.exists():
            continue
        meta = json.loads(mp_f.read_text())
        if not meta.get("accepted"):
            continue
        pid = meta["pair_id"]
        entry = pairs.setdefault(pid, {
            "pair_id": pid,
            "shelf": meta["case"]["shelf"],
            "diameter_mm": int(meta["case"]["diameter_mm"]),
        })
        if meta["goal_id"] == "place_counter":
            entry["dir_place"] = str(ep_dir)
        else:
            entry["dir_hold"] = str(ep_dir)

    all_entries = [v for v in sorted(pairs.values(), key=lambda x: x["pair_id"]) if "dir_place" in v or "dir_hold" in v]
    print(f"Found {len(all_entries)} episode groups to render in {data_dir} using {args.n_workers} workers", flush=True)
    if not all_entries:
        return

    t0 = time.time()
    n_w = max(1, min(args.n_workers, len(all_entries)))
    chunks = [all_entries[i::n_w] for i in range(n_w)]
    tasks = [(i, ch, str(args.models_dir.resolve()), bool(args.keep_qpos)) for i, ch in enumerate(chunks) if ch]
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        res = list(ex.map(_render_worker, tasks))

    tot_ren = sum(r["rendered_frames"] for r in res)
    tot_reuse = sum(r["reused_frames"] for r in res)
    dt = time.time() - t0
    print(json.dumps({
        "rendered_groups": len(all_entries),
        "unique_frames_rendered": tot_ren,
        "shared_prefix_frames_reused": tot_reuse,
        "wall_min": round(dt / 60.0, 2),
        "effective_img_per_s": round(3.0 * tot_ren / max(dt, 1e-6), 1),
    }), flush=True)


if __name__ == "__main__":
    main()
