#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage4_vla_common import (
    BUCKET_V3_APPROACH,
    BUCKET_V3_BIFURCATION,
    BUCKET_V3_CARRY_LOWER,
    BUCKET_V3_CLOSE,
    BUCKET_V3_LIFT_EXTRACT,
    BUCKET_V3_RELEASE_WITHDRAW,
    VLA4_CAMERAS,
    decode_jpeg_rgb,
    phase_names_to_buckets_v3,
)


def _link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _slice_cam_bin_contiguous(src_bin: Path, dst_bin: Path, offs: np.ndarray, h0: int, h1: int) -> np.ndarray:
    n_old = len(offs) - 1
    assert 0 <= h0 <= h1 < n_old, f"Bad hold range [{h0}, {h1}] for len {n_old}"
    b_start = int(offs[h0])
    b_end = int(offs[h1 + 1])
    removed_bytes = b_end - b_start

    with src_bin.open("rb") as fin, dst_bin.open("wb") as fout:
        if b_start > 0:
            fout.write(fin.read(b_start))
        fin.seek(b_end)
        shutil.copyfileobj(fin, fout, length=1024 * 1024)

    new_offs = np.concatenate([offs[:h0 + 1], offs[h1 + 2:] - removed_bytes]).astype(np.int64)
    assert len(new_offs) == (n_old - (h1 - h0 + 1)) + 1
    assert int(new_offs[-1]) == dst_bin.stat().st_size
    return new_offs


def build_v3_base(v2_dir: Path, s1_raw_dir: Path, out_dir: Path) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_s1 = n_s1_spliced = n_mh = n_bk = n_vx = 0
    max_splice_jump = 0.0
    splice_jumps = []

    for ep_dir in sorted(v2_dir.glob("s1_*")):
        if not (ep_dir / "meta.json").exists():
            continue
        dst = out_dir / ep_dir.name
        raw_name = ep_dir.name[3:]
        with np.load(s1_raw_dir / raw_name / "trajectory.npz", allow_pickle=True) as zr:
            phases = np.asarray(zr["phase"], dtype=str)
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z2:
            st = z2["state"].astype(np.float32)
            ac = z2["action"].astype(np.float32)
            offs = {c: z2[f"off_{c}"].astype(np.int64) for c in VLA4_CAMERAS}
        assert len(phases) == len(st), f"Len mismatch {ep_dir.name}"

        hold_idxs = np.where(phases == "pickup/hold")[0]
        dst.mkdir(parents=True, exist_ok=True)
        if len(hold_idxs) > 0:
            h0, h1 = int(hold_idxs[0]), int(hold_idxs[-1])
            assert np.array_equal(hold_idxs, np.arange(h0, h1 + 1)), f"Non-contiguous pickup/hold in {ep_dir.name}"
            assert h0 > 0 and h1 + 1 < len(st), f"Boundary pickup/hold in {ep_dir.name}"
            jump = float(np.abs(st[h1 + 1, :8] - st[h0 - 1, :8]).max())
            splice_jumps.append(jump)
            max_splice_jump = max(max_splice_jump, jump)

            keep = phases != "pickup/hold"
            st_new = st[keep]
            ac_new = ac[keep]
            ph_new = phases[keep]
            offs_out = {}
            for cam in VLA4_CAMERAS:
                new_o = _slice_cam_bin_contiguous(ep_dir / f"cam_{cam}.bin", dst / f"cam_{cam}.bin", offs[cam], h0, h1)
                offs_out[f"off_{cam}"] = new_o
                with (dst / f"cam_{cam}.bin").open("rb") as fb:
                    fb.seek(int(new_o[h0]))
                    rgb = decode_jpeg_rgb(fb.read(int(new_o[h0 + 1] - new_o[h0])))
                    assert rgb.shape == (240, 320, 3)
            spliced_range = [h0, h1]
            n_s1_spliced += 1
        else:
            st_new, ac_new, ph_new = st, ac, phases
            offs_out = {}
            for cam in VLA4_CAMERAS:
                _link_or_copy(ep_dir / f"cam_{cam}.bin", dst / f"cam_{cam}.bin")
                offs_out[f"off_{cam}"] = offs[cam]
            spliced_range = None

        buckets, contact = phase_names_to_buckets_v3(ph_new, goal_id="place_counter")
        np.savez_compressed(
            dst / "traj.npz",
            state=st_new, action=ac_new, contact=contact.astype(np.bool_), phase_bucket=buckets.astype(np.uint8), **offs_out,
        )
        meta = json.loads((ep_dir / "meta.json").read_text())
        meta["schema"] = "stage4_vla_episode_v3"
        meta["frames"] = int(len(st_new))
        meta["spliced_hold_range"] = spliced_range
        (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        n_s1 += 1

    for ep_dir in sorted(v2_dir.glob("mh_*")):
        if not (ep_dir / "meta.json").exists():
            continue
        dst = out_dir / ep_dir.name
        raw_name = ep_dir.name[3:]
        with np.load(s1_raw_dir / raw_name / "trajectory.npz", allow_pickle=True) as zr:
            raw_ph = np.asarray(zr["phase"], dtype=str)
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z2:
            st = z2["state"].astype(np.float32)
            ac = z2["action"].astype(np.float32)
            offs = {f"off_{c}": z2[f"off_{c}"].astype(np.int64) for c in VLA4_CAMERAS}

        ih = np.where(raw_ph == "pickup/hold")[0]
        cut_idx = int(ih[-1])
        n_still = len(st) - cut_idx
        assert n_still == 45, f"Unexpected mh_* still_hold len in {ep_dir.name}: {n_still}"
        ph_mh = np.concatenate([raw_ph[:cut_idx].astype(object), np.array(["still_hold"] * n_still, dtype=object)])
        buckets, contact = phase_names_to_buckets_v3(ph_mh, goal_id="retrieve_hold")

        dst.mkdir(parents=True, exist_ok=True)
        for cam in VLA4_CAMERAS:
            _link_or_copy(ep_dir / f"cam_{cam}.bin", dst / f"cam_{cam}.bin")
        np.savez_compressed(
            dst / "traj.npz",
            state=st, action=ac, contact=contact.astype(np.bool_), phase_bucket=buckets.astype(np.uint8), **offs,
        )
        meta = json.loads((ep_dir / "meta.json").read_text())
        meta["schema"] = "stage4_vla_episode_v3"
        (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        n_mh += 1

    for ep_dir in sorted(v2_dir.glob("bk_*")):
        if not (ep_dir / "meta.json").exists():
            continue
        dst = out_dir / ep_dir.name
        meta = json.loads((ep_dir / "meta.json").read_text())
        gid = meta["goal_id"]
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z2:
            st = z2["state"].astype(np.float32)
            ac = z2["action"].astype(np.float32)
            ct = z2["contact"].astype(np.bool_)
            old_bk = z2["phase_bucket"].astype(np.uint8)
            offs = {f"off_{c}": z2[f"off_{c}"].astype(np.int64) for c in VLA4_CAMERAS}

        buckets = np.full(len(st), BUCKET_V3_LIFT_EXTRACT, dtype=np.uint8)
        if gid == "retrieve_hold":
            buckets[old_bk == 2] = BUCKET_V3_BIFURCATION
        else:
            buckets[old_bk == 3] = BUCKET_V3_CARRY_LOWER
            buckets[old_bk == 4] = BUCKET_V3_RELEASE_WITHDRAW
            buckets[:45] = BUCKET_V3_LIFT_EXTRACT

        dst.mkdir(parents=True, exist_ok=True)
        for cam in VLA4_CAMERAS:
            _link_or_copy(ep_dir / f"cam_{cam}.bin", dst / f"cam_{cam}.bin")
        np.savez_compressed(
            dst / "traj.npz",
            state=st, action=ac, contact=ct, phase_bucket=buckets.astype(np.uint8), **offs,
        )
        meta["schema"] = "stage4_vla_episode_v3"
        (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        n_bk += 1

    for ep_dir in sorted(v2_dir.glob("vx_*")):
        if not (ep_dir / "meta.json").exists():
            continue
        dst = out_dir / ep_dir.name
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z2:
            st = z2["state"].astype(np.float32)
            ac = z2["action"].astype(np.float32)
            ct = z2["contact"].astype(np.bool_)
            old_bk = z2["phase_bucket"].astype(np.uint8)
            offs = {f"off_{c}": z2[f"off_{c}"].astype(np.int64) for c in VLA4_CAMERAS}
        assert set(np.unique(old_bk).tolist()).issubset({3, 4}), f"Unexpected vx_* buckets in {ep_dir.name}: {np.unique(old_bk)}"
        buckets = np.where(old_bk == 4, BUCKET_V3_RELEASE_WITHDRAW, BUCKET_V3_CARRY_LOWER).astype(np.uint8)

        dst.mkdir(parents=True, exist_ok=True)
        for cam in VLA4_CAMERAS:
            _link_or_copy(ep_dir / f"cam_{cam}.bin", dst / f"cam_{cam}.bin")
        np.savez_compressed(
            dst / "traj.npz",
            state=st, action=ac, contact=ct, phase_bucket=buckets, **offs,
        )
        meta = json.loads((ep_dir / "meta.json").read_text())
        meta["schema"] = "stage4_vla_episode_v3"
        (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        n_vx += 1

    print(json.dumps({
        "build_v3_base_done": {
            "s1": n_s1, "s1_spliced": n_s1_spliced, "mh": n_mh, "bk": n_bk, "vx": n_vx,
            "splice_jump_med": round(float(np.median(splice_jumps)), 5) if splice_jumps else 0.0,
            "splice_jump_max": round(float(max_splice_jump), 5),
            "wall_s": round(time.time() - t0, 1),
        }
    }), flush=True)
    return verify_v3_base(out_dir, max_splice_jump)


def verify_v3_base(out_dir: Path, max_splice_jump: float = 0.0) -> dict:
    by_goal, by_shelf, by_source, bkt_fr = Counter(), Counter(), Counter(), Counter()
    total_frames = base_over8 = free_nz = 0
    s1_bif_tot = s1_bif_zero5 = 0
    bad = []
    rel_arms = []
    for mp in sorted(out_dir.glob("*/meta.json")):
        ep = mp.parent
        m = json.loads(mp.read_text())
        if not m.get("accepted"):
            continue
        is_bk = bool(m.get("is_backoff", False))
        if not is_bk and float(m.get("force_over8_s", 1.0)) != 0.0:
            base_over8 += 1
        with np.load(ep / "traj.npz", allow_pickle=False) as z:
            st, ac, bk = z["state"], z["action"], z["phase_bucket"]
            if st.shape[1] != 10 or ac.shape[1] != 6 or not np.isfinite(st).all() or not np.isfinite(ac).all():
                bad.append(ep.name)
                continue
            for cam in VLA4_CAMERAS:
                if int(z[f"off_{cam}"][-1]) != (ep / f"cam_{cam}.bin").stat().st_size:
                    bad.append(f"{ep.name}:{cam}")
                    break
            total_frames += len(st)
            by_goal[m["goal_id"]] += 1
            by_shelf[m["case"]["shelf"]] += 1
            by_source[m.get("source", "unk")] += 1
            for b in range(6):
                bkt_fr[b] += int((bk == b).sum())
            m_app = (bk == BUCKET_V3_APPROACH)
            if m_app.any():
                free_nz += int(((st[m_app, 8] > 0.0) | (st[m_app, 9] > 0.0)).sum())
            if ep.name.startswith("s1_"):
                for idx in np.where(bk == BUCKET_V3_BIFURCATION)[0]:
                    s1_bif_tot += 1
                    if float(np.abs(ac[idx:idx + 5, :5]).max()) < 0.05:
                        s1_bif_zero5 += 1
            m_rel = (bk == BUCKET_V3_RELEASE_WITHDRAW)
            if m_rel.any():
                rel_arms.append(float(st[m_rel, 5][0]))

    manifest = {
        "schema": "stage4_dataset_manifest_v3_base",
        "episodes_total": int(sum(by_goal.values())),
        "total_frames": int(total_frames),
        "by_goal": dict(by_goal),
        "by_shelf": dict(by_shelf),
        "by_source": dict(by_source),
        "bucket_frames": {
            "0_approach": int(bkt_fr[0]),
            "1_contact_close": int(bkt_fr[1]),
            "2_contact_lift_extract": int(bkt_fr[2]),
            "3_bifurcation": int(bkt_fr[3]),
            "4_carry_lower": int(bkt_fr[4]),
            "5_release_withdraw": int(bkt_fr[5]),
        },
        "s1_bif_frames": int(s1_bif_tot),
        "s1_bif_zero_5step_frames": int(s1_bif_zero5),
        "s1_bif_zero_5step_pct": round(100.0 * s1_bif_zero5 / max(1, s1_bif_tot), 4),
        "splice_jump_max": round(float(max_splice_jump), 5),
        "release_arm_range": [round(min(rel_arms), 3), round(max(rel_arms), 3)] if rel_arms else [],
        "base_over8_violations": int(base_over8),
        "approach_free_strain_nonzero": int(free_nz),
        "bad_episodes": bad,
        "verified_ok": bool(len(bad) == 0 and base_over8 == 0 and free_nz == 0 and s1_bif_zero5 == 0 and max_splice_jump < 0.002),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    if not manifest["verified_ok"]:
        raise SystemExit("Stage 4 v3 base verification FAILED!")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2-dir", type=Path, required=True)
    p.add_argument("--s1-raw-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build_v3_base(args.v2_dir.resolve(), args.s1_raw_dir.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
