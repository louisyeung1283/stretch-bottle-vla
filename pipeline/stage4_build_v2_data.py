#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage4_vla_common import (
    BUCKET_APPROACH,
    BUCKET_BIFURCATION,
    BUCKET_CARRY_LOWER,
    BUCKET_CONTACT,
    BUCKET_RELEASE_WITHDRAW,
    JPEG_QUALITY,
    VLA4_CAMERAS,
    encode_jpeg_rgb,
    phase_names_to_buckets_v2,
    save_stage4_episode,
    vla4_proprio_state,
)


def _setup_sim_imports(project_root: Path):
    demos = project_root / "full_task_demos_v1"
    for p in (
        str(HERE),
        str(project_root / "full_sequence_rl_v1"),
        str(project_root / "diameter_placement_v1"),
        str(project_root),
        str(demos),
        str(demos / "spread_v1"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def _link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def retag_s1_and_backoff(v1_dir: Path, s1_raw_dir: Path, out_dir: Path) -> tuple[int, int]:
    t0 = time.time()
    n_s1, n_bk = 0, 0

    for ep_dir in sorted(v1_dir.glob("s1_*")):
        if not (ep_dir / "meta.json").exists():
            continue
        dst = out_dir / ep_dir.name
        if (dst / "meta.json").exists():
            n_s1 += 1
            continue
        raw_name = ep_dir.name[3:]
        raw_traj = s1_raw_dir / raw_name / "trajectory.npz"
        with np.load(raw_traj, allow_pickle=True) as zr:
            phases = zr["phase"]
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z1:
            st = z1["state"].astype(np.float32)
            ac = z1["action"].astype(np.float32)
            offs = {f"off_{c}": z1[f"off_{c}"].astype(np.int64) for c in VLA4_CAMERAS}
        assert len(phases) == len(st), f"Len mismatch {ep_dir.name}: {len(phases)} vs {len(st)}"
        buckets, contact = phase_names_to_buckets_v2(phases, goal_id="place_counter")
        dst.mkdir(parents=True, exist_ok=True)
        for cam in VLA4_CAMERAS:
            _link_or_copy(ep_dir / f"cam_{cam}.bin", dst / f"cam_{cam}.bin")
        np.savez_compressed(
            dst / "traj.npz",
            state=st, action=ac, contact=contact.astype(np.bool_), phase_bucket=buckets.astype(np.uint8), **offs,
        )
        meta = json.loads((ep_dir / "meta.json").read_text())
        meta["schema"] = "stage4_vla_episode_v2"
        (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        n_s1 += 1

    for ep_dir in sorted(v1_dir.glob("bk_*")):
        if not (ep_dir / "meta.json").exists():
            continue
        dst = out_dir / ep_dir.name
        if (dst / "meta.json").exists():
            n_bk += 1
            continue
        meta = json.loads((ep_dir / "meta.json").read_text())
        gid = meta["goal_id"]
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z1:
            st = z1["state"].astype(np.float32)
            ac = z1["action"].astype(np.float32)
            ct = z1["contact"].astype(np.bool_)
            old_bk = z1["phase_bucket"].astype(np.uint8)
            offs = {f"off_{c}": z1[f"off_{c}"].astype(np.int64) for c in VLA4_CAMERAS}
        n = len(st)
        buckets = np.full(n, BUCKET_CONTACT, dtype=np.uint8)
        if gid == "retrieve_hold":
            buckets[-20:] = BUCKET_BIFURCATION
        else:
            buckets[:] = np.where(old_bk == 2, BUCKET_CARRY_LOWER, BUCKET_CONTACT).astype(np.uint8)
            carry_free = (old_bk == 2) & (~ct)
            if carry_free.any():
                first_rel = int(np.where(carry_free)[0][0])
                buckets[max(0, first_rel - 25):] = BUCKET_RELEASE_WITHDRAW
            buckets[:45] = BUCKET_CONTACT
        dst.mkdir(parents=True, exist_ok=True)
        for cam in VLA4_CAMERAS:
            _link_or_copy(ep_dir / f"cam_{cam}.bin", dst / f"cam_{cam}.bin")
        np.savez_compressed(
            dst / "traj.npz",
            state=st, action=ac, contact=ct, phase_bucket=buckets.astype(np.uint8), **offs,
        )
        meta["schema"] = "stage4_vla_episode_v2"
        (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        n_bk += 1

    print(json.dumps({"retag_s1_and_backoff": {"s1": n_s1, "bk": n_bk, "wall_s": round(time.time() - t0, 1)}}), flush=True)
    return n_s1, n_bk


def _build_matched_hold_group(worker_args):
    shelf, dia, items, v1_dir_str, s1_raw_dir_str, out_dir_str, models_dir_str, project_root_str = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    _setup_sim_imports(Path(project_root_str))
    import mujoco
    import evaluate_household as eh
    from render import HEIGHT, WIDTH, camera_objects

    v1_dir, s1_raw_dir, out_dir = Path(v1_dir_str), Path(s1_raw_dir_str), Path(out_dir_str)
    models_dir = Path(models_dir_str)
    done_list = []

    for s1_ep_name in items:
        dst = out_dir / f"mh_{s1_ep_name[3:]}"
        if (dst / "meta.json").exists():
            done_list.append((dst.name, True, "skipped"))
            continue

        raw_dir = s1_raw_dir / s1_ep_name[3:]
        v1_ep = v1_dir / s1_ep_name
        meta1 = json.loads((v1_ep / "meta.json").read_text())
        case = meta1["case"]

        with np.load(raw_dir / "trajectory.npz", allow_pickle=True) as zr:
            phases = np.asarray(zr["phase"], dtype=str)
            qpos = zr["qpos_before"]
            qvel = zr["qvel_before"]
            tgt = zr["targets_before"]
        with np.load(v1_ep / "traj.npz", allow_pickle=False) as z1:
            st1 = z1["state"].astype(np.float32)
            ac1 = z1["action"].astype(np.float32)
            offs1 = {c: z1[f"off_{c}"].astype(np.int64) for c in VLA4_CAMERAS}

        ih = np.where(phases == "pickup/hold")[0]
        if len(ih) == 0:
            done_list.append((dst.name, False, "no_pickup_hold"))
            continue
        cut_idx = int(ih[-1])

        env = eh.make_env(case, models_dir, 60.0)
        rend = None
        try:
            eh.reset(env, case)
            robot = env.robot
            robot.data.qpos[:] = qpos[cut_idx]
            robot.data.qvel[:] = qvel[cut_idx]
            robot.targets[:] = tgt[cut_idx]
            mujoco.mj_forward(robot.model, robot.data)
            env.mon.check(robot.data)

            m = robot.model
            m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
            m.vis.quality.offsamples = 0
            cams, _ = camera_objects(m, VLA4_CAMERAS)
            opt = mujoco.MjvOption()
            opt.sitegroup[:] = 0
            opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
            opt.geomgroup[5] = 1
            rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

            extra_st, extra_ac, extra_ph = [], [], []
            extra_jpegs = {c: [] for c in VLA4_CAMERAS}
            ok_hold = True
            max_hold_f = 0.0
            for _ in range(45):
                s10 = vla4_proprio_state(robot)
                a6 = np.zeros(6, dtype=np.float32)
                fmax = float(np.max(env.mon.grip_forces))
                max_hold_f = max(max_hold_f, fmax)
                if fmax > 6.6:
                    a6[5] = float(np.clip(0.22 * (fmax - 5.8), 0.0, 0.35))
                elif fmax < 3.5:
                    a6[5] = -0.03
                extra_st.append(s10)
                extra_ac.append(a6)
                extra_ph.append("still_hold")
                for cam in VLA4_CAMERAS:
                    rend.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                    extra_jpegs[cam].append(encode_jpeg_rgb(rend.render(), quality=JPEG_QUALITY))
                a9 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, a6[5]], dtype=np.float32)
                _, _, term, trunc, info = env.step(a9)
                f_after = float(np.max(env.mon.grip_forces))
                max_hold_f = max(max_hold_f, f_after)
                if env.mon.dropped or f_after > 8.0:
                    ok_hold = False
                    break
            if not ok_hold:
                done_list.append((dst.name, False, f"hold_unstable_or_over8(F={max_hold_f:.2f},drop={env.mon.dropped})"))
                continue

            st_all = np.concatenate([st1[:cut_idx], np.asarray(extra_st, dtype=np.float32)], axis=0)
            ac_all = np.concatenate([ac1[:cut_idx], np.asarray(extra_ac, dtype=np.float32)], axis=0)
            ph_all = np.concatenate([phases[:cut_idx], np.asarray(extra_ph, dtype=str)], axis=0)
            buckets, contact = phase_names_to_buckets_v2(ph_all, goal_id="retrieve_hold")

            dst.mkdir(parents=True, exist_ok=True)
            offs_out = {}
            for cam in VLA4_CAMERAS:
                prefix_bytes_len = int(offs1[cam][cut_idx])
                with (v1_ep / f"cam_{cam}.bin").open("rb") as f_in:
                    prefix_raw = f_in.read(prefix_bytes_len)
                offs_new = np.zeros(len(st_all) + 1, dtype=np.int64)
                offs_new[:cut_idx + 1] = offs1[cam][:cut_idx + 1]
                cur = prefix_bytes_len
                with (dst / f"cam_{cam}.bin").open("wb") as f_out:
                    f_out.write(prefix_raw)
                    for j, blob in enumerate(extra_jpegs[cam]):
                        f_out.write(blob)
                        cur += len(blob)
                        offs_new[cut_idx + 1 + j] = cur
                offs_out[f"off_{cam}"] = offs_new

            np.savez_compressed(
                dst / "traj.npz",
                state=st_all, action=ac_all, contact=contact.astype(np.bool_), phase_bucket=buckets.astype(np.uint8), **offs_out,
            )
            new_meta = dict(
                case=case,
                accepted=True,
                schema="stage4_vla_episode_v2",
                goal_id="retrieve_hold",
                source="stage4_matched_wide_teacher_hold",
                matched_from=s1_ep_name,
                is_backoff=False,
                retrieved=True,
                full_task_success=False,
                dropped=False,
                peak_force_N=round(max(float(meta1.get("peak_force_N", 0.0)), max_hold_f), 3),
                force_over8_s=0.0,
                fixture_impulse_Ns=0.0,
                frames=int(len(st_all)),
                state_dim=10,
                action_dim=6,
                jpeg_quality=JPEG_QUALITY,
            )
            (dst / "meta.json").write_text(json.dumps(new_meta, indent=2) + "\n")
            done_list.append((dst.name, True, f"fr={len(st_all)}"))
        finally:
            if rend is not None:
                rend.close()
            env.close()
    return done_list


def build_matched_holds(v1_dir: Path, s1_raw_dir: Path, models_dir: Path, project_root: Path, out_dir: Path, per_shelf: int, workers: int) -> int:
    t0 = time.time()
    by_shelf: dict[str, list[tuple[str, int]]] = {"lower": [], "middle": [], "upper": []}
    for ep_dir in sorted(v1_dir.glob("s1_*")):
        if not (ep_dir / "meta.json").exists():
            continue
        m = json.loads((ep_dir / "meta.json").read_text())
        sh = m["case"]["shelf"]
        by_shelf[sh].append((ep_dir.name, int(m["case"]["diameter_mm"])))

    ok_by_shelf = {"lower": 0, "middle": 0, "upper": 0}
    tried: set[str] = set()
    for round_idx in range(3):
        groups: dict[tuple[str, int], list[str]] = {}
        selected = 0
        for sh in ("lower", "middle", "upper"):
            need = per_shelf - ok_by_shelf[sh]
            if need <= 0:
                continue
            pool = [(nm, dia) for (nm, dia) in by_shelf[sh] if nm not in tried]
            if not pool:
                continue
            idxs = np.linspace(0, len(pool) - 1, min(need, len(pool)), dtype=int)
            for idx in idxs:
                nm, dia = pool[int(idx)]
                tried.add(nm)
                groups.setdefault((sh, dia), []).append(nm)
                selected += 1
        if selected == 0:
            break
        tasks = [
            (sh, dia, names, str(v1_dir), str(s1_raw_dir), str(out_dir), str(models_dir), str(project_root))
            for (sh, dia), names in sorted(groups.items(), key=lambda kv: -len(kv[1]))
        ]
        print(json.dumps({"build_matched_holds_round": round_idx, "selected": selected, "groups": len(tasks), "workers": workers}), flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_build_matched_hold_group, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                sh = futs[fut]
                for nm, good, msg in fut.result():
                    if good:
                        ok_by_shelf[sh] += 1
                    else:
                        print(json.dumps({"matched_hold_reject": nm, "reason": msg}), flush=True)
    ok = sum(ok_by_shelf.values())
    print(json.dumps({"build_matched_holds_done": {"ok": ok, "by_shelf": ok_by_shelf, "target": 3 * per_shelf, "wall_min": round((time.time() - t0) / 60.0, 2)}}), flush=True)
    return ok


def _collect_varied_ext_worker(worker_args):
    shard_id, specs, out_dir_str, models_dir_str, region_path_str, project_root_str = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    _setup_sim_imports(Path(project_root_str))
    import mujoco
    from collect_spread import sample_case
    from contract import DT, executed_action
    import direct_table as dt_mod
    from render import HEIGHT, WIDTH, camera_objects
    from wide_teacher import make_wide_teacher

    out_dir = Path(out_dir_str)
    models_root = Path(models_dir_str).parent
    region = json.loads(Path(region_path_str).read_text())
    results = []

    for slot_idx, target_shelf, target_ext, seed_base in specs:
        ep_name = f"vx_{slot_idx:04d}_{target_shelf}_ext{int(round(target_ext*100)):02d}"
        dst = out_dir / ep_name
        if (dst / "meta.json").exists():
            results.append((ep_name, True, "skipped"))
            continue

        accepted = False
        last_reason = "no_attempt"
        for attempt in range(10):
            seed = seed_base + attempt * 73
            c = None
            for k in range(40):
                cand = sample_case(seed + k, region, 82000)
                if cand["shelf"] == target_shelf:
                    c = cand
                    break
            assert c is not None
            c["id"] = f"{ep_name}_a{attempt}"
            c["seed"] = seed

            env = make_wide_teacher(c, models_root, open_target=0.40, vary_standoff=True)
            patched_ext = False
            fn = env._post_action
            if fn.__closure__:
                for cell, var_name in zip(fn.__closure__, fn.__code__.co_freevars):
                    if var_name == "placement_extension":
                        cell.cell_contents = float(target_ext)
                        patched_ext = True
                        break
            if not patched_ext:
                env.close()
                raise RuntimeError("Could not patch placement_extension in use_near_side_route closure!")

            rend = None
            try:
                env.reset(seed=seed, options={"bottle_xy": c["bottle_xy"]})
                robot = env.robot
                m = robot.model
                m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
                m.vis.quality.offsamples = 0
                cams, _ = camera_objects(m, VLA4_CAMERAS)
                opt = mujoco.MjvOption()
                opt.sitegroup[:] = 0
                opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                opt.geomgroup[5] = 1
                rend = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

                original_step = robot.step
                captured = []

                def cap_step(velocity, targets, dt=DT, substep_callback=None):
                    captured.append((np.asarray(velocity).copy(), robot.targets.copy(), np.asarray(targets).copy()))
                    return original_step(velocity, targets, dt, substep_callback=substep_callback)

                robot.step = cap_step
                states_rec, acts_rec, phases_rec = [], [], []
                cam_jpegs = {cam: [] for cam in VLA4_CAMERAS}
                recording = False
                info = {}
                try:
                    for _ in range(3000):
                        ph = env.phase if env.phase != "pickup" else ("pickup/" + env.context.phase)
                        if not recording and ph in ("table_approach", "align", "extend"):
                            recording = True
                        if recording:
                            s10 = vla4_proprio_state(robot)
                            frame_jpegs = {}
                            for cam in VLA4_CAMERAS:
                                rend.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                                frame_jpegs[cam] = encode_jpeg_rgb(rend.render(), quality=JPEG_QUALITY)
                        captured.clear()
                        _, _, term, trunc, info = env.step(np.zeros(9, dtype=np.float32))
                        if recording:
                            vel, prev_tgt, tgt = captured[0]
                            a9 = executed_action(vel, prev_tgt, tgt)
                            states_rec.append(s10)
                            acts_rec.append(a9[[0, 1, 2, 3, 4, 8]].astype(np.float32))
                            phases_rec.append(ph)
                            for cam in VLA4_CAMERAS:
                                cam_jpegs[cam].append(frame_jpegs[cam])
                        if term or trunc:
                            break
                finally:
                    robot.step = original_step

                full_ok = bool(info.get("full_task_success", False))
                over8_s = float(info.get("force_over8_seconds", 1.0))
                dropped = bool(info.get("drop", False) or env.raw.monitor.dropped)
                fix_imp = float(getattr(env.raw.monitor, "incidental_normal_impulse_Ns", {}).get("robot_fixture", 0.0))
                if full_ok and not dropped and over8_s == 0.0 and fix_imp <= 0.05 and len(states_rec) >= 100:
                    st_arr = np.asarray(states_rec, dtype=np.float32)
                    ac_arr = np.asarray(acts_rec, dtype=np.float32)
                    ph_arr = np.asarray(phases_rec, dtype=str)
                    buckets, contact = phase_names_to_buckets_v2(ph_arr, goal_id="place_counter")
                    pf = info.get("peak_finger_force_N", [0.0, 0.0])
                    peak_f = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
                    meta = dict(
                        case=c,
                        accepted=True,
                        schema="stage4_vla_episode_v2",
                        goal_id="place_counter",
                        source="stage4_varied_placement_ext",
                        placement_extension=round(float(target_ext), 4),
                        is_backoff=False,
                        retrieved=True,
                        full_task_success=True,
                        dropped=False,
                        peak_force_N=round(peak_f, 3),
                        force_over8_s=0.0,
                        fixture_impulse_Ns=round(fix_imp, 4),
                    )
                    save_stage4_episode(dst, meta, st_arr, ac_arr, contact, buckets, cam_jpegs=cam_jpegs)
                    rel_arm = float(st_arr[ph_arr == "release", 5][0]) if (ph_arr == "release").any() else -1.0
                    results.append((ep_name, True, f"ext={target_ext:.2f} rel_arm={rel_arm:.3f} fr={len(st_arr)} F={peak_f:.1f}N"))
                    accepted = True
                    break
                else:
                    last_reason = f"reject(full={full_ok},o8={over8_s:.3f},drop={dropped},fix={fix_imp:.3f},fr={len(states_rec)},r={info.get('reason')})"
            except Exception as exc:
                last_reason = f"exc:{exc}"
            finally:
                if rend is not None:
                    rend.close()
                env.close()

        if not accepted:
            results.append((ep_name, False, last_reason))
    return results


def collect_varied_ext(models_dir: Path, region_path: Path, project_root: Path, out_dir: Path, per_shelf: int, workers: int) -> int:
    t0 = time.time()
    exts = np.linspace(0.18, 0.36, per_shelf)
    specs = []
    idx = 0
    for sh in ("lower", "middle", "upper"):
        for ext in exts:
            specs.append((idx, sh, float(ext), 82000 + idx * 500))
            idx += 1
    shards = [specs[w::workers] for w in range(workers)]
    print(json.dumps({"collect_varied_ext_start": {"target": len(specs), "ext_range": [0.18, 0.36], "workers": workers}}), flush=True)
    ok = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_collect_varied_ext_worker, (w, sh_specs, str(out_dir), str(models_dir), str(region_path), str(project_root)))
            for w, sh_specs in enumerate(shards) if sh_specs
        ]
        for fut in as_completed(futs):
            for nm, good, msg in fut.result():
                if good:
                    ok += 1
                print(json.dumps({"varied_ext": nm, "ok": good, "info": msg}), flush=True)
    print(json.dumps({"collect_varied_ext_done": {"ok": ok, "target": len(specs), "wall_min": round((time.time() - t0) / 60.0, 2)}}), flush=True)
    return ok


def verify_v2(out_dir: Path) -> dict:
    by_goal, by_shelf, by_source, bkt_fr = Counter(), Counter(), Counter(), Counter()
    total_frames = base_over8 = free_fr = free_nz = 0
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
            for b in range(5):
                bkt_fr[b] += int((bk == b).sum())
            m_app = (bk == BUCKET_APPROACH)
            if m_app.any():
                free_fr += int(m_app.sum())
                free_nz += int(((st[m_app, 8] > 0.0) | (st[m_app, 9] > 0.0)).sum())
            m_rel = (bk == BUCKET_RELEASE_WITHDRAW)
            if m_rel.any():
                rel_arms.append(float(st[m_rel, 5][0]))
    manifest = {
        "schema": "stage4_dataset_manifest_v2",
        "episodes_total": int(sum(by_goal.values())),
        "total_frames": int(total_frames),
        "by_goal": dict(by_goal),
        "by_shelf": dict(by_shelf),
        "by_source": dict(by_source),
        "bucket_frames": {
            "0_approach": int(bkt_fr[0]),
            "1_contact_extract": int(bkt_fr[1]),
            "2_bifurcation_hold_turn": int(bkt_fr[2]),
            "3_carry_lower": int(bkt_fr[3]),
            "4_release_withdraw": int(bkt_fr[4]),
        },
        "release_arm_range": [round(min(rel_arms), 3), round(max(rel_arms), 3)] if rel_arms else [],
        "base_over8_violations": int(base_over8),
        "approach_free_strain_nonzero": int(free_nz),
        "bad_episodes": bad,
        "verified_ok": bool(len(bad) == 0 and base_over8 == 0 and free_nz == 0),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    if not manifest["verified_ok"]:
        raise SystemExit("Stage 4 v2 verification FAILED!")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--s1-raw-dir", type=Path, required=True)
    p.add_argument("--v1-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hold-per-shelf", type=int, default=35)
    p.add_argument("--ext-per-shelf", type=int, default=15)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--skip-retag", action="store_true")
    p.add_argument("--skip-holds", action="store_true")
    p.add_argument("--skip-ext", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_retag:
        retag_s1_and_backoff(args.v1_dir.resolve(), args.s1_raw_dir.resolve(), out)
    if not args.skip_holds:
        build_matched_holds(args.v1_dir.resolve(), args.s1_raw_dir.resolve(), args.models_dir.resolve(), args.project_root.resolve(), out, args.hold_per_shelf, args.workers)
    if not args.skip_ext:
        collect_varied_ext(args.models_dir.resolve(), args.region.resolve(), args.project_root.resolve(), out, args.ext_per_shelf, args.workers)
    if args.verify:
        verify_v2(out)


if __name__ == "__main__":
    main()
