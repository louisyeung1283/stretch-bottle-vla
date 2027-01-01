#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage4_vla_common import (
    BUCKET_APPROACH,
    BUCKET_CARRY_PLACE,
    BUCKET_CONTACT,
    FREE_SPACE_CARRY_PHASES,
    JPEG_QUALITY,
    STAGE4_GOALS,
    STRAIN_DEADZONE_RAD,
    VLA4_CAMERAS,
    encode_jpeg_rgb,
    phase_names_to_buckets,
    save_stage4_episode,
    state9_to_state10,
    state26_targets_to_state10,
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


def pack_s3_clean(s3_dir: Path, out_dir: Path) -> int:
    t0 = time.time()
    n_new = 0
    n_skip = 0
    for meta_p in sorted(s3_dir.glob("*/meta.json")):
        ep_dir = meta_p.parent
        meta = json.loads(meta_p.read_text())
        if not meta.get("accepted") or float(meta.get("force_over8_s", 1.0)) != 0.0:
            continue
        dst = out_dir / f"s3_{ep_dir.name}"
        if (dst / "meta.json").exists():
            n_skip += 1
            continue
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z:
            s10 = state9_to_state10(z["state"])
            act6 = z["action"].astype(np.float32)
            contact = z["contact"].astype(np.bool_)
            buckets = np.where(contact, BUCKET_CONTACT, BUCKET_APPROACH).astype(np.uint8)
            offs = {f"off_{c}": z[f"off_{c}"].astype(np.int64) for c in VLA4_CAMERAS}
        cam_srcs = {c: ep_dir / f"cam_{c}.bin" for c in VLA4_CAMERAS}
        new_meta = dict(
            meta,
            goal_id="retrieve_hold",
            source="stage3_data_r0_v2_clean",
            is_backoff=False,
            force_over8_s=0.0,
        )
        save_stage4_episode(
            dst, new_meta, s10, act6, contact, buckets,
            cam_src_files=cam_srcs, cam_offsets=offs,
        )
        n_new += 1
    print(json.dumps({
        "pack_s3_clean": {"new": n_new, "skipped": n_skip, "wall_s": round(time.time() - t0, 1)}
    }), flush=True)
    return n_new + n_skip


def _render_s1_group(worker_args):
    shelf, dia, ep_paths, out_dir_str, models_dir_str, project_root_str = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    _setup_sim_imports(Path(project_root_str))
    import mujoco
    from render import HEIGHT, WIDTH, camera_objects

    out_dir = Path(out_dir_str)
    mjb = Path(models_dir_str) / shelf / "verified_retrieval_build" / f"bottle_{int(dia)}mm.mjb"
    model = mujoco.MjModel.from_binary_path(str(mjb))
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    model.vis.quality.offsamples = 0
    data = mujoco.MjData(model)
    cams, _ = camera_objects(model, VLA4_CAMERAS)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
    opt.geomgroup[5] = 1
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)

    done_ids = []
    try:
        for ep_path_str in ep_paths:
            ep_dir = Path(ep_path_str)
            meta = json.loads((ep_dir / "episode.json").read_text())
            case = meta["case"]
            dst = out_dir / f"s1_{ep_dir.name}"
            if (dst / "meta.json").exists():
                done_ids.append((ep_dir.name, 0, True))
                continue

            with np.load(ep_dir / "trajectory.npz", allow_pickle=True) as z:
                st26 = z["state"]
                tgt6 = z["targets_before"]
                qpos = z["qpos_before"]
                act9 = z["action"]
                phases = z["phase"]

            s10 = state26_targets_to_state10(st26, tgt6)
            act6 = act9[:, [0, 1, 2, 3, 4, 8]].astype(np.float32)
            buckets, contact = phase_names_to_buckets(phases)

            cam_jpegs = {c: [] for c in VLA4_CAMERAS}
            n = len(qpos)
            for i in range(n):
                data.qpos[:] = qpos[i]
                mujoco.mj_forward(model, data)
                for cam in VLA4_CAMERAS:
                    renderer.update_scene(data, camera=cams[cam], scene_option=opt)
                    cam_jpegs[cam].append(encode_jpeg_rgb(renderer.render(), quality=JPEG_QUALITY))

            res = meta["result"]
            pf = res.get("peak_finger_force_N", [0.0, 0.0])
            peak_f = float(max(pf)) if isinstance(pf, (list, tuple)) else float(pf)
            new_meta = dict(
                case=case,
                accepted=True,
                goal_id="place_counter",
                source="stage1_wide_teacher_clean",
                is_backoff=False,
                retrieved=bool(res.get("retrieval_success", True)),
                full_task_success=bool(res.get("full_task_success", True)),
                dropped=bool(res.get("drop", False)),
                peak_force_N=round(peak_f, 3),
                force_over8_s=float(res.get("force_over8_seconds", 0.0)),
                fixture_impulse_Ns=0.0,
                wide_teacher=meta.get("wide_teacher", {}),
            )
            save_stage4_episode(dst, new_meta, s10, act6, contact, buckets, cam_jpegs=cam_jpegs)
            done_ids.append((ep_dir.name, n, False))
    finally:
        renderer.close()
    return done_ids


def pack_s1_clean(s1_raw_dir: Path, models_dir: Path, project_root: Path, out_dir: Path, workers: int) -> int:
    t0 = time.time()
    groups: dict[tuple[str, int], list[str]] = {}
    total_eps = 0
    for ej in sorted(s1_raw_dir.glob("*/episode.json")):
        m = json.loads(ej.read_text())
        if not m.get("accepted"):
            continue
        res = m.get("result", {})
        if not res.get("full_task_success") or float(res.get("force_over8_seconds", 1.0)) != 0.0:
            continue
        c = m["case"]
        key = (str(c["shelf"]), int(c["diameter_mm"]))
        groups.setdefault(key, []).append(str(ej.parent))
        total_eps += 1

    tasks = [
        (sh, dia, paths, str(out_dir), str(models_dir), str(project_root))
        for (sh, dia), paths in sorted(groups.items(), key=lambda kv: -len(kv[1]))
    ]
    print(json.dumps({
        "pack_s1_clean_start": {"episodes": total_eps, "model_groups": len(tasks), "workers": workers}
    }), flush=True)

    done_eps = 0
    rendered_frames = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_render_s1_group, t) for t in tasks]
        for fut in as_completed(futs):
            res_list = fut.result()
            for ep_name, n_fr, skipped in res_list:
                done_eps += 1
                rendered_frames += n_fr
            if done_eps % 10 == 0 or done_eps == total_eps:
                el = time.time() - t0
                fps = rendered_frames / max(1e-3, el)
                print(json.dumps({
                    "s1_progress": f"{done_eps}/{total_eps}",
                    "rendered_frames": rendered_frames,
                    "fps": round(fps, 1),
                    "elapsed_min": round(el / 60.0, 2),
                }), flush=True)
    return done_eps


def _collect_backoff_worker(worker_args):
    shard_id, specs, out_dir_str, models_dir_str, region_path_str, project_root_str = worker_args
    os.environ["MUJOCO_GL"] = "egl"
    _setup_sim_imports(Path(project_root_str))
    import mujoco
    from collect_spread import sample_case
    from contract import DT, executed_action
    from render import HEIGHT, WIDTH, camera_objects
    from wide_teacher import make_wide_teacher

    out_dir = Path(out_dir_str)
    models_root = Path(models_dir_str).parent
    region = json.loads(Path(region_path_str).read_text())

    results = []
    for slot_idx, target_shelf, goal_id, seed_base in specs:
        ep_name = f"bk_{slot_idx:04d}_{target_shelf}_{goal_id}"
        dst = out_dir / ep_name
        if (dst / "meta.json").exists():
            results.append((ep_name, True, "already_exists"))
            continue

        accepted = False
        last_reason = "no_attempt"
        for attempt in range(12):
            seed = seed_base + attempt * 97
            rng = np.random.default_rng(seed)
            c = None
            for k in range(40):
                cand = sample_case(seed + k, region, 78000)
                if cand["shelf"] == target_shelf:
                    c = cand
                    break
            assert c is not None
            c["id"] = f"{ep_name}_a{attempt}"
            c["seed"] = seed

            env = make_wide_teacher(c, models_root, open_target=0.40, vary_standoff=True)
            renderer = None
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
                renderer = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)

                if goal_id == "retrieve_hold":
                    inject_phases = {"pickup/lift", "pickup/extract"}
                    inject_delay = int(rng.integers(3, 35))
                else:
                    if slot_idx % 2 == 0:
                        inject_phases = {"pickup/lift", "pickup/extract"}
                        inject_delay = int(rng.integers(3, 35))
                    else:
                        inject_phases = {"carry_prepare", "turn", "table_approach"}
                        inject_delay = int(rng.integers(10, 90))
                target_squeeze_N = float(rng.uniform(9.5, 14.5))
                squeeze_step_rad = float(rng.uniform(0.0007, 0.0014))

                mode = "prefix"
                phase_hits = 0
                squeeze_steps = 0
                start_peak_f = 0.0
                recovered_step = None
                cool_ticks = 0
                post_retrieve_hold = 0

                states_rec, acts_rec, contacts_rec, buckets_rec = [], [], [], []
                cam_jpegs = {cam: [] for cam in VLA4_CAMERAS}

                original_step = robot.step
                captured = []

                def wrapped_step(velocity, targets, dt=DT, substep_callback=None):
                    vel = np.asarray(velocity, dtype=np.float64).copy()
                    tgt = np.asarray(targets, dtype=np.float64).copy()
                    prev_tgt = robot.targets.copy()
                    fmax_cur = float(np.max(env.raw.monitor.grip_forces))
                    if mode == "squeeze":
                        vel[:] = 0.0
                        tgt[:] = prev_tgt
                        tgt[5] = max(0.0, prev_tgt[5] - squeeze_step_rad)
                    elif mode == "recover":
                        if goal_id == "retrieve_hold" and env.retrieved:
                            vel[:] = 0.0
                            tgt[:] = prev_tgt
                        if fmax_cur > 6.6 or cool_ticks < 6:
                            a_g = float(np.clip(0.08 * (fmax_cur - 6.0), -0.05, 0.30))
                            tgt[5] = float(np.clip(prev_tgt[5] + a_g * 0.05 * DT, 0.0, 0.45))
                    captured.append((vel.copy(), prev_tgt.copy(), tgt.copy()))
                    return original_step(vel, tgt, dt, substep_callback=substep_callback)

                robot.step = wrapped_step
                info = {}
                try:
                    for _ in range(2800):
                        ph = env.phase if env.phase != "pickup" else ("pickup/" + env.context.phase)
                        fmax = float(np.max(env.raw.monitor.grip_forces))

                        if mode == "prefix" and ph in inject_phases and fmax > 1.5:
                            phase_hits += 1
                            if phase_hits >= inject_delay:
                                mode = "squeeze"
                                squeeze_steps = 0

                        if mode == "squeeze":
                            if fmax >= target_squeeze_N or squeeze_steps >= 14:
                                if fmax < 9.0:
                                    last_reason = f"squeeze_too_low_{fmax:.2f}"
                                    break
                                mode = "recover"
                                start_peak_f = fmax
                                cool_ticks = 0

                        if mode == "recover":
                            if recovered_step is None and fmax <= 8.0:
                                recovered_step = len(states_rec)
                            cool_ticks = (cool_ticks + 1) if fmax <= 6.8 else 0
                            s10 = vla4_proprio_state(robot)
                            frame_jpegs = {}
                            for cam in VLA4_CAMERAS:
                                renderer.update_scene(robot.data, camera=cams[cam], scene_option=opt)
                                frame_jpegs[cam] = encode_jpeg_rgb(renderer.render(), quality=JPEG_QUALITY)

                        captured.clear()
                        _, _, term, trunc, info = env.step(np.zeros(9, dtype=np.float32))
                        done = bool(term or trunc)

                        if mode == "squeeze":
                            squeeze_steps += 1
                        elif mode == "recover":
                            if len(captured) != 1:
                                last_reason = f"captured_{len(captured)}"
                                break
                            vel, prev_tgt, tgt = captured[0]
                            act9 = executed_action(vel, prev_tgt, tgt)
                            a6 = act9[[0, 1, 2, 3, 4, 8]].astype(np.float32)
                            bkt, cont = phase_names_to_buckets(np.array([ph]))
                            if len(states_rec) < 40 or fmax > 7.5:
                                bkt[0] = BUCKET_CONTACT
                                cont[0] = True
                            states_rec.append(s10)
                            acts_rec.append(a6)
                            contacts_rec.append(bool(cont[0]))
                            buckets_rec.append(int(bkt[0]))
                            for cam in VLA4_CAMERAS:
                                cam_jpegs[cam].append(frame_jpegs[cam])
                            if goal_id == "retrieve_hold" and env.retrieved:
                                post_retrieve_hold += 1
                                if post_retrieve_hold >= 12:
                                    break
                        if done:
                            break
                finally:
                    robot.step = original_step

                if mode != "recover" or len(states_rec) < 25:
                    last_reason = f"short_or_no_recover_{mode}_{len(states_rec)}"
                    continue

                dropped = bool(info.get("drop", False) or env.raw.monitor.dropped)
                retrieved = bool(info.get("retrieval_success", False) or info.get("retrieval_achieved_in_full_episode", False) or env.retrieved)
                full_ok = bool(info.get("full_task_success", False))
                fix_imp = float(getattr(env.raw.monitor, "incidental_normal_impulse_Ns", {}).get("robot_fixture", 0.0))
                goal_ok = retrieved if goal_id == "retrieve_hold" else full_ok
                rec_s = (recovered_step * 0.05) if recovered_step is not None else 99.0

                if not dropped and goal_ok and fix_imp <= 0.05 and start_peak_f >= 9.0 and rec_s <= 1.5:
                    meta = dict(
                        case=c,
                        accepted=True,
                        goal_id=goal_id,
                        source="stage4_synthetic_backoff",
                        is_backoff=True,
                        retrieved=retrieved,
                        full_task_success=full_ok,
                        dropped=False,
                        start_squeeze_force_N=round(start_peak_f, 3),
                        recovery_to_le8N_s=round(rec_s, 3),
                        peak_force_N=round(start_peak_f, 3),
                        force_over8_s=round(rec_s, 3),
                        fixture_impulse_Ns=round(fix_imp, 4),
                    )
                    save_stage4_episode(
                        dst, meta,
                        np.asarray(states_rec, dtype=np.float32),
                        np.asarray(acts_rec, dtype=np.float32),
                        np.asarray(contacts_rec, dtype=np.bool_),
                        np.asarray(buckets_rec, dtype=np.uint8),
                        cam_jpegs=cam_jpegs,
                    )
                    results.append((ep_name, True, f"startF={start_peak_f:.1f}N rec={rec_s:.2f}s fr={len(states_rec)} fix={fix_imp:.3f}"))
                    accepted = True
                    break
                else:
                    last_reason = f"reject(goal_ok={goal_ok},drop={dropped},fix={fix_imp:.3f},startF={start_peak_f:.1f},rec={rec_s:.2f}s,reason={info.get('reason')})"
            except Exception as exc:
                last_reason = f"exc:{exc}"
            finally:
                if renderer is not None:
                    try:
                        renderer.close()
                    except Exception:
                        pass
                env.close()

        if not accepted:
            results.append((ep_name, False, last_reason))
    return results


def collect_backoff(models_dir: Path, region_path: Path, project_root: Path, out_dir: Path, target: int, workers: int) -> int:
    t0 = time.time()
    n_upper = int(round(target * 0.40))
    n_lower = (target - n_upper) // 2
    n_middle = target - n_upper - n_lower
    shelf_seq = (["lower"] * n_lower) + (["middle"] * n_middle) + (["upper"] * n_upper)
    specs = []
    for idx, sh in enumerate(shelf_seq):
        gid = "retrieve_hold" if (idx % 2 == 0) else "place_counter"
        specs.append((idx, sh, gid, 78000 + idx * 1000))

    shards = [specs[w::workers] for w in range(workers)]
    print(json.dumps({
        "collect_backoff_start": {"target": target, "lower": n_lower, "middle": n_middle, "upper": n_upper, "workers": workers}
    }), flush=True)

    ok_count = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_collect_backoff_worker, (w, sh_specs, str(out_dir), str(models_dir), str(region_path), str(project_root)))
            for w, sh_specs in enumerate(shards) if sh_specs
        ]
        for fut in as_completed(futs):
            for ep_name, ok, msg in fut.result():
                if ok:
                    ok_count += 1
                print(json.dumps({"backoff": ep_name, "ok": ok, "info": msg}), flush=True)
    print(json.dumps({
        "collect_backoff_done": {"accepted": ok_count, "target": target, "wall_min": round((time.time() - t0) / 60.0, 2)}
    }), flush=True)
    return ok_count


def verify_stage4_dataset(out_dir: Path) -> dict:
    by_goal = Counter()
    by_shelf = Counter()
    by_source = Counter()
    bucket_frames = Counter()
    total_frames = 0
    base_over8_violations = 0
    free_strain_nz = 0
    free_frames = 0
    bad_eps = []
    min_s = np.full(10, np.inf)
    max_s = np.full(10, -np.inf)

    for meta_p in sorted(out_dir.glob("*/meta.json")):
        ep_dir = meta_p.parent
        meta = json.loads(meta_p.read_text())
        if not meta.get("accepted"):
            continue
        gid = meta["goal_id"]
        sh = meta["case"]["shelf"]
        src = meta.get("source", "unknown")
        is_bk = bool(meta.get("is_backoff", False))
        if not is_bk and float(meta.get("force_over8_s", 1.0)) != 0.0:
            base_over8_violations += 1

        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z:
            st = z["state"]
            ac = z["action"]
            ct = z["contact"]
            bk = z["phase_bucket"]
            if st.shape[1] != 10 or ac.shape[1] != 6 or not np.isfinite(st).all() or not np.isfinite(ac).all():
                bad_eps.append(ep_dir.name)
                continue
            norm_err = float(np.max(np.abs(st[:, 2] ** 2 + st[:, 3] ** 2 - 1.0)))
            if norm_err > 1e-4:
                bad_eps.append(f"{ep_dir.name}:norm_err={norm_err:.4e}")
                continue
            for cam in VLA4_CAMERAS:
                offs = z[f"off_{cam}"]
                fsize = (ep_dir / f"cam_{cam}.bin").stat().st_size
                if len(offs) != len(st) + 1 or int(offs[-1]) != fsize:
                    bad_eps.append(f"{ep_dir.name}:cam_{cam}_mismatch")
                    break

            min_s = np.minimum(min_s, st.min(0))
            max_s = np.maximum(max_s, st.max(0))
            n = len(st)
            total_frames += n
            by_goal[gid] += 1
            by_shelf[sh] += 1
            by_source[src] += 1
            for b_id in (BUCKET_APPROACH, BUCKET_CONTACT, BUCKET_CARRY_PLACE):
                bucket_frames[b_id] += int((bk == b_id).sum())
            m_app = (bk == BUCKET_APPROACH)
            if m_app.any():
                free_frames += int(m_app.sum())
                free_strain_nz += int(((st[m_app, 8] > 0.0) | (st[m_app, 9] > 0.0)).sum())

    manifest = {
        "schema": "stage4_dataset_manifest_v1",
        "episodes_total": int(sum(by_goal.values())),
        "total_frames": int(total_frames),
        "by_goal": dict(by_goal),
        "by_shelf": dict(by_shelf),
        "by_source": dict(by_source),
        "bucket_frames": {
            "approach": int(bucket_frames[BUCKET_APPROACH]),
            "contact_extract": int(bucket_frames[BUCKET_CONTACT]),
            "carry_turn_place": int(bucket_frames[BUCKET_CARRY_PLACE]),
        },
        "base_over8_violations": int(base_over8_violations),
        "approach_free_frames": int(free_frames),
        "approach_free_strain_nonzero": int(free_strain_nz),
        "state_min": [round(float(x), 4) for x in min_s],
        "state_max": [round(float(x), 4) for x in max_s],
        "bad_episodes": bad_eps,
        "verified_ok": bool(len(bad_eps) == 0 and base_over8_violations == 0 and free_strain_nz == 0),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    if not manifest["verified_ok"]:
        raise SystemExit("Stage 4 dataset verification FAILED!")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--s1-raw-dir", type=Path, required=True)
    p.add_argument("--s3-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pack-s3-clean", action="store_true")
    p.add_argument("--pack-s1-clean", action="store_true")
    p.add_argument("--collect-backoff", action="store_true")
    p.add_argument("--backoff-target", type=int, default=40)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--backoff-workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.pack_s3_clean:
        pack_s3_clean(args.s3_dir.resolve(), out)
    if args.pack_s1_clean:
        pack_s1_clean(args.s1_raw_dir.resolve(), args.models_dir.resolve(), args.project_root.resolve(), out, args.workers)
    if args.collect_backoff:
        collect_backoff(args.models_dir.resolve(), args.region.resolve(), args.project_root.resolve(), out, args.backoff_target, args.backoff_workers)
    if args.verify:
        verify_stage4_dataset(out)


if __name__ == "__main__":
    main()
