#!/usr/bin/env python3
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, default_collate

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage4_vla_common import (
    BUCKET_APPROACH,
    BUCKET_BIFURCATION,
    BUCKET_CARRY_LOWER,
    BUCKET_CARRY_PLACE,
    BUCKET_CONTACT,
    BUCKET_RELEASE_WITHDRAW,
    BUCKET_V3_APPROACH,
    BUCKET_V3_BIFURCATION,
    BUCKET_V3_CARRY_LOWER,
    BUCKET_V3_CLOSE,
    BUCKET_V3_LIFT_EXTRACT,
    BUCKET_V3_RELEASE_WITHDRAW,
    STAGE4_GOALS,
    VLA4_ACT_DIM,
    VLA4_CAMERA_MAP,
    VLA4_CHUNK_SIZE,
    VLA4_STATE_DIM,
    Stage4VisualChunkDataset,
    build_stage4_smolvla,
    compute_safe_stats_stage4,
    discover_stage4_episodes,
)
from stage3_train_vla import WarmupEMA, weighted_flow_loss
from train_stage1 import save_checkpoint


def cosine_lr(step: int, total_steps: int, warmup: int, peak_lr: float, min_lr: float) -> float:
    if warmup > 0 and step <= warmup:
        return peak_lr * float(step) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    prog = min(1.0, max(0.0, prog))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _upload_hf_checkpoint(repo_id: str, ck_dir: Path, out_dir: Path, step_num: int):
    from huggingface_hub import HfApi
    hf_api = HfApi()
    hf_api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    for attempt in range(1, 4):
        try:
            hf_api.upload_folder(
                repo_id=repo_id,
                repo_type="model",
                folder_path=str(ck_dir),
                path_in_repo=f"checkpoints/{ck_dir.name}",
                commit_message=f"Stage 4 checkpoint {ck_dir.name} (step {step_num})",
            )
            for fname in ("report.json", "val_ep_ids.json", "train.log"):
                fp = out_dir / fname
                if fp.exists():
                    hf_api.upload_file(
                        repo_id=repo_id,
                        repo_type="model",
                        path_or_fileobj=str(fp),
                        path_in_repo=fname,
                        commit_message=f"Update {fname} at step {step_num}",
                    )
            print(json.dumps({"hf_uploaded": ck_dir.name, "repo": repo_id, "step": step_num}), flush=True)
            return
        except Exception as exc:
            print(json.dumps({"hf_upload_retry": attempt, "error": str(exc)}), flush=True)
            time.sleep(5 * attempt)
    print(json.dumps({"hf_upload_failed": ck_dir.name, "step": step_num}), flush=True)


def prepare_stage4_batch(batch: dict) -> dict:
    out = {
        "task": list(batch["task"]),
        "observation.state": batch["observation.state"],
        "action": batch["action"],
        "actions_id_pad": batch["action_is_pad"],
    }
    for tgt in VLA4_CAMERA_MAP.values():
        out[tgt] = batch[tgt]
    return out


def apply_masked_state_noise(batch: dict, raw_state: torch.Tensor, noise_std: float) -> None:
    if noise_std <= 0.0:
        return
    st = batch["observation.state"]
    n_dim = min(VLA4_STATE_DIM, st.shape[-1])
    noise = torch.randn((st.shape[0], n_dim), device=st.device, dtype=st.dtype) * float(noise_std)
    raw_gpu = raw_state.to(device=st.device)
    zero_strain_l = raw_gpu[:, 8] <= 0.0
    zero_strain_r = raw_gpu[:, 9] <= 0.0
    noise[zero_strain_l, 8] = 0.0
    noise[zero_strain_r, 9] = 0.0
    st[:, :n_dim] = st[:, :n_dim] + noise


def evaluate_stage4_split(
    policy,
    pre,
    post,
    ds: Stage4VisualChunkDataset,
    indices: np.ndarray,
    batch_size: int,
    k_samples: int,
    near_weight: float,
    contact_lift_weight: float = 1.0,
    contact_grip_weight: float = 1.0,
) -> dict:
    if len(indices) == 0:
        return {"loss": None, "mae10": None}
    policy.eval()
    g = torch.Generator(device="cuda").manual_seed(12345)
    loss_sum, mae_sum, count = 0.0, 0.0, 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(indices), batch_size):
            raw = default_collate([ds[int(j)] for j in indices[i:i + batch_size]])
            pad_mask = raw["action_is_pad"].to("cuda", dtype=torch.bool)
            is_contact = raw["is_contact"].to("cuda", dtype=torch.bool)
            batch = pre(prepare_stage4_batch(raw))
            bs = len(raw["observation.state"])
            shape = (bs, policy.config.chunk_size, policy.config.max_action_dim)
            fixed_noise = [torch.normal(0.0, 1.0, size=shape, generator=g, device="cuda") for _ in range(k_samples)]
            fixed_time = [
                torch.rand((bs,), generator=g, device="cuda", dtype=torch.float32) * 0.999 + 0.001
                for _ in range(k_samples)
            ]
            loss = weighted_flow_loss(
                policy,
                batch,
                k_samples=k_samples,
                near_weight=near_weight,
                fixed_noise=fixed_noise,
                fixed_time=fixed_time,
                pad_mask=pad_mask,
                is_contact=is_contact,
                contact_lift_weight=contact_lift_weight,
                contact_grip_weight=contact_grip_weight,
            )
            zero_noise = torch.zeros(shape, device="cuda", dtype=torch.float32)
            pred = post(policy.predict_action_chunk(batch, noise=zero_noise)).float().cpu()[:, :10, :VLA4_ACT_DIM]
            gt = raw["action"].float()[:, :10, :VLA4_ACT_DIM]
            loss_sum += float(loss) * bs
            mae_sum += float((pred - gt).abs().mean()) * bs
            count += bs
    policy.train()
    return {"loss": round(loss_sum / max(1, count), 6), "mae10": round(mae_sum / max(1, count), 5)}


def evaluate_stage4_v2_probes(
    policy,
    pre,
    post,
    ds: Stage4VisualChunkDataset,
    bif_indices: np.ndarray,
    rel_indices: np.ndarray,
    batch_size: int,
    app_indices: np.ndarray | None = None,
) -> dict:
    policy.eval()
    out_m = {
        "val_approach_lang_delta": None,
        "val_bif_lang_delta": None,
        "val_bif_hold_abs10": None,
        "val_bif_place_mae10": None,
        "val_rel_grip_mae10": None,
    }
    p_hold = STAGE4_GOALS["retrieve_hold"]["eval"][0]
    p_place = STAGE4_GOALS["place_counter"]["eval"][0]

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        if app_indices is not None and len(app_indices) > 0:
            app_delta_sum, cnt = 0.0, 0
            for i in range(0, len(app_indices), batch_size):
                raw = default_collate([ds[int(j)] for j in app_indices[i:i + batch_size]])
                bs = len(raw["observation.state"])
                shape = (bs, policy.config.chunk_size, policy.config.max_action_dim)
                zero_noise = torch.zeros(shape, device="cuda", dtype=torch.float32)

                b_hold = prepare_stage4_batch(raw)
                b_hold["task"] = [p_hold] * bs
                pred_hold = post(policy.predict_action_chunk(pre(b_hold), noise=zero_noise)).float().cpu()[:, :10, :VLA4_ACT_DIM]

                b_place = prepare_stage4_batch(raw)
                b_place["task"] = [p_place] * bs
                pred_place = post(policy.predict_action_chunk(pre(b_place), noise=zero_noise)).float().cpu()[:, :10, :VLA4_ACT_DIM]

                app_delta_sum += float((pred_place - pred_hold).abs().mean()) * bs
                cnt += bs
            out_m["val_approach_lang_delta"] = round(app_delta_sum / max(1, cnt), 5)

        if len(bif_indices) > 0:
            delta_sum, hold_sum, place_sum, cnt = 0.0, 0.0, 0.0, 0
            for i in range(0, len(bif_indices), batch_size):
                raw = default_collate([ds[int(j)] for j in bif_indices[i:i + batch_size]])
                bs = len(raw["observation.state"])
                shape = (bs, policy.config.chunk_size, policy.config.max_action_dim)
                zero_noise = torch.zeros(shape, device="cuda", dtype=torch.float32)

                b_hold = prepare_stage4_batch(raw)
                b_hold["task"] = [p_hold] * bs
                pred_hold = post(policy.predict_action_chunk(pre(b_hold), noise=zero_noise)).float().cpu()[:, :10, :VLA4_ACT_DIM]

                b_place = prepare_stage4_batch(raw)
                b_place["task"] = [p_place] * bs
                pred_place = post(policy.predict_action_chunk(pre(b_place), noise=zero_noise)).float().cpu()[:, :10, :VLA4_ACT_DIM]

                gt_place = raw["action"].float()[:, :10, :VLA4_ACT_DIM]
                delta_sum += float((pred_place[:, :, 3:5] - pred_hold[:, :, 3:5]).abs().mean()) * bs
                hold_sum += float(pred_hold[:, :, :5].abs().mean()) * bs
                place_sum += float((pred_place - gt_place).abs().mean()) * bs
                cnt += bs
            out_m["val_bif_lang_delta"] = round(delta_sum / max(1, cnt), 5)
            out_m["val_bif_hold_abs10"] = round(hold_sum / max(1, cnt), 5)
            out_m["val_bif_place_mae10"] = round(place_sum / max(1, cnt), 5)

        if len(rel_indices) > 0:
            grip_sum, cnt = 0.0, 0
            for i in range(0, len(rel_indices), batch_size):
                raw = default_collate([ds[int(j)] for j in rel_indices[i:i + batch_size]])
                bs = len(raw["observation.state"])
                shape = (bs, policy.config.chunk_size, policy.config.max_action_dim)
                zero_noise = torch.zeros(shape, device="cuda", dtype=torch.float32)
                pred = post(policy.predict_action_chunk(pre(prepare_stage4_batch(raw)), noise=zero_noise)).float().cpu()[:, :10, :VLA4_ACT_DIM]
                gt = raw["action"].float()[:, :10, :VLA4_ACT_DIM]
                grip_sum += float((pred[:, :, 5] - gt[:, :, 5]).abs().mean()) * bs
                cnt += bs
            out_m["val_rel_grip_mae10"] = round(grip_sum / max(1, cnt), 5)

    policy.train()
    return out_m


def make_stage4_sampling_weights(
    ds: Stage4VisualChunkDataset,
    train_mask: np.ndarray,
    round_weights: list[float] | None,
    w_approach: float = 0.25,
    w_contact: float = 0.40,
    w_carry: float = 0.35,
    backoff_share_of_contact: float = 0.25,
) -> np.ndarray:
    w = np.zeros(len(ds), dtype=np.float64)
    srcs = sorted(set(ds.src_ids_arr[train_mask].tolist()))
    if round_weights is None or len(round_weights) != len(srcs):
        rw = [1.0 / len(srcs)] * len(srcs)
    else:
        s_tot = sum(round_weights)
        rw = [x / s_tot for x in round_weights]

    is_v3_6bucket = bool(train_mask.any() and int(ds.bucket_arr[train_mask].max()) >= BUCKET_V3_RELEASE_WITHDRAW)
    is_v2_5bucket = bool((not is_v3_6bucket) and train_mask.any() and int(ds.bucket_arr[train_mask].max()) >= BUCKET_RELEASE_WITHDRAW)
    ep_sources = np.array([str(m.get("source", "")) for _, _, m in ds.episodes], dtype=object)
    src_name_arr = ep_sources[ds.ep_ids_arr]
    is_vx_arr = (src_name_arr == "stage4_varied_placement_ext")
    arm_arr = np.concatenate([a["state"][:, 5] for a in ds.ep_arrays], axis=0)
    grip_l_arr = np.concatenate([a["state"][:, 6] for a in ds.ep_arrays], axis=0)
    act_lift_abs = np.concatenate([np.abs(a["action"][:, 3]) for a in ds.ep_arrays], axis=0)
    frame_t_arr = np.array([t for _, t in ds.index], dtype=np.int32)
    assert len(arm_arr) == len(ds) and len(grip_l_arr) == len(ds) and len(act_lift_abs) == len(ds)

    for s_idx, src in enumerate(srcs):
        m_s = train_mask & (ds.src_ids_arr == src)
        if not m_s.any():
            continue
        if src == 0:
            shelves = sorted(set(ds.shelves_arr[m_s].tolist()))
            sh_w = rw[s_idx] / max(1, len(shelves))
            for sh in shelves:
                m_sh = m_s & (ds.shelves_arr == sh)
                if not m_sh.any():
                    continue
                if is_v3_6bucket:
                    m_app = m_sh & (ds.bucket_arr == BUCKET_V3_APPROACH)
                    if m_app.any():
                        w[m_app] += sh_w * 0.16 / m_app.sum()

                    m_cls = m_sh & (ds.bucket_arr == BUCKET_V3_CLOSE)
                    if m_cls.any():
                        w[m_cls] += sh_w * 0.10 / m_cls.sum()

                    m_le = m_sh & (ds.bucket_arr == BUCKET_V3_LIFT_EXTRACT)
                    if m_le.any():
                        m_bk = m_le & ds.backoff_arr
                        m_base = m_le & (~ds.backoff_arr)
                        bk_frac = 0.15 if (m_bk.any() and m_base.any()) else (1.0 if m_bk.any() else 0.0)
                        if m_bk.any():
                            w[m_bk] += sh_w * 0.22 * bk_frac / m_bk.sum()
                        if m_base.any():
                            base_w = sh_w * 0.22 * (1.0 - bk_frac)
                            m_lift = m_base & (act_lift_abs > 0.05)
                            m_ext = m_base & (~m_lift)
                            if m_lift.any() and m_ext.any():
                                w[m_lift] += base_w * 0.45 / m_lift.sum()
                                w[m_ext] += base_w * 0.55 / m_ext.sum()
                            else:
                                w[m_base] += base_w / m_base.sum()

                    m_bif = m_sh & (ds.bucket_arr == BUCKET_V3_BIFURCATION)
                    if m_bif.any():
                        m_g1 = m_bif & (ds.goals_arr == "retrieve_hold")
                        m_g2 = m_bif & (ds.goals_arr == "place_counter")
                        if m_g1.any() and m_g2.any():
                            w[m_g1] += sh_w * 0.18 * 0.50 / m_g1.sum()
                            w[m_g2] += sh_w * 0.18 * 0.50 / m_g2.sum()
                        else:
                            w[m_bif] += sh_w * 0.18 / m_bif.sum()

                    m_car = m_sh & (ds.bucket_arr == BUCKET_V3_CARRY_LOWER)
                    if m_car.any():
                        m_car_vx = m_car & is_vx_arr
                        m_car_base = m_car & (~is_vx_arr)
                        if m_car_vx.any() and m_car_base.any():
                            w[m_car_vx] += sh_w * 0.19 * 0.30 / m_car_vx.sum()
                            w[m_car_base] += sh_w * 0.19 * 0.70 / m_car_base.sum()
                        else:
                            w[m_car] += sh_w * 0.19 / m_car.sum()

                    m_rel = m_sh & (ds.bucket_arr == BUCKET_V3_RELEASE_WITHDRAW)
                    if m_rel.any():
                        m_rel_vx = m_rel & is_vx_arr
                        m_rel_base = m_rel & (~is_vx_arr)
                        src_pairs = ((m_rel_vx, 0.50), (m_rel_base, 0.50)) if (m_rel_vx.any() and m_rel_base.any()) else ((m_rel, 1.0),)
                        for m_src, src_share in src_pairs:
                            m_trig = m_src & (grip_l_arr < 0.35)
                            m_tail = m_src & (grip_l_arr >= 0.35)
                            if m_trig.any() and m_tail.any():
                                w[m_trig] += sh_w * 0.15 * src_share * 0.65 / m_trig.sum()
                                w[m_tail] += sh_w * 0.15 * src_share * 0.35 / m_tail.sum()
                            else:
                                w[m_src] += sh_w * 0.15 * src_share / m_src.sum()
                elif is_v2_5bucket:
                    m_app = m_sh & (ds.bucket_arr == BUCKET_APPROACH)
                    if m_app.any():
                        w[m_app] += sh_w * 0.20 / m_app.sum()

                    m_cnt = m_sh & (ds.bucket_arr == BUCKET_CONTACT)
                    if m_cnt.any():
                        m_bk = m_cnt & ds.backoff_arr
                        m_base = m_cnt & (~ds.backoff_arr)
                        bk_frac = backoff_share_of_contact if (m_bk.any() and m_base.any()) else (1.0 if m_bk.any() else 0.0)
                        if m_bk.any():
                            w[m_bk] += sh_w * 0.25 * bk_frac / m_bk.sum()
                        if m_base.any():
                            w[m_base] += sh_w * 0.25 * (1.0 - bk_frac) / m_base.sum()

                    m_bif = m_sh & (ds.bucket_arr == BUCKET_BIFURCATION)
                    if m_bif.any():
                        m_g1 = m_bif & (ds.goals_arr == "retrieve_hold")
                        m_g2 = m_bif & (ds.goals_arr == "place_counter")
                        if m_g1.any() and m_g2.any():
                            w[m_g1] += sh_w * 0.20 * 0.50 / m_g1.sum()
                            m_g2_ov = m_g2 & (arm_arr <= 0.055)
                            m_g2_post = m_g2 & (arm_arr > 0.055)
                            if m_g2_ov.any() and m_g2_post.any():
                                w[m_g2_ov] += sh_w * 0.20 * 0.50 * 0.80 / m_g2_ov.sum()
                                w[m_g2_post] += sh_w * 0.20 * 0.50 * 0.20 / m_g2_post.sum()
                            else:
                                w[m_g2] += sh_w * 0.20 * 0.50 / m_g2.sum()
                        else:
                            w[m_bif] += sh_w * 0.20 / m_bif.sum()

                    m_car = m_sh & (ds.bucket_arr == BUCKET_CARRY_LOWER)
                    if m_car.any():
                        m_car_vx = m_car & is_vx_arr
                        m_car_base = m_car & (~is_vx_arr)
                        if m_car_vx.any() and m_car_base.any():
                            w[m_car_vx] += sh_w * 0.20 * 0.30 / m_car_vx.sum()
                            w[m_car_base] += sh_w * 0.20 * 0.70 / m_car_base.sum()
                        else:
                            w[m_car] += sh_w * 0.20 / m_car.sum()

                    m_rel = m_sh & (ds.bucket_arr == BUCKET_RELEASE_WITHDRAW)
                    if m_rel.any():
                        m_rel_vx = m_rel & is_vx_arr
                        m_rel_base = m_rel & (~is_vx_arr)
                        if m_rel_vx.any() and m_rel_base.any():
                            src_pairs = ((m_rel_vx, 0.50), (m_rel_base, 0.50))
                        else:
                            src_pairs = ((m_rel, 1.0),)
                        for m_src, src_share in src_pairs:
                            m_trig = m_src & (grip_l_arr < 0.35)
                            m_tail = m_src & (grip_l_arr >= 0.35)
                            if m_trig.any() and m_tail.any():
                                w[m_trig] += sh_w * 0.15 * src_share * 0.65 / m_trig.sum()
                                w[m_tail] += sh_w * 0.15 * src_share * 0.35 / m_tail.sum()
                            else:
                                w[m_src] += sh_w * 0.15 * src_share / m_src.sum()
                else:
                    m_app = m_sh & (ds.bucket_arr == BUCKET_APPROACH)
                    if m_app.any():
                        w[m_app] += sh_w * w_approach / m_app.sum()

                    m_cnt = m_sh & (ds.bucket_arr == BUCKET_CONTACT)
                    if m_cnt.any():
                        m_bk = m_cnt & ds.backoff_arr
                        m_base = m_cnt & (~ds.backoff_arr)
                        bk_frac = backoff_share_of_contact if (m_bk.any() and m_base.any()) else (1.0 if m_bk.any() else 0.0)
                        base_frac = 1.0 - bk_frac
                        if m_bk.any():
                            w[m_bk] += sh_w * w_contact * bk_frac / m_bk.sum()
                        if m_base.any():
                            m_g1 = m_base & (ds.goals_arr == "retrieve_hold")
                            m_g2 = m_base & (ds.goals_arr == "place_counter")
                            if m_g1.any() and m_g2.any():
                                w[m_g1] += sh_w * w_contact * base_frac * 0.50 / m_g1.sum()
                                w[m_g2] += sh_w * w_contact * base_frac * 0.50 / m_g2.sum()
                            else:
                                w[m_base] += sh_w * w_contact * base_frac / m_base.sum()

                    m_car = m_sh & (ds.bucket_arr == BUCKET_CARRY_PLACE)
                    if m_car.any():
                        w[m_car] += sh_w * w_carry / m_car.sum()
        else:
            m_gen_a = m_s & (src_name_arr == "stage4_v3_post_ret_dagger")
            m_gen_b = m_s & (src_name_arr == "stage4_v3_onpolicy_dagger")
            if m_gen_a.any() and m_gen_b.any():
                gen_pairs = ((m_gen_a, 0.50, True), (m_gen_b, 0.50, False))
            elif m_gen_a.any():
                gen_pairs = ((m_gen_a, 1.0, True),)
            elif m_gen_b.any():
                gen_pairs = ((m_gen_b, 1.0, False),)
            else:
                gen_pairs = ((m_s, 1.0, False),)
            for m_g, g_share, boost_head in gen_pairs:
                shs = sorted(set(ds.shelves_arr[m_g].tolist()))
                for sh in shs:
                    m_gsh = m_g & (ds.shelves_arr == sh)
                    if not m_gsh.any():
                        continue
                    alloc = rw[s_idx] * g_share / max(1, len(shs))
                    if boost_head:
                        m_head = m_gsh & (frame_t_arr < 30)
                        m_rest = m_gsh & (~m_head)
                        if m_head.any() and m_rest.any():
                            denom = 2.0 * m_head.sum() + 1.0 * m_rest.sum()
                            w[m_head] += alloc * 2.0 / denom
                            w[m_rest] += alloc * 1.0 / denom
                        else:
                            w[m_gsh] += alloc / m_gsh.sum()
                    else:
                        w[m_gsh] += alloc / m_gsh.sum()

    tot = w.sum()
    if tot <= 0:
        raise RuntimeError("Empty sampling weights!")
    return w / tot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--round-weights", type=str, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-model", type=Path, required=True)
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--warmstart-stage3", type=Path, default=None, help="Stage 3 pretrained_model dir (loads 450M except state_proj)")
    p.add_argument("--resume-stage4", type=Path, default=None, help="Resume Stage 4 pretrained_model dir (keeps immutable normalizer)")
    p.add_argument("--unfreeze-vlm-layers", type=int, default=-1)
    p.add_argument("--unfreeze-vision", action="store_true")
    p.add_argument("--state-proj-lr-scale", type=float, default=2.0, help="LR multiplier for fresh 10-dim state_proj")
    p.add_argument("--vlm-lr-scale", type=float, default=0.2)
    p.add_argument("--vision-lr-scale", type=float, default=0.1)
    p.add_argument("--color-jitter", type=float, default=0.05)
    p.add_argument("--state-noise", type=float, default=0.01, help="Gaussian noise std in normalized state space (masked off zero strain)")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--use-sdpa", action="store_true")
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--ema", type=float, default=0.995)
    p.add_argument("--near-weight", type=float, default=2.0)
    p.add_argument("--contact-lift-weight", type=float, default=1.5)
    p.add_argument("--contact-grip-weight", type=float, default=2.5)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--val-frames", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=3000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if not args.hf_repo:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bfloat16 is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    episodes = discover_stage4_episodes(args.data_dirs)
    if not episodes:
        raise RuntimeError(f"No accepted Stage 4 episodes found in {args.data_dirs}")

    split_rng = np.random.default_rng(args.split_seed)
    train_rng = np.random.default_rng(args.seed)
    group_to_idxs: dict[str, list[int]] = {}
    group_stratum: dict[str, tuple[str, str]] = {}
    for idx, (src_idx, ep_dir, meta) in enumerate(episodes):
        src_str = str(meta.get("source", ""))
        if src_idx == 0 and not bool(meta.get("is_backoff", False)) and src_str not in (
            "stage4_varied_placement_ext", "stage4_v3_post_ret_dagger", "stage4_v3_onpolicy_dagger"
        ):
            gkey = str(meta.get("matched_from", ep_dir.name))
            group_to_idxs.setdefault(gkey, []).append(idx)
            if gkey not in group_stratum or meta.get("matched_from") is None:
                group_stratum[gkey] = (str(meta["goal_id"]), str(meta.get("case", {}).get("shelf", "all")))
    by_stratum: dict[tuple[str, str], list[str]] = {}
    for gkey, st_key in sorted(group_stratum.items()):
        by_stratum.setdefault(st_key, []).append(gkey)
    val_ep_idx = set()
    for st_key, gkeys in sorted(by_stratum.items()):
        gkeys = list(gkeys)
        split_rng.shuffle(gkeys)
        n_v = max(1, int(round(len(gkeys) * args.val_fraction))) if len(gkeys) >= 4 else 0
        for gk in gkeys[:n_v]:
            val_ep_idx.update(group_to_idxs[gk])
    train_ep_idx = set(range(len(episodes))) - val_ep_idx
    val_ep_ids = [episodes[i][1].name for i in sorted(val_ep_idx)]
    (out / "val_ep_ids.json").write_text(json.dumps({"split_seed": args.split_seed, "val_ep_ids": val_ep_ids}, indent=2) + "\n")

    train_ds = Stage4VisualChunkDataset(episodes, chunk_size=VLA4_CHUNK_SIZE, augment=True, color_jitter=args.color_jitter)
    eval_ds = Stage4VisualChunkDataset(episodes, chunk_size=VLA4_CHUNK_SIZE, augment=False, eval_paraphrase_idx=0)
    is_val = np.isin(train_ds.ep_ids_arr, list(val_ep_idx))
    train_mask = ~is_val

    dataset_stats = None if args.resume_stage4 is not None else compute_safe_stats_stage4(episodes, train_ep_idx)
    policy, pre, post, cfg, loaded_info = build_stage4_smolvla(
        args.base_model.resolve(),
        args.processor.resolve(),
        dataset_stats,
        warmstart_stage3_ckpt=args.warmstart_stage3,
        resume_stage4_ckpt=args.resume_stage4,
        unfreeze_vlm_layers=args.unfreeze_vlm_layers,
        unfreeze_vision=args.unfreeze_vision,
        device="cuda",
    )
    if args.use_sdpa:
        def _sdpa_attention_forward(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
            q = query_states.transpose(1, 2)
            k = key_states.transpose(1, 2)
            v = value_states.transpose(1, 2)
            if k.dtype != q.dtype:
                k = k.to(q.dtype)
            if v.dtype != q.dtype:
                v = v.to(q.dtype)
            m = attention_mask[:, None, :, :]
            safe_m = m | (~m.any(dim=-1, keepdim=True))
            out_t = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_m, enable_gqa=(q.shape[1] != k.shape[1]))
            return out_t.transpose(1, 2).reshape(batch_size, -1, q.shape[1] * head_dim)
        policy.model.vlm_with_expert.eager_attention_forward = _sdpa_attention_forward
        loaded_info["attention"] = "pytorch_fused_sdpa"

    state_proj_params, vision_params, vlm_params, expert_params = [], [], [], []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if "state_proj" in name:
            state_proj_params.append(param)
        elif "vision_model" in name:
            vision_params.append(param)
        elif "vlm_with_expert.vlm" in name:
            vlm_params.append(param)
        else:
            expert_params.append(param)

    param_groups = []
    if state_proj_params:
        param_groups.append({"params": state_proj_params, "lr": args.lr * args.state_proj_lr_scale, "lr_scale": args.state_proj_lr_scale})
    if expert_params:
        param_groups.append({"params": expert_params, "lr": args.lr, "lr_scale": 1.0})
    if vlm_params:
        param_groups.append({"params": vlm_params, "lr": args.lr * args.vlm_lr_scale, "lr_scale": args.vlm_lr_scale})
    if vision_params:
        param_groups.append({"params": vision_params, "lr": args.lr * args.vision_lr_scale, "lr_scale": args.vision_lr_scale})

    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay, fused=True)
    ema = WarmupEMA(policy, decay=args.ema)

    rw = [float(x) for x in args.round_weights.split(",")] if args.round_weights else None
    weights = make_stage4_sampling_weights(train_ds, train_mask, rw)

    is_v3_6b = bool(is_val.any() and int(eval_ds.bucket_arr[is_val].max()) >= BUCKET_V3_RELEASE_WITHDRAW)
    val_all_pool = np.where(is_val)[0]
    if is_v3_6b:
        val_contact_pool = np.where(is_val & np.isin(eval_ds.bucket_arr, [BUCKET_V3_CLOSE, BUCKET_V3_LIFT_EXTRACT, BUCKET_V3_BIFURCATION]))[0]
        val_carry_pool = np.where(is_val & np.isin(eval_ds.bucket_arr, [BUCKET_V3_CARRY_LOWER, BUCKET_V3_RELEASE_WITHDRAW]))[0]
    else:
        val_contact_pool = np.where(is_val & np.isin(eval_ds.bucket_arr, [BUCKET_CONTACT, BUCKET_BIFURCATION]))[0]
        val_carry_pool = np.where(is_val & np.isin(eval_ds.bucket_arr, [BUCKET_CARRY_LOWER, BUCKET_RELEASE_WITHDRAW]))[0]
        if len(val_carry_pool) == 0:
            val_carry_pool = np.where(is_val & (eval_ds.bucket_arr == BUCKET_CARRY_PLACE))[0]
    tr_all_pool = np.where(train_mask)[0]

    def _pick(pool, k):
        if len(pool) == 0:
            return np.array([], dtype=np.int64)
        return split_rng.choice(pool, size=min(k, len(pool)), replace=False)

    val_all_idx = _pick(val_all_pool, args.val_frames)
    val_contact_idx = _pick(val_contact_pool, args.val_frames)
    val_carry_idx = _pick(val_carry_pool, args.val_frames)
    tr_sample_idx = _pick(tr_all_pool, args.val_frames)

    eval_arm_arr = np.concatenate([a["state"][:, 5] for a in eval_ds.ep_arrays], axis=0)
    eval_grip_l_arr = np.concatenate([a["state"][:, 6] for a in eval_ds.ep_arrays], axis=0)
    val_app_probe_pool = np.where(is_val & (eval_ds.bucket_arr == BUCKET_V3_APPROACH))[0]
    val_app_probe_idx = _pick(val_app_probe_pool, min(32, max(1, args.val_frames)))
    bif_bkt_id = BUCKET_V3_BIFURCATION if is_v3_6b else BUCKET_BIFURCATION
    bif_cand = np.where(
        is_val & (eval_ds.goals_arr == "place_counter") & (eval_ds.bucket_arr == bif_bkt_id) & (eval_arm_arr <= 0.055)
    )[0]
    bif_active = []
    for idx_f in bif_cand:
        ep_i, t_i = eval_ds.index[int(idx_f)]
        a_sl = eval_ds.ep_arrays[ep_i]["action"][t_i:t_i + 10, 3:5]
        if len(a_sl) > 0 and float(np.abs(a_sl).max()) > 0.10:
            bif_active.append(int(idx_f))
    val_bif_probe_pool = np.asarray(bif_active, dtype=np.int64) if bif_active else bif_cand
    val_bif_probe_idx = _pick(val_bif_probe_pool, min(32, max(1, args.val_frames)))
    rel_bkt_id = BUCKET_V3_RELEASE_WITHDRAW if is_v3_6b else BUCKET_RELEASE_WITHDRAW
    val_rel_probe_pool = np.where(
        is_val & (eval_ds.bucket_arr == rel_bkt_id) & (eval_grip_l_arr < 0.35)
    )[0]
    val_rel_probe_idx = _pick(val_rel_probe_pool, min(64, max(1, args.val_frames)))

    micro_total = args.steps * args.grad_accum
    sampled_idx = train_rng.choice(len(train_ds), size=micro_total * args.batch_size, replace=True, p=weights)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampled_idx.tolist(),
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    n_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    report = {
        "status": "running",
        "stage": "stage4_full_task_multigoal_vla",
        "args": {k: (str(v) if isinstance(v, Path) else ([str(x) for x in v] if isinstance(v, list) else v)) for k, v in vars(args).items()},
        "goals": STAGE4_GOALS,
        "camera_map": VLA4_CAMERA_MAP,
        "state_dim": VLA4_STATE_DIM,
        "action_dim": VLA4_ACT_DIM,
        "loaded_info": loaded_info,
        "val_ep_ids": val_ep_ids,
        "trainable_params": int(n_trainable),
        "state_proj_params": int(sum(p.numel() for p in state_proj_params)),
        "vision_params": int(sum(p.numel() for p in vision_params)),
        "vlm_params": int(sum(p.numel() for p in vlm_params)),
        "expert_params": int(sum(p.numel() for p in expert_params)),
        "total_episodes": len(episodes),
        "train_episodes": len(train_ep_idx),
        "val_episodes": len(val_ep_idx),
        "train_frames": int(train_mask.sum()),
        "effective_batch": args.batch_size * args.grad_accum,
        "k_samples": args.k_samples,
        "gpu_name": torch.cuda.get_device_name(),
        "runtime": {"lerobot": version("lerobot"), "torch": torch.__version__, "transformers": version("transformers")},
        "validation": [],
    }
    print(json.dumps({
        k: report[k] for k in (
            "stage", "trainable_params", "state_proj_params", "vision_params", "vlm_params", "expert_params",
            "total_episodes", "train_episodes", "val_episodes", "train_frames", "effective_batch", "loaded_info",
        )
    }), flush=True)

    def _run_val(step_i: int, include_ema: bool):
        entry = {"step": step_i}
        r_all = evaluate_stage4_split(policy, pre, post, eval_ds, val_all_idx, args.batch_size, args.k_samples, args.near_weight)
        r_cnt = evaluate_stage4_split(policy, pre, post, eval_ds, val_contact_idx, args.batch_size, args.k_samples, args.near_weight)
        r_car = evaluate_stage4_split(policy, pre, post, eval_ds, val_carry_idx, args.batch_size, args.k_samples, args.near_weight)
        r_tr = evaluate_stage4_split(policy, pre, post, eval_ds, tr_sample_idx, args.batch_size, args.k_samples, args.near_weight)
        r_prb = evaluate_stage4_v2_probes(policy, pre, post, eval_ds, val_bif_probe_idx, val_rel_probe_idx, args.batch_size, app_indices=val_app_probe_idx)
        entry.update({
            "val_all": r_all["loss"], "val_all_mae10": r_all["mae10"],
            "val_contact": r_cnt["loss"], "val_contact_mae10": r_cnt["mae10"],
            "val_carry": r_car["loss"], "val_carry_mae10": r_car["mae10"],
            "train_sample": r_tr["loss"], "train_sample_mae10": r_tr["mae10"],
            **r_prb,
        })
        if include_ema:
            bak = ema.apply_to(policy)
            e_all = evaluate_stage4_split(policy, pre, post, eval_ds, val_all_idx, args.batch_size, args.k_samples, args.near_weight)
            e_cnt = evaluate_stage4_split(policy, pre, post, eval_ds, val_contact_idx, args.batch_size, args.k_samples, args.near_weight)
            e_car = evaluate_stage4_split(policy, pre, post, eval_ds, val_carry_idx, args.batch_size, args.k_samples, args.near_weight)
            e_tr = evaluate_stage4_split(policy, pre, post, eval_ds, tr_sample_idx, args.batch_size, args.k_samples, args.near_weight)
            e_prb = evaluate_stage4_v2_probes(policy, pre, post, eval_ds, val_bif_probe_idx, val_rel_probe_idx, args.batch_size, app_indices=val_app_probe_idx)
            ema.restore(policy, bak)
            entry["ema"] = {
                "val_all": e_all["loss"], "val_all_mae10": e_all["mae10"],
                "val_contact": e_cnt["loss"], "val_contact_mae10": e_cnt["mae10"],
                "val_carry": e_car["loss"], "val_carry_mae10": e_car["mae10"],
                "train_sample": e_tr["loss"], "train_sample_mae10": e_tr["mae10"],
                **e_prb,
            }
        report["validation"].append(entry)
        print(json.dumps({"eval": entry}), flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    _run_val(0, include_ema=False)

    t0 = time.time()
    running_loss, grad_norm_sum, n_log = 0.0, 0.0, 0
    it = iter(loader)
    for step in range(1, args.steps + 1):
        lr_cur = cosine_lr(step, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur * pg["lr_scale"]
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            raw = next(it)
            pad_mask = raw["action_is_pad"].to("cuda", dtype=torch.bool)
            is_contact = raw["is_contact"].to("cuda", dtype=torch.bool)
            batch = pre(prepare_stage4_batch(raw))
            apply_masked_state_noise(batch, raw["observation.state"], args.state_noise)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = weighted_flow_loss(
                    policy,
                    batch,
                    k_samples=args.k_samples,
                    near_weight=args.near_weight,
                    pad_mask=pad_mask,
                    is_contact=is_contact,
                    contact_lift_weight=args.contact_lift_weight,
                    contact_grip_weight=args.contact_grip_weight,
                ) / args.grad_accum
            loss.backward()
            step_loss += float(loss.detach())
        gn = float(torch.nn.utils.clip_grad_norm_(
            [p for pg in opt.param_groups for p in pg["params"]], 1.0
        ))
        opt.step()
        ema.update(policy)
        running_loss += step_loss
        grad_norm_sum += gn
        n_log += 1

        if step == 1 or step % 50 == 0 or step == args.steps:
            el = time.time() - t0
            s_per_upd = el / step
            eta_min = (args.steps - step) * s_per_upd / 60.0
            print(json.dumps({
                "step": step,
                "loss": round(running_loss / max(1, n_log), 5),
                "lr": round(lr_cur, 7),
                "grad_norm": round(grad_norm_sum / max(1, n_log), 3),
                "s_per_upd": round(s_per_upd, 2),
                "eta_min": round(eta_min, 1),
                "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }), flush=True)
            running_loss, grad_norm_sum, n_log = 0.0, 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            _run_val(step, include_ema=True)

        if step % args.save_every == 0 or step == args.steps:
            bak = ema.apply_to(policy)
            ckpt_ema = save_checkpoint(out, policy, pre, post, report, step, tag="ema")
            ema.restore(policy, bak)
            report["checkpoint_ema"] = str(ckpt_ema / "pretrained_model")
            if step == args.steps:
                ckpt_raw = save_checkpoint(out, policy, pre, post, report, step)
                report["checkpoint"] = str(ckpt_raw / "pretrained_model")
            (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            if args.hf_repo:
                _upload_hf_checkpoint(args.hf_repo, ckpt_ema, out, step)

    report["status"] = "completed"
    report["wall_minutes"] = round((time.time() - t0) / 60.0, 2)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.hf_repo:
        _upload_hf_checkpoint(args.hf_repo, out / "checkpoints" / f"step_{args.steps:06d}_ema", out, args.steps)
    print(json.dumps({"completed": True, "wall_minutes": report["wall_minutes"], "checkpoint_ema": report.get("checkpoint_ema")}), flush=True)


if __name__ == "__main__":
    main()
