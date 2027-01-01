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

M1_BUCKET_APPROACH = 0
M1_BUCKET_CONTACT_CLOSE = 1
M1_BUCKET_EXTRACT = 2
M1_BUCKET_BIFURCATION = 3
M1_BUCKET_CARRY_TRANSPORT = 4
M1_BUCKET_PLACE_RELEASE = 5
M1_BUCKET_NAMES = {
    0: "approach",
    1: "contact_close",
    2: "extract",
    3: "bifurcation",
    4: "carry_transport",
    5: "place_release",
}
from stage3_train_vla import WarmupEMA, weighted_flow_loss


def batched_weighted_flow_loss(
    policy,
    batch,
    k_samples=4,
    near_steps=15,
    near_weight=2.0,
    fixed_noise=None,
    fixed_time=None,
    pad_mask=None,
    is_contact=None,
    contact_lift_weight=1.0,
    contact_grip_weight=1.0,
):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    m = policy.model
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch["observation.language.tokens"]
    lang_masks = batch["observation.language.attention_mask"]
    actions = policy.prepare_action(batch)
    if pad_mask is None:
        pad_mask = batch.get("actions_id_pad")
    if pad_mask is not None:
        pad_mask = pad_mask.to(device=actions.device, dtype=torch.bool)

    prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
    _, past_kv = m.vlm_with_expert.forward(
        attention_mask=prefix_att_2d,
        position_ids=prefix_pos,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
        fill_kv_cache=True,
    )

    bsize, prefix_len = prefix_pad_masks.shape
    chunk_len = m.config.chunk_size
    K = int(k_samples)

    if fixed_noise is not None:
        noise = torch.cat(list(fixed_noise[:K]), dim=0)
    else:
        noise = m.sample_noise((K * bsize, actions.shape[1], actions.shape[2]), actions.device)
    if fixed_time is not None:
        t = torch.cat(list(fixed_time[:K]), dim=0)
    else:
        t = m.sample_time(K * bsize, actions.device)

    actions_k = actions.repeat(K, 1, 1)
    x_t = t[:, None, None] * noise + (1.0 - t[:, None, None]) * actions_k
    u_t = noise - actions_k

    suffix_embs, suffix_pad_masks, suffix_att_masks = m.embed_suffix(x_t, t)
    suffix_len = suffix_pad_masks.shape[1]
    prefix_pad_k = prefix_pad_masks.repeat(K, 1)
    prefix_pad_2d = prefix_pad_k[:, None, :].expand(K * bsize, suffix_len, prefix_len)
    suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
    full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
    suffix_pos = torch.sum(prefix_pad_k, dim=-1)[:, None] + torch.cumsum(suffix_pad_masks, dim=-1) - 1

    past_kv_k = {
        layer_idx: {
            "key_states": kv["key_states"].repeat(K, 1, 1, 1),
            "value_states": kv["value_states"].repeat(K, 1, 1, 1),
        }
        for layer_idx, kv in past_kv.items()
    }
    (_, suffix_out), _ = m.vlm_with_expert.forward(
        attention_mask=full_att_2d,
        position_ids=suffix_pos,
        past_key_values=past_kv_k,
        inputs_embeds=[None, suffix_embs],
        use_cache=True,
        fill_kv_cache=False,
    )
    v_t = m.action_out_proj(suffix_out[:, -chunk_len:].to(torch.float32))
    losses = F.mse_loss(u_t.to(torch.float32), v_t, reduction="none")

    step_w = torch.ones((1, chunk_len, 1), device=actions.device, dtype=torch.float32)
    if near_steps > 0 and near_weight != 1.0:
        step_w[:, :min(near_steps, chunk_len), :] = float(near_weight)

    base_dim_w = torch.full((bsize, 1, losses.shape[-1]), 0.1, device=actions.device, dtype=torch.float32)
    base_dim_w[:, :, :6] = 1.0
    dim_w = base_dim_w.clone()
    if is_contact is not None and (contact_lift_weight != 1.0 or contact_grip_weight != 1.0):
        cmask = is_contact.to(device=actions.device, dtype=torch.bool)
        if cmask.any():
            dim_w[cmask, :, 3] = float(contact_lift_weight)
            dim_w[cmask, :, 5] = float(contact_grip_weight)
    w = (step_w * dim_w).repeat(K, 1, 1)
    denom_w = (step_w * base_dim_w).repeat(K, 1, 1)
    if pad_mask is not None:
        valid = (~pad_mask).unsqueeze(-1).to(torch.float32).repeat(K, 1, 1)
        w = w * valid
        denom_w = denom_w * valid
    return (losses * w).sum() / denom_w.sum().clamp_min(1.0)


class FastWarmupEMA(WarmupEMA):

    def __init__(self, model, decay: float = 0.995):
        super().__init__(model, decay=decay)
        self._keys = list(self.shadow.keys())
        self._shadow_list = [self.shadow[k] for k in self._keys]

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        p_map = dict(model.named_parameters())
        params = [p_map[k].detach().float() for k in self._keys]
        torch._foreach_lerp_(self._shadow_list, params, 1.0 - d)
from stage4_train_vla import (
    _upload_hf_checkpoint,
    apply_masked_state_noise,
    cosine_lr,
    evaluate_stage4_split,
    evaluate_stage4_v2_probes,
    prepare_stage4_batch,
)
from stage4_vla_common import (
    STAGE4_GOALS,
    VLA4_ACT_DIM,
    VLA4_CAMERA_MAP,
    VLA4_CAMERAS,
    VLA4_CHUNK_SIZE,
    VLA4_STATE_DIM,
    Stage4VisualChunkDataset,
    build_stage4_smolvla,
    compute_safe_stats_stage4,
    decode_jpeg_rgb,
    discover_stage4_episodes,
)
from train_stage1 import save_checkpoint

M1_BUCKET_SHARES = {
    M1_BUCKET_APPROACH: 0.14,
    M1_BUCKET_CONTACT_CLOSE: 0.16,
    M1_BUCKET_EXTRACT: 0.16,
    M1_BUCKET_BIFURCATION: 0.20,
    M1_BUCKET_CARRY_TRANSPORT: 0.18,
    M1_BUCKET_PLACE_RELEASE: 0.16,
}
SHARED_BUCKETS = (
    M1_BUCKET_APPROACH,
    M1_BUCKET_CONTACT_CLOSE,
    M1_BUCKET_EXTRACT,
    M1_BUCKET_BIFURCATION,
)
PLACE_ONLY_BUCKETS = (
    M1_BUCKET_CARRY_TRANSPORT,
    M1_BUCKET_PLACE_RELEASE,
)


def effective_cgroup_cpus() -> int:
    try:
        p = Path("/sys/fs/cgroup/cpu.max")
        if p.exists():
            parts = p.read_text().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, int(math.floor(quota / period)))
    except Exception:
        pass
    try:
        q_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q_p.exists() and p_p.exists():
            quota, period = int(q_p.read_text().strip()), int(p_p.read_text().strip())
            if quota > 0 and period > 0:
                return max(1, int(math.floor(quota / period)))
    except Exception:
        pass
    return max(1, os.cpu_count() or 1)


class RAMCachedStage4Dataset(Stage4VisualChunkDataset):

    def __init__(self, *args, ram_cache: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.ram_cache = bool(ram_cache)
        self._cam_blobs: dict[tuple[str, str], bytes] | None = None
        if self.ram_cache:
            t0 = time.time()
            total_bytes = 0
            blobs: dict[tuple[str, str], bytes] = {}
            for arr in self.ep_arrays:
                d = arr["dir"]
                dk = str(d)
                for cam in VLA4_CAMERAS:
                    raw = (d / f"cam_{cam}.bin").read_bytes()
                    blobs[(dk, cam)] = raw
                    total_bytes += len(raw)
            self._cam_blobs = blobs
            print(json.dumps({
                "ram_cache_loaded": True,
                "episodes": len(self.ep_arrays),
                "ram_gb": round(total_bytes / 1e9, 2),
                "load_s": round(time.time() - t0, 1),
            }), flush=True)

    def _read_cam_tensor(self, ep_dir: Path, cam: str, offs: np.ndarray, t: int) -> torch.Tensor:
        start = int(offs[t])
        end = int(offs[t + 1])
        if self._cam_blobs is not None:
            raw = self._cam_blobs[(str(ep_dir), cam)][start:end]
        else:
            with (ep_dir / f"cam_{cam}.bin").open("rb") as f:
                f.seek(start)
                raw = f.read(end - start)
        rgb = decode_jpeg_rgb(raw).copy()
        img = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        if self._color_tf is not None:
            img = self._color_tf(img)
        return img


M1_R1_BUCKET_SHARES = {
    M1_BUCKET_CONTACT_CLOSE: 0.03,
    M1_BUCKET_EXTRACT: 0.02,
    M1_BUCKET_BIFURCATION: 0.06,
    M1_BUCKET_CARRY_TRANSPORT: 0.50,
    M1_BUCKET_PLACE_RELEASE: 0.39,
}


def make_m1_sampling_weights(
    ds: Stage4VisualChunkDataset,
    train_mask: np.ndarray,
    strict_assertions: bool = True,
    r1_weight: float = 0.0,
) -> tuple[np.ndarray, dict]:
    n = len(ds)
    w = np.zeros(n, dtype=np.float64)
    buckets = ds.bucket_arr
    shelves = ds.shelves_arr
    goals = ds.goals_arr
    srcs = ds.src_ids_arr
    has_r1 = bool(r1_weight > 0.0 and np.any(train_mask & (srcs > 0)))
    base_share = 1.0 - float(r1_weight) if has_r1 else 1.0
    base_mask = train_mask & (srcs == 0) if has_r1 else train_mask
    active_shelves = sorted({str(s) for s in shelves[base_mask]})

    for bkt, b_share in M1_BUCKET_SHARES.items():
        b_mask = base_mask & (buckets == bkt)
        if not np.any(b_mask):
            if strict_assertions:
                raise AssertionError(f"Empty base training bucket {bkt} ({M1_BUCKET_NAMES[bkt]})!")
            continue

        b_goals = ("retrieve_hold", "place_counter") if bkt in SHARED_BUCKETS else ("place_counter",)
        present_goals = [g for g in b_goals if np.any(b_mask & (goals == g))]
        if strict_assertions and len(present_goals) != len(b_goals):
            raise AssertionError(f"Bucket {M1_BUCKET_NAMES[bkt]} missing goals: expected {b_goals}, got {present_goals}")

        per_goal_share = (base_share * b_share) / float(len(present_goals))
        for g in present_goals:
            g_mask = b_mask & (goals == g)
            present_shelves = [sh for sh in active_shelves if np.any(g_mask & (shelves == sh))]
            if strict_assertions and len(present_shelves) != len(active_shelves):
                raise AssertionError(f"Bucket {M1_BUCKET_NAMES[bkt]} goal={g} missing shelves: {present_shelves} vs {active_shelves}")
            per_shelf_share = per_goal_share / float(len(present_shelves))
            for sh in present_shelves:
                m = g_mask & (shelves == sh)
                w[m] = per_shelf_share / float(int(m.sum()))

    if has_r1:
        r1_mask = train_mask & (srcs > 0)
        present_r1 = {bkt: sh for bkt, sh in M1_R1_BUCKET_SHARES.items() if np.any(r1_mask & (buckets == bkt))}
        r1_norm = sum(present_r1.values())
        assert r1_norm > 0.0, "No valid R1 buckets found!"
        for bkt, raw_sh in present_r1.items():
            b_share = float(r1_weight) * (raw_sh / r1_norm)
            b_mask = r1_mask & (buckets == bkt)
            present_shelves = [sh for sh in active_shelves if np.any(b_mask & (shelves == sh))]
            per_shelf_share = b_share / float(len(present_shelves))
            for sh in present_shelves:
                m = b_mask & (shelves == sh)
                w[m] = per_shelf_share / float(int(m.sum()))

    total_w = float(w.sum())
    assert total_w > 0.0 and np.isfinite(w).all(), f"Invalid weight sum: {total_w}"
    w /= total_w

    audit = {"buckets": {}, "shelves": {}, "goals": {}, "sources": {}, "shared_goal_balance_base": {}}
    for bkt, name in M1_BUCKET_NAMES.items():
        m = train_mask & (buckets == bkt)
        eff = float(w[m].sum())
        r1_eff = float(w[m & (srcs > 0)].sum()) if has_r1 else 0.0
        audit["buckets"][name] = {
            "effective": round(eff, 5),
            "r1_share": round(r1_eff, 5),
            "raw_frames": int(m.sum()),
        }
        if strict_assertions and not has_r1:
            assert abs(eff - M1_BUCKET_SHARES[bkt]) < 1e-3, f"Bucket {name} share {eff:.4f} != {M1_BUCKET_SHARES[bkt]:.4f}"

    if strict_assertions and has_r1:
        r1_realized = float(w[train_mask & (srcs > 0)].sum())
        assert abs(r1_realized - float(r1_weight)) < 1e-3, f"R1 share {r1_realized:.4f} != {r1_weight}"
        assert audit["buckets"]["carry_transport"]["effective"] >= 0.25, "carry_transport under-weighted in R1!"
        assert audit["buckets"]["place_release"]["effective"] >= 0.20, "place_release under-weighted in R1!"
        assert audit["buckets"]["bifurcation"]["effective"] >= 0.12, "bifurcation under-weighted in R1!"

    for bkt in SHARED_BUCKETS:
        name = M1_BUCKET_NAMES[bkt]
        m_h = base_mask & (buckets == bkt) & (goals == "retrieve_hold")
        m_p = base_mask & (buckets == bkt) & (goals == "place_counter")
        wh, wp = float(w[m_h].sum()), float(w[m_p].sum())
        ratio_h = wh / max(wh + wp, 1e-12)
        audit["shared_goal_balance_base"][name] = {"hold_share": round(ratio_h, 4), "place_share": round(1.0 - ratio_h, 4)}
        if strict_assertions:
            assert abs(ratio_h - 0.5) < 1e-3, f"Base shared bucket {name} unbalanced: hold={ratio_h:.4f}"

    for sh in active_shelves:
        audit["shelves"][sh] = round(float(w[train_mask & (shelves == sh)].sum()), 5)
    for g in ("retrieve_hold", "place_counter"):
        audit["goals"][g] = round(float(w[train_mask & (goals == g)].sum()), 5)
    audit["sources"]["base"] = round(float(w[train_mask & (srcs == 0)].sum()), 5)
    if has_r1:
        audit["sources"]["r1_dagger"] = round(float(w[train_mask & (srcs > 0)].sum()), 5)

    return w, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--base-model", type=Path, required=True)
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--warmstart-stage3", type=Path, default=None)
    p.add_argument("--resume-stage4", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--vlm-lr-scale", type=float, default=0.3)
    p.add_argument("--vision-lr-scale", type=float, default=0.1)
    p.add_argument("--state-proj-lr-scale", type=float, default=3.0)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--unfreeze-vlm-layers", type=int, default=-1)
    p.add_argument("--unfreeze-vision", action="store_true", default=True)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--near-weight", type=float, default=2.0)
    p.add_argument("--contact-lift-weight", type=float, default=1.5)
    p.add_argument("--contact-grip-weight", type=float, default=2.5)
    p.add_argument("--ema", type=float, default=0.995)
    p.add_argument("--color-jitter", type=float, default=0.05)
    p.add_argument("--state-noise", type=float, default=0.02)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--val-frames", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=6000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ram-cache", action="store_true", help="Preload all JPEG camera blobs into RAM")
    p.add_argument("--use-sdpa", action="store_true", default=True)
    p.add_argument("--no-sdpa", dest="use_sdpa", action="store_false")
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--r1-weight", type=float, default=0.0, help="Bucket-balanced share for src_idx>0 (R1 DAgger/high-margin)")
    p.add_argument("--audit-only", action="store_true", help="Run split + sampling-weight audit and exit 0")
    args = p.parse_args()

    true_cpus = effective_cgroup_cpus()
    safe_workers = min(int(args.workers), max(0, true_cpus - 2)) if args.workers > 0 else 0
    if safe_workers != args.workers:
        print(json.dumps({"cgroup_cpus": true_cpus, "requested_workers": args.workers, "clamped_workers": safe_workers}), flush=True)
    args.workers = safe_workers

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    episodes = discover_stage4_episodes(args.data_dirs)
    if not episodes:
        raise RuntimeError(f"No accepted M1 episodes found in {args.data_dirs}")

    split_rng = np.random.default_rng(args.split_seed)
    train_rng = np.random.default_rng(args.seed)
    pair_to_idxs: dict[str, list[int]] = {}
    pair_shelf: dict[str, str] = {}
    for idx, (src_idx, ep_dir, meta) in enumerate(episodes):
        if src_idx != 0:
            continue
        pid = str(meta.get("pair_id", ep_dir.name))
        pair_to_idxs.setdefault(pid, []).append(idx)
        pair_shelf[pid] = str(meta.get("case", {}).get("shelf", "all"))

    by_shelf: dict[str, list[str]] = {}
    for pid, sh in sorted(pair_shelf.items()):
        by_shelf.setdefault(sh, []).append(pid)

    val_ep_idx: set[int] = set()
    for sh, pids in sorted(by_shelf.items()):
        pids = list(pids)
        split_rng.shuffle(pids)
        n_v = max(1, int(round(len(pids) * args.val_fraction))) if len(pids) >= 4 else 0
        for pid in pids[:n_v]:
            val_ep_idx.update(pair_to_idxs[pid])
    train_ep_idx = set(range(len(episodes))) - val_ep_idx
    val_ep_ids = [episodes[i][1].name for i in sorted(val_ep_idx)]
    (out / "val_ep_ids.json").write_text(json.dumps({"split_seed": args.split_seed, "val_ep_ids": val_ep_ids}, indent=2) + "\n")

    train_ds = RAMCachedStage4Dataset(
        episodes, chunk_size=VLA4_CHUNK_SIZE, augment=True, color_jitter=args.color_jitter, ram_cache=args.ram_cache
    )
    eval_ds = RAMCachedStage4Dataset(
        episodes, chunk_size=VLA4_CHUNK_SIZE, augment=False, eval_paraphrase_idx=0, ram_cache=False
    )
    if args.ram_cache and train_ds._cam_blobs is not None:
        eval_ds._cam_blobs = train_ds._cam_blobs

    is_val = np.isin(train_ds.ep_ids_arr, list(val_ep_idx))
    train_mask = ~is_val

    weights, sampling_audit = make_m1_sampling_weights(train_ds, train_mask, strict_assertions=True, r1_weight=args.r1_weight)
    eff_bs = args.batch_size * args.grad_accum
    planned_epochs = round(float(args.steps * eff_bs) / float(max(1, int(train_mask.sum()))), 2)
    print("SAMPLING AUDIT (ALL ASSERTIONS PASSED):", json.dumps({
        "train_episodes": len(train_ep_idx),
        "val_episodes": len(val_ep_idx),
        "train_frames": int(train_mask.sum()),
        "val_frames": int(is_val.sum()),
        "planned_steps": args.steps,
        "effective_batch": eff_bs,
        "planned_epochs": planned_epochs,
        **sampling_audit,
    }, indent=2), flush=True)
    if args.audit_only:
        return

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

    def _pick(pool, k):
        if len(pool) == 0:
            return np.array([], dtype=np.int64)
        return split_rng.choice(pool, size=min(k, len(pool)), replace=False)

    val_all_idx = _pick(np.where(is_val)[0], args.val_frames)
    val_contact_idx = _pick(
        np.where(is_val & np.isin(eval_ds.bucket_arr, [M1_BUCKET_CONTACT_CLOSE, M1_BUCKET_EXTRACT, M1_BUCKET_BIFURCATION]))[0],
        args.val_frames,
    )
    val_carry_idx = _pick(
        np.where(is_val & np.isin(eval_ds.bucket_arr, [M1_BUCKET_CARRY_TRANSPORT, M1_BUCKET_PLACE_RELEASE]))[0],
        args.val_frames,
    )
    tr_sample_idx = _pick(np.where(train_mask)[0], args.val_frames)

    val_app_probe_idx = _pick(np.where(is_val & (eval_ds.bucket_arr == M1_BUCKET_APPROACH))[0], min(32, max(1, args.val_frames)))
    val_bif_probe_idx = _pick(
        np.where(is_val & (eval_ds.goals_arr == "place_counter") & (eval_ds.bucket_arr == M1_BUCKET_BIFURCATION))[0],
        min(32, max(1, args.val_frames)),
    )
    eval_grip_l_arr = np.concatenate([a["state"][:, 6] for a in eval_ds.ep_arrays], axis=0)
    val_rel_probe_idx = _pick(
        np.where(is_val & (eval_ds.bucket_arr == M1_BUCKET_PLACE_RELEASE) & (eval_grip_l_arr < 0.35))[0],
        min(64, max(1, args.val_frames)),
    )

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
        "stage": "m1_rl_compressed_multigoal_vla",
        "camera_map": VLA4_CAMERA_MAP,
        "args": {k: (str(v) if isinstance(v, Path) else ([str(x) for x in v] if isinstance(v, list) else v)) for k, v in vars(args).items()},
        "sampling_audit": sampling_audit,
        "cgroup_cpus": true_cpus,
        "loaded_info": loaded_info,
        "val_ep_ids": val_ep_ids,
        "trainable_params": int(n_trainable),
        "total_episodes": len(episodes),
        "train_episodes": len(train_ep_idx),
        "val_episodes": len(val_ep_idx),
        "train_frames": int(train_mask.sum()),
        "effective_batch": eff_bs,
        "planned_epochs": planned_epochs,
        "k_samples": args.k_samples,
        "gpu_name": torch.cuda.get_device_name(),
        "runtime": {"lerobot": version("lerobot"), "torch": torch.__version__, "transformers": version("transformers")},
        "validation": [],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def _run_val(step_i: int, include_ema: bool):
        entry = {"step": step_i, "epochs_seen": round(float(step_i * eff_bs) / float(max(1, int(train_mask.sum()))), 3)}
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

    if len(val_all_idx) > 0:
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
                loss = batched_weighted_flow_loss(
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

        if step == 1 or step == 10 or step == 20 or step % 50 == 0 or step == args.steps:
            el = time.time() - t0
            s_per_upd = el / step
            eta_min = (args.steps - step) * s_per_upd / 60.0
            print(json.dumps({
                "step": step,
                "epochs_seen": round(float(step * eff_bs) / float(max(1, int(train_mask.sum()))), 3),
                "loss": round(running_loss / max(1, n_log), 5),
                "lr": round(lr_cur, 7),
                "grad_norm": round(grad_norm_sum / max(1, n_log), 3),
                "s_per_upd": round(s_per_upd, 2),
                "samples_per_s": round(float(eff_bs) / max(s_per_upd, 1e-6), 2),
                "eta_min": round(eta_min, 1),
                "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }), flush=True)
            running_loss, grad_norm_sum, n_log = 0.0, 0.0, 0

        if len(val_all_idx) > 0 and (step % args.eval_every == 0 or step == args.steps):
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
