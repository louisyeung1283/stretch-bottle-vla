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

from stage3_vla_common import (
    VLA_CAMERA_MAP,
    VLA_CHUNK_SIZE,
    VLA_INSTRUCTION,
    FastVisualChunkDataset,
    build_stage3_smolvla,
    compute_safe_stats,
    discover_episodes,
)
from train_stage1 import EMA, save_checkpoint


def prepare_stage3_batch(batch: dict) -> dict:
    out = {
        "task": [VLA_INSTRUCTION] * len(batch["observation.state"]),
        "observation.state": batch["observation.state"],
        "action": batch["action"],
        "actions_id_pad": batch["action_is_pad"],
    }
    for tgt in VLA_CAMERA_MAP.values():
        out[tgt] = batch[tgt]
    return out


class WarmupEMA:

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.step = 0
        self.names: list[str] = []
        self.params: list[torch.nn.Parameter] = []
        self.shadow_list: list[torch.Tensor] = []
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                s = param.detach().float().clone()
                self.names.append(name)
                self.params.append(param)
                self.shadow_list.append(s)
                self.shadow[name] = s

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.step += 1
        d = min(self.decay, float(1 + self.step) / float(10 + self.step))
        if self.shadow_list:
            torch._foreach_mul_(self.shadow_list, d)
            src = [p.detach() if p.dtype == torch.float32 else p.detach().float() for p in self.params]
            torch._foreach_add_(self.shadow_list, src, alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(param.dtype))
        return backup

    @staticmethod
    @torch.no_grad()
    def restore(model: torch.nn.Module, backup: dict[str, torch.Tensor]):
        for name, param in model.named_parameters():
            if name in backup:
                param.data.copy_(backup[name])


def weighted_flow_loss(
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
    step_w = torch.ones((1, chunk_len, 1), device=actions.device, dtype=torch.float32)
    if near_steps > 0 and near_weight != 1.0:
        step_w[:, :min(near_steps, chunk_len), :] = float(near_weight)

    total_loss = 0.0
    for k in range(k_samples):
        noise = fixed_noise[k] if fixed_noise is not None else m.sample_noise(actions.shape, actions.device)
        t = fixed_time[k] if fixed_time is not None else m.sample_time(bsize, actions.device)
        x_t = t[:, None, None] * noise + (1.0 - t[:, None, None]) * actions
        u_t = noise - actions

        suffix_embs, suffix_pad_masks, suffix_att_masks = m.embed_suffix(x_t, t)
        suffix_len = suffix_pad_masks.shape[1]
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        suffix_pos = torch.sum(prefix_pad_masks, dim=-1)[:, None] + torch.cumsum(suffix_pad_masks, dim=-1) - 1

        (_, suffix_out), _ = m.vlm_with_expert.forward(
            attention_mask=full_att_2d,
            position_ids=suffix_pos,
            past_key_values=past_kv,
            inputs_embeds=[None, suffix_embs],
            use_cache=True,
            fill_kv_cache=False,
        )
        v_t = m.action_out_proj(suffix_out[:, -chunk_len:].to(torch.float32))
        losses = F.mse_loss(u_t.to(torch.float32), v_t, reduction="none")
        base_dim_w = torch.full((bsize, 1, losses.shape[-1]), 0.1, device=actions.device, dtype=torch.float32)
        base_dim_w[:, :, :6] = 1.0
        dim_w = base_dim_w.clone()
        if is_contact is not None and (contact_lift_weight != 1.0 or contact_grip_weight != 1.0):
            cmask = is_contact.to(device=actions.device, dtype=torch.bool)
            if cmask.any():
                dim_w[cmask, :, 3] = float(contact_lift_weight)
                dim_w[cmask, :, 5] = float(contact_grip_weight)
        w = step_w * dim_w
        denom_w = step_w * base_dim_w
        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(-1).to(torch.float32)
            w = w * valid
            denom_w = denom_w * valid
        step_loss = (losses * w).sum() / denom_w.sum().clamp_min(1.0)
        total_loss = total_loss + step_loss
    return total_loss / k_samples


@torch.no_grad()
def evaluate_stage3(policy, eval_ds, pre, post, sets, batch_size, seed=1234):
    policy.eval()
    out = {}
    for name, idxs in sets.items():
        if not len(idxs):
            continue
        rng = torch.Generator(device="cuda").manual_seed(seed)
        losses, maes = [], []
        for s in range(0, len(idxs), batch_size):
            sub = [eval_ds[int(i)] for i in idxs[s:s + batch_size]]
            raw = default_collate(sub)
            gt_act = raw["action"][:, :10, :].numpy()
            pad_m = raw["action_is_pad"]
            batch = pre(prepare_stage3_batch(raw))
            bsize = len(sub)
            noise = torch.randn(
                (1, bsize, policy.config.chunk_size, policy.config.max_action_dim),
                generator=rng, device="cuda", dtype=torch.float32,
            )
            t = torch.rand((1, bsize), generator=rng, device="cuda", dtype=torch.float32) * 0.999 + 0.001
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = weighted_flow_loss(policy, batch, k_samples=1, near_steps=15, near_weight=1.0, fixed_noise=noise, fixed_time=t, pad_mask=pad_m)
                z0 = torch.zeros((bsize, policy.config.chunk_size, policy.config.max_action_dim), device="cuda", dtype=torch.float32)
                pred = post(policy.predict_action_chunk(batch, noise=z0)).float().cpu().numpy()[:, :10, :6]
            losses.append(float(loss.item()) * bsize)
            maes.append(float(np.abs(pred - gt_act).mean()) * bsize)
        out[name] = round(sum(losses) / len(idxs), 6)
        out[f"{name}_mae10"] = round(sum(maes) / len(idxs), 5)
    policy.train()
    return out


def make_sampling_weights(ds: FastVisualChunkDataset, train_mask: np.ndarray, round_weights: list[float] | None, contact_frac: float = 0.5):
    w = np.zeros(len(ds), dtype=np.float64)
    n_src = int(ds.src_ids_arr.max()) + 1 if len(ds) else 1
    if round_weights and len(round_weights) == n_src:
        rw = np.asarray(round_weights, dtype=np.float64)
        rw = rw / rw.sum()
    else:
        rw = np.ones(n_src, dtype=np.float64) / n_src

    for s_idx in range(n_src):
        m_s = train_mask & (ds.src_ids_arr == s_idx)
        if not m_s.any():
            continue
        if s_idx == 0:
            shelves = sorted(set(ds.shelves_arr[m_s].tolist()))
            sh_w = rw[s_idx] / max(len(shelves), 1)
            for sh in shelves:
                m_sh = m_s & (ds.shelves_arr == sh)
                if not m_sh.any():
                    continue
                m_c = m_sh & ds.contact_arr
                m_a = m_sh & (~ds.contact_arr)
                if m_c.any() and m_a.any():
                    w[m_c] += sh_w * contact_frac / m_c.sum()
                    w[m_a] += sh_w * (1.0 - contact_frac) / m_a.sum()
                else:
                    w[m_sh] += sh_w / m_sh.sum()
        else:
            w[m_s] += rw[s_idx] / m_s.sum()
    return w / w.sum()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dirs", type=Path, nargs="+", required=True, help="One or more collected visual episode dirs")
    p.add_argument("--round-weights", type=str, default=None, help="Comma-separated weights per data-dir (e.g. 0.5,0.5)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-model", type=Path, required=True)
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--stage1-vlm-ckpt", type=Path, default=None, help="Stage 1 pretrained_model dir to copy fridge-adapted VLM")
    p.add_argument("--resume-stage3", type=Path, default=None, help="Resume Stage 3 pretrained_model dir for DAgger rounds")
    p.add_argument("--unfreeze-vlm-layers", type=int, default=0, help="0=expert only, 4=top-4 VLM+connector, -1=full VLM+connector")
    p.add_argument("--unfreeze-vision", action="store_true", help="Also unfreeze SigLIP vision encoder (for >=24 GB GPUs)")
    p.add_argument("--vision-lr-scale", type=float, default=0.1, help="LR multiplier for SigLIP vision encoder relative to --lr")
    p.add_argument("--color-jitter", type=float, default=0.15, help="ColorJitter strength (use 0.05 for full-unfrozen runs)")
    p.add_argument("--split-seed", type=int, default=0, help="IMMUTABLE seed for train/val episode split (never change across DAgger rounds)")
    p.add_argument("--use-sdpa", action="store_true", help="Replace eager fp32 attention with PyTorch fused SDPA (exact, faster)")
    p.add_argument("--hf-repo", type=str, default=None, help="Optional private HF model repo (user/repo) to auto-upload EMA checkpoints + logs from pod")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--vlm-lr-scale", type=float, default=0.2)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--ema", type=float, default=0.995)
    p.add_argument("--contact-frac", type=float, default=0.55)
    p.add_argument("--near-weight", type=float, default=2.0)
    p.add_argument("--contact-lift-weight", type=float, default=1.0, help="Extra dim weight on lift (dim 3) for contact frames")
    p.add_argument("--contact-grip-weight", type=float, default=1.0, help="Extra dim weight on grip (dim 5) for contact frames")
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--val-frames", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1250)
    p.add_argument("--workers", type=int, default=4)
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

    episodes = discover_episodes(args.data_dirs)
    if not episodes:
        raise RuntimeError(f"No accepted visual episodes found in {args.data_dirs}")

    split_rng = np.random.default_rng(args.split_seed)
    train_rng = np.random.default_rng(args.seed)
    by_shelf = {}
    for idx, (src_idx, _, meta) in enumerate(episodes):
        if src_idx == 0:
            sh = meta.get("case", {}).get("shelf", "all")
            by_shelf.setdefault(sh, []).append(idx)
    val_ep_idx = set()
    for sh, idxs in sorted(by_shelf.items()):
        idxs = list(idxs)
        split_rng.shuffle(idxs)
        n_v = max(1, int(round(len(idxs) * args.val_fraction))) if len(idxs) >= 4 else 0
        val_ep_idx.update(idxs[:n_v])
    train_ep_idx = set(range(len(episodes))) - val_ep_idx
    val_ep_ids = [episodes[i][1].name for i in sorted(val_ep_idx)]
    (out / "val_ep_ids.json").write_text(json.dumps({"split_seed": args.split_seed, "val_ep_ids": val_ep_ids}, indent=2) + "\n")

    train_ds = FastVisualChunkDataset(episodes, chunk_size=VLA_CHUNK_SIZE, augment=True, color_jitter=args.color_jitter)
    eval_ds = FastVisualChunkDataset(episodes, chunk_size=VLA_CHUNK_SIZE, augment=False)
    is_val = np.isin(train_ds.ep_ids_arr, list(val_ep_idx))
    train_mask = ~is_val

    dataset_stats = None if args.resume_stage3 is not None else compute_safe_stats(episodes, train_ep_idx)
    policy, pre, post, cfg, loaded_info = build_stage3_smolvla(
        args.base_model.resolve(),
        args.processor.resolve(),
        dataset_stats,
        stage1_vlm_ckpt=args.stage1_vlm_ckpt,
        resume_stage3_ckpt=args.resume_stage3,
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
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_m, enable_gqa=(q.shape[1] != k.shape[1]))
            return out.transpose(1, 2).reshape(batch_size, -1, q.shape[1] * head_dim)
        policy.model.vlm_with_expert.eager_attention_forward = _sdpa_attention_forward
        loaded_info["attention"] = "pytorch_fused_sdpa"

    vision_params, vlm_params, expert_params = [], [], []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if "vision_model" in name:
            vision_params.append(param)
        elif "vlm_with_expert.vlm" in name:
            vlm_params.append(param)
        else:
            expert_params.append(param)

    param_groups = [{"params": expert_params, "lr": args.lr, "base_lr": args.lr}]
    if vlm_params:
        param_groups.append({"params": vlm_params, "lr": args.lr * args.vlm_lr_scale, "base_lr": args.lr * args.vlm_lr_scale})
    if vision_params:
        param_groups.append({"params": vision_params, "lr": args.lr * args.vision_lr_scale, "base_lr": args.lr * args.vision_lr_scale})
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4, fused=True)
    ema = WarmupEMA(policy, decay=args.ema) if args.ema > 0 else None

    rw = [float(x) for x in args.round_weights.split(",")] if args.round_weights else None
    weights = make_sampling_weights(train_ds, train_mask, rw, contact_frac=args.contact_frac)

    val_all_idx = np.flatnonzero(is_val)
    val_contact_idx = np.flatnonzero(is_val & train_ds.contact_arr)
    train_all_idx = np.flatnonzero(train_mask)
    eval_sets = {
        "val_all": sorted(split_rng.choice(val_all_idx, min(args.val_frames, len(val_all_idx)), replace=False).tolist()) if len(val_all_idx) else [],
        "val_contact": sorted(split_rng.choice(val_contact_idx, min(args.val_frames, len(val_contact_idx)), replace=False).tolist()) if len(val_contact_idx) else [],
        "train_sample": sorted(split_rng.choice(train_all_idx, min(args.val_frames, len(train_all_idx)), replace=False).tolist()),
    }

    report = dict(
        status="running",
        stage="stage3_rl_to_vla_distill",
        args={k: (str(v) if isinstance(v, Path) else ([str(x) for x in v] if isinstance(v, list) else v)) for k, v in vars(args).items()},
        instruction=VLA_INSTRUCTION,
        camera_map=VLA_CAMERA_MAP,
        state_dim=9,
        action_dim=6,
        loaded_info=loaded_info,
        val_ep_ids=val_ep_ids,
        trainable_params=sum(p.numel() for p in policy.parameters() if p.requires_grad),
        vision_params=sum(p.numel() for p in vision_params),
        vlm_params=sum(p.numel() for p in vlm_params),
        expert_params=sum(p.numel() for p in expert_params),
        total_episodes=len(episodes),
        train_episodes=len(train_ep_idx),
        val_episodes=len(val_ep_idx),
        train_frames=int(train_mask.sum()),
        contact_frames_train=int((train_mask & train_ds.contact_arr).sum()),
        effective_batch=args.batch_size * args.grad_accum,
        k_samples=args.k_samples,
        gpu_name=torch.cuda.get_device_name(),
        runtime={k: version(k) for k in ("lerobot", "torch", "transformers")},
        validation=[],
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("trainable_params", "vision_params", "vlm_params", "expert_params", "train_episodes", "val_episodes", "train_frames", "effective_batch", "loaded_info")}), flush=True)

    total_micro = args.steps * args.grad_accum
    sample_idx = train_rng.choice(len(train_ds), size=total_micro * args.batch_size, replace=True, p=weights)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sample_idx.tolist(),
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
    )
    it = iter(loader)

    def set_lr(step):
        if step < args.warmup:
            mult = float(step + 1) / float(max(1, args.warmup))
        else:
            prog = (step - args.warmup) / float(max(1, args.steps - args.warmup))
            cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            mult = (args.min_lr / args.lr) + (1.0 - args.min_lr / args.lr) * cos
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult
        return opt.param_groups[0]["lr"]

    val0 = evaluate_stage3(policy, eval_ds, pre, post, eval_sets, args.batch_size)
    report["validation"].append({"step": 0, **val0})
    print(json.dumps({"validation": {"step": 0, **val0}}), flush=True)

    hf_api = None
    if args.hf_repo:
        from huggingface_hub import HfApi
        hf_api = HfApi()
        hf_api.create_repo(repo_id=args.hf_repo, repo_type="model", private=True, exist_ok=True)
        print(json.dumps({"hf_repo_ready": args.hf_repo, "private": True}), flush=True)

    def _hf_push_checkpoint(ck_dir: Path, step_num: int):
        if hf_api is None:
            return
        for attempt in range(1, 4):
            try:
                hf_api.upload_folder(
                    repo_id=args.hf_repo,
                    repo_type="model",
                    folder_path=str(ck_dir),
                    path_in_repo=f"checkpoints/{ck_dir.name}",
                    commit_message=f"Auto-upload {ck_dir.name} (step {step_num})",
                )
                for fname in ("report.json", "val_ep_ids.json", "train.log"):
                    fp = out / fname
                    if fp.exists():
                        hf_api.upload_file(
                            repo_id=args.hf_repo,
                            repo_type="model",
                            path_or_fileobj=str(fp),
                            path_in_repo=fname,
                            commit_message=f"Update {fname} at step {step_num}",
                        )
                print(json.dumps({"hf_uploaded": ck_dir.name, "repo": args.hf_repo, "step": step_num}), flush=True)
                return
            except Exception as exc:
                print(json.dumps({"hf_upload_retry": attempt, "error": str(exc)}), flush=True)
                time.sleep(5 * attempt)
        print(json.dumps({"hf_upload_failed": ck_dir.name, "step": step_num}), flush=True)

    t_start = time.time()
    recent_losses = []
    for step in range(1, args.steps + 1):
        lr = set_lr(step - 1)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            raw = next(it)
            is_c = raw.get("is_contact")
            pad_m = raw.get("action_is_pad")
            batch = pre(prepare_stage3_batch(raw))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = weighted_flow_loss(
                    policy,
                    batch,
                    k_samples=args.k_samples,
                    near_steps=15,
                    near_weight=args.near_weight,
                    pad_mask=pad_m,
                    is_contact=is_c,
                    contact_lift_weight=args.contact_lift_weight,
                    contact_grip_weight=args.contact_grip_weight,
                ) / args.grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()
            step_loss += float(loss.item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], max_norm=5.0
        ).item())
        opt.step()
        if ema is not None:
            ema.update(policy)
        recent_losses.append(step_loss)

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.time() - t_start
            spu = elapsed / step
            print(json.dumps({
                "step": step,
                "lr": round(lr, 8),
                "loss": round(float(np.mean(recent_losses[-50:])), 5),
                "grad_norm": round(grad_norm, 3),
                "s_per_upd": round(spu, 3),
                "eta_min": round((args.steps - step) * spu / 60.0, 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            }), flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vals = evaluate_stage3(policy, eval_ds, pre, post, eval_sets, args.batch_size)
            rec = {"step": step, **vals}
            if ema is not None:
                bak = ema.apply_to(policy)
                vals_ema = evaluate_stage3(policy, eval_ds, pre, post, eval_sets, args.batch_size)
                ema.restore(policy, bak)
                rec["ema"] = vals_ema
            report["validation"].append(rec)
            print(json.dumps({"validation": rec}), flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ck = save_checkpoint(out, policy, pre, post, report, step)
            ck_ema = None
            if ema is not None:
                bak = ema.apply_to(policy)
                ck_ema = save_checkpoint(out, policy, pre, post, report, step, tag="ema")
                ema.restore(policy, bak)
                report["checkpoint_ema"] = str(ck_ema / "pretrained_model")
            report["checkpoint"] = str(ck / "pretrained_model")
            (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            _hf_push_checkpoint(ck_ema if ck_ema is not None else ck, step)

    report["status"] = "completed"
    report["wall_minutes"] = round((time.time() - t_start) / 60.0, 2)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if hf_api is not None:
        for fname in ("report.json", "val_ep_ids.json", "train.log"):
            fp = out / fname
            if fp.exists():
                try:
                    hf_api.upload_file(
                        repo_id=args.hf_repo,
                        repo_type="model",
                        path_or_fileobj=str(fp),
                        path_in_repo=fname,
                        commit_message=f"Final {fname} (completed)",
                    )
                except Exception as exc:
                    print(json.dumps({"hf_final_upload_warn": fname, "error": str(exc)}), flush=True)
    print(json.dumps({"status": "completed", "wall_minutes": report["wall_minutes"], "checkpoint_ema": report.get("checkpoint_ema")}), flush=True)


if __name__ == "__main__":
    main()
