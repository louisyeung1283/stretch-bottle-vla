#!/usr/bin/env python3
import argparse
import copy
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

PICKUP_STAGES = (
    "pickup/stow", "pickup/base_align", "pickup/wrist_align", "pickup/pregrasp",
    "pickup/approach", "pickup/close", "pickup/lift_probe", "pickup/lift", "pickup/extract",
)


def stratified_split(episodes, val_fraction=0.15, seed=0):
    rng = np.random.default_rng(seed)
    by_group = {}
    for ep in episodes:
        g = ep["case"].get("shelf", ep["case"].get("group", "all"))
        by_group.setdefault(g, []).append(ep["case"]["id"])
    val_ids = set()
    for g, ids in sorted(by_group.items()):
        ids = list(ids)
        rng.shuffle(ids)
        n_val = max(1, int(round(len(ids) * val_fraction))) if len(ids) > 1 else 0
        val_ids.update(ids[:n_val])
    return val_ids


def load_phases(raw_dir: Path, episodes):
    phases = []
    for ep in episodes:
        cid = ep["case"]["id"]
        with np.load(raw_dir / cid / "trajectory.npz", allow_pickle=False) as z:
            ph = z["phase"].astype(str)
        if len(ph) != ep["frames"]:
            raise ValueError(f"Phase length mismatch for {cid}: {len(ph)} vs {ep['frames']}")
        phases.append(ph)
    return np.concatenate(phases)


def compute_stats(hf_dataset, train_mask, action_keys=("observation.state", "action")):
    idx = np.flatnonzero(train_mask)
    stats = {}
    for key in action_keys:
        vals = np.asarray(hf_dataset[key], dtype=np.float64)[idx]
        mean = vals.mean(axis=0)
        std = vals.std(axis=0)
        std_safe = np.where(std < 1e-6, 1.0, std)
        stats[key] = {
            "mean": mean.tolist(),
            "std": std_safe.tolist(),
            "min": vals.min(axis=0).tolist(),
            "max": vals.max(axis=0).tolist(),
        }
    return stats


def make_balanced_weights(ep_indices, phases, train_mask, pickup_fraction=0.5):
    w = np.zeros(len(ep_indices), dtype=np.float64)
    train_idx = np.flatnonzero(train_mask)
    w[train_idx] += (1.0 - pickup_fraction) / len(train_idx)

    buckets = {}
    for i in train_idx:
        ph = phases[i]
        if ph in PICKUP_STAGES:
            buckets.setdefault((int(ep_indices[i]), ph), []).append(i)
    if buckets:
        per_bucket = pickup_fraction / len(buckets)
        for idxs in buckets.values():
            w[idxs] += per_bucket / len(idxs)
    else:
        w[train_idx] += pickup_fraction / len(train_idx)
    return w / w.sum()


def prepare_batch_dict(batch, rename, instruction):
    out = {
        "task": [instruction] * len(batch["observation.state"]),
        "observation.state": batch["observation.state"],
        "action": batch["action"],
    }
    if "action_is_pad" in batch:
        out["actions_id_pad"] = batch["action_is_pad"]
    for src, tgt in rename.items():
        out[tgt] = batch[src]
    return out


def flow_loss(policy, batch, k_samples=4, fixed_noise=None, fixed_time=None):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    m = policy.model
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch["observation.language.tokens"]
    lang_masks = batch["observation.language.attention_mask"]
    actions = policy.prepare_action(batch)
    pad_mask = batch.get("actions_id_pad")

    if k_samples == 1:
        losses = m.forward(images, img_masks, lang_tokens, lang_masks, state, actions,
                           noise=fixed_noise, time=fixed_time)
        if pad_mask is not None:
            keep = (~pad_mask).unsqueeze(-1).to(losses.dtype)
            return (losses * keep).sum() / keep.sum().clamp_min(1.0) / losses.shape[-1]
        return losses.mean()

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
        v_t = m.action_out_proj(suffix_out[:, -m.config.chunk_size:].to(torch.float32))
        losses = F.mse_loss(u_t, v_t, reduction="none")
        if pad_mask is not None:
            keep = (~pad_mask).unsqueeze(-1).to(losses.dtype)
            step_loss = (losses * keep).sum() / keep.sum().clamp_min(1.0) / losses.shape[-1]
        else:
            step_loss = losses.mean()
        total_loss = total_loss + step_loss
    return total_loss / k_samples


@torch.no_grad()
def evaluate_sets(policy, eval_ds, pre, sets, rename, instruction, batch_size, seed=1234):
    policy.eval()
    out = {}
    for name, idxs in sets.items():
        if not len(idxs):
            continue
        rng = torch.Generator(device="cuda").manual_seed(seed)
        losses = []
        for s in range(0, len(idxs), batch_size):
            sub = [eval_ds[int(i)] for i in idxs[s:s + batch_size]]
            raw = default_collate(sub)
            batch = pre(prepare_batch_dict(raw, rename, instruction))
            bsize = len(sub)
            noise = torch.randn((bsize, policy.config.chunk_size, policy.config.max_action_dim),
                                generator=rng, device="cuda", dtype=torch.float32)
            t = torch.rand((bsize,), generator=rng, device="cuda", dtype=torch.float32) * 0.999 + 0.001
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = flow_loss(policy, batch, k_samples=1, fixed_noise=noise, fixed_time=t)
            losses.append(float(loss.item()) * bsize)
        out[name] = round(sum(losses) / len(idxs), 6)
    policy.train()
    return out


class EMA:
    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.shadow = {k: p.detach().float().clone() for k, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def apply_to(self, model):
        backup = {}
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in self.shadow:
                    backup[k] = p.detach().clone()
                    p.copy_(self.shadow[k].to(dtype=p.dtype, device=p.device))
        return backup

    @staticmethod
    def restore(model, backup):
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in backup:
                    p.copy_(backup[k])


def save_checkpoint(out_dir: Path, policy, pre, post, report_base, step, tag=""):
    ck = out_dir / "checkpoints" / (f"step_{step:06d}" + (f"_{tag}" if tag else ""))
    pm = ck / "pretrained_model"
    pm.mkdir(parents=True, exist_ok=False)
    policy.save_pretrained(pm)
    pre.save_pretrained(pm)
    post.save_pretrained(pm)
    rep = dict(report_base, checkpoint_step=step, ema=bool(tag == "ema"))
    (ck / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    return ck


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True, help="Path to mobile_bc_teaching_v1")
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-model", type=Path, default=None, help="Path to smolvla_base/base")
    p.add_argument("--processor", type=Path, default=None, help="Path to smolvla_base/processor")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--k-samples", type=int, default=4, help="Multi-sample flow matching draws per VLM pass")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--vlm-lr-scale", type=float, default=0.3, help="LR multiplier for unfrozen VLM parameters")
    p.add_argument("--min-lr", type=float, default=2.5e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--freeze-vlm", action="store_true", help="Freeze VLM backbone (default: unfrozen, Ilia setup)")
    p.add_argument("--unfreeze-vision", action="store_true", help="Also unfreeze SigLIP vision encoder")
    p.add_argument("--ema", type=float, default=0.995, help="EMA decay (0 disables)")
    p.add_argument("--allow-affine", action="store_true", help="Enable spatial affine aug (default: off)")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--val-frames", type=int, default=512)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    demos = args.project_root.resolve() / "full_task_demos_v1"
    sys.path.insert(0, str(demos))
    from contract import WRIST_CAMERAS, camera_map
    from counter30 import COMMAND

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.transforms import ImageTransforms, ImageTransformsConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bfloat16 is required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    base_model = (args.base_model or demos / "checkpoints/smolvla_base/base").resolve()
    processor = (args.processor or demos / "checkpoints/smolvla_base/processor").resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    episodes = json.loads((args.dataset_root / "provenance/episodes.json").read_text())
    val_ids = stratified_split(episodes, val_fraction=0.15, seed=args.seed)
    phases = load_phases(args.raw.resolve(), episodes)

    tf_cfg = ImageTransformsConfig(enable=True)
    if not args.allow_affine and "affine" in tf_cfg.tfs:
        tf_cfg.tfs["affine"].weight = 0.0
    transforms = ImageTransforms(tf_cfg)

    delta_ts = {"action": [i / 20.0 for i in range(50)]}
    train_ds = LeRobotDataset("local/stretch-wide", root=args.dataset_root, delta_timestamps=delta_ts,
                              image_transforms=transforms, video_backend="pyav")
    eval_ds = LeRobotDataset("local/stretch-wide", root=args.dataset_root, delta_timestamps=delta_ts,
                             video_backend="pyav")

    ep_indices = np.asarray(train_ds.hf_dataset["episode_index"])
    val_ep_idx = {i for i, ep in enumerate(episodes) if ep["case"]["id"] in val_ids}
    is_val = np.isin(ep_indices, list(val_ep_idx))
    train_mask = ~is_val

    stats = compute_stats(train_ds.hf_dataset, train_mask)
    rename = camera_map(WRIST_CAMERAS)

    cfg = PreTrainedConfig.from_pretrained(base_model, local_files_only=True)
    cfg.vlm_model_name = str(processor)
    cfg.load_vlm_weights = False
    cfg.device = "cpu"
    cfg.freeze_vision_encoder = not args.unfreeze_vision
    cfg.train_expert_only = args.freeze_vlm
    cfg.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(26,)),
        **{tgt: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320)) for tgt in rename.values()},
    }
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(9,))}

    policy = SmolVLAPolicy.from_pretrained(base_model, config=cfg, local_files_only=True)
    if args.freeze_vlm and not args.unfreeze_vision:
        policy.model.vlm_with_expert.vlm.to(torch.bfloat16)
    policy.to("cuda").train()
    cfg.device = "cuda"

    dataset_stats = {
        "observation.state": {k: np.asarray(v, np.float32) for k, v in stats["observation.state"].items()},
        "action": {k: np.asarray(v, np.float32) for k, v in stats["action"].items()},
    }
    pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=dataset_stats)

    vlm_params, expert_params = [], []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if "vlm_with_expert.vlm" in name:
            vlm_params.append(param)
        else:
            expert_params.append(param)

    param_groups = [{"params": expert_params, "lr": args.lr, "base_lr": args.lr}]
    if vlm_params:
        param_groups.append({"params": vlm_params, "lr": args.lr * args.vlm_lr_scale, "base_lr": args.lr * args.vlm_lr_scale})
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-10)
    ema = EMA(policy, decay=args.ema) if args.ema > 0 else None

    weights = make_balanced_weights(ep_indices, phases, train_mask, pickup_fraction=0.5)
    rng = np.random.default_rng(args.seed + 99)
    val_all_idx = np.flatnonzero(is_val)
    val_pickup_idx = np.flatnonzero(is_val & np.isin(phases, PICKUP_STAGES))
    train_all_idx = np.flatnonzero(train_mask)
    eval_sets = {
        "val_all": sorted(rng.choice(val_all_idx, min(args.val_frames, len(val_all_idx)), replace=False).tolist()) if len(val_all_idx) else [],
        "val_pickup": sorted(rng.choice(val_pickup_idx, min(args.val_frames, len(val_pickup_idx)), replace=False).tolist()) if len(val_pickup_idx) else [],
        "train_sample": sorted(rng.choice(train_all_idx, min(args.val_frames, len(train_all_idx)), replace=False).tolist()),
    }

    total_p = sum(p.numel() for p in policy.parameters())
    train_p = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    report = dict(
        status="running",
        instruction=COMMAND,
        camera_map=rename,
        settings={k: str(v) for k, v in vars(args).items()},
        trainable_params=train_p,
        total_params=total_p,
        vlm_params=sum(p.numel() for p in vlm_params),
        expert_params=sum(p.numel() for p in expert_params),
        train_episodes=len(episodes) - len(val_ep_idx),
        validation_episodes=sorted(val_ids),
        train_frames=int(train_mask.sum()),
        k_samples=args.k_samples,
        effective_batch=args.batch_size * args.grad_accum,
        effective_flow_samples_per_update=args.batch_size * args.grad_accum * args.k_samples,
        gpu_name=torch.cuda.get_device_name(),
        runtime={k: version(k) for k in ("lerobot", "torch", "transformers")},
        validation=[],
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("trainable_params", "total_params", "vlm_params", "expert_params",
                                             "train_episodes", "train_frames", "effective_batch", "k_samples")}), flush=True)

    total_micro = args.steps * args.grad_accum
    sample_idx = rng.choice(len(train_ds), size=total_micro * args.batch_size, replace=True, p=weights)
    loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sample_idx.tolist(),
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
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

    val0 = evaluate_sets(policy, eval_ds, pre, eval_sets, rename, COMMAND, args.batch_size)
    report["validation"].append({"step": 0, **val0})
    print(json.dumps({"validation": {"step": 0, **val0}}), flush=True)

    t_start = time.time()
    recent_losses = []
    vlm_grad_seen = False

    for step in range(1, args.steps + 1):
        lr = set_lr(step - 1)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            raw = next(it)
            batch = pre(prepare_batch_dict(raw, rename, COMMAND))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = flow_loss(policy, batch, k_samples=args.k_samples) / args.grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()
            step_loss += float(loss.item())

        if vlm_params and not vlm_grad_seen:
            vlm_grad_seen = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in vlm_params)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], max_norm=10.0
        ).item())
        opt.step()
        if ema is not None:
            ema.update(policy)
        recent_losses.append(step_loss)

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.time() - t_start
            spu = elapsed / step
            print(json.dumps({
                "step": step, "lr": round(lr, 8), "loss": round(float(np.mean(recent_losses[-50:])), 5),
                "grad_norm": round(grad_norm, 3), "s_per_upd": round(spu, 3),
                "eta_min": round((args.steps - step) * spu / 60.0, 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                "vlm_grad": vlm_grad_seen,
            }), flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vals = evaluate_sets(policy, eval_ds, pre, eval_sets, rename, COMMAND, args.batch_size)
            rec = {"step": step, **vals}
            if ema is not None:
                bak = ema.apply_to(policy)
                vals_ema = evaluate_sets(policy, eval_ds, pre, eval_sets, rename, COMMAND, args.batch_size)
                ema.restore(policy, bak)
                rec["ema"] = vals_ema
            report["validation"].append(rec)
            print(json.dumps({"validation": rec}), flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ck = save_checkpoint(out, policy, pre, post, report, step)
            if ema is not None:
                bak = ema.apply_to(policy)
                ck_ema = save_checkpoint(out, policy, pre, post, report, step, tag="ema")
                ema.restore(policy, bak)
            else:
                ck_ema = None
            report["checkpoint"] = str(ck / "pretrained_model")
            if ck_ema is not None:
                report["checkpoint_ema"] = str(ck_ema / "pretrained_model")
            (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    report["status"] = "completed"
    report["vlm_grad_verified"] = vlm_grad_seen
    report["wall_minutes"] = round((time.time() - t_start) / 60.0, 2)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "completed", "wall_minutes": report["wall_minutes"], "vlm_grad": vlm_grad_seen}), flush=True)


if __name__ == "__main__":
    main()
