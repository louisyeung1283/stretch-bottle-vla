#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from m1_train_vla import (
    RAMCachedStage4Dataset,
    batched_weighted_flow_loss,
    effective_cgroup_cpus,
)
from stage3_train_vla import WarmupEMA
from stage4_train_vla import (
    _upload_hf_checkpoint,
    apply_masked_state_noise,
    cosine_lr,
    prepare_stage4_batch,
)
from stage4_vla_common import (
    VLA4_ACT_DIM,
    VLA4_CAMERA_MAP,
    VLA4_CAMERAS,
    VLA4_CHUNK_SIZE,
    VLA4_STATE_DIM,
    build_stage4_smolvla,
    compute_safe_stats_stage4,
    discover_stage4_episodes,
)
from train_stage1 import save_checkpoint

S2_SKILL_PROMPTS = {
    "place_counter": {
        "train": [
            "Carry the blue bottle safely and place it upright on the yellow counter marker.",
            "Put the blue bottle upright on the counter.",
            "Deliver the held blue bottle gently to the counter.",
            "Move the bottle to the table and stand it upright on the yellow marker.",
            "Transport the blue bottle to the counter and release it cleanly.",
            "Bring the held bottle over to the counter and set it down.",
            "Place the blue bottle gently on the yellow table marker and step back.",
        ],
        "eval": [
            "Transfer the held bottle safely onto the counter marker.",
            "Set the blue bottle upright on the table and withdraw.",
            "Carry the bottle to the counter and put it down gently.",
        ],
    },
    "open_fridge": {
        "train": [
            "Open the fridge door.",
            "Pull the refrigerator door open.",
            "Grasp the handle and swing open the fridge door.",
            "Open the refrigerator and park in front of the shelves.",
            "Swing the fridge door wide open.",
            "Pull open the glass fridge door cleanly.",
            "Open up the fridge door so the shelves are accessible.",
        ],
        "eval": [
            "Pull the fridge door open and get ready at the front.",
            "Open the closed refrigerator door.",
            "Swing the fridge door open completely.",
        ],
    },
    "close_fridge": {
        "train": [
            "Close the fridge door.",
            "Shut the refrigerator door.",
            "Push the open fridge door closed.",
            "Swing the fridge door shut.",
            "Close up the refrigerator door cleanly.",
            "Push the fridge door all the way closed.",
            "Shut the open door of the fridge.",
        ],
        "eval": [
            "Close the open refrigerator door completely.",
            "Push the fridge door shut and step back.",
            "Shut the fridge door.",
        ],
    },
}

SKILL_BUCKET_SPECS = {
    "place_counter": {
        "names": {0: "carry_turn", 1: "drive_lift", 2: "align_lower", 3: "release_withdraw"},
        "shares": {0: 0.25, 1: 0.20, 2: 0.30, 3: 0.25},
        "goals": ("place_counter",),
    },
    "fridge_door": {
        "names": {0: "open_approach_grasp", 1: "open_pull_park", 2: "close_stage", 3: "close_push_park"},
        "shares": {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25},
        "goals": ("open_fridge", "close_fridge"),
    },
}


class S2SkillDataset(RAMCachedStage4Dataset):

    def __init__(self, *args, prompt_map: dict, **kwargs):
        self._prompt_map = prompt_map
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, t = self.index[idx]
        arr = self.ep_arrays[ep_idx]
        n = len(arr["state"])
        end = min(n, t + self.chunk_size)
        act_slice = arr["action"][t:end]
        pad_len = self.chunk_size - len(act_slice)
        if pad_len > 0:
            pad_act = np.repeat(act_slice[-1:], pad_len, axis=0)
            chunk = np.concatenate([act_slice, pad_act], axis=0)
            is_pad = np.zeros(self.chunk_size, dtype=np.bool_)
            is_pad[len(act_slice):] = True
        else:
            chunk = act_slice
            is_pad = np.zeros(self.chunk_size, dtype=np.bool_)

        gid = arr["goal_id"]
        if self.augment:
            pool = self._prompt_map[gid]["train"]
            prompt = pool[int(torch.randint(0, len(pool), (1,)).item())]
        else:
            pool = self._prompt_map[gid]["eval"]
            prompt = pool[(self.eval_paraphrase_idx + ep_idx) % len(pool)]

        item = {
            "task": prompt,
            "goal_id": gid,
            "observation.state": torch.from_numpy(arr["state"][t].copy()),
            "action": torch.from_numpy(chunk.copy()),
            "action_is_pad": torch.from_numpy(is_pad),
            "is_contact": torch.tensor(bool(arr["contact"][t]), dtype=torch.bool),
            "phase_bucket": torch.tensor(int(arr["phase_bucket"][t]), dtype=torch.long),
        }
        for cam in VLA4_CAMERAS:
            tgt = VLA4_CAMERA_MAP[f"observation.images.{cam}"]
            item[tgt] = self._read_cam_tensor(arr["dir"], cam, arr[f"off_{cam}"], t)
        return item


def discover_s2_episodes(data_dir: Path, allowed_goals: tuple[str, ...]) -> list[tuple[int, Path, dict]]:
    eps = []
    for meta_p in sorted(data_dir.glob("*/meta.json")):
        meta = json.loads(meta_p.read_text())
        if not meta.get("accepted"):
            continue
        gid = str(meta.get("goal_id", ""))
        if gid not in allowed_goals:
            raise ValueError(f"Unexpected goal_id={gid!r} in {meta_p} (allowed={allowed_goals})")
        ep = meta_p.parent
        if (ep / "traj.npz").exists() and all((ep / f"cam_{c}.bin").exists() for c in VLA4_CAMERAS):
            eps.append((0, ep, meta))
    return eps


def split_stratified_episodes(
    episodes: list[tuple[int, Path, dict]], val_fraction: float, seed: int
) -> tuple[list[tuple[int, Path, dict]], list[tuple[int, Path, dict]]]:
    groups: dict[tuple[str, str], list[tuple[int, Path, dict]]] = {}
    for item in episodes:
        _, ep, meta = item
        gid = str(meta.get("goal_id", "place_counter"))
        sh = str(meta.get("case", {}).get("shelf", "middle"))
        groups.setdefault((gid, sh), []).append(item)

    rng = np.random.default_rng(seed)
    tr, va = [], []
    for k in sorted(groups.keys()):
        arr = sorted(groups[k], key=lambda x: x[1].name)
        perm = rng.permutation(len(arr))
        n_val = max(1, int(round(len(arr) * val_fraction))) if (val_fraction > 0 and len(arr) >= 2) else 0
        if n_val >= len(arr):
            n_val = len(arr) - 1
        val_set = set(perm[:n_val].tolist())
        for idx, item in enumerate(arr):
            (va if idx in val_set else tr).append(item)
    return sorted(tr, key=lambda x: x[1].name), sorted(va, key=lambda x: x[1].name)


def build_s2_frame_weights(
    ds: S2SkillDataset, skill_mode: str, shares_override: dict[int, float] | None = None
) -> tuple[np.ndarray, dict]:
    spec = SKILL_BUCKET_SPECS[skill_mode]
    shares = dict(shares_override) if shares_override is not None else dict(spec["shares"])
    bkt_names = spec["names"]

    n = len(ds)
    cell_indices: dict[tuple[int, str], list[int]] = {}
    bkt_counts = Counter()
    for gi in range(n):
        b = int(ds.bucket_arr[gi])
        sh = str(ds.shelves_arr[gi])
        cell_indices.setdefault((b, sh), []).append(gi)
        bkt_counts[b] += 1

    weights = np.zeros(n, dtype=np.float64)
    for b, b_share in shares.items():
        active_shelves = [sh for sh in ("lower", "middle", "upper") if (b, sh) in cell_indices]
        assert active_shelves, f"Bucket {b} ({bkt_names[b]}) has 0 frames in training split!"
        per_sh = b_share / len(active_shelves)
        for sh in active_shelves:
            idxs = cell_indices[(b, sh)]
            weights[idxs] = per_sh / len(idxs)

    assert weights.sum() > 0 and np.isfinite(weights).all()
    weights /= weights.sum()

    rng = np.random.default_rng(12345)
    draws = rng.choice(n, size=20000, replace=True, p=weights)
    emp_bkt = Counter(int(ds.bucket_arr[i]) for i in draws)
    emp_shares = {bkt_names[b]: round(emp_bkt[b] / 20000.0, 4) for b in shares}
    for b, target in shares.items():
        got = emp_bkt[b] / 20000.0
        assert abs(got - target) < 0.03, f"Bucket {bkt_names[b]} drift: got={got:.4f} target={target:.4f}"

    audit = {
        "total_frames": n,
        "raw_bucket_frames": {bkt_names[b]: int(bkt_counts[b]) for b in shares},
        "target_shares": {bkt_names[b]: target for b, target in shares.items()},
        "empirical_shares_20k": emp_shares,
    }
    return weights, audit


@torch.no_grad()
def evaluate_s2_val(policy, preprocessor, postprocessor, val_ds: S2SkillDataset, skill_mode: str, device: str,
                    n_frames: int = 256, batch_size: int = 8, seed: int = 42) -> dict:
    if len(val_ds) == 0:
        return {}
    policy.eval()
    rng = np.random.default_rng(seed)
    n_eval = min(n_frames, len(val_ds))
    idxs = rng.choice(len(val_ds), size=n_eval, replace=False)

    bkt_names = SKILL_BUCKET_SPECS[skill_mode]["names"]
    losses = []
    bkt_maes: dict[int, list[float]] = {b: [] for b in bkt_names}
    all_maes = []

    for s in range(0, len(idxs), batch_size):
        chunk_idx = idxs[s:s + batch_size]
        items = [val_ds[int(i)] for i in chunk_idx]
        raw_b = default_collate(items)
        batch = preprocessor(prepare_stage4_batch(raw_b))
        gt_phys = raw_b["action"][:, :10, :VLA4_ACT_DIM].float()
        pad_full = raw_b["action_is_pad"].bool()
        pad_10 = pad_full[:, :10]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss = batched_weighted_flow_loss(
                policy, batch, k_samples=2, near_steps=15, near_weight=2.0, pad_mask=pad_full
            )
            losses.append(float(loss.item()))

            images, img_masks = policy.prepare_images(batch)
            state = policy.prepare_state(batch)
            lang_t = batch["observation.language.tokens"]
            lang_m = batch["observation.language.attention_mask"]
            noise = torch.zeros(
                (len(chunk_idx), policy.model.config.chunk_size, policy.model.config.max_action_dim),
                device=batch["action"].device,
                dtype=torch.float32,
            )
            pred = policy.model.sample_actions(images, img_masks, lang_t, lang_m, state, noise=noise)

        pred_phys = postprocessor(pred[:, :10, :VLA4_ACT_DIM].float().cpu())
        if isinstance(pred_phys, dict):
            pred_phys = pred_phys["action"]
        err = (pred_phys - gt_phys).abs()
        for bi, orig_i in enumerate(chunk_idx):
            valid = ~pad_10[bi]
            if valid.any():
                mae = float(err[bi][valid].mean().item())
                all_maes.append(mae)
                b = int(val_ds.bucket_arr[int(orig_i)])
                if b in bkt_maes:
                    bkt_maes[b].append(mae)

    out = {
        "val_flow_loss": round(float(np.mean(losses)), 5) if losses else None,
        "val_mae10": round(float(np.mean(all_maes)), 5) if all_maes else None,
    }
    for b, name in bkt_names.items():
        if bkt_maes[b]:
            out[f"val_{name}_mae10"] = round(float(np.mean(bkt_maes[b])), 5)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill-mode", choices=("place_counter", "fridge_door"), required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-model", type=Path, required=True)
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--resume-stage4", type=Path, default=None, help="Warm-start 500/500 weights (e.g. M1-R0 step_015000_ema)")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--grad-accum", type=int, default=3)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--vlm-lr-scale", type=float, default=0.30)
    p.add_argument("--vision-lr-scale", type=float, default=0.10)
    p.add_argument("--warmup", type=int, default=400)
    p.add_argument("--ema", type=float, default=0.995)
    p.add_argument("--near-weight", type=float, default=2.0)
    p.add_argument("--contact-lift-weight", type=float, default=1.5)
    p.add_argument("--contact-grip-weight", type=float, default=2.0)
    p.add_argument("--color-jitter", type=float, default=0.05)
    p.add_argument("--state-noise", type=float, default=0.012)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--val-frames", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ram-cache", action="store_true")
    p.add_argument("--unfreeze-vlm-layers", type=int, default=-1)
    p.add_argument("--unfreeze-vision", action="store_true")
    p.add_argument("--use-sdpa", action="store_true")
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--bucket-shares", type=str, default=None, help="Optional comma-separated 4 bucket shares summing to 1.0 (e.g. 0.18,0.42,0.18,0.22)")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    allowed_goals = SKILL_BUCKET_SPECS[args.skill_mode]["goals"]
    ep_dirs = discover_s2_episodes(args.data_dir, allowed_goals)
    assert ep_dirs, f"No accepted rendered episodes found under {args.data_dir}"
    tr_eps, va_eps = split_stratified_episodes(ep_dirs, args.val_fraction, args.split_seed)
    print(f"[{args.skill_mode}] episodes: total={len(ep_dirs)} train={len(tr_eps)} val={len(va_eps)}", flush=True)

    tr_ds = S2SkillDataset(
        tr_eps, chunk_size=VLA4_CHUNK_SIZE, augment=True, color_jitter=args.color_jitter,
        ram_cache=args.ram_cache and not args.audit_only, prompt_map=S2_SKILL_PROMPTS,
    )
    va_ds = S2SkillDataset(
        va_eps, chunk_size=VLA4_CHUNK_SIZE, augment=False, color_jitter=0.0,
        ram_cache=args.ram_cache and not args.audit_only, prompt_map=S2_SKILL_PROMPTS,
    )
    shares_ov = None
    if args.bucket_shares:
        vals = [float(x.strip()) for x in args.bucket_shares.split(",")]
        assert len(vals) == 4 and abs(sum(vals) - 1.0) < 1e-4, f"Invalid --bucket-shares: {vals}"
        shares_ov = {i: vals[i] for i in range(4)}
    weights, audit = build_s2_frame_weights(tr_ds, args.skill_mode, shares_override=shares_ov)
    eff_bs = args.batch_size * args.grad_accum
    epochs_est = round(args.steps * eff_bs / max(len(tr_ds), 1), 2)
    audit.update({
        "skill_mode": args.skill_mode,
        "train_episodes": len(tr_eps),
        "val_episodes": len(va_eps),
        "val_frames": len(va_ds),
        "effective_batch_size": eff_bs,
        "planned_steps": args.steps,
        "planned_epochs": epochs_est,
    })
    print("PRE-FLIGHT AUDIT:", json.dumps(audit, indent=2), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "preflight_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if args.audit_only:
        return

    stats = compute_safe_stats_stage4(tr_eps, list(range(len(tr_eps))))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, preprocessor, postprocessor, _cfg, ws_info = build_stage4_smolvla(
        base_model=args.base_model,
        processor=args.processor,
        dataset_stats=stats,
        unfreeze_vlm_layers=args.unfreeze_vlm_layers,
        unfreeze_vision=args.unfreeze_vision,
        device=device,
    )
    if args.resume_stage4 is not None:
        from safetensors.torch import load_file
        ckpt_file = args.resume_stage4 / "model.safetensors"
        if not ckpt_file.exists():
            ckpt_file = args.resume_stage4 / "pretrained_model" / "model.safetensors"
        sd = load_file(str(ckpt_file), device="cpu")
        cur = policy.state_dict()
        loaded = 0
        for k, v in sd.items():
            if k in cur and cur[k].shape == v.shape:
                cur[k].copy_(v)
                loaded += 1
        ws_info = {"resume_stage4": str(ckpt_file), "loaded_tensors": loaded, "total_tensors": len(cur)}
        print("WARM-START:", json.dumps(ws_info), flush=True)

    if args.use_sdpa and hasattr(policy.model, "vlm_with_expert"):
        vlm = policy.model.vlm_with_expert.get_vlm_model()
        if hasattr(vlm, "config"):
            vlm.config._attn_implementation = "sdpa"

    vis_p, vlm_p, act_p = [], [], []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if "vision_model" in name:
            vis_p.append(param)
        elif "vlm_with_expert.vlm" in name:
            vlm_p.append(param)
        else:
            act_p.append(param)
    param_groups = [
        {"params": act_p, "lr": args.lr, "lr_scale": 1.0, "name": "action"},
    ]
    if vlm_p:
        param_groups.append({"params": vlm_p, "lr": args.lr * args.vlm_lr_scale, "lr_scale": args.vlm_lr_scale, "name": "vlm"})
    if vis_p:
        param_groups.append({"params": vis_p, "lr": args.lr * args.vision_lr_scale, "lr_scale": args.vision_lr_scale, "name": "vision"})

    n_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Trainable params: {n_trainable/1e6:.2f}M (act={sum(p.numel() for p in act_p)/1e6:.2f}M vlm={sum(p.numel() for p in vlm_p)/1e6:.2f}M vis={sum(p.numel() for p in vis_p)/1e6:.2f}M)", flush=True)

    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay)
    ema = WarmupEMA(policy, decay=args.ema)

    c_cpus = effective_cgroup_cpus()
    n_workers = min(args.workers, max(1, c_cpus - 2)) if args.workers > 0 else 0
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=args.steps * eff_bs + eff_bs * 4,
        replacement=True,
    )
    loader = DataLoader(
        tr_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=n_workers, pin_memory=(device == "cuda"),
        persistent_workers=(n_workers > 0), prefetch_factor=(2 if n_workers > 0 else None),
        drop_last=True,
    )
    it = iter(loader)

    history = []
    t_start = time.time()
    t_log = time.time()
    loss_acc = 0.0
    loss_n = 0

    for step in range(1, args.steps + 1):
        policy.train()
        lr_cur = cosine_lr(step, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur * pg["lr_scale"]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            raw_b = next(it)
            batch = preprocessor(prepare_stage4_batch(raw_b))
            if args.state_noise > 0:
                apply_masked_state_noise(batch, raw_b["observation.state"], args.state_noise)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = batched_weighted_flow_loss(
                    policy, batch,
                    k_samples=args.k_samples,
                    near_steps=15,
                    near_weight=args.near_weight,
                    pad_mask=raw_b.get("action_is_pad"),
                    is_contact=raw_b.get("is_contact"),
                    contact_lift_weight=args.contact_lift_weight,
                    contact_grip_weight=args.contact_grip_weight,
                ) / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
        opt.step()
        ema.update(policy)
        loss_acc += step_loss
        loss_n += 1

        if step == 1 or step % 100 == 0 or step == args.steps:
            dt = max(time.time() - t_log, 1e-6)
            sps = (loss_n * eff_bs) / dt
            ep_seen = (step * eff_bs) / max(len(tr_ds), 1)
            mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
            print(
                f"step {step:6d}/{args.steps} | loss={loss_acc/loss_n:.4f} | lr={lr_cur:.2e} | "
                f"gn={grad_norm:.2f} | ep={ep_seen:.2f} | {sps:.1f} samp/s | {mem_gb:.2f} GB | "
                f"t={(time.time()-t_start)/60:.1f}m",
                flush=True,
            )
            loss_acc = 0.0
            loss_n = 0
            t_log = time.time()

        if step % args.eval_every == 0 or step == args.steps:
            backup = ema.apply_to(policy)
            ev = evaluate_s2_val(policy, preprocessor, postprocessor, va_ds, args.skill_mode, device, n_frames=args.val_frames)
            WarmupEMA.restore(policy, backup)
            ev["step"] = step
            ev["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
            history.append(ev)
            print("EVAL_EMA:", json.dumps(ev), flush=True)

        if step % args.save_every == 0 or step == args.steps:
            report = {
                "skill_mode": args.skill_mode,
                "step": step,
                "camera_map": VLA4_CAMERA_MAP,
                "state_dim": VLA4_STATE_DIM,
                "action_dim": VLA4_ACT_DIM,
                "chunk_size": VLA4_CHUNK_SIZE,
                "warm_start": ws_info,
                "audit": audit,
                "history": history,
                "versions": {"torch": torch.__version__, "lerobot": version("lerobot")},
            }
            backup = ema.apply_to(policy)
            ckpt_dir = save_checkpoint(args.output, policy, preprocessor, postprocessor, report, step, tag="ema")
            WarmupEMA.restore(policy, backup)
            report["checkpoint_ema"] = str(ckpt_dir / "pretrained_model")
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            if args.hf_repo:
                _upload_hf_checkpoint(args.hf_repo, ckpt_dir, args.output, step)

    print(f"TRAINING COMPLETE: {args.skill_mode} ({args.steps} steps in {(time.time()-t_start)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
