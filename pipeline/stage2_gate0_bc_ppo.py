#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import explained_variance, get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage2_rl_env import (
    CURRICULUM_CONFIGS,
    GAMMA,
    OBS_DIM,
    REWARD_VERSION,
    StretchRetrievalRLEnv,
    replay_demos_parallel,
)
from train_stage2a_rl import build_eval_cases, make_env_fn

PER_AXIS_INIT_STD = np.array([0.012, 0.012, 0.005, 0.020, 0.020, 0.006], dtype=np.float32)

ACTION_ECHO_INDICES = (4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17)
FIXTURE_FORCE_IDX = 35


class CleanNormFeaturesExtractor(BaseFeaturesExtractor):

    def __init__(
        self,
        observation_space: gym.Space,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        mask: list[float] | None = None,
        clamp_val: float = 5.0,
    ):
        dim = int(np.prod(observation_space.shape))
        super().__init__(observation_space, features_dim=dim)
        m = np.zeros(dim, dtype=np.float32) if mean is None else np.asarray(mean, dtype=np.float32)
        s = np.ones(dim, dtype=np.float32) if std is None else np.asarray(std, dtype=np.float32)
        k = np.ones(dim, dtype=np.float32) if mask is None else np.asarray(mask, dtype=np.float32)
        self.register_buffer("obs_mean", th.as_tensor(m, dtype=th.float32))
        self.register_buffer("obs_std", th.as_tensor(s, dtype=th.float32))
        self.register_buffer("obs_mask", th.as_tensor(k, dtype=th.float32))
        self.clamp_val = float(clamp_val)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        xn = ((observations - self.obs_mean) / self.obs_std) * self.obs_mask
        return th.clamp(xn, -self.clamp_val, self.clamp_val)


class LayerNormMlpExtractor(nn.Module):

    def __init__(self, feature_dim: int, pi_arch: list[int], vf_arch: list[int], activation_fn=nn.SiLU):
        super().__init__()
        self.policy_net, self.latent_dim_pi = self._build(feature_dim, pi_arch, activation_fn)
        self.value_net, self.latent_dim_vf = self._build(feature_dim, vf_arch, activation_fn)

    @staticmethod
    def _build(in_dim: int, arch: list[int], act_fn):
        layers: list[nn.Module] = []
        last = in_dim
        for h in arch:
            layers.append(nn.Linear(last, h))
            layers.append(nn.LayerNorm(h))
            layers.append(act_fn())
            last = h
        return nn.Sequential(*layers), last

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        return self.policy_net(features), self.value_net(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class LayerNormActorCriticPolicy(ActorCriticPolicy):
    def _build_mlp_extractor(self) -> None:
        arch = self.net_arch
        if isinstance(arch, dict):
            pi_arch = list(arch.get("pi", [256, 256]))
            vf_arch = list(arch.get("vf", [256, 256]))
        elif isinstance(arch, list) and arch and isinstance(arch[0], dict):
            pi_arch = list(arch[0].get("pi", [256, 256]))
            vf_arch = list(arch[0].get("vf", [256, 256]))
        else:
            pi_arch = list(arch) if isinstance(arch, (list, tuple)) else [256, 256]
            vf_arch = list(pi_arch)
        self.mlp_extractor = LayerNormMlpExtractor(
            self.features_dim, pi_arch, vf_arch, activation_fn=self.activation_fn
        )


def compute_obs_stats(obs_arr: np.ndarray, std_floor: float = 0.05, mask_echo: bool = True):
    mean = obs_arr.mean(axis=0).astype(np.float32)
    raw_std = obs_arr.std(axis=0).astype(np.float32)
    std = np.where(raw_std < 0.01, 1.0, np.maximum(raw_std, std_floor)).astype(np.float32)
    mask = np.ones(obs_arr.shape[1], dtype=np.float32)
    if mask_echo:
        for i in ACTION_ECHO_INDICES:
            mask[i] = 0.0
    return mean, std, mask


def evaluate_policy_detailed(model, eval_env: StretchRetrievalRLEnv, cases: list[dict]) -> tuple[dict, list[dict]]:
    eps = []
    for c in cases:
        obs, _ = eval_env.reset(
            seed=c["seed"],
            options=dict(
                shelf=c["shelf"],
                diameter_mm=c["diameter_mm"],
                bottle_xy=c["bottle_xy"],
                settle_seconds=2.0,
                init_mode="standard",
            ),
        )
        done = False
        info = {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = eval_env.step(act)
            done = term or trunc
        info["id"] = c["id"]
        eps.append(info)
    n = len(eps)
    summary = dict(
        episodes=n,
        grasp=sum(e["grasp"] for e in eps),
        retrieved=sum(e["is_success"] for e in eps),
        dropped=sum(e["dropped"] for e in eps),
        grasp_rate=round(sum(e["grasp"] for e in eps) / max(n, 1), 3),
        success_rate=round(sum(e["is_success"] for e in eps) / max(n, 1), 3),
        median_peak_force_N=round(float(np.median([e["peak_force_N"] for e in eps])), 2) if n else 0.0,
        over8_count=sum(e["force_over8_s"] > 0.0 for e in eps),
        mean_return=round(float(np.mean([e["return_total"] for e in eps])), 2) if n else 0.0,
        mean_steps=round(float(np.mean([e["steps"] for e in eps])), 1) if n else 0.0,
    )
    return summary, eps


def load_or_build_demo_cache(
    project_root: Path,
    models_dir: Path,
    region_path: Path,
    curriculum: str,
    demos_raw: Path,
    cache_path: Path,
    max_demos: int,
    max_seconds: float = 50.0,
    n_workers: int = 8,
):
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            ver = str(z["reward_version"].item()) if "reward_version" in z.files else ""
            if ver == REWARD_VERSION and "ep_id" in z.files and "rtg" in z.files:
                return (
                    dict(
                        obs=z["obs"],
                        act=z["act"],
                        rew=z["rew"],
                        nobs=z["nobs"],
                        done=z["done"],
                        ep_id=z["ep_id"],
                        rtg=z["rtg"],
                    ),
                    dict(cached=str(cache_path), reward_version=ver, transitions=len(z["obs"]), episodes=int(z["ep_id"].max()) + 1),
                )

    t0 = time.time()
    trans, stats = replay_demos_parallel(
        project_root, models_dir, region_path, curriculum, demos_raw,
        max_demos=max_demos, max_seconds=max_seconds, n_workers=n_workers,
    )
    stats["replay_wall_s"] = round(time.time() - t0, 1)
    if not trans:
        raise RuntimeError(f"No verified demos matched curriculum={curriculum} in {demos_raw}")

    obs = np.stack([t[0] for t in trans], axis=0).astype(np.float32)
    act = np.stack([t[1] for t in trans], axis=0).astype(np.float32)
    rew = np.array([t[2] for t in trans], dtype=np.float32)
    nobs = np.stack([t[3] for t in trans], axis=0).astype(np.float32)
    done = np.array([t[4] for t in trans], dtype=np.bool_)

    ep_id = np.zeros(len(trans), dtype=np.int32)
    rtg = np.zeros(len(trans), dtype=np.float32)
    cur_ep = 0
    ep_starts = [0]
    for i in range(len(trans)):
        ep_id[i] = cur_ep
        if done[i]:
            cur_ep += 1
            if i + 1 < len(trans):
                ep_starts.append(i + 1)
    ep_ends = [ep_starts[k + 1] for k in range(len(ep_starts) - 1)] + [len(trans)]
    for s, e in zip(ep_starts, ep_ends):
        g = 0.0
        for i in range(e - 1, s - 1, -1):
            g = float(rew[i]) + GAMMA * g
            rtg[i] = g

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        reward_version=np.array(REWARD_VERSION),
        obs=obs, act=act, rew=rew, nobs=nobs, done=done, ep_id=ep_id, rtg=rtg,
    )
    stats["reward_version"] = REWARD_VERSION
    stats["episodes"] = len(ep_starts)
    return dict(obs=obs, act=act, rew=rew, nobs=nobs, done=done, ep_id=ep_id, rtg=rtg), stats


def train_bc_and_vf(
    model: PPO,
    data: dict[str, np.ndarray],
    obs_std: np.ndarray,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_episodes: int = 8,
    rel_obs_noise: float = 0.02,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    th.manual_seed(seed)
    ep_ids = np.unique(data["ep_id"])
    rng.shuffle(ep_ids)
    n_val = min(val_episodes, max(1, len(ep_ids) // 10)) if len(ep_ids) >= 5 else 0
    val_eps = set(ep_ids[:n_val].tolist())
    val_mask = np.isin(data["ep_id"], list(val_eps))
    tr_mask = ~val_mask

    tr_obs = th.as_tensor(data["obs"][tr_mask], dtype=th.float32, device=model.device)
    tr_act = th.as_tensor(data["act"][tr_mask], dtype=th.float32, device=model.device)
    tr_rtg = th.as_tensor(data["rtg"][tr_mask], dtype=th.float32, device=model.device).unsqueeze(1)
    va_obs = th.as_tensor(data["obs"][val_mask], dtype=th.float32, device=model.device) if n_val else tr_obs[:256]
    va_act = th.as_tensor(data["act"][val_mask], dtype=th.float32, device=model.device) if n_val else tr_act[:256]
    va_rtg = th.as_tensor(data["rtg"][val_mask], dtype=th.float32, device=model.device).unsqueeze(1) if n_val else tr_rtg[:256]
    std_t = th.as_tensor(obs_std, dtype=th.float32, device=model.device)

    pol = model.policy
    pi_params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    vf_params = list(pol.mlp_extractor.value_net.parameters()) + list(pol.value_net.parameters())
    opt_pi = th.optim.AdamW(pi_params, lr=lr, weight_decay=1e-4)
    opt_vf = th.optim.AdamW(vf_params, lr=lr, weight_decay=1e-4)
    sched_pi = th.optim.lr_scheduler.CosineAnnealingLR(opt_pi, T_max=epochs, eta_min=lr * 0.05)
    sched_vf = th.optim.lr_scheduler.CosineAnnealingLR(opt_vf, T_max=epochs, eta_min=lr * 0.05)

    n = len(tr_obs)
    best_val_mae = 1e9
    best_pi_state = None
    best_vf_loss = 1e9
    best_vf_state = None

    pol.train()
    for _ in range(1, epochs + 1):
        perm = th.randperm(n, device=model.device)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            ob = tr_obs[idx]
            if rel_obs_noise > 0:
                ob = ob + th.randn_like(ob) * (std_t * rel_obs_noise)
            ac = tr_act[idx]
            rt = tr_rtg[idx]

            feat = pol.extract_features(ob)
            lat_pi, lat_vf = pol.mlp_extractor(feat)
            pred_act = pol.action_net(lat_pi)
            pred_val = pol.value_net(lat_vf)

            loss_pi = F.mse_loss(pred_act, ac) + 0.25 * F.smooth_l1_loss(pred_act, ac, beta=0.05)
            opt_pi.zero_grad()
            loss_pi.backward()
            nn.utils.clip_grad_norm_(pi_params, 1.0)
            opt_pi.step()

            loss_vf = F.mse_loss(pred_val, rt)
            opt_vf.zero_grad()
            loss_vf.backward()
            nn.utils.clip_grad_norm_(vf_params, 1.0)
            opt_vf.step()

        sched_pi.step()
        sched_vf.step()

        with th.no_grad():
            feat = pol.extract_features(va_obs)
            lat_pi, lat_vf = pol.mlp_extractor(feat)
            v_act = pol.action_net(lat_pi)
            v_val = pol.value_net(lat_vf)
            val_mae = float(th.abs(v_act - va_act).mean().item())
            val_vf_mse = float(F.mse_loss(v_val, va_rtg).item())
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_pi_state = (
                    {k: v.detach().cpu().clone() for k, v in pol.mlp_extractor.policy_net.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in pol.action_net.state_dict().items()},
                )
            if val_vf_mse < best_vf_loss:
                best_vf_loss = val_vf_mse
                best_vf_state = (
                    {k: v.detach().cpu().clone() for k, v in pol.mlp_extractor.value_net.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in pol.value_net.state_dict().items()},
                )

    pol.mlp_extractor.policy_net.load_state_dict(best_pi_state[0])
    pol.action_net.load_state_dict(best_pi_state[1])
    pol.mlp_extractor.value_net.load_state_dict(best_vf_state[0])
    pol.value_net.load_state_dict(best_vf_state[1])

    with th.no_grad():
        pol.mlp_extractor.policy_net[0].weight[:, FIXTURE_FORCE_IDX].zero_()
        pol.mlp_extractor.value_net[0].weight[:, FIXTURE_FORCE_IDX].zero_()
        pol.log_std.copy_(th.as_tensor(np.log(PER_AXIS_INIT_STD), dtype=th.float32, device=model.device))

    with th.no_grad():
        feat = pol.extract_features(va_obs)
        lat_pi, lat_vf = pol.mlp_extractor(feat)
        v_act = pol.action_net(lat_pi).cpu().numpy()
        v_val = pol.value_net(lat_vf).cpu().numpy().ravel()
        per_dim_mae = np.round(np.abs(v_act - va_act.cpu().numpy()).mean(axis=0), 4).tolist()
        ev = float(explained_variance(v_val, va_rtg.cpu().numpy().ravel()))

    return dict(
        train_episodes=int(len(ep_ids) - n_val),
        val_episodes=int(n_val),
        train_frames=int(tr_mask.sum()),
        val_mae=round(best_val_mae, 5),
        per_dim_mae=per_dim_mae,
        offline_vf_ev=round(ev, 4),
    )


def warmup_online_critic(model: PPO, total_steps: int):
    if total_steps <= 0:
        return dict(steps=0, online_vf_ev=None)
    pol = model.policy
    frozen = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters()) + [pol.log_std]
    for p in frozen:
        p.requires_grad_(False)
    old_ent = model.ent_coef
    old_clip = model.clip_range
    model.ent_coef = 0.0
    model.clip_range = lambda _: 0.01
    t0 = time.time()
    model.learn(total_timesteps=total_steps, reset_num_timesteps=True, progress_bar=False)
    ev = float(explained_variance(model.rollout_buffer.values.flatten(), model.rollout_buffer.returns.flatten()))
    for p in frozen:
        p.requires_grad_(True)
    model.ent_coef = old_ent
    model.clip_range = old_clip
    res = dict(steps=int(total_steps), elapsed_min=round((time.time() - t0) / 60.0, 2), online_vf_ev=round(ev, 4))
    print(json.dumps({"vf_warmup_done": res}), flush=True)
    return res


class PPOEvalCallback(BaseCallback):
    def __init__(self, eval_env, eval_cases, eval_every: int, out_dir: Path, t0: float, start_steps: int = 0):
        super().__init__()
        self.eval_env = eval_env
        self.eval_cases = eval_cases
        self.eval_every = int(eval_every)
        self.out_dir = out_dir
        self.t0 = t0
        self.start_steps = int(start_steps)
        self.last_eval = int(start_steps)
        self.last_vf_ev: float | None = None
        self.best_key = (-1.0, -1.0, -1e9)
        self.history = []

    def _on_rollout_end(self) -> None:
        ev_raw = float(explained_variance(self.model.rollout_buffer.values.flatten(), self.model.rollout_buffer.returns.flatten()))
        if np.isfinite(ev_raw):
            self.last_vf_ev = round(ev_raw, 3)

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.eval_every:
            self.last_eval = self.num_timesteps
            res, _ = evaluate_policy_detailed(self.model, self.eval_env, self.eval_cases)
            elapsed = time.time() - self.t0
            done_s = max(1, int(self.num_timesteps) - self.start_steps)
            stds = np.round(th.exp(self.model.policy.log_std).detach().cpu().numpy(), 4).tolist()
            row = dict(
                timesteps=int(self.num_timesteps),
                fps=round(done_s / max(elapsed, 1e-3), 1),
                elapsed_min=round(elapsed / 60.0, 2),
                vf_ev=self.last_vf_ev,
                policy_std=stds,
                **res,
            )
            self.history.append(row)
            with (self.out_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            key = (res["success_rate"], -res["over8_count"] / max(res["episodes"], 1), res["mean_return"])
            if key > self.best_key:
                self.best_key = key
                self.model.save(str(self.out_dir / "best_model"))
        return True


def custom_ppo_objects(extra: dict | None = None) -> dict:
    d = dict(
        policy_class=LayerNormActorCriticPolicy,
        features_extractor_class=CleanNormFeaturesExtractor,
    )
    if extra:
        d.update(extra)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curriculum", choices=tuple(CURRICULUM_CONFIGS.keys()), default="multi_diameter")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--demos-raw", type=Path, required=True)
    p.add_argument("--demo-cache", type=Path, required=True)
    p.add_argument("--max-demos", type=int, default=200)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bc-epochs", type=int, default=120)
    p.add_argument("--bc-lr", type=float, default=1e-3)
    p.add_argument("--bc-noise", type=float, default=0.02)
    p.add_argument("--std-floor", type=float, default=0.05)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--bc-load", type=Path, default=None, help="Optional pre-trained Gate 0 bc_model.zip to skip BC")
    p.add_argument("--run-ppo", action="store_true", help="Proceed to Track A BC->PPO fine-tuning after Gate 0 BC")
    p.add_argument("--vf-warmup-steps", type=int, default=32768)
    p.add_argument("--ppo-steps", type=int, default=250_000)
    p.add_argument("--ppo-lr", type=float, default=3e-5)
    p.add_argument("--clip-range", type=float, default=0.10)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--target-kl", type=float, default=0.015)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--final-eval-episodes", type=int, default=20)
    p.add_argument("--max-seconds", type=float, default=50.0)
    p.add_argument("--settle-seconds", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    th.set_num_threads(2)

    eval_env = StretchRetrievalRLEnv(
        args.project_root, args.models_dir, args.region,
        curriculum=args.curriculum, init_mode="standard",
        max_seconds=args.max_seconds, settle_seconds=2.0, seed=args.seed + 77777,
    )
    data, cache_stats = load_or_build_demo_cache(
        args.project_root, args.models_dir, args.region, args.curriculum,
        args.demos_raw.resolve(), args.demo_cache.resolve(), args.max_demos,
        max_seconds=args.max_seconds, n_workers=args.n_envs,
    )
    print(json.dumps({"demo_cache": cache_stats}), flush=True)

    env_fns = [
        make_env_fn(
            args.project_root, args.models_dir, args.region,
            args.curriculum, "standard", args.max_seconds, args.settle_seconds, args.seed + i * 1000,
        )
        for i in range(args.n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns, start_method="spawn") if args.n_envs > 1 else DummyVecEnv(env_fns)

    n_steps = max(256, 4096 // max(args.n_envs, 1))
    obs_mean, obs_std, obs_mask = compute_obs_stats(data["obs"], std_floor=args.std_floor, mask_echo=True)

    if args.bc_load:
        model = PPO.load(
            str(args.bc_load.resolve()),
            env=vec_env,
            device=args.device,
            custom_objects=custom_ppo_objects(
                dict(
                    learning_rate=args.ppo_lr,
                    clip_range=args.clip_range,
                    ent_coef=args.ent_coef,
                    n_steps=n_steps,
                    gamma=GAMMA,
                    target_kl=args.target_kl,
                )
            ),
        )
        model.learning_rate = args.ppo_lr
        model.lr_schedule = get_schedule_fn(args.ppo_lr)
        model.ent_coef = args.ent_coef
        model.clip_range = get_schedule_fn(args.clip_range)
        model.target_kl = args.target_kl
        with th.no_grad():
            model.policy.log_std.copy_(th.as_tensor(np.log(PER_AXIS_INIT_STD), dtype=th.float32, device=model.device))
        bc_stats = dict(loaded_from=str(args.bc_load.resolve()))
        model.save(str(out / "bc_model"))
    else:
        model = PPO(
            LayerNormActorCriticPolicy,
            vec_env,
            learning_rate=args.ppo_lr,
            n_steps=n_steps,
            batch_size=256,
            n_epochs=8,
            gamma=GAMMA,
            gae_lambda=0.95,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            target_kl=args.target_kl,
            policy_kwargs=dict(
                net_arch=dict(pi=[args.hidden, args.hidden], vf=[args.hidden, args.hidden]),
                activation_fn=nn.SiLU,
                features_extractor_class=CleanNormFeaturesExtractor,
                features_extractor_kwargs=dict(
                    mean=obs_mean.tolist(),
                    std=obs_std.tolist(),
                    mask=obs_mask.tolist(),
                    clamp_val=5.0,
                ),
            ),
            seed=args.seed,
            device=args.device,
            verbose=0,
        )
        t_bc = time.time()
        bc_stats = train_bc_and_vf(
            model, data, obs_std=obs_std,
            epochs=args.bc_epochs, lr=args.bc_lr, rel_obs_noise=args.bc_noise, seed=args.seed,
        )
        bc_stats["wall_s"] = round(time.time() - t_bc, 1)
        model.save(str(out / "bc_model"))
    print(json.dumps({"gate0_bc_train": bc_stats}), flush=True)

    eval_cases = build_eval_cases(args.region, args.curriculum, args.eval_episodes, seed0=90000)
    bc_eval_sum, bc_eval_eps = evaluate_policy_detailed(model, eval_env, eval_cases)
    bc_eval = dict(timesteps=0, phase="gate0_bc", **bc_eval_sum)
    with (out / "metrics.jsonl").open("w") as f:
        f.write(json.dumps(bc_eval) + "\n")
    (out / "gate0_bc_episodes.json").write_text(json.dumps(bc_eval_eps, indent=2) + "\n")
    print(json.dumps({"gate0_bc_eval": bc_eval}), flush=True)

    summary = dict(
        reward_version=REWARD_VERSION,
        gamma=GAMMA,
        curriculum=args.curriculum,
        demo_cache=cache_stats,
        bc_train=bc_stats,
        bc_eval=bc_eval,
    )

    if args.run_ppo:
        vf_stats = warmup_online_critic(model, args.vf_warmup_steps)
        t0 = time.time()
        start_s = int(model.num_timesteps)
        cb = PPOEvalCallback(eval_env, eval_cases, args.eval_every, out, t0, start_steps=start_s)
        cb.best_key = (bc_eval["success_rate"], -bc_eval["over8_count"] / max(bc_eval["episodes"], 1), bc_eval["mean_return"])
        model.save(str(out / "best_model"))
        model.learn(total_timesteps=args.ppo_steps, callback=cb, progress_bar=False, reset_num_timesteps=False)
        model.save(str(out / "final_model"))

        final_cases = build_eval_cases(args.region, args.curriculum, args.final_eval_episodes, seed0=90000)
        best_m = PPO.load(str(out / "best_model"), device=args.device, custom_objects=custom_ppo_objects())
        bc_m = PPO.load(str(out / "bc_model"), device=args.device, custom_objects=custom_ppo_objects())
        bc_final20, bc_final_eps = evaluate_policy_detailed(bc_m, eval_env, final_cases)
        ppo_best20, ppo_best_eps = evaluate_policy_detailed(best_m, eval_env, final_cases)
        ppo_last20, ppo_last_eps = evaluate_policy_detailed(model, eval_env, final_cases)
        (out / "final_eval_episodes.json").write_text(
            json.dumps(dict(bc=bc_final_eps, ppo_best=ppo_best_eps, ppo_last=ppo_last_eps), indent=2) + "\n"
        )
        summary.update(
            vf_warmup=vf_stats,
            ppo_history=cb.history,
            final_20_bc=bc_final20,
            final_20_ppo_best=ppo_best20,
            final_20_ppo_last=ppo_last20,
        )
        print(json.dumps({"final_20_comparison": dict(bc=bc_final20, ppo_best=ppo_best20, ppo_last=ppo_last20)}), flush=True)

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
