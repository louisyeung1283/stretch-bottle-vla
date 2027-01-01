#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as th
import torch.nn as nn
from torch.nn import functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage2_gate0_bc_ppo import (
    CleanNormFeaturesExtractor,
    compute_obs_stats,
    evaluate_policy_detailed,
    load_or_build_demo_cache,
)
from stage2_rl_env import CURRICULUM_CONFIGS, GAMMA, REWARD_VERSION, StretchRetrievalRLEnv
from train_stage2a_rl import (
    LayerNormSACPolicy,
    SymmetricDemoReplayBuffer,
    build_eval_cases,
    make_env_fn,
)


class RLPDBCSAC(SAC):

    def __init__(self, *args, lambda_bc: float = 2.0, q_filter: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_bc = float(lambda_bc)
        self.q_filter = bool(q_filter)
        self.last_bc_loss = 0.0
        self.last_q_filter_frac = 0.0

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        bc_losses, qf_fracs = [], []

        has_demos = (
            isinstance(self.replay_buffer, SymmetricDemoReplayBuffer)
            and self.replay_buffer.n_demo > 0
            and self.replay_buffer.demo_ratio > 0.0
        )
        n_d = max(1, int(round(batch_size * self.replay_buffer.demo_ratio))) if has_demos else 0
        n_o = batch_size - n_d

        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(float(critic_loss.item()))

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
            self.critic.optimizer.step()

            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            q_norm = min_qf_pi.abs().mean().detach().clamp_min(1.0)
            sac_actor_loss = (ent_coef * log_prob - min_qf_pi).mean() / q_norm

            bc_loss_val = th.tensor(0.0, device=self.device)
            if has_demos and self.lambda_bc > 0.0 and n_d > 0:
                obs_d = replay_data.observations[n_o:]
                act_d = replay_data.actions[n_o:]
                mean_actions, _, _ = self.actor.get_action_dist_params(obs_d)
                mu_d = th.tanh(mean_actions)
                if self.q_filter:
                    with th.no_grad():
                        q_demo = th.min(th.cat(self.critic(obs_d, act_d), dim=1), dim=1, keepdim=True)[0]
                        q_pi_d = min_qf_pi[n_o:].detach()
                        q_mask = (q_demo > q_pi_d).float()
                    bc_loss_val = (q_mask * (mu_d - act_d).pow(2)).mean()
                    qf_fracs.append(float(q_mask.mean().item()))
                else:
                    bc_loss_val = F.mse_loss(mu_d, act_d)
                    qf_fracs.append(1.0)
                bc_losses.append(float(bc_loss_val.item()))

            actor_loss = sac_actor_loss + self.lambda_bc * bc_loss_val
            actor_losses.append(float(actor_loss.item()))

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor.optimizer.step()

            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
            polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        if bc_losses:
            self.last_bc_loss = float(np.mean(bc_losses))
        if qf_fracs:
            self.last_q_filter_frac = float(np.mean(qf_fracs))


class RLPDEvalCallback(BaseCallback):
    def __init__(self, eval_env, eval_cases, eval_every: int, out_dir: Path, t0: float):
        super().__init__()
        self.eval_env = eval_env
        self.eval_cases = eval_cases
        self.eval_every = int(eval_every)
        self.out_dir = out_dir
        self.t0 = t0
        self.last_eval = 0
        self.best_key = (-1.0, -1.0, -1e9)
        self.history = []

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.eval_every:
            self.last_eval = self.num_timesteps
            res, _ = evaluate_policy_detailed(self.model, self.eval_env, self.eval_cases)
            elapsed = time.time() - self.t0
            ent = float(th.exp(self.model.log_ent_coef.detach()).item()) if self.model.log_ent_coef is not None else 0.0
            row = dict(
                timesteps=int(self.num_timesteps),
                fps=round(max(1, int(self.num_timesteps)) / max(elapsed, 1e-3), 1),
                elapsed_min=round(elapsed / 60.0, 2),
                ent_coef=round(ent, 4),
                bc_loss=round(float(getattr(self.model, "last_bc_loss", 0.0)), 5),
                q_filter_frac=round(float(getattr(self.model, "last_q_filter_frac", 0.0)), 3),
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
    p.add_argument("--total-steps", type=int, default=150_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--gradient-steps", type=int, default=8)
    p.add_argument("--demo-ratio", type=float, default=0.5)
    p.add_argument("--lambda-bc", type=float, default=2.0)
    p.add_argument("--no-q-filter", action="store_true")
    p.add_argument("--target-entropy", type=float, default=-3.0)
    p.add_argument("--n-critics", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--std-floor", type=float, default=0.05)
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

    obs_mean, obs_std, obs_mask = compute_obs_stats(data["obs"], std_floor=args.std_floor, mask_echo=True)

    env_fns = [
        make_env_fn(
            args.project_root, args.models_dir, args.region,
            args.curriculum, "standard", args.max_seconds, args.settle_seconds, args.seed + i * 1000,
        )
        for i in range(args.n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns, start_method="spawn") if args.n_envs > 1 else DummyVecEnv(env_fns)

    model = RLPDBCSAC(
        LayerNormSACPolicy,
        vec_env,
        learning_rate=args.lr,
        buffer_size=500_000,
        learning_starts=1000,
        batch_size=256,
        tau=0.005,
        gamma=GAMMA,
        train_freq=1,
        gradient_steps=args.gradient_steps,
        ent_coef="auto",
        target_entropy=args.target_entropy,
        lambda_bc=args.lambda_bc,
        q_filter=not args.no_q_filter,
        replay_buffer_class=SymmetricDemoReplayBuffer,
        replay_buffer_kwargs=dict(demo_ratio=args.demo_ratio),
        policy_kwargs=dict(
            net_arch=[256, 256],
            activation_fn=nn.SiLU,
            n_critics=args.n_critics,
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
    trans = list(zip(data["obs"], data["act"], data["rew"].tolist(), data["nobs"], data["done"].tolist()))
    model.replay_buffer.load_demos(trans)

    eval_cases = build_eval_cases(args.region, args.curriculum, args.eval_episodes, seed0=90000)
    init_sum, _ = evaluate_policy_detailed(model, eval_env, eval_cases)
    init_row = dict(timesteps=0, fps=0.0, elapsed_min=0.0, **init_sum)
    with (out / "metrics.jsonl").open("w") as f:
        f.write(json.dumps(init_row) + "\n")
    print(json.dumps(init_row), flush=True)

    t0 = time.time()
    cb = RLPDEvalCallback(eval_env, eval_cases, args.eval_every, out, t0)
    model.learn(total_timesteps=args.total_steps, callback=cb, progress_bar=False, reset_num_timesteps=True)
    model.save(str(out / "final_model"))

    final_cases = build_eval_cases(args.region, args.curriculum, args.final_eval_episodes, seed0=90000)
    custom_objs = dict(policy_class=LayerNormSACPolicy, features_extractor_class=CleanNormFeaturesExtractor)
    best_p = out / "best_model.zip"
    best_m = RLPDBCSAC.load(str(out / "best_model"), device=args.device, custom_objects=custom_objs) if best_p.exists() else model
    best20, best_eps = evaluate_policy_detailed(best_m, eval_env, final_cases)
    last20, last_eps = evaluate_policy_detailed(model, eval_env, final_cases)
    (out / "final_eval_episodes.json").write_text(json.dumps(dict(best=best_eps, last=last_eps), indent=2) + "\n")

    summary = dict(
        reward_version=REWARD_VERSION,
        gamma=GAMMA,
        curriculum=args.curriculum,
        lambda_bc=args.lambda_bc,
        q_filter=not args.no_q_filter,
        n_critics=args.n_critics,
        target_entropy=args.target_entropy,
        gradient_steps=args.gradient_steps,
        demo_cache=cache_stats,
        history=cb.history,
        final_20_best=best20,
        final_20_last=last20,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"trackB_final_20": dict(best=best20, last=last20)}), flush=True)
    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
