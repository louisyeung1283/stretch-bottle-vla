#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch as th
import torch.nn as nn
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance, polyak_update
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage2_gate0_bc_ppo import (
    CleanNormFeaturesExtractor,
    LayerNormActorCriticPolicy,
    custom_ppo_objects,
)
from stage2_rl_env import ACT_DIM, CURRICULUM_CONFIGS, GAMMA, OBS_DIM, REWARD_VERSION, StretchRetrievalRLEnv
from train_stage2a_rl import LayerNormSACPolicy, build_eval_cases

DEFAULT_ALPHA = np.array([0.06, 0.06, 0.03, 0.50, 0.50, 0.50], dtype=np.float32)
TARGET_PHYS_STD = np.array([0.010, 0.010, 0.004, 0.020, 0.020, 0.006], dtype=np.float32)
CONTACT_PHYS_STD = np.array([0.015, 0.015, 0.006, 0.060, 0.060, 0.018], dtype=np.float32)
RES_OBS_DIM = OBS_DIM + ACT_DIM


class ResidualRegularizedSAC(SAC):

    def __init__(self, *args, lambda_l2: float = 0.25, actor_lr_scale: float = 0.33, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_l2 = float(lambda_l2)
        self.actor_lr_scale = float(actor_lr_scale)
        self.freeze_actor = False

    def warmup_critic(self, gradient_steps: int, batch_size: int = 256) -> dict:
        t0 = time.time()
        self.freeze_actor = True
        self.train(gradient_steps=gradient_steps, batch_size=batch_size)
        self.freeze_actor = False
        with th.no_grad():
            s = self.replay_buffer.sample(min(512, self.replay_buffer.size()))
            q = th.min(th.cat(self.critic(s.observations, s.actions), dim=1), dim=1)[0]
            q_m = float(q.mean().item())
            q_s = float(q.std().item())
        return dict(steps=int(gradient_steps), q_mean=round(q_m, 2), q_std=round(q_s, 2), wall_s=round(time.time() - t0, 1))

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.critic.optimizer]
        if not self.freeze_actor:
            optimizers.append(self.actor.optimizer)
            if self.ent_coef_optimizer is not None:
                optimizers.append(self.ent_coef_optimizer)
        if hasattr(self, "_logger") and self._logger is not None:
            self._update_learning_rate(optimizers)
        if not self.freeze_actor:
            for pg in self.actor.optimizer.param_groups:
                pg["lr"] = self.lr_schedule(self._current_progress_remaining) * self.actor_lr_scale

        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                if not self.freeze_actor:
                    ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                    self.ent_coef_optimizer.zero_grad()
                    ent_coef_loss.backward()
                    self.ent_coef_optimizer.step()
            else:
                ent_coef = self.ent_coef_tensor

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
            self.critic.optimizer.step()

            if not self.freeze_actor:
                q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
                min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
                q_norm = min_qf_pi.abs().mean().detach().clamp_min(1.0)
                mean_actions, _, _ = self.actor.get_action_dist_params(replay_data.observations)
                mu_sq = th.tanh(mean_actions).pow(2).mean()
                actor_loss = (ent_coef * log_prob - min_qf_pi).mean() / q_norm + self.lambda_l2 * mu_sq
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
                self.actor.optimizer.step()

            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
            polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps


class ResidualStretchEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        project_root: str | Path,
        models_dir: str | Path,
        region_path: str | Path,
        bc_model_path: str | Path,
        curriculum: str = "multi_diameter",
        max_seconds: float = 50.0,
        settle_seconds: float = 0.5,
        alpha: np.ndarray | list[float] = DEFAULT_ALPHA,
        res_l2_cost: float = 0.0,
        contact_gated: bool = False,
        phased_lift_margin: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        th.set_num_threads(1)
        self.base_env = StretchRetrievalRLEnv(
            project_root=project_root,
            models_dir=models_dir,
            region_path=region_path,
            curriculum=curriculum,
            init_mode="standard",
            max_seconds=max_seconds,
            settle_seconds=settle_seconds,
            seed=seed,
            phased_lift_margin=phased_lift_margin,
        )
        self.bc_model = PPO.load(str(Path(bc_model_path).resolve()), device="cpu", custom_objects=custom_ppo_objects())
        self.bc_model.policy.set_training_mode(False)
        for p in self.bc_model.policy.parameters():
            p.requires_grad_(False)

        self.alpha = np.asarray(alpha, dtype=np.float32)
        self.res_l2_cost = float(res_l2_cost)
        self.contact_gated = bool(contact_gated)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(RES_OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self._last_a_bc = np.zeros(ACT_DIM, dtype=np.float32)
        self._last_obs_36 = np.zeros(OBS_DIM, dtype=np.float32)

    @staticmethod
    def _in_contact_phase(obs_36: np.ndarray) -> bool:
        return bool(
            obs_36[21] < 0.08
            or obs_36[29] > 0.025
            or obs_36[30] > 0.025
            or obs_36[32] > 0.5
            or obs_36[33] > 0.5
        )

    def _bc_act(self, obs_36: np.ndarray) -> np.ndarray:
        with th.no_grad():
            a, _ = self.bc_model.predict(obs_36, deterministic=True)
        return np.clip(np.asarray(a, dtype=np.float32), -1.0, 1.0)

    def _augment(self, obs_36: np.ndarray) -> np.ndarray:
        self._last_obs_36 = obs_36
        self._last_a_bc = self._bc_act(obs_36)
        return np.concatenate([obs_36, self._last_a_bc], axis=0).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs_36, info = self.base_env.reset(seed=seed, options=options)
        if self.contact_gated:
            while not self.base_env.done and not self._in_contact_phase(obs_36):
                a_bc = self._bc_act(obs_36)
                obs_36, _, term, trunc, info = self.base_env.step(a_bc)
                if term or trunc:
                    break
        return self._augment(obs_36), info

    def step(self, action):
        if self.base_env.done:
            info = self.base_env._info()
            info["res_l2"] = 0.0
            return self._augment(self._last_obs_36), 0.0, True, False, info
        a_res = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        a_total = np.clip(self._last_a_bc + self.alpha * a_res, -1.0, 1.0)
        obs_36, rew, term, trunc, info = self.base_env.step(a_total)
        if self.res_l2_cost > 0.0:
            rew = float(rew) - self.res_l2_cost * float(np.dot(a_res, a_res))
        info["res_l2"] = round(float(np.linalg.norm(self.alpha * a_res)), 4)
        return self._augment(obs_36), rew, term, trunc, info

    def close(self):
        self.base_env.close()
        super().close()


def make_res_env_fn(project_root, models_dir, region_path, bc_model_path, curriculum, max_seconds, settle_seconds, alpha, res_l2_cost, contact_gated, phased_lift_margin, seed):
    def _init():
        return ResidualStretchEnv(
            project_root=project_root,
            models_dir=models_dir,
            region_path=region_path,
            bc_model_path=bc_model_path,
            curriculum=curriculum,
            max_seconds=max_seconds,
            settle_seconds=settle_seconds,
            alpha=alpha,
            res_l2_cost=res_l2_cost,
            contact_gated=contact_gated,
            phased_lift_margin=phased_lift_margin,
            seed=seed,
        )
    return _init


def _eval_worker(args_tuple):
    project_root, models_dir, region_path, bc_model_path, curriculum, max_seconds, alpha, contact_gated, phased_lift_margin, algo, model_path, cases = args_tuple
    th.set_num_threads(1)
    env = ResidualStretchEnv(
        project_root=project_root,
        models_dir=models_dir,
        region_path=region_path,
        bc_model_path=bc_model_path,
        curriculum=curriculum,
        max_seconds=max_seconds,
        settle_seconds=2.0,
        alpha=alpha,
        contact_gated=contact_gated,
        phased_lift_margin=phased_lift_margin,
        seed=77777,
    )
    if model_path is None:
        model = None
    elif algo == "ppo":
        model = PPO.load(model_path, device="cpu", custom_objects=custom_ppo_objects())
    else:
        model = ResidualRegularizedSAC.load(
            model_path, device="cpu",
            custom_objects=dict(policy_class=LayerNormSACPolicy, features_extractor_class=CleanNormFeaturesExtractor),
        )
    eps = []
    try:
        for c in cases:
            obs, info = env.reset(
                seed=c["seed"],
                options=dict(
                    shelf=c["shelf"],
                    diameter_mm=c["diameter_mm"],
                    bottle_xy=c["bottle_xy"],
                    settle_seconds=2.0,
                    init_mode="standard",
                ),
            )
            done = bool(env.base_env.done)
            res_norms = []
            while not done:
                if model is None:
                    act = np.zeros(ACT_DIM, dtype=np.float32)
                else:
                    act, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(act)
                res_norms.append(info.get("res_l2", 0.0))
                done = term or trunc
            info["id"] = c["id"]
            info["mean_res_l2"] = round(float(np.mean(res_norms)) if res_norms else 0.0, 4)
            eps.append(info)
    finally:
        env.close()
    return eps


def evaluate_residual_parallel(
    project_root: Path,
    models_dir: Path,
    region_path: Path,
    bc_model_path: Path,
    curriculum: str,
    max_seconds: float,
    alpha: np.ndarray,
    contact_gated: bool,
    phased_lift_margin: bool,
    algo: str,
    model_path: Path | None,
    cases: list[dict],
    n_workers: int = 5,
) -> tuple[dict, list[dict]]:
    n_w = max(1, min(int(n_workers), len(cases)))
    chunks = [cases[i::n_w] for i in range(n_w)]
    tasks = [
        (
            str(project_root), str(models_dir), str(region_path), str(bc_model_path),
            curriculum, float(max_seconds), alpha.tolist(), bool(contact_gated), bool(phased_lift_margin), algo,
            None if model_path is None else str(model_path), ch,
        )
        for ch in chunks if ch
    ]
    all_eps = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for chunk_eps in ex.map(_eval_worker, tasks):
            all_eps.extend(chunk_eps)
    all_eps.sort(key=lambda e: e["id"])
    n = len(all_eps)
    clean_n = sum(e["is_success"] and e["force_over8_s"] <= 0.0 for e in all_eps)
    win_cz = [e.get("final_cz_mm", 0.0) for e in all_eps if e["is_success"]]
    summary = dict(
        episodes=n,
        grasp=sum(e["grasp"] for e in all_eps),
        retrieved=sum(e["is_success"] for e in all_eps),
        clean_retrieved=clean_n,
        dropped=sum(e["dropped"] for e in all_eps),
        grasp_rate=round(sum(e["grasp"] for e in all_eps) / max(n, 1), 3),
        success_rate=round(sum(e["is_success"] for e in all_eps) / max(n, 1), 3),
        clean_success_rate=round(clean_n / max(n, 1), 3),
        median_peak_force_N=round(float(np.median([e["peak_force_N"] for e in all_eps])), 2) if n else 0.0,
        median_win_cz_mm=round(float(np.median(win_cz)), 1) if win_cz else 0.0,
        min_win_cz_mm=round(float(np.min(win_cz)), 1) if win_cz else 0.0,
        over8_count=sum(e["force_over8_s"] > 0.0 for e in all_eps),
        mean_return=round(float(np.mean([e["return_total"] for e in all_eps])), 2) if n else 0.0,
        mean_steps=round(float(np.mean([e["steps"] for e in all_eps])), 1) if n else 0.0,
        mean_res_l2=round(float(np.mean([e["mean_res_l2"] for e in all_eps])), 4) if n else 0.0,
    )
    shelves = sorted({e["shelf"] for e in all_eps})
    if len(shelves) > 1:
        summary["per_shelf"] = {
            sh: dict(
                n=sum(1 for e in all_eps if e["shelf"] == sh),
                grasp=sum(e["grasp"] for e in all_eps if e["shelf"] == sh),
                retrieved=sum(e["is_success"] for e in all_eps if e["shelf"] == sh),
                clean=sum(e["is_success"] and e["force_over8_s"] <= 0.0 for e in all_eps if e["shelf"] == sh),
                over8=sum(e["force_over8_s"] > 0.0 for e in all_eps if e["shelf"] == sh),
            )
            for sh in shelves
        }
    return summary, all_eps


def compute_res_obs_stats(demo_cache: Path):
    with np.load(demo_cache, allow_pickle=False) as z:
        obs_36 = z["obs"].astype(np.float32)
        act_6 = z["act"].astype(np.float32)
    x = np.concatenate([obs_36, act_6], axis=1)
    mean = x.mean(axis=0).astype(np.float32)
    raw_std = x.std(axis=0).astype(np.float32)
    std = np.where(raw_std < 0.01, 1.0, np.maximum(raw_std, 0.05)).astype(np.float32)
    mask = np.ones(RES_OBS_DIM, dtype=np.float32)
    return mean, std, mask


class ParallelResEvalCallback(BaseCallback):
    def __init__(self, eval_fn, eval_every: int, out_dir: Path, algo: str, t0: float, start_steps: int = 0):
        super().__init__()
        self.eval_fn = eval_fn
        self.eval_every = int(eval_every)
        self.out_dir = out_dir
        self.algo = algo
        self.t0 = t0
        self.start_steps = int(start_steps)
        self.last_eval = int(start_steps)
        self.last_vf_ev: float | None = None
        self.best_key = (-1.0, -1.0, -1e9)
        self.history = []

    def _on_rollout_end(self) -> None:
        if self.algo == "ppo":
            ev_raw = float(explained_variance(self.model.rollout_buffer.values.flatten(), self.model.rollout_buffer.returns.flatten()))
            if np.isfinite(ev_raw):
                self.last_vf_ev = round(ev_raw, 3)

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.eval_every:
            self.last_eval = self.num_timesteps
            tmp_p = self.out_dir / "_eval_tmp"
            self.model.save(str(tmp_p))
            res, _ = self.eval_fn(tmp_p)
            elapsed = time.time() - self.t0
            done_s = max(1, int(self.num_timesteps) - self.start_steps)
            extra = {}
            if self.algo == "ppo":
                extra["vf_ev"] = self.last_vf_ev
                extra["res_std"] = np.round(th.exp(self.model.policy.log_std).detach().cpu().numpy(), 4).tolist()
            else:
                extra["ent_coef"] = round(float(th.exp(self.model.log_ent_coef.detach()).item()), 5) if self.model.log_ent_coef is not None else 0.0
                if self.model.replay_buffer.size() > 256:
                    with th.no_grad():
                        s = self.model.replay_buffer.sample(256)
                        q = th.min(th.cat(self.model.critic(s.observations, s.actions), dim=1), dim=1)[0]
                        extra["q_mean"] = round(float(q.mean().item()), 2)
            row = dict(
                timesteps=int(self.num_timesteps),
                fps=round(done_s / max(elapsed, 1e-3), 1),
                elapsed_min=round(elapsed / 60.0, 2),
                **extra,
                **res,
            )
            self.history.append(row)
            with (self.out_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            key = (res["success_rate"], res.get("clean_success_rate", 0.0), res["mean_return"])
            if key > self.best_key:
                self.best_key = key
                self.model.save(str(self.out_dir / "best_model"))
        return True


def warmup_ppo_critic(model: PPO, total_steps: int):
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=("ppo", "sac"), default="ppo")
    p.add_argument("--curriculum", choices=tuple(CURRICULUM_CONFIGS.keys()), default="multi_diameter")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--bc-model", type=Path, required=True)
    p.add_argument("--demo-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=250_000)
    p.add_argument("--vf-warmup-steps", type=int, default=32768)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-eval-workers", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=30_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--final-eval-episodes", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip-range", type=float, default=0.15)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--gradient-steps", type=int, default=8)
    p.add_argument("--target-entropy", type=float, default=-12.0)
    p.add_argument("--sac-prefill-steps", type=int, default=16000)
    p.add_argument("--sac-critic-warmup", type=int, default=1500)
    p.add_argument("--sac-lambda-l2", type=float, default=0.25)
    p.add_argument("--lr-decay", action="store_true", help="Linearly decay PPO learning rate to 10% over training")
    p.add_argument("--res-l2-cost", type=float, default=0.0, help="Optional per-step reward penalty -c*||a_res||^2")
    p.add_argument("--contact-gated", action="store_true", help="Run frozen BC autonomously through free-space approach; engage residual RL once within 8cm / contact")
    p.add_argument("--phased-lift-margin", action="store_true", help="Gate 2d shaping: ~10mm lift inside fridge before retract -> +55-60mm high-margin climb outside")
    p.add_argument("--resume-model", type=Path, default=None, help="Optional saved residual PPO .zip to continue fine-tuning")
    p.add_argument("--resume-std-scale", type=float, default=0.75, help="Scale exploration std on --resume-model (use 1.0 when adding new reward margin)")
    p.add_argument("--alpha", type=str, default="0.08,0.08,0.04,0.45,0.45,0.45")
    p.add_argument("--max-seconds", type=float, default=50.0)
    p.add_argument("--settle-seconds", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    th.set_num_threads(2)

    alpha = np.array([float(x) for x in args.alpha.split(",")], dtype=np.float32)
    assert alpha.shape == (ACT_DIM,)
    phys_std = CONTACT_PHYS_STD if args.contact_gated else TARGET_PHYS_STD
    res_init_std = np.clip(phys_std / np.maximum(alpha, 1e-4), 0.005, 0.30).astype(np.float32)
    obs_mean, obs_std, obs_mask = compute_res_obs_stats(args.demo_cache.resolve())

    eval_cases = build_eval_cases(args.region, args.curriculum, args.eval_episodes, seed0=90000)
    final_cases = build_eval_cases(args.region, args.curriculum, args.final_eval_episodes, seed0=90000)

    def _eval(model_path, cases=eval_cases):
        return evaluate_residual_parallel(
            args.project_root, args.models_dir, args.region, args.bc_model.resolve(),
            args.curriculum, args.max_seconds, alpha, args.contact_gated, args.phased_lift_margin, args.algo, model_path, cases,
            n_workers=args.n_eval_workers,
        )

    base_sum, _ = _eval(None, eval_cases)
    base_row = dict(timesteps=0, phase="frozen_bc_baseline", **base_sum)
    with (out / "metrics.jsonl").open("w") as f:
        f.write(json.dumps(base_row) + "\n")
    print(json.dumps(base_row), flush=True)

    env_fns = [
        make_res_env_fn(
            args.project_root, args.models_dir, args.region, args.bc_model.resolve(),
            args.curriculum, args.max_seconds, args.settle_seconds, alpha, args.res_l2_cost, args.contact_gated, args.phased_lift_margin, args.seed + i * 1000,
        )
        for i in range(args.n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns, start_method="spawn") if args.n_envs > 1 else DummyVecEnv(env_fns)

    fe_kwargs = dict(
        mean=obs_mean.tolist(),
        std=obs_std.tolist(),
        mask=obs_mask.tolist(),
        clamp_val=5.0,
    )

    vf_stats = None
    if args.algo == "ppo":
        n_steps = max(512, 8192 // max(args.n_envs, 1))
        lr_arg = (lambda prog: args.lr * (0.1 + 0.9 * prog)) if args.lr_decay else args.lr
        if args.resume_model:
            from stable_baselines3.common.utils import get_schedule_fn
            model = PPO.load(
                str(args.resume_model.resolve()),
                env=vec_env,
                device=args.device,
                custom_objects=custom_ppo_objects(
                    dict(
                        learning_rate=lr_arg,
                        clip_range=args.clip_range,
                        ent_coef=args.ent_coef,
                        target_kl=args.target_kl,
                        n_steps=n_steps,
                        gamma=GAMMA,
                    )
                ),
            )
            model.learning_rate = lr_arg
            model.lr_schedule = get_schedule_fn(lr_arg)
            model.clip_range = get_schedule_fn(args.clip_range)
            model.ent_coef = args.ent_coef
            model.target_kl = args.target_kl
            if abs(args.resume_std_scale - 1.0) > 1e-6:
                with th.no_grad():
                    model.policy.log_std.add_(float(np.log(args.resume_std_scale)))
            if args.vf_warmup_steps > 0:
                vf_stats = warmup_ppo_critic(model, args.vf_warmup_steps)
            res_base_sum, _ = _eval(args.resume_model.resolve(), eval_cases)
            print(json.dumps({"resume_baseline": res_base_sum}), flush=True)
            model.save(str(out / "best_model"))
            start_s = int(model.num_timesteps)
            t0 = time.time()
            cb = ParallelResEvalCallback(_eval, args.eval_every, out, "ppo", t0, start_steps=start_s)
            cb.best_key = (res_base_sum["success_rate"], res_base_sum.get("clean_success_rate", 0.0), res_base_sum["mean_return"])
            model.learn(total_timesteps=args.total_steps, callback=cb, progress_bar=False, reset_num_timesteps=False)
        else:
            model = PPO(
                LayerNormActorCriticPolicy,
                vec_env,
                learning_rate=lr_arg,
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
                    net_arch=dict(pi=[256, 256], vf=[256, 256]),
                    activation_fn=nn.SiLU,
                    features_extractor_class=CleanNormFeaturesExtractor,
                    features_extractor_kwargs=fe_kwargs,
                ),
                seed=args.seed,
                device=args.device,
                verbose=0,
            )
            with th.no_grad():
                nn.init.orthogonal_(model.policy.action_net.weight, gain=1e-3)
                model.policy.action_net.bias.zero_()
                model.policy.log_std.copy_(th.as_tensor(np.log(res_init_std), dtype=th.float32, device=model.device))
            model.save(str(out / "best_model"))
            vf_stats = warmup_ppo_critic(model, args.vf_warmup_steps)
            start_s = int(model.num_timesteps)
            t0 = time.time()
            cb = ParallelResEvalCallback(_eval, args.eval_every, out, "ppo", t0, start_steps=start_s)
            cb.best_key = (base_sum["success_rate"], base_sum.get("clean_success_rate", 0.0), base_sum["mean_return"])
            model.learn(total_timesteps=args.total_steps, callback=cb, progress_bar=False, reset_num_timesteps=False)
    else:
        model = ResidualRegularizedSAC(
            LayerNormSACPolicy,
            vec_env,
            learning_rate=args.lr,
            buffer_size=500_000,
            learning_starts=0,
            batch_size=256,
            tau=0.005,
            gamma=GAMMA,
            train_freq=1,
            gradient_steps=args.gradient_steps,
            ent_coef="auto_0.005",
            target_entropy=args.target_entropy,
            lambda_l2=args.sac_lambda_l2,
            actor_lr_scale=0.33,
            policy_kwargs=dict(
                net_arch=[256, 256],
                activation_fn=nn.SiLU,
                n_critics=2,
                features_extractor_class=CleanNormFeaturesExtractor,
                features_extractor_kwargs=fe_kwargs,
            ),
            seed=args.seed,
            device=args.device,
            verbose=0,
        )
        with th.no_grad():
            nn.init.orthogonal_(model.actor.mu.weight, gain=1e-3)
            model.actor.mu.bias.zero_()
            nn.init.orthogonal_(model.actor.log_std.weight, gain=1e-3)
            model.actor.log_std.bias.copy_(th.as_tensor(np.log(res_init_std), dtype=th.float32, device=model.device))
        model.save(str(out / "best_model"))
        if args.sac_prefill_steps > 0:
            t_pf = time.time()
            obs = vec_env.reset()
            pf_wins = 0
            pf_eps = 0
            n_iters = max(1, args.sac_prefill_steps // max(args.n_envs, 1))
            for _ in range(n_iters):
                acts, _ = model.predict(obs, deterministic=False)
                nobs, rews, dones, infos = vec_env.step(acts)
                real_nobs = nobs.copy()
                for idx, done in enumerate(dones):
                    if done:
                        pf_eps += 1
                        if infos[idx].get("is_success"):
                            pf_wins += 1
                        if "terminal_observation" in infos[idx]:
                            real_nobs[idx] = infos[idx]["terminal_observation"]
                model.replay_buffer.add(obs, real_nobs, acts, rews, dones, infos)
                obs = nobs
            print(json.dumps({"sac_prefill": dict(transitions=model.replay_buffer.size() * args.n_envs, episodes=pf_eps, wins=pf_wins, wall_s=round(time.time() - t_pf, 1))}), flush=True)
        if args.sac_critic_warmup > 0:
            vf_stats = model.warmup_critic(args.sac_critic_warmup, batch_size=256)
            print(json.dumps({"sac_critic_warmup": vf_stats}), flush=True)
        t0 = time.time()
        cb = ParallelResEvalCallback(_eval, args.eval_every, out, "sac", t0, start_steps=0)
        cb.best_key = (base_sum["success_rate"], base_sum.get("clean_success_rate", 0.0), base_sum["mean_return"])
        model.learn(total_timesteps=args.total_steps, callback=cb, progress_bar=False, reset_num_timesteps=True)

    model.save(str(out / "final_model"))
    vec_env.close()

    bc_20, bc_eps = _eval(None, final_cases)
    best_20, best_eps = _eval(out / "best_model", final_cases)
    last_20, last_eps = _eval(out / "final_model", final_cases)
    (out / "final_eval_episodes.json").write_text(
        json.dumps(dict(bc=bc_eps, best=best_eps, last=last_eps), indent=2) + "\n"
    )
    summary = dict(
        algo=f"residual_{args.algo}",
        reward_version=REWARD_VERSION,
        gamma=GAMMA,
        curriculum=args.curriculum,
        alpha=alpha.tolist(),
        res_init_std=res_init_std.tolist(),
        vf_warmup=vf_stats,
        history=cb.history,
        final_20_bc=bc_20,
        final_20_best=best_20,
        final_20_last=last_20,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"residual_final_20": dict(bc=bc_20, best=best_20, last=last_20)}), flush=True)


if __name__ == "__main__":
    main()
