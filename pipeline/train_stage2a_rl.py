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
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.sac.policies import SACPolicy

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage2_rl_env import CURRICULUM_CONFIGS, REWARD_VERSION, StretchRetrievalRLEnv, replay_demos_for_rlpd


def _make_ln_mlp(in_dim: int, out_dim: int, net_arch: list[int], act_fn: type[nn.Module]) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in net_arch:
        layers.append(nn.Linear(last, h))
        layers.append(nn.LayerNorm(h))
        layers.append(act_fn())
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class LayerNormContinuousCritic(ContinuousCritic):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        in_dim = int(self.q_networks[0][0].in_features)
        net_arch = list(kwargs.get("net_arch", [256, 256]))
        act_fn = kwargs.get("activation_fn", nn.SiLU)
        self.q_networks = []
        for idx in range(self.n_critics):
            q_net = _make_ln_mlp(in_dim, 1, net_arch, act_fn)
            self.add_module(f"qf{idx}", q_net)
            self.q_networks.append(q_net)


class LayerNormSACPolicy(SACPolicy):
    def make_critic(self, features_extractor=None):
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return LayerNormContinuousCritic(**critic_kwargs).to(self.device)


class SymmetricDemoReplayBuffer(ReplayBuffer):

    def __init__(self, *args, demo_ratio: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.demo_ratio = float(demo_ratio)
        self.demo_obs: np.ndarray | None = None
        self.demo_next_obs: np.ndarray | None = None
        self.demo_act: np.ndarray | None = None
        self.demo_rew: np.ndarray | None = None
        self.demo_done: np.ndarray | None = None
        self.n_demo: int = 0

    def load_demos(self, transitions: list[tuple]):
        if not transitions:
            return
        self.demo_obs = np.stack([t[0] for t in transitions], axis=0).astype(np.float32)
        self.demo_act = np.stack([t[1] for t in transitions], axis=0).astype(np.float32)
        self.demo_rew = np.array([t[2] for t in transitions], dtype=np.float32).reshape(-1, 1)
        self.demo_next_obs = np.stack([t[3] for t in transitions], axis=0).astype(np.float32)
        self.demo_done = np.array([t[4] for t in transitions], dtype=np.float32).reshape(-1, 1)
        self.n_demo = len(transitions)

    def sample(self, batch_size: int, env=None) -> ReplayBufferSamples:
        if self.n_demo == 0 or self.demo_ratio <= 0.0:
            return super().sample(batch_size, env=env)
        n_d = max(1, int(round(batch_size * self.demo_ratio)))
        n_o = batch_size - n_d
        online = super().sample(n_o, env=env)
        idx = np.random.randint(0, self.n_demo, size=n_d)
        d_obs = self.to_torch(self.demo_obs[idx])
        d_act = self.to_torch(self.demo_act[idx])
        d_nobs = self.to_torch(self.demo_next_obs[idx])
        d_done = self.to_torch(self.demo_done[idx])
        d_rew = self.to_torch(self.demo_rew[idx])
        return ReplayBufferSamples(
            observations=th.cat([online.observations, d_obs], dim=0),
            actions=th.cat([online.actions, d_act], dim=0),
            next_observations=th.cat([online.next_observations, d_nobs], dim=0),
            dones=th.cat([online.dones, d_done], dim=0),
            rewards=th.cat([online.rewards, d_rew], dim=0),
        )


def make_env_fn(project_root, models_dir, region_path, curriculum, init_mode, max_seconds, settle_seconds, seed):
    def _init():
        return StretchRetrievalRLEnv(
            project_root=project_root,
            models_dir=models_dir,
            region_path=region_path,
            curriculum=curriculum,
            init_mode=init_mode,
            max_seconds=max_seconds,
            settle_seconds=settle_seconds,
            seed=seed,
        )
    return _init


def build_eval_cases(region_path: Path, curriculum: str, n_episodes: int, seed0: int = 90000):
    region = json.loads(region_path.read_text())
    cfg = CURRICULUM_CONFIGS[curriculum]
    shelves = cfg["shelves"]
    diams = cfg["diameters"]
    rng = np.random.default_rng(seed0)
    cases = []
    for i in range(n_episodes):
        shelf = shelves[i % len(shelves)]
        d = int(diams[int(rng.integers(len(diams)))])
        r_sh = region["shelves"][shelf]
        pts = np.asarray([p["xy"] for p in r_sh["points"]], dtype=np.float64)
        ok = np.asarray([p["accepted"] for p in r_sh["points"]], dtype=bool)
        for _ in range(10000):
            xy = np.array([rng.uniform(*r_sh["x"]), rng.uniform(*r_sh["y"])])
            if ok[int(np.argmin(np.linalg.norm(pts - xy, axis=1)))]:
                break
        cases.append(dict(id=f"e{i:03d}_{shelf}_{d}mm", seed=seed0 + i, shelf=shelf, diameter_mm=d, bottle_xy=xy.tolist()))
    return cases


def evaluate_policy(model, eval_env: StretchRetrievalRLEnv, cases: list[dict]) -> dict:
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
        eps.append(info)
    n = len(eps)
    return dict(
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


class EvalAndLogCallback(BaseCallback):
    def __init__(self, eval_env, eval_cases, eval_every: int, out_dir: Path, t0: float, start_timesteps: int = 0):
        super().__init__()
        self.eval_env = eval_env
        self.eval_cases = eval_cases
        self.eval_every = int(eval_every)
        self.out_dir = out_dir
        self.t0 = t0
        self.start_timesteps = int(start_timesteps)
        self.last_eval = int(start_timesteps)
        self.best_key = (-1.0, -1.0, -1e9)
        self.history = []

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.eval_every:
            self.last_eval = self.num_timesteps
            res = evaluate_policy(self.model, self.eval_env, self.eval_cases)
            elapsed = time.time() - self.t0
            done_steps = max(1, int(self.num_timesteps) - self.start_timesteps)
            row = dict(
                timesteps=int(self.num_timesteps),
                fps=round(done_steps / max(elapsed, 1e-3), 1),
                elapsed_min=round(elapsed / 60.0, 2),
                **res,
            )
            self.history.append(row)
            with (self.out_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            key = (res["success_rate"], res["grasp_rate"], res["mean_return"])
            if key > self.best_key:
                self.best_key = key
                self.model.save(str(self.out_dir / "best_model"))
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=("sac", "ppo", "rlpd"), default="rlpd")
    p.add_argument("--curriculum", choices=tuple(CURRICULUM_CONFIGS.keys()), default="multi_diameter")
    p.add_argument("--init-mode", choices=("standard", "near_fridge", "mixed"), default="standard")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--demos-raw", type=Path, default=None, help="Wide demo raw dir for --algo rlpd")
    p.add_argument("--demo-cache", type=Path, default=None, help="Optional .npz cache for replayed RLPD transitions")
    p.add_argument("--rlpd-demos", type=int, default=50, help="Max verified demos loaded into RLPD symmetric demo buffer")
    p.add_argument("--demo-ratio", type=float, default=0.5, help="Fraction of each RLPD batch drawn from demos")
    p.add_argument("--gradient-steps", type=int, default=0, help="SAC/RLPD gradient steps per vec step (0=auto: 4 rlpd, 2 sac)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=150_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--max-seconds", type=float, default=50.0)
    p.add_argument("--settle-seconds", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", type=Path, default=None, help="Optional saved SB3 .zip checkpoint to continue training")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    th.set_num_threads(2)

    env_fns = [
        make_env_fn(
            args.project_root, args.models_dir, args.region,
            args.curriculum, args.init_mode, args.max_seconds, args.settle_seconds, args.seed + i * 1000,
        )
        for i in range(args.n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns, start_method="spawn") if args.n_envs > 1 else DummyVecEnv(env_fns)
    eval_env = StretchRetrievalRLEnv(
        args.project_root, args.models_dir, args.region,
        curriculum=args.curriculum, init_mode="standard",
        max_seconds=args.max_seconds, settle_seconds=2.0, seed=args.seed + 77777,
    )
    eval_cases = build_eval_cases(args.region, args.curriculum, args.eval_episodes, seed0=90000)

    rlpd_stats = None
    grad_steps = args.gradient_steps or (4 if args.algo == "rlpd" else 2)

    if args.algo == "rlpd":
        cache_p = args.demo_cache.resolve() if args.demo_cache else None
        cache_valid = False
        if cache_p and cache_p.exists():
            with np.load(cache_p, allow_pickle=False) as z:
                ver = str(z["reward_version"].item()) if "reward_version" in z.files else ""
                if ver == REWARD_VERSION:
                    trans = list(zip(z["obs"], z["act"], z["rew"].tolist(), z["nobs"], z["done"].tolist()))
                    rlpd_stats = dict(cached=str(cache_p), reward_version=ver, transitions=len(trans))
                    cache_valid = True
        if not cache_valid:
            if args.demos_raw is None:
                raise SystemExit("--demos-raw is required for --algo rlpd")
            trans, rlpd_stats = replay_demos_for_rlpd(eval_env, args.demos_raw.resolve(), max_demos=args.rlpd_demos)
            rlpd_stats["reward_version"] = REWARD_VERSION
            if cache_p and trans:
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_p,
                    reward_version=np.array(REWARD_VERSION),
                    obs=np.stack([t[0] for t in trans], axis=0).astype(np.float32),
                    act=np.stack([t[1] for t in trans], axis=0).astype(np.float32),
                    rew=np.array([t[2] for t in trans], dtype=np.float32),
                    nobs=np.stack([t[3] for t in trans], axis=0).astype(np.float32),
                    done=np.array([t[4] for t in trans], dtype=np.bool_),
                )
        print(json.dumps({"rlpd_prefill": rlpd_stats}), flush=True)
        if not trans:
            raise SystemExit(f"No verified demos matched curriculum={args.curriculum} in {args.demos_raw}")
        if args.resume:
            model = SAC.load(
                str(args.resume.resolve()),
                env=vec_env,
                device=args.device,
                custom_objects=dict(
                    policy_class=LayerNormSACPolicy,
                    replay_buffer_class=SymmetricDemoReplayBuffer,
                    replay_buffer_kwargs=dict(demo_ratio=args.demo_ratio),
                ),
            )
            rb_path = args.resume.resolve().parent / "replay_buffer.pkl"
            if rb_path.exists():
                model.load_replay_buffer(str(rb_path))
                model.learning_starts = int(model.num_timesteps) + 1000
            else:
                model.learning_starts = int(model.num_timesteps) + 10_000
            model.gradient_steps = grad_steps
        else:
            model = SAC(
                LayerNormSACPolicy,
                vec_env,
                learning_rate=args.lr,
                buffer_size=500_000,
                learning_starts=1000,
                batch_size=256,
                tau=0.005,
                gamma=0.99,
                train_freq=1,
                gradient_steps=grad_steps,
                ent_coef="auto",
                replay_buffer_class=SymmetricDemoReplayBuffer,
                replay_buffer_kwargs=dict(demo_ratio=args.demo_ratio),
                policy_kwargs=dict(net_arch=[256, 256], activation_fn=nn.SiLU, n_critics=4),
                seed=args.seed,
                device=args.device,
                verbose=0,
            )
        model.replay_buffer.load_demos(trans)
    elif args.algo == "sac":
        model = SAC(
            LayerNormSACPolicy,
            vec_env,
            learning_rate=args.lr,
            buffer_size=500_000,
            learning_starts=5000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=grad_steps,
            ent_coef="auto",
            policy_kwargs=dict(net_arch=[256, 256], activation_fn=nn.SiLU, n_critics=2),
            seed=args.seed,
            device=args.device,
            verbose=0,
        )
    else:
        n_steps = max(256, 2048 // max(args.n_envs, 1))
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=args.lr,
            n_steps=n_steps,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            seed=args.seed,
            device=args.device,
            verbose=0,
        )

    config_log = dict(
        algo=args.algo, curriculum=args.curriculum, init_mode=args.init_mode,
        total_steps=args.total_steps, n_envs=args.n_envs, eval_every=args.eval_every,
        eval_episodes=args.eval_episodes, lr=args.lr, seed=args.seed,
        gradient_steps=grad_steps if args.algo != "ppo" else None,
        effective_utd=round(grad_steps / max(args.n_envs, 1), 3) if args.algo != "ppo" else None,
        demo_ratio=args.demo_ratio if args.algo == "rlpd" else None,
        rlpd_stats=rlpd_stats,
    )
    (out / "config.json").write_text(json.dumps(config_log, indent=2) + "\n")
    print(json.dumps({"stage2a_start": config_log}), flush=True)

    start_steps = int(model.num_timesteps) if args.resume else 0
    init_eval = dict(timesteps=start_steps, fps=0.0, elapsed_min=0.0, **evaluate_policy(model, eval_env, eval_cases))
    with (out / "metrics.jsonl").open("w") as f:
        f.write(json.dumps(init_eval) + "\n")
    print(json.dumps(init_eval), flush=True)

    t0 = time.time()
    cb = EvalAndLogCallback(eval_env, eval_cases, args.eval_every, out, t0, start_timesteps=start_steps)
    model.learn(
        total_timesteps=args.total_steps,
        callback=cb,
        progress_bar=False,
        reset_num_timesteps=not bool(args.resume),
    )
    model.save(str(out / "final_model"))
    if args.algo in ("sac", "rlpd"):
        model.save_replay_buffer(str(out / "replay_buffer.pkl"))

    target_end = start_steps + args.total_steps
    if cb.history and cb.history[-1]["timesteps"] >= target_end:
        final_eval = cb.history[-1]
    else:
        final_eval = dict(
            timesteps=int(model.num_timesteps),
            fps=round(max(1, int(model.num_timesteps) - start_steps) / max(time.time() - t0, 1e-3), 1),
            elapsed_min=round((time.time() - t0) / 60.0, 2),
            **evaluate_policy(model, eval_env, eval_cases),
        )
    summary = dict(status="completed", config=config_log, initial=init_eval, final=final_eval, history=cb.history)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"stage2a_done": final_eval}), flush=True)

    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
