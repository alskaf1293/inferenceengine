#!/usr/bin/env python3
"""Train a strong SB3 source policy and export it into the local AIF checkpoint format."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.noise import NormalActionNoise

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01_python_rtl"))

from run_pendulum_millidge_replay import (  # noqa: E402
    ContinuousActor,
    MLP,
    StochasticContinuousActor,
    encode_obs,
    evaluate_continuous,
    obs_scale_for,
)


def collect_teacher_data(
    env_id: str,
    model: SAC | TD3,
    *,
    samples: int,
    steps: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    env = gym.make(env_id)
    obs_scale = obs_scale_for(env.observation_space)
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    obs, _info = env.reset(seed=seed)
    for idx in range(samples):
        action, _state = model.predict(obs, deterministic=True)
        states.append(encode_obs(obs, obs_scale).astype(np.float32))
        actions.append(np.asarray(action, dtype=np.float32).reshape(-1))
        obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated or (idx + 1) % steps == 0:
            obs, _info = env.reset(seed=seed + idx + 1)
    env.close()
    return np.stack(states).astype(np.float32), np.stack(actions).astype(np.float32)


def deterministic_actor_state(stochastic_actor: StochasticContinuousActor) -> dict[str, torch.Tensor]:
    source = stochastic_actor.state_dict()
    out = {
        "center": source["center"],
        "radius": source["radius"],
    }
    for key, value in source.items():
        if key.startswith("mean."):
            out["net." + key[len("mean.") :]] = value
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--algo", choices=["sac", "td3"], default="sac")
    parser.add_argument("--total-timesteps", type=int, default=100000)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--solved-return", type=float, required=True)
    parser.add_argument("--distill-samples", type=int, default=20000)
    parser.add_argument("--distill-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--use-sde", action="store_true")
    parser.add_argument("--td3-action-noise", type=float, default=0.0)
    parser.add_argument("--source-eval-freq", type=int, default=0)
    parser.add_argument("--source-eval-episodes", type=int, default=5)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--load-sb3", type=Path, default=None)
    parser.add_argument("--save-sb3", type=Path, required=True)
    parser.add_argument("--save-best-sb3", type=Path, default=None)
    parser.add_argument("--save-ppo", type=Path, required=True)
    parser.add_argument("--save-policy", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make(args.env_id)
    if not isinstance(env.action_space, gym.spaces.Box):
        raise SystemExit("SB3 source export expects a continuous Box action space")
    obs_scale = obs_scale_for(env.observation_space)
    action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    obs_dim = int(obs_scale.shape[0])
    action_dim = int(action_low.shape[0])

    model_cls = SAC if args.algo == "sac" else TD3
    learning_starts = (
        args.learning_starts
        if args.learning_starts is not None
        else min(1000, max(args.total_timesteps // 10, 1))
    )
    if args.load_sb3 is not None:
        model = model_cls.load(str(args.load_sb3), env=env, device=str(device))
    else:
        model_kwargs = {
            "seed": args.seed,
            "device": str(device),
            "verbose": 1 if args.source_eval_freq else 0,
            "learning_starts": learning_starts,
            "batch_size": args.batch_size,
            "buffer_size": args.buffer_size,
            "gamma": args.gamma,
        }
        if args.algo == "sac":
            model_kwargs["use_sde"] = args.use_sde
        if args.algo == "td3" and args.td3_action_noise > 0.0:
            model_kwargs["action_noise"] = NormalActionNoise(
                mean=np.zeros(action_dim),
                sigma=np.full(action_dim, args.td3_action_noise),
            )
        model = model_cls(
            "MlpPolicy",
            env,
            **model_kwargs,
        )
        callback = None
        best_model_path = None
        if args.source_eval_freq:
            save_best_dir = (args.save_best_sb3 or args.save_sb3.with_suffix("")).parent
            save_best_dir.mkdir(parents=True, exist_ok=True)
            eval_env = gym.make(args.env_id)
            callback = EvalCallback(
                eval_env,
                best_model_save_path=str(save_best_dir),
                log_path=str(save_best_dir),
                eval_freq=args.source_eval_freq,
                n_eval_episodes=args.source_eval_episodes,
                deterministic=True,
                verbose=1,
            )
            best_model_path = save_best_dir / "best_model.zip"
        model.learn(total_timesteps=args.total_timesteps, progress_bar=False, callback=callback)
        if callback is not None:
            callback.eval_env.close()
        if best_model_path is not None and best_model_path.exists():
            model = model_cls.load(str(best_model_path), env=env, device=str(device))
            if args.save_best_sb3 is not None:
                args.save_best_sb3.parent.mkdir(parents=True, exist_ok=True)
                model.save(str(args.save_best_sb3))
    args.save_sb3.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.save_sb3))

    states, actions = collect_teacher_data(
        args.env_id,
        model,
        samples=args.distill_samples,
        steps=args.steps,
        seed=args.seed + 10000,
    )
    env.close()

    actor = StochasticContinuousActor(obs_dim, args.hidden, action_low, action_high).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    state_tensor = torch.as_tensor(states, dtype=torch.float32, device=device)
    action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=device)
    losses: list[float] = []
    for _epoch in range(args.distill_epochs):
        order = torch.randperm(state_tensor.shape[0], device=device)
        for start in range(0, state_tensor.shape[0], args.batch_size):
            idx = order[start : start + args.batch_size]
            pred = actor(state_tensor[idx])
            loss = F.mse_loss(pred, action_tensor[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

    eval_result = evaluate_continuous(
        args.env_id,
        actor,
        obs_scale,
        obs_norm=None,
        episodes=args.eval_episodes,
        steps=args.steps,
        seed=args.seed + 20000,
        device=device,
    )
    args.save_ppo.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "env_id": args.env_id,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden": args.hidden,
            "normalize_obs": False,
            "obs_norm": None,
            "actor_state_dict": actor.state_dict(),
            "value_state_dict": MLP(obs_dim, args.hidden, 1).state_dict(),
            "eval_result": eval_result,
            "source": str(args.save_sb3),
            "source_algo": args.algo,
        },
        args.save_ppo,
    )
    deterministic = ContinuousActor(obs_dim, args.hidden, action_low, action_high).to("cpu")
    deterministic.load_state_dict(deterministic_actor_state(actor))
    args.save_policy.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "env_id": args.env_id,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden": args.hidden,
            "normalize_obs": False,
            "obs_norm": None,
            "actor_state_dict": deterministic.state_dict(),
            "source_ppo": str(args.save_ppo),
            "eval_result": eval_result,
        },
        args.save_policy,
    )
    summary = {
        "status": "pass" if eval_result["mean_return"] >= args.solved_return else "fail",
        "env_id": args.env_id,
        "method": "sb3_source_policy_distilled_to_aif_checkpoint",
        "algo": args.algo,
        "load_sb3": str(args.load_sb3) if args.load_sb3 is not None else None,
        "total_timesteps": args.total_timesteps,
        "learning_starts": learning_starts,
        "gamma": args.gamma,
        "use_sde": args.use_sde,
        "td3_action_noise": args.td3_action_noise,
        "distill_samples": args.distill_samples,
        "distill_epochs": args.distill_epochs,
        "final_distill_loss": losses[-1] if losses else None,
        "mean_distill_loss": float(np.mean(losses)) if losses else None,
        "solved_return": args.solved_return,
        "eval_result": eval_result,
        "save_sb3": str(args.save_sb3),
        "save_best_sb3": str(args.save_best_sb3) if args.save_best_sb3 is not None else None,
        "save_ppo": str(args.save_ppo),
        "save_policy": str(args.save_policy),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
