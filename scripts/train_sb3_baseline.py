"""SAC and TD3 training path recovered from 1937635."""

import argparse
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.noise import NormalActionNoise


def main():
    parser = argparse.ArgumentParser(description="Train a continuous-action SB3 SAC or TD3 baseline.")
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--algo", choices=["sac", "td3"], default="sac")
    parser.add_argument("--total-timesteps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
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
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    env = gym.make(args.env_id)
    if not isinstance(env.action_space, gym.spaces.Box):
        raise SystemExit("SB3 source export expects a continuous Box action space")
    action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    action_dim = int(action_high.shape[0])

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
    env.close()


if __name__ == "__main__":
    main()
