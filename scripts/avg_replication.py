"""Walker2d-v4 reproduction runner for Action Value Gradient (AVG).

The paper's selected Walker2d configuration and online update are implemented
here as a separate experiment; this does not replace inference_engine.py.
Paper: https://arxiv.org/abs/2411.15370
Authors' reference: https://github.com/gauthamvasan/avg
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import MultivariateNormal


PAPER_CONFIG = {
    "env": "Walker2d-v4",
    "actor_lr": 1.1e-5,
    "critic_lr": 7.7e-5,
    "adam_betas": [0.0, 0.999],
    "alpha": 0.3,
    "gamma": 0.99,
    "hidden_units": 256,
    "hyperparameter_search_seed": 122,
    "steps": 10_001_000,
    "seeds": 30,
}


@dataclass
class AVGConfig:
    obs_dim: int
    action_dim: int
    actor_lr: float = PAPER_CONFIG["actor_lr"]
    critic_lr: float = PAPER_CONFIG["critic_lr"]
    alpha: float = PAPER_CONFIG["alpha"]
    gamma: float = PAPER_CONFIG["gamma"]
    beta1: float = 0.0
    beta2: float = 0.999
    hidden_units: int = PAPER_CONFIG["hidden_units"]
    device: str = "cpu"


class RunningStats:
    def __init__(self) -> None:
        self.count = 0
        self.mean = np.float32(0.0)
        self.m2 = np.float32(0.0)

    def update(self, value: float) -> None:
        sample = np.float32(value)
        self.count += 1
        delta = sample - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (sample - self.mean)

    @property
    def variance(self) -> float:
        return float(self.m2 / self.count) if self.count else 0.0


class TDErrorScaler:
    """Online return-based TD scaling used by the AVG reference implementation."""

    def __init__(self) -> None:
        self.reward = RunningStats()
        self.discount = RunningStats()
        self.return_squared = RunningStats()

    def update(self, reward: float, gamma: float, episode_return: float | None) -> None:
        self.reward.update(reward)
        self.discount.update(gamma)
        if episode_return is not None:
            self.return_squared.update(episode_return**2)

    @property
    def sigma(self) -> float:
        variance = max(
            self.reward.variance
            + self.discount.variance * float(self.return_squared.mean),
            1e-4,
        )
        if variance <= 0.01 and self.return_squared.count == 0:
            return 1.0
        return math.sqrt(variance)


def _orthogonal_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        nn.init.zeros_(module.bias)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_units: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(obs_dim, hidden_units),
            nn.LeakyReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.LeakyReLU(),
        )
        self.mean = nn.Linear(hidden_units, action_dim)
        self.log_std = nn.Linear(hidden_units, action_dim)
        self.apply(_orthogonal_init)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(obs)
        norm = torch.linalg.vector_norm(features, dim=1, keepdim=True).clamp_min(1e-8)
        features = features / norm
        mean = self.mean(features)
        log_std = torch.clamp(self.log_std(features), min=-20.0, max=2.0)

        # Match the reference implementation's MultivariateNormal covariance.
        distribution = MultivariateNormal(mean, covariance_matrix=torch.diag_embed(log_std.exp()))
        pre_tanh_action = distribution.rsample()
        log_prob = distribution.log_prob(pre_tanh_action)
        log_prob -= (
            2.0
            * (
                math.log(2.0)
                - pre_tanh_action
                - F.softplus(-2.0 * pre_tanh_action)
            )
        ).sum(dim=1)
        return torch.tanh(pre_tanh_action), log_prob


class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_units: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_units),
            nn.LeakyReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.LeakyReLU(),
        )
        self.value = nn.Linear(hidden_units, 1)
        self.apply(_orthogonal_init)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        features = self.features(torch.cat((obs, action), dim=1))
        norm = torch.linalg.vector_norm(features, dim=1, keepdim=True).clamp_min(1e-8)
        features = features / norm
        return self.value(features).view(-1)


class AVG:
    """One-transition-at-a-time AVG agent; no replay, batches, or target critic."""

    def __init__(self, config: AVGConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.actor = Actor(config.obs_dim, config.action_dim, config.hidden_units).to(self.device)
        self.critic = Critic(config.obs_dim, config.action_dim, config.hidden_units).to(
            self.device
        )
        betas = (config.beta1, config.beta2)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr, betas=betas
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr, betas=betas
        )
        self.td_scaler = TDErrorScaler()
        self.episode_return = 0.0

    def act(self, observation: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).view(1, -1)
        return self.actor(obs)

    def update(
        self,
        observation: np.ndarray,
        action: torch.Tensor,
        next_observation: np.ndarray,
        reward: float,
        terminated: bool,
        log_prob: torch.Tensor,
    ) -> None:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).view(1, -1)
        next_obs = torch.as_tensor(
            next_observation, dtype=torch.float32, device=self.device
        ).view(1, -1)

        entropy_adjusted_reward = reward - self.config.alpha * float(log_prob.detach().item())
        self.episode_return += entropy_adjusted_reward
        if terminated:
            self.td_scaler.update(entropy_adjusted_reward, 0.0, self.episode_return)
            self.episode_return = 0.0
        else:
            self.td_scaler.update(entropy_adjusted_reward, self.config.gamma, None)

        current_q = self.critic(obs, action.detach())
        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_obs)
            next_q = self.critic(next_obs, next_action)
            next_value = next_q - self.config.alpha * next_log_prob

        td_error = (
            reward
            + (0.0 if terminated else self.config.gamma) * next_value
            - current_q
        )
        critic_loss = (td_error / self.td_scaler.sigma).square()

        policy_loss = self.config.alpha * log_prob - self.critic(obs, action)
        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()


def run_self_test() -> None:
    torch.manual_seed(7)
    agent = AVG(AVGConfig(obs_dim=5, action_dim=2))
    observation = np.zeros(5, dtype=np.float32)
    next_observation = np.ones(5, dtype=np.float32)
    action, log_prob = agent.act(observation)
    agent.update(observation, action, next_observation, 1.0, False, log_prob)
    parameters = list(agent.actor.parameters()) + list(agent.critic.parameters())
    if not all(torch.isfinite(parameter).all() for parameter in parameters):
        raise RuntimeError("AVG synthetic update produced a non-finite parameter")
    print("AVG synthetic one-transition update passed.")


def _make_env(env_id: str) -> tuple[Any, Any]:
    try:
        import gymnasium as gym
        from gymnasium.wrappers import ClipAction, FlattenObservation, NormalizeObservation
    except ImportError as error:
        raise RuntimeError(
            "AVG training requires Gymnasium and MuJoCo. Install the paper-era "
            "environment dependencies with `python -m pip install "
            "'gymnasium[mujoco]==0.29.1'`."
        ) from error

    base_env = gym.make(env_id)
    flattened_env = FlattenObservation(base_env)
    normalized_env = NormalizeObservation(flattened_env)
    return ClipAction(normalized_env), normalized_env


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _bootstrap_summary(
    curve_by_seed: dict[int, dict[int, float]],
    output_path: Path,
    steps: int,
    bootstrap_samples: int,
) -> None:
    seed_ids = sorted(curve_by_seed)
    window_ends = list(range(10_000, steps + 1, 10_000))
    rng = np.random.default_rng(0)
    rows: list[dict[str, Any]] = []
    for window_end in window_ends:
        values = np.asarray(
            [
                curve_by_seed[seed].get(window_end, np.nan)
                for seed in seed_ids
            ],
            dtype=np.float64,
        )
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        resampled = rng.choice(values, size=(bootstrap_samples, values.size), replace=True)
        means = resampled.mean(axis=1)
        rows.append(
            {
                "window_end_step": window_end,
                "n_seeds": int(values.size),
                "mean_return": float(values.mean()),
                "bootstrap_95ci_low": float(np.percentile(means, 2.5)),
                "bootstrap_95ci_high": float(np.percentile(means, 97.5)),
            }
        )
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "window_end_step",
                "n_seeds",
                "mean_return",
                "bootstrap_95ci_low",
                "bootstrap_95ci_high",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def train_seed(args: argparse.Namespace, seed: int, output_dir: Path) -> dict[str, Any]:
    env, normalized_env = _make_env(args.env)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    observation, _ = env.reset()

    config = AVGConfig(
        obs_dim=int(np.prod(env.observation_space.shape)),
        action_dim=int(np.prod(env.action_space.shape)),
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        alpha=args.alpha,
        gamma=args.gamma,
        beta1=args.beta1,
        beta2=args.beta2,
        hidden_units=args.hidden_units,
        device=args.device,
    )
    agent = AVG(config)
    seed_dir = output_dir / f"seed_{seed:04d}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    episode_path = seed_dir / "episodes.csv"
    episode_fields = [
        "seed",
        "global_step",
        "episode",
        "episode_return",
        "episode_length",
        "completed",
    ]

    started = time.monotonic()
    episode_return = 0.0
    episode_length = 0
    episode_number = 0
    episode_records: list[tuple[int, float]] = []
    last_report_step = 0
    with episode_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=episode_fields)
        writer.writeheader()
        for step in range(1, args.steps + 1):
            action, log_prob = agent.act(observation)
            env_action = action.detach().cpu().numpy().reshape(-1)
            next_observation, reward, terminated, truncated, _ = env.step(env_action)
            agent.update(
                observation,
                action,
                next_observation,
                float(reward),
                bool(terminated),
                log_prob,
            )
            episode_return += float(reward)
            episode_length += 1
            observation = next_observation

            if terminated or truncated:
                episode_number += 1
                writer.writerow(
                    {
                        "seed": seed,
                        "global_step": step,
                        "episode": episode_number,
                        "episode_return": episode_return,
                        "episode_length": episode_length,
                        "completed": True,
                    }
                )
                file.flush()
                episode_records.append((step, episode_return))
                episode_return = 0.0
                episode_length = 0
                observation, _ = env.reset()

            if step - last_report_step >= 50_000 or step == args.steps:
                elapsed = time.monotonic() - started
                print(
                    f"seed={seed} step={step}/{args.steps} "
                    f"episodes={episode_number} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                last_report_step = step

        if episode_length:
            writer.writerow(
                {
                    "seed": seed,
                    "global_step": args.steps,
                    "episode": episode_number + 1,
                    "episode_return": episode_return,
                    "episode_length": episode_length,
                    "completed": False,
                }
            )
            file.flush()

    observation_stats = normalized_env.obs_rms
    torch.save(
        {
            "algorithm": "AVG",
            "env": args.env,
            "seed": seed,
            "config": asdict(config),
            "actor": agent.actor.state_dict(),
            "critic": agent.critic.state_dict(),
            "actor_optimizer": agent.actor_optimizer.state_dict(),
            "critic_optimizer": agent.critic_optimizer.state_dict(),
            "observation_mean": np.asarray(observation_stats.mean),
            "observation_variance": np.asarray(observation_stats.var),
            "observation_count": float(observation_stats.count),
            "steps": args.steps,
        },
        seed_dir / "checkpoint.pt",
    )
    env.close()

    curve: dict[int, float] = {}
    for window_end in range(10_000, args.steps + 1, 10_000):
        window_returns = [
            ret
            for end_step, ret in episode_records
            if window_end - 10_000 < end_step <= window_end
        ]
        if window_returns:
            curve[window_end] = float(np.mean(window_returns))
    final_returns = [
        ret for end_step, ret in episode_records if end_step > args.steps - 10_000
    ]
    return {
        "seed": seed,
        "episode_count": episode_number,
        "final_10k_episode_count": len(final_returns),
        "final_10k_mean_return": (
            float(np.mean(final_returns)) if final_returns else None
        ),
        "elapsed_seconds": time.monotonic() - started,
        "curve": curve,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AVG on Walker2d-v4 using the paper's selected hyperparameters."
    )
    parser.add_argument("--env", default=PAPER_CONFIG["env"])
    parser.add_argument("--steps", type=int, default=PAPER_CONFIG["steps"])
    parser.add_argument("--num-seeds", type=int, default=PAPER_CONFIG["seeds"])
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/avg_walker2d"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--actor-lr", type=float, default=PAPER_CONFIG["actor_lr"])
    parser.add_argument("--critic-lr", type=float, default=PAPER_CONFIG["critic_lr"])
    parser.add_argument("--alpha", type=float, default=PAPER_CONFIG["alpha"])
    parser.add_argument("--gamma", type=float, default=PAPER_CONFIG["gamma"])
    parser.add_argument("--beta1", type=float, default=0.0)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--hidden-units", type=int, default=PAPER_CONFIG["hidden_units"])
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run one synthetic AVG update without Gymnasium or MuJoCo.",
    )
    args = parser.parse_args()
    if args.steps <= 0 or args.num_seeds <= 0 or args.bootstrap_samples <= 0:
        parser.error("--steps, --num-seeds, and --bootstrap-samples must be positive")
    return args


def main() -> None:
    args = _parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.env != PAPER_CONFIG["env"]:
        raise ValueError(
            f"This reproduction is scoped to {PAPER_CONFIG['env']}; got {args.env!r}."
        )

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    _write_json(
        args.output / "run_config.json",
        {
            "paper": "Deep Policy Gradient Methods Without Batch Updates, Target Networks, or Replay Buffers",
            "paper_url": "https://arxiv.org/abs/2411.15370",
            "reference_implementation": "https://github.com/gauthamvasan/avg",
            "reference_revision": "0746f9327519865568ebe10355222dea1cf9ecbc",
            "paper_selected_configuration": PAPER_CONFIG,
            "actual_run": {
                "env": args.env,
                "steps_per_seed": args.steps,
                "seeds": list(range(args.start_seed, args.start_seed + args.num_seeds)),
                "actor_lr": args.actor_lr,
                "critic_lr": args.critic_lr,
                "alpha": args.alpha,
                "gamma": args.gamma,
                "adam_betas": [args.beta1, args.beta2],
                "hidden_units": args.hidden_units,
                "device": args.device,
            },
            "metric_protocol": (
                "Training episodic returns; curve uses non-overlapping 10,000-step "
                "windows and 95% percentile bootstrap intervals across seeds. "
                "The final score averages completed episode returns ending in the "
                "last 10,000 training steps."
            ),
            "seed_protocol_note": (
                "The paper reports 30 independent runs but does not publish their "
                "environment seed list. This runner defaults to the reproducible "
                "consecutive seed set 0-29."
            ),
        },
    )

    results: list[dict[str, Any]] = []
    curves: dict[int, dict[int, float]] = {}
    for seed in range(args.start_seed, args.start_seed + args.num_seeds):
        result = train_seed(args, seed, args.output)
        curves[seed] = result.pop("curve")
        results.append(result)

    with (args.output / "seed_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fields = [
            "seed",
            "episode_count",
            "final_10k_episode_count",
            "final_10k_mean_return",
            "elapsed_seconds",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    _bootstrap_summary(
        curves,
        args.output / "learning_curve_bootstrap.csv",
        args.steps,
        args.bootstrap_samples,
    )
    final_values = [
        result["final_10k_mean_return"]
        for result in results
        if result["final_10k_mean_return"] is not None
    ]
    _write_json(
        args.output / "aggregate_summary.json",
        {
            "completed_seeds": len(results),
            "seeds_with_final_10k_data": len(final_values),
            "mean_final_10k_return": (
                float(np.mean(final_values)) if final_values else None
            ),
            "std_final_10k_return": (
                float(np.std(final_values, ddof=1)) if len(final_values) > 1 else None
            ),
            "paper_target": "30 seeds and 10 million environment steps per seed",
        },
    )
    print(f"Results written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
