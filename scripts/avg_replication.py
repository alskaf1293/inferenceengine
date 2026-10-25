"""Action Value Gradient (AVG) learner and software experiments.

The paper's selected Walker2d configuration and online update are implemented
here as a separate experiment; this does not replace inference_engine.py.
Paper: https://arxiv.org/abs/2411.15370
Authors' reference: https://github.com/gauthamvasan/avg
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
import numpy as np
import torch
import math
from collections import Counter
from torch.nn import functional as F
from torch.distributions import MultivariateNormal
import time
import csv

import shutil
import sys
import traceback
from dataclasses import asdict, dataclass

from torch import nn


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


def trace_tensor(trace: dict[str, Any] | None, name: str, value: torch.Tensor) -> torch.Tensor:
    """Observe an existing computation without changing its value or gradient."""
    if trace is not None:
        trace[name] = {"value": value.detach().cpu().clone(), "requires_grad": value.requires_grad}
        if value.requires_grad:
            def save_gradient(gradient: torch.Tensor) -> None:
                trace[name]["gradient"] = gradient.detach().cpu().clone()
            value.register_hook(save_gradient)
    return value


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

    def forward(self, obs: torch.Tensor, trace: dict[str, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        obs = trace_tensor(trace, "observation", obs)
        features = obs
        for index, layer in enumerate(self.features):
            features = trace_tensor(trace, f"features_{index}", layer(features))
        trace_tensor(trace, "features", features)
        norm = torch.linalg.vector_norm(features, dim=1, keepdim=True).clamp_min(1e-8)
        trace_tensor(trace, "feature_norm", norm)
        features = features / norm
        trace_tensor(trace, "normalized_features", features)
        mean = self.mean(features)
        trace_tensor(trace, "mean", mean)
        log_std = torch.clamp(self.log_std(features), min=-20.0, max=2.0)
        trace_tensor(trace, "clamped_log_variance", log_std)

        # Match the reference implementation's MultivariateNormal covariance.
        distribution = MultivariateNormal(mean, covariance_matrix=torch.diag_embed(log_std.exp()))
        trace_tensor(trace, "covariance", distribution.covariance_matrix)
        trace_tensor(trace, "scale_tril", distribution.scale_tril)
        if trace is not None and obs.device.type == "cpu":
            trace["sample_rng_state"] = torch.get_rng_state().clone()
            generator = torch.Generator(device="cpu")
            generator.set_state(trace["sample_rng_state"])
            trace["standard_normal"] = torch.empty_like(mean).normal_(generator=generator)
        pre_tanh_action = distribution.rsample()
        trace_tensor(trace, "pre_tanh_action", pre_tanh_action)
        if trace is not None:
            # Observational reconstruction; exact sampling replay uses saved RNG state.
            trace["reconstructed_standard_normal"] = torch.linalg.solve_triangular(
                distribution.scale_tril.detach(),
                (pre_tanh_action - mean).detach().unsqueeze(-1), upper=False,
            ).squeeze(-1).cpu().clone()
        log_prob = distribution.log_prob(pre_tanh_action)
        trace_tensor(trace, "gaussian_log_prob", log_prob)
        log_prob -= (
            2.0
            * (
                math.log(2.0)
                - pre_tanh_action
                - F.softplus(-2.0 * pre_tanh_action)
            )
        ).sum(dim=1)
        action = torch.tanh(pre_tanh_action)
        trace_tensor(trace, "action", action)
        trace_tensor(trace, "log_prob", log_prob)
        return action, log_prob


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

    def forward(self, obs: torch.Tensor, action: torch.Tensor, trace: dict[str, Any] | None = None) -> torch.Tensor:
        inputs = trace_tensor(trace, "inputs", torch.cat((obs, action), dim=1))
        features = inputs
        for index, layer in enumerate(self.features):
            features = trace_tensor(trace, f"features_{index}", layer(features))
        trace_tensor(trace, "features", features)
        norm = torch.linalg.vector_norm(features, dim=1, keepdim=True).clamp_min(1e-8)
        trace_tensor(trace, "feature_norm", norm)
        features = features / norm
        trace_tensor(trace, "normalized_features", features)
        value = self.value(features).view(-1)
        trace_tensor(trace, "value", value)
        return value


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

    def act(self, observation: np.ndarray, trace: dict[str, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).view(1, -1)
        return self.actor(obs, trace=trace)

    def update(
        self,
        observation: np.ndarray,
        action: torch.Tensor,
        next_observation: np.ndarray,
        reward: float,
        terminated: bool,
        log_prob: torch.Tensor,
        trace: dict[str, Any] | None = None,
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

        def section(name: str) -> dict[str, Any] | None:
            if trace is None:
                return None
            trace[name] = {}
            return trace[name]

        current_q = self.critic(obs, action.detach(), trace=section("critic_current"))
        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_obs, trace=section("actor_next"))
            next_q = self.critic(next_obs, next_action, trace=section("critic_next"))
            next_value = next_q - self.config.alpha * next_log_prob
        trace_tensor(trace, "next_value", next_value)

        td_error = (
            reward
            + (0.0 if terminated else self.config.gamma) * next_value
            - current_q
        )
        critic_loss = (td_error / self.td_scaler.sigma).square()
        trace_tensor(trace, "td_error", td_error)
        trace_tensor(trace, "critic_loss", critic_loss)
        if trace is not None:
            trace["td_sigma"] = self.td_scaler.sigma
            trace["entropy_adjusted_reward"] = entropy_adjusted_reward

        policy_loss = self.config.alpha * log_prob - self.critic(obs, action, trace=section("critic_policy"))
        trace_tensor(trace, "policy_loss", policy_loss)
        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        if trace is not None:
            trace["actor_gradients"] = {name: p.grad.detach().cpu().clone() if p.grad is not None else None for name, p in self.actor.named_parameters()}
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if trace is not None:
            trace["critic_gradients"] = {name: p.grad.detach().cpu().clone() if p.grad is not None else None for name, p in self.critic.named_parameters()}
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
        description="Run AVG on Walker2d-v4 using the paper's selected hyperparameters.",
        epilog="Pendulum: --pendulum --help; plots: --pendulum-report RUN_DIRECTORY; older fixed-scale protocol: --pendulum-legacy --help."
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
    if "--avg-tool" in sys.argv:
        raise SystemExit(run_avg_software_tool())
    if '--pendulum' in sys.argv:
        sys.argv.remove('--pendulum')
        raise SystemExit(pendulum_main())
    if '--pendulum-legacy' in sys.argv:
        sys.argv.remove('--pendulum-legacy')
        raise SystemExit(pendulum_legacy_main())
    if '--pendulum-report' in sys.argv:
        parser = argparse.ArgumentParser(description='Plot and summarize a completed AVG pendulum run.')
        parser.add_argument('--pendulum-report', type=Path, required=True, metavar='RUN_DIRECTORY')
        print(json.dumps(report_pendulum(parser.parse_args().pendulum_report), indent=2))
        return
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


# Pendulum software experiments share the AVG implementation and entry point.
ROOT = Path(__file__).resolve().parents[1]

class DiagonalActor(Actor):
    """Analytic diagonal Gaussian; avoids generic covariance factorization.

    Same log-variance convention and reparameterized objective as Actor.
    Explicit noise is supported for independent native-distribution tests.
    """
    def forward(self, obs, trace=None, noise=None):
        if trace is not None:raise ValueError('Use original Actor for instrumentation')
        h=self.features(obs);h=h/torch.linalg.vector_norm(h,dim=1,keepdim=True).clamp_min(1e-8)
        mean=self.mean(h);lv=self.log_std(h).clamp(-20,2)
        eps=torch.randn_like(mean) if noise is None else noise
        z=mean+lv.exp().sqrt()*eps
        lp=(-.5*(eps.square()+lv+math.log(2*math.pi))).sum(dim=1)
        lp-=(2*(math.log(2)-z-F.softplus(-2*z))).sum(dim=1)
        return z.tanh(),lp

    def mean_action(self, obs):
        h=self.features(obs);h=h/torch.linalg.vector_norm(h,dim=1,keepdim=True).clamp_min(1e-8)
        return self.mean(h).tanh()


class TinyAVG(AVG):
    def __init__(self, config):
        self.config=config;self.device=torch.device('cpu')
        self.actor=DiagonalActor(config.obs_dim,config.action_dim,config.hidden_units)
        self.critic=Critic(config.obs_dim,config.action_dim,config.hidden_units)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=config.actor_lr,betas=(0.,config.beta2))
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=config.critic_lr,betas=(0.,config.beta2))
        self.td_scaler=TDErrorScaler();self.episode_return=0.


def pendulum_observation(raw):
    result=np.asarray(raw,dtype=np.float32).copy();result[2]/=8.
    return result


def make_pendulum_env(task='swingup'):
    import gymnasium as gym
    class UprightBalance(gym.Wrapper):
        """Explicit smaller task: same pendulum physics, local resets/fall boundary."""
        def reset(self,**kwargs):
            return self.env.reset(**{**kwargs,'options':{'x_init':.1,'y_init':.1}})

        def step(self,action):
            obs,_,terminated,truncated,info=self.env.step(action)
            theta=math.atan2(float(obs[1]),float(obs[0]));velocity=float(obs[2])
            fallen=abs(theta)>.5
            reward=-5. if fallen else 1.-theta**2-.05*velocity**2-.001*float(action[0])**2
            return obs,reward,bool(terminated or fallen),truncated,info
    env=gym.make('Pendulum-v1')
    return UprightBalance(env) if task=='balance' else env


def evaluate_pendulum_legacy(actor, seeds, *, record=False,task='swingup'):
    env=make_pendulum_env(task);returns=[];lengths=[];trajectory=[]
    with torch.no_grad():
        for seed in seeds:
            raw,_=env.reset(seed=int(seed));total=0.
            for step in range(200):
                obs=pendulum_observation(raw)
                a=float(actor.mean_action(torch.tensor(obs).reshape(1,-1))[0,0])
                nxt,r,term,trunc,_=env.step(np.array([2*a],dtype=np.float32));total+=r
                if record:trajectory.append({'episode_seed':int(seed),'step':step,'observation':raw.tolist(),
                                              'action':a,'reward':float(r),'next_observation':nxt.tolist()})
                raw=nxt
                if term or trunc:break
            returns.append(total)
            lengths.append(step+1)
    env.close()
    return {'returns':returns,'lengths':lengths,'mean':float(np.mean(returns)),'std':float(np.std(returns)),
            **({'trajectory':trajectory} if record else {})}


def save_pendulum_legacy_checkpoint(path, agent, step, seed):
    torch.save({'schema':'avg-pendulum-demo-v1','config':asdict(agent.config),'step':step,'seed':seed,
                'actor':agent.actor.state_dict(),'critic':agent.critic.state_dict(),
                'actor_optimizer':agent.actor_optimizer.state_dict(),'critic_optimizer':agent.critic_optimizer.state_dict(),
                'td_scaler':{name:{'count':int(getattr(agent.td_scaler,name).count),
                                  'mean':float(getattr(agent.td_scaler,name).mean),
                                  'm2':float(getattr(agent.td_scaler,name).m2)}
                             for name in ('reward','discount','return_squared')},
                'episode_return':agent.episode_return,'torch_rng':torch.get_rng_state()},path)


def run_pendulum_legacy(output,*,seeds=(7,11,19),steps=20000,eval_every=5000,hidden=3,actor_lr=3e-4,critic_lr=.0021,
        alpha=.03,gamma=.99,reward_scale=.1,eval_seed_start=10000,task='swingup'):
    import gymnasium as gym
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists():raise FileExistsError('Choose a fresh output directory')
    torch.set_num_threads(1)
    config=AVGConfig(obs_dim=3,action_dim=1,hidden_units=hidden,actor_lr=actor_lr,critic_lr=critic_lr,alpha=alpha,gamma=gamma)
    minimum_improvement=75. if task=='balance' else 200.
    seed_improvement=50. if task=='balance' else 200.
    minimum_return=150. if task=='balance' else -500.
    protocol={'schema':'avg-pendulum-learning-gate-v1','task':task,
              'environment':'standard Gymnasium Pendulum-v1' if task=='swingup' else 'Explicit UprightBalance wrapper on Pendulum-v1',
              'balance_definition':None if task=='swingup' else {'reset_angle_and_velocity':[-.1,.1],
                  'termination':'abs(theta) > .5 rad','reward':'-5 on fall; otherwise 1 - theta^2 - .05*velocity^2 - .001*torque^2',
                  'horizon':200,'physics':'Unmodified Gymnasium Pendulum-v1'},
              'gymnasium':gym.__version__,'torch':torch.__version__,'numpy':np.__version__,
              'config':asdict(config),'training_seeds':list(seeds),'steps_per_seed':steps,'evaluation_every':eval_every,
              'evaluation_seeds':list(range(eval_seed_start,eval_seed_start+10)),'evaluation':'200-step deterministic mean actions; no learning',
              'baseline':'Frozen initial actor on identical evaluation seeds',
              'observation':'[cos(theta), sin(theta), angular_velocity / 8] (fixed scaling)',
              'action':'2*tanh(sample), physical torque [-2,2]','training_reward_scale':reward_scale,
              'termination':'Only true termination suppresses bootstrap; time-limit truncation resets environment only',
              'optimizer':'Separate Adam, betas=(0,.999), one update per transition; no replay or target networks',
              'gate':{'minimum_seed_count':3,'minimum_fraction_improved':2/3,'per_seed_improvement':seed_improvement,
                      'minimum_mean_paired_improvement':minimum_improvement,'minimum_final_mean_return':minimum_return},
              'claim':'Demonstration threshold, not the Pendulum solved threshold or RTL evidence',
              'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__).resolve(),)}}
    sources=output/'sources';sources.mkdir()
    for path in (Path(__file__).resolve(),):
        shutil.copyfile(path,sources/path.name)
    import inspect
    from gymnasium.envs.classic_control.pendulum import PendulumEnv
    shutil.copyfile(inspect.getfile(PendulumEnv),sources/'gymnasium_pendulum.py')
    protocol['archived_source_sha256']={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    results=[];start=time.monotonic()
    for seed in seeds:
        torch.manual_seed(seed);np.random.seed(seed);agent=TinyAVG(config)
        directory=output/f'seed_{seed}';directory.mkdir()
        save_pendulum_legacy_checkpoint(directory/'initial.pt',agent,0,seed)
        initial=evaluate_pendulum_legacy(agent.actor,protocol['evaluation_seeds'],task=task)
        (directory/'baseline.json').write_text(json.dumps(initial,indent=2)+'\n')
        env=make_pendulum_env(task);raw,_=env.reset(seed=seed);obs=pendulum_observation(raw)
        history=[{'step':0,'evaluation':initial}];episode_return=0.;episode=0;updates=0
        print(json.dumps({'seed':seed,'step':0,'evaluation_mean':initial['mean']}),flush=True)
        with (directory/'training.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['step','episode','reward','episode_return','truncated','terminated','sigma']);writer.writeheader()
            try:
                for step in range(1,steps+1):
                    action,lp=agent.act(obs);a=action.detach().numpy().reshape(-1)
                    nxt,r,term,trunc,_=env.step(2*a);nobs=pendulum_observation(nxt)
                    agent.update(obs,action,nobs,float(r)*reward_scale,term,lp);updates+=1
                    episode_return+=float(r)
                    writer.writerow({'step':step,'episode':episode,'reward':r,'episode_return':episode_return,
                                     'truncated':trunc,'terminated':term,'sigma':agent.td_scaler.sigma})
                    if step%1000==0:
                        for role in ('actor','critic'):
                            for p in getattr(agent,role).parameters():
                                if not torch.isfinite(p).all():raise FloatingPointError(f'Nonfinite {role} state')
                    if term or trunc:raw,_=env.reset();obs=pendulum_observation(raw);episode+=1;episode_return=0.
                    else:obs=nobs
                    if step%eval_every==0 or step==steps:
                        evaluation=evaluate_pendulum_legacy(agent.actor,protocol['evaluation_seeds'],task=task)
                        history.append({'step':step,'evaluation':evaluation})
                        save_pendulum_legacy_checkpoint(directory/f'step_{step}.pt',agent,step,seed)
                        (directory/'evaluations.json').write_text(json.dumps(history,indent=2)+'\n')
                        f.flush();print(json.dumps({'seed':seed,'step':step,'evaluation_mean':evaluation['mean'],
                                                   'elapsed_seconds':round(time.monotonic()-start,1)}),flush=True)
                final=history[-1]['evaluation'];results.append({'seed':seed,'updates':updates,'initial':initial,'final':final,
                                                               'improvement':final['mean']-initial['mean'],'history':history})
            finally:env.close()
    fraction=sum(r['improvement']>=seed_improvement for r in results)/len(results)
    improvement=float(np.mean([r['improvement'] for r in results]));mean=float(np.mean([r['final']['mean'] for r in results]))
    passed=len(results)>=3 and fraction>=2/3 and improvement>=minimum_improvement and mean>=minimum_return
    audit={'schema':'avg-pendulum-learning-result-v1','passed':passed,'seeds':results,
           'fraction_improved':fraction,'mean_paired_improvement':improvement,'mean_final_return':mean,
           'elapsed_seconds':time.monotonic()-start,'scope':'Float32 software behavioral gate; no RTL learning claim',
           'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()}
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');return audit


def pendulum_legacy_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'runs/avg_pendulum_demo')
    p.add_argument('--seeds',type=int,nargs='+',default=[7,11,19]);p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--eval-every',type=int,default=5000);p.add_argument('--hidden',type=int,default=3)
    p.add_argument('--actor-lr',type=float,default=3e-4);p.add_argument('--critic-lr',type=float,default=.0021)
    p.add_argument('--alpha',type=float,default=.03);p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--reward-scale',type=float,default=.1);p.add_argument('--eval-seed-start',type=int,default=10000)
    p.add_argument('--task',choices=['swingup','balance'],default='swingup')
    a=p.parse_args()
    if min(a.steps,a.eval_every,a.hidden)<1:p.error('Require positive steps, evaluation interval and hidden width')
    report=run_pendulum_legacy(a.output,seeds=a.seeds,steps=a.steps,eval_every=a.eval_every,hidden=a.hidden,actor_lr=a.actor_lr,
               critic_lr=a.critic_lr,alpha=a.alpha,gamma=a.gamma,reward_scale=a.reward_scale,eval_seed_start=a.eval_seed_start,task=a.task)
    print(json.dumps({k:v for k,v in report.items() if k!='seeds'},indent=2))
    return 0 if report['passed'] else 1


def pendulum_rms_state(wrapper):
    return {'mean':np.asarray(wrapper.obs_rms.mean).copy(),'var':np.asarray(wrapper.obs_rms.var).copy(),
            'count':float(wrapper.obs_rms.count),'epsilon':float(wrapper.epsilon)}


def normalize_pendulum(raw,stats):
    return np.asarray((np.asarray(raw)-stats['mean'])/np.sqrt(stats['var']+stats['epsilon']),dtype=np.float32)


def evaluate_pendulum(actor,stats,seeds,*,record=False,task="swingup"):
    env=make_pendulum_env(task);returns=[];lengths=[];terminations=[];trajectory=[]
    rng=torch.get_rng_state().clone()
    try:
        with torch.no_grad():
            for seed in seeds:
                raw,_=env.reset(seed=int(seed));total=0.
                for step in range(200):
                    obs=normalize_pendulum(raw,stats)
                    action=float(actor.mean_action(torch.as_tensor(obs).reshape(1,-1))[0,0])
                    nxt,reward,term,trunc,_=env.step(np.asarray([2*action],dtype=np.float32));total+=float(reward)
                    if record:trajectory.append({'episode_seed':int(seed),'step':step,'observation':raw.tolist(),
                        'action':action,'reward':float(reward),'next_observation':nxt.tolist()})
                    raw=nxt
                    if term or trunc:break
                returns.append(total);lengths.append(step+1);terminations.append(bool(term))
        if not torch.equal(rng,torch.get_rng_state()):raise AssertionError('Evaluation changed training RNG')
    finally:env.close()
    return {'mean':float(np.mean(returns)),'std':float(np.std(returns)),'returns':returns,'lengths':lengths,'terminations':terminations,
            **({'trajectory':trajectory} if record else {})}


def save_pendulum_checkpoint(path,agent,env,step,seed):
    torch.save({'schema':'avg-normalized-pendulum-checkpoint-v1','config':asdict(agent.config),'step':step,'seed':seed,
        'actor':agent.actor.state_dict(),'critic':agent.critic.state_dict(),
        'actor_optimizer':agent.actor_optimizer.state_dict(),'critic_optimizer':agent.critic_optimizer.state_dict(),
        'normalization':{k:torch.as_tensor(v) for k,v in pendulum_rms_state(env).items()},
        'td_scaler':{name:{'count':int(getattr(agent.td_scaler,name).count),'mean':float(getattr(agent.td_scaler,name).mean),
                          'm2':float(getattr(agent.td_scaler,name).m2)} for name in ('reward','discount','return_squared')},
        'episode_return':agent.episode_return,'torch_rng':torch.get_rng_state()},path)


def pendulum_seed_gate(history,fresh,task="swingup"):
    final_threshold=190. if task=="balance" else -250.
    retention_threshold=180. if task=="balance" else -300.
    last=history[-3:]
    return (len(last)==3 and all(r['step']>0 and r['evaluation']['mean']>=retention_threshold for r in last)
            and history[-1]['evaluation']['mean']>=final_threshold and fresh['mean']>=final_threshold)


def pendulum_deployment_gate(history,consecutive=3):
    """Predeclared acquisition rule: three full balancing evaluations in a row."""
    last=history[-consecutive:]
    return len(last)==consecutive and all(
        row['step']>0 and row['evaluation']['mean']>=180.
        and bool(row['evaluation']['lengths']) and all(n==200 for n in row['evaluation']['lengths'])
        and not any(row['evaluation'].get('terminations', []))
        for row in last)


def run_pendulum(output,*,seeds=(7,),steps=60000,eval_every=10000,hidden=256,actor_lr=.001,critic_lr=.003,alpha=.03,
        gamma=.99,eval_seed_start=10000,eval_episodes=10,fresh_seed_start=20000,fresh_episodes=50,task="swingup",
        lr_decay=1.,lr_decay_every=10000,stop_when_balanced=False):
    import gymnasium as gym
    from gymnasium.wrappers import NormalizeObservation
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists():raise FileExistsError('Choose a fresh output directory')
    torch.set_num_threads(1)
    config=AVGConfig(obs_dim=3,action_dim=1,hidden_units=hidden,actor_lr=actor_lr,critic_lr=critic_lr,alpha=alpha,gamma=gamma)
    protocol={'schema':'avg-normalized-pendulum-v1','environment':'Unmodified Gymnasium Pendulum-v1' if task=='swingup' else 'Explicit UprightBalance on Pendulum-v1',
        'task':task,'config':asdict(config),
        'versions':{'gymnasium':gym.__version__,'numpy':np.__version__,'torch':torch.__version__},
        'training_seeds':list(seeds),'steps_per_seed':steps,'evaluation_every':eval_every,
        'deployment':{'stop_when_balanced':stop_when_balanced,'rule':'Stop at first three consecutive checkpoints with mean >=180 and every evaluation episode lasting 200 steps; freeze actor and observation statistics',
                      'fresh_gate':'Every fresh episode lasts 200 steps and mean >=180; all five training seeds must pass'},
        'learning_rate_schedule':{'factor':lr_decay,'every_steps':lr_decay_every,
            'rule':'Before update t, multiply initial actor and critic rates by factor ** ((t-1)//every_steps)'},
        'evaluation_seeds':list(range(eval_seed_start,eval_seed_start+eval_episodes)),
        'fresh_final_evaluation_seeds':list(range(fresh_seed_start,fresh_seed_start+fresh_episodes)),
        'observation':'Gymnasium NormalizeObservation, online running mean/variance; evaluation uses frozen copied statistics',
        'action':'2 * normalized tanh action; torque [-2,2]','reward':'Original raw Pendulum reward, no shaping or rescaling' if task=='swingup' else 'Original UprightBalance reward, no extra rescaling',
        'balance_definition':None if task=='swingup' else {'reset_angle_and_velocity':[-.1,.1],'fall_boundary':.5,'fall_reward':-5.,
            'upright_reward':'1 - theta^2 - .05*velocity^2 - .001*torque^2'},
        'termination':'200-step time limit retains bootstrap; balance additionally terminates on falling' if task=='balance' else 'Original 200-step time limit; truncation retains bootstrap',
        'update':'Original AVG.update, analytic actor verified against original native distribution; separate Adam betas (0,.999)',
        'gate':{'mode':'deployment' if stop_when_balanced else 'continued_learning_score',
                'minimum_seeds':5,'every_seed_final_mean_at_least':180. if stop_when_balanced else (190. if task=='balance' else -250.),
                'every_seed_fresh_final_mean_at_least':180. if stop_when_balanced else (190. if task=='balance' else -250.),
                'every_fresh_episode_must_last_200_steps':stop_when_balanced,
                'every_seed_last_three_checkpoint_means_at_least':180. if task=='balance' else -300.},
        'scope':'Software baseline; Pendulum-specific hyperparameters, not a published Pendulum reproduction or RTL result'}
    sources=output/'sources';sources.mkdir()
    for name in ('avg_replication.py',):
        shutil.copyfile(ROOT/'scripts'/name,sources/name)
    import inspect
    from gymnasium.envs.classic_control.pendulum import PendulumEnv
    for cls,name in [(PendulumEnv,'gymnasium_pendulum.py'),(NormalizeObservation,'gymnasium_normalize_observation.py')]:
        shutil.copyfile(inspect.getfile(cls),sources/name)
    protocol['source_sha256']={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    start=time.monotonic();results=[];failure=None
    try:
        for seed in seeds:
            torch.manual_seed(seed);agent=TinyAVG(config);env=NormalizeObservation(make_pendulum_env(task))
            directory=output/f'seed_{seed}';directory.mkdir()
            history=[];episode_return=0.;episodes=[];completed=0
            initial=evaluate_pendulum(agent.actor,pendulum_rms_state(env),protocol['evaluation_seeds'],task=task)
            history.append({'step':0,'evaluation':initial});save_pendulum_checkpoint(directory/'initial.pt',agent,env,0,seed)
            print(json.dumps({'seed':seed,'step':0,'mean':initial['mean']}),flush=True)
            obs,_=env.reset(seed=seed)
            try:
                with (directory/'episodes.jsonl').open('w') as log:
                    for step in range(1,steps+1):
                        factor=lr_decay**((step-1)//lr_decay_every)
                        agent.actor_optimizer.param_groups[0]['lr']=actor_lr*factor
                        agent.critic_optimizer.param_groups[0]['lr']=critic_lr*factor
                        action,lp=agent.act(obs)
                        nxt,reward,term,trunc,_=env.step(2*action.detach().numpy().reshape(-1))
                        agent.update(obs,action,nxt,float(reward),term,lp);completed=step;episode_return+=float(reward)
                        if term or trunc:
                            row={'step':step,'episode_return':episode_return,'terminated':bool(term),'truncated':bool(trunc)}
                            log.write(json.dumps(row)+'\n');episodes.append(row);episode_return=0.;obs,_=env.reset()
                        else:obs=nxt
                        if step%1000==0:
                            for role in ('actor','critic'):
                                for parameter in getattr(agent,role).parameters():
                                    if not torch.isfinite(parameter).all():raise FloatingPointError(f'Nonfinite {role} state at {step}')
                        if step%eval_every==0 or step==steps:
                            stats=pendulum_rms_state(env);evaluation=evaluate_pendulum(agent.actor,stats,protocol['evaluation_seeds'],task=task)
                            history.append({'step':step,'evaluation':evaluation})
                            save_pendulum_checkpoint(directory/f'step_{step}.pt',agent,env,step,seed)
                            (directory/'evaluations.json').write_text(json.dumps(history,indent=2)+'\n');log.flush()
                            print(json.dumps({'seed':seed,'step':step,'mean':evaluation['mean'],'elapsed_seconds':round(time.monotonic()-start,1)}),flush=True)
                            if stop_when_balanced and pendulum_deployment_gate(history):break
                final=evaluate_pendulum(agent.actor,pendulum_rms_state(env),protocol['fresh_final_evaluation_seeds'],record=True,task=task)
                (directory/'fresh_final.json').write_text(json.dumps(final)+'\n')
                baseline_actor=TinyAVG(config).actor
                baseline_actor.load_state_dict(torch.load(directory/'initial.pt',weights_only=True)['actor'])
                # Also test the frozen initial actor through the learned normalizer.
                frozen=evaluate_pendulum(baseline_actor,pendulum_rms_state(env),protocol['fresh_final_evaluation_seeds'],task=task)
                (directory/'frozen_initial_with_final_normalizer.json').write_text(json.dumps(frozen,indent=2)+'\n')
                passed=(pendulum_deployment_gate(history) and final['mean']>=180. and all(n==200 for n in final['lengths']) and not any(final['terminations'])) if stop_when_balanced else pendulum_seed_gate(history,final,task)
                results.append({'seed':seed,'steps':completed,'passed':passed,'initial':initial,
                    'final':history[-1]['evaluation'],'fresh_final':{k:v for k,v in final.items() if k!='trajectory'},
                    'frozen_initial_with_final_normalizer':frozen,'history':history})
            finally:env.close()
    except Exception as error:
        failure={'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()}
    audit={'schema':'avg-normalized-pendulum-result-v1','passed':not failure and len(results)>=5 and all(r['passed'] for r in results),
        'integration_passed':failure is None,'failure':failure,'seeds':results,'elapsed_seconds':time.monotonic()-start,
        'mean_final_return':float(np.mean([r['final']['mean'] for r in results])) if results else None,
        'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()}
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');return audit


def pendulum_main():
    p=argparse.ArgumentParser(description='Train and evaluate normalized AVG on Pendulum.');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[7]);p.add_argument('--steps',type=int,default=60000)
    p.add_argument('--eval-every',type=int,default=10000);p.add_argument('--hidden',type=int,default=256)
    p.add_argument('--actor-lr',type=float,default=.001);p.add_argument('--critic-lr',type=float,default=.003)
    p.add_argument('--alpha',type=float,default=.03);p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--eval-seed-start',type=int,default=10000);p.add_argument('--eval-episodes',type=int,default=10)
    p.add_argument('--fresh-seed-start',type=int,default=20000);p.add_argument('--fresh-episodes',type=int,default=50)
    p.add_argument('--task',choices=['swingup','balance'],default='swingup')
    p.add_argument('--lr-decay',type=float,default=1.);p.add_argument('--lr-decay-every',type=int,default=10000)
    p.add_argument('--stop-when-balanced',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.eval_every,a.hidden,a.eval_episodes,a.fresh_episodes,a.lr_decay_every)<1:p.error('Sizes and intervals must be positive')
    if not 0<a.lr_decay<=1:p.error('Learning rate decay must be in (0, 1]')
    if a.stop_when_balanced and a.task!='balance':p.error('The balancing deployment rule requires --task balance')
    r=run_pendulum(a.output,seeds=a.seeds,steps=a.steps,eval_every=a.eval_every,hidden=a.hidden,actor_lr=a.actor_lr,critic_lr=a.critic_lr,
          alpha=a.alpha,gamma=a.gamma,eval_seed_start=a.eval_seed_start,eval_episodes=a.eval_episodes,
          fresh_seed_start=a.fresh_seed_start,fresh_episodes=a.fresh_episodes,task=a.task,
          lr_decay=a.lr_decay,lr_decay_every=a.lr_decay_every,stop_when_balanced=a.stop_when_balanced)
    print(json.dumps({k:v for k,v in r.items() if k!='seeds'},indent=2));return 0 if r['passed'] else 1


def report_pendulum(directory):
    from collections import Counter
    import os
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'avg-demo-matplotlib'))
    os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'avg-demo-font-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(directory)
    audit = json.loads((directory/'audit.json').read_text())
    protocol = json.loads((directory/'protocol.json').read_text())
    rows = []
    backend = audit.get('backend', 'software')
    final_normalizer_control = all('frozen_initial_with_final_normalizer' in r for r in audit['seeds'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for row in audit['seeds']:
        history = row['history']
        axes[0].plot([h['step'] for h in history], [h['evaluation']['mean'] for h in history],
                     'o-', markersize=4, label=str(row['seed']))
        fresh = json.loads((directory/f"seed_{row['seed']}"/'fresh_final.json').read_text())
        lengths = Counter(r['episode_seed'] for r in fresh['trajectory'])
        falls = {r['episode_seed'] for r in fresh['trajectory']
                 if protocol['task']=='balance' and abs(math.atan2(r['next_observation'][1], r['next_observation'][0]))>.5}
        rows.append({'seed':row['seed'], 'updates':row['steps'], 'declared_gate_passed':row['passed'],
                     'fresh_mean':fresh['mean'], 'fresh_worst_return':min(fresh['returns']),
                     'full_200_step_episodes':sum(v == 200 for v in lengths.values()),
                     'fresh_episodes':len(lengths), 'shortest_episode':min(lengths.values()),
                     'episodes_with_a_fall':len(falls) if protocol['task']=='balance' else None,
                     'frozen_initial_mean':row.get('frozen_initial_with_final_normalizer',row['initial'])['mean']})
    threshold = protocol['gate']['every_seed_final_mean_at_least']
    axes[0].axhline(threshold, ls='--', color='#777', linewidth=1)
    axes[0].set(title='All training seeds and declared checkpoints', xlabel='Online AVG updates',
                ylabel='Mean evaluation return')
    axes[0].legend(title='Training seed', fontsize=8)
    x = list(range(len(rows)))
    axes[1].bar([i-.18 for i in x], [r['frozen_initial_mean'] for r in rows], .36,
                label='Frozen initial actor, final normalizer' if final_normalizer_control else 'Initial actor, initial normalizer', color='#9ba5b5')
    axes[1].bar([i+.18 for i in x], [r['fresh_mean'] for r in rows], .36,
                label='Learned actor, frozen final normalizer', color='#1769aa')
    axes[1].set(title='Fresh final evaluation episodes', xlabel='Training seed', ylabel='Mean return',
                xticks=x, xticklabels=[str(r['seed']) for r in rows])
    axes[1].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.18))
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
        if protocol['task'] == 'balance':
            ax.set_ylim(-10, 210)
    verdict = 'PASSED' if audit['passed'] else 'NOT PASSED'
    task = 'Local upright balance' if protocol['task'] == 'balance' else 'Standard Pendulum swing-up'
    mode = protocol.get('gate', {}).get('mode', 'continued_learning_score')
    label = 'train-and-deploy' if mode == 'deployment' else 'continued training'
    fig.suptitle(f"{task} | {protocol['config']['hidden_units']} units per hidden layer | {backend.upper()} {label}: {verdict}")
    fig.savefig(directory/'learning_summary.png', dpi=180)
    plt.close(fig)
    summary = {'task':protocol['environment'], 'gate_mode':mode, 'backend':backend, 'gate_passed':audit['passed'], 'seeds':rows,
               'baseline_normalization':'final' if final_normalizer_control else 'initial',
               'scope':('Recorded clocked RTL actions and learning; host physics, normalization and noise; functional simulation only' if backend=='rtl' else 'Autonomous integer-model learning, no RTL claim' if backend=='integer' else protocol.get('scope','Recorded software evaluations; not indefinite training stability')),
               'audit_sha256':hashlib.sha256((directory/'audit.json').read_bytes()).hexdigest(),
               'protocol_sha256':hashlib.sha256((directory/'protocol.json').read_bytes()).hexdigest(),
               'plot_sha256':hashlib.sha256((directory/'learning_summary.png').read_bytes()).hexdigest(),
               'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (directory/'behavior_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary





# Consolidated AVG tools.
def avg_capture_freeze(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: avg_capture_freeze(item) for (key, item) in value.items()}
    if isinstance(value, (tuple, list)):
        return [avg_capture_freeze(item) for item in value]
    return copy.deepcopy(value)

def avg_capture_snapshot(agent: AVG) -> dict[str, Any]:
    return avg_capture_freeze({'actor': agent.actor.state_dict(), 'critic': agent.critic.state_dict(), 'actor_optimizer': agent.actor_optimizer.state_dict(), 'critic_optimizer': agent.critic_optimizer.state_dict(), 'parameter_gradients': {role: {name: parameter.grad for (name, parameter) in module.named_parameters()} for (role, module) in [('actor', agent.actor), ('critic', agent.critic)]}, 'td_scaler': {name: vars(getattr(agent.td_scaler, name)) for name in ('reward', 'discount', 'return_squared')}, 'episode_return': agent.episode_return})

def avg_capture_restore_scaler(scaler: Any, state: dict[str, Any]) -> None:
    """Preserve RunningStats' scalar promotion after its first update.

    With NumPy 1.x, division by the Python count promotes the initial float32
    scalars to float64. Casting populated state back to float32 loses history.
    Infer the runtime's promotion rule for serialized Python scalar values.
    """
    for (name, fields) in state.items():
        stats = getattr(scaler, name)
        stats.count = fields['count']
        scalar_type = np.asarray(np.float32(0.0) / 1).dtype.type if stats.count else np.float32
        stats.mean = scalar_type(fields['mean'])
        stats.m2 = scalar_type(fields['m2'])

def avg_capture_restore(config: dict[str, Any], state: dict[str, Any]) -> AVG:
    agent = AVG(AVGConfig(**config))
    for role in ('actor', 'critic'):
        module = getattr(agent, role)
        module.load_state_dict(state[role])
        getattr(agent, role + '_optimizer').load_state_dict(copy.deepcopy(state[role + '_optimizer']))
        for (name, parameter) in module.named_parameters():
            grad = state['parameter_gradients'][role][name]
            parameter.grad = None if grad is None else grad.clone()
    avg_capture_restore_scaler(agent.td_scaler, state['td_scaler'])
    agent.episode_return = state['episode_return']
    return agent

def avg_capture_compare(expected: Any, actual: Any, path: str='root') -> int:
    """Exact comparison, including dtype/shape and disconnected gradients."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or expected.dtype != actual.dtype or expected.shape != actual.shape:
            raise AssertionError(f'Tensor type/shape mismatch at {path}')
        if not torch.equal(expected, actual):
            raise AssertionError(f'Tensor value mismatch at {path}')
        if expected.is_floating_point() and (not torch.isfinite(expected).all()):
            raise AssertionError(f'Nonfinite tensor at {path}')
        return expected.numel()
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f'Key mismatch at {path}')
        return sum((avg_capture_compare(item, actual[key], f'{path}.{key}') for (key, item) in expected.items()))
    if isinstance(expected, list):
        if len(expected) != len(actual):
            raise AssertionError(f'Length mismatch at {path}')
        return sum((avg_capture_compare(item, other, f'{path}[{index}]') for (index, (item, other)) in enumerate(zip(expected, actual))))
    if expected != actual:
        raise AssertionError(f'Value mismatch at {path}: {expected!r} != {actual!r}')
    return 1

def avg_capture_execute(fixture: dict[str, Any], traced: bool) -> dict[str, Any]:
    agent = avg_capture_restore(fixture['config'], fixture['before'])
    transition = fixture['transition']
    torch.set_rng_state(fixture['rng_before_action'])
    actor_trace = {} if traced else None
    (action, log_prob) = agent.act(transition['observation'].numpy(), trace=actor_trace)
    rng_after_action = torch.get_rng_state().clone()
    update_trace = {} if traced else None
    agent.update(transition['observation'].numpy(), action, transition['next_observation'].numpy(), transition['reward'], transition['terminated'], log_prob, trace=update_trace)
    result = avg_capture_freeze({'action': action, 'log_prob': log_prob, 'rng_after_action': rng_after_action, 'rng_after_update': torch.get_rng_state(), 'actor_trace': actor_trace, 'update_trace': update_trace, 'after': avg_capture_snapshot(agent)})
    avg_capture_add_deltas(result, fixture['before'])
    return result

def avg_capture_add_deltas(result: dict[str, Any], before: dict[str, Any]) -> None:
    for role in ('actor', 'critic'):
        result['parameter_deltas_' + role] = {name: result['after'][role][name] - weight for (name, weight) in before[role].items()}

def avg_capture_verify(fixture: dict[str, Any]) -> dict[str, Any]:
    if fixture['schema'] != 'avg-single-update-v1':
        raise ValueError('Unsupported capture schema')
    count = avg_capture_compare(fixture['result'], avg_capture_execute(fixture, traced=True))
    plain = avg_capture_execute(fixture, traced=False)
    expected = {key: value for (key, value) in fixture['result'].items() if key not in ('actor_trace', 'update_trace')}
    avg_capture_compare(expected, {key: plain[key] for key in expected})
    for trace in (fixture['result']['actor_trace'], fixture['result']['update_trace']['actor_next']):
        reconstructed = trace['mean']['value'] + torch.matmul(trace['scale_tril']['value'], trace['standard_normal'].unsqueeze(-1)).squeeze(-1)
        avg_capture_compare(trace['pre_tanh_action']['value'], reconstructed, 'sample_reconstruction')
    return {'exact_replay': True, 'tracing_preserves_update': True, 'exact_noise_reconstruction': True, 'compared_values': count}

def avg_capture_normalization_state(wrapper: Any) -> dict[str, Any]:
    return avg_capture_freeze({'mean': wrapper.obs_rms.mean, 'variance': wrapper.obs_rms.var, 'count': wrapper.obs_rms.count, 'epsilon': wrapper.epsilon})

def avg_capture_capture(seed: int, synthetic: bool, terminated: bool) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = None
    try:
        if synthetic:
            rng = np.random.default_rng(seed)
            observation = rng.normal(size=17).astype(np.float32)
            next_observation = rng.normal(size=17).astype(np.float32)
            (reward, action_dim) = (1.0, 6)
            context = {'source': 'synthetic Walker-shaped diagnostic', 'truncated': False}
        else:
            (env, normalized) = _make_env(PAPER_CONFIG['env'])
            (observation, _) = env.reset(seed=seed)
            action_dim = int(np.prod(env.action_space.shape))
            context = {'source': PAPER_CONFIG['env'], 'normalization_before_step': avg_capture_normalization_state(normalized)}
            context['raw_observation'] = avg_capture_freeze(env.unwrapped._get_obs())
            context['qpos_before'] = avg_capture_freeze(env.unwrapped.data.qpos)
            context['qvel_before'] = avg_capture_freeze(env.unwrapped.data.qvel)
            context['mujoco_version'] = importlib.metadata.version('mujoco')
        agent = AVG(AVGConfig(obs_dim=int(observation.size), action_dim=action_dim))
        before = avg_capture_snapshot(agent)
        rng_before_action = torch.get_rng_state().clone()
        actor_trace: dict[str, Any] = {}
        (action, log_prob) = agent.act(observation, trace=actor_trace)
        rng_after_action = torch.get_rng_state().clone()
        environment_action = action.detach().cpu().numpy().reshape(-1)
        if env is not None:
            (next_observation, reward, terminated, truncated, _) = env.step(environment_action)
            context.update({'truncated': bool(truncated), 'normalization_after_step': avg_capture_normalization_state(normalized)})
            context['raw_next_observation'] = avg_capture_freeze(env.unwrapped._get_obs())
            context['qpos_after'] = avg_capture_freeze(env.unwrapped.data.qpos)
            context['qvel_after'] = avg_capture_freeze(env.unwrapped.data.qvel)
            context['bounded_environment_action'] = avg_capture_freeze(np.clip(environment_action, env.action_space.low, env.action_space.high))
        update_trace: dict[str, Any] = {}
        agent.update(observation, action, next_observation, float(reward), bool(terminated), log_prob, trace=update_trace)
        source = Path(__file__).with_name('avg_replication.py')
        fixture = avg_capture_freeze({'schema': 'avg-single-update-v1', 'seed': seed, 'purpose': 'First update from random initialization; diagnostic, not gait or PC/hardware evidence', 'config': asdict(agent.config), 'context': context, 'provenance': {'torch': str(torch.__version__), 'numpy': np.__version__, 'gymnasium': importlib.metadata.version('gymnasium'), 'avg_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'capture_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, 'before': before, 'rng_before_action': rng_before_action, 'transition': {'observation': observation, 'next_observation': next_observation, 'reward': float(reward), 'terminated': bool(terminated), 'environment_action': environment_action}, 'result': {'action': action, 'log_prob': log_prob, 'rng_after_action': rng_after_action, 'rng_after_update': torch.get_rng_state(), 'actor_trace': actor_trace, 'update_trace': update_trace, 'after': avg_capture_snapshot(agent)}})
        avg_capture_add_deltas(fixture['result'], before)
        return fixture
    finally:
        if env is not None:
            env.close()

def avg_capture_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/avg_capture'))
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--synthetic', action='store_true', help='Use explicitly synthetic Walker-shaped inputs without MuJoCo')
    parser.add_argument('--terminated', action='store_true', help='Synthetic terminal branch; requires --synthetic')
    parser.add_argument('--verify', type=Path, help='Replay an existing fixture instead of capturing')
    args = parser.parse_args()
    if args.terminated and (not args.synthetic):
        parser.error('--terminated requires --synthetic')
    torch.set_num_threads(1)
    if args.verify:
        fixture = torch.load(args.verify, map_location='cpu', weights_only=True)
    else:
        fixture = avg_capture_capture(args.seed, args.synthetic, args.terminated)
    report = avg_capture_verify(fixture)
    if not args.verify:
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / 'transition.pt'
        torch.save(fixture, path)
        avg_capture_compare(fixture, torch.load(path, map_location='cpu', weights_only=True))
        report.update({'fixture': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'source': fixture['context']['source'], 'seed': args.seed, 'config': fixture['config'], 'provenance': fixture['provenance'], 'purpose': fixture['purpose']})
        (args.output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

class avg_graph_UpdateGraph:
    """Topologically ordered operations, shared parameter sources, explicit stops."""

    def __init__(self, fixture: dict[str, Any]):
        self.fixture = fixture
        self.nodes: list[dict[str, Any]] = []
        self.values: dict[str, torch.Tensor] = {}
        self.checks: list[dict[str, Any]] = []
        self.scaler_state: dict[str, Any] = {}
        self.distributions: dict[int, MultivariateNormal] = {}

    def add(self, name: str, operation: str, inputs: list[str] | None=None, *, no_grad: bool=False, reference: str | None=None, **attributes: Any) -> str:
        if name in self.values:
            raise ValueError(f'Duplicate graph node: {name}')
        inputs = inputs or []
        args = [self.values[key] for key in inputs]
        with torch.set_grad_enabled(not no_grad):
            value = self.evaluate(operation, args, attributes)
        self.values[name] = value
        self.nodes.append({'id': name, 'operation': operation, 'inputs': inputs, 'attributes': attributes, 'no_grad': no_grad, 'shape': list(value.shape), 'dtype': str(value.dtype), 'requires_grad': value.requires_grad, 'reference': reference})
        if reference is not None:
            expected: Any = self.fixture
            for key in reference.split('/'):
                expected = expected[key]
            expected = torch.as_tensor(expected, dtype=value.dtype)
            torch.testing.assert_close(value.detach(), expected, rtol=1e-06, atol=1e-07)
            self.checks.append({'node': name, 'exact': torch.equal(value.detach(), expected), 'max_abs_error': float((value.detach() - expected).abs().max())})
        return name

    def evaluate(self, op: str, args: list[torch.Tensor], attr: dict[str, Any]) -> torch.Tensor:
        if op == 'parameter':
            return self.fixture['before'][attr['role']][attr['key']].clone().requires_grad_()
        if op == 'observation':
            return self.fixture['transition'][attr['key']].to(torch.float32).reshape(1, -1)
        if op == 'noise':
            trace = self.fixture['result']['actor_trace'] if attr['call'] == 'actor_current' else self.fixture['result']['update_trace']['actor_next']
            return trace['standard_normal'].clone()
        if op == 'affine':
            return F.linear(*args)
        if op == 'leaky_relu':
            return F.leaky_relu(args[0], negative_slope=attr['slope'])
        if op == 'l2_norm':
            return torch.linalg.vector_norm(args[0], dim=1, keepdim=True)
        if op == 'clamp_min':
            return args[0].clamp_min(attr['minimum'])
        if op == 'divide':
            return args[0] / args[1]
        if op == 'clamp':
            return args[0].clamp(attr['minimum'], attr['maximum'])
        if op == 'exp':
            return args[0].exp()
        if op == 'diag_embed':
            return torch.diag_embed(args[0])
        if op == 'distribution_scale_tril':
            distribution = MultivariateNormal(args[0], covariance_matrix=args[1])
            self.distributions[id(args[1])] = distribution
            return distribution.scale_tril
        if op == 'sample_affine':
            return args[0] + torch.matmul(args[1], args[2].unsqueeze(-1)).squeeze(-1)
        if op == 'gaussian_log_prob':
            return self.distributions[id(args[1])].log_prob(args[2])
        if op == 'tanh_correction':
            z = args[0]
            return (2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))).sum(dim=1)
        if op == 'subtract':
            return args[0] - args[1]
        if op == 'tanh':
            return args[0].tanh()
        if op == 'concat':
            return torch.cat(args, dim=1)
        if op == 'flatten':
            return args[0].view(-1)
        if op == 'stop_gradient':
            return args[0].detach()
        if op == 'entropy_value':
            return args[0] - self.fixture['config']['alpha'] * args[1]
        if op == 'td_error':
            transition = self.fixture['transition']
            discount = 0.0 if transition['terminated'] else self.fixture['config']['gamma']
            return transition['reward'] + discount * args[0] - args[1]
        if op == 'square':
            return args[0].square()
        if op == 'policy_loss':
            return self.fixture['config']['alpha'] * args[0] - args[1]
        if op == 'td_scale_update':
            scaler = TDErrorScaler()
            avg_capture_restore_scaler(scaler, self.fixture['before']['td_scaler'])
            transition = self.fixture['transition']
            config = self.fixture['config']
            adjusted = transition['reward'] - config['alpha'] * float(args[0].item())
            episode_return = self.fixture['before']['episode_return'] + adjusted
            scaler.update(adjusted, 0.0 if transition['terminated'] else config['gamma'], episode_return if transition['terminated'] else None)
            for name in ('reward', 'discount', 'return_squared'):
                fields = vars(getattr(scaler, name))
                self.scaler_state[name] = {key: value.item() if isinstance(value, np.generic) else value for (key, value) in fields.items()}
            avg_capture_compare(self.fixture['result']['after']['td_scaler'], self.scaler_state)
            avg_capture_compare(self.fixture['result']['after']['episode_return'], 0.0 if transition['terminated'] else episode_return)
            return torch.tensor(scaler.sigma, dtype=torch.float64)
        raise ValueError(f'Unsupported graph operation: {op}')

    def parameters(self, role: str) -> None:
        for key in self.fixture['before'][role]:
            self.add(f'{role}.{key}', 'parameter', role=role, key=key)

    def features(self, call: str, role: str, source: str, reference: str, no_grad: bool) -> str:
        value = source
        for index in (0, 2):
            value = self.add(f'{call}.features_{index}', 'affine', [value, f'{role}.features.{index}.weight', f'{role}.features.{index}.bias'], no_grad=no_grad, reference=f'{reference}/features_{index}/value')
            value = self.add(f'{call}.features_{index + 1}', 'leaky_relu', [value], slope=0.01, no_grad=no_grad, reference=f'{reference}/features_{index + 1}/value')
        norm = self.add(f'{call}.norm_raw', 'l2_norm', [value], no_grad=no_grad)
        norm = self.add(f'{call}.norm', 'clamp_min', [norm], minimum=1e-08, no_grad=no_grad, reference=f'{reference}/feature_norm/value')
        return self.add(f'{call}.normalized', 'divide', [value, norm], no_grad=no_grad, reference=f'{reference}/normalized_features/value')

    def actor(self, call: str, observation: str, no_grad: bool=False) -> tuple[str, str]:
        ref = 'result/actor_trace' if call == 'actor_current' else 'result/update_trace/actor_next'
        features = self.features(call, 'actor', observation, ref, no_grad)
        mean = self.add(f'{call}.mean', 'affine', [features, 'actor.mean.weight', 'actor.mean.bias'], no_grad=no_grad, reference=f'{ref}/mean/value')
        raw = self.add(f'{call}.log_variance_raw', 'affine', [features, 'actor.log_std.weight', 'actor.log_std.bias'], no_grad=no_grad)
        bounded = self.add(f'{call}.log_variance', 'clamp', [raw], minimum=-20.0, maximum=2.0, no_grad=no_grad, reference=f'{ref}/clamped_log_variance/value')
        variance = self.add(f'{call}.variance', 'exp', [bounded], no_grad=no_grad)
        covariance = self.add(f'{call}.covariance', 'diag_embed', [variance], no_grad=no_grad, reference=f'{ref}/covariance/value')
        scale = self.add(f'{call}.scale', 'distribution_scale_tril', [mean, covariance], no_grad=no_grad, reference=f'{ref}/scale_tril/value')
        noise = self.add(f'{call}.noise', 'noise', call=call, no_grad=True)
        z = self.add(f'{call}.pre_tanh', 'sample_affine', [mean, scale, noise], no_grad=no_grad, reference=f'{ref}/pre_tanh_action/value')
        gaussian = self.add(f'{call}.gaussian_log_prob', 'gaussian_log_prob', [mean, covariance, z], no_grad=no_grad, reference=f'{ref}/gaussian_log_prob/value')
        correction = self.add(f'{call}.correction', 'tanh_correction', [z], no_grad=no_grad)
        log_prob = self.add(f'{call}.log_prob', 'subtract', [gaussian, correction], no_grad=no_grad, reference=f'{ref}/log_prob/value')
        action = self.add(f'{call}.action', 'tanh', [z], no_grad=no_grad, reference=f'{ref}/action/value')
        return (action, log_prob)

    def critic(self, call: str, observation: str, action: str, no_grad: bool=False) -> str:
        ref = f'result/update_trace/{call}'
        inputs = self.add(f'{call}.inputs', 'concat', [observation, action], no_grad=no_grad, reference=f'{ref}/inputs/value')
        features = self.features(call, 'critic', inputs, ref, no_grad)
        value = self.add(f'{call}.output', 'affine', [features, 'critic.value.weight', 'critic.value.bias'], no_grad=no_grad)
        return self.add(f'{call}.value', 'flatten', [value], no_grad=no_grad, reference=f'{ref}/value/value')

    def build(self) -> None:
        self.parameters('actor')
        self.parameters('critic')
        obs = self.add('observation', 'observation', key='observation')
        next_obs = self.add('next_observation', 'observation', key='next_observation')
        (action, log_prob) = self.actor('actor_current', obs)
        detached_log_prob = self.add('scaler_log_prob', 'stop_gradient', [log_prob])
        sigma = self.add('td_sigma', 'td_scale_update', [detached_log_prob], no_grad=True, reference='result/update_trace/td_sigma')
        detached_action = self.add('critic_action', 'stop_gradient', [action])
        current_q = self.critic('critic_current', obs, detached_action)
        (next_action, next_log_prob) = self.actor('actor_next', next_obs, no_grad=True)
        next_q = self.critic('critic_next', next_obs, next_action, no_grad=True)
        target = self.add('next_value', 'entropy_value', [next_q, next_log_prob], no_grad=True, reference='result/update_trace/next_value/value')
        error = self.add('td_error', 'td_error', [target, current_q], reference='result/update_trace/td_error/value')
        scaled_error = self.add('scaled_error', 'divide', [error, sigma])
        self.add('critic_loss', 'square', [scaled_error], reference='result/update_trace/critic_loss/value')
        policy_q = self.critic('critic_policy', obs, action)
        self.add('policy_loss', 'policy_loss', [log_prob, policy_q], reference='result/update_trace/policy_loss/value')

    def audit_gradients(self) -> dict[str, Any]:
        report = {}
        for (role, loss) in [('actor', 'policy_loss'), ('critic', 'critic_loss')]:
            keys = list(self.fixture['before'][role])
            parameters = [self.values[f'{role}.{key}'] for key in keys]
            gradients = torch.autograd.grad(self.values[loss], parameters, retain_graph=True)
            checks = []
            for (key, gradient) in zip(keys, gradients):
                expected = self.fixture['result']['update_trace'][f'{role}_gradients'][key]
                torch.testing.assert_close(gradient, expected, rtol=1e-05, atol=1e-07)
                checks.append({'parameter': key, 'exact': torch.equal(gradient, expected), 'max_abs_error': float((gradient - expected).abs().max())})
            report[role] = checks
        return report

def avg_graph_capability_gaps() -> list[dict[str, str]]:
    return [{'requirement': 'Affine prediction and local error/weight arithmetic', 'status': 'existing building blocks; AVG topology and gradient parity unverified', 'evidence': 'scripts/main_flow.py:simulate, write_local_core_role_rtl, write_adaptive_pc_neuron_rtl, write_adaptive_pc_synapse_rtl'}, {'requirement': 'LeakyReLU forward and derivative (slope 0.01)', 'status': 'extension needed in default role activation interface', 'evidence': 'scripts/main_flow.py:q_phi/q_phi_prime support ReLU and linear'}, {'requirement': 'Feature L2 norm, clamp, divide, and coupled derivatives', 'status': 'new explicit graph/reduction mapping needed', 'evidence': 'AVG Actor.forward and Critic.forward'}, {'requirement': 'Variance clamp, exp, Gaussian noise, sampling, log probability, softplus', 'status': 'new graph primitives and random-state contract needed', 'evidence': 'AVG Actor.forward'}, {'requirement': 'Tanh forward and derivative', 'status': 'wrapper has forward LUT; general differentiable PC operator unverified', 'evidence': 'scripts/main_flow.py:q_tanh generation in five-role engine wrapper'}, {'requirement': 'Shared parameters, branching, gradient stops and accumulation', 'status': 'explicit AVG computation-graph PC scheduler needed', 'evidence': 'AVG.update'}, {'requirement': 'TD scaling and running observation statistics', 'status': 'state ownership, precision, reductions and terminal semantics need mapping', 'evidence': 'RunningStats, TDErrorScaler, _make_env'}, {'requirement': 'Adam moments, bias correction, epsilon and per-parameter step state', 'status': 'software retained; AVG-local optimizer hardware not established', 'evidence': 'AVG.__init__ and captured optimizer state'}]

def avg_graph_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path('runs/avg_capture_walker_seed7/transition.pt'))
    parser.add_argument('--output', type=Path, default=Path('runs/avg_graph_walker_seed7'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    fixture = torch.load(args.fixture, map_location='cpu', weights_only=True)
    replay = avg_capture_verify(fixture)
    graph = avg_graph_UpdateGraph(fixture)
    graph.build()
    gradients = graph.audit_gradients()
    report = {'schema': 'avg-update-graph-v1', 'fixture': str(args.fixture), 'fixture_sha256': hashlib.sha256(args.fixture.read_bytes()).hexdigest(), 'graph_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'inspected_sources': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('avg_replication.py', 'main_flow.py')}, 'boundary': 'Explicit floating-point AVG graph checked with PyTorch autograd; no PC or RTL equivalence claim', 'reference_replay': replay, 'nodes': graph.nodes, 'operation_counts': dict(Counter((node['operation'] for node in graph.nodes))), 'forward_checks': graph.checks, 'parameter_gradient_checks': gradients, 'update_schedule': ['All actor/critic forward calls use the before-update parameter versions.', 'Policy backward traverses the current actor and critic_policy; critic gradients from this loss are discarded.', 'Actor zero_grad -> policy backward -> actor Adam step.', 'Critic zero_grad -> critic-loss backward from the precomputed graph -> critic Adam step.', 'No backward path through critic_action, scaler_log_prob, or any actor_next/critic_next operation.', 'Truncation is logged but does not zero the bootstrap discount; only terminated does.'], 'stateful_boundaries': {'td_scaler': 'Executable composite reference op using RunningStats; counts/means/M2 and return state checked. Not decomposed into PC primitives.', 'adam': 'Both optimizer state dictionaries retained in fixture; optimizer implementation stays in reference software for the next gradient experiment.', 'environment': 'Observed transition supplied by fixture; physics, clipping, and observation-statistics updates remain outside this learner graph.', 'randomness': 'Both Gaussian noise tensors supplied by fixture; PRNG generation and its hardware mapping remain separate.', 'gaussian_log_prob': 'Composite PyTorch distribution op; internal solve/log/reduction still require a PC mapping.', 'distribution_scale_tril': 'Shared MultivariateNormal object supplies Cholesky factor to sampling and log probability, preserving the reference gradient accumulation graph.', 'tanh_correction': 'Composite softplus and action-dimension reduction; requires explicit PC decomposition.'}, 'role_mapping': {'actor': 'candidate policy role; exact input/output and update interface still need extension', 'critic': 'AVG action value; no established identity with active-inference G', 'encoder_decoder_transition': 'Not learned by this AVG graph; do not fabricate them to fit five-role artifact schema'}, 'capability_gaps': avg_graph_capability_gaps(), 'next_experiment': 'Specify PC inference/error dynamics and test affine -> LeakyReLU -> feature normalization, including its coupled error transport, before extending to the complete stochastic actor.'}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'graph.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'report': str(path), 'nodes': len(graph.nodes), 'forward_checks': len(graph.checks), 'max_forward_abs_error': max((check['max_abs_error'] for check in graph.checks)), 'gradient_tensors': sum(map(len, gradients.values())), 'max_gradient_abs_error': max((check['max_abs_error'] for checks in gradients.values() for check in checks)), 'boundary': report['boundary']}, indent=2))

avg_pc_features_SOURCES = ['https://arxiv.org/abs/2006.04182', 'https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0266102']

avg_pc_features_RELATIVE_L2_TOLERANCE = 1e-05

avg_pc_features_SCALED_MAX_TOLERANCE = 1e-05

avg_pc_features_ABSOLUTE_ZERO_TOLERANCE = 1e-06

def avg_pc_features_error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    difference = (actual.detach() - expected.detach()).double()
    expected = expected.detach().double()
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    l2 = float(torch.linalg.vector_norm(difference))
    norm = float(torch.linalg.vector_norm(expected))
    maximum = float(difference.abs().max())
    scaled_max = maximum / max(1.0, float(expected.abs().max()))
    relative = l2 / norm if norm else None
    passed = finite and scaled_max <= avg_pc_features_SCALED_MAX_TOLERANCE
    passed = passed and (relative <= avg_pc_features_RELATIVE_L2_TOLERANCE if norm else l2 <= avg_pc_features_ABSOLUTE_ZERO_TOLERANCE)
    return {'passed': passed, 'exact': bool(torch.equal(actual.detach(), expected.to(actual.dtype))), 'relative_l2_error': relative, 'absolute_l2_error': l2, 'max_abs_error': maximum, 'scaled_max_error': scaled_max}

class avg_pc_features_FixedPredictionFeatures:
    """Synchronous Jacobi relaxation of explicit prediction-error units.

    eps_i[t+1] = (1-eta)*eps_i[t] + eta*sum_j J_ji(mu).T*eps_j[t]
    eps_output = supplied dL/d(normalized_features), clamped each tick.

    eps uses the positive loss-gradient convention. The frozen forward mu and
    derivatives are retained separately from error state (avoids subtractive
    cancellation in eps = belief - mu). No dense Jacobian is constructed.
    """

    @torch.no_grad()
    def __init__(self, inputs: torch.Tensor, parameters: dict[str, torch.Tensor], boundary: torch.Tensor, *, slope: float=0.01, floor: float=1e-08):
        if floor <= 0 or not 0 <= slope <= 1:
            raise ValueError('Require floor > 0 and 0 <= slope <= 1')
        self.inputs = inputs.detach().clone().reshape(1, -1)
        self.parameters = {key: value.detach().clone() for (key, value) in parameters.items()}
        (self.slope, self.floor) = (slope, floor)
        p = self.parameters
        z1 = F.linear(self.inputs, p['features.0.weight'], p['features.0.bias'])
        h1 = F.leaky_relu(z1, slope)
        z2 = F.linear(h1, p['features.2.weight'], p['features.2.bias'])
        h2 = F.leaky_relu(z2, slope)
        norm = torch.linalg.vector_norm(h2, dim=1, keepdim=True)
        denominator = norm.clamp_min(floor)
        self.predictions = {'features_0': z1, 'features_1': h1, 'features_2': z2, 'features_3': h2, 'norm_raw': norm, 'feature_norm': denominator, 'normalized_features': h2 / denominator}
        if boundary.shape != h2.shape or boundary.dtype != h2.dtype:
            raise ValueError('Boundary must match normalized feature shape and dtype')
        if not all((torch.isfinite(value).all() for value in [self.inputs, boundary, *p.values(), *self.predictions.values()])):
            raise ValueError('Nonfinite feature inputs, parameters or boundary')
        self.boundary = boundary.detach().clone()
        self.errors = {key: torch.zeros_like(value) for (key, value) in self.predictions.items()}
        self.errors['normalized_features'] = self.boundary.clone()
        self.ticks = 0

    @torch.no_grad()
    def targets(self) -> dict[str, torch.Tensor]:
        """Every target reads the previous tick only; no reverse sweep."""
        (mu, error) = (self.predictions, self.errors)
        h = mu['features_3']
        (n, d) = (mu['norm_raw'], mu['feature_norm'])
        direction = h / torch.where(n > 0, n, torch.ones_like(n))
        direction = torch.where(n > 0, direction, torch.zeros_like(direction))
        return {'features_0': error['features_1'] * torch.where(mu['features_0'] > 0, torch.ones_like(mu['features_0']), torch.full_like(mu['features_0'], self.slope)), 'features_1': error['features_2'] @ self.parameters['features.2.weight'], 'features_2': error['features_3'] * torch.where(mu['features_2'] > 0, torch.ones_like(mu['features_2']), torch.full_like(mu['features_2'], self.slope)), 'features_3': error['normalized_features'] / d + error['norm_raw'] * direction, 'norm_raw': error['feature_norm'] * (n >= self.floor).to(n.dtype), 'feature_norm': -(error['normalized_features'] * h).sum(dim=1, keepdim=True) / d.square(), 'normalized_features': self.boundary}

    @torch.no_grad()
    def tick(self, eta: float=0.5) -> None:
        if not 0 < eta <= 1:
            raise ValueError('Require 0 < eta <= 1 for this relaxation experiment')
        targets = self.targets()
        self.errors = {key: (1.0 - eta) * self.errors[key] + eta * target if key != 'normalized_features' else self.boundary.clone() for (key, target) in targets.items()}
        self.ticks += 1
        if not all((torch.isfinite(value).all() for value in self.errors.values())):
            raise FloatingPointError('Nonfinite PC error state')

    @torch.no_grad()
    def gradients(self) -> dict[str, torch.Tensor]:
        result = {}
        for (index, error, inputs) in [(0, self.errors['features_0'], self.inputs), (2, self.errors['features_2'], self.predictions['features_1'])]:
            result[f'features.{index}.weight'] = torch.outer(error.flatten(), inputs.flatten())
            result[f'features.{index}.bias'] = error.flatten().clone()
        return result

    @torch.no_grad()
    def residual(self) -> float:
        return max((float((self.errors[key] - value).abs().max()) for (key, value) in self.targets().items()))

def avg_pc_features_fixture_case(fixture: dict[str, Any], case: str) -> tuple[avg_pc_features_FixedPredictionFeatures, dict[str, Any]]:
    if case == 'actor_current':
        (role, trace) = ('actor', fixture['result']['actor_trace'])
        inputs = fixture['transition']['observation'].float().reshape(1, -1)
    elif case in ('critic_current', 'critic_policy'):
        (role, trace) = ('critic', fixture['result']['update_trace'][case])
        inputs = trace['inputs']['value']
    else:
        raise ValueError(f'Unknown differentiable feature call: {case}')
    params = {key: value for (key, value) in fixture['before'][role].items() if key.startswith('features.')}
    pc = avg_pc_features_FixedPredictionFeatures(inputs, params, trace['normalized_features']['gradient'])
    return (pc, trace)

def avg_pc_features_checkpoint(pc: avg_pc_features_FixedPredictionFeatures, trace: dict[str, Any]) -> dict[str, Any]:
    comparisons = {key: avg_pc_features_error_metrics(pc.errors[key], trace[key]['gradient']) for key in ('features_0', 'features_1', 'features_2', 'features_3', 'feature_norm', 'normalized_features')}
    return {'tick': pc.ticks, 'passed': all((item['passed'] for item in comparisons.values())), 'error_signals': comparisons, 'fixed_point_residual_max_abs': pc.residual()}

def avg_pc_features_audit_case(fixture: dict[str, Any], case: str, eta: float, max_ticks: int) -> tuple[dict[str, Any], dict[str, Any]]:
    (pc, trace) = avg_pc_features_fixture_case(fixture, case)
    for key in ('features_0', 'features_1', 'features_2', 'features_3', 'feature_norm', 'normalized_features'):
        if not torch.equal(pc.predictions[key], trace[key]['value']):
            raise AssertionError(f'Forward mismatch in {case}.{key}')
    history = [avg_pc_features_checkpoint(pc, trace)]
    first_pass = 0 if history[0]['passed'] else None
    start = time.perf_counter()
    for _ in range(max_ticks):
        pc.tick(eta)
        current = avg_pc_features_checkpoint(pc, trace)
        if first_pass is None and current['passed']:
            first_pass = pc.ticks
        history.append(current)
    wall_time = time.perf_counter() - start
    parameter_checks = {}
    if case != 'critic_policy':
        role = 'actor' if case == 'actor_current' else 'critic'
        expected = fixture['result']['update_trace'][f'{role}_gradients']
        parameter_checks = {key: avg_pc_features_error_metrics(value, expected[key]) for (key, value) in pc.gradients().items()}
    passed = history[-1]['passed'] and all((check['passed'] for check in parameter_checks.values()))
    report = {'case': case, 'eta': eta, 'ticks': max_ticks, 'passed': passed, 'first_signal_parity_tick': first_pass, 'forward_exact': True, 'parameter_checks': parameter_checks, 'history': history, 'wall_seconds_including_diagnostics': wall_time, 'cost_model': {'affine_mac_terms_forward': sum((pc.parameters[f'features.{i}.weight'].numel() for i in (0, 2))), 'affine_mac_terms_per_relaxation_tick': pc.parameters['features.2.weight'].numel(), 'vector_sum_reductions_per_tick': 1, 'forward_l2_norm_reductions': 1, 'note': 'Logical arithmetic counts, excluding elementwise work and diagnostic comparisons; not RTL cycles or speedup.'}}
    tensors = {'predictions': pc.predictions, 'errors': pc.errors, 'parameter_gradients': pc.gradients(), 'boundary': pc.boundary}
    return (report, tensors)

def avg_pc_features_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path('runs/avg_capture_walker_seed7/transition.pt'))
    parser.add_argument('--output', type=Path, default=Path('runs/avg_pc_features_walker_seed7'))
    parser.add_argument('--etas', type=float, nargs='+', default=[0.5, 1.0])
    parser.add_argument('--ticks', type=int, default=64)
    args = parser.parse_args()
    if args.ticks < 0 or any((not 0 < eta <= 1 for eta in args.etas)):
        parser.error('Require ticks >= 0 and 0 < eta <= 1')
    torch.set_num_threads(1)
    fixture = torch.load(args.fixture, map_location='cpu', weights_only=True)
    replay = avg_capture_verify(fixture)
    (reports, tensors) = ([], {})
    for eta in args.etas:
        for case in ('actor_current', 'critic_current', 'critic_policy'):
            (report, state) = avg_pc_features_audit_case(fixture, case, eta, args.ticks)
            reports.append(report)
            tensors[f'{case}/eta={eta}'] = state
    report = {'schema': 'avg-pc-feature-audit-v1', 'passed': all((item['passed'] for item in reports)), 'fixture_sha256': hashlib.sha256(args.fixture.read_bytes()).hexdigest(), 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'sources': avg_pc_features_SOURCES, 'reference_replay': replay, 'formulation': 'Fixed-prediction PC, synchronous error-only realization with positive loss-gradient sign', 'equation': 'eps_i[t+1]=(1-eta)*eps_i[t]+eta*sum_child(J_child,i(mu)^T*eps_child[t]); output error clamped', 'thresholds': {'relative_l2': avg_pc_features_RELATIVE_L2_TOLERANCE, 'scaled_max': avg_pc_features_SCALED_MAX_TOLERANCE, 'zero_reference_absolute_l2': avg_pc_features_ABSOLUTE_ZERO_TOLERANCE}, 'boundary': 'Two affine layers, LeakyReLU, branched normalization; captured dL/d(normalized_features) supplies the downstream boundary. No autograd inside PC runtime.', 'limitations': ['Fixed-prediction derivatives differ from existing nonlinear PC inference; eta=1 is functionally reverse-mode differentiation.', 'Autograd-derived captured boundary is a diagnostic input; full stochastic actor/critic loss errors are not yet computed by PC.', 'Dense torch matrix operations and vector reductions model logical messages; physical owners, routing, fixed-point widths, and latency are not implemented.', 'No parameter update, Adam implementation, full online learning, gait acquisition, RTL, physical signoff, or speed advantage established.'], 'runs': reports}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, args.output / 'states.pt')
    report['states_sha256'] = hashlib.sha256((args.output / 'states.pt').read_bytes()).hexdigest()
    (args.output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': report['passed'], 'report': str(args.output / 'audit.json'), 'runs': [{key: item[key] for key in ('case', 'eta', 'passed', 'first_signal_parity_tick')} for item in reports]}, indent=2))
    if not report['passed']:
        raise SystemExit(1)

def avg_pc_update_candidate_inputs(fixture: dict[str, Any]) -> dict[str, Any]:
    """Allowlist: no captured gradient, activation, loss, or after-update state."""
    return avg_capture_freeze({'config': fixture['config'], 'parameters': {role: fixture['before'][role] for role in ('actor', 'critic')}, 'td_scaler': fixture['before']['td_scaler'], 'episode_return': fixture['before']['episode_return'], 'transition': {key: fixture['transition'][key] for key in ('observation', 'next_observation', 'reward', 'terminated')}, 'noise': {'current': fixture['result']['actor_trace']['standard_normal'], 'next': fixture['result']['update_trace']['actor_next']['standard_normal']}})

class avg_pc_update_PCUpdate:
    """Frozen forward graph; synchronous, explicit-Jacobian-product error units."""

    @torch.no_grad()
    def __init__(self, inputs: dict[str, Any], *, phase: str='update'):
        self.inputs = avg_capture_freeze(inputs)
        if inputs['config']['device'] != 'cpu':
            raise ValueError('This audit is CPU-only')
        self.nodes: dict[str, dict[str, Any]] = {}
        self.values: dict[str, torch.Tensor] = {}
        self.errors: dict[str, torch.Tensor] = {}
        self.scaler_after: dict[str, Any] = {}
        self.ticks = 0
        self.phase = phase
        if phase == 'act':
            dtype = self.inputs['parameters']['actor']['features.0.weight'].dtype
            obs = self.add('observation', 'constant', value=self.inputs['observation'].to(dtype).reshape(1, -1), stop=True)
            self.actor('actor_current', obs, self.inputs['noise'], stop=True)
            self.losses = ()
        elif phase == 'update':
            self.build()
            self.losses = ('policy_loss', 'critic_loss')
        else:
            raise ValueError(f'Unknown graph phase {phase!r}')
        for name in self.losses:
            self.errors[name] = torch.ones_like(self.values[name])

    @torch.no_grad()
    def add(self, name: str, op: str, parents: list[str] | None=None, *, stop: bool=False, **attributes: Any) -> str:
        if name in self.nodes:
            raise ValueError(f'Duplicate node {name}')
        parents = parents or []
        node = {'op': op, 'parents': parents, 'stop': stop, **attributes}
        args = [self.values[parent] for parent in parents]
        value = self.forward(node, args)
        if not torch.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite prediction: {name}')
        (self.nodes[name], self.values[name]) = (node, value)
        self.errors[name] = torch.zeros_like(value)
        return name

    def forward(self, node: dict[str, Any], args: list[torch.Tensor]) -> torch.Tensor:
        op = node['op']
        if op == 'constant':
            return node['value'].detach().clone()
        if op == 'affine':
            p = self.inputs['parameters'][node['role']]
            return F.linear(args[0], p[node['key'] + '.weight'], p[node['key'] + '.bias'])
        if op == 'leaky_relu':
            return F.leaky_relu(args[0], 0.01)
        if op == 'norm':
            return torch.linalg.vector_norm(args[0], dim=1, keepdim=True)
        if op == 'clamp_min':
            return args[0].clamp_min(1e-08)
        if op == 'divide':
            return args[0] / args[1]
        if op == 'clamp':
            return args[0].clamp(-20.0, 2.0)
        if op == 'exp':
            return args[0].exp()
        if op == 'diag_embed':
            return torch.diag_embed(args[0])
        if op == 'cholesky':
            return torch.linalg.cholesky(args[0])
        if op == 'sample':
            return args[0] + torch.matmul(args[1], args[2].unsqueeze(-1)).squeeze(-1)
        if op == 'tanh':
            return args[0].tanh()
        if op == 'solve_triangular':
            return torch.linalg.solve_triangular(args[0], args[1].unsqueeze(-1), upper=False).squeeze(-1)
        if op == 'sum_last':
            return args[0].sum(dim=-1)
        if op == 'scale':
            return node['coefficient'] * args[0]
        if op == 'add_constant':
            return node['constant'] + args[0]
        if op == 'log_diagonal':
            return args[0].diagonal(dim1=-2, dim2=-1).log()
        if op == 'correction':
            return (2.0 * (math.log(2.0) - args[1] - F.softplus(-2.0 * args[0]))).sum(dim=1)
        if op == 'subtract':
            return args[0] - args[1]
        if op == 'concat':
            return torch.cat(args, dim=1)
        if op == 'flatten':
            return args[0].view(-1)
        if op == 'entropy_value':
            return args[0] - self.inputs['config']['alpha'] * args[1]
        if op == 'td_error':
            (t, c) = (self.inputs['transition'], self.inputs['config'])
            return t['reward'] + (0.0 if t['terminated'] else c['gamma']) * args[0] - args[1]
        if op == 'square':
            return args[0].square()
        if op == 'policy_loss':
            return self.inputs['config']['alpha'] * args[0] - args[1]
        if op == 'td_scale':
            scaler = TDErrorScaler()
            avg_capture_restore_scaler(scaler, self.inputs['td_scaler'])
            (t, c) = (self.inputs['transition'], self.inputs['config'])
            adjusted = t['reward'] - c['alpha'] * float(args[0].item())
            episode_return = self.inputs['episode_return'] + adjusted
            scaler.update(adjusted, 0.0 if t['terminated'] else c['gamma'], episode_return if t['terminated'] else None)
            self.scaler_after = avg_capture_freeze({name: vars(getattr(scaler, name)) for name in ('reward', 'discount', 'return_squared')})
            self.episode_return_after = 0.0 if t['terminated'] else episode_return
            return torch.tensor(scaler.sigma, dtype=torch.float64)
        raise ValueError(f'Unsupported forward operation {op}')

    def features(self, call: str, role: str, source: str, stop: bool) -> str:
        value = source
        for index in (0, 2):
            value = self.add(f'{call}.features_{index}', 'affine', [value], stop=stop, role=role, key=f'features.{index}', trainable=not stop and call != 'critic_policy')
            value = self.add(f'{call}.features_{index + 1}', 'leaky_relu', [value], stop=stop)
        norm = self.add(f'{call}.norm_raw', 'norm', [value], stop=stop)
        denominator = self.add(f'{call}.feature_norm', 'clamp_min', [norm], stop=stop)
        return self.add(f'{call}.normalized_features', 'divide', [value, denominator], stop=stop)

    def actor(self, call: str, observation: str, noise: torch.Tensor, stop: bool=False) -> tuple[str, str]:
        features = self.features(call, 'actor', observation, stop)
        mean = self.add(f'{call}.mean', 'affine', [features], stop=stop, role='actor', key='mean', trainable=not stop)
        raw = self.add(f'{call}.raw_log_variance', 'affine', [features], stop=stop, role='actor', key='log_std', trainable=not stop)
        logvar = self.add(f'{call}.clamped_log_variance', 'clamp', [raw], stop=stop)
        variance = self.add(f'{call}.variance', 'exp', [logvar], stop=stop)
        covariance = self.add(f'{call}.covariance', 'diag_embed', [variance], stop=stop)
        scale = self.add(f'{call}.scale_tril', 'cholesky', [covariance], stop=stop)
        epsilon = self.add(f'{call}.noise', 'constant', value=noise, stop=True)
        z = self.add(f'{call}.pre_tanh_action', 'sample', [mean, scale, epsilon], stop=stop)
        delta = self.add(f'{call}.delta', 'subtract', [z, mean], stop=stop)
        whitened = self.add(f'{call}.whitened', 'solve_triangular', [scale, delta], stop=stop)
        squared = self.add(f'{call}.whitened_squared', 'square', [whitened], stop=stop)
        mahalanobis = self.add(f'{call}.mahalanobis', 'sum_last', [squared], stop=stop)
        shifted = self.add(f'{call}.gaussian_constant', 'add_constant', [mahalanobis], stop=stop, constant=self.inputs['config']['action_dim'] * math.log(2 * math.pi))
        scaled = self.add(f'{call}.gaussian_quadratic', 'scale', [shifted], stop=stop, coefficient=-0.5)
        diagonal_log = self.add(f'{call}.diagonal_log', 'log_diagonal', [scale], stop=stop)
        logdet = self.add(f'{call}.half_logdet', 'sum_last', [diagonal_log], stop=stop)
        gaussian = self.add(f'{call}.gaussian_log_prob', 'subtract', [scaled, logdet], stop=stop)
        correction = self.add(f'{call}.correction', 'correction', [z, z], stop=stop)
        logprob = self.add(f'{call}.log_prob', 'subtract', [gaussian, correction], stop=stop)
        action = self.add(f'{call}.action', 'tanh', [z], stop=stop)
        return (action, logprob)

    def critic(self, call: str, observation: str, action: str, stop: bool=False) -> str:
        inputs = self.add(f'{call}.inputs', 'concat', [observation, action], stop=stop)
        features = self.features(call, 'critic', inputs, stop)
        value = self.add(f'{call}.output', 'affine', [features], stop=stop, role='critic', key='value', trainable=call == 'critic_current')
        return self.add(f'{call}.value', 'flatten', [value], stop=stop)

    def build(self) -> None:
        t = self.inputs['transition']
        dtype = self.inputs['parameters']['actor']['features.0.weight'].dtype
        obs = self.add('observation', 'constant', value=t['observation'].to(dtype).reshape(1, -1), stop=True)
        next_obs = self.add('next_observation', 'constant', value=t['next_observation'].to(dtype).reshape(1, -1), stop=True)
        (action, logprob) = self.actor('actor_current', obs, self.inputs['noise']['current'])
        sigma = self.add('td_sigma', 'td_scale', [logprob], stop=True)
        detached = self.add('detached_action', 'constant', value=self.values[action], stop=True)
        current_q = self.critic('critic_current', obs, detached)
        (next_action, next_logprob) = self.actor('actor_next', next_obs, self.inputs['noise']['next'], stop=True)
        next_q = self.critic('critic_next', next_obs, next_action, stop=True)
        target = self.add('next_value', 'entropy_value', [next_q, next_logprob], stop=True)
        error = self.add('td_error', 'td_error', [target, current_q])
        scaled = self.add('scaled_error', 'divide', [error, sigma])
        self.add('critic_loss', 'square', [scaled])
        policy_q = self.critic('critic_policy', obs, action)
        self.add('policy_loss', 'policy_loss', [logprob, policy_q])

    def vjp(self, name: str) -> list[torch.Tensor]:
        """Local frozen derivatives applied to this node's previous error."""
        (node, error) = (self.nodes[name], self.errors[name])
        args = [self.values[key] for key in node['parents']]
        (output, op) = (self.values[name], node['op'])
        if op == 'affine':
            return [error @ self.inputs['parameters'][node['role']][node['key'] + '.weight']]
        if op == 'leaky_relu':
            return [error * torch.where(args[0] > 0, torch.ones_like(args[0]), torch.full_like(args[0], 0.01))]
        if op == 'norm':
            denominator = torch.where(output > 0, output, torch.ones_like(output))
            return [error * torch.where(output > 0, args[0] / denominator, torch.zeros_like(args[0]))]
        if op == 'clamp_min':
            return [error * (args[0] >= 1e-08).to(args[0].dtype)]
        if op == 'divide':
            return [error / args[1], (-error * (args[0] / args[1] / args[1])).sum_to_size(args[1].shape)]
        if op == 'clamp':
            return [error * ((args[0] >= -20) & (args[0] <= 2)).to(args[0].dtype)]
        if op == 'exp':
            return [error * output]
        if op == 'diag_embed':
            return [error.diagonal(dim1=-2, dim2=-1)]
        if op == 'cholesky':
            adjoint = (output.mT @ error).tril()
            adjoint = 0.5 * (adjoint + adjoint.tril(-1).mT)
            adjoint = torch.linalg.solve_triangular(output.mT, adjoint, upper=True)
            return [torch.linalg.solve_triangular(output, adjoint, upper=False, left=False)]
        if op == 'sample':
            return [error, error.unsqueeze(-1) @ args[2].unsqueeze(-2), (args[1].mT @ error.unsqueeze(-1)).squeeze(-1)]
        if op == 'tanh':
            return [torch.ops.aten.tanh_backward(error, output)]
        if op == 'solve_triangular':
            delta_error = torch.linalg.solve_triangular(args[0].mT, error.unsqueeze(-1), upper=True)
            scale_error = -(delta_error @ output.unsqueeze(-2)).tril()
            return [scale_error, delta_error.squeeze(-1)]
        if op == 'sum_last':
            return [error.unsqueeze(-1).expand_as(args[0])]
        if op == 'scale':
            return [error * node['coefficient']]
        if op == 'add_constant':
            return [error]
        if op == 'log_diagonal':
            return [torch.diag_embed(error / args[0].diagonal(dim1=-2, dim2=-1))]
        if op == 'correction':
            upstream = error.unsqueeze(-1) * 2
            argument = -2 * args[0]
            softplus_error = torch.ops.aten.softplus_backward(-upstream, argument, 1, 20)
            return [-2 * softplus_error, -upstream]
        if op == 'subtract':
            return [error, -error]
        if op == 'concat':
            return list(error.split([arg.shape[1] for arg in args], dim=1))
        if op == 'flatten':
            return [error.reshape_as(args[0])]
        if op == 'td_error':
            (t, c) = (self.inputs['transition'], self.inputs['config'])
            return [error * (0.0 if t['terminated'] else c['gamma']), -error]
        if op == 'square':
            return [error * (2 * args[0])]
        if op == 'policy_loss':
            return [self.inputs['config']['alpha'] * error, -error]
        raise ValueError(f'Unsupported differentiable operation {op}')

    @torch.no_grad()
    def targets(self) -> dict[str, torch.Tensor]:
        targets = {name: torch.zeros_like(value) for (name, value) in self.values.items()}
        for (name, node) in reversed(list(self.nodes.items())):
            if node['stop']:
                continue
            for (parent, contribution) in zip(node['parents'], self.vjp(name)):
                if not self.nodes[parent]['stop']:
                    targets[parent].add_(contribution)
        for name in self.losses:
            targets[name] = torch.ones_like(targets[name])
        return targets

    @torch.no_grad()
    def tick(self, eta: float=0.5) -> None:
        if self.phase != 'update':
            raise ValueError('Action-only graphs have no learning error boundary')
        if not 0 < eta <= 1:
            raise ValueError('Require 0 < eta <= 1')
        targets = self.targets()
        self.errors = {name: targets[name] if name in self.losses else (1 - eta) * self.errors[name] + eta * targets[name] for name in self.nodes}
        self.ticks += 1
        if not all((torch.isfinite(error).all() for error in self.errors.values())):
            raise FloatingPointError('Nonfinite error unit')

    @torch.no_grad()
    def gradients(self) -> dict[str, dict[str, torch.Tensor]]:
        gradients = {role: {key: torch.zeros_like(value) for (key, value) in params.items()} for (role, params) in self.inputs['parameters'].items()}
        for (name, node) in self.nodes.items():
            if node['op'] != 'affine' or not node['trainable']:
                continue
            (role, key) = (node['role'], node['key'])
            (error, activity) = (self.errors[name].flatten(), self.values[node['parents'][0]].flatten())
            gradients[role][key + '.weight'].add_(torch.outer(error, activity))
            gradients[role][key + '.bias'].add_(error)
        return gradients

def avg_pc_update_check_forward(pc: avg_pc_update_PCUpdate, fixture: dict[str, Any]) -> dict[str, Any]:
    checks = {}
    for call in ('actor_current', 'actor_next', 'critic_current', 'critic_next', 'critic_policy'):
        trace = fixture['result']['actor_trace'] if call == 'actor_current' else fixture['result']['update_trace'][call]
        for (key, field) in trace.items():
            name = f'{call}.{key}'
            if name in pc.values and isinstance(field, dict) and ('value' in field):
                checks[name] = avg_pc_features_error_metrics(pc.values[name], field['value'])
    for name in ('next_value', 'td_error', 'critic_loss', 'policy_loss'):
        checks[name] = avg_pc_features_error_metrics(pc.values[name], fixture['result']['update_trace'][name]['value'])
    checks['td_sigma'] = avg_pc_features_error_metrics(pc.values['td_sigma'], torch.tensor(fixture['result']['update_trace']['td_sigma'], dtype=torch.float64))
    if pc.scaler_after != fixture['result']['after']['td_scaler'] or pc.episode_return_after != fixture['result']['after']['episode_return']:
        raise AssertionError('Scalar state mismatch')
    return checks

def avg_pc_update_check_gradients(pc: avg_pc_update_PCUpdate, fixture: dict[str, Any]) -> dict[str, Any]:
    checks = {}
    for (role, params) in pc.gradients().items():
        expected = fixture['result']['update_trace'][f'{role}_gradients']
        if params.keys() != expected.keys():
            raise AssertionError(f'Gradient parameter-set mismatch: {role}')
        for (key, value) in params.items():
            if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
                raise AssertionError(f'Gradient shape/dtype mismatch: {role}.{key}')
            checks[f'{role}.{key}'] = avg_pc_features_error_metrics(value, expected[key])
    return checks

def avg_pc_update_audit(fixture: dict[str, Any], eta: float, ticks: int) -> tuple[dict[str, Any], dict[str, Any]]:
    if ticks < 0 or not 0 < eta <= 1:
        raise ValueError('Require ticks >= 0 and 0 < eta <= 1')
    pc = avg_pc_update_PCUpdate(avg_pc_update_candidate_inputs(fixture))
    forward = avg_pc_update_check_forward(pc, fixture)
    (history, first_pass) = ([], None)
    for tick in range(ticks + 1):
        if tick:
            pc.tick(eta)
        gradients = avg_pc_update_check_gradients(pc, fixture)
        passed = all((check['passed'] for check in gradients.values()))
        if passed and first_pass is None:
            first_pass = tick
        history.append({'tick': tick, 'passed': passed, 'max_relative_l2_error': max((item['relative_l2_error'] or 0 for item in gradients.values())), 'max_scaled_error': max((item['scaled_max_error'] for item in gradients.values()))})
    targets = pc.targets()
    return ({'eta': eta, 'ticks': ticks, 'passed': history[-1]['passed'] and all((c['passed'] for c in forward.values())), 'first_gradient_parity_tick': first_pass, 'forward_checks': forward, 'gradient_checks': gradients, 'history': history, 'nodes': len(pc.nodes), 'graph': [{'id': name, **{key: value for (key, value) in node.items() if key != 'value'}, 'shape': list(pc.values[name].shape), 'dtype': str(pc.values[name].dtype)} for (name, node) in pc.nodes.items()], 'fixed_point_residual_max_abs': max((float((pc.errors[k] - targets[k]).abs().max()) for k in targets))}, {'predictions': pc.values, 'errors': pc.errors, 'gradients': pc.gradients(), 'td_scaler_after': pc.scaler_after, 'episode_return_after': pc.episode_return_after})

def avg_pc_update_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path('runs/avg_capture_walker_seed7/transition.pt'))
    parser.add_argument('--output', type=Path, default=Path('runs/avg_pc_update_walker_seed7'))
    parser.add_argument('--ticks', type=int, default=128)
    parser.add_argument('--etas', type=float, nargs='+', default=[0.5, 1.0])
    args = parser.parse_args()
    if args.ticks < 0 or any((not 0 < eta <= 1 for eta in args.etas)):
        parser.error('Require ticks >= 0 and 0 < eta <= 1')
    torch.set_num_threads(1)
    fixture = torch.load(args.fixture, map_location='cpu', weights_only=True)
    replay = avg_capture_verify(fixture)
    (reports, states) = ([], {})
    for eta in args.etas:
        (report, state) = avg_pc_update_audit(fixture, eta, args.ticks)
        reports.append(report)
        states[str(eta)] = state
    report = {'schema': 'avg-pc-update-audit-v1', 'passed': all((r['passed'] for r in reports)), 'fixture_sha256': hashlib.sha256(args.fixture.read_bytes()).hexdigest(), 'sources_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('avg_replication.py', 'avg_replication.py', 'avg_replication.py')}, 'reference_replay': replay, 'formulation': 'Fixed-prediction PC with synchronous error banks, frozen forward values/derivatives, loss errors seeded at one', 'thresholds': {'relative_l2': avg_pc_features_RELATIVE_L2_TOLERANCE, 'scaled_max': avg_pc_features_SCALED_MAX_TOLERANCE, 'zero_reference_absolute_l2': avg_pc_features_ABSOLUTE_ZERO_TOLERANCE}, 'candidate_inputs': 'Only before-parameters/scaler/return state, configuration, transition and two Gaussian noise tensors; no captured intermediate or gradient', 'boundary': 'Complete actor and critic gradient calculation for one transition; Adam remains reference software.', 'limitations': ['Floating-point matrix/reduction reference; no physical locality or fixed-point implementation.', 'Fixed-prediction relaxation differs from existing nonlinear PC dynamics; no speedup claimed.', 'Sampling uses supplied noise; no PRNG hardware implementation.', 'No consecutive learning, gait acquisition, RTL parity or physical signoff demonstrated.'], 'runs': reports}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(states, args.output / 'states.pt')
    report['states_sha256'] = hashlib.sha256((args.output / 'states.pt').read_bytes()).hexdigest()
    (args.output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': report['passed'], 'report': str(args.output / 'audit.json'), 'runs': [{key: r[key] for key in ('eta', 'passed', 'first_gradient_parity_tick')} for r in reports]}, indent=2))
    if not report['passed']:
        raise SystemExit(1)

avg_pc_stream_PROTOCOL = {'rtol': 1e-05, 'weights_atol': 1e-06, 'gradients_atol': 1e-06, 'outputs_atol': 1e-06, 'scalar_state_atol': 1e-06, 'adam_exp_avg_atol': 1e-06, 'adam_exp_avg_sq_atol': 1e-10, 'integer_counts_and_optimizer_steps': 'exact', 'eta': 1.0, 'pc_ticks': 32, 'comparison': 'Per-element abs(candidate-reference) <= atol + rtol*abs(reference); all finite'}

class avg_pc_stream_PCStreamLearner:
    """Persistent own weights/Adam/scaler; no reference agent or gradients input."""

    def __init__(self, config: dict[str, Any], initial: dict[str, Any]):
        self.agent = avg_capture_restore(config, initial)
        self.config = copy.deepcopy(config)

    def step(self, transition: dict[str, Any], noise: dict[str, torch.Tensor]) -> tuple[avg_pc_update_PCUpdate, dict[str, Any]]:
        before = avg_capture_snapshot(self.agent)
        inputs = {'config': self.config, 'parameters': {role: before[role] for role in ('actor', 'critic')}, 'td_scaler': before['td_scaler'], 'episode_return': before['episode_return'], 'transition': transition, 'noise': noise}
        pc = avg_pc_update_PCUpdate(inputs)
        for _ in range(avg_pc_stream_PROTOCOL['pc_ticks']):
            pc.tick(avg_pc_stream_PROTOCOL['eta'])
        gradients = pc.gradients()
        for role in ('actor', 'critic'):
            optimizer = getattr(self.agent, role + '_optimizer')
            optimizer.zero_grad(set_to_none=True)
            for (name, parameter) in getattr(self.agent, role).named_parameters():
                parameter.grad = gradients[role][name].detach().clone()
            optimizer.step()
        avg_capture_restore_scaler(self.agent.td_scaler, pc.scaler_after)
        self.agent.episode_return = pc.episode_return_after
        return (pc, before)

def avg_pc_stream_tensor_check(name: str, reference: Any, candidate: Any, atol: float, *, exact: bool=False) -> dict[str, Any]:

    def as_tensor(value: Any) -> torch.Tensor:
        return torch.as_tensor(value, dtype=torch.float64) if isinstance(value, (float, np.floating)) else torch.as_tensor(value)
    (ref, cand) = (as_tensor(reference), as_tensor(candidate))
    if ref.shape != cand.shape or ref.dtype != cand.dtype:
        return {'name': name, 'passed': False, 'reason': 'shape/dtype mismatch'}
    (ref, cand) = (ref.double(), cand.double())
    difference = (cand - ref).abs()
    finite = bool(torch.isfinite(ref).all() and torch.isfinite(cand).all())
    if not finite:
        return {'name': name, 'passed': False, 'reason': 'nonfinite value'}
    allowance = torch.zeros_like(ref) if exact else atol + avg_pc_stream_PROTOCOL['rtol'] * ref.abs()
    passed = finite and bool((difference <= allowance).all())
    ratio = difference / allowance.clamp_min(torch.finfo(torch.float64).tiny)
    return {'name': name, 'passed': passed, 'max_abs_error': float(difference.max()), 'max_tolerance_ratio': float(ratio.max()) if not exact else 0.0 if passed else None, 'relative_l2_error': float(torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(ref).clamp_min(1e-30))}

def avg_pc_stream_compare_step(reference: AVG, candidate: avg_pc_stream_PCStreamLearner, pc: avg_pc_update_PCUpdate, action: torch.Tensor, log_prob: torch.Tensor, trace: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, list[dict[str, Any]]] = {name: [] for name in ('weights', 'gradients', 'optimizer', 'outputs', 'scalar_state')}
    for role in ('actor', 'critic'):
        ref_params = dict(getattr(reference, role).named_parameters())
        cand_params = dict(getattr(candidate.agent, role).named_parameters())
        if ref_params.keys() != cand_params.keys():
            raise AssertionError('Parameter-set mismatch')
        for key in ref_params:
            checks['weights'].append(avg_pc_stream_tensor_check(f'{role}.{key}', ref_params[key].detach(), cand_params[key].detach(), avg_pc_stream_PROTOCOL['weights_atol']))
            checks['gradients'].append(avg_pc_stream_tensor_check(f'{role}.{key}', trace[role + '_gradients'][key], cand_params[key].grad, avg_pc_stream_PROTOCOL['gradients_atol']))
        ref_optimizer = getattr(reference, role + '_optimizer').state_dict()
        cand_optimizer = getattr(candidate.agent, role + '_optimizer').state_dict()
        if avg_capture_freeze(ref_optimizer['param_groups']) != avg_capture_freeze(cand_optimizer['param_groups']) or ref_optimizer['state'].keys() != cand_optimizer['state'].keys():
            raise AssertionError('Optimizer configuration/state-set mismatch')
        for (key, state) in ref_optimizer['state'].items():
            for (field, value) in state.items():
                checks['optimizer'].append(avg_pc_stream_tensor_check(f'{role}.{key}.{field}', value, cand_optimizer['state'][key][field], avg_pc_stream_PROTOCOL.get('adam_' + field + '_atol', 0.0), exact=field == 'step'))
    ref_outputs = {'actor_current.action': action.detach(), 'actor_current.log_prob': log_prob.detach()}
    ref_outputs.update({name: trace[name]['value'] for name in ('next_value', 'td_error', 'policy_loss', 'critic_loss')})
    ref_outputs.update({f'actor_next.{key}': trace['actor_next'][key]['value'] for key in ('action', 'log_prob')})
    ref_outputs.update({f'{call}.value': trace[call]['value']['value'] for call in ('critic_current', 'critic_next', 'critic_policy')})
    ref_outputs['td_sigma'] = torch.tensor(trace['td_sigma'], dtype=torch.float64)
    for (name, value) in ref_outputs.items():
        checks['outputs'].append(avg_pc_stream_tensor_check(name, value, pc.values[name], avg_pc_stream_PROTOCOL['outputs_atol']))
    for name in ('reward', 'discount', 'return_squared'):
        for (field, value) in vars(getattr(reference.td_scaler, name)).items():
            other = getattr(getattr(candidate.agent.td_scaler, name), field)
            checks['scalar_state'].append(avg_pc_stream_tensor_check(f'{name}.{field}', value, other, avg_pc_stream_PROTOCOL['scalar_state_atol'], exact=field == 'count'))
    checks['scalar_state'].append(avg_pc_stream_tensor_check('episode_return', reference.episode_return, candidate.agent.episode_return, avg_pc_stream_PROTOCOL['scalar_state_atol']))
    return checks

def avg_pc_stream_summarize(checks: dict[str, list[dict[str, Any]]], step: int) -> dict[str, Any]:
    groups = {}
    for (category, items) in checks.items():
        numeric = [item for item in items if item.get('max_tolerance_ratio') is not None]
        worst = max(numeric, key=lambda item: item['max_tolerance_ratio']) if numeric else None
        groups[category] = {'passed': all((item['passed'] for item in items)), 'tensors_checked': len(items), 'failures': sum((not item['passed'] for item in items)), 'max_abs_error': max((item.get('max_abs_error', 0.0) for item in items), default=0.0), 'worst': worst}
    return {'step': step, 'passed': all((group['passed'] for group in groups.values())), 'categories': groups}

def avg_pc_stream_run_stream(output: Path, *, seed: int=7, stages: tuple[int, ...]=(100, 1000), synthetic: bool=False, hidden_units: int=256, replay: dict[str, Any] | None=None) -> dict[str, Any]:
    if not stages or list(stages) != sorted(set(stages)) or stages[0] <= 0:
        raise ValueError('Stages must be strictly increasing positive counts')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists():
        raise FileExistsError(f'Preserving completed audit in {output}; choose a new --output directory')
    (output / 'protocol.json').write_text(json.dumps(avg_pc_stream_PROTOCOL, indent=2) + '\n')
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    (env, wrapper) = (None, None)
    if replay is not None:
        if replay['schema'] != 'avg-controlled-stream-v1':
            raise ValueError('Unsupported stream schema')
        (config, initial) = (replay['config'], replay['initial'])
        reference = avg_capture_restore(config, initial)
        stages = tuple((stage for stage in stages if stage <= len(replay['records'])))
        if not stages:
            raise ValueError('Replay contains fewer records than requested first stage')
        stream = {'schema': 'avg-controlled-stream-v1', 'config': config, 'initial': initial, 'source': replay['source'], 'seed': replay['seed'], 'records': []}
    else:
        if synthetic:
            config = asdict(AVGConfig(obs_dim=17, action_dim=6, hidden_units=hidden_units))
            observation = np.random.default_rng(seed).normal(size=17).astype(np.float32)
        else:
            (env, wrapper) = _make_env(PAPER_CONFIG['env'])
            (observation, _) = env.reset(seed=seed)
            config = asdict(AVGConfig(obs_dim=observation.size, action_dim=env.action_space.shape[0], hidden_units=hidden_units))
        reference = AVG(AVGConfig(**config))
        initial = avg_capture_snapshot(reference)
        stream = {'schema': 'avg-controlled-stream-v1', 'config': config, 'initial': initial, 'source': 'synthetic diagnostic' if synthetic else PAPER_CONFIG['env'], 'seed': seed, 'records': []}
    rng = torch.get_rng_state().clone()
    candidate = avg_pc_stream_PCStreamLearner(config, initial)
    torch.set_rng_state(rng)
    (rows, stage_results, first_failure) = ([], [], None)
    synthetic_rng = np.random.default_rng(seed + 1)
    episodes = 0
    started = time.monotonic()
    try:
        for step in range(1, stages[-1] + 1):
            if replay is not None:
                record = replay['records'][step - 1]
                transition = record['transition']
                torch.set_rng_state(record['rng_before_action'])
                observation = transition['observation'].numpy()
            else:
                record = {'rng_before_action': torch.get_rng_state().clone()}
            actor_trace: dict[str, Any] = {}
            ref_before = avg_capture_snapshot(reference)
            (action, log_prob) = reference.act(observation, trace=actor_trace)
            if replay is None:
                if env is None:
                    next_observation = synthetic_rng.normal(size=17).astype(np.float32)
                    reward = float(synthetic_rng.normal())
                    (terminated, truncated) = (step % 7 == 0, step % 11 == 0)
                else:
                    (next_observation, reward, terminated, truncated, _) = env.step(action.detach().numpy().reshape(-1))
                transition = avg_capture_freeze({'observation': observation, 'next_observation': next_observation, 'reward': float(reward), 'terminated': bool(terminated)})
                record.update({'transition': transition, 'truncated': bool(truncated), 'environment_action': action.detach().clone()})
            else:
                next_observation = transition['next_observation'].numpy()
                (reward, terminated, truncated) = (transition['reward'], transition['terminated'], record['truncated'])
            trace: dict[str, Any] = {}
            reference.update(observation, action, next_observation, reward, terminated, log_prob, trace=trace)
            noise = {'current': actor_trace['standard_normal'], 'next': trace['actor_next']['standard_normal']}
            if replay is not None:
                for key in noise:
                    if not torch.equal(noise[key], record['noise'][key]):
                        raise AssertionError(f'Replay noise mismatch at step {step}')
            else:
                record['noise'] = avg_capture_freeze(noise)
            (pc, cand_before) = candidate.step(transition, record['noise'])
            checks = avg_pc_stream_compare_step(reference, candidate, pc, action, log_prob, trace)
            row = avg_pc_stream_summarize(checks, step)
            rows.append(row)
            stream['records'].append(avg_capture_freeze(record))
            if not row['passed'] and first_failure is None:
                first_failure = {'step': step, 'failed_checks': {category: [item for item in items if not item['passed']] for (category, items) in checks.items() if any((not item['passed'] for item in items))}}
                torch.save({'reference_before': ref_before, 'candidate_before': cand_before, 'reference_after': avg_capture_snapshot(reference), 'candidate_after': avg_capture_snapshot(candidate.agent), 'record': avg_capture_freeze(record), 'pc_predictions': pc.values, 'pc_gradients': pc.gradients()}, output / 'first_divergence.pt')
            if terminated or truncated:
                episodes += 1
                if replay is None and env is not None:
                    (observation, _) = env.reset()
                else:
                    observation = next_observation
            else:
                observation = next_observation
            if step % 25 == 0 or step in stages:
                print(f"step={step} first_divergence={(None if first_failure is None else first_failure['step'])} elapsed={time.monotonic() - started:.1f}s", flush=True)
            if step in stages:
                passed = first_failure is None
                stage_results.append({'steps': step, 'passed': passed})
                if not passed:
                    break
    finally:
        if env is not None:
            stream['normalization_final'] = avg_capture_freeze({'mean': wrapper.obs_rms.mean, 'variance': wrapper.obs_rms.var, 'count': wrapper.obs_rms.count})
            env.close()
    torch.save(stream, output / 'stream.pt')
    torch.save({'reference': avg_capture_snapshot(reference), 'candidate': avg_capture_snapshot(candidate.agent)}, output / 'final_states.pt')
    report = {'schema': 'avg-pc-stream-audit-v1', 'passed': first_failure is None, 'protocol': avg_pc_stream_PROTOCOL, 'source': stream['source'], 'seed': stream['seed'], 'config': config, 'steps_completed': len(rows), 'episodes_ended': episodes, 'stages': stage_results, 'first_divergence': first_failure, 'history': rows, 'wall_seconds': time.monotonic() - started, 'versions': {'torch': str(torch.__version__), 'numpy': np.__version__}, 'sources_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('avg_replication.py', 'avg_replication.py', 'avg_replication.py', 'avg_replication.py')}, 'artifacts_sha256': {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in ('stream.pt', 'final_states.pt', 'protocol.json')}, 'limitations': ['Reference-driven shared stream; candidate actions do not drive the environment.', 'Each learner generates its own current/next actions using common noise; observed transition/reward comes from reference action.', 'Episode resets are logged; no continuous embodied recovery or PC gait result is claimed.', 'Independent copies of reference PyTorch Adam; no optimizer hardware or fixed-point implementation.', 'Fixed-prediction PC gradient computation; no physical locality, RTL parity or speedup claim.']}
    if first_failure is not None:
        report['artifacts_sha256']['first_divergence.pt'] = hashlib.sha256((output / 'first_divergence.pt').read_bytes()).hexdigest()
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def avg_pc_stream_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/avg_pc_stream_walker_seed7'))
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--stages', type=int, nargs='+', default=[100, 1000])
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    replay = torch.load(args.replay, map_location='cpu', weights_only=True) if args.replay else None
    report = avg_pc_stream_run_stream(args.output, seed=args.seed, stages=tuple(args.stages), synthetic=args.synthetic, replay=replay)
    print(json.dumps({key: report[key] for key in ('passed', 'steps_completed', 'stages', 'first_divergence')}, indent=2))
    if not report['passed']:
        raise SystemExit(1)

class avg_pc_closed_loop_ClosedLoopLearner(avg_pc_stream_PCStreamLearner):
    """Own sampler and action/update handshake around the verified PC graph."""

    def __init__(self, config: dict[str, Any], initial: dict[str, Any], rng_state: torch.Tensor):
        super().__init__(config, initial)
        self.generator = torch.Generator(device='cpu')
        self.generator.set_state(rng_state)
        self.pending: dict[str, torch.Tensor] | None = None
        self.updates = 0

    @torch.no_grad()
    def act(self, observation: np.ndarray) -> np.ndarray:
        if self.pending is not None:
            raise RuntimeError('Previous action must receive its transition before another action')
        noise = torch.empty(1, self.config['action_dim']).normal_(generator=self.generator)
        graph = avg_pc_update_PCUpdate({'config': self.config, 'parameters': {'actor': self.agent.actor.state_dict()}, 'observation': torch.as_tensor(observation), 'noise': noise}, phase='act')
        (action, log_prob) = (graph.values['actor_current.action'], graph.values['actor_current.log_prob'])
        if action.requires_grad or log_prob.requires_grad or (not bool((action.abs() <= 1).all())):
            raise AssertionError('Invalid autonomous action')
        self.pending = {'observation': torch.as_tensor(observation).clone(), 'noise': noise, 'action': action.clone(), 'log_prob': log_prob.clone()}
        return action.numpy().reshape(-1).copy()

    def learn(self, next_observation: np.ndarray, reward: float, terminated: bool) -> tuple[avg_pc_update_PCUpdate, dict[str, Any]]:
        if self.pending is None:
            raise RuntimeError('No pending action for this transition')
        pending = self.pending
        next_noise = torch.empty(1, self.config['action_dim']).normal_(generator=self.generator)
        transition = {'observation': pending['observation'], 'next_observation': torch.as_tensor(next_observation), 'reward': float(reward), 'terminated': bool(terminated)}
        (pc, before) = super().step(transition, {'current': pending['noise'], 'next': next_noise})
        if not torch.equal(pc.values['actor_current.action'], pending['action']) or not torch.equal(pc.values['actor_current.log_prob'], pending['log_prob']):
            raise AssertionError('Executed action and learning graph disagree')
        self.pending = None
        self.updates += 1
        return (pc, {'before': before, 'noise_current': pending['noise'], 'noise_next': next_noise})

def avg_pc_closed_loop_finite_state(learner: avg_pc_closed_loop_ClosedLoopLearner) -> None:
    for role in ('actor', 'critic'):
        for parameter in getattr(learner.agent, role).parameters():
            if not torch.isfinite(parameter).all() or parameter.grad is None or (not torch.isfinite(parameter.grad).all()):
                raise FloatingPointError(f'Invalid {role} parameter or gradient')
        for state in getattr(learner.agent, role + '_optimizer').state.values():
            for (field, value) in state.items():
                if not torch.isfinite(value).all():
                    raise FloatingPointError(f'Invalid optimizer {role}.{field}')
            if state['step'].item() != learner.updates:
                raise AssertionError('Optimizer step count does not match control ticks')
    if learner.agent.td_scaler.reward.count != learner.updates:
        raise AssertionError('TD-scaler update count does not match control ticks')

def avg_pc_closed_loop_normalization_state(wrapper: Any) -> dict[str, Any]:
    return avg_capture_freeze({'mean': wrapper.obs_rms.mean, 'variance': wrapper.obs_rms.var, 'count': wrapper.obs_rms.count, 'epsilon': wrapper.epsilon})

def avg_pc_closed_loop_checkpoint(path: Path, learner: avg_pc_closed_loop_ClosedLoopLearner, wrapper: Any, env: Any, step: int, observation: np.ndarray, terminated: bool, truncated: bool) -> None:
    torch.save({'schema': 'avg-pc-closed-loop-checkpoint-v1', 'config': learner.config, 'state': avg_capture_snapshot(learner.agent), 'updates': learner.updates, 'sampler_rng_state': learner.generator.get_state(), 'pending_action': learner.pending, 'step': step, 'observation': avg_capture_freeze(observation), 'normalization': avg_pc_closed_loop_normalization_state(wrapper), 'terminated': bool(terminated), 'truncated': bool(truncated), 'physics_snapshot': avg_capture_freeze({'qpos': env.unwrapped.data.qpos, 'qvel': env.unwrapped.data.qvel, 'time': env.unwrapped.data.time}), 'purpose': 'Inspection at post-update/pre-reset boundary; exact simulator resume is not implemented'}, path)

def avg_pc_closed_loop_gradient_norm(module: Any) -> float:
    return float(torch.stack([parameter.grad.detach().square().sum().double() for parameter in module.parameters()]).sum().sqrt())

def avg_pc_closed_loop_run(output: Path, *, steps: int=10000, smoke_steps: int=100, seed: int=7, checkpoint_every: int=1000, env_factory: Any=None, hidden_units: int=256) -> dict[str, Any]:
    if steps < smoke_steps or smoke_steps <= 0 or checkpoint_every <= 0:
        raise ValueError('Require steps >= smoke_steps > 0 and checkpoint_every > 0')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists():
        raise FileExistsError(f'Preserving completed audit in {output}; choose a new --output directory')
    protocol = {'seed': seed, 'steps': steps, 'smoke_steps': smoke_steps, 'environment': 'injected test environment' if env_factory else PAPER_CONFIG['env'], 'pc_ticks': avg_pc_stream_PROTOCOL['pc_ticks'], 'eta': avg_pc_stream_PROTOCOL['eta'], 'optimizer': 'Independent PyTorch Adam, paper-selected settings', 'initialization': 'Random actor/critic; no transferred gait', 'controller': 'PCUpdate action graph; own CPU Gaussian sampler', 'observation_preprocessing': 'FlattenObservation -> NormalizeObservation', 'environment_action_postprocessing': 'tanh -> existing ClipAction wrapper', 'terminated': 'zero bootstrap; reset environment, preserve learner', 'truncated': 'bootstrap retained; reset environment, preserve learner', 'stability_gate': 'All states/losses/gradients finite; actions bounded; exact act/update recomputation; one optimizer/scaler update per control tick', 'behavioral_claim': 'Integration/stability smoke only; no gait acquisition threshold claimed'}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    (env, wrapper) = (env_factory or _make_env)(PAPER_CONFIG['env'])
    start = time.monotonic()
    (completed, failure, stage_results) = (0, None, [])
    (rows, episodes, checkpoints) = ([], [], [])
    action_matches = 0
    try:
        (observation, _) = env.reset(seed=seed)
        config = asdict(AVGConfig(obs_dim=int(observation.size), action_dim=int(env.action_space.shape[0]), hidden_units=hidden_units))
        initial = avg_capture_snapshot(AVG(AVGConfig(**config)))
        sampler_initial = torch.get_rng_state().clone()
        learner = avg_pc_closed_loop_ClosedLoopLearner(config, initial, sampler_initial)
        torch.save({'config': config, 'initial': initial, 'sampler_rng_state': sampler_initial, 'normalization': avg_pc_closed_loop_normalization_state(wrapper)}, output / 'initial.pt')
        (obs_dim, action_dim) = (config['obs_dim'], config['action_dim'])
        trajectory = {'observation': np.empty((steps, obs_dim), dtype=np.float64), 'next_observation': np.empty((steps, obs_dim), dtype=np.float64), 'action': np.empty((steps, action_dim), dtype=np.float32), 'noise_current': np.empty((steps, action_dim), dtype=np.float32), 'noise_next': np.empty((steps, action_dim), dtype=np.float32), 'reward': np.empty(steps), 'terminated': np.empty(steps, dtype=bool), 'truncated': np.empty(steps, dtype=bool)}
        (ep_return, ep_length) = (0.0, 0)
        fields = ['step', 'reward', 'terminated', 'truncated', 'policy_loss', 'critic_loss', 'td_sigma', 'actor_grad_norm', 'critic_grad_norm', 'actor_update_l2', 'critic_update_l2', 'actor_feature_norm', 'critic_feature_norm', 'action_abs_max', 'elapsed_seconds']
        with (output / 'steps.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            with torch.no_grad():
                for step in range(1, steps + 1):
                    action = learner.act(observation)
                    (next_observation, reward, terminated, truncated, _) = env.step(action)
                    (pc, diagnostic) = learner.learn(next_observation, float(reward), bool(terminated))
                    avg_pc_closed_loop_finite_state(learner)
                    if not np.isfinite(reward) or not np.isfinite(next_observation).all():
                        raise FloatingPointError('Nonfinite environment transition')
                    action_matches += 1
                    row = {'step': step, 'reward': float(reward), 'terminated': bool(terminated), 'truncated': bool(truncated), 'policy_loss': float(pc.values['policy_loss']), 'critic_loss': float(pc.values['critic_loss']), 'td_sigma': float(pc.values['td_sigma']), 'actor_grad_norm': avg_pc_closed_loop_gradient_norm(learner.agent.actor), 'critic_grad_norm': avg_pc_closed_loop_gradient_norm(learner.agent.critic), 'actor_feature_norm': float(pc.values['actor_current.feature_norm']), 'critic_feature_norm': float(pc.values['critic_current.feature_norm']), 'action_abs_max': float(np.abs(action).max()), 'elapsed_seconds': time.monotonic() - start}
                    for role in ('actor', 'critic'):
                        row[role + '_update_l2'] = float(torch.stack([(value - diagnostic['before'][role][name]).double().square().sum() for (name, value) in getattr(learner.agent, role).state_dict().items()]).sum().sqrt())
                    if not all((np.isfinite(value) for value in row.values())):
                        raise FloatingPointError('Nonfinite diagnostic')
                    writer.writerow(row)
                    rows.append(row)
                    index = step - 1
                    for (key, value) in [('observation', observation), ('next_observation', next_observation), ('action', action), ('reward', reward), ('terminated', terminated), ('truncated', truncated)]:
                        trajectory[key][index] = value
                    trajectory['noise_current'][index] = diagnostic['noise_current'].numpy().reshape(-1)
                    trajectory['noise_next'][index] = diagnostic['noise_next'].numpy().reshape(-1)
                    completed = step
                    ep_return += float(reward)
                    ep_length += 1
                    if terminated or truncated:
                        episodes.append({'end_step': step, 'return': ep_return, 'length': ep_length, 'terminated': bool(terminated), 'truncated': bool(truncated), 'completed': True})
                        (ep_return, ep_length) = (0.0, 0)
                    if step == smoke_steps or step == steps or step % checkpoint_every == 0:
                        name = f'checkpoint_{step:06d}.pt'
                        avg_pc_closed_loop_checkpoint(output / name, learner, wrapper, env, step, next_observation, terminated, truncated)
                        checkpoints.append(name)
                        file.flush()
                    if step in (smoke_steps, steps):
                        if not any((row['actor_update_l2'] > 0 for row in rows)) or not any((row['critic_update_l2'] > 0 for row in rows)):
                            raise AssertionError('Both roles must show actual parameter updates')
                        stage_results.append({'steps': step, 'passed': True, 'elapsed_seconds': time.monotonic() - start})
                    if step % 250 == 0 or step in (smoke_steps, steps):
                        elapsed = time.monotonic() - start
                        print(f"step={step}/{steps} episodes={len(episodes)} steps_per_second={step / elapsed:.2f} last_return={(None if not episodes else round(episodes[-1]['return'], 3))}", flush=True)
                    observation = next_observation
                    if (terminated or truncated) and step < steps:
                        (observation, _) = env.reset()
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error), 'completed_steps': completed}
        if 'learner' in locals():
            torch.save({'failure': failure, 'state': avg_capture_snapshot(learner.agent), 'sampler_rng_state': learner.generator.get_state(), 'pending_action': learner.pending}, output / 'failure.pt')
    finally:
        if 'trajectory' in locals():
            np.savez_compressed(output / 'trajectory.npz', **{key: value[:completed] for (key, value) in trajectory.items()})
        norm_final = avg_pc_closed_loop_normalization_state(wrapper)
        env.close()
    if 'ep_length' in locals() and ep_length:
        episodes.append({'end_step': completed, 'return': ep_return, 'length': ep_length, 'terminated': False, 'truncated': False, 'completed': False})
    with (output / 'episodes.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['end_step', 'return', 'length', 'terminated', 'truncated', 'completed'])
        writer.writeheader()
        writer.writerows(episodes)
    elapsed = time.monotonic() - start
    completed_episodes = [episode for episode in episodes if episode['completed']]
    returns = [episode['return'] for episode in completed_episodes]
    report = {'schema': 'avg-pc-closed-loop-audit-v1', 'passed': failure is None and completed == steps, 'protocol': protocol, 'steps_completed': completed, 'stages': stage_results, 'failure': failure, 'action_update_exact_matches': action_matches, 'completed_episodes': len(returns), 'return_first_10_mean': float(np.mean(returns[:10])) if returns else None, 'return_last_10_mean': float(np.mean(returns[-10:])) if returns else None, 'return_max': float(np.max(returns)) if returns else None, 'episode_length_max': max((episode['length'] for episode in completed_episodes), default=0), 'wall_seconds': elapsed, 'steps_per_second': completed / elapsed, 'normalization_final_count': norm_final['count'], 'checkpoints': checkpoints, 'versions': {'torch': str(torch.__version__), 'numpy': np.__version__}, 'sources_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('avg_replication.py', 'avg_replication.py', 'avg_replication.py', 'avg_replication.py', 'avg_replication.py')}, 'limitations': ['One-seed 100/10000-step integration and stability run, not paper-scale gait acquisition.', 'Environment resets only on termination/truncation; learner/Adam/scaler are retained.', 'PyTorch Adam and floating-point native math remain; no hardware or fixed-point claim.', 'Inspection checkpoints do not establish exact simulator resume.']}
    for metric in ('policy_loss', 'critic_loss', 'td_sigma', 'actor_grad_norm', 'critic_grad_norm', 'actor_feature_norm', 'critic_feature_norm'):
        values = [row[metric] for row in rows]
        report[metric] = {'min': min(values), 'max': max(values), 'first_100_mean': float(np.mean(values[:100])), 'last_100_mean': float(np.mean(values[-100:]))} if values else None
    if env_factory is None:
        report['versions'].update({name: importlib.metadata.version(name) for name in ('gymnasium', 'mujoco')})
    artifacts = ['protocol.json', 'initial.pt', 'steps.csv', 'episodes.csv', 'trajectory.npz', *checkpoints]
    if failure is not None and (output / 'failure.pt').exists():
        artifacts.append('failure.pt')
    report['artifacts_sha256'] = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in artifacts if (output / name).exists()}
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def avg_pc_closed_loop_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/avg_pc_closed_loop_walker_seed7_10k'))
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--smoke-steps', type=int, default=100)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    report = avg_pc_closed_loop_run(args.output, steps=args.steps, smoke_steps=args.smoke_steps, seed=args.seed)
    print(json.dumps({key: report[key] for key in ('passed', 'steps_completed', 'stages', 'failure', 'steps_per_second', 'return_first_10_mean', 'return_last_10_mean')}, indent=2))
    if not report['passed']:
        raise SystemExit(1)

def run_avg_software_tool():
    index = sys.argv.index('--avg-tool')
    if len(sys.argv) <= index + 1:
        raise SystemExit('--avg-tool requires one of: capture, graph, pc-features, pc-update, pc-stream, pc-closed-loop')
    mode = sys.argv.pop(index + 1)
    sys.argv.pop(index)
    commands = {'capture': 'avg_capture_main', 'graph': 'avg_graph_main', 'pc-features': 'avg_pc_features_main', 'pc-update': 'avg_pc_update_main', 'pc-stream': 'avg_pc_stream_main', 'pc-closed-loop': 'avg_pc_closed_loop_main'}
    if mode not in commands:
        raise SystemExit('Unknown AVG software mode: ' + mode)
    return globals()[commands[mode]]()

if __name__ == "__main__":
    main()
