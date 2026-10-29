#!/usr/bin/env python3
"""Slim Millidge-style Walker inference-engine reference.

This file intentionally keeps one understandable object in view:

    Millidge Algorithm-1-style active-inference objectives
    + the same practical deep-learning stabilizers used in the Julia code:
      replay memory, minibatches, Adam, warmup, and target networks.

It is a reference gait-acquisition learner. It is not a strict Algorithm 1
claim and not a hardware-faithful/local-RTL claim.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Sequence
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_OUTPUT = "runs/millidge_m3/policy_objective_ablation_seed7_500k"




class ObservationAutoencoder(nn.Module):
    """Auxiliary encoder/decoder observer: o -> z -> reconstructed o."""

    def __init__(self, observation_dim: int, latent_dim: int = 17, hidden_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, observation_dim),
        )

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        observations = observations.to(device=device, dtype=dtype)
        latent = self.encoder(observations)
        reconstruction = self.decoder(latent)
        return latent, reconstruction


class TransitionModel(nn.Module):
    """Auxiliary Walker transition model: predicts successor observation from (s, a)."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, observation_dim),
        )

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        observations = observations.to(device=device, dtype=dtype)
        actions = actions.to(device=device, dtype=dtype)
        return self.net(torch.cat([observations, actions], dim=1))


class GUncertaintyEnsemble(nn.Module):
    """Auxiliary bootstrap heads used only to estimate epistemic G uncertainty."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        heads: int = 5,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        input_dim = observation_dim + action_dim
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(heads)
        ])

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        inputs = torch.cat((
            observations.to(device=device, dtype=dtype),
            actions.to(device=device, dtype=dtype),
        ), dim=1)
        return torch.cat([head(inputs) for head in self.heads], dim=1)


def actor_statistics(actor: nn.Module, state: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return mean/log_std/std from the SB3 SAC actor distribution."""
    features = actor.extract_features(state, actor.features_extractor)
    latent = actor.latent_pi(features)
    mean = actor.mu(latent)
    log_std = actor.log_std(latent)
    log_std = torch.clamp(log_std, getattr(actor, "LOG_STD_MIN", -20), getattr(actor, "LOG_STD_MAX", 2))
    std = torch.exp(log_std)
    return mean, log_std, std


def gaussian_policy_kl(
    old_mean: torch.Tensor,
    old_log_std: torch.Tensor,
    new_mean: torch.Tensor,
    new_log_std: torch.Tensor,
) -> torch.Tensor:
    """Mean KL(old || new) for the actor's unsquashed diagonal Gaussians."""
    variance_ratio = torch.exp(2.0 * (old_log_std - new_log_std))
    mean_term = (old_mean - new_mean).pow(2) * torch.exp(-2.0 * new_log_std)
    per_dimension = new_log_std - old_log_std + 0.5 * (variance_ratio + mean_term - 1.0)
    return per_dimension.sum(dim=1).mean()


def actor_optimizer_step_with_kl_bound(
    actor: nn.Module,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    *,
    monitor: bool,
    max_kl: float,
    bisection_steps: int,
) -> dict[str, float] | None:
    """Apply Adam, optionally scaling its weight commit to satisfy a policy KL bound."""
    if not monitor and max_kl <= 0.0:
        optimizer.step()
        return None

    with torch.no_grad():
        old_mean, old_log_std, _ = actor_statistics(actor, observations)
        old_parameters = [parameter.detach().clone() for parameter in actor.parameters()]

    optimizer.step()

    with torch.no_grad():
        proposed_parameters = [parameter.detach().clone() for parameter in actor.parameters()]
        proposed_mean, proposed_log_std, _ = actor_statistics(actor, observations)
        raw_kl = gaussian_policy_kl(
            old_mean,
            old_log_std,
            proposed_mean,
            proposed_log_std,
        )
        raw_kl_value = float(raw_kl)
        commit_scale = 1.0
        committed_kl_value = raw_kl_value

        if max_kl > 0.0 and (not np.isfinite(raw_kl_value) or raw_kl_value > max_kl):
            low = 0.0
            high = 1.0
            for _ in range(bisection_steps):
                midpoint = 0.5 * (low + high)
                for parameter, old, proposed in zip(
                    actor.parameters(), old_parameters, proposed_parameters, strict=True
                ):
                    parameter.copy_(old + midpoint * (proposed - old))
                candidate_mean, candidate_log_std, _ = actor_statistics(actor, observations)
                candidate_kl = float(gaussian_policy_kl(
                    old_mean,
                    old_log_std,
                    candidate_mean,
                    candidate_log_std,
                ))
                if np.isfinite(candidate_kl) and candidate_kl <= max_kl:
                    low = midpoint
                else:
                    high = midpoint

            commit_scale = low
            for parameter, old, proposed in zip(
                actor.parameters(), old_parameters, proposed_parameters, strict=True
            ):
                parameter.copy_(old + commit_scale * (proposed - old))
            committed_mean, committed_log_std, _ = actor_statistics(actor, observations)
            committed_kl_value = float(gaussian_policy_kl(
                old_mean,
                old_log_std,
                committed_mean,
                committed_log_std,
            ))

    return {
        "raw_kl": raw_kl_value,
        "committed_kl": committed_kl_value,
        "commit_scale": commit_scale,
    }


def log_probability(
    raw_action: torch.Tensor,
    squashed_action: torch.Tensor,
    mean: torch.Tensor,
    log_std: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Tanh-Gaussian log probability matching SAC's action distribution."""
    gaussian = -0.5 * (((raw_action - mean) / std) ** 2 + 2.0 * log_std + np.log(2.0 * np.pi))
    squash = torch.log(1.0 - squashed_action.pow(2) + 1e-6)
    return (gaussian - squash).sum(dim=1, keepdim=True)


def variational_policy_loss(
    actor: nn.Module,
    critic: nn.Module,
    state: torch.Tensor,
    temperature: torch.Tensor,
    samples: int,
) -> torch.Tensor:
    """Continuous-action score-function approximation to Millidge's policy term."""
    actor_dtype = next(actor.parameters()).dtype
    repeated = state.to(dtype=actor_dtype).repeat_interleave(samples, dim=0)
    mean, log_std, std = actor_statistics(actor, repeated)
    with torch.no_grad():
        raw_action = mean + std * torch.randn_like(mean)
        action = torch.tanh(raw_action)
    log_prob = log_probability(raw_action, action, mean, log_std, std)
    with torch.no_grad():
        minimum_q = torch.cat(critic(repeated, action), dim=1).min(dim=1, keepdim=True).values
        energy = log_prob.detach() - minimum_q / temperature
        energy = energy.reshape(-1, samples)
        energy -= energy.mean(dim=1, keepdim=True)
    return (energy.reshape(-1, 1) * log_prob).mean() * temperature


def replay_supported_variational_policy_loss(
    actor: nn.Module,
    critic: nn.Module,
    state: torch.Tensor,
    replay_action: torch.Tensor,
    temperature: torch.Tensor,
    samples: int,
    support_radius: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Variational policy loss restricted to actions near recalled real actions."""
    actor_dtype = next(actor.parameters()).dtype
    repeated = state.to(dtype=actor_dtype).repeat_interleave(samples, dim=0)
    repeated_replay_action = replay_action.to(dtype=actor_dtype).repeat_interleave(
        samples, dim=0
    )
    mean, log_std, std = actor_statistics(actor, repeated)
    with torch.no_grad():
        raw_action = mean + std * torch.randn_like(mean)
        action = torch.tanh(raw_action)
        support_distance = torch.sqrt(
            (action - repeated_replay_action).pow(2).mean(dim=1) + 1e-12
        ).reshape(-1, samples)
        support_mask = support_distance <= support_radius

    log_prob = log_probability(raw_action, action, mean, log_std, std)
    with torch.no_grad():
        minimum_q = torch.cat(critic(repeated, action), dim=1).min(
            dim=1, keepdim=True
        ).values
        energy = (log_prob.detach() - minimum_q / temperature).reshape(-1, samples)
        mask = support_mask.to(dtype=energy.dtype)
        supported_count = mask.sum(dim=1, keepdim=True)
        supported_mean = (energy * mask).sum(dim=1, keepdim=True) / supported_count.clamp_min(1.0)
        centered_energy = (energy - supported_mean) * mask

    per_sample_loss = centered_energy.reshape(-1, 1) * log_prob
    per_state_loss = per_sample_loss.reshape(-1, samples).sum(dim=1) / supported_count.squeeze(1).clamp_min(1.0)
    loss = per_state_loss.mean() * temperature
    metrics = {
        "support_fraction": float(support_mask.float().mean()),
        "supported_state_fraction": float((supported_count > 0).float().mean()),
        "support_distance_mean": float(support_distance.mean()),
        "support_distance_p95": float(torch.quantile(support_distance, 0.95)),
    }
    return loss, metrics


def evaluate_walker(model, seed: int, episodes: int) -> tuple[list[float], list[int]]:
    """Deterministic Walker2d evaluation used by the result ledger."""
    return evaluate_walker_under_gravity(model, seed, episodes, gravity_scale=1.0)


def evaluate_walker_under_gravity(
    model, seed: int, episodes: int, gravity_scale: float
) -> tuple[list[float], list[int]]:
    """Deterministic Walker2d evaluation with a persistent gravity multiplier."""
    eval_env = gym.make("Walker2d-v5")
    base_gravity = np.asarray(eval_env.unwrapped.model.opt.gravity, dtype=np.float64).copy()
    returns: list[float] = []
    lengths: list[int] = []
    try:
        for episode in range(episodes):
            observation, _ = eval_env.reset(seed=seed + 100_000 + episode)
            eval_env.unwrapped.model.opt.gravity[:] = base_gravity * gravity_scale
            total = 0.0
            for step in range(1000):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = eval_env.step(action)
                total += float(reward)
                if terminated or truncated:
                    break
            returns.append(total)
            lengths.append(step + 1)
    finally:
        eval_env.close()
    return returns, lengths


def evaluate_walker_with_value_diagnostics(
    model,
    seed: int,
    episodes: int,
    discount: float,
    uncertainty_ensemble: GUncertaintyEnsemble | None = None,
) -> tuple[list[float], list[int], dict[str, float]]:
    """Evaluate deterministic behavior and compare G predictions with realized returns."""
    eval_env = gym.make("Walker2d-v5")
    returns: list[float] = []
    lengths: list[int] = []
    initial_g: list[float] = []
    discounted_returns: list[float] = []
    q_gaps: list[float] = []
    saturated_action_fractions: list[float] = []
    uncertainty_values: list[float] = []
    absolute_g_errors: list[float] = []
    try:
        for episode in range(episodes):
            observation, _ = eval_env.reset(seed=seed + 100_000 + episode)
            rewards: list[float] = []
            episode_g: list[float] = []
            episode_gaps: list[float] = []
            episode_uncertainty: list[float] = []
            saturated = 0
            action_values = 0
            for step in range(1000):
                action, _ = model.predict(observation, deterministic=True)
                observation_tensor, _ = model.policy.obs_to_tensor(observation)
                critic_dtype = next(model.critic.parameters()).dtype
                observation_tensor = observation_tensor.to(dtype=critic_dtype)
                action_tensor = torch.as_tensor(
                    action,
                    device=observation_tensor.device,
                    dtype=critic_dtype,
                ).reshape(1, -1)
                with torch.no_grad():
                    q_values = torch.cat(
                        model.critic(observation_tensor, action_tensor), dim=1
                    )
                    if uncertainty_ensemble is not None:
                        ensemble_values = uncertainty_ensemble(
                            observation_tensor, action_tensor
                        )
                        episode_uncertainty.append(float(
                            ensemble_values.std(dim=1, unbiased=False).item()
                        ))
                episode_g.append(float(q_values.min(dim=1).values.item()))
                episode_gaps.append(float((q_values[:, 0] - q_values[:, 1]).abs().item()))
                saturated += int(np.count_nonzero(np.abs(action) >= 0.95))
                action_values += int(np.size(action))
                observation, reward, terminated, truncated, _ = eval_env.step(action)
                rewards.append(float(reward))
                if terminated or truncated:
                    break
            total = float(np.sum(rewards))
            discounted = float(sum((discount ** index) * reward for index, reward in enumerate(rewards)))
            returns.append(total)
            lengths.append(step + 1)
            initial_g.append(episode_g[0])
            discounted_returns.append(discounted)
            q_gaps.append(float(np.mean(episode_gaps)))
            saturated_action_fractions.append(saturated / max(action_values, 1))
            if episode_uncertainty:
                return_to_go = 0.0
                episode_returns_to_go = [0.0] * len(rewards)
                for index in range(len(rewards) - 1, -1, -1):
                    return_to_go = rewards[index] + discount * return_to_go
                    episode_returns_to_go[index] = return_to_go
                uncertainty_values.extend(episode_uncertainty)
                absolute_g_errors.extend(
                    abs(g_value - realized_value)
                    for g_value, realized_value in zip(
                        episode_g, episode_returns_to_go, strict=True
                    )
                )
    finally:
        eval_env.close()

    predicted = np.asarray(initial_g, dtype=np.float64)
    realized = np.asarray(discounted_returns, dtype=np.float64)
    diagnostics = {
        "initial_g_mean": float(np.mean(predicted)),
        "discounted_return_mean": float(np.mean(realized)),
        "initial_g_bias": float(np.mean(predicted - realized)),
        "initial_g_rmse": float(np.sqrt(np.mean((predicted - realized) ** 2))),
        "critic_head_gap_mean": float(np.mean(q_gaps)),
        "action_saturation_fraction": float(np.mean(saturated_action_fractions)),
    }
    if uncertainty_values:
        uncertainty = np.asarray(uncertainty_values, dtype=np.float64)
        absolute_error = np.asarray(absolute_g_errors, dtype=np.float64)
        correlation = (
            float(np.corrcoef(uncertainty, absolute_error)[0, 1])
            if np.std(uncertainty) > 0.0 and np.std(absolute_error) > 0.0
            else 0.0
        )
        shuffled = np.roll(uncertainty, max(1, uncertainty.size // 3))
        shuffled_correlation = (
            float(np.corrcoef(shuffled, absolute_error)[0, 1])
            if np.std(shuffled) > 0.0 and np.std(absolute_error) > 0.0
            else 0.0
        )
        high = uncertainty >= np.quantile(uncertainty, 0.75)
        low = uncertainty <= np.quantile(uncertainty, 0.25)
        diagnostics.update({
            "g_uncertainty_mean": float(np.mean(uncertainty)),
            "g_uncertainty_error_correlation": correlation,
            "shuffled_uncertainty_error_correlation": shuffled_correlation,
            "high_uncertainty_error_mean": float(np.mean(absolute_error[high])),
            "low_uncertainty_error_mean": float(np.mean(absolute_error[low])),
            "uncertainty_samples": int(uncertainty.size),
        })
    return returns, lengths, diagnostics


class WalkerPerturbationWrapper(gym.Wrapper):
    """Apply a persistent Walker physics perturbation at a chosen control step."""

    def __init__(self, env: gym.Env, perturbation_step: int, gravity_scale: float) -> None:
        super().__init__(env)
        self.perturbation_step = int(perturbation_step)
        self.gravity_scale = float(gravity_scale)
        self.total_steps = 0
        self.reset_count = 0
        self.done_steps: list[int] = []
        self.episode_returns: list[float] = []
        self.episode_lengths: list[int] = []
        self._episode_return = 0.0
        self._episode_length = 0
        self._perturbation_applied = False
        self._perturbation_applied_step: int | None = None
        self._base_gravity = np.asarray(self.unwrapped.model.opt.gravity, dtype=np.float64).copy()

    def _maybe_apply_perturbation(self) -> None:
        if self.perturbation_step < 0 or self._perturbation_applied:
            return
        if self.total_steps >= self.perturbation_step:
            self.unwrapped.model.opt.gravity[:] = self._base_gravity * self.gravity_scale
            self._perturbation_applied = True
            self._perturbation_applied_step = self.total_steps

    def reset(self, **kwargs):
        self.reset_count += 1
        observation, info = self.env.reset(**kwargs)
        self._episode_return = 0.0
        self._episode_length = 0
        self._maybe_apply_perturbation()
        return observation, info

    def step(self, action):
        self._maybe_apply_perturbation()
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.total_steps += 1
        self._episode_return += float(reward)
        self._episode_length += 1
        done = bool(terminated or truncated)
        if done:
            self.done_steps.append(self.total_steps)
            self.episode_returns.append(float(self._episode_return))
            self.episode_lengths.append(int(self._episode_length))
        return observation, reward, terminated, truncated, info

    def diagnostics(self) -> dict[str, object]:
        return {
            "perturbation_step": self.perturbation_step,
            "gravity_scale": self.gravity_scale,
            "perturbation_applied": self._perturbation_applied,
            "perturbation_applied_step": self._perturbation_applied_step,
            "total_steps_seen": self.total_steps,
            "reset_count": self.reset_count,
            "done_steps": self.done_steps,
            "episode_returns": self.episode_returns,
            "episode_lengths": self.episode_lengths,
            "current_episode_return": float(self._episode_return),
            "current_episode_length": int(self._episode_length),
            "continuous_no_reset_valid": bool(len(self.done_steps) == 0 and self.reset_count <= 1),
        }


def make_walker_training_env(args: argparse.Namespace) -> gym.Env:
    env = gym.make("Walker2d-v5")
    if args.software_perturbation_step >= 0:
        env = WalkerPerturbationWrapper(
            env,
            perturbation_step=args.software_perturbation_step,
            gravity_scale=args.software_perturbation_gravity_scale,
        )
    return env


def positive_period(value: int, flag: str) -> int:
    if value < 1:
        raise SystemExit(f"{flag} must be at least 1")
    return value


def local_slow_copy_update(source: nn.Module, target: nn.Module, rate: float) -> None:
    """Per-parameter slow target copy: w_slow <- (1-rate) w_slow + rate w_fast."""
    with torch.no_grad():
        for fast, slow in zip(source.parameters(), target.parameters(), strict=True):
            slow.mul_(1.0 - rate).add_(fast, alpha=rate)


def local_stat_copy_update(source_stats: Sequence[torch.Tensor], target_stats: Sequence[torch.Tensor]) -> None:
    """Copy non-synaptic running stats when a backend exposes them."""
    with torch.no_grad():
        for fast, slow in zip(source_stats, target_stats, strict=True):
            slow.copy_(fast)


@dataclass
class LocalBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor


def local_batch_from_replay_data(replay_data) -> LocalBatch:
    """Convert SB3 replay samples to the explicit batch record used by audits."""
    return LocalBatch(
        observations=replay_data.observations,
        actions=replay_data.actions,
        rewards=replay_data.rewards,
        next_observations=replay_data.next_observations,
        dones=replay_data.dones,
    )


def local_batch_from_replay_slots(model, indices: np.ndarray, device: torch.device) -> LocalBatch:
    """Read fixed replay slots as a candidate local scheduled batch."""
    buffer = model.replay_buffer
    observations = buffer.observations[indices]
    actions = buffer.actions[indices]
    rewards = buffer.rewards[indices]
    next_observations = buffer.next_observations[indices]
    dones = buffer.dones[indices]
    if observations.ndim >= 3 and observations.shape[1] == 1:
        observations = observations[:, 0]
        actions = actions[:, 0]
        rewards = rewards[:, 0]
        next_observations = next_observations[:, 0]
        dones = dones[:, 0]
    return LocalBatch(
        observations=torch.as_tensor(observations, dtype=torch.float32, device=device),
        actions=torch.as_tensor(actions, dtype=torch.float32, device=device),
        rewards=torch.as_tensor(rewards, dtype=torch.float32, device=device).reshape(-1, 1),
        next_observations=torch.as_tensor(next_observations, dtype=torch.float32, device=device),
        dones=torch.as_tensor(dones, dtype=torch.float32, device=device).reshape(-1, 1),
    )



def _np_from_tensor(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _flatten_state_dict(prefix: str, state: dict[str, object], out: dict[str, np.ndarray]) -> None:
    for key, value in state.items():
        safe_key = key.replace('.', '__')
        full_key = f"{prefix}__{safe_key}"
        if isinstance(value, torch.Tensor):
            out[full_key] = _np_from_tensor(value)
        elif isinstance(value, dict):
            _flatten_state_dict(full_key, value, out)
        elif isinstance(value, (int, float, np.number)):
            out[full_key] = np.asarray(value)


def _optimizer_state_arrays(prefix: str, optimizer: torch.optim.Optimizer | None, out: dict[str, np.ndarray]) -> dict[str, object] | None:
    if optimizer is None:
        return None
    state = optimizer.state_dict()
    summary = {
        "param_groups": [
            {key: value for key, value in group.items() if key != "params"}
            for group in state.get("param_groups", [])
        ],
        "param_group_param_counts": [len(group.get("params", [])) for group in state.get("param_groups", [])],
        "state_keys": [int(key) for key in state.get("state", {}).keys()],
    }
    for param_key, param_state in state.get("state", {}).items():
        if isinstance(param_state, dict):
            for state_key, value in param_state.items():
                if isinstance(value, torch.Tensor):
                    out[f"{prefix}__state_{int(param_key)}__{state_key}"] = _np_from_tensor(value)
                elif isinstance(value, (int, float, np.number)):
                    out[f"{prefix}__state_{int(param_key)}__{state_key}"] = np.asarray(value)
    return summary


def _module_state_arrays(prefix: str, module: nn.Module | None, out: dict[str, np.ndarray]) -> list[str]:
    if module is None:
        return []
    keys = []
    for key, value in module.state_dict().items():
        safe_key = key.replace('.', '__')
        out[f"{prefix}__{safe_key}"] = _np_from_tensor(value)
        keys.append(key)
    return keys


def _batch_arrays(prefix: str, replay_data, out: dict[str, np.ndarray]) -> dict[str, object]:
    fields = {
        "observations": replay_data.observations,
        "actions": replay_data.actions,
        "rewards": replay_data.rewards,
        "next_observations": replay_data.next_observations,
        "dones": replay_data.dones,
    }
    discounts = replay_data.discounts if replay_data.discounts is not None else None
    if discounts is not None:
        fields["discounts"] = discounts
    summary: dict[str, object] = {}
    for name, value in fields.items():
        array = _np_from_tensor(value)
        out[f"{prefix}__{name}"] = array
        summary[name] = {"shape": list(array.shape), "dtype": str(array.dtype)}
    return summary


def _state_hash(arrays: dict[str, np.ndarray], prefix: str) -> str:
    import hashlib
    digest = hashlib.sha256()
    for key in sorted(k for k in arrays if k.startswith(prefix)):
        value = np.ascontiguousarray(arrays[key])
        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def export_forced_packet_npz(
    *,
    path: Path,
    args: argparse.Namespace,
    model,
    transition_model: nn.Module | None,
    transition_optimizer: torch.optim.Optimizer | None,
    replay_data,
    update_index: int,
    ent_coef: torch.Tensor,
    transition_precision,
    transition_coupling,
    entropy_log_prob: torch.Tensor | None = None,
    when: str,
) -> dict[str, object]:
    arrays: dict[str, np.ndarray] = {}
    arrays["torch_rng_state_before_update"] = torch.random.get_rng_state().cpu().numpy()
    if torch.cuda.is_available():
        for idx, state in enumerate(torch.cuda.get_rng_state_all()):
            arrays[f"cuda_rng_state_before_update_{idx}"] = state.cpu().numpy()
    batch_summary = _batch_arrays("replay_batch", replay_data, arrays)
    before_keys = {
        "actor": _module_state_arrays("before__actor", model.actor, arrays),
        "critic": _module_state_arrays("before__critic", model.critic, arrays),
        "critic_target": _module_state_arrays("before__critic_target", model.critic_target, arrays),
        "transition": _module_state_arrays("before__transition", transition_model, arrays),
    }
    opt_before = {
        "actor": _optimizer_state_arrays("before__actor_optimizer", model.actor.optimizer, arrays),
        "critic": _optimizer_state_arrays("before__critic_optimizer", model.critic.optimizer, arrays),
        "entropy": _optimizer_state_arrays("before__entropy_optimizer", model.ent_coef_optimizer, arrays),
        "transition": _optimizer_state_arrays("before__transition_optimizer", transition_optimizer, arrays),
    }
    if model.log_ent_coef is not None:
        arrays["before__log_ent_coef"] = _np_from_tensor(model.log_ent_coef)
    arrays["before__ent_coef_detached"] = _np_from_tensor(ent_coef.detach())
    if entropy_log_prob is not None:
        arrays["cached__entropy_log_prob"] = _np_from_tensor(entropy_log_prob.detach())
    previous_ema = getattr(model, "_transition_error_ema", None)
    if isinstance(previous_ema, torch.Tensor):
        arrays["before__transition_error_ema"] = _np_from_tensor(previous_ema)

    path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = path.with_suffix(".npz")
    meta = {
        "format": "forced_packet_actual_walker_update_v1",
        "claim_boundary": "One real update packet from the accepted Walker learner path. This is not a retuned learner and not a GDS claim.",
        "when": when,
        "update_index": int(update_index),
        "seed": int(args.seed),
        "policy_objective": args.policy_objective,
        "batch_size": int(args.batch_size),
        "policy_samples": int(args.policy_samples),
        "transition_aux_mode": args.transition_aux_mode,
        "transition_model_weight": float(args.transition_model_weight),
        "transition_coupling_form": args.transition_coupling_form,
        "transition_max_coupling": float(args.transition_max_coupling),
        "transition_precision_scale": float(args.transition_precision_scale),
        "transition_precision_ema_rate": float(args.transition_precision_ema_rate),
        "transition_precision_threshold": float(args.transition_precision_threshold),
        "entropy_mode": args.entropy_mode,
        "target_rate": float(args.target_rate),
        "discount": float(args.discount),
        "learning_starts": int(args.learning_starts),
        "buffer_size": int(args.buffer_size),
        "timesteps_requested": int(args.timesteps),
        "replay_batch": batch_summary,
        "state_keys": before_keys,
        "optimizer_summaries_before": opt_before,
        "ent_coef_before": float(ent_coef.detach()),
        "transition_precision_before": float(transition_precision.detach()) if isinstance(transition_precision, torch.Tensor) else float(transition_precision),
        "transition_coupling_before": float(transition_coupling.detach()) if isinstance(transition_coupling, torch.Tensor) else float(transition_coupling),
        "npz": str(npz_path),
        "hardware_claim": False,
        "passed": True,
    }
    arrays["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(npz_path, **arrays)
    meta["before_hash"] = _state_hash(arrays, "before__")
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="ascii")
    return meta


def finalize_forced_packet_npz(
    *,
    path: Path,
    model,
    transition_model: nn.Module | None,
    transition_optimizer: torch.optim.Optimizer | None,
    extra_arrays: dict[str, torch.Tensor] | None = None,
) -> dict[str, object]:
    npz_path = path.with_suffix(".npz")
    with np.load(npz_path, allow_pickle=False) as source:
        arrays = {key: np.asarray(source[key]) for key in source.files if key != "meta_json"}
        meta = json.loads(str(source["meta_json"].item()))
    after_keys = {
        "actor": _module_state_arrays("after__actor", model.actor, arrays),
        "critic": _module_state_arrays("after__critic", model.critic, arrays),
        "critic_target": _module_state_arrays("after__critic_target", model.critic_target, arrays),
        "transition": _module_state_arrays("after__transition", transition_model, arrays),
    }
    opt_after = {
        "actor": _optimizer_state_arrays("after__actor_optimizer", model.actor.optimizer, arrays),
        "critic": _optimizer_state_arrays("after__critic_optimizer", model.critic.optimizer, arrays),
        "entropy": _optimizer_state_arrays("after__entropy_optimizer", model.ent_coef_optimizer, arrays),
        "transition": _optimizer_state_arrays("after__transition_optimizer", transition_optimizer, arrays),
    }
    if model.log_ent_coef is not None:
        arrays["after__log_ent_coef"] = _np_from_tensor(model.log_ent_coef)
    if extra_arrays:
        for key, value in extra_arrays.items():
            arrays[key] = _np_from_tensor(value.detach())
    previous_ema = getattr(model, "_transition_error_ema", None)
    if isinstance(previous_ema, torch.Tensor):
        arrays["after__transition_error_ema"] = _np_from_tensor(previous_ema)
    arrays["torch_rng_state_after_update"] = torch.random.get_rng_state().cpu().numpy()
    if torch.cuda.is_available():
        for idx, state in enumerate(torch.cuda.get_rng_state_all()):
            arrays[f"cuda_rng_state_after_update_{idx}"] = state.cpu().numpy()
    meta["state_keys_after"] = after_keys
    meta["optimizer_summaries_after"] = opt_after
    meta["before_hash"] = _state_hash(arrays, "before__")
    meta["after_hash"] = _state_hash(arrays, "after__")
    meta["packet_complete"] = True
    arrays["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(npz_path, **arrays)
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="ascii")
    return meta

def flattened_gradients(parameters: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for parameter in parameters:
        if parameter.grad is None:
            parts.append(torch.zeros_like(parameter).reshape(-1))
        else:
            parts.append(parameter.grad.detach().reshape(-1).clone())
    return torch.cat(parts) if parts else torch.zeros(0)


def cosine_similarity(left: torch.Tensor, right: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    if float(denominator) == 0.0:
        return 1.0 if torch.equal(left, right) else 0.0
    return float(torch.dot(left, right) / denominator)


def batch_update_signature(
    model,
    batch: LocalBatch,
    args: argparse.Namespace,
    ent_coef: torch.Tensor,
    seed: int,
) -> dict[str, float | int | torch.Tensor]:
    """Measure the actual loss and gradient direction for one replay batch."""
    torch.manual_seed(seed)
    with torch.no_grad():
        next_actions, next_log_prob = model.actor.action_log_prob(batch.next_observations)
        next_q = torch.cat(
            model.critic_target(batch.next_observations, next_actions), dim=1
        ).min(dim=1, keepdim=True).values
        next_q -= ent_coef * next_log_prob.reshape(-1, 1)
        target_q = batch.rewards + (1.0 - batch.dones) * args.discount * next_q

    model.critic.optimizer.zero_grad()
    current_q = model.critic(batch.observations, batch.actions)
    critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
    critic_loss.backward()
    critic_grad = flattened_gradients(list(model.critic.parameters()))
    model.critic.optimizer.zero_grad()

    model.actor.optimizer.zero_grad()
    if args.policy_objective == "sac":
        torch.manual_seed(seed)
        sampled_action, sampled_log_prob = model.actor.action_log_prob(batch.observations)
        minimum_q = torch.cat(
            model.critic(batch.observations, sampled_action), dim=1
        ).min(dim=1, keepdim=True).values
        actor_loss = (ent_coef * sampled_log_prob.reshape(-1, 1) - minimum_q).mean()
    else:
        torch.manual_seed(seed)
        actor_loss = variational_policy_loss(
            model.actor,
            model.critic,
            batch.observations,
            ent_coef,
            args.policy_samples,
        )
    actor_loss.backward()
    actor_grad = flattened_gradients(list(model.actor.parameters()))
    model.actor.optimizer.zero_grad()
    model.critic.optimizer.zero_grad()

    return {
        "critic_loss": float(critic_loss.detach()),
        "actor_loss": float(actor_loss.detach()),
        "critic_grad_norm": float(torch.linalg.vector_norm(critic_grad)),
        "actor_grad_norm": float(torch.linalg.vector_norm(actor_grad)),
        "critic_grad_count": int(critic_grad.numel()),
        "actor_grad_count": int(actor_grad.numel()),
        "critic_grad": critic_grad.cpu(),
        "actor_grad": actor_grad.cpu(),
    }


def compare_update_signatures(
    central: dict[str, float | int | torch.Tensor],
    local: dict[str, float | int | torch.Tensor],
) -> dict[str, float]:
    central_critic = central["critic_grad"]
    central_actor = central["actor_grad"]
    local_critic = local["critic_grad"]
    local_actor = local["actor_grad"]
    assert isinstance(central_critic, torch.Tensor)
    assert isinstance(central_actor, torch.Tensor)
    assert isinstance(local_critic, torch.Tensor)
    assert isinstance(local_actor, torch.Tensor)
    return {
        "critic_loss_abs_delta": abs(float(central["critic_loss"]) - float(local["critic_loss"])),
        "actor_loss_abs_delta": abs(float(central["actor_loss"]) - float(local["actor_loss"])),
        "critic_grad_cosine": cosine_similarity(central_critic, local_critic),
        "actor_grad_cosine": cosine_similarity(central_actor, local_actor),
        "critic_grad_l2_delta": float(torch.linalg.vector_norm(central_critic - local_critic)),
        "actor_grad_l2_delta": float(torch.linalg.vector_norm(central_actor - local_actor)),
    }


def _flat_parameter_grads(parameters: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for parameter in parameters:
        if parameter.grad is None:
            parts.append(torch.zeros_like(parameter).reshape(-1).detach().cpu())
        else:
            parts.append(parameter.grad.detach().reshape(-1).cpu().clone())
    return torch.cat(parts) if parts else torch.zeros(0)


def _tanh_gaussian_from_noise(
    actor: nn.Module,
    observations: torch.Tensor,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean, log_std, std = actor_statistics(actor, observations)
    raw_action = mean + std * noise
    action = torch.tanh(raw_action)
    log_prob = log_probability(raw_action, action, mean, log_std, std)
    return raw_action, action, log_prob


def _variational_policy_loss_from_raw_actions(
    actor: nn.Module,
    critic: nn.Module,
    observations: torch.Tensor,
    raw_actions: torch.Tensor,
    temperature: torch.Tensor,
    samples: int,
) -> torch.Tensor:
    actor_dtype = next(actor.parameters()).dtype
    repeated = observations.to(dtype=actor_dtype).repeat_interleave(samples, dim=0)
    mean, log_std, std = actor_statistics(actor, repeated)
    action = torch.tanh(raw_actions)
    log_prob = log_probability(raw_actions, action, mean, log_std, std)
    with torch.no_grad():
        minimum_q = torch.cat(critic(repeated, action), dim=1).min(dim=1, keepdim=True).values
        energy = log_prob.detach() - minimum_q / temperature
        energy = energy.reshape(-1, samples)
        energy -= energy.mean(dim=1, keepdim=True)
    return (energy.reshape(-1, 1) * log_prob).mean() * temperature


def batch_accumulator_audit(
    model,
    batch: LocalBatch,
    args: argparse.Namespace,
    ent_coef: torch.Tensor,
    seed: int,
) -> dict[str, object]:
    """Compare batch gradients with sequential per-sample accumulation."""
    batch_size = int(batch.observations.shape[0])
    if batch_size < 1:
        raise ValueError("batch must contain at least one sample")
    torch.manual_seed(seed)
    actor_dtype = next(model.actor.parameters()).dtype
    action_dim = int(batch.actions.shape[1])
    entropy_noise = torch.randn(batch_size, action_dim, device=batch.observations.device, dtype=actor_dtype)
    next_noise = torch.randn(batch_size, action_dim, device=batch.observations.device, dtype=actor_dtype)
    actor_noise = torch.randn(
        batch_size * args.policy_samples,
        action_dim,
        device=batch.observations.device,
        dtype=actor_dtype,
    )

    with torch.no_grad():
        _, next_actions, next_log_prob = _tanh_gaussian_from_noise(model.actor, batch.next_observations, next_noise)
        next_q = torch.cat(model.critic_target(batch.next_observations, next_actions), dim=1).min(dim=1, keepdim=True).values
        next_q -= ent_coef * next_log_prob.reshape(-1, 1)
        target_q = batch.rewards + (1.0 - batch.dones) * args.discount * next_q

    critic_params = list(model.critic.parameters())
    actor_params = list(model.actor.parameters())
    entropy_params = [] if model.log_ent_coef is None else [model.log_ent_coef]

    model.critic.optimizer.zero_grad()
    central_q = model.critic(batch.observations, batch.actions)
    central_critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in central_q)
    central_critic_loss.backward()
    central_critic_grad = _flat_parameter_grads(critic_params)
    model.critic.optimizer.zero_grad()

    model.critic.optimizer.zero_grad()
    for index in range(batch_size):
        q_i = model.critic(batch.observations[index:index + 1], batch.actions[index:index + 1])
        loss_i = 0.5 * sum(F.mse_loss(q, target_q[index:index + 1]) for q in q_i) / batch_size
        loss_i.backward()
    accumulated_critic_grad = _flat_parameter_grads(critic_params)
    model.critic.optimizer.zero_grad()

    repeated_obs = batch.observations.repeat_interleave(args.policy_samples, dim=0)
    with torch.no_grad():
        mean, _log_std, std = actor_statistics(model.actor, repeated_obs)
        raw_actor_actions = mean + std * actor_noise
    model.actor.optimizer.zero_grad()
    if args.policy_objective == "sac":
        _, sampled_action, sampled_log_prob = _tanh_gaussian_from_noise(model.actor, batch.observations, entropy_noise)
        minimum_q = torch.cat(model.critic(batch.observations, sampled_action), dim=1).min(dim=1, keepdim=True).values
        central_actor_loss = (ent_coef * sampled_log_prob.reshape(-1, 1) - minimum_q).mean()
    else:
        central_actor_loss = _variational_policy_loss_from_raw_actions(
            model.actor, model.critic, batch.observations, raw_actor_actions, ent_coef, args.policy_samples
        )
    central_actor_loss.backward()
    central_actor_grad = _flat_parameter_grads(actor_params)
    model.actor.optimizer.zero_grad()
    model.critic.optimizer.zero_grad()

    model.actor.optimizer.zero_grad()
    for index in range(batch_size):
        if args.policy_objective == "sac":
            _, sampled_action_i, sampled_log_prob_i = _tanh_gaussian_from_noise(
                model.actor, batch.observations[index:index + 1], entropy_noise[index:index + 1]
            )
            minimum_q_i = torch.cat(
                model.critic(batch.observations[index:index + 1], sampled_action_i), dim=1
            ).min(dim=1, keepdim=True).values
            loss_i = (ent_coef * sampled_log_prob_i.reshape(-1, 1) - minimum_q_i).mean() / batch_size
        else:
            start = index * args.policy_samples
            stop = start + args.policy_samples
            loss_i = _variational_policy_loss_from_raw_actions(
                model.actor,
                model.critic,
                batch.observations[index:index + 1],
                raw_actor_actions[start:stop],
                ent_coef,
                args.policy_samples,
            ) / batch_size
        loss_i.backward()
    accumulated_actor_grad = _flat_parameter_grads(actor_params)
    model.actor.optimizer.zero_grad()
    model.critic.optimizer.zero_grad()

    central_entropy_loss = None
    accumulated_entropy_loss = None
    central_entropy_grad = torch.zeros(0)
    accumulated_entropy_grad = torch.zeros(0)
    if model.ent_coef_optimizer is not None and model.log_ent_coef is not None:
        _, _, entropy_log_prob = _tanh_gaussian_from_noise(model.actor, batch.observations, entropy_noise)
        model.ent_coef_optimizer.zero_grad()
        assert isinstance(model.target_entropy, float)
        central_entropy_loss = -(model.log_ent_coef * (entropy_log_prob + model.target_entropy).detach()).mean()
        central_entropy_loss.backward()
        central_entropy_grad = _flat_parameter_grads(entropy_params)
        model.ent_coef_optimizer.zero_grad()
        for index in range(batch_size):
            loss_i = -(
                model.log_ent_coef
                * (entropy_log_prob[index:index + 1] + model.target_entropy).detach()
            ).mean() / batch_size
            loss_i.backward()
        accumulated_entropy_grad = _flat_parameter_grads(entropy_params)
        accumulated_entropy_loss = central_entropy_loss
        model.ent_coef_optimizer.zero_grad()

    def grad_report(central: torch.Tensor, accumulated: torch.Tensor) -> dict[str, float | int]:
        delta = central - accumulated
        max_abs = float(torch.max(torch.abs(delta))) if delta.numel() else 0.0
        return {
            "count": int(central.numel()),
            "cosine": cosine_similarity(central, accumulated),
            "l2_delta": float(torch.linalg.vector_norm(delta)),
            "max_abs_delta": max_abs,
        }

    critic_report = grad_report(central_critic_grad, accumulated_critic_grad)
    actor_report = grad_report(central_actor_grad, accumulated_actor_grad)
    entropy_report = grad_report(central_entropy_grad, accumulated_entropy_grad)
    tolerance = float(args.tolerance)
    passed = all(
        report["max_abs_delta"] <= tolerance
        for report in (critic_report, actor_report, entropy_report)
    )
    return {
        "format": "batch16_per_synapse_accumulator_audit_v1",
        "claim_boundary": (
            "Compares one sampled software minibatch gradient with sequential per-sample "
            "accumulation while weights remain fixed. This proves the batch-gradient "
            "reduction for this update, not full hardware acquisition."
        ),
        "batch_size": batch_size,
        "policy_objective": args.policy_objective,
        "policy_samples": int(args.policy_samples),
        "entropy_mode": args.entropy_mode,
        "entropy_coefficient": float(ent_coef.detach()),
        "critic_loss": float(central_critic_loss.detach()),
        "actor_loss": float(central_actor_loss.detach()),
        "entropy_loss": None if central_entropy_loss is None else float(central_entropy_loss.detach()),
        "critic_gradient": critic_report,
        "actor_gradient": actor_report,
        "entropy_gradient": entropy_report,
        "tolerance": tolerance,
        "passed": bool(passed),
        "hardware_claim": False,
    }


def strip_update_signature(signature: dict[str, float | int | torch.Tensor]) -> dict[str, float | int]:
    return {
        key: value
        for key, value in signature.items()
        if not isinstance(value, torch.Tensor)
    }


def parse_positive_ints(value: str | None, default: Sequence[int]) -> list[int]:
    if not value:
        return list(default)
    parsed = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not parsed or any(item < 1 for item in parsed):
        raise SystemExit("audit stride list must contain positive integers")
    return parsed


def local_candidate_indices(replay_size: int, batch_size: int, phase: int, stride: int) -> np.ndarray:
    return (phase + np.arange(batch_size, dtype=np.int64) * stride) % replay_size


def local_pseudorandom_indices(replay_size: int, batch_size: int, seed: int, draw: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1_000_003 * draw)
    return rng.integers(0, replay_size, size=batch_size, dtype=np.int64)


class LocalTransitionMemory:
    """Bounded field-partitioned memory with fixed phase/stride recall.

    This is still a Python reference model, but it removes the global random
    replay sampler from the slim learner. Each field is stored separately so the
    memory can later be mapped onto tile-owned storage.
    """

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        action_dim: int,
        batch_size: int,
        recall_stride: int,
        schedule: str,
        permutation_seed: int,
        device: torch.device,
    ) -> None:
        if capacity < 1:
            raise ValueError("memory capacity must be positive")
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        self.capacity = capacity
        self.batch_size = batch_size
        self.recall_stride = max(1, recall_stride)
        self.schedule = schedule
        self.permutation_seed = permutation_seed
        self.device = device
        self.observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.write_phase = 0
        self.size = 0
        self.recall_phase = 0
        self.permutation_epoch = -1
        self.permutation = np.arange(capacity, dtype=np.int64)
        self.random_recall = np.random.default_rng(permutation_seed)

    def _refresh_permutation(self) -> None:
        epoch = self.recall_phase // self.capacity
        if epoch == self.permutation_epoch:
            return
        active = np.arange(self.size, dtype=np.int64)
        if self.schedule == "permutation":
            rng = np.random.default_rng(self.permutation_seed + epoch)
            rng.shuffle(active)
        elif self.schedule in {"cyclic", "pseudorandom"}:
            pass
        else:
            raise ValueError(f"unsupported local schedule: {self.schedule}")
        self.permutation[:self.size] = active
        self.permutation_epoch = epoch

    def write(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        index = self.write_phase
        self.observations[index] = observation
        self.actions[index] = action
        self.rewards[index, 0] = reward
        self.next_observations[index] = next_observation
        self.dones[index, 0] = float(done)
        self.write_phase = (self.write_phase + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def scheduled_batch(self) -> LocalBatch:
        if self.size < self.batch_size:
            raise RuntimeError("not enough local memory to recall a full batch")
        if self.schedule == "pseudorandom":
            indices = self.random_recall.integers(0, self.size, size=self.batch_size, dtype=np.int64)
        else:
            self._refresh_permutation()
            positions = (self.recall_phase + np.arange(self.batch_size, dtype=np.int64) * self.recall_stride) % self.size
            indices = self.permutation[positions]
        self.recall_phase += self.batch_size
        return LocalBatch(
            observations=torch.as_tensor(self.observations[indices], device=self.device),
            actions=torch.as_tensor(self.actions[indices], device=self.device),
            rewards=torch.as_tensor(self.rewards[indices], device=self.device),
            next_observations=torch.as_tensor(self.next_observations[indices], device=self.device),
            dones=torch.as_tensor(self.dones[indices], device=self.device),
        )


def train_one_batch(
    model,
    batch: LocalBatch,
    args: argparse.Namespace,
    policy_lr: float,
    g_lr: float,
    entropy_lr: float,
    update_index: int,
) -> dict[str, float]:
    for group in model.actor.optimizer.param_groups:
        group["lr"] = policy_lr
    for group in model.critic.optimizer.param_groups:
        group["lr"] = g_lr
    if model.ent_coef_optimizer is not None:
        for group in model.ent_coef_optimizer.param_groups:
            group["lr"] = entropy_lr

    _, log_prob = model.actor.action_log_prob(batch.observations)
    log_prob = log_prob.reshape(-1, 1)
    ent_coef_loss = None
    if model.ent_coef_optimizer is not None and model.log_ent_coef is not None:
        ent_coef = torch.exp(model.log_ent_coef.detach())
        assert isinstance(model.target_entropy, float)
        ent_coef_loss = -(model.log_ent_coef * (log_prob + model.target_entropy).detach()).mean()
    else:
        ent_coef = model.ent_coef_tensor
    if (
        ent_coef_loss is not None
        and model.ent_coef_optimizer is not None
        and update_index % args.entropy_update_period == 0
    ):
        model.ent_coef_optimizer.zero_grad()
        ent_coef_loss.backward()
        model.ent_coef_optimizer.step()

    with torch.no_grad():
        next_actions, next_log_prob = model.actor.action_log_prob(batch.next_observations)
        next_q = torch.cat(
            model.critic_target(batch.next_observations, next_actions), dim=1
        ).min(dim=1, keepdim=True).values
        next_q -= ent_coef * next_log_prob.reshape(-1, 1)
        target_q = batch.rewards + (1.0 - batch.dones) * args.discount * next_q

    current_q = model.critic(batch.observations, batch.actions)
    critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
    if update_index % args.g_update_period == 0:
        model.critic.optimizer.zero_grad()
        critic_loss.backward()
        model.critic.optimizer.step()

    if args.policy_objective == "sac":
        sampled_action, sampled_log_prob = model.actor.action_log_prob(batch.observations)
        minimum_q = torch.cat(
            model.critic(batch.observations, sampled_action), dim=1
        ).min(dim=1, keepdim=True).values
        actor_loss = (ent_coef * sampled_log_prob.reshape(-1, 1) - minimum_q).mean()
    else:
        actor_loss = variational_policy_loss(
            model.actor,
            model.critic,
            batch.observations,
            ent_coef,
            args.policy_samples,
        )
    if update_index % args.policy_update_period == 0:
        model.actor.optimizer.zero_grad()
        actor_loss.backward()
        model.actor.optimizer.step()

    if update_index % args.target_update_period == 0:
        local_slow_copy_update(model.critic, model.critic_target, model.tau)
        local_stat_copy_update(model.batch_norm_stats, model.batch_norm_stats_target)

    model._n_updates += 1
    return {
        "entropy": float(ent_coef.detach()),
        "critic_loss": float(critic_loss.detach()),
        "actor_loss": float(actor_loss.detach()),
        "ent_coef_loss": None if ent_coef_loss is None else float(ent_coef_loss.detach()),
    }


def learn_with_local_schedule(model, env: gym.Env, args: argparse.Namespace, device: torch.device, policy_lr: float, g_lr: float, entropy_lr: float) -> tuple[int, dict[str, float | None]]:
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    memory = LocalTransitionMemory(
        capacity=args.buffer_size,
        observation_dim=observation_dim,
        action_dim=action_dim,
        batch_size=args.batch_size,
        recall_stride=args.local_recall_stride,
        schedule=args.local_schedule,
        permutation_seed=args.local_permutation_seed,
        device=device,
    )
    observation, _ = env.reset(seed=args.seed)
    losses: dict[str, list[float]] = {"entropy": [], "critic_loss": [], "actor_loss": [], "ent_coef_loss": []}

    for step in range(args.timesteps):
        with torch.no_grad():
            obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device).reshape(1, -1)
            action, _ = model.actor.action_log_prob(obs_tensor)
            action_np = action[0].cpu().numpy().astype(np.float32)
        next_observation, reward, terminated, truncated, _ = env.step(action_np)
        done = bool(terminated or truncated)
        memory.write(
            np.asarray(observation, dtype=np.float32),
            action_np,
            float(reward),
            np.asarray(next_observation, dtype=np.float32),
            done,
        )
        if step + 1 >= args.learning_starts and memory.size >= args.batch_size:
            metrics = train_one_batch(
                model,
                memory.scheduled_batch(),
                args,
                policy_lr,
                g_lr,
                entropy_lr,
                model._n_updates,
            )
            for key, value in metrics.items():
                if value is not None:
                    losses[key].append(value)
        observation = np.asarray(next_observation, dtype=np.float32)
        if done:
            observation, _ = env.reset()
        if args.log_every and (step + 1) % args.log_every == 0:
            print(json.dumps({
                "step": step + 1,
                "updates": model._n_updates,
                "policy_objective": args.policy_objective,
                "memory_mode": args.memory_mode,
            }), flush=True)

    return model._n_updates, {
        key: (float(np.mean(values[-1000:])) if values else None)
        for key, values in losses.items()
    }


def train_policy_ablation(args: argparse.Namespace) -> int:
    """Train the Millidge-Julia-like replay/minibatch Walker learner."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.learning_starts < args.batch_size:
        raise SystemExit("--learning-starts must be at least --batch-size")
    if args.policy_samples < 2:
        raise SystemExit("--policy-samples must be at least 2")
    if args.initial_entropy_coefficient <= 0:
        raise SystemExit("--initial-entropy-coefficient must be positive")
    if args.fixed_entropy_coefficient <= 0:
        raise SystemExit("--fixed-entropy-coefficient must be positive")
    if args.local_recall_stride < 1:
        raise SystemExit("--local-recall-stride must be at least 1")
    if args.eval_every < 0:
        raise SystemExit("--eval-every must be nonnegative")
    if args.transition_aux_mode != "off" and args.memory_mode != "central":
        raise SystemExit("transition auxiliary ablation currently supports --memory-mode central only")
    if args.encoder_decoder_mode != "off" and args.memory_mode != "central":
        raise SystemExit("encoder/decoder auxiliary ablation currently supports --memory-mode central only")
    if args.encoder_decoder_latent_dim < 1:
        raise SystemExit("--encoder-decoder-latent-dim must be positive")
    if args.transition_precision_scale <= 0.0:
        raise SystemExit("--transition-precision-scale must be positive")
    if args.transition_model_weight < 0.0:
        raise SystemExit("--transition-model-weight must be nonnegative")
    if args.policy_max_kl < 0.0:
        raise SystemExit("--policy-max-kl must be nonnegative")
    if args.policy_kl_bisection_steps < 1:
        raise SystemExit("--policy-kl-bisection-steps must be positive")
    if args.g_uncertainty_heads < 2:
        raise SystemExit("--g-uncertainty-heads must be at least 2")
    if not 0.0 < args.g_uncertainty_bootstrap_fraction <= 1.0:
        raise SystemExit("--g-uncertainty-bootstrap-fraction must be in (0, 1]")
    if args.memory_mode != "central" and (args.monitor_policy_kl or args.policy_max_kl > 0.0):
        raise SystemExit("policy KL monitoring/bounding currently supports --memory-mode central only")
    if args.memory_mode != "central" and args.g_uncertainty_observer:
        raise SystemExit("G uncertainty observation currently supports --memory-mode central only")
    if args.policy_replay_support_radius < 0.0:
        raise SystemExit("--policy-replay-support-radius must be nonnegative")
    if args.policy_replay_support_radius > 0.0 and args.policy_objective != "variational":
        raise SystemExit("replay support gating currently requires --policy-objective variational")
    if not 0.0 <= args.transition_precision_threshold <= 1.0:
        raise SystemExit("--transition-precision-threshold must be between 0 and 1")
    if not 0.0 <= args.transition_precision_ema_rate < 1.0:
        raise SystemExit("--transition-precision-ema-rate must be in [0, 1)")
    if not 0.0 <= args.transition_max_coupling <= 1.0:
        raise SystemExit("--transition-max-coupling must be between 0 and 1")

    positive_period(args.entropy_update_period, "--entropy-update-period")
    positive_period(args.g_update_period, "--g-update-period")
    positive_period(args.policy_update_period, "--policy-update-period")
    positive_period(args.target_update_period, "--target-update-period")

    policy_lr = args.learning_rate if args.policy_learning_rate is None else args.policy_learning_rate
    g_lr = args.learning_rate if args.g_learning_rate is None else args.g_learning_rate
    entropy_lr = args.learning_rate if args.entropy_learning_rate is None else args.entropy_learning_rate
    transition_lr = args.learning_rate if args.transition_learning_rate is None else args.transition_learning_rate
    encoder_decoder_lr = (
        args.learning_rate if args.encoder_decoder_learning_rate is None else args.encoder_decoder_learning_rate
    )
    transition_model: TransitionModel | None = None
    transition_optimizer: torch.optim.Optimizer | None = None
    encoder_decoder: ObservationAutoencoder | None = None
    encoder_decoder_optimizer: torch.optim.Optimizer | None = None
    g_uncertainty_ensemble: GUncertaintyEnsemble | None = None
    g_uncertainty_optimizer: torch.optim.Optimizer | None = None

    class VariationalPolicySAC(SAC):
        def train(self, gradient_steps: int, batch_size: int = 64) -> None:
            self.policy.set_training_mode(True)
            optimizers = [self.actor.optimizer, self.critic.optimizer]
            if self.ent_coef_optimizer is not None:
                optimizers.append(self.ent_coef_optimizer)
            self._update_learning_rate(optimizers)

            for group in self.actor.optimizer.param_groups:
                group["lr"] = policy_lr
            for group in self.critic.optimizer.param_groups:
                group["lr"] = g_lr
            if self.ent_coef_optimizer is not None:
                for group in self.ent_coef_optimizer.param_groups:
                    group["lr"] = entropy_lr
            if transition_optimizer is not None:
                for group in transition_optimizer.param_groups:
                    group["lr"] = transition_lr
            if encoder_decoder_optimizer is not None:
                for group in encoder_decoder_optimizer.param_groups:
                    group["lr"] = encoder_decoder_lr
            if g_uncertainty_optimizer is not None:
                for group in g_uncertainty_optimizer.param_groups:
                    group["lr"] = args.g_uncertainty_learning_rate
            if transition_model is not None:
                transition_model.train()
            if encoder_decoder is not None:
                encoder_decoder.train()

            ent_coef_losses: list[float] = []
            ent_coefs: list[float] = []
            actor_losses: list[float] = []
            critic_losses: list[float] = []
            transition_losses: list[float] = []
            transition_epistemic_bonuses: list[float] = []
            transition_weighted_epistemic_bonuses: list[float] = []
            transition_precisions: list[float] = []
            model_target_losses: list[float] = []
            transition_couplings: list[float] = []
            encoder_decoder_losses: list[float] = []
            instability_records: list[dict[str, float]] = []
            uncertainty_losses: list[float] = []
            replay_uncertainties: list[float] = []
            policy_support_records: list[dict[str, float]] = []
            if transition_model is not None and not hasattr(self, "_transition_error_ema"):
                self._transition_error_ema = None

            for gradient_step in range(gradient_steps):
                update_index = self._n_updates + gradient_step
                replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
                discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
                if self.use_sde:
                    self.actor.reset_noise()

                _, log_prob = self.actor.action_log_prob(replay_data.observations)
                log_prob = log_prob.reshape(-1, 1)
                ent_coef_loss = None
                if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                    ent_coef = torch.exp(self.log_ent_coef.detach())
                    assert isinstance(self.target_entropy, float)
                    ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                    ent_coef_losses.append(float(ent_coef_loss.detach()))
                else:
                    ent_coef = self.ent_coef_tensor
                ent_coefs.append(float(ent_coef.detach()))

                if (
                    args.forced_packet_out
                    and not getattr(self, "_forced_packet_export_started", False)
                    and update_index >= args.audit_update_index
                ):
                    zero_transition_scalar = torch.tensor(0.0, device=replay_data.observations.device)
                    forced_packet_path = Path(args.forced_packet_out)
                    if args.forced_packet_count > 1:
                        forced_packet_path = forced_packet_path.with_name(
                            f"{forced_packet_path.stem}_update{update_index:06d}{forced_packet_path.suffix}"
                        )
                    self._forced_packet_export_path = forced_packet_path
                    self._forced_packet_extra_arrays = {}
                    export_forced_packet_npz(
                        path=forced_packet_path,
                        args=args,
                        model=self,
                        transition_model=transition_model,
                        transition_optimizer=transition_optimizer,
                        replay_data=replay_data,
                        update_index=update_index,
                        ent_coef=ent_coef.detach(),
                        transition_precision=zero_transition_scalar,
                        transition_coupling=zero_transition_scalar,
                        entropy_log_prob=log_prob.detach(),
                        when="before_update",
                    )
                    self._forced_packet_export_started = True

                if (
                    args.audit_replay_update
                    and not getattr(self, "_replay_update_audit_done", False)
                    and update_index >= args.audit_update_index
                ):
                    replay_size = self.replay_buffer.buffer_size if self.replay_buffer.full else self.replay_buffer.pos
                    if replay_size < batch_size:
                        raise RuntimeError("replay buffer is smaller than the audited batch")
                    device = replay_data.observations.device
                    central_batch = local_batch_from_replay_data(replay_data)
                    signature_seed = args.seed + 1_000_003 + update_index
                    central_signature = batch_update_signature(
                        self, central_batch, args, ent_coef.detach(), signature_seed
                    )
                    candidates = []
                    if args.audit_replay_mode == "fixed":
                        base_phase = (update_index * batch_size) % replay_size
                        strides = parse_positive_ints(args.audit_local_strides, [args.local_recall_stride])
                        phase_count = min(args.audit_phase_count, replay_size)
                        for stride in strides:
                            for phase_offset in range(phase_count):
                                phase = (base_phase + phase_offset) % replay_size
                                local_indices = local_candidate_indices(replay_size, batch_size, phase, stride)
                                local_batch = local_batch_from_replay_slots(self, local_indices, device)
                                local_signature = batch_update_signature(
                                    self, local_batch, args, ent_coef.detach(), signature_seed
                                )
                                comparison = compare_update_signatures(central_signature, local_signature)
                                candidates.append({
                                    "mode": "fixed_phase_stride",
                                    "stride": int(stride),
                                    "phase": int(phase),
                                    "indices_preview": local_indices[: min(16, len(local_indices))].astype(int).tolist(),
                                    "fixed_local_batch": strip_update_signature(local_signature),
                                    "comparison": comparison,
                                    "mean_gradient_cosine": float(
                                        0.5 * (comparison["critic_grad_cosine"] + comparison["actor_grad_cosine"])
                                    ),
                                })
                        format_name = "replay_update_schedule_audit_v1"
                        claim_detail = "declared fixed phase/stride batches"
                    else:
                        for draw in range(args.audit_random_draws):
                            local_indices = local_pseudorandom_indices(
                                replay_size, batch_size, args.audit_random_seed, update_index + draw
                            )
                            local_batch = local_batch_from_replay_slots(self, local_indices, device)
                            local_signature = batch_update_signature(
                                self, local_batch, args, ent_coef.detach(), signature_seed
                            )
                            comparison = compare_update_signatures(central_signature, local_signature)
                            candidates.append({
                                "mode": "local_pseudorandom",
                                "draw": int(draw),
                                "seed": int(args.audit_random_seed),
                                "indices_preview": local_indices[: min(16, len(local_indices))].astype(int).tolist(),
                                "fixed_local_batch": strip_update_signature(local_signature),
                                "comparison": comparison,
                                "mean_gradient_cosine": float(
                                    0.5 * (comparison["critic_grad_cosine"] + comparison["actor_grad_cosine"])
                                ),
                            })
                        format_name = "replay_update_pseudorandom_audit_v1"
                        claim_detail = "local pseudo-random slot batches"
                    candidates.sort(key=lambda item: item["mean_gradient_cosine"], reverse=True)
                    best = candidates[0]
                    audit = {
                        "format": format_name,
                        "claim_boundary": (
                            "Actual learner-state audit comparing one SB3 central-random replay batch "
                            f"against {claim_detail} from the same live buffer. "
                            "This measures the update gap; it is not a behavioral success claim."
                        ),
                        "policy_objective": args.policy_objective,
                        "update_index": int(update_index),
                        "batch_size": int(batch_size),
                        "replay_size": int(replay_size),
                        "audit_replay_mode": args.audit_replay_mode,
                        "audit_random_seed": int(args.audit_random_seed) if args.audit_replay_mode == "pseudorandom" else None,
                        "audit_random_draws": int(args.audit_random_draws) if args.audit_replay_mode == "pseudorandom" else None,
                        "tested_strides": [int(stride) for stride in strides] if args.audit_replay_mode == "fixed" else None,
                        "tested_phase_count": int(phase_count) if args.audit_replay_mode == "fixed" else None,
                        "entropy_coefficient": float(ent_coef.detach()),
                        "central_random_batch": strip_update_signature(central_signature),
                        "best_local_candidate": best,
                        "candidates": candidates,
                        "hardware_claim": False,
                        "passed": False,
                    }
                    audit_path = Path(args.audit_replay_update)
                    audit_path.parent.mkdir(parents=True, exist_ok=True)
                    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
                    print(json.dumps({"replay_update_audit": str(audit_path), "best": best["comparison"]}), flush=True)
                    self._replay_update_audit_done = True

                if (
                    args.audit_gradient_accumulator
                    and not getattr(self, "_gradient_accumulator_audit_done", False)
                    and update_index >= args.audit_update_index
                ):
                    replay_size = self.replay_buffer.buffer_size if self.replay_buffer.full else self.replay_buffer.pos
                    central_batch = local_batch_from_replay_data(replay_data)
                    audit_seed = args.seed + 2_000_003 + update_index
                    audit = batch_accumulator_audit(
                        self, central_batch, args, ent_coef.detach(), audit_seed
                    )
                    audit.update({
                        "claim_boundary": (
                            audit["claim_boundary"] + " This is the batch-computation bridge only: "
                            "central replay sampling is still the source of the audited batch."
                        ),
                        "update_index": int(update_index),
                        "replay_size": int(replay_size),
                        "audit_seed": int(audit_seed),
                        "software_anchor": {
                            "command": (
                                "python3 scripts/inference_engine.py policy-ablation "
                                "--policy-objective variational --seed 7 --timesteps 500000 "
                                "--batch-size 16 --learning-starts 16 "
                                "--output runs/millidge_m3/warmup_ablation_variational_batch16_learningstarts16_seed7_500k"
                            ),
                            "artifact": (
                                "runs/millidge_m3/"
                                "warmup_ablation_variational_batch16_learningstarts16_seed7_500k.json"
                            ),
                        },
                        "batch_implementation_claim": (
                            "A software minibatch gradient equals sequential per-sample accumulation "
                            "into a per-parameter/per-synapse accumulator when weights are held fixed "
                            "and the update is applied once after all samples."
                        ),
                    })
                    audit_path = Path(args.audit_gradient_accumulator)
                    audit_path.parent.mkdir(parents=True, exist_ok=True)
                    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
                    print(json.dumps({
                        "gradient_accumulator_audit": str(audit_path),
                        "passed": audit["passed"],
                        "critic_max_abs_delta": audit["critic_gradient"]["max_abs_delta"],
                        "actor_max_abs_delta": audit["actor_gradient"]["max_abs_delta"],
                        "entropy_max_abs_delta": audit["entropy_gradient"]["max_abs_delta"],
                    }), flush=True)
                    self._gradient_accumulator_audit_done = True

                if encoder_decoder is not None and encoder_decoder_optimizer is not None:
                    observations_for_reconstruction = torch.cat((
                        replay_data.observations,
                        replay_data.next_observations,
                    ), dim=0)
                    _, reconstructed_observations = encoder_decoder(observations_for_reconstruction)
                    reconstruction_target = observations_for_reconstruction.to(
                        device=reconstructed_observations.device,
                        dtype=reconstructed_observations.dtype,
                    )
                    encoder_decoder_loss = F.mse_loss(reconstructed_observations, reconstruction_target)
                    encoder_decoder_optimizer.zero_grad()
                    encoder_decoder_loss.backward()
                    encoder_decoder_optimizer.step()
                    encoder_decoder_losses.append(float(encoder_decoder_loss.detach()))

                transition_precision = torch.tensor(0.0, device=replay_data.observations.device)
                transition_coupling = torch.tensor(0.0, device=replay_data.observations.device)
                transition_loss = None
                transition_epistemic_bonus = None
                if transition_model is not None and transition_optimizer is not None:
                    predicted_next = transition_model(replay_data.observations, replay_data.actions)
                    transition_target = replay_data.next_observations.to(device=predicted_next.device, dtype=predicted_next.dtype)
                    transition_squared_error = (
                        predicted_next.detach() - transition_target
                    ).pow(2)
                    if args.transition_coupling_form in (
                        "epistemic-mean",
                        "precision-epistemic",
                    ):
                        transition_epistemic_bonus = transition_squared_error.mean(
                            dim=1, keepdim=True
                        )
                    else:
                        transition_epistemic_bonus = transition_squared_error.sum(
                            dim=1, keepdim=True
                        )
                    transition_loss = F.mse_loss(predicted_next, transition_target)
                    transition_optimizer.zero_grad()
                    transition_loss.backward()
                    transition_optimizer.step()
                    transition_losses.append(float(transition_loss.detach()))
                    transition_epistemic_bonuses.append(
                        float(transition_epistemic_bonus.mean())
                    )
                    if args.transition_coupling_form not in (
                        "epistemic-bonus",
                        "epistemic-mean",
                    ):
                        with torch.no_grad():
                            checked_next = transition_model(replay_data.observations, replay_data.actions)
                            checked_target = replay_data.next_observations.to(device=checked_next.device, dtype=checked_next.dtype)
                            transition_error = F.mse_loss(checked_next, checked_target)
                            if args.transition_precision_ema_rate > 0.0:
                                previous_error = getattr(self, "_transition_error_ema", None)
                                if previous_error is None:
                                    transition_error_for_precision = transition_error
                                else:
                                    transition_error_for_precision = (
                                        args.transition_precision_ema_rate * previous_error
                                        + (1.0 - args.transition_precision_ema_rate) * transition_error
                                    )
                                self._transition_error_ema = transition_error_for_precision.detach()
                            else:
                                transition_error_for_precision = transition_error
                            transition_precision = torch.exp(
                                -transition_error_for_precision / args.transition_precision_scale
                            ).clamp(0.0, 1.0)
                            transition_coupling = torch.where(
                                transition_precision >= args.transition_precision_threshold,
                                args.transition_max_coupling * transition_precision,
                                torch.zeros_like(transition_precision),
                            ).clamp(0.0, 1.0)
                        transition_precisions.append(float(transition_precision.detach()))
                        transition_couplings.append(float(transition_coupling.detach()))

                if (
                    ent_coef_loss is not None
                    and self.ent_coef_optimizer is not None
                    and update_index % args.entropy_update_period == 0
                ):
                    self.ent_coef_optimizer.zero_grad()
                    ent_coef_loss.backward()
                    self.ent_coef_optimizer.step()

                model_target_q = None
                with torch.no_grad():
                    next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                    next_q = torch.cat(
                        self.critic_target(replay_data.next_observations, next_actions), dim=1
                    ).min(dim=1, keepdim=True).values
                    next_q -= ent_coef * next_log_prob.reshape(-1, 1)
                    target_q = replay_data.rewards + (1.0 - replay_data.dones) * discounts * next_q
                    if args.forced_packet_out and getattr(self, "_forced_packet_export_started", False):
                        cache = getattr(self, "_forced_packet_extra_arrays", {})
                        cache["cached__target_next_actions"] = next_actions.detach()
                        cache["cached__target_next_log_prob"] = next_log_prob.reshape(-1, 1).detach()
                        cache["cached__target_q_real_successor"] = target_q.detach()
                        self._forced_packet_extra_arrays = cache
                    if transition_model is not None and args.transition_model_weight > 0.0:
                        if args.transition_coupling_form in (
                            "epistemic-bonus",
                            "epistemic-mean",
                            "precision-epistemic",
                        ):
                            if transition_epistemic_bonus is None:
                                raise RuntimeError("transition epistemic bonus was not computed")
                            epistemic_gate = (
                                transition_coupling
                                if args.transition_coupling_form == "precision-epistemic"
                                else torch.ones_like(transition_epistemic_bonus)
                            )
                            weighted_epistemic_bonus = (
                                args.transition_model_weight
                                * epistemic_gate
                                * transition_epistemic_bonus
                            )
                            transition_weighted_epistemic_bonuses.append(
                                float(weighted_epistemic_bonus.mean())
                            )
                            target_q = (
                                replay_data.rewards
                                + weighted_epistemic_bonus
                                + (1.0 - replay_data.dones) * discounts * next_q
                            )
                        else:
                            predicted_next_for_g = transition_model(replay_data.observations, replay_data.actions)
                            rng_state = torch.random.get_rng_state()
                            cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                            torch.manual_seed(args.seed + 900_000 + int(update_index))
                            model_next_actions, model_next_log_prob = self.actor.action_log_prob(predicted_next_for_g)
                            torch.random.set_rng_state(rng_state)
                            if cuda_rng_states is not None:
                                torch.cuda.set_rng_state_all(cuda_rng_states)
                            model_next_q = torch.cat(
                                self.critic_target(predicted_next_for_g, model_next_actions), dim=1
                            ).min(dim=1, keepdim=True).values
                            model_next_q -= ent_coef * model_next_log_prob.reshape(-1, 1)
                            model_target_q = replay_data.rewards + (1.0 - replay_data.dones) * discounts * model_next_q

                current_q = self.critic(replay_data.observations, replay_data.actions)
                if g_uncertainty_ensemble is not None and g_uncertainty_optimizer is not None:
                    ensemble_values = g_uncertainty_ensemble(
                        replay_data.observations, replay_data.actions
                    )
                    row = torch.arange(
                        ensemble_values.shape[0], device=ensemble_values.device
                    )
                    threshold = int(round(997 * args.g_uncertainty_bootstrap_fraction))
                    head_losses = []
                    for head_index in range(ensemble_values.shape[1]):
                        mask = (
                            row * 131
                            + update_index * 17
                            + head_index * 313
                        ) % 997 < threshold
                        if not bool(mask.any()):
                            mask[head_index % mask.numel()] = True
                        head_losses.append(F.mse_loss(
                            ensemble_values[mask, head_index:head_index + 1],
                            target_q[mask],
                        ))
                    uncertainty_loss = torch.stack(head_losses).mean()
                    g_uncertainty_optimizer.zero_grad()
                    uncertainty_loss.backward()
                    g_uncertainty_optimizer.step()
                    uncertainty_losses.append(float(uncertainty_loss.detach()))
                    replay_uncertainties.append(float(
                        ensemble_values.detach().std(dim=1, unbiased=False).mean()
                    ))
                real_critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
                critic_loss = real_critic_loss
                if model_target_q is not None:
                    model_target_loss = 0.5 * sum(F.mse_loss(q, model_target_q) for q in current_q)
                    if args.transition_coupling_form == "blend":
                        mixed_target_q = (1.0 - transition_coupling) * target_q + transition_coupling * model_target_q
                        critic_loss = 0.5 * sum(F.mse_loss(q, mixed_target_q) for q in current_q)
                    else:
                        critic_loss = critic_loss + args.transition_model_weight * transition_coupling * model_target_loss
                    model_target_losses.append(float(model_target_loss.detach()))
                critic_losses.append(float(critic_loss.detach()))
                if update_index % args.g_update_period == 0:
                    self.critic.optimizer.zero_grad()
                    critic_loss.backward()
                    critic_gradient_norm = float(torch.sqrt(sum(
                        parameter.grad.detach().pow(2).sum()
                        for parameter in self.critic.parameters()
                        if parameter.grad is not None
                    )))
                    self.critic.optimizer.step()
                else:
                    critic_gradient_norm = 0.0

                if args.policy_objective == "sac":
                    sampled_action, sampled_log_prob = self.actor.action_log_prob(replay_data.observations)
                    minimum_q = torch.cat(
                        self.critic(replay_data.observations, sampled_action), dim=1
                    ).min(dim=1, keepdim=True).values
                    actor_loss = (ent_coef * sampled_log_prob.reshape(-1, 1) - minimum_q).mean()
                else:
                    if args.policy_replay_support_radius > 0.0:
                        actor_loss, support_record = replay_supported_variational_policy_loss(
                            self.actor,
                            self.critic,
                            replay_data.observations,
                            replay_data.actions,
                            ent_coef,
                            args.policy_samples,
                            args.policy_replay_support_radius,
                        )
                        policy_support_records.append(support_record)
                    else:
                        if args.forced_packet_out and getattr(self, "_forced_packet_export_started", False):
                            actor_dtype = next(self.actor.parameters()).dtype
                            repeated_observations = replay_data.observations.to(dtype=actor_dtype).repeat_interleave(
                                args.policy_samples, dim=0
                            )
                            mean, _log_std, std = actor_statistics(self.actor, repeated_observations)
                            with torch.no_grad():
                                sampled_raw_actions = mean + std * torch.randn_like(mean)
                            actor_loss = _variational_policy_loss_from_raw_actions(
                                self.actor,
                                self.critic,
                                replay_data.observations,
                                sampled_raw_actions,
                                ent_coef,
                                args.policy_samples,
                            )
                            cache = getattr(self, "_forced_packet_extra_arrays", {})
                            cache["cached__variational_policy_raw_actions"] = sampled_raw_actions.detach()
                            cache["cached__variational_policy_actions"] = torch.tanh(sampled_raw_actions).detach()
                            cache["cached__variational_policy_loss"] = actor_loss.detach().reshape(1)
                            self._forced_packet_extra_arrays = cache
                        else:
                            actor_loss = variational_policy_loss(
                                self.actor,
                                self.critic,
                                replay_data.observations,
                                ent_coef,
                                args.policy_samples,
                            )
                actor_losses.append(float(actor_loss.detach()))
                if update_index % args.policy_update_period == 0:
                    self.actor.optimizer.zero_grad()
                    actor_loss.backward()
                    actor_gradient_norm = float(torch.sqrt(sum(
                        parameter.grad.detach().pow(2).sum()
                        for parameter in self.actor.parameters()
                        if parameter.grad is not None
                    )))
                    policy_kl_record = actor_optimizer_step_with_kl_bound(
                        self.actor,
                        self.actor.optimizer,
                        replay_data.observations,
                        monitor=args.monitor_policy_kl or args.policy_max_kl > 0.0,
                        max_kl=args.policy_max_kl,
                        bisection_steps=args.policy_kl_bisection_steps,
                    )
                    if policy_kl_record is not None:
                        history = getattr(self, "_policy_kl_history", [])
                        history.append(policy_kl_record)
                        self._policy_kl_history = history[-10_000:]
                        raw_values = np.asarray([
                            item["raw_kl"] for item in self._policy_kl_history
                        ], dtype=np.float64)
                        committed_values = np.asarray([
                            item["committed_kl"] for item in self._policy_kl_history
                        ], dtype=np.float64)
                        scales = np.asarray([
                            item["commit_scale"] for item in self._policy_kl_history
                        ], dtype=np.float64)
                        self._policy_kl_tail = {
                            "window_updates": int(len(self._policy_kl_history)),
                            "raw_kl_mean": float(np.mean(raw_values)),
                            "raw_kl_p95": float(np.percentile(raw_values, 95)),
                            "raw_kl_max": float(np.max(raw_values)),
                            "committed_kl_mean": float(np.mean(committed_values)),
                            "committed_kl_max": float(np.max(committed_values)),
                            "commit_scale_mean": float(np.mean(scales)),
                            "limited_fraction": float(np.mean(scales < 1.0)),
                        }
                else:
                    actor_gradient_norm = 0.0

                if args.diagnose_instability:
                    with torch.no_grad():
                        q_stack = torch.cat(current_q, dim=1)
                        td_error = target_q - q_stack.min(dim=1, keepdim=True).values
                        actor_mean, actor_log_std, _ = actor_statistics(
                            self.actor, replay_data.observations
                        )
                        actor_action = torch.tanh(actor_mean)
                        instability_records.append({
                            "reward_mean": float(replay_data.rewards.mean()),
                            "done_fraction": float(replay_data.dones.float().mean()),
                            "observation_norm_mean": float(replay_data.observations.norm(dim=1).mean()),
                            "target_g_mean": float(target_q.mean()),
                            "target_g_std": float(target_q.std(unbiased=False)),
                            "current_g_mean": float(q_stack.min(dim=1).values.mean()),
                            "critic_head_gap": float((q_stack[:, 0] - q_stack[:, 1]).abs().mean()),
                            "td_error_mean": float(td_error.mean()),
                            "td_error_abs_mean": float(td_error.abs().mean()),
                            "entropy_coefficient": float(ent_coef),
                            "sample_log_prob_mean": float(log_prob.mean()),
                            "actor_log_std_mean": float(actor_log_std.mean()),
                            "actor_action_abs_mean": float(actor_action.abs().mean()),
                            "actor_action_saturation_fraction": float((actor_action.abs() >= 0.95).float().mean()),
                            "critic_gradient_norm": critic_gradient_norm,
                            "actor_gradient_norm": actor_gradient_norm,
                            "transition_loss": float(transition_loss.detach()) if transition_loss is not None else 0.0,
                            "transition_coupling": float(transition_coupling),
                        })

                if update_index % args.target_update_period == 0:
                    local_slow_copy_update(self.critic, self.critic_target, self.tau)
                    local_stat_copy_update(self.batch_norm_stats, self.batch_norm_stats_target)

                if args.forced_packet_out and getattr(self, "_forced_packet_export_started", False):
                    forced_packet_path = getattr(self, "_forced_packet_export_path", Path(args.forced_packet_out))
                    packet_meta = finalize_forced_packet_npz(
                        path=forced_packet_path,
                        model=self,
                        transition_model=transition_model,
                        transition_optimizer=transition_optimizer,
                        extra_arrays=getattr(self, "_forced_packet_extra_arrays", {}),
                    )
                    self._forced_packet_extra_arrays = {}
                    exported_count = int(getattr(self, "_forced_packet_export_count", 0)) + 1
                    self._forced_packet_export_count = exported_count
                    print(json.dumps({
                        "forced_packet": str(forced_packet_path),
                        "npz": packet_meta["npz"],
                        "before_hash": packet_meta["before_hash"],
                        "after_hash": packet_meta["after_hash"],
                        "exported_count": exported_count,
                    }), flush=True)
                    self._forced_packet_export_started = False
                    if exported_count >= args.forced_packet_count:
                        raise SystemExit(0)

            self._n_updates += gradient_steps
            self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
            self.logger.record("train/ent_coef", np.mean(ent_coefs))
            self.logger.record("train/actor_loss", np.mean(actor_losses))
            self.logger.record("train/critic_loss", np.mean(critic_losses))
            if transition_losses:
                self.logger.record("train/transition_loss", np.mean(transition_losses))
            if transition_epistemic_bonuses:
                self.logger.record(
                    "train/transition_epistemic_bonus",
                    np.mean(transition_epistemic_bonuses),
                )
            if transition_weighted_epistemic_bonuses:
                self.logger.record(
                    "train/transition_weighted_epistemic_bonus",
                    np.mean(transition_weighted_epistemic_bonuses),
                )
            if transition_precisions:
                self.logger.record("train/transition_precision", np.mean(transition_precisions))
            if model_target_losses:
                self.logger.record("train/model_target_loss", np.mean(model_target_losses))
            if transition_couplings:
                self.logger.record("train/transition_coupling", np.mean(transition_couplings))
            if encoder_decoder_losses:
                self.logger.record("train/encoder_decoder_loss", np.mean(encoder_decoder_losses))
            policy_kl_tail = getattr(self, "_policy_kl_tail", None)
            if policy_kl_tail is not None:
                self.logger.record("train/policy_raw_kl_mean", policy_kl_tail["raw_kl_mean"])
                self.logger.record("train/policy_committed_kl_mean", policy_kl_tail["committed_kl_mean"])
                self.logger.record("train/policy_kl_limited_fraction", policy_kl_tail["limited_fraction"])
            self._transition_aux_tail = {
                "transition_loss": float(np.mean(transition_losses[-1000:])) if transition_losses else None,
                "transition_epistemic_bonus": (
                    float(np.mean(transition_epistemic_bonuses[-1000:]))
                    if transition_epistemic_bonuses else None
                ),
                "transition_weighted_epistemic_bonus": (
                    float(np.mean(transition_weighted_epistemic_bonuses[-1000:]))
                    if transition_weighted_epistemic_bonuses else None
                ),
                "transition_precision": float(np.mean(transition_precisions[-1000:])) if transition_precisions else None,
                "transition_coupling": float(np.mean(transition_couplings[-1000:])) if transition_couplings else None,
                "model_target_loss": float(np.mean(model_target_losses[-1000:])) if model_target_losses else None,
            }
            self._encoder_decoder_tail = {
                "encoder_decoder_loss": (
                    float(np.mean(encoder_decoder_losses[-1000:])) if encoder_decoder_losses else None
                ),
            }
            if ent_coef_losses:
                self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
            if instability_records:
                history = getattr(self, "_instability_history", [])
                history.extend(instability_records)
                self._instability_history = history[-10_000:]
                names = instability_records[0].keys()
                self._instability_tail = {
                    name: float(np.mean([record[name] for record in self._instability_history]))
                    for name in names
                }
            if uncertainty_losses:
                self._g_uncertainty_tail = {
                    "loss": float(np.mean(uncertainty_losses)),
                    "replay_uncertainty_mean": float(np.mean(replay_uncertainties)),
                }
            if policy_support_records:
                history = getattr(self, "_policy_support_history", [])
                history.extend(policy_support_records)
                self._policy_support_history = history[-10_000:]
                self._policy_support_tail = {
                    name: float(np.mean([record[name] for record in self._policy_support_history]))
                    for name in policy_support_records[0]
                }

    class ProgressCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.interval_evals: list[dict[str, object]] = []

        def _on_step(self) -> bool:
            if args.log_every and self.num_timesteps % args.log_every == 0:
                print(json.dumps({
                    "step": self.num_timesteps,
                    "updates": self.model._n_updates,
                    "policy_objective": args.policy_objective,
                    "policy_kl_tail": getattr(self.model, "_policy_kl_tail", None),
                    "instability_tail": getattr(self.model, "_instability_tail", None),
                    "g_uncertainty_tail": getattr(self.model, "_g_uncertainty_tail", None),
                    "policy_support_tail": getattr(self.model, "_policy_support_tail", None),
                }), flush=True)
            if args.eval_every and self.num_timesteps % args.eval_every == 0:
                if args.diagnose_instability:
                    evaluation_seed_argument = 700_000
                    returns, lengths, value_diagnostics = evaluate_walker_with_value_diagnostics(
                        self.model,
                        evaluation_seed_argument,
                        args.eval_episodes,
                        args.discount,
                        g_uncertainty_ensemble,
                    )
                else:
                    evaluation_seed_argument = args.seed + self.num_timesteps
                    returns, lengths = evaluate_walker(
                        self.model, evaluation_seed_argument, args.eval_episodes
                    )
                    value_diagnostics = None
                record = {
                    "step": self.num_timesteps,
                    "updates": self.model._n_updates,
                    "returns": returns,
                    "lengths": lengths,
                    "mean_return": float(np.mean(returns)),
                    "evaluation_seed_argument": evaluation_seed_argument,
                    "policy_kl_tail": getattr(self.model, "_policy_kl_tail", None),
                    "instability_tail": getattr(self.model, "_instability_tail", None),
                    "value_diagnostics": value_diagnostics,
                    "g_uncertainty_tail": getattr(self.model, "_g_uncertainty_tail", None),
                    "policy_support_tail": getattr(self.model, "_policy_support_tail", None),
                }
                self.interval_evals.append(record)
                print(json.dumps({"interval_eval": record}), flush=True)
            return True

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = make_walker_training_env(args)
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    algorithm = VariationalPolicySAC
    if args.load_model:
        model = algorithm.load(args.load_model, env=env, device=args.device)
        model.learning_starts = args.learning_starts
        model.batch_size = args.batch_size
        model.buffer_size = args.buffer_size
        model.gamma = args.discount
        model.tau = args.target_rate
        model.target_update_interval = args.target_update_period
    else:
        model = algorithm(
            "MlpPolicy",
            env,
            seed=args.seed,
            device=args.device,
            learning_rate=args.learning_rate,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            gamma=args.discount,
            tau=args.target_rate,
            target_update_interval=args.target_update_period,
            ent_coef=(
                f"auto_{args.initial_entropy_coefficient}"
                if args.entropy_mode == "auto"
                else str(args.fixed_entropy_coefficient)
            ),
            train_freq=1,
            gradient_steps=1,
            verbose=0,
        )
    if args.g_uncertainty_observer:
        rng_state = torch.random.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(args.seed + 600_000)
        g_uncertainty_ensemble = GUncertaintyEnsemble(
            observation_dim=observation_dim,
            action_dim=action_dim,
            heads=args.g_uncertainty_heads,
            hidden_dim=args.g_uncertainty_hidden_dim,
        ).to(args.device)
        g_uncertainty_optimizer = torch.optim.Adam(
            g_uncertainty_ensemble.parameters(),
            lr=args.g_uncertainty_learning_rate,
            weight_decay=0.0,
            foreach=False,
            fused=False,
        )
        torch.random.set_rng_state(rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
    if args.transition_aux_mode != "off":
        rng_state = torch.random.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(args.seed + 700_000)
        transition_model = TransitionModel(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dim=args.transition_hidden_dim,
        ).to(args.device)
        transition_optimizer = torch.optim.Adam(
            transition_model.parameters(),
            lr=transition_lr,
            weight_decay=0.0,
            foreach=False,
            fused=False,
        )
        torch.random.set_rng_state(rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
        if args.load_transition_model:
            transition_state = torch.load(args.load_transition_model, map_location=args.device)
            transition_model.load_state_dict(transition_state)
    if args.encoder_decoder_mode != "off":
        rng_state = torch.random.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(args.seed + 800_000)
        encoder_decoder = ObservationAutoencoder(
            observation_dim=observation_dim,
            latent_dim=args.encoder_decoder_latent_dim,
            hidden_dim=args.encoder_decoder_hidden_dim,
        ).to(args.device)
        encoder_decoder_optimizer = torch.optim.Adam(
            encoder_decoder.parameters(),
            lr=encoder_decoder_lr,
            weight_decay=0.0,
            foreach=False,
            fused=False,
        )
        torch.random.set_rng_state(rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)

    initial_returns, initial_lengths = evaluate_walker(model, args.seed, args.eval_episodes)
    initial_perturbed_returns = None
    initial_perturbed_lengths = None
    if args.software_perturbation_step >= 0:
        initial_perturbed_returns, initial_perturbed_lengths = evaluate_walker_under_gravity(
            model,
            args.seed + 300_000,
            args.eval_episodes,
            args.software_perturbation_gravity_scale,
        )
    started = time.perf_counter()
    local_tail_losses: dict[str, float | None] | None = None
    progress_callback = ProgressCallback()
    if args.memory_mode == "central":
        model.learn(total_timesteps=args.timesteps, callback=progress_callback, log_interval=None)
    else:
        device = torch.device(args.device)
        _, local_tail_losses = learn_with_local_schedule(
            model, env, args, device, policy_lr, g_lr, entropy_lr
        )
    elapsed = time.perf_counter() - started
    final_returns, final_lengths = evaluate_walker(model, args.seed, args.eval_episodes)
    final_perturbed_returns = None
    final_perturbed_lengths = None
    if args.software_perturbation_step >= 0:
        final_perturbed_returns, final_perturbed_lengths = evaluate_walker_under_gravity(
            model,
            args.seed + 300_000,
            args.eval_episodes,
            args.software_perturbation_gravity_scale,
        )
    env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    if transition_model is not None:
        torch.save(transition_model.state_dict(), output.with_suffix(".transition.pt"))
    if encoder_decoder is not None:
        torch.save(encoder_decoder.state_dict(), output.with_suffix(".encoder_decoder.pt"))
    if g_uncertainty_ensemble is not None:
        torch.save(g_uncertainty_ensemble.state_dict(), output.with_suffix(".g_uncertainty.pt"))

    mean_return = float(np.mean(final_returns))
    changed = [] if args.policy_objective == "sac" else ["actor_objective"]
    if args.batch_size != 256:
        changed.append("batch_size")
    if args.learning_rate != 3e-4:
        changed.append("learning_rate")
    if args.entropy_mode != "auto":
        changed.append("fixed_entropy_coefficient")
    elif args.initial_entropy_coefficient != 1.0:
        changed.append("initial_entropy_coefficient")
    if len({policy_lr, g_lr, entropy_lr}) > 1:
        changed.append("role_learning_rates")
    if any(period != 1 for period in (
        args.entropy_update_period,
        args.g_update_period,
        args.policy_update_period,
        args.target_update_period,
    )):
        changed.append("diagnostic_update_periods")
    if args.target_rate != 0.005:
        changed.append("target_rate")
    if args.monitor_policy_kl:
        changed.append("policy_kl_monitor")
    if args.policy_max_kl > 0.0:
        changed.append("policy_kl_bound")
    if args.transition_aux_mode != "off":
        changed.append("auxiliary_transition_model")
    if args.encoder_decoder_mode != "off":
        changed.append("auxiliary_encoder_decoder")
    if args.g_uncertainty_observer:
        changed.append("auxiliary_g_uncertainty_observer")
    if args.policy_replay_support_radius > 0.0:
        changed.append("policy_replay_support_gate")

    result = {
        "method": "millidge_julia_like_walker_reference",
        "policy_objective": args.policy_objective,
        "changed_from_canonical_sac": changed,
        "neutral_initialization": args.load_model is None,
        "loaded_anchor_continuation": args.load_model is not None,
        "timesteps": args.timesteps,
        "learning_starts": args.learning_starts,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "memory_mode": args.memory_mode,
        "replay": args.memory_mode == "central",
        "central_replay": args.memory_mode == "central",
        "replay_sampler": args.memory_mode == "central",
        "local_scheduled_memory": args.memory_mode == "local-schedule",
        "local_recall_stride": args.local_recall_stride if args.memory_mode == "local-schedule" else None,
        "local_schedule": args.local_schedule if args.memory_mode == "local-schedule" else None,
        "local_permutation_seed": args.local_permutation_seed if args.memory_mode == "local-schedule" else None,
        "minibatches": True,
        "minibatch_source": (
            "global_random_replay_sampler" if args.memory_mode == "central" else f"fixed_local_{args.local_schedule}_schedule"
        ),
        "warmup": True,
        "entropy_mode": args.entropy_mode,
        "entropy_coefficient": (
            "automatic" if args.entropy_mode == "auto" else args.fixed_entropy_coefficient
        ),
        "initial_entropy_coefficient": (
            args.initial_entropy_coefficient if args.entropy_mode == "auto" else None
        ),
        "temperature_optimizer": args.entropy_mode == "auto",
        "learning_rate": args.learning_rate,
        "role_learning_rates": {"policy": policy_lr, "g": g_lr, "entropy": entropy_lr},
        "diagnostic_update_periods": {
            "entropy": args.entropy_update_period,
            "g": args.g_update_period,
            "policy": args.policy_update_period,
            "target": args.target_update_period,
        },
        "discount": args.discount,
        "target_rate": args.target_rate,
        "target_network": True,
        "transition_aux_mode": args.transition_aux_mode,
        "transition_model": args.transition_aux_mode != "off",
        "transition_model_weight": args.transition_model_weight if args.transition_aux_mode != "off" else 0.0,
        "transition_coupling_form": args.transition_coupling_form if args.transition_aux_mode != "off" else None,
        "transition_max_coupling": args.transition_max_coupling if args.transition_aux_mode != "off" else None,
        "transition_precision_scale": args.transition_precision_scale if args.transition_aux_mode != "off" else None,
        "transition_precision_ema_rate": args.transition_precision_ema_rate if args.transition_aux_mode != "off" else None,
        "transition_precision_threshold": args.transition_precision_threshold if args.transition_aux_mode != "off" else None,
        "transition_hidden_dim": args.transition_hidden_dim if args.transition_aux_mode != "off" else None,
        "transition_learning_rate": transition_lr if args.transition_aux_mode != "off" else None,
        "transition_precision_rule": (
            "exp(-MSE(T(s,a),s_next)/transition_precision_scale), zeroed below transition_precision_threshold"
            if (
                args.transition_aux_mode != "off"
                and args.transition_coupling_form not in (
                    "epistemic-bonus",
                    "epistemic-mean",
                )
            ) else None
        ),
        "transition_target_equation": (
            "reward + transition_model_weight * capped_precision * "
            "mean((s_next-T(s,a))^2) + "
            "(1-done) * discount * target_G(s_next, policy(s_next))"
            if args.transition_coupling_form == "precision-epistemic" else
            "reward + transition_model_weight * mean((s_next-T(s,a))^2) + "
            "(1-done) * discount * target_G(s_next, policy(s_next))"
            if args.transition_coupling_form == "epistemic-mean" else
            "reward + transition_model_weight * sum((s_next-T(s,a))^2) + "
            "(1-done) * discount * target_G(s_next, policy(s_next))"
            if args.transition_coupling_form == "epistemic-bonus" else
            "real/model successor target coupling"
            if args.transition_aux_mode != "off" else None
        ),
        "encoder_decoder_mode": args.encoder_decoder_mode,
        "encoder_decoder_model": args.encoder_decoder_mode != "off",
        "encoder_decoder_latent_dim": (
            args.encoder_decoder_latent_dim if args.encoder_decoder_mode != "off" else None
        ),
        "encoder_decoder_hidden_dim": (
            args.encoder_decoder_hidden_dim if args.encoder_decoder_mode != "off" else None
        ),
        "encoder_decoder_learning_rate": (
            encoder_decoder_lr if args.encoder_decoder_mode != "off" else None
        ),
        "encoder_decoder_objective": (
            "MSE(decoder(encoder(o)), o) over observations and successor observations"
            if args.encoder_decoder_mode != "off" else None
        ),
        "target_update_form": "per_parameter_local_slow_copy",
        "target_update_equation": "w_slow=(1-tau)*w_slow+tau*w_fast",
        "optimizer": "adam",
        "autograd_backward": True,
        "policy_samples": args.policy_samples if args.policy_objective == "variational" else None,
        "monitor_policy_kl": args.monitor_policy_kl,
        "policy_max_kl": args.policy_max_kl if args.policy_max_kl > 0.0 else None,
        "policy_kl_bisection_steps": (
            args.policy_kl_bisection_steps if args.policy_max_kl > 0.0 else None
        ),
        "policy_kl_tail": getattr(model, "_policy_kl_tail", None),
        "g_uncertainty_observer": args.g_uncertainty_observer,
        "g_uncertainty_heads": args.g_uncertainty_heads if args.g_uncertainty_observer else None,
        "g_uncertainty_hidden_dim": args.g_uncertainty_hidden_dim if args.g_uncertainty_observer else None,
        "g_uncertainty_learning_rate": args.g_uncertainty_learning_rate if args.g_uncertainty_observer else None,
        "g_uncertainty_bootstrap_fraction": args.g_uncertainty_bootstrap_fraction if args.g_uncertainty_observer else None,
        "g_uncertainty_tail": getattr(model, "_g_uncertainty_tail", None),
        "policy_replay_support_radius": (
            args.policy_replay_support_radius
            if args.policy_replay_support_radius > 0.0 else None
        ),
        "policy_support_tail": getattr(model, "_policy_support_tail", None),
        "diagnose_instability": args.diagnose_instability,
        "instability_tail": getattr(model, "_instability_tail", None),
        "initial_eval_returns": initial_returns,
        "initial_eval_lengths": initial_lengths,
        "initial_mean_eval_return": float(np.mean(initial_returns)),
        "initial_perturbed_eval_returns": initial_perturbed_returns,
        "initial_perturbed_eval_lengths": initial_perturbed_lengths,
        "initial_perturbed_mean_eval_return": (
            float(np.mean(initial_perturbed_returns))
            if initial_perturbed_returns is not None else None
        ),
        "interval_evals": progress_callback.interval_evals,
        "eval_returns": final_returns,
        "eval_lengths": final_lengths,
        "mean_eval_return": mean_return,
        "perturbed_eval_returns": final_perturbed_returns,
        "perturbed_eval_lengths": final_perturbed_lengths,
        "perturbed_mean_eval_return": (
            float(np.mean(final_perturbed_returns))
            if final_perturbed_returns is not None else None
        ),
        "acceptance_threshold": args.acceptance_threshold,
        "passed": bool(mean_return >= args.acceptance_threshold),
        "perturbed_passed": (
            bool(float(np.mean(final_perturbed_returns)) >= args.acceptance_threshold)
            if final_perturbed_returns is not None else None
        ),
        "elapsed_seconds": elapsed,
        "tail_losses": local_tail_losses,
        "loaded_model": args.load_model,
        "loaded_transition_model": args.load_transition_model,
        "software_perturbation": (
            env.diagnostics() if isinstance(env, WalkerPerturbationWrapper) else None
        ),
        "transition_aux_tail": getattr(model, "_transition_aux_tail", None),
        "encoder_decoder_tail": getattr(model, "_encoder_decoder_tail", None),
        "strict_algorithm1_claim": False,
        "hardware_claim": False,
        "reference_ablation": True,
        "claim_boundary": (
            "Algorithm-1-derived deep active inference reference. Central mode uses "
            "global replay/minibatches; local-schedule mode replaces those with "
            "bounded field-partitioned memory and fixed phase recall. Adam, warmup, "
            "target networks, entropy machinery, and autograd remain. Optional transition "
            "auxiliary mode is an ablation, not the accepted anchor unless it separately "
            "learns Walker from neutral. Not pure Algorithm 1."
        ),
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_local_schedule(args: argparse.Namespace) -> int:
    memory = LocalTransitionMemory(
        capacity=args.audit_memory_size,
        observation_dim=1,
        action_dim=1,
        batch_size=args.batch_size,
        recall_stride=args.local_recall_stride,
        schedule=args.local_schedule,
        permutation_seed=args.local_permutation_seed,
        device=torch.device("cpu"),
    )
    for slot in range(args.audit_memory_size):
        value = np.asarray([slot], dtype=np.float32)
        memory.write(value, value, float(slot), value, False)
    counts = np.zeros(args.audit_memory_size, dtype=np.int64)
    batches: list[list[int]] = []
    total_reads = args.audit_epochs * args.audit_memory_size
    if total_reads % args.batch_size != 0:
        raise SystemExit("audit epochs * memory size must be divisible by --batch-size")
    for _ in range(total_reads // args.batch_size):
        batch = memory.scheduled_batch()
        slots = batch.observations.cpu().numpy().reshape(-1).astype(int).tolist()
        batches.append(slots)
        for slot in slots:
            counts[slot] += 1
    expected = args.audit_epochs
    result = {
        "format": "local_schedule_uniformity_audit_v1",
        "schedule": args.local_schedule,
        "memory_size": args.audit_memory_size,
        "batch_size": args.batch_size,
        "recall_stride": args.local_recall_stride,
        "epochs": args.audit_epochs,
        "counts": counts.tolist(),
        "expected_count_per_slot": expected,
        "max_count_error": int(np.max(np.abs(counts - expected))),
        "first_batches": batches[: min(8, len(batches))],
        "passed": bool(np.all(counts == expected)),
    }
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_local_pc_gradient(args: argparse.Namespace) -> int:
    """Audit one-layer local error-gradient transport against autograd."""
    batch_size = int(args.batch_size)
    in_dim = int(args.audit_pc_input_dim)
    out_dim = int(args.audit_pc_output_dim)
    if batch_size < 1 or in_dim < 1 or out_dim < 1:
        raise SystemExit("batch size and PC audit dimensions must be positive")
    torch.manual_seed(int(args.seed))

    inputs = torch.randn(batch_size, in_dim, dtype=torch.float32)
    targets = torch.randn(batch_size, out_dim, dtype=torch.float32)
    layer = nn.Linear(in_dim, out_dim)

    predictions = layer(inputs)
    errors = predictions - targets
    loss = 0.5 * errors.square().sum(dim=1).mean()
    layer.zero_grad()
    loss.backward()
    autograd_weight = layer.weight.grad.detach().clone()
    autograd_bias = layer.bias.grad.detach().clone()

    post_error = errors.detach() / batch_size
    local_weight = post_error.T @ inputs
    local_bias = post_error.sum(dim=0)

    weight_delta = autograd_weight - local_weight
    bias_delta = autograd_bias - local_bias
    tolerance = float(args.tolerance)
    weight_max = float(torch.max(torch.abs(weight_delta)))
    bias_max = float(torch.max(torch.abs(bias_delta)))
    passed = weight_max <= tolerance and bias_max <= tolerance
    result = {
        "format": "local_pc_gradient_audit_v1",
        "claim_boundary": (
            "Audits one fixed-prediction dense layer only: autograd weight and bias "
            "gradients for a squared prediction-error objective are matched by local "
            "post_error * pre_activity accumulation. This does not prove full "
            "Walker role replacement, nonlinear PC settling, policy/G objectives, "
            "behavioral learning, RTL, or GDS."
        ),
        "objective": "0.5 * mean(sum((prediction - target)^2))",
        "local_rule": "dW_ij=sum_batch(post_error_i * pre_activity_j); db_i=sum_batch(post_error_i)",
        "batch_size": batch_size,
        "input_dim": in_dim,
        "output_dim": out_dim,
        "synapse_count": int(in_dim * out_dim),
        "neuron_count": out_dim,
        "weight_max_abs_delta": weight_max,
        "bias_max_abs_delta": bias_max,
        "weight_l2_delta": float(torch.linalg.vector_norm(weight_delta)),
        "bias_l2_delta": float(torch.linalg.vector_norm(bias_delta)),
        "tolerance": tolerance,
        "passed": bool(passed),
        "hardware_claim": False,
    }
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def audit_walker_anchor_role_inventory(args: argparse.Namespace) -> int:
    """Record the concrete trainable roles exposed by the active Walker anchor."""
    from stable_baselines3 import SAC

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    env = gym.make("Walker2d-v5")
    try:
        model = SAC(
            "MlpPolicy",
            env,
            seed=args.seed,
            device="cpu",
            learning_rate=args.learning_rate,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            gamma=args.discount,
            tau=args.target_rate,
            target_update_interval=args.target_update_period,
            ent_coef=f"auto_{args.initial_entropy_coefficient}",
            train_freq=1,
            gradient_steps=1,
            verbose=0,
        )
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))

        def parameter_count(module: nn.Module | None) -> int:
            if module is None:
                return 0
            return int(sum(parameter.numel() for parameter in module.parameters()))

        top_level_modules = sorted(name for name, value in vars(model).items() if isinstance(value, nn.Module))
        policy_modules = sorted(name for name, _module in model.policy.named_children())
        transition_like_names = [
            name for name in top_level_modules + [f"policy.{name}" for name in policy_modules]
            if any(token in name.lower() for token in ("transition", "world", "dynamics", "decoder", "encoder"))
        ]
        roles = {
            "policy_actor": {
                "present": True,
                "owner": "model.actor",
                "parameter_count": parameter_count(model.actor),
                "local_gradient_audit": "walker_policy_local_gradient_audit.json",
            },
            "expected_free_energy_g_twin_critic": {
                "present": True,
                "owner": "model.critic",
                "parameter_count": parameter_count(model.critic),
                "local_gradient_audit": "walker_critic_local_gradient_audit.json",
            },
            "slow_target_g_twin_critic": {
                "present": True,
                "owner": "model.critic_target",
                "parameter_count": parameter_count(model.critic_target),
                "local_update_audit": "local_target_copy_audit.json",
            },
            "precision_temperature": {
                "present": bool(model.log_ent_coef is not None),
                "owner": "model.log_ent_coef",
                "parameter_count": 0 if model.log_ent_coef is None else int(model.log_ent_coef.numel()),
                "local_update_audit": "local_temperature_precision_audit.json",
            },
            "transition_world_model": {
                "present": bool(transition_like_names),
                "owner": None if not transition_like_names else transition_like_names,
                "parameter_count": 0,
                "local_gradient_audit": None,
            },
            "encoder_decoder_observation_model": {
                "present": False,
                "owner": None,
                "parameter_count": 0,
                "local_gradient_audit": None,
            },
        }
        result = {
            "format": "walker_anchor_role_inventory_v1",
            "claim_boundary": (
                "Inventory audit only: instantiates the active Walker software anchor and "
                "records which trainable roles are actually present. The current anchor "
                "exposes actor/policy, twin critic/G, slow target critic/G, replay, batch, "
                "Adam, and temperature state, but no separate transition/world-model module. "
                "This does not prove behavioral acquisition, replay locality, integrated "
                "local updates, RTL, or GDS."
            ),
            "software_anchor": "warmup_ablation_variational_batch16_learningstarts16_seed7_500k",
            "observation_dim": obs_dim,
            "action_dim": action_dim,
            "top_level_torch_modules": top_level_modules,
            "policy_child_modules": policy_modules,
            "transition_like_module_names": transition_like_names,
            "roles": roles,
            "passed": True,
            "hardware_claim": False,
        }
    finally:
        env.close()
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


def audit_local_integration_manifest(args: argparse.Namespace) -> int:
    """Write a manifest for the current localized inference-engine bridge status."""
    output = Path(args.output).with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact_names = {
        "distributed_field_memory": "distributed_field_memory_recall_audit.json",
        "batch16_accumulator": "batch16_gradient_accumulator_audit_smoke_audit.json",
        "local_adam": "local_adam_equivalence_audit.json",
        "target_slow_copy": "local_target_copy_audit.json",
        "temperature_precision": "local_temperature_precision_audit.json",
        "pc_dense_gradient": "local_pc_gradient_audit.json",
        "pc_mlp_gradient": "local_pc_mlp_gradient_audit.json",
        "walker_anchor_role_inventory": "walker_anchor_role_inventory.json",
        "integrated_local_update_parity": "integrated_local_update_parity_audit.json",
        "integrated_local_trajectory_parity": "integrated_local_trajectory_parity_audit.json",
        "walker_critic_local_gradient": "walker_critic_local_gradient_audit.json",
        "walker_policy_local_gradient": "walker_policy_local_gradient_audit.json",
    }
    artifact_dir = output.parent
    bridge_items: dict[str, dict[str, object]] = {}
    for name, filename in artifact_names.items():
        path = artifact_dir / filename
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError:
                data = {"passed": False, "decode_error": True}
            bridge_items[name] = {
                "artifact": str(path),
                "exists": True,
                "passed": bool(data.get("passed", False)),
                "format": data.get("format"),
                "claim_boundary": data.get("claim_boundary"),
            }
        else:
            bridge_items[name] = {
                "artifact": str(path),
                "exists": False,
                "passed": False,
                "format": None,
                "claim_boundary": "missing artifact",
            }
    passed = all(item["passed"] for item in bridge_items.values())
    result = {
        "format": "local_inference_bridge_manifest_v1",
        "claim_boundary": (
            "Integration manifest for audited local bridge primitives only. It does not "
            "claim a full hardware-faithful Walker learner, replay sample-selection "
            "solution, role-complete PC replacement, RTL parity, GDS, or behavioral "
            "acquisition. It records whether the current bridge artifacts are present "
            "and individually passing."
        ),
        "software_anchor": {
            "command": (
                "python3 scripts/inference_engine.py policy-ablation --policy-objective "
                "variational --seed 7 --timesteps 500000 --batch-size 16 "
                "--learning-starts 16 --output "
                "runs/millidge_m3/warmup_ablation_variational_batch16_learningstarts16_seed7_500k"
            ),
            "artifact": "runs/millidge_m3/warmup_ablation_variational_batch16_learningstarts16_seed7_500k.json",
            "mean_eval_return": 3646.043612349451,
            "acceptance_threshold": 1500.0,
        },
        "bridge_items": bridge_items,
        "passed_bridge_items": sorted(name for name, item in bridge_items.items() if item["passed"]),
        "remaining_invalid_for_full_engine_claim": [
            "hardware-faithful replay sample selection",
            "current software anchor has no separate transition/world-model role to localize",
            "neutral Walker acquisition with all localized mechanisms integrated",
            "reference RTL parity",
            "physical neuron/tile RTL parity",
            "OpenLane/GDS/post-layout signoff",
        ],
        "passed": bool(passed),
        "hardware_claim": False,
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def audit_local_pc_mlp_gradient(args: argparse.Namespace) -> int:
    """Audit two-layer local error transport against autograd."""
    batch_size = int(args.batch_size)
    in_dim = int(args.audit_pc_input_dim)
    hidden_dim = int(args.audit_pc_hidden_dim)
    out_dim = int(args.audit_pc_output_dim)
    if batch_size < 1 or in_dim < 1 or hidden_dim < 1 or out_dim < 1:
        raise SystemExit("batch size and PC audit dimensions must be positive")
    torch.manual_seed(int(args.seed))

    inputs = torch.randn(batch_size, in_dim, dtype=torch.float32)
    targets = torch.randn(batch_size, out_dim, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, out_dim))
    first = model[0]
    second = model[2]
    assert isinstance(first, nn.Linear) and isinstance(second, nn.Linear)

    hidden_preact = first(inputs)
    hidden = torch.tanh(hidden_preact)
    predictions = second(hidden)
    errors = predictions - targets
    loss = 0.5 * errors.square().sum(dim=1).mean()
    model.zero_grad()
    loss.backward()

    autograd_w1 = first.weight.grad.detach().clone()
    autograd_b1 = first.bias.grad.detach().clone()
    autograd_w2 = second.weight.grad.detach().clone()
    autograd_b2 = second.bias.grad.detach().clone()

    output_error = errors.detach() / batch_size
    local_w2 = output_error.T @ hidden.detach()
    local_b2 = output_error.sum(dim=0)
    hidden_error = (output_error @ second.weight.detach()) * (1.0 - hidden.detach().square())
    local_w1 = hidden_error.T @ inputs
    local_b1 = hidden_error.sum(dim=0)

    deltas = {
        "layer0_weight": autograd_w1 - local_w1,
        "layer0_bias": autograd_b1 - local_b1,
        "layer1_weight": autograd_w2 - local_w2,
        "layer1_bias": autograd_b2 - local_b2,
    }
    max_abs = {key: float(torch.max(torch.abs(value))) for key, value in deltas.items()}
    l2 = {key: float(torch.linalg.vector_norm(value)) for key, value in deltas.items()}
    tolerance = float(args.tolerance)
    passed = all(value <= tolerance for value in max_abs.values())
    result = {
        "format": "local_pc_mlp_gradient_audit_v1",
        "claim_boundary": (
            "Audits a two-layer tanh MLP only: autograd gradients for a squared "
            "prediction-error objective are matched by local output error, local "
            "reverse-edge hidden error transport, tanh derivative, and "
            "post_error * pre_activity accumulation. This does not prove full "
            "Walker role replacement, variational policy/G objectives, nonlinear "
            "PC settling dynamics, behavioral learning, RTL, or GDS."
        ),
        "objective": "0.5 * mean(sum((prediction - target)^2))",
        "local_rules": [
            "output_error=(prediction-target)/batch_size",
            "dW_out=output_error^T * hidden_activity",
            "hidden_error=(output_error * W_out) * tanh_derivative(hidden_preact)",
            "dW_hidden=hidden_error^T * input_activity",
        ],
        "batch_size": batch_size,
        "input_dim": in_dim,
        "hidden_dim": hidden_dim,
        "output_dim": out_dim,
        "synapse_count": int(in_dim * hidden_dim + hidden_dim * out_dim),
        "max_abs_delta": max_abs,
        "l2_delta": l2,
        "tolerance": tolerance,
        "passed": bool(passed),
        "hardware_claim": False,
    }
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def _local_sequential_mlp_gradients(network: nn.Sequential, inputs: torch.Tensor, output_error: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    caches: list[tuple[str, nn.Module | None, torch.Tensor]] = []
    value = inputs
    for module in network:
        if isinstance(module, nn.Linear):
            caches.append(("linear", module, value.detach()))
            value = module(value)
        elif isinstance(module, nn.ReLU):
            caches.append(("relu", None, value.detach()))
            value = F.relu(value)
        elif isinstance(module, nn.Tanh):
            caches.append(("tanh", None, value.detach()))
            value = torch.tanh(value)
        else:
            raise TypeError(f"unsupported local MLP module: {module.__class__.__name__}")
    error = output_error.detach()
    reversed_param_grads: list[torch.Tensor] = []
    for kind, module, cached in reversed(caches):
        if kind == "relu":
            error = error * (cached > 0).to(error.dtype)
        elif kind == "tanh":
            tanh_value = torch.tanh(cached)
            error = error * (1.0 - tanh_value.square())
        elif kind == "linear":
            assert isinstance(module, nn.Linear)
            weight_grad = error.T @ cached
            bias_grad = error.sum(dim=0)
            reversed_param_grads.append(bias_grad)
            reversed_param_grads.append(weight_grad)
            error = error @ module.weight.detach()
    return list(reversed(reversed_param_grads)), value.detach()


def audit_walker_policy_local_gradient(args: argparse.Namespace) -> int:
    """Audit actual Walker variational actor gradients against local error transport."""
    from stable_baselines3 import SAC

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    env = gym.make("Walker2d-v5")
    try:
        model = SAC(
            "MlpPolicy",
            env,
            seed=args.seed,
            device="cpu",
            learning_rate=args.learning_rate,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            gamma=args.discount,
            tau=args.target_rate,
            target_update_interval=args.target_update_period,
            ent_coef=f"auto_{args.initial_entropy_coefficient}",
            train_freq=1,
            gradient_steps=1,
            verbose=0,
        )
        actor = model.actor
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
        observations = torch.randn(args.batch_size, obs_dim, dtype=torch.float32)
        repeated = observations.repeat_interleave(args.policy_samples, dim=0)
        features = actor.extract_features(repeated, actor.features_extractor)
        latent = actor.latent_pi(features)
        mean = actor.mu(latent)
        raw_log_std = actor.log_std(latent)
        log_std_min = getattr(actor, "LOG_STD_MIN", -20)
        log_std_max = getattr(actor, "LOG_STD_MAX", 2)
        log_std = torch.clamp(raw_log_std, log_std_min, log_std_max)
        std = torch.exp(log_std)
        with torch.no_grad():
            noise = torch.randn_like(mean)
            raw_action = mean + std * noise
            action = torch.tanh(raw_action)
        log_prob = log_probability(raw_action, action, mean, log_std, std)
        with torch.no_grad():
            minimum_q = torch.cat(model.critic(repeated, action), dim=1).min(dim=1, keepdim=True).values
            energy = log_prob.detach() - minimum_q / args.initial_entropy_coefficient
            energy = energy.reshape(-1, args.policy_samples)
            energy -= energy.mean(dim=1, keepdim=True)
            energy = energy.reshape(-1, 1)
        loss = (energy * log_prob).mean() * args.initial_entropy_coefficient
        actor.zero_grad()
        loss.backward()

        sample_count = int(repeated.shape[0])
        coeff = (args.initial_entropy_coefficient * energy.detach()) / sample_count
        centered = raw_action.detach() - mean.detach()
        inv_var = torch.exp(-2.0 * log_std.detach())
        mean_error = coeff * centered * inv_var
        log_std_error = coeff * (centered.square() * inv_var - 1.0)
        clamp_mask = ((raw_log_std.detach() >= log_std_min) & (raw_log_std.detach() <= log_std_max)).to(log_std_error.dtype)
        raw_log_std_error = log_std_error * clamp_mask

        mu_weight_grad = mean_error.T @ latent.detach()
        mu_bias_grad = mean_error.sum(dim=0)
        logstd_weight_grad = raw_log_std_error.T @ latent.detach()
        logstd_bias_grad = raw_log_std_error.sum(dim=0)
        latent_error = mean_error @ actor.mu.weight.detach() + raw_log_std_error @ actor.log_std.weight.detach()
        local_trunk_grads, _ = _local_sequential_mlp_gradients(actor.latent_pi, features.detach(), latent_error)

        comparisons: dict[str, dict[str, float | bool]] = {}
        tolerance = float(args.tolerance)

        def compare(name: str, autograd: torch.Tensor, local: torch.Tensor) -> None:
            delta = autograd.detach() - local.detach()
            max_abs = float(torch.max(torch.abs(delta))) if delta.numel() else 0.0
            comparisons[name] = {
                "max_abs_delta": max_abs,
                "l2_delta": float(torch.linalg.vector_norm(delta)),
                "passed": bool(max_abs <= tolerance),
            }

        trunk_params = list(actor.latent_pi.parameters())
        if len(trunk_params) != len(local_trunk_grads):
            raise RuntimeError("actor trunk local/autograd gradient count mismatch")
        for index, (parameter, local) in enumerate(zip(trunk_params, local_trunk_grads, strict=True)):
            assert parameter.grad is not None
            compare(f"latent_pi_{index}", parameter.grad, local)
        assert actor.mu.weight.grad is not None and actor.mu.bias.grad is not None
        assert actor.log_std.weight.grad is not None and actor.log_std.bias.grad is not None
        compare("mu_weight", actor.mu.weight.grad, mu_weight_grad)
        compare("mu_bias", actor.mu.bias.grad, mu_bias_grad)
        compare("log_std_weight", actor.log_std.weight.grad, logstd_weight_grad)
        compare("log_std_bias", actor.log_std.bias.grad, logstd_bias_grad)

        passed = all(bool(item["passed"]) for item in comparisons.values())
        result = {
            "format": "walker_policy_local_gradient_audit_v1",
            "claim_boundary": (
                "Audits the actual Walker variational policy actor gradient for one "
                "synthetic batch-16, 64-sample score-function objective. Autograd "
                "gradients for the actor trunk, mean head, and log-std head are matched "
                "by local score errors, reverse-error transport, and post_error * "
                "pre_activity accumulation. This does not prove transition objective "
                "replacement, replay sample selection, behavioral acquisition, RTL, or GDS."
            ),
            "software_anchor": "warmup_ablation_variational_batch16_learningstarts16_seed7_500k",
            "objective": "variational policy score-function loss with detached energy weights",
            "batch_size": int(args.batch_size),
            "policy_samples": int(args.policy_samples),
            "observation_dim": obs_dim,
            "action_dim": action_dim,
            "sample_count": sample_count,
            "comparison": comparisons,
            "tolerance": tolerance,
            "passed": bool(passed),
            "hardware_claim": False,
        }
    finally:
        env.close()
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_walker_critic_local_gradient(args: argparse.Namespace) -> int:
    """Audit actual Walker critic/G MLP gradients against local error transport."""
    from stable_baselines3 import SAC

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    env = gym.make("Walker2d-v5")
    try:
        model = SAC(
            "MlpPolicy",
            env,
            seed=args.seed,
            device="cpu",
            learning_rate=args.learning_rate,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            gamma=args.discount,
            tau=args.target_rate,
            target_update_interval=args.target_update_period,
            ent_coef=f"auto_{args.initial_entropy_coefficient}",
            train_freq=1,
            gradient_steps=1,
            verbose=0,
        )
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
        observations = torch.randn(args.batch_size, obs_dim, dtype=torch.float32)
        actions = torch.randn(args.batch_size, action_dim, dtype=torch.float32).clamp(-1.0, 1.0)
        target_q = torch.randn(args.batch_size, 1, dtype=torch.float32)
        critic_input = torch.cat([observations, actions], dim=1)

        current_q = model.critic(observations, actions)
        critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
        model.critic.zero_grad()
        critic_loss.backward()

        reports: list[dict[str, object]] = []
        all_passed = True
        tolerance = float(args.tolerance)
        for index, (q_value, q_network) in enumerate(zip(current_q, model.critic.q_networks, strict=True)):
            if not isinstance(q_network, nn.Sequential):
                raise TypeError(f"critic q_network {index} is not nn.Sequential")
            output_error = (q_value.detach() - target_q) / args.batch_size
            local_grads, _ = _local_sequential_mlp_gradients(q_network, critic_input, output_error)
            autograd_grads = [parameter.grad.detach().clone() for parameter in q_network.parameters()]
            if len(local_grads) != len(autograd_grads):
                raise RuntimeError("local/autograd gradient count mismatch")
            max_abs = []
            l2 = []
            for local, autograd in zip(local_grads, autograd_grads, strict=True):
                delta = autograd - local
                max_abs.append(float(torch.max(torch.abs(delta))))
                l2.append(float(torch.linalg.vector_norm(delta)))
            network_passed = all(value <= tolerance for value in max_abs)
            all_passed = all_passed and network_passed
            reports.append({
                "q_network": index,
                "layer_parameter_count": len(max_abs),
                "max_abs_delta_by_parameter": max_abs,
                "l2_delta_by_parameter": l2,
                "passed": bool(network_passed),
            })
        result = {
            "format": "walker_critic_local_gradient_audit_v1",
            "claim_boundary": (
                "Audits the actual Walker SAC/expected-G critic MLP gradient for one "
                "synthetic batch-16 bootstrapped target. Autograd gradients for each "
                "critic Q/G network are matched by local reverse-error transport and "
                "post_error * pre_activity accumulation. This does not prove policy "
                "gradient replacement, replay sample selection, behavioral acquisition, "
                "RTL, or GDS."
            ),
            "software_anchor": "warmup_ablation_variational_batch16_learningstarts16_seed7_500k",
            "objective": "0.5 * sum(MSE(q_i(observation, action), target_q)) over twin critics",
            "batch_size": int(args.batch_size),
            "observation_dim": obs_dim,
            "action_dim": action_dim,
            "critic_input_dim": int(critic_input.shape[1]),
            "q_network_count": len(reports),
            "reports": reports,
            "tolerance": tolerance,
            "passed": bool(all_passed),
            "hardware_claim": False,
        }
    finally:
        env.close()
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1



def _explicit_adam_update_parameter(
    parameter: torch.nn.Parameter,
    gradient: torch.Tensor,
    learning_rate: float,
    beta1: float,
    beta2: float,
    eps: float,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One explicit Adam update for a parameter-local optimizer state."""
    grad = gradient.detach()
    first_moment = torch.zeros_like(parameter.detach()).mul_(beta1).add_(grad, alpha=1.0 - beta1)
    second_moment = torch.zeros_like(parameter.detach()).mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    bias_correction1 = 1.0 - beta1 ** step
    bias_correction2 = 1.0 - beta2 ** step
    denom = second_moment.sqrt() / (bias_correction2 ** 0.5)
    denom.add_(eps)
    with torch.no_grad():
        parameter.addcdiv_(first_moment, denom, value=-(learning_rate / bias_correction1))
    return first_moment, second_moment


def _explicit_adam_update_parameter_state(
    parameter: torch.nn.Parameter,
    gradient: torch.Tensor,
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    learning_rate: float,
    beta1: float,
    beta2: float,
    eps: float,
    step: int,
) -> None:
    """Explicit Adam update with persistent parameter-local optimizer state."""
    grad = gradient.detach()
    first_moment.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    second_moment.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    bias_correction1 = 1.0 - beta1 ** step
    bias_correction2 = 1.0 - beta2 ** step
    denom = second_moment.sqrt() / (bias_correction2 ** 0.5)
    denom.add_(eps)
    with torch.no_grad():
        parameter.addcdiv_(first_moment, denom, value=-(learning_rate / bias_correction1))


def _max_parameter_delta(left: nn.Module, right: nn.Module) -> float:
    maxima = [float(torch.max(torch.abs(a.detach() - b.detach()))) for a, b in zip(left.parameters(), right.parameters(), strict=True)]
    return max(maxima) if maxima else 0.0


def audit_integrated_local_update_parity(args: argparse.Namespace) -> int:
    """Audit one complete software-anchor update against explicit local machinery."""
    from stable_baselines3 import SAC

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    env = gym.make("Walker2d-v5")
    try:
        def make_model():
            return SAC(
                "MlpPolicy",
                env,
                seed=args.seed,
                device="cpu",
                learning_rate=args.learning_rate,
                learning_starts=args.learning_starts,
                batch_size=args.batch_size,
                buffer_size=args.buffer_size,
                gamma=args.discount,
                tau=args.target_rate,
                target_update_interval=args.target_update_period,
                ent_coef=f"auto_{args.initial_entropy_coefficient}",
                train_freq=1,
                gradient_steps=1,
                verbose=0,
            )

        central = make_model()
        local = make_model()
        local.policy.load_state_dict(central.policy.state_dict())
        if central.log_ent_coef is None or local.log_ent_coef is None:
            raise RuntimeError("integrated parity audit requires automatic entropy")
        with torch.no_grad():
            local.log_ent_coef.copy_(central.log_ent_coef)

        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
        batch_size = int(args.batch_size)
        beta1 = float(args.audit_adam_beta1)
        beta2 = float(args.audit_adam_beta2)
        eps = float(args.audit_adam_eps)
        if batch_size < 1:
            raise SystemExit("--batch-size must be positive")

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(args.seed) + 9_000_001)
        observations = torch.randn(batch_size, obs_dim, generator=generator, dtype=torch.float32)
        actions = torch.randn(batch_size, action_dim, generator=generator, dtype=torch.float32).clamp(-1.0, 1.0)
        rewards = torch.randn(batch_size, 1, generator=generator, dtype=torch.float32)
        next_observations = torch.randn(batch_size, obs_dim, generator=generator, dtype=torch.float32)
        dones = (torch.rand(batch_size, 1, generator=generator, dtype=torch.float32) < 0.125).to(torch.float32)
        entropy_noise = torch.randn(batch_size, action_dim, generator=generator, dtype=torch.float32)
        next_noise = torch.randn(batch_size, action_dim, generator=generator, dtype=torch.float32)
        actor_noise = torch.randn(batch_size * args.policy_samples, action_dim, generator=generator, dtype=torch.float32)

        central_ent_coef = torch.exp(central.log_ent_coef.detach())
        local_ent_coef = torch.exp(local.log_ent_coef.detach())

        # Entropy / precision update: explicit scalar owner update on local side.
        _, _, central_entropy_log_prob = _tanh_gaussian_from_noise(central.actor, observations, entropy_noise)
        central_entropy_loss = -(central.log_ent_coef * (central_entropy_log_prob + central.target_entropy).detach()).mean()
        central.ent_coef_optimizer.zero_grad()
        central_entropy_loss.backward()
        central_entropy_grad = central.log_ent_coef.grad.detach().clone()
        central.ent_coef_optimizer.step()

        _, _, local_entropy_log_prob = _tanh_gaussian_from_noise(local.actor, observations, entropy_noise)
        local_entropy_grad = -((local_entropy_log_prob + local.target_entropy).detach().mean())
        _explicit_adam_update_parameter(
            local.log_ent_coef,
            local_entropy_grad.reshape_as(local.log_ent_coef),
            float(args.learning_rate if args.entropy_learning_rate is None else args.entropy_learning_rate),
            beta1,
            beta2,
            eps,
            1,
        )

        with torch.no_grad():
            _, central_next_actions, central_next_log_prob = _tanh_gaussian_from_noise(central.actor, next_observations, next_noise)
            central_next_q = torch.cat(central.critic_target(next_observations, central_next_actions), dim=1).min(dim=1, keepdim=True).values
            central_next_q -= central_ent_coef * central_next_log_prob.reshape(-1, 1)
            central_target_q = rewards + (1.0 - dones) * args.discount * central_next_q

            _, local_next_actions, local_next_log_prob = _tanh_gaussian_from_noise(local.actor, next_observations, next_noise)
            local_next_q = torch.cat(local.critic_target(next_observations, local_next_actions), dim=1).min(dim=1, keepdim=True).values
            local_next_q -= local_ent_coef * local_next_log_prob.reshape(-1, 1)
            local_target_q = rewards + (1.0 - dones) * args.discount * local_next_q

        # Critic / G update: central autograd+Adam versus local error transport+Adam.
        central_current_q = central.critic(observations, actions)
        central_critic_loss = 0.5 * sum(F.mse_loss(q, central_target_q) for q in central_current_q)
        central.critic.optimizer.zero_grad()
        central_critic_loss.backward()
        central_critic_grads = [parameter.grad.detach().clone() for parameter in central.critic.parameters()]
        central.critic.optimizer.step()

        local_current_q = local.critic(observations, actions)
        critic_input = torch.cat([observations, actions], dim=1)
        local_critic_grads: list[torch.Tensor] = []
        for q_value, q_network in zip(local_current_q, local.critic.q_networks, strict=True):
            if not isinstance(q_network, nn.Sequential):
                raise TypeError("critic q_network is not nn.Sequential")
            output_error = (q_value.detach() - local_target_q) / batch_size
            grads, _ = _local_sequential_mlp_gradients(q_network, critic_input, output_error)
            local_critic_grads.extend(grads)
        for parameter, gradient in zip(local.critic.parameters(), local_critic_grads, strict=True):
            _explicit_adam_update_parameter(parameter, gradient, float(args.learning_rate if args.g_learning_rate is None else args.g_learning_rate), beta1, beta2, eps, 1)

        # Actor / policy update: same variational score-function objective, now using updated G/critic.
        repeated_observations = observations.repeat_interleave(args.policy_samples, dim=0)
        with torch.no_grad():
            central_mean, _central_log_std, central_std = actor_statistics(central.actor, repeated_observations)
            raw_actor_actions = central_mean + central_std * actor_noise
        central_actor_loss = _variational_policy_loss_from_raw_actions(
            central.actor,
            central.critic,
            observations,
            raw_actor_actions,
            central_ent_coef,
            args.policy_samples,
        )
        central.actor.optimizer.zero_grad()
        central_actor_loss.backward()
        central_actor_grads = [parameter.grad.detach().clone() for parameter in central.actor.parameters()]
        central.actor.optimizer.step()

        features = local.actor.extract_features(repeated_observations, local.actor.features_extractor)
        latent = local.actor.latent_pi(features)
        mean = local.actor.mu(latent)
        raw_log_std = local.actor.log_std(latent)
        log_std_min = getattr(local.actor, "LOG_STD_MIN", -20)
        log_std_max = getattr(local.actor, "LOG_STD_MAX", 2)
        log_std = torch.clamp(raw_log_std, log_std_min, log_std_max)
        std = torch.exp(log_std)
        action = torch.tanh(raw_actor_actions.detach())
        log_prob = log_probability(raw_actor_actions.detach(), action, mean, log_std, std)
        with torch.no_grad():
            minimum_q = torch.cat(local.critic(repeated_observations, action), dim=1).min(dim=1, keepdim=True).values
            energy = log_prob.detach() - minimum_q / local_ent_coef
            energy = energy.reshape(-1, args.policy_samples)
            energy -= energy.mean(dim=1, keepdim=True)
            energy = energy.reshape(-1, 1)
        sample_count = int(repeated_observations.shape[0])
        coeff = (local_ent_coef * energy.detach()) / sample_count
        centered = raw_actor_actions.detach() - mean.detach()
        inv_var = torch.exp(-2.0 * log_std.detach())
        mean_error = coeff * centered * inv_var
        log_std_error = coeff * (centered.square() * inv_var - 1.0)
        clamp_mask = ((raw_log_std.detach() >= log_std_min) & (raw_log_std.detach() <= log_std_max)).to(log_std_error.dtype)
        raw_log_std_error = log_std_error * clamp_mask
        mu_weight_grad = mean_error.T @ latent.detach()
        mu_bias_grad = mean_error.sum(dim=0)
        logstd_weight_grad = raw_log_std_error.T @ latent.detach()
        logstd_bias_grad = raw_log_std_error.sum(dim=0)
        latent_error = mean_error @ local.actor.mu.weight.detach() + raw_log_std_error @ local.actor.log_std.weight.detach()
        trunk_grads, _ = _local_sequential_mlp_gradients(local.actor.latent_pi, features.detach(), latent_error)
        local_actor_grads = trunk_grads + [mu_weight_grad, mu_bias_grad, logstd_weight_grad, logstd_bias_grad]
        for parameter, gradient in zip(local.actor.parameters(), local_actor_grads, strict=True):
            _explicit_adam_update_parameter(parameter, gradient, float(args.learning_rate if args.policy_learning_rate is None else args.policy_learning_rate), beta1, beta2, eps, 1)

        local_slow_copy_update(central.critic, central.critic_target, central.tau)
        local_stat_copy_update(central.batch_norm_stats, central.batch_norm_stats_target)
        local_slow_copy_update(local.critic, local.critic_target, local.tau)
        local_stat_copy_update(local.batch_norm_stats, local.batch_norm_stats_target)

        def max_grad_delta(left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]) -> float:
            return max(float(torch.max(torch.abs(a.detach() - b.detach()))) for a, b in zip(left, right, strict=True))

        deltas = {
            "entropy_gradient": float(torch.max(torch.abs(central_entropy_grad.reshape_as(local_entropy_grad) - local_entropy_grad))),
            "target_q": float(torch.max(torch.abs(central_target_q - local_target_q))),
            "critic_gradient": max_grad_delta(central_critic_grads, local_critic_grads),
            "actor_gradient": max_grad_delta(central_actor_grads, local_actor_grads),
            "temperature_state": float(torch.max(torch.abs(central.log_ent_coef.detach() - local.log_ent_coef.detach()))),
            "critic_parameters": _max_parameter_delta(central.critic, local.critic),
            "actor_parameters": _max_parameter_delta(central.actor, local.actor),
            "target_critic_parameters": _max_parameter_delta(central.critic_target, local.critic_target),
        }
        tolerance = float(args.tolerance)
        passed = all(delta <= tolerance for delta in deltas.values())
        result = {
            "format": "integrated_local_update_parity_audit_v1",
            "claim_boundary": (
                "Software-only one-update audit for the current Walker anchor. It compares "
                "central autograd/PyTorch-Adam update semantics against explicit local "
                "entropy state, local critic/G error gradients, local variational-policy "
                "score gradients, explicit per-parameter Adam arithmetic, and local target "
                "slow copy on one synthetic batch-16 update. This does not prove replay "
                "sample selection, neutral behavioral acquisition with localized mechanisms, "
                "RTL, or GDS."
            ),
            "software_anchor": "warmup_ablation_variational_batch16_learningstarts16_seed7_500k",
            "batch_size": batch_size,
            "policy_samples": int(args.policy_samples),
            "observation_dim": obs_dim,
            "action_dim": action_dim,
            "optimizer": "explicit local Adam, one step from zero optimizer state",
            "target_update_equation": "w_slow=(1-tau)*w_slow+tau*w_fast",
            "max_abs_delta": deltas,
            "tolerance": tolerance,
            "passed": bool(passed),
            "hardware_claim": False,
        }
    finally:
        env.close()
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1



def audit_integrated_local_trajectory_parity(args: argparse.Namespace) -> int:
    """Audit multi-update software-anchor trajectory against explicit local machinery."""
    from stable_baselines3 import SAC

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    env = gym.make("Walker2d-v5")
    try:
        def make_model():
            return SAC(
                "MlpPolicy",
                env,
                seed=args.seed,
                device="cpu",
                learning_rate=args.learning_rate,
                learning_starts=args.learning_starts,
                batch_size=args.batch_size,
                buffer_size=args.buffer_size,
                gamma=args.discount,
                tau=args.target_rate,
                target_update_interval=args.target_update_period,
                ent_coef=f"auto_{args.initial_entropy_coefficient}",
                train_freq=1,
                gradient_steps=1,
                verbose=0,
            )

        central = make_model()
        local = make_model()
        local.policy.load_state_dict(central.policy.state_dict())
        if central.log_ent_coef is None or local.log_ent_coef is None:
            raise RuntimeError("trajectory parity audit requires automatic entropy")
        with torch.no_grad():
            local.log_ent_coef.copy_(central.log_ent_coef)

        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
        batch_size = int(args.batch_size)
        steps = int(args.audit_trajectory_steps)
        beta1 = float(args.audit_adam_beta1)
        beta2 = float(args.audit_adam_beta2)
        eps = float(args.audit_adam_eps)
        if batch_size < 1 or steps < 1:
            raise SystemExit("--batch-size and --audit-trajectory-steps must be positive")

        policy_lr = float(args.learning_rate if args.policy_learning_rate is None else args.policy_learning_rate)
        g_lr = float(args.learning_rate if args.g_learning_rate is None else args.g_learning_rate)
        entropy_lr = float(args.learning_rate if args.entropy_learning_rate is None else args.entropy_learning_rate)

        local_entropy_m = torch.zeros_like(local.log_ent_coef.detach())
        local_entropy_v = torch.zeros_like(local.log_ent_coef.detach())
        local_critic_m = [torch.zeros_like(parameter.detach()) for parameter in local.critic.parameters()]
        local_critic_v = [torch.zeros_like(parameter.detach()) for parameter in local.critic.parameters()]
        local_actor_m = [torch.zeros_like(parameter.detach()) for parameter in local.actor.parameters()]
        local_actor_v = [torch.zeros_like(parameter.detach()) for parameter in local.actor.parameters()]

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(args.seed) + 10_000_019)
        worst_step_delta = 0.0
        last_gradient_delta = {"entropy": 0.0, "critic": 0.0, "actor": 0.0}

        def max_grad_delta(left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]) -> float:
            return max(float(torch.max(torch.abs(a.detach() - b.detach()))) for a, b in zip(left, right, strict=True))

        for step in range(1, steps + 1):
            observations = torch.randn(batch_size, obs_dim, generator=generator, dtype=torch.float32)
            actions = torch.randn(batch_size, action_dim, generator=generator, dtype=torch.float32).clamp(-1.0, 1.0)
            rewards = torch.randn(batch_size, 1, generator=generator, dtype=torch.float32)
            next_observations = torch.randn(batch_size, obs_dim, generator=generator, dtype=torch.float32)
            dones = (torch.rand(batch_size, 1, generator=generator, dtype=torch.float32) < 0.125).to(torch.float32)
            entropy_noise = torch.randn(batch_size, action_dim, generator=generator, dtype=torch.float32)
            next_noise = torch.randn(batch_size, action_dim, generator=generator, dtype=torch.float32)
            actor_noise = torch.randn(batch_size * args.policy_samples, action_dim, generator=generator, dtype=torch.float32)

            central_ent_coef = torch.exp(central.log_ent_coef.detach())
            local_ent_coef = torch.exp(local.log_ent_coef.detach())

            _, _, central_entropy_log_prob = _tanh_gaussian_from_noise(central.actor, observations, entropy_noise)
            central_entropy_loss = -(central.log_ent_coef * (central_entropy_log_prob + central.target_entropy).detach()).mean()
            central.ent_coef_optimizer.zero_grad()
            central_entropy_loss.backward()
            central_entropy_grad = central.log_ent_coef.grad.detach().clone()
            central.ent_coef_optimizer.step()

            _, _, local_entropy_log_prob = _tanh_gaussian_from_noise(local.actor, observations, entropy_noise)
            local_entropy_grad = -((local_entropy_log_prob + local.target_entropy).detach().mean()).reshape_as(local.log_ent_coef)
            _explicit_adam_update_parameter_state(
                local.log_ent_coef,
                local_entropy_grad,
                local_entropy_m,
                local_entropy_v,
                entropy_lr,
                beta1,
                beta2,
                eps,
                step,
            )

            with torch.no_grad():
                _, central_next_actions, central_next_log_prob = _tanh_gaussian_from_noise(central.actor, next_observations, next_noise)
                central_next_q = torch.cat(central.critic_target(next_observations, central_next_actions), dim=1).min(dim=1, keepdim=True).values
                central_next_q -= central_ent_coef * central_next_log_prob.reshape(-1, 1)
                central_target_q = rewards + (1.0 - dones) * args.discount * central_next_q

                _, local_next_actions, local_next_log_prob = _tanh_gaussian_from_noise(local.actor, next_observations, next_noise)
                local_next_q = torch.cat(local.critic_target(next_observations, local_next_actions), dim=1).min(dim=1, keepdim=True).values
                local_next_q -= local_ent_coef * local_next_log_prob.reshape(-1, 1)
                local_target_q = rewards + (1.0 - dones) * args.discount * local_next_q

            central_current_q = central.critic(observations, actions)
            central_critic_loss = 0.5 * sum(F.mse_loss(q, central_target_q) for q in central_current_q)
            central.critic.optimizer.zero_grad()
            central_critic_loss.backward()
            central_critic_grads = [parameter.grad.detach().clone() for parameter in central.critic.parameters()]
            central.critic.optimizer.step()

            local_current_q = local.critic(observations, actions)
            critic_input = torch.cat([observations, actions], dim=1)
            local_critic_grads: list[torch.Tensor] = []
            for q_value, q_network in zip(local_current_q, local.critic.q_networks, strict=True):
                if not isinstance(q_network, nn.Sequential):
                    raise TypeError("critic q_network is not nn.Sequential")
                output_error = (q_value.detach() - local_target_q) / batch_size
                grads, _ = _local_sequential_mlp_gradients(q_network, critic_input, output_error)
                local_critic_grads.extend(grads)
            for parameter, gradient, first_moment, second_moment in zip(local.critic.parameters(), local_critic_grads, local_critic_m, local_critic_v, strict=True):
                _explicit_adam_update_parameter_state(parameter, gradient, first_moment, second_moment, g_lr, beta1, beta2, eps, step)

            repeated_observations = observations.repeat_interleave(args.policy_samples, dim=0)
            with torch.no_grad():
                central_mean, _central_log_std, central_std = actor_statistics(central.actor, repeated_observations)
                raw_actor_actions = central_mean + central_std * actor_noise
            central_actor_loss = _variational_policy_loss_from_raw_actions(
                central.actor,
                central.critic,
                observations,
                raw_actor_actions,
                central_ent_coef,
                args.policy_samples,
            )
            central.actor.optimizer.zero_grad()
            central_actor_loss.backward()
            central_actor_grads = [parameter.grad.detach().clone() for parameter in central.actor.parameters()]
            central.actor.optimizer.step()

            features = local.actor.extract_features(repeated_observations, local.actor.features_extractor)
            latent = local.actor.latent_pi(features)
            mean = local.actor.mu(latent)
            raw_log_std = local.actor.log_std(latent)
            log_std_min = getattr(local.actor, "LOG_STD_MIN", -20)
            log_std_max = getattr(local.actor, "LOG_STD_MAX", 2)
            log_std = torch.clamp(raw_log_std, log_std_min, log_std_max)
            std = torch.exp(log_std)
            action = torch.tanh(raw_actor_actions.detach())
            log_prob = log_probability(raw_actor_actions.detach(), action, mean, log_std, std)
            with torch.no_grad():
                minimum_q = torch.cat(local.critic(repeated_observations, action), dim=1).min(dim=1, keepdim=True).values
                energy = log_prob.detach() - minimum_q / local_ent_coef
                energy = energy.reshape(-1, args.policy_samples)
                energy -= energy.mean(dim=1, keepdim=True)
                energy = energy.reshape(-1, 1)
            sample_count = int(repeated_observations.shape[0])
            coeff = (local_ent_coef * energy.detach()) / sample_count
            centered = raw_actor_actions.detach() - mean.detach()
            inv_var = torch.exp(-2.0 * log_std.detach())
            mean_error = coeff * centered * inv_var
            log_std_error = coeff * (centered.square() * inv_var - 1.0)
            clamp_mask = ((raw_log_std.detach() >= log_std_min) & (raw_log_std.detach() <= log_std_max)).to(log_std_error.dtype)
            raw_log_std_error = log_std_error * clamp_mask
            mu_weight_grad = mean_error.T @ latent.detach()
            mu_bias_grad = mean_error.sum(dim=0)
            logstd_weight_grad = raw_log_std_error.T @ latent.detach()
            logstd_bias_grad = raw_log_std_error.sum(dim=0)
            latent_error = mean_error @ local.actor.mu.weight.detach() + raw_log_std_error @ local.actor.log_std.weight.detach()
            trunk_grads, _ = _local_sequential_mlp_gradients(local.actor.latent_pi, features.detach(), latent_error)
            local_actor_grads = trunk_grads + [mu_weight_grad, mu_bias_grad, logstd_weight_grad, logstd_bias_grad]
            for parameter, gradient, first_moment, second_moment in zip(local.actor.parameters(), local_actor_grads, local_actor_m, local_actor_v, strict=True):
                _explicit_adam_update_parameter_state(parameter, gradient, first_moment, second_moment, policy_lr, beta1, beta2, eps, step)

            local_slow_copy_update(central.critic, central.critic_target, central.tau)
            local_stat_copy_update(central.batch_norm_stats, central.batch_norm_stats_target)
            local_slow_copy_update(local.critic, local.critic_target, local.tau)
            local_stat_copy_update(local.batch_norm_stats, local.batch_norm_stats_target)

            last_gradient_delta = {
                "entropy": float(torch.max(torch.abs(central_entropy_grad.reshape_as(local_entropy_grad) - local_entropy_grad))),
                "critic": max_grad_delta(central_critic_grads, local_critic_grads),
                "actor": max_grad_delta(central_actor_grads, local_actor_grads),
            }
            step_delta = max(
                float(torch.max(torch.abs(central_target_q - local_target_q))),
                _max_parameter_delta(central.critic, local.critic),
                _max_parameter_delta(central.actor, local.actor),
                _max_parameter_delta(central.critic_target, local.critic_target),
                float(torch.max(torch.abs(central.log_ent_coef.detach() - local.log_ent_coef.detach()))),
            )
            worst_step_delta = max(worst_step_delta, step_delta)

        deltas = {
            "last_entropy_gradient": last_gradient_delta["entropy"],
            "last_critic_gradient": last_gradient_delta["critic"],
            "last_actor_gradient": last_gradient_delta["actor"],
            "temperature_state": float(torch.max(torch.abs(central.log_ent_coef.detach() - local.log_ent_coef.detach()))),
            "critic_parameters": _max_parameter_delta(central.critic, local.critic),
            "actor_parameters": _max_parameter_delta(central.actor, local.actor),
            "target_critic_parameters": _max_parameter_delta(central.critic_target, local.critic_target),
            "worst_step_state_delta": worst_step_delta,
        }
        tolerance = float(args.tolerance)
        passed = all(delta <= tolerance for delta in deltas.values())
        result = {
            "format": "integrated_local_trajectory_parity_audit_v1",
            "claim_boundary": (
                "Software-only multi-update audit for the current Walker anchor. It compares "
                "central autograd/PyTorch-Adam update semantics against explicit local entropy "
                "state, local critic/G error gradients, local variational-policy score gradients, "
                "persistent per-parameter Adam state, and local target slow copy over a synthetic "
                "batch-16 update trajectory. This does not prove replay sample selection, neutral "
                "behavioral acquisition with localized mechanisms, RTL, or GDS."
            ),
            "software_anchor": "warmup_ablation_variational_batch16_learningstarts16_seed7_500k",
            "trajectory_steps": steps,
            "batch_size": batch_size,
            "policy_samples": int(args.policy_samples),
            "observation_dim": obs_dim,
            "action_dim": action_dim,
            "optimizer": "explicit local Adam with persistent local moments",
            "target_update_equation": "w_slow=(1-tau)*w_slow+tau*w_fast",
            "max_abs_delta": deltas,
            "tolerance": tolerance,
            "passed": bool(passed),
            "hardware_claim": False,
        }
    finally:
        env.close()
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_local_temperature(args: argparse.Namespace) -> int:
    """Audit automatic entropy/temperature as explicit scalar precision state."""
    steps = int(args.audit_temperature_steps)
    batch_size = int(args.batch_size)
    if steps < 1:
        raise SystemExit("--audit-temperature-steps must be positive")
    if batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    initial_alpha = float(args.initial_entropy_coefficient)
    if initial_alpha <= 0.0:
        raise SystemExit("--initial-entropy-coefficient must be positive")
    lr = float(args.entropy_learning_rate if args.entropy_learning_rate is not None else args.learning_rate)
    beta1 = float(args.audit_adam_beta1)
    beta2 = float(args.audit_adam_beta2)
    eps = float(args.audit_adam_eps)
    target_entropy = -float(args.audit_action_dim)
    if lr <= 0.0 or eps <= 0.0:
        raise SystemExit("temperature lr and eps must be positive")

    torch_log_alpha = torch.nn.Parameter(torch.tensor(np.log(initial_alpha), dtype=torch.float32))
    optimizer = torch.optim.Adam(
        [torch_log_alpha],
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )

    local_log_alpha = torch_log_alpha.detach().clone()
    local_m = torch.zeros_like(local_log_alpha)
    local_v = torch.zeros_like(local_log_alpha)
    last_entropy_error = torch.tensor(0.0, dtype=torch.float32)

    for step in range(1, steps + 1):
        positions = torch.arange(batch_size, dtype=torch.float32)
        log_prob = -(0.5 + 0.03 * positions + 0.01 * step + 0.02 * torch.sin(positions + step))
        entropy_error = (log_prob + target_entropy).mean().detach()
        last_entropy_error = entropy_error.clone()

        optimizer.zero_grad()
        loss = -(torch_log_alpha * entropy_error)
        loss.backward()
        optimizer.step()

        grad = -entropy_error
        local_m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        local_v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        bias_correction1 = 1.0 - beta1 ** step
        bias_correction2 = 1.0 - beta2 ** step
        denom = local_v.sqrt() / (bias_correction2 ** 0.5)
        denom.add_(eps)
        local_log_alpha.addcdiv_(local_m, denom, value=-(lr / bias_correction1))

    state = optimizer.state[torch_log_alpha]
    torch_m = state["exp_avg"].detach()
    torch_v = state["exp_avg_sq"].detach()
    torch_alpha = torch.exp(torch_log_alpha.detach())
    local_alpha = torch.exp(local_log_alpha.detach())

    def scalar_abs_delta(left: torch.Tensor, right: torch.Tensor) -> float:
        return float(torch.abs(left - right))

    deltas = {
        "log_temperature": scalar_abs_delta(torch_log_alpha.detach(), local_log_alpha),
        "temperature": scalar_abs_delta(torch_alpha, local_alpha),
        "first_moment": scalar_abs_delta(torch_m, local_m),
        "second_moment": scalar_abs_delta(torch_v, local_v),
    }
    tolerance = float(args.tolerance)
    passed = all(delta <= tolerance for delta in deltas.values())
    result = {
        "format": "local_temperature_precision_audit_v1",
        "claim_boundary": (
            "Audits automatic entropy/temperature arithmetic only: the software "
            "entropy coefficient update is represented as explicitly owned scalar "
            "precision state (log_alpha, alpha) plus local Adam state and update "
            "arithmetic. This does not prove policy/G gradients, replay locality, "
            "behavioral learning, RTL, or GDS."
        ),
        "owner": "precision_temperature_unit",
        "state_owned": ["log_alpha", "alpha=exp(log_alpha)", "first_moment", "second_moment"],
        "shared_non_experience_state": ["step"],
        "steps": steps,
        "batch_size": batch_size,
        "action_dim_for_target_entropy": int(args.audit_action_dim),
        "target_entropy": target_entropy,
        "initial_entropy_coefficient": initial_alpha,
        "learning_rate": lr,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "last_entropy_error": float(last_entropy_error),
        "final_temperature": float(torch_alpha),
        "max_abs_delta": deltas,
        "tolerance": tolerance,
        "passed": bool(passed),
        "hardware_claim": False,
    }
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def audit_local_adam(args: argparse.Namespace) -> int:
    """Audit PyTorch Adam against explicit per-synapse Adam state."""
    steps = int(args.audit_adam_steps)
    size = int(args.audit_adam_size)
    if steps < 1:
        raise SystemExit("--audit-adam-steps must be positive")
    if size < 1:
        raise SystemExit("--audit-adam-size must be positive")
    lr = float(args.learning_rate)
    beta1 = float(args.audit_adam_beta1)
    beta2 = float(args.audit_adam_beta2)
    eps = float(args.audit_adam_eps)
    if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
        raise SystemExit("Adam betas must be in [0, 1)")
    if lr <= 0.0 or eps <= 0.0:
        raise SystemExit("Adam lr and eps must be positive")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))
    initial = torch.linspace(-0.5, 0.5, size, dtype=torch.float32)
    torch_param = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam(
        [torch_param],
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )

    local_weight = initial.clone()
    local_m = torch.zeros_like(local_weight)
    local_v = torch.zeros_like(local_weight)
    last_grad = torch.zeros_like(local_weight)

    for step in range(1, steps + 1):
        # Deterministic nontrivial gradient stream; each element is independent,
        # matching one synapse owning its own gradient and optimizer state.
        noise = torch.randn(size, generator=generator, dtype=torch.float32) * 0.001
        index = torch.arange(size, dtype=torch.float32)
        grad = torch.sin(index * 0.013 + step * 0.17) + 0.1 * torch.cos(index * 0.031 - step * 0.07) + noise
        last_grad = grad.clone()

        optimizer.zero_grad()
        torch_param.grad = grad.clone()
        optimizer.step()

        local_m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        local_v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        bias_correction1 = 1.0 - beta1 ** step
        bias_correction2 = 1.0 - beta2 ** step
        denom = local_v.sqrt() / (bias_correction2 ** 0.5)
        denom.add_(eps)
        local_weight.addcdiv_(local_m, denom, value=-(lr / bias_correction1))

    state = optimizer.state[torch_param]
    torch_m = state["exp_avg"].detach()
    torch_v = state["exp_avg_sq"].detach()

    def max_abs_delta(left: torch.Tensor, right: torch.Tensor) -> float:
        return float(torch.max(torch.abs(left - right))) if left.numel() else 0.0

    deltas = {
        "weight": max_abs_delta(torch_param.detach(), local_weight),
        "first_moment": max_abs_delta(torch_m, local_m),
        "second_moment": max_abs_delta(torch_v, local_v),
    }
    tolerance = float(args.tolerance)
    passed = all(delta <= tolerance for delta in deltas.values())
    result = {
        "format": "per_synapse_adam_equivalence_audit_v1",
        "claim_boundary": (
            "Audits optimizer arithmetic only: PyTorch Adam with no weight decay is "
            "matched by per-synapse state (w, first moment, second moment, step) and "
            "local arithmetic. This does not prove local gradient computation, replay "
            "locality, behavioral learning, RTL, or GDS."
        ),
        "steps": steps,
        "synapse_count": size,
        "learning_rate": lr,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "state_owned_per_synapse": ["weight", "first_moment", "second_moment"],
        "shared_non_experience_state": ["step"],
        "last_gradient_preview": last_grad[: min(8, size)].tolist(),
        "max_abs_delta": deltas,
        "tolerance": tolerance,
        "passed": bool(passed),
        "hardware_claim": False,
    }
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def audit_distributed_field_memory(args: argparse.Namespace) -> int:
    """Audit replay tuple decomposition into per-component field owners."""
    capacity = int(args.audit_memory_size)
    observation_dim = int(args.audit_observation_dim)
    action_dim = int(args.audit_action_dim)
    if capacity < 1:
        raise SystemExit("--audit-memory-size must be positive")
    if observation_dim < 1:
        raise SystemExit("--audit-observation-dim must be positive")
    if action_dim < 1:
        raise SystemExit("--audit-action-dim must be positive")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.batch_size > capacity:
        raise SystemExit("--batch-size must be <= --audit-memory-size for this audit")

    slots = np.arange(capacity, dtype=np.float32).reshape(-1, 1)
    obs_offsets = np.arange(observation_dim, dtype=np.float32).reshape(1, -1) / 100.0
    act_offsets = np.arange(action_dim, dtype=np.float32).reshape(1, -1) / 1000.0
    central_observations = slots + obs_offsets
    central_actions = -slots - act_offsets
    central_rewards = (0.5 * slots + 1.25).astype(np.float32)
    central_next_observations = central_observations + 0.25
    central_dones = ((np.arange(capacity) % 7) == 0).astype(np.float32).reshape(-1, 1)

    observation_owners = [central_observations[:, component].copy() for component in range(observation_dim)]
    action_owners = [central_actions[:, component].copy() for component in range(action_dim)]
    successor_owners = [central_next_observations[:, component].copy() for component in range(observation_dim)]
    reward_owner = central_rewards[:, 0].copy()
    done_owner = central_dones[:, 0].copy()

    phase = int(args.audit_phase) % capacity
    indices = local_candidate_indices(capacity, args.batch_size, phase, args.local_recall_stride)

    recalled_observations = np.stack([owner[indices] for owner in observation_owners], axis=1)
    recalled_actions = np.stack([owner[indices] for owner in action_owners], axis=1)
    recalled_rewards = reward_owner[indices].reshape(-1, 1)
    recalled_next_observations = np.stack([owner[indices] for owner in successor_owners], axis=1)
    recalled_dones = done_owner[indices].reshape(-1, 1)

    expected_observations = central_observations[indices]
    expected_actions = central_actions[indices]
    expected_rewards = central_rewards[indices]
    expected_next_observations = central_next_observations[indices]
    expected_dones = central_dones[indices]

    def max_abs_delta(left: np.ndarray, right: np.ndarray) -> float:
        return float(np.max(np.abs(left - right))) if left.size else 0.0

    deltas = {
        "observations": max_abs_delta(recalled_observations, expected_observations),
        "actions": max_abs_delta(recalled_actions, expected_actions),
        "rewards": max_abs_delta(recalled_rewards, expected_rewards),
        "next_observations": max_abs_delta(recalled_next_observations, expected_next_observations),
        "dones": max_abs_delta(recalled_dones, expected_dones),
    }
    passed = all(delta == 0.0 for delta in deltas.values())
    result = {
        "format": "distributed_field_memory_recall_audit_v1",
        "claim_boundary": (
            "Audits replay storage representation only: a transition batch is decomposed "
            "into per-component owner-local fields, and owners recall their own field at "
            "the same content-free slot indices. This does not solve random replay selection, "
            "behavioral learning with local recall, PC/autograd replacement, RTL, or GDS."
        ),
        "memory_size": capacity,
        "batch_size": int(args.batch_size),
        "observation_dim": observation_dim,
        "action_dim": action_dim,
        "owner_count": int(observation_dim + action_dim + observation_dim + 2),
        "owner_granularity": "one scalar field per logical neuron/component owner",
        "indices": indices.astype(int).tolist(),
        "phase": phase,
        "recall_stride": int(args.local_recall_stride),
        "coordination_signal": "content-free slot index shared across field owners",
        "forbidden_mechanisms_used": [],
        "max_abs_delta": deltas,
        "passed": bool(passed),
        "hardware_claim": False,
    }
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def audit_local_target_copy(args: argparse.Namespace) -> int:
    from stable_baselines3.common.utils import polyak_update

    torch.manual_seed(args.seed)
    source = nn.Sequential(nn.Linear(7, 11), nn.Tanh(), nn.Linear(11, 3))
    target_reference = nn.Sequential(nn.Linear(7, 11), nn.Tanh(), nn.Linear(11, 3))
    target_local = nn.Sequential(nn.Linear(7, 11), nn.Tanh(), nn.Linear(11, 3))
    target_local.load_state_dict(target_reference.state_dict())

    polyak_update(source.parameters(), target_reference.parameters(), args.target_rate)
    local_slow_copy_update(source, target_local, args.target_rate)

    max_error = 0.0
    parameter_count = 0
    for reference, local in zip(target_reference.parameters(), target_local.parameters(), strict=True):
        parameter_count += reference.numel()
        max_error = max(max_error, float((reference - local).abs().max()))
    result = {
        "format": "local_target_copy_audit_v1",
        "claim_boundary": (
            "Audits target-network arithmetic only: a software Polyak target update "
            "is matched by per-parameter/per-synapse slow-copy state and local update "
            "arithmetic. This does not prove replay locality, local gradient computation, "
            "behavioral learning, RTL, or GDS."
        ),
        "equation": "w_slow=(1-tau)*w_slow+tau*w_fast",
        "target_rate": args.target_rate,
        "parameter_count": parameter_count,
        "maximum_abs_error_vs_polyak_update": max_error,
        "tolerance": args.tolerance,
        "passed": bool(max_error <= args.tolerance),
        "hardware_claim": False,
    }
    if args.output:
        output = Path(args.output).with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def fixed_round_shift(value: np.ndarray, shift: int) -> np.ndarray:
    """Signed ties-to-even integer shift used by the Q7.16 RTL."""
    value = np.asarray(value, dtype=np.int64)
    magnitude = np.abs(value)
    quotient = magnitude >> shift
    remainder = magnitude & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    quotient += (
        (remainder > half) | ((remainder == half) & ((quotient & 1) != 0))
    ).astype(np.int64)
    return np.where(value < 0, -quotient, quotient)


@dataclass
class FixedLocalMLP:
    """Bit-true Q7.16 network with Q32 per-synapse update residue."""

    weight_accumulators: list[np.ndarray]
    bias_accumulators: list[np.ndarray]
    frac_bits: int = 16
    total_bits: int = 24
    gradient_bits: int = 32

    @classmethod
    def from_local(
        cls,
        source: LocalMLP,
        *,
        frac_bits: int = 16,
        total_bits: int = 24,
        gradient_bits: int = 32,
    ) -> "FixedLocalMLP":
        scale = 1 << frac_bits
        q_min, q_max = -(1 << (total_bits - 1)), (1 << (total_bits - 1)) - 1
        weights = [
            np.clip(np.rint(value * scale), q_min, q_max).astype(np.int64)
            << 16
            for value in source.weights
        ]
        biases = [
            np.clip(np.rint(value * scale), q_min, q_max).astype(np.int64)
            << 16
            for value in source.biases
        ]
        return cls(weights, biases, frac_bits, total_bits, gradient_bits)

    def visible_weights(self) -> list[np.ndarray]:
        return [self.saturate(fixed_round_shift(value, 16)) for value in self.weight_accumulators]

    def visible_biases(self) -> list[np.ndarray]:
        return [self.saturate(fixed_round_shift(value, 16)) for value in self.bias_accumulators]

    def saturate(self, value: np.ndarray) -> np.ndarray:
        return np.clip(value, -(1 << (self.total_bits - 1)), (1 << (self.total_bits - 1)) - 1).astype(np.int64)

    def quantize(self, value: np.ndarray | float) -> np.ndarray:
        return self.saturate(np.rint(np.asarray(value) * (1 << self.frac_bits)).astype(np.int64))

    def saturate_gradient(self, value: np.ndarray) -> np.ndarray:
        return np.clip(
            value,
            -(1 << (self.gradient_bits - 1)),
            (1 << (self.gradient_bits - 1)) - 1,
        ).astype(np.int64)

    def quantize_gradient(self, value: np.ndarray | float) -> np.ndarray:
        return self.saturate_gradient(
            np.rint(np.asarray(value) * (1 << self.frac_bits)).astype(np.int64)
        )

    def multiply(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return self.saturate(fixed_round_shift(np.asarray(left, dtype=np.int64) * np.asarray(right, dtype=np.int64), self.frac_bits))

    def forward_cache(self, value: np.ndarray, *, final_tanh: bool = False) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        state = self.quantize(value) if not np.issubdtype(np.asarray(value).dtype, np.integer) else self.saturate(value)
        activations = [state]
        preactivations: list[np.ndarray] = []
        weights, biases = self.visible_weights(), self.visible_biases()
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            wide = weight @ state + (bias << self.frac_bits)
            preactivation = self.saturate(fixed_round_shift(wide, self.frac_bits))
            preactivations.append(preactivation)
            state = preactivation
            if index + 1 < len(weights):
                state = np.maximum(state, 0)
            elif final_tanh:
                lut_index = np.minimum(np.abs(state) >> (self.frac_bits - 8), 1024)
                lut = np.rint(np.tanh(np.arange(1025) / 256.0) * (1 << self.frac_bits)).astype(np.int64)
                state = lut[lut_index] * np.where(state < 0, -1, 1)
            activations.append(state)
        return state, activations, preactivations

    def forward_batch(self, values: np.ndarray, *, final_tanh: bool = False) -> np.ndarray:
        """Evaluate independent hardware lanes with identical bit-true math."""
        state = self.quantize(values) if not np.issubdtype(np.asarray(values).dtype, np.integer) else self.saturate(values)
        weights, biases = self.visible_weights(), self.visible_biases()
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            wide = state @ weight.T + (bias[None, :] << self.frac_bits)
            state = self.saturate(fixed_round_shift(wide, self.frac_bits))
            if index + 1 < len(weights):
                state = np.maximum(state, 0)
            elif final_tanh:
                lut_index = np.minimum(np.abs(state) >> (self.frac_bits - 8), 1024)
                lut = np.rint(np.tanh(np.arange(1025) / 256.0) * (1 << self.frac_bits)).astype(np.int64)
                state = lut[lut_index] * np.where(state < 0, -1, 1)
        return state

    def local_gradients(self, output_error: np.ndarray, activations: list[np.ndarray], preactivations: list[np.ndarray], *, final_tanh: bool = False) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        error = self.quantize_gradient(output_error) if not np.issubdtype(np.asarray(output_error).dtype, np.integer) else self.saturate_gradient(output_error)
        weights = self.visible_weights()
        weight_gradients = [np.empty(0, dtype=np.int64)] * len(weights)
        bias_gradients = [np.empty(0, dtype=np.int64)] * len(weights)
        one = 1 << self.frac_bits
        for index in range(len(weights) - 1, -1, -1):
            if index + 1 == len(weights) and final_tanh:
                derivative = one - self.multiply(activations[index + 1], activations[index + 1])
                error = self.saturate_gradient(fixed_round_shift(error * derivative, self.frac_bits))
            elif index + 1 < len(weights):
                error = np.where(preactivations[index] > 0, error, 0)
            products = error[:, None] * activations[index][None, :]
            weight_gradients[index] = self.saturate_gradient(fixed_round_shift(products, self.frac_bits))
            bias_gradients[index] = error.copy()
            error = self.saturate_gradient(fixed_round_shift(weights[index].T @ error, self.frac_bits))
        return weight_gradients, bias_gradients, error

    def apply_gradients(self, weight_gradients: list[np.ndarray], bias_gradients: list[np.ndarray], learning_rate: float, *, modulation: float = 1.0, clip: float = 10.0) -> None:
        rate_q30 = int(np.rint(learning_rate * (1 << 30)))
        modulation_q = int(self.quantize(modulation))
        clip_q = int(self.quantize(clip))

        def modulate_and_clip(gradient: np.ndarray) -> np.ndarray:
            if modulation_q == 0:
                return np.zeros_like(gradient, dtype=np.int64)
            threshold = (clip_q << self.frac_bits) // abs(modulation_q)
            large = np.abs(gradient) > threshold
            result = np.empty_like(gradient, dtype=np.int64)
            safe = ~large
            result[safe] = fixed_round_shift(
                gradient[safe] * modulation_q, self.frac_bits
            )
            result[large] = np.where(
                (gradient[large] < 0) ^ (modulation_q < 0),
                -clip_q,
                clip_q,
            )
            return np.clip(result, -clip_q, clip_q)

        for index in range(len(self.weight_accumulators)):
            weight_modulated = modulate_and_clip(weight_gradients[index])
            bias_modulated = modulate_and_clip(bias_gradients[index])
            weight_delta = fixed_round_shift(weight_modulated * rate_q30, 14)
            bias_delta = fixed_round_shift(bias_modulated * rate_q30, 14)
            self.weight_accumulators[index] -= weight_delta
            self.bias_accumulators[index] -= bias_delta

    def supervised_step(self, value: np.ndarray, target: np.ndarray, learning_rate: float, *, final_tanh: bool = False) -> tuple[np.ndarray, float]:
        output, activations, preactivations = self.forward_cache(value, final_tanh=final_tanh)
        target_q = (
            self.quantize(target)
            if not np.issubdtype(np.asarray(target).dtype, np.integer)
            else self.saturate(target)
        )
        error = self.saturate(output - target_q)
        gradients = self.local_gradients(error, activations, preactivations, final_tanh=final_tanh)
        self.apply_gradients(gradients[0], gradients[1], learning_rate)
        return output, float(np.mean((error / (1 << self.frac_bits)) ** 2))

    def polyak_from(self, source: "FixedLocalMLP", rate: float) -> None:
        rate_q30 = int(np.rint(rate * (1 << 30)))
        for index in range(len(self.weight_accumulators)):
            self.weight_accumulators[index] += fixed_round_shift((source.weight_accumulators[index] - self.weight_accumulators[index]) * rate_q30, 30)
            self.bias_accumulators[index] += fixed_round_shift((source.bias_accumulators[index] - self.bias_accumulators[index]) * rate_q30, 30)

    def clone(self) -> "FixedLocalMLP":
        return FixedLocalMLP(
            [value.copy() for value in self.weight_accumulators],
            [value.copy() for value in self.bias_accumulators],
            self.frac_bits,
            self.total_bits,
            self.gradient_bits,
        )

def _packet_module_state(prefix: str, module: nn.Module, arrays: dict[str, np.ndarray], keys: list[str], device: torch.device) -> None:
    state = module.state_dict()
    loaded = {}
    for key in keys:
        array_key = f"{prefix}__{key.replace('.', '__')}"
        if array_key not in arrays:
            raise KeyError(f"packet missing {array_key}")
        loaded[key] = torch.as_tensor(arrays[array_key], device=device, dtype=state[key].dtype)
    module.load_state_dict(loaded, strict=False)


def _packet_optimizer_has_state(meta: dict[str, object], name: str) -> bool:
    summaries = meta.get("optimizer_summaries_before")
    if not isinstance(summaries, dict):
        return False
    summary = summaries.get(name)
    if not isinstance(summary, dict):
        return False
    return bool(summary.get("state_keys"))


def _packet_load_optimizer_state(
    prefix: str,
    optimizer: torch.optim.Optimizer | None,
    arrays: dict[str, np.ndarray],
    summary: dict[str, object] | None,
    device: torch.device,
) -> None:
    if optimizer is None or summary is None:
        return
    current = optimizer.state_dict()
    current_groups = current.get("param_groups", [])
    summary_groups = summary.get("param_groups", [])
    if len(current_groups) != len(summary_groups):
        raise ValueError(f"optimizer group count mismatch for {prefix}")
    groups = []
    for current_group, summary_group in zip(current_groups, summary_groups, strict=True):
        group = dict(current_group)
        if isinstance(summary_group, dict):
            group.update({key: value for key, value in summary_group.items() if key != "params"})
        groups.append(group)
    state: dict[int, dict[str, object]] = {}
    for raw_key in summary.get("state_keys", []):
        key = int(raw_key)
        item: dict[str, object] = {}
        state_prefix = f"{prefix}__state_{key}__"
        for array_key, value in arrays.items():
            if not array_key.startswith(state_prefix):
                continue
            state_name = array_key[len(state_prefix):]
            tensor = torch.as_tensor(value, device=device)
            item[state_name] = tensor
        state[key] = item
    optimizer.load_state_dict({"state": state, "param_groups": groups})


def verify_forced_packet(args: argparse.Namespace) -> int:
    """Replay one forced Walker update packet and require exact after-state hash."""
    if not args.forced_packet_in:
        raise SystemExit("verify-forced-packet requires --forced-packet-in")
    from stable_baselines3 import SAC

    packet_path = Path(args.forced_packet_in)
    if not packet_path.is_absolute():
        packet_path = Path.cwd() / packet_path
    with np.load(packet_path, allow_pickle=False) as source:
        arrays = {key: np.asarray(source[key]) for key in source.files if key != "meta_json"}
        meta = json.loads(str(source["meta_json"].item()))
    if "cached__entropy_log_prob" not in arrays:
        raise SystemExit("packet is missing cached__entropy_log_prob; regenerate it with the current exporter")
    seed = int(meta["seed"])
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = gym.make("Walker2d-v5")
    try:
        model = SAC(
            "MlpPolicy",
            env,
            seed=seed,
            device=str(device),
            learning_rate=float(meta["optimizer_summaries_before"]["actor"]["param_groups"][0]["lr"]),
            learning_starts=int(meta["learning_starts"]),
            batch_size=int(meta["batch_size"]),
            buffer_size=int(meta["buffer_size"]),
            gamma=float(meta["discount"]),
            tau=float(meta["target_rate"]),
            target_update_interval=args.target_update_period,
            ent_coef=f"auto_{args.initial_entropy_coefficient}",
            train_freq=1,
            gradient_steps=1,
            verbose=0,
        )
        observation_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
        transition_model = TransitionModel(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dim=args.transition_hidden_dim,
        ).to(device)
        transition_optimizer = torch.optim.Adam(
            transition_model.parameters(),
            lr=float(meta["optimizer_summaries_before"]["transition"]["param_groups"][0]["lr"]),
            weight_decay=0.0,
            foreach=False,
            fused=False,
        )

        keys_before = meta["state_keys"]
        _packet_module_state("before__actor", model.actor, arrays, list(keys_before["actor"]), device)
        _packet_module_state("before__critic", model.critic, arrays, list(keys_before["critic"]), device)
        _packet_module_state("before__critic_target", model.critic_target, arrays, list(keys_before["critic_target"]), device)
        _packet_module_state("before__transition", transition_model, arrays, list(keys_before["transition"]), device)
        if model.log_ent_coef is not None and "before__log_ent_coef" in arrays:
            with torch.no_grad():
                model.log_ent_coef.copy_(torch.as_tensor(arrays["before__log_ent_coef"], device=device, dtype=model.log_ent_coef.dtype))
        opt_summaries = meta.get("optimizer_summaries_before", {})
        if not isinstance(opt_summaries, dict):
            opt_summaries = {}
        _packet_load_optimizer_state("before__actor_optimizer", model.actor.optimizer, arrays, opt_summaries.get("actor"), device)
        _packet_load_optimizer_state("before__critic_optimizer", model.critic.optimizer, arrays, opt_summaries.get("critic"), device)
        _packet_load_optimizer_state("before__entropy_optimizer", model.ent_coef_optimizer, arrays, opt_summaries.get("entropy"), device)
        _packet_load_optimizer_state("before__transition_optimizer", transition_optimizer, arrays, opt_summaries.get("transition"), device)
        if "before__transition_error_ema" in arrays:
            model._transition_error_ema = torch.as_tensor(arrays["before__transition_error_ema"], device=device)
        else:
            model._transition_error_ema = None

        torch.random.set_rng_state(torch.as_tensor(arrays["torch_rng_state_before_update"], dtype=torch.uint8).cpu())
        if device.type == "cuda":
            cuda_states = []
            idx = 0
            while f"cuda_rng_state_before_update_{idx}" in arrays:
                cuda_states.append(torch.as_tensor(arrays[f"cuda_rng_state_before_update_{idx}"], dtype=torch.uint8))
                idx += 1
            if cuda_states:
                torch.cuda.set_rng_state_all(cuda_states)

        batch = SimpleNamespace(
            observations=torch.as_tensor(arrays["replay_batch__observations"], device=device),
            actions=torch.as_tensor(arrays["replay_batch__actions"], device=device),
            rewards=torch.as_tensor(arrays["replay_batch__rewards"], device=device),
            next_observations=torch.as_tensor(arrays["replay_batch__next_observations"], device=device),
            dones=torch.as_tensor(arrays["replay_batch__dones"], device=device),
        )
        discounts = torch.as_tensor(arrays["replay_batch__discounts"], device=device) if "replay_batch__discounts" in arrays else float(meta["discount"])
        update_index = int(meta["update_index"])
        ent_coef = torch.exp(model.log_ent_coef.detach()) if model.log_ent_coef is not None else model.ent_coef_tensor
        log_prob = torch.as_tensor(arrays["cached__entropy_log_prob"], device=device, dtype=ent_coef.dtype)
        ent_coef_loss = None
        if model.ent_coef_optimizer is not None and model.log_ent_coef is not None:
            ent_coef_loss = -(model.log_ent_coef * (log_prob + model.target_entropy).detach()).mean()

        predicted_next = transition_model(batch.observations, batch.actions)
        transition_target = batch.next_observations.to(device=predicted_next.device, dtype=predicted_next.dtype)
        transition_squared_error = (predicted_next.detach() - transition_target).pow(2)
        transition_epistemic_bonus = transition_squared_error.mean(dim=1, keepdim=True)
        transition_loss = F.mse_loss(predicted_next, transition_target)
        transition_optimizer.zero_grad()
        transition_loss.backward()
        transition_optimizer.step()
        with torch.no_grad():
            checked_next = transition_model(batch.observations, batch.actions)
            checked_target = batch.next_observations.to(device=checked_next.device, dtype=checked_next.dtype)
            transition_error = F.mse_loss(checked_next, checked_target)
            previous_error = getattr(model, "_transition_error_ema", None)
            if float(meta["transition_precision_ema_rate"]) > 0.0:
                if previous_error is None:
                    transition_error_for_precision = transition_error
                else:
                    transition_error_for_precision = (
                        float(meta["transition_precision_ema_rate"]) * previous_error
                        + (1.0 - float(meta["transition_precision_ema_rate"])) * transition_error
                    )
                model._transition_error_ema = transition_error_for_precision.detach()
            else:
                transition_error_for_precision = transition_error
            transition_precision = torch.exp(
                -transition_error_for_precision / float(meta["transition_precision_scale"])
            ).clamp(0.0, 1.0)
            transition_coupling = torch.where(
                transition_precision >= float(meta["transition_precision_threshold"]),
                float(meta["transition_max_coupling"]) * transition_precision,
                torch.zeros_like(transition_precision),
            ).clamp(0.0, 1.0)

        if ent_coef_loss is not None and model.ent_coef_optimizer is not None:
            model.ent_coef_optimizer.zero_grad()
            ent_coef_loss.backward()
            model.ent_coef_optimizer.step()

        with torch.no_grad():
            next_actions, next_log_prob = model.actor.action_log_prob(batch.next_observations)
            next_q = torch.cat(
                model.critic_target(batch.next_observations, next_actions), dim=1
            ).min(dim=1, keepdim=True).values
            next_q -= ent_coef * next_log_prob.reshape(-1, 1)
            epistemic_gate = transition_coupling
            weighted_epistemic_bonus = float(meta["transition_model_weight"]) * epistemic_gate * transition_epistemic_bonus
            target_q = batch.rewards + weighted_epistemic_bonus + (1.0 - batch.dones) * discounts * next_q

        current_q = model.critic(batch.observations, batch.actions)
        critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
        model.critic.optimizer.zero_grad()
        critic_loss.backward()
        model.critic.optimizer.step()

        actor_loss = variational_policy_loss(
            model.actor,
            model.critic,
            batch.observations,
            ent_coef,
            int(meta["policy_samples"]),
        )
        model.actor.optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer_step_with_kl_bound(
            model.actor,
            model.actor.optimizer,
            batch.observations,
            monitor=False,
            max_kl=0.0,
            bisection_steps=args.policy_kl_bisection_steps,
        )
        local_slow_copy_update(model.critic, model.critic_target, float(meta["target_rate"]))
        local_stat_copy_update(model.batch_norm_stats, model.batch_norm_stats_target)

        actual_arrays: dict[str, np.ndarray] = {}
        _module_state_arrays("after__actor", model.actor, actual_arrays)
        _module_state_arrays("after__critic", model.critic, actual_arrays)
        _module_state_arrays("after__critic_target", model.critic_target, actual_arrays)
        _module_state_arrays("after__transition", transition_model, actual_arrays)
        _optimizer_state_arrays("after__actor_optimizer", model.actor.optimizer, actual_arrays)
        _optimizer_state_arrays("after__critic_optimizer", model.critic.optimizer, actual_arrays)
        _optimizer_state_arrays("after__entropy_optimizer", model.ent_coef_optimizer, actual_arrays)
        _optimizer_state_arrays("after__transition_optimizer", transition_optimizer, actual_arrays)
        if model.log_ent_coef is not None:
            actual_arrays["after__log_ent_coef"] = _np_from_tensor(model.log_ent_coef)
        previous_ema = getattr(model, "_transition_error_ema", None)
        if isinstance(previous_ema, torch.Tensor):
            actual_arrays["after__transition_error_ema"] = _np_from_tensor(previous_ema)
        actual_hash = _state_hash(actual_arrays, "after__")
        expected_hash = str(meta.get("after_hash"))
        mismatches = []
        max_abs_delta = 0.0
        for key in sorted(k for k in arrays if k.startswith("after__")):
            if key not in actual_arrays:
                mismatches.append({"key": key, "reason": "missing_actual"})
                continue
            expected = np.asarray(arrays[key])
            actual = np.asarray(actual_arrays[key])
            if expected.shape != actual.shape or expected.dtype != actual.dtype or not np.array_equal(expected, actual):
                delta = float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64)))) if expected.shape == actual.shape and expected.size else float("inf")
                max_abs_delta = max(max_abs_delta, delta)
                mismatches.append({"key": key, "reason": "value_delta", "max_abs_delta": delta})
        report = {
            "format": "forced_packet_replay_verification_v1",
            "packet": str(packet_path),
            "device": str(device),
            "expected_after_hash": expected_hash,
            "actual_after_hash": actual_hash,
            "passed": actual_hash == expected_hash and not mismatches,
            "mismatch_count": len(mismatches),
            "max_abs_delta": max_abs_delta,
            "first_mismatches": mismatches[:10],
            "claim_boundary": "Exact replay of one exported Walker learner update packet using the same software equations; not RTL/GDS yet.",
        }
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["passed"] else 1
    finally:
        env.close()


def _packet_array_summary(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: np.asarray(source[key]) for key in source.files if key != "meta_json"}
        meta = json.loads(str(source["meta_json"].item()))
    groups: dict[str, dict[str, object]] = {}
    total_bytes = 0
    for key, value in arrays.items():
        total_bytes += int(value.nbytes)
        group = key.split("__", 1)[0]
        entry = groups.setdefault(group, {"arrays": 0, "bytes": 0, "examples": []})
        entry["arrays"] = int(entry["arrays"]) + 1
        entry["bytes"] = int(entry["bytes"]) + int(value.nbytes)
        examples = entry["examples"]
        if isinstance(examples, list) and len(examples) < 8:
            examples.append({"name": key, "shape": list(value.shape), "dtype": str(value.dtype), "bytes": int(value.nbytes)})
    return {
        "path": str(path),
        "update_index": int(meta["update_index"]),
        "before_hash": meta.get("before_hash"),
        "after_hash": meta.get("after_hash"),
        "packet_complete": bool(meta.get("packet_complete")),
        "batch_size": int(meta["batch_size"]),
        "policy_samples": int(meta["policy_samples"]),
        "transition_coupling_form": meta.get("transition_coupling_form"),
        "array_count": len(arrays),
        "total_bytes": total_bytes,
        "groups": groups,
        "state_keys": meta.get("state_keys"),
        "state_keys_after": meta.get("state_keys_after"),
    }


def emit_forced_packet_manifest(args: argparse.Namespace) -> int:
    packet_paths = sorted(Path.cwd().glob(args.forced_packet_glob))
    if not packet_paths:
        raise SystemExit(f"no forced packets matched {args.forced_packet_glob!r}")
    packets = [_packet_array_summary(path) for path in packet_paths]
    update_indices = [int(packet["update_index"]) for packet in packets]
    contiguous = update_indices == list(range(update_indices[0], update_indices[0] + len(update_indices)))
    total_bytes = sum(int(packet["total_bytes"]) for packet in packets)
    manifest = {
        "format": "forced_packet_stream_hardware_manifest_v1",
        "claim_boundary": (
            "Hardware target manifest for exact Walker learner packet replay. "
            "This is a memory/transition contract for RTL/GDS; it is not itself RTL/GDS signoff."
        ),
        "guardrail_anchor": "exact accepted Walker learner, batch64, replay, Adam, target copies, auto entropy, transition precision-epistemic",
        "packet_count": len(packets),
        "updates": update_indices,
        "contiguous_updates": contiguous,
        "total_packet_bytes": total_bytes,
        "required_hardware_observation_boundary": [
            "load before__ arrays into owned memories/register files",
            "stream replay_batch__ arrays in recorded order",
            "execute transition, entropy, G/critic, policy, Adam, target-copy phases in recorded order",
            "produce after__ arrays and after_hash exactly",
        ],
        "forbidden_shortcuts": [
            "hard-code after_hash without computing state transition",
            "change batch size or replay batch",
            "drop Adam/entropy/target/transition state",
            "replace dense roles with local-thinned roles",
            "claim GDS success without packet parity",
        ],
        "packets": packets,
    }
    out = Path(args.forced_manifest_out)
    if not out.is_absolute():
        out = Path.cwd() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "manifest": str(out),
        "packet_count": len(packets),
        "contiguous_updates": contiguous,
        "total_packet_bytes": total_bytes,
    }, indent=2), flush=True)
    return 0 if contiguous else 1


def _forced_owner_for_array(name: str) -> str:
    if name.startswith("replay_batch__"):
        return "replay_sram"
    if "actor" in name:
        return "policy_network_tiles"
    if "critic_target" in name:
        return "g_target_slow_copy_tiles"
    if "critic" in name:
        return "g_expected_free_energy_tiles"
    if "transition" in name:
        return "transition_world_model_tiles"
    if "entropy" in name or "log_ent_coef" in name or "ent_coef" in name:
        return "precision_temperature_unit"
    if "rng_state" in name or name.startswith("cached__"):
        return "stochastic_stream_unit"
    if name.startswith("before__") or name.startswith("after__"):
        return "role_tile_state"
    return "packet_control_state"


def _forced_lifecycle_for_array(name: str) -> str:
    if name.startswith("before__"):
        return "initial_state_load"
    if name.startswith("after__"):
        return "required_output_compare"
    if name.startswith("replay_batch__"):
        return "replay_stream_input"
    if name.startswith("cached__") or "rng_state_before" in name:
        return "stochastic_input"
    if "rng_state_after" in name:
        return "required_stochastic_state_compare"
    return "packet_metadata_state"


def emit_forced_memory_map(args: argparse.Namespace) -> int:
    packet_paths = sorted(Path.cwd().glob(args.forced_packet_glob))
    if not packet_paths:
        raise SystemExit(f"no forced packets matched {args.forced_packet_glob!r}")
    memory_entries: list[dict[str, object]] = []
    owner_totals: dict[str, dict[str, int]] = {}
    update_hash_chain: list[dict[str, object]] = []
    for packet_index, path in enumerate(packet_paths):
        with np.load(path, allow_pickle=False) as source:
            meta = json.loads(str(source["meta_json"].item()))
            update_hash_chain.append({
                "packet_index": packet_index,
                "update_index": int(meta["update_index"]),
                "before_hash": meta.get("before_hash"),
                "after_hash": meta.get("after_hash"),
            })
            for name in sorted(k for k in source.files if k != "meta_json"):
                array = np.asarray(source[name])
                owner = _forced_owner_for_array(name)
                lifecycle = _forced_lifecycle_for_array(name)
                entry = {
                    "packet_index": packet_index,
                    "update_index": int(meta["update_index"]),
                    "name": name,
                    "owner": owner,
                    "lifecycle": lifecycle,
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "bytes": int(array.nbytes),
                    "elements": int(array.size),
                }
                memory_entries.append(entry)
                totals = owner_totals.setdefault(owner, {"arrays": 0, "bytes": 0, "elements": 0})
                totals["arrays"] += 1
                totals["bytes"] += int(array.nbytes)
                totals["elements"] += int(array.size)
    manifest = {
        "format": "forced_packet_exact_memory_map_v1",
        "claim_boundary": (
            "Exact ownership/memory map for verified Walker packet replay. "
            "This maps packet state to physical owners; it does not claim RTL/GDS parity until a hardware implementation produces the required after hashes."
        ),
        "guardrail_alignment": {
            "same_frozen_learner": True,
            "same_replay_contents": True,
            "same_batch64": True,
            "same_adam_entropy_target_transition_state": True,
            "dense_roles_not_thinned": True,
            "host_runtime_update_allowed": False,
        },
        "packet_glob": args.forced_packet_glob,
        "packet_count": len(packet_paths),
        "update_hash_chain": update_hash_chain,
        "owner_totals": owner_totals,
        "memory_entries": memory_entries,
        "next_required_artifact": "RTL packet executor with memories/register files matching this map and exact after_hash compare",
    }
    out = Path(args.forced_memory_map_out)
    if not out.is_absolute():
        out = Path.cwd() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "memory_map": str(out),
        "packet_count": len(packet_paths),
        "entries": len(memory_entries),
        "owner_totals": owner_totals,
    }, indent=2), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="policy-ablation",
        choices=("policy-ablation", "train", "verify-forced-packet", "emit-forced-packet-manifest", "emit-forced-memory-map", "audit-local-schedule", "audit-local-target-copy", "audit-distributed-field-memory", "audit-local-adam", "audit-local-temperature", "audit-local-pc-gradient", "audit-local-pc-mlp-gradient", "audit-local-integration-manifest", "audit-integrated-local-update-parity", "audit-integrated-local-trajectory-parity", "audit-walker-anchor-role-inventory", "audit-walker-critic-local-gradient", "audit-walker-policy-local-gradient"),
        help="Run the slim Millidge-Julia-like Walker learner.",
    )
    parser.add_argument("--policy-objective", choices=("sac", "variational"), default="variational")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument(
        "--memory-mode",
        choices=("central", "local-schedule"),
        default="central",
        help="central uses SB3 replay; local-schedule uses bounded field memory and fixed recall.",
    )
    parser.add_argument("--local-recall-stride", type=int, default=1)
    parser.add_argument("--local-schedule", choices=("permutation", "cyclic", "pseudorandom"), default="permutation")
    parser.add_argument("--local-permutation-seed", type=int, default=104729)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--policy-learning-rate", type=float)
    parser.add_argument("--g-learning-rate", type=float)
    parser.add_argument("--entropy-learning-rate", type=float)
    parser.add_argument("--entropy-mode", choices=("auto", "fixed"), default="auto")
    parser.add_argument("--initial-entropy-coefficient", type=float, default=1.0)
    parser.add_argument("--fixed-entropy-coefficient", type=float, default=0.2)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--target-rate", type=float, default=0.005)
    parser.add_argument("--entropy-update-period", type=int, default=1)
    parser.add_argument("--g-update-period", type=int, default=1)
    parser.add_argument("--policy-update-period", type=int, default=1)
    parser.add_argument("--target-update-period", type=int, default=1)
    parser.add_argument("--transition-aux-mode", choices=("off", "model-target"), default="off")
    parser.add_argument("--transition-learning-rate", type=float)
    parser.add_argument("--transition-hidden-dim", type=int, default=256)
    parser.add_argument("--transition-model-weight", type=float, default=0.05)
    parser.add_argument(
        "--transition-coupling-form",
        choices=(
            "additive",
            "blend",
            "epistemic-bonus",
            "epistemic-mean",
            "precision-epistemic",
        ),
        default="additive",
    )
    parser.add_argument("--transition-max-coupling", type=float, default=1.0)
    parser.add_argument("--transition-precision-scale", type=float, default=1.0)
    parser.add_argument("--transition-precision-ema-rate", type=float, default=0.0)
    parser.add_argument("--transition-precision-threshold", type=float, default=0.0)
    parser.add_argument("--encoder-decoder-mode", choices=("off", "autoencoder"), default="off")
    parser.add_argument("--encoder-decoder-learning-rate", type=float)
    parser.add_argument("--encoder-decoder-latent-dim", type=int, default=17)
    parser.add_argument("--encoder-decoder-hidden-dim", type=int, default=128)
    parser.add_argument("--policy-samples", type=int, default=64)
    parser.add_argument("--monitor-policy-kl", action="store_true")
    parser.add_argument("--diagnose-instability", action="store_true")
    parser.add_argument("--g-uncertainty-observer", action="store_true")
    parser.add_argument("--g-uncertainty-heads", type=int, default=5)
    parser.add_argument("--g-uncertainty-hidden-dim", type=int, default=128)
    parser.add_argument("--g-uncertainty-learning-rate", type=float, default=3e-4)
    parser.add_argument("--g-uncertainty-bootstrap-fraction", type=float, default=0.5)
    parser.add_argument("--policy-replay-support-radius", type=float, default=0.0)
    parser.add_argument("--policy-max-kl", type=float, default=0.0)
    parser.add_argument("--policy-kl-bisection-steps", type=int, default=12)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--acceptance-threshold", type=float, default=1_500.0)
    parser.add_argument("--log-every", type=int, default=10_000)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--load-model", help="Continue from a saved Walker learner .zip instead of neutral initialization.")
    parser.add_argument("--load-transition-model", help="Load the auxiliary transition model state for continuation.")
    parser.add_argument("--software-perturbation-step", type=int, default=-1, help="Training env step at which to apply persistent Walker physics perturbation; negative disables it.")
    parser.add_argument("--software-perturbation-gravity-scale", type=float, default=1.0, help="Multiplier for MuJoCo gravity after --software-perturbation-step.")
    parser.add_argument("--audit-memory-size", type=int, default=64)
    parser.add_argument("--audit-epochs", type=int, default=4)
    parser.add_argument("--audit-observation-dim", type=int, default=17)
    parser.add_argument("--audit-action-dim", type=int, default=6)
    parser.add_argument("--audit-phase", type=int, default=3)
    parser.add_argument("--audit-adam-steps", type=int, default=64)
    parser.add_argument("--audit-adam-size", type=int, default=257)
    parser.add_argument("--audit-adam-beta1", type=float, default=0.9)
    parser.add_argument("--audit-adam-beta2", type=float, default=0.999)
    parser.add_argument("--audit-adam-eps", type=float, default=1e-8)
    parser.add_argument("--audit-temperature-steps", type=int, default=64)
    parser.add_argument("--audit-trajectory-steps", type=int, default=8)
    parser.add_argument("--audit-pc-input-dim", type=int, default=17)
    parser.add_argument("--audit-pc-output-dim", type=int, default=32)
    parser.add_argument("--audit-pc-hidden-dim", type=int, default=32)
    parser.add_argument("--audit-replay-update", help="Write an actual central-vs-local update audit during central training.")
    parser.add_argument("--audit-gradient-accumulator", help="Write a central-batch vs sequential per-sample gradient accumulator audit during central training.")
    parser.add_argument("--forced-packet-out", help="Export one actual forced Walker update packet and stop after that update.")
    parser.add_argument("--forced-packet-in", help="Verify one exported forced Walker update packet by replaying the update.")
    parser.add_argument("--forced-packet-count", type=int, default=1, help="Number of consecutive actual learner update packets to export before stopping.")
    parser.add_argument("--forced-packet-glob", default="runs/forced_packets/stream_seed7_update*.npz", help="Packet files for emit-forced-packet-manifest.")
    parser.add_argument("--forced-manifest-out", default="runs/forced_packets/forced_packet_stream_manifest.json", help="Output manifest for packet-stream hardware target.")
    parser.add_argument("--forced-memory-map-out", default="runs/forced_packets/forced_packet_memory_map.json", help="Output exact hardware memory map for packet stream.")
    parser.add_argument("--audit-update-index", type=int, default=0)
    parser.add_argument("--audit-replay-mode", choices=("fixed", "pseudorandom"), default="fixed")
    parser.add_argument("--audit-local-strides", help="Comma-separated fixed local recall strides to audit.")
    parser.add_argument("--audit-phase-count", type=int, default=1)
    parser.add_argument("--audit-random-seed", type=int, default=104729)
    parser.add_argument("--audit-random-draws", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "verify-forced-packet":
        return verify_forced_packet(args)
    if args.command == "emit-forced-packet-manifest":
        return emit_forced_packet_manifest(args)
    if args.command == "emit-forced-memory-map":
        return emit_forced_memory_map(args)
    if args.command == "audit-local-schedule":
        return audit_local_schedule(args)
    if args.command == "audit-local-target-copy":
        return audit_local_target_copy(args)
    if args.command == "audit-distributed-field-memory":
        return audit_distributed_field_memory(args)
    if args.command == "audit-local-adam":
        return audit_local_adam(args)
    if args.command == "audit-local-temperature":
        return audit_local_temperature(args)
    if args.command == "audit-local-pc-gradient":
        return audit_local_pc_gradient(args)
    if args.command == "audit-local-pc-mlp-gradient":
        return audit_local_pc_mlp_gradient(args)
    if args.command == "audit-local-integration-manifest":
        return audit_local_integration_manifest(args)
    if args.command == "audit-integrated-local-update-parity":
        return audit_integrated_local_update_parity(args)
    if args.command == "audit-integrated-local-trajectory-parity":
        return audit_integrated_local_trajectory_parity(args)
    if args.command == "audit-walker-anchor-role-inventory":
        return audit_walker_anchor_role_inventory(args)
    if args.command == "audit-walker-critic-local-gradient":
        return audit_walker_critic_local_gradient(args)
    if args.command == "audit-walker-policy-local-gradient":
        return audit_walker_policy_local_gradient(args)
    return train_policy_ablation(args)


if __name__ == "__main__":
    raise SystemExit(main())
