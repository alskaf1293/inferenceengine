"""Walker2d replay-based actor and transition-model ablations."""

from __future__ import annotations

import argparse

import json

import time

from pathlib import Path

from typing import Sequence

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
    if args.eval_every < 0:
        raise SystemExit("--eval-every must be nonnegative")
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
    progress_callback = ProgressCallback()
    model.learn(total_timesteps=args.timesteps, callback=progress_callback, log_interval=None)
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
        "replay": True,
        "minibatches": True,
        "minibatch_source": (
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
            "Millidge-inspired experimental variant using SB3 replay and minibatches."
        ),
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="policy-ablation",
        choices=("policy-ablation", "train"),
        help="Run the slim Millidge-Julia-like Walker learner.",
    )
    parser.add_argument("--policy-objective", choices=("sac", "variational"), default="variational")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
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
    return parser

if __name__ == "__main__":
    raise SystemExit(train_policy_ablation(build_parser().parse_args()))
