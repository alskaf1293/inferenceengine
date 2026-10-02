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

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_OUTPUT = "runs/millidge_m3/policy_objective_ablation_seed7_500k"


def actor_statistics(actor: nn.Module, state: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return mean/log_std/std from the SB3 SAC actor distribution."""
    features = actor.extract_features(state, actor.features_extractor)
    latent = actor.latent_pi(features)
    mean = actor.mu(latent)
    log_std = actor.log_std(latent)
    log_std = torch.clamp(log_std, getattr(actor, "LOG_STD_MIN", -20), getattr(actor, "LOG_STD_MAX", 2))
    std = torch.exp(log_std)
    return mean, log_std, std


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


def evaluate_walker(model, seed: int, episodes: int) -> tuple[list[float], list[int]]:
    """Deterministic Walker2d evaluation used by the result ledger."""
    eval_env = gym.make("Walker2d-v5")
    returns: list[float] = []
    lengths: list[int] = []
    try:
        for episode in range(episodes):
            observation, _ = eval_env.reset(seed=seed + 100_000 + episode)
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

    def _refresh_permutation(self) -> None:
        epoch = self.recall_phase // self.capacity
        if epoch == self.permutation_epoch:
            return
        active = np.arange(self.size, dtype=np.int64)
        if self.schedule == "permutation":
            rng = np.random.default_rng(self.permutation_seed + epoch)
            rng.shuffle(active)
        elif self.schedule == "cyclic":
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

    positive_period(args.entropy_update_period, "--entropy-update-period")
    positive_period(args.g_update_period, "--g-update-period")
    positive_period(args.policy_update_period, "--policy-update-period")
    positive_period(args.target_update_period, "--target-update-period")

    policy_lr = args.learning_rate if args.policy_learning_rate is None else args.policy_learning_rate
    g_lr = args.learning_rate if args.g_learning_rate is None else args.g_learning_rate
    entropy_lr = args.learning_rate if args.entropy_learning_rate is None else args.entropy_learning_rate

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

            ent_coef_losses: list[float] = []
            ent_coefs: list[float] = []
            actor_losses: list[float] = []
            critic_losses: list[float] = []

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
                    ent_coef_loss is not None
                    and self.ent_coef_optimizer is not None
                    and update_index % args.entropy_update_period == 0
                ):
                    self.ent_coef_optimizer.zero_grad()
                    ent_coef_loss.backward()
                    self.ent_coef_optimizer.step()

                with torch.no_grad():
                    next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                    next_q = torch.cat(
                        self.critic_target(replay_data.next_observations, next_actions), dim=1
                    ).min(dim=1, keepdim=True).values
                    next_q -= ent_coef * next_log_prob.reshape(-1, 1)
                    target_q = replay_data.rewards + (1.0 - replay_data.dones) * discounts * next_q

                current_q = self.critic(replay_data.observations, replay_data.actions)
                critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
                critic_losses.append(float(critic_loss.detach()))
                if update_index % args.g_update_period == 0:
                    self.critic.optimizer.zero_grad()
                    critic_loss.backward()
                    self.critic.optimizer.step()

                if args.policy_objective == "sac":
                    sampled_action, sampled_log_prob = self.actor.action_log_prob(replay_data.observations)
                    minimum_q = torch.cat(
                        self.critic(replay_data.observations, sampled_action), dim=1
                    ).min(dim=1, keepdim=True).values
                    actor_loss = (ent_coef * sampled_log_prob.reshape(-1, 1) - minimum_q).mean()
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
                    self.actor.optimizer.step()

                if update_index % args.target_update_period == 0:
                    local_slow_copy_update(self.critic, self.critic_target, self.tau)
                    local_stat_copy_update(self.batch_norm_stats, self.batch_norm_stats_target)

            self._n_updates += gradient_steps
            self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
            self.logger.record("train/ent_coef", np.mean(ent_coefs))
            self.logger.record("train/actor_loss", np.mean(actor_losses))
            self.logger.record("train/critic_loss", np.mean(critic_losses))
            if ent_coef_losses:
                self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))

    class ProgressCallback(BaseCallback):
        def _on_step(self) -> bool:
            if args.log_every and self.num_timesteps % args.log_every == 0:
                print(json.dumps({
                    "step": self.num_timesteps,
                    "updates": self.model._n_updates,
                    "policy_objective": args.policy_objective,
                }), flush=True)
            return True

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = gym.make("Walker2d-v5")
    algorithm = VariationalPolicySAC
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

    initial_returns, initial_lengths = evaluate_walker(model, args.seed, args.eval_episodes)
    started = time.perf_counter()
    local_tail_losses: dict[str, float | None] | None = None
    if args.memory_mode == "central":
        model.learn(total_timesteps=args.timesteps, callback=ProgressCallback(), log_interval=None)
    else:
        device = torch.device(args.device)
        _, local_tail_losses = learn_with_local_schedule(
            model, env, args, device, policy_lr, g_lr, entropy_lr
        )
    elapsed = time.perf_counter() - started
    final_returns, final_lengths = evaluate_walker(model, args.seed, args.eval_episodes)
    env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)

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

    result = {
        "method": "millidge_julia_like_walker_reference",
        "policy_objective": args.policy_objective,
        "changed_from_canonical_sac": changed,
        "neutral_initialization": True,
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
        "target_update_form": "per_parameter_local_slow_copy",
        "target_update_equation": "w_slow=(1-tau)*w_slow+tau*w_fast",
        "optimizer": "adam",
        "autograd_backward": True,
        "policy_samples": args.policy_samples if args.policy_objective == "variational" else None,
        "initial_eval_returns": initial_returns,
        "initial_eval_lengths": initial_lengths,
        "initial_mean_eval_return": float(np.mean(initial_returns)),
        "eval_returns": final_returns,
        "eval_lengths": final_lengths,
        "mean_eval_return": mean_return,
        "acceptance_threshold": args.acceptance_threshold,
        "passed": bool(mean_return >= args.acceptance_threshold),
        "elapsed_seconds": elapsed,
        "tail_losses": local_tail_losses,
        "strict_algorithm1_claim": False,
        "hardware_claim": False,
        "reference_ablation": True,
        "claim_boundary": (
            "Algorithm-1-derived deep active inference reference. Central mode uses "
            "global replay/minibatches; local-schedule mode replaces those with "
            "bounded field-partitioned memory and fixed phase recall. Adam, warmup, "
            "target networks, entropy machinery, and autograd remain. Not pure Algorithm 1."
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
        "equation": "w_slow=(1-tau)*w_slow+tau*w_fast",
        "target_rate": args.target_rate,
        "parameter_count": parameter_count,
        "maximum_abs_error_vs_polyak_update": max_error,
        "passed": bool(max_error <= args.tolerance),
    }
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="policy-ablation",
        choices=("policy-ablation", "train", "audit-local-schedule", "audit-local-target-copy"),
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
    parser.add_argument("--local-schedule", choices=("permutation", "cyclic"), default="permutation")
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
    parser.add_argument("--policy-samples", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--acceptance-threshold", type=float, default=1_500.0)
    parser.add_argument("--log-every", type=int, default=10_000)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--audit-memory-size", type=int, default=64)
    parser.add_argument("--audit-epochs", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "audit-local-schedule":
        return audit_local_schedule(args)
    if args.command == "audit-local-target-copy":
        return audit_local_target_copy(args)
    return train_policy_ablation(args)


if __name__ == "__main__":
    raise SystemExit(main())
