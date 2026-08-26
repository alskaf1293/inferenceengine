#!/usr/bin/env python3
"""Paper-shaped Deep Active Inference baseline for small Gym tasks.

This intentionally uses the stabilizers from the Julia implementation:
replay memory, minibatches, and a target value network. Continuous actions are
discretized so the value/G network can output one score per action.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def one_hot_actions(actions: torch.Tensor, action_count: int) -> torch.Tensor:
    return F.one_hot(actions, num_classes=action_count).to(dtype=torch.float32)


@dataclass
class Transition:
    state: np.ndarray
    action_idx: int
    reward: float
    next_state: np.ndarray
    done: bool


@dataclass
class ContinuousTransition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool


class ContinuousActor(nn.Module):
    def __init__(self, in_dim: int, hidden: int, action_low: np.ndarray, action_high: np.ndarray) -> None:
        super().__init__()
        self.net = MLP(in_dim, hidden, int(action_low.shape[0]))
        center = (action_low + action_high) * 0.5
        radius = (action_high - action_low) * 0.5
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("radius", torch.as_tensor(radius, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.center + self.radius * torch.tanh(self.net(x))


class StochasticContinuousActor(nn.Module):
    def __init__(self, in_dim: int, hidden: int, action_low: np.ndarray, action_high: np.ndarray) -> None:
        super().__init__()
        self.mean = MLP(in_dim, hidden, int(action_low.shape[0]))
        self.log_std = nn.Parameter(torch.full((int(action_low.shape[0]),), -0.5))
        center = (action_low + action_high) * 0.5
        radius = (action_high - action_low) * 0.5
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("radius", torch.as_tensor(radius, dtype=torch.float32))

    def sample(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean(x)
        std = torch.exp(self.log_std.clamp(-5.0, 1.0))
        dist = torch.distributions.Normal(mean, std)
        raw = dist.rsample()
        squashed = torch.tanh(raw)
        action = self.center + self.radius * squashed
        correction = torch.log((1.0 - squashed.pow(2)).clamp_min(1e-6))
        log_prob = (dist.log_prob(raw) - correction).sum(dim=1)
        return action, log_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.center + self.radius * torch.tanh(self.mean(x))


class ContinuousG(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = MLP(state_dim + action_dim, hidden, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=1)).squeeze(1)


class RunningNorm:
    def __init__(self, shape: int, eps: float = 1e-4) -> None:
        self.count = eps
        self.mean = np.zeros(shape, dtype=np.float64)
        self.m2 = np.ones(shape, dtype=np.float64) * eps

    def update(self, value: np.ndarray) -> None:
        arr = np.asarray(value, dtype=np.float64)
        self.count += 1.0
        delta = arr - self.mean
        self.mean += delta / self.count
        delta2 = arr - self.mean
        self.m2 += delta * delta2

    def normalize(self, value: np.ndarray) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        var = np.maximum(self.m2 / max(self.count - 1.0, 1.0), 1e-6)
        return np.clip((arr - self.mean) / np.sqrt(var), -5.0, 5.0).astype(np.float32)


def shaped_reward(env_id: str, mode: str, obs: np.ndarray, action: object, reward: float, next_obs: np.ndarray, done: bool) -> float:
    if mode == "env":
        return reward
    if env_id == "MountainCarContinuous-v0":
        pos = float(next_obs[0])
        vel = float(next_obs[1])
        act = abs(float(np.asarray(action, dtype=np.float32).reshape(-1)[0]))
        goal_bonus = 100.0 if done else 0.0
        if mode == "energy":
            return reward + 300.0 * abs(vel) + 40.0 * (pos + 0.5) + 2.0 * act + 500.0 * goal_bonus
        return reward + 100.0 * abs(vel) + 25.0 * (pos + 0.5) + goal_bonus
    if env_id == "Acrobot-v1":
        cos1, sin1, cos2, sin2, vel1, vel2 = [float(v) for v in next_obs]
        theta1 = float(np.arctan2(sin1, cos1))
        theta2 = float(np.arctan2(sin2, cos2))
        tip_height = -np.cos(theta1) - np.cos(theta1 + theta2)
        motion = 0.25 * (abs(vel1) + abs(vel2))
        goal_bonus = 200.0 if done else 0.0
        return reward + 15.0 * float(tip_height) + motion + goal_bonus
    return reward


def encode_obs(obs: np.ndarray, obs_scale: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float32)
    return obs / obs_scale


def obs_scale_for(space: gym.Space) -> np.ndarray:
    if not isinstance(space, gym.spaces.Box):
        raise ValueError("only Box observation spaces are supported")
    high = np.asarray(space.high, dtype=np.float32)
    low = np.asarray(space.low, dtype=np.float32)
    span = np.maximum(np.maximum(np.abs(high), np.abs(low)), 1.0)
    span[~np.isfinite(span)] = 1.0
    return span.astype(np.float32)


def action_table_for(space: gym.Space, actions: int, seed: int) -> tuple[list[object], str]:
    if isinstance(space, gym.spaces.Discrete):
        return list(range(int(space.n))), "discrete"
    if not isinstance(space, gym.spaces.Box):
        raise ValueError("only Discrete and Box action spaces are supported")
    low = np.asarray(space.low, dtype=np.float32).reshape(-1)
    high = np.asarray(space.high, dtype=np.float32).reshape(-1)
    action_dim = int(low.shape[0])
    if action_dim == 1:
        return [np.asarray([value], dtype=np.float32) for value in np.linspace(float(low[0]), float(high[0]), actions)], "scalar_box"

    rng = np.random.default_rng(seed)
    table: list[np.ndarray] = [np.zeros(action_dim, dtype=np.float32)]
    center = (low + high) * 0.5
    radius = (high - low) * 0.5
    for dim in range(action_dim):
        plus = center.copy()
        minus = center.copy()
        plus[dim] = high[dim]
        minus[dim] = low[dim]
        table.extend([plus.astype(np.float32), minus.astype(np.float32)])
        if len(table) >= actions:
            return table[:actions], "vector_box_codebook"
    while len(table) < actions:
        table.append(rng.uniform(low, high).astype(np.float32))
    return table, "vector_box_codebook"


def evaluate(
    env_id: str,
    policy: MLP,
    value: MLP,
    transition_model: MLP,
    reward_model: MLP,
    action_table: list[object],
    obs_scale: np.ndarray,
    *,
    actor: str,
    episodes: int,
    steps: int,
    seed: int,
    gamma: float,
    plan_horizon: int,
    plan_candidates: int,
    device: torch.device,
) -> dict[str, float]:
    returns = []
    policy.eval()
    value.eval()
    transition_model.eval()
    reward_model.eval()
    for episode in range(episodes):
        env = gym.make(env_id)
        obs, _info = env.reset(seed=seed + episode)
        total = 0.0
        for _step in range(steps):
            state = torch.as_tensor(encode_obs(obs, obs_scale)[None, :], device=device)
            with torch.no_grad():
                if actor == "model_value":
                    action_idx = model_value_action(
                        encode_obs(obs, obs_scale),
                        transition_model,
                        reward_model,
                        value,
                        action_count=len(action_table),
                        gamma=gamma,
                        device=device,
                    )
                elif actor == "model_rollout":
                    action_idx = model_rollout_action(
                        encode_obs(obs, obs_scale),
                        transition_model,
                        reward_model,
                        value,
                        action_count=len(action_table),
                        gamma=gamma,
                        horizon=plan_horizon,
                        candidates=plan_candidates,
                        device=device,
                    )
                else:
                    actor_net = value if actor == "value" else policy
                    action_idx = int(torch.argmax(actor_net(state), dim=1).item())
            action = action_table[action_idx]
            obs, reward, terminated, truncated, _info = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        env.close()
        returns.append(total)
    policy.train()
    value.train()
    transition_model.train()
    reward_model.train()
    return {
        "mean_return": float(np.mean(returns)),
        "best_return": float(np.max(returns)),
        "worst_return": float(np.min(returns)),
    }


def sample_batch(memory: deque[Transition], batch_size: int, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = min(batch_size, len(memory))
    if mode == "random":
        batch = random.sample(memory, size)
    elif mode == "recent":
        batch = list(memory)[-size:]
    else:
        raise ValueError(f"unknown sample mode: {mode}")
    states = np.stack([item.state for item in batch]).astype(np.float32)
    actions = np.asarray([item.action_idx for item in batch], dtype=np.int64)
    rewards = np.asarray([item.reward for item in batch], dtype=np.float32)
    next_states = np.stack([item.next_state for item in batch]).astype(np.float32)
    dones = np.asarray([item.done for item in batch], dtype=np.float32)
    return states, actions, rewards, next_states, dones


def sample_continuous_batch(
    memory: deque[ContinuousTransition], batch_size: int, mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = min(batch_size, len(memory))
    if mode == "random":
        batch = random.sample(memory, size)
    elif mode == "recent":
        batch = list(memory)[-size:]
    else:
        raise ValueError(f"unknown sample mode: {mode}")
    states = np.stack([item.state for item in batch]).astype(np.float32)
    actions = np.stack([item.action for item in batch]).astype(np.float32)
    rewards = np.asarray([item.reward for item in batch], dtype=np.float32)
    next_states = np.stack([item.next_state for item in batch]).astype(np.float32)
    dones = np.asarray([item.done for item in batch], dtype=np.float32)
    return states, actions, rewards, next_states, dones


def evaluate_continuous(
    env_id: str,
    actor: ContinuousActor | StochasticContinuousActor,
    obs_scale: np.ndarray,
    *,
    obs_norm: RunningNorm | None,
    episodes: int,
    steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    returns = []
    actor.eval()
    for episode in range(episodes):
        env = gym.make(env_id)
        obs, _info = env.reset(seed=seed + episode)
        total = 0.0
        for _step in range(steps):
            encoded = encode_obs(obs, obs_scale)
            if obs_norm is not None:
                encoded = obs_norm.normalize(encoded)
            state = torch.as_tensor(encoded[None, :], device=device)
            with torch.no_grad():
                action = actor(state).detach().cpu().numpy()[0].astype(np.float32)
            obs, reward, terminated, truncated, _info = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        env.close()
        returns.append(total)
    actor.train()
    return {
        "mean_return": float(np.mean(returns)),
        "best_return": float(np.max(returns)),
        "worst_return": float(np.min(returns)),
    }


def continuous_aif_update(
    memory: deque[ContinuousTransition],
    actor: ContinuousActor,
    target_actor: ContinuousActor,
    g_value: ContinuousG,
    target_g: ContinuousG,
    actor_opt: torch.optim.Optimizer,
    g_opt: torch.optim.Optimizer,
    *,
    batch_size: int,
    sample_mode: str,
    gamma: float,
    reward_scale: float,
    actor_loss_scale: float,
    grad_clip: float,
    freeze_g: bool,
    device: torch.device,
) -> tuple[float, float]:
    states, actions, rewards, next_states, dones = sample_continuous_batch(memory, batch_size, sample_mode)
    s = torch.as_tensor(states, device=device)
    a = torch.as_tensor(actions, device=device)
    r = torch.as_tensor(rewards * reward_scale, device=device)
    ns = torch.as_tensor(next_states, device=device)
    d = torch.as_tensor(dones, device=device)
    with torch.no_grad():
        next_action = target_actor(ns)
        target = r + gamma * target_g(ns, next_action) * (1.0 - d)
    pred = g_value(s, a)
    g_loss = F.smooth_l1_loss(pred, target)
    if not freeze_g:
        g_opt.zero_grad()
        g_loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(g_value.parameters(), grad_clip)
        g_opt.step()

    actor_action = actor(s)
    actor_loss = -actor_loss_scale * g_value(s, actor_action).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(actor.parameters(), grad_clip)
    actor_opt.step()
    return float(g_loss.detach().cpu()), float(actor_loss.detach().cpu())


def stochastic_continuous_aif_update(
    memory: deque[ContinuousTransition],
    actor: StochasticContinuousActor,
    target_actor: StochasticContinuousActor,
    g_value: ContinuousG,
    target_g: ContinuousG,
    baseline: MLP,
    actor_opt: torch.optim.Optimizer,
    g_opt: torch.optim.Optimizer,
    baseline_opt: torch.optim.Optimizer,
    *,
    batch_size: int,
    sample_mode: str,
    gamma: float,
    reward_scale: float,
    entropy_coef: float,
    grad_clip: float,
    freeze_g: bool,
    device: torch.device,
) -> tuple[float, float, float]:
    states, actions, rewards, next_states, dones = sample_continuous_batch(memory, batch_size, sample_mode)
    s = torch.as_tensor(states, device=device)
    a = torch.as_tensor(actions, device=device)
    r = torch.as_tensor(rewards * reward_scale, device=device)
    ns = torch.as_tensor(next_states, device=device)
    d = torch.as_tensor(dones, device=device)

    with torch.no_grad():
        next_action = target_actor(ns)
        target = r + gamma * target_g(ns, next_action) * (1.0 - d)

    pred = g_value(s, a)
    g_loss = F.smooth_l1_loss(pred, target)
    if not freeze_g:
        g_opt.zero_grad()
        g_loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(g_value.parameters(), grad_clip)
        g_opt.step()

    base = baseline(s).squeeze(1)
    baseline_loss = F.smooth_l1_loss(base, target.detach())
    baseline_opt.zero_grad()
    baseline_loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(baseline.parameters(), grad_clip)
    baseline_opt.step()

    sampled_action, log_prob = actor.sample(s)
    q_sampled = g_value(s, sampled_action)
    advantage = q_sampled - baseline(s).squeeze(1).detach()
    actor_loss = -(advantage - entropy_coef * log_prob).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(actor.parameters(), grad_clip)
    actor_opt.step()
    return float(g_loss.detach().cpu()), float(actor_loss.detach().cpu()), float(baseline_loss.detach().cpu())


def continuous_g_diagnostics(
    memory: deque[ContinuousTransition],
    actor: ContinuousActor | StochasticContinuousActor,
    g_value: ContinuousG,
    target_actor: ContinuousActor | StochasticContinuousActor,
    target_g: ContinuousG,
    action_low: np.ndarray,
    action_high: np.ndarray,
    *,
    batch_size: int,
    sample_mode: str,
    gamma: float,
    reward_scale: float,
    candidate_actions: int,
    device: torch.device,
) -> dict[str, float]:
    random_state = random.getstate()
    try:
        states, actions, rewards, next_states, dones = sample_continuous_batch(memory, batch_size, sample_mode)
    finally:
        random.setstate(random_state)

    s = torch.as_tensor(states, device=device)
    a = torch.as_tensor(actions, device=device)
    r = torch.as_tensor(rewards * reward_scale, device=device)
    ns = torch.as_tensor(next_states, device=device)
    d = torch.as_tensor(dones, device=device)
    low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=device)

    with torch.no_grad():
        pred = g_value(s, a)
        target = r + gamma * target_g(ns, target_actor(ns)) * (1.0 - d)
        td_error = target - pred

        actor_action = actor(s)
        actor_score = g_value(s, actor_action)
        sample_count = max(candidate_actions, 2)
        tiled_states = s[:, None, :].expand(-1, sample_count, -1).reshape(-1, s.shape[1])
        random_actions = low + (high - low) * torch.rand(
            (s.shape[0], sample_count, action_low.shape[0]), device=device
        )
        random_scores = g_value(tiled_states, random_actions.reshape(-1, action_low.shape[0])).reshape(s.shape[0], sample_count)
        random_mean = random_scores.mean(dim=1)
        random_max = random_scores.max(dim=1).values
        random_std = random_scores.std(dim=1, unbiased=False)
        actor_margin = actor_score - random_mean
        actor_top_frac = (actor_score >= random_max).to(torch.float32).mean()

    return {
        "diag_g_abs_td_error": float(td_error.abs().mean().detach().cpu()),
        "diag_g_td_std": float(target.std(unbiased=False).detach().cpu()),
        "diag_g_action_std": float(random_std.mean().detach().cpu()),
        "diag_g_actor_margin": float(actor_margin.mean().detach().cpu()),
        "diag_g_actor_top_frac": float(actor_top_frac.detach().cpu()),
    }


def discounted_returns(rewards: list[float], gamma: float, reward_scale: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = float(rewards[idx]) * reward_scale + gamma * running
        out[idx] = running
    return out


def rollout_advantage_update(
    trajectory: list[ContinuousTransition],
    actor: StochasticContinuousActor,
    g_value: ContinuousG,
    baseline: MLP,
    actor_opt: torch.optim.Optimizer,
    g_opt: torch.optim.Optimizer,
    baseline_opt: torch.optim.Optimizer,
    *,
    gamma: float,
    reward_scale: float,
    entropy_coef: float,
    grad_clip: float,
    epochs: int,
    minibatch_size: int,
    device: torch.device,
) -> tuple[float, float, float]:
    if not trajectory:
        return 0.0, 0.0, 0.0
    states = np.stack([item.state for item in trajectory]).astype(np.float32)
    actions = np.stack([item.action for item in trajectory]).astype(np.float32)
    returns = discounted_returns([item.reward for item in trajectory], gamma, reward_scale)
    s_all = torch.as_tensor(states, device=device)
    a_all = torch.as_tensor(actions, device=device)
    ret_all = torch.as_tensor(returns, device=device)
    g_losses: list[float] = []
    actor_losses: list[float] = []
    baseline_losses: list[float] = []
    count = s_all.shape[0]
    batch = min(max(minibatch_size, 1), count)
    for _epoch in range(max(epochs, 1)):
        order = torch.randperm(count, device=device)
        for start in range(0, count, batch):
            idx = order[start : start + batch]
            s = s_all[idx]
            a = a_all[idx]
            ret = ret_all[idx]

            pred = g_value(s, a)
            g_loss = F.smooth_l1_loss(pred, ret)
            g_opt.zero_grad()
            g_loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(g_value.parameters(), grad_clip)
            g_opt.step()

            base = baseline(s).squeeze(1)
            baseline_loss = F.smooth_l1_loss(base, ret)
            baseline_opt.zero_grad()
            baseline_loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(baseline.parameters(), grad_clip)
            baseline_opt.step()

            advantage = (ret - baseline(s).squeeze(1).detach())
            if advantage.numel() > 1:
                advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
            _sampled_action, log_prob = actor.sample(s)
            actor_loss = -(advantage.detach() * log_prob + entropy_coef * log_prob).mean()
            actor_opt.zero_grad()
            actor_loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(actor.parameters(), grad_clip)
            actor_opt.step()

            g_losses.append(float(g_loss.detach().cpu()))
            actor_losses.append(float(actor_loss.detach().cpu()))
            baseline_losses.append(float(baseline_loss.detach().cpu()))
    return float(np.mean(g_losses)), float(np.mean(actor_losses)), float(np.mean(baseline_losses))


def run_ppo_aif(args: argparse.Namespace, device: torch.device) -> int:
    env_probe = gym.make(args.env_id)
    if not isinstance(env_probe.action_space, gym.spaces.Box):
        raise SystemExit("--ppo-aif requires a Box action space")
    obs_scale = obs_scale_for(env_probe.observation_space)
    action_low = np.asarray(env_probe.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env_probe.action_space.high, dtype=np.float32).reshape(-1)
    env_probe.close()

    obs_dim = int(obs_scale.shape[0])
    action_dim = int(action_low.shape[0])
    obs_norm = RunningNorm(obs_dim) if args.normalize_obs else None
    actor = StochasticContinuousActor(obs_dim, args.hidden, action_low, action_high).to(device)
    value = MLP(obs_dim, args.hidden, 1).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_policy)
    value_opt = torch.optim.Adam(value.parameters(), lr=args.lr_value)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    eval_history = []
    with args.out_csv.open("w", newline="", encoding="ascii") as f:
        fieldnames = ["update", "steps", "rollout_return_mean", "policy_loss", "value_loss", "entropy", "eval_mean_return"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        total_steps = 0
        update = 0
        while total_steps < args.total_timesteps:
            states: list[np.ndarray] = []
            actions: list[np.ndarray] = []
            log_probs: list[float] = []
            rewards: list[float] = []
            dones: list[bool] = []
            values: list[float] = []
            rollout_returns: list[float] = []
            env = gym.make(args.env_id)
            obs, _info = env.reset(seed=args.seed + update)
            episode_return = 0.0
            for _step in range(args.rollout_steps):
                encoded = encode_obs(obs, obs_scale)
                if obs_norm is not None:
                    obs_norm.update(encoded)
                    state = obs_norm.normalize(encoded)
                else:
                    state = encoded
                s = torch.as_tensor(state[None, :], device=device)
                with torch.no_grad():
                    action_t, log_prob_t = actor.sample(s)
                    value_t = value(s).squeeze(1)
                action = action_t.detach().cpu().numpy()[0].astype(np.float32)
                next_obs, reward, terminated, truncated, _info = env.step(action)
                done = bool(terminated or truncated)
                train_reward = shaped_reward(args.env_id, args.reward_mode, obs, action, float(reward), next_obs, done)
                states.append(state)
                actions.append(action)
                log_probs.append(float(log_prob_t.detach().cpu().item()))
                rewards.append(float(train_reward) * args.reward_scale)
                dones.append(done)
                values.append(float(value_t.detach().cpu().item()))
                episode_return += float(reward)
                total_steps += 1
                obs = next_obs
                if done:
                    rollout_returns.append(episode_return)
                    episode_return = 0.0
                    obs, _info = env.reset()
                if total_steps >= args.total_timesteps:
                    break
            env.close()

            with torch.no_grad():
                encoded = encode_obs(obs, obs_scale)
                if obs_norm is not None:
                    encoded = obs_norm.normalize(encoded)
                last_value = float(value(torch.as_tensor(encoded[None, :], device=device)).squeeze(1).detach().cpu().item())
            advantages = np.zeros(len(rewards), dtype=np.float32)
            returns = np.zeros(len(rewards), dtype=np.float32)
            last_advantage = 0.0
            for idx in range(len(rewards) - 1, -1, -1):
                next_value = last_value if idx == len(rewards) - 1 else values[idx + 1]
                nonterminal = 0.0 if dones[idx] else 1.0
                delta = rewards[idx] + args.gamma * next_value * nonterminal - values[idx]
                last_advantage = delta + args.gamma * args.gae_lambda * nonterminal * last_advantage
                advantages[idx] = last_advantage
                returns[idx] = advantages[idx] + values[idx]
            if advantages.size > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            s_all = torch.as_tensor(np.stack(states).astype(np.float32), device=device)
            a_all = torch.as_tensor(np.stack(actions).astype(np.float32), device=device)
            old_logp_all = torch.as_tensor(np.asarray(log_probs, dtype=np.float32), device=device)
            adv_all = torch.as_tensor(advantages, device=device)
            ret_all = torch.as_tensor(returns, device=device)
            last_policy_loss = 0.0
            last_value_loss = 0.0
            last_entropy = 0.0
            count = s_all.shape[0]
            for _epoch in range(args.rollout_epochs):
                order = torch.randperm(count, device=device)
                for start in range(0, count, args.batch_size):
                    idx = order[start : start + args.batch_size]
                    s = s_all[idx]
                    a = a_all[idx]
                    old_logp = old_logp_all[idx]
                    adv = adv_all[idx]
                    ret = ret_all[idx]
                    mean_raw = actor.mean(s)
                    std = torch.exp(actor.log_std.clamp(-5.0, 1.0))
                    dist = torch.distributions.Normal(mean_raw, std)
                    squashed = ((a - actor.center) / actor.radius.clamp_min(1e-6)).clamp(-0.999, 0.999)
                    raw = torch.atanh(squashed)
                    correction = torch.log((1.0 - squashed.pow(2)).clamp_min(1e-6))
                    logp = (dist.log_prob(raw) - correction).sum(dim=1)
                    ratio = torch.exp(logp - old_logp)
                    clipped = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * adv
                    policy_loss = -torch.min(ratio * adv, clipped).mean()
                    entropy = dist.entropy().sum(dim=1).mean()
                    value_loss = F.mse_loss(value(s).squeeze(1), ret)
                    loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy
                    actor_opt.zero_grad()
                    value_opt.zero_grad()
                    loss.backward()
                    if args.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(value.parameters()), args.grad_clip)
                    actor_opt.step()
                    value_opt.step()
                    last_policy_loss = float(policy_loss.detach().cpu())
                    last_value_loss = float(value_loss.detach().cpu())
                    last_entropy = float(entropy.detach().cpu())
            eval_mean: float | str = ""
            if update == 0 or total_steps % args.eval_every_steps < args.rollout_steps or total_steps >= args.total_timesteps:
                evaluation = evaluate_continuous(
                    args.env_id,
                    actor,
                    obs_scale,
                    obs_norm=obs_norm,
                    episodes=args.eval_episodes,
                    steps=args.steps,
                    seed=args.seed + 10000 + update,
                    device=device,
                )
                evaluation["update"] = update
                evaluation["steps"] = total_steps
                eval_history.append(evaluation)
                eval_mean = evaluation["mean_return"]
            row = {
                "update": update,
                "steps": total_steps,
                "rollout_return_mean": float(np.mean(rollout_returns)) if rollout_returns else 0.0,
                "policy_loss": last_policy_loss,
                "value_loss": last_value_loss,
                "entropy": last_entropy,
                "eval_mean_return": eval_mean,
            }
            writer.writerow(row)
            f.flush()
            if args.log_every > 0 and (update == 0 or update % args.log_every == 0 or total_steps >= args.total_timesteps):
                eval_text = "" if eval_mean == "" else f" eval={float(eval_mean):.2f}"
                print(
                    f"update={update} steps={total_steps}/{args.total_timesteps}{eval_text} "
                    f"policy_loss={last_policy_loss:.5f} value_loss={last_value_loss:.5f}",
                    flush=True,
                )
            update += 1

    final_eval = eval_history[-1] if eval_history else {}
    summary = {
        "status": "pass" if float(final_eval.get("mean_return", -1e9)) >= args.solved_return else "fail",
        "env_id": args.env_id,
        "method": "ppo_shaped_deep_active_inference_preference_policy_optimization",
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "normalize_obs": args.normalize_obs,
        "total_timesteps": args.total_timesteps,
        "rollout_steps": args.rollout_steps,
        "batch_size": args.batch_size,
        "rollout_epochs": args.rollout_epochs,
        "reward_mode": args.reward_mode,
        "reward_scale": args.reward_scale,
        "solved_return": args.solved_return,
        "final_eval": final_eval,
        "final_g_diagnostics": {
            key: value
            for key, value in row.items()
            if key.startswith("diag_g_") and value != ""
        },
        "eval_history": eval_history,
        "csv": str(args.out_csv),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


def replay_update(
    memory: deque[Transition],
    value: MLP,
    target_value: MLP,
    value_opt: torch.optim.Optimizer,
    *,
    batch_size: int,
    sample_mode: str,
    gamma: float,
    reward_scale: float,
    value_loss: str,
    ranking_loss_weight: float,
    ranking_margin: float,
    grad_clip: float,
    eligibility_lambda: float,
    eligibility_traces: dict[str, torch.Tensor],
    device: torch.device,
) -> float:
    states, actions, rewards, next_states, dones = sample_batch(memory, batch_size, sample_mode)
    s = torch.as_tensor(states, device=device)
    a = torch.as_tensor(actions, device=device)
    r = torch.as_tensor(rewards * reward_scale, device=device)
    ns = torch.as_tensor(next_states, device=device)
    d = torch.as_tensor(dones, device=device)
    q = value(s)
    target = q.detach().clone()
    with torch.no_grad():
        bootstrap = target_value(ns).max(dim=1).values
        td = r + gamma * bootstrap * (1.0 - d)
    if eligibility_lambda > 0.0:
        if q.shape[0] != 1:
            raise ValueError("--eligibility-lambda currently requires --batch-size 1")
        td_error = td[0] - q[0, a[0]]
        value_opt.zero_grad()
        q[0, a[0]].backward()
        lr = float(value_opt.param_groups[0]["lr"])
        with torch.no_grad():
            for name, param in value.named_parameters():
                if param.grad is None:
                    continue
                trace = eligibility_traces.get(name)
                if trace is None:
                    trace = torch.zeros_like(param)
                trace.mul_(gamma * eligibility_lambda).add_(param.grad)
                if grad_clip > 0.0:
                    trace.clamp_(min=-grad_clip, max=grad_clip)
                param.add_(trace, alpha=lr * float(td_error.detach().cpu()))
                eligibility_traces[name] = trace
        value_opt.zero_grad()
        return float((td_error * td_error).detach().cpu())
    target[torch.arange(target.shape[0], device=device), a] = td
    if value_loss == "mse":
        loss = F.mse_loss(q, target)
    elif value_loss == "huber":
        loss = F.smooth_l1_loss(q, target)
    else:
        raise ValueError(f"unknown value loss: {value_loss}")
    if ranking_loss_weight > 0.0:
        action_mask = F.one_hot(a, num_classes=q.shape[1]).bool()
        other_mean = q.masked_fill(action_mask, 0.0).sum(dim=1) / max(q.shape[1] - 1, 1)
        state_mean = q.detach().mean(dim=1)
        direction = torch.where(td >= state_mean, 1.0, -1.0)
        margin_loss = F.softplus(ranking_margin - direction * (q[torch.arange(q.shape[0], device=device), a] - other_mean)).mean()
        loss = loss + ranking_loss_weight * margin_loss
    value_opt.zero_grad()
    loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(value.parameters(), grad_clip)
    value_opt.step()
    return float(loss.detach().cpu())


def soft_update(target: MLP, source: MLP, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.mul_(1.0 - tau).add_(source_param, alpha=tau)


def value_diagnostics(
    memory: deque[Transition],
    value: MLP,
    target_value: MLP,
    *,
    batch_size: int,
    sample_mode: str,
    gamma: float,
    reward_scale: float,
    device: torch.device,
) -> dict[str, float]:
    random_state = random.getstate()
    try:
        states, actions, rewards, next_states, dones = sample_batch(memory, batch_size, sample_mode)
    finally:
        random.setstate(random_state)
    s = torch.as_tensor(states, device=device)
    a = torch.as_tensor(actions, device=device)
    r = torch.as_tensor(rewards * reward_scale, device=device)
    ns = torch.as_tensor(next_states, device=device)
    d = torch.as_tensor(dones, device=device)
    with torch.no_grad():
        q_all = value(s)
        q_taken = q_all[torch.arange(q_all.shape[0], device=device), a]
        bootstrap = target_value(ns).max(dim=1).values
        td = r + gamma * bootstrap * (1.0 - d)
        top2 = torch.topk(q_all, k=min(2, q_all.shape[1]), dim=1).values
        gap = top2[:, 0] - top2[:, 1] if top2.shape[1] > 1 else torch.zeros_like(q_taken)
        td_error = td - q_taken
    return {
        "diag_td_mean": float(td.mean().detach().cpu()),
        "diag_td_std": float(td.std(unbiased=False).detach().cpu()),
        "diag_abs_td_error": float(td_error.abs().mean().detach().cpu()),
        "diag_q_gap": float(gap.mean().detach().cpu()),
        "diag_q_std": float(q_all.std(unbiased=False).detach().cpu()),
    }


def policy_update(
    memory: deque[Transition],
    policy: MLP,
    value: MLP,
    policy_opt: torch.optim.Optimizer,
    *,
    batch_size: int,
    sample_mode: str,
    temperature: float,
    policy_loss: str,
    device: torch.device,
) -> float:
    states, _actions, _rewards, _next_states, _dones = sample_batch(memory, batch_size, sample_mode)
    s = torch.as_tensor(states, device=device)
    logits = policy(s)
    with torch.no_grad():
        target_probs = F.softmax(value(s) / temperature, dim=1)
    if policy_loss == "expectation":
        probs = F.softmax(logits, dim=1)
        loss = -(probs * torch.log(target_probs.clamp_min(1e-8))).sum(dim=1).mean()
    elif policy_loss == "cross_entropy":
        loss = -(target_probs * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    else:
        raise ValueError(f"unknown policy loss: {policy_loss}")
    policy_opt.zero_grad()
    loss.backward()
    policy_opt.step()
    return float(loss.detach().cpu())


def model_update(
    memory: deque[Transition],
    transition_model: MLP,
    reward_model: MLP,
    model_opt: torch.optim.Optimizer,
    *,
    batch_size: int,
    sample_mode: str,
    action_count: int,
    reward_scale: float,
    grad_clip: float,
    device: torch.device,
) -> float:
    states, actions, rewards, next_states, _dones = sample_batch(memory, batch_size, sample_mode)
    s = torch.as_tensor(states, device=device)
    a = torch.as_tensor(actions, device=device)
    r = torch.as_tensor(rewards[:, None] * reward_scale, device=device)
    ns = torch.as_tensor(next_states, device=device)
    sa = torch.cat([s, one_hot_actions(a, action_count)], dim=1)
    pred_next = transition_model(sa)
    pred_reward = reward_model(sa)
    loss = F.smooth_l1_loss(pred_next, ns) + F.smooth_l1_loss(pred_reward, r)
    model_opt.zero_grad()
    loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(list(transition_model.parameters()) + list(reward_model.parameters()), grad_clip)
    model_opt.step()
    return float(loss.detach().cpu())


def current_state_action_contrast_update(
    memory: deque[Transition],
    value: MLP,
    target_value: MLP,
    transition_model: MLP,
    reward_model: MLP,
    value_opt: torch.optim.Optimizer,
    *,
    batch_size: int,
    sample_mode: str,
    action_count: int,
    gamma: float,
    grad_clip: float,
    device: torch.device,
) -> float:
    states, _actions, _rewards, _next_states, _dones = sample_batch(memory, batch_size, sample_mode)
    s = torch.as_tensor(states, device=device)
    if s.shape[0] != 1:
        raise ValueError("current-state action contrast currently requires --batch-size 1")
    repeated_state = s.repeat(action_count, 1)
    actions = torch.arange(action_count, device=device)
    sa = torch.cat([repeated_state, one_hot_actions(actions, action_count)], dim=1)
    with torch.no_grad():
        pred_next = transition_model(sa)
        pred_reward = reward_model(sa).squeeze(1)
        target = pred_reward + gamma * target_value(pred_next).max(dim=1).values
    q = value(s)[0]
    loss = F.smooth_l1_loss(q, target)
    value_opt.zero_grad()
    loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(value.parameters(), grad_clip)
    value_opt.step()
    return float(loss.detach().cpu())


def run_continuous_aif(args: argparse.Namespace, device: torch.device) -> int:
    env_probe = gym.make(args.env_id)
    if not isinstance(env_probe.action_space, gym.spaces.Box):
        raise SystemExit("--continuous-aif requires a Box action space")
    obs_scale = obs_scale_for(env_probe.observation_space)
    action_low = np.asarray(env_probe.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env_probe.action_space.high, dtype=np.float32).reshape(-1)
    env_probe.close()

    obs_dim = int(obs_scale.shape[0])
    action_dim = int(action_low.shape[0])
    obs_norm = RunningNorm(obs_dim) if args.normalize_obs else None
    actor_cls = StochasticContinuousActor if args.stochastic_aif else ContinuousActor
    actor = actor_cls(obs_dim, args.hidden, action_low, action_high).to(device)
    target_actor = actor_cls(obs_dim, args.hidden, action_low, action_high).to(device)
    g_value = ContinuousG(obs_dim, action_dim, args.hidden).to(device)
    target_g = ContinuousG(obs_dim, action_dim, args.hidden).to(device)
    baseline = MLP(obs_dim, args.hidden, 1).to(device)
    target_actor.load_state_dict(actor.state_dict())
    target_g.load_state_dict(g_value.state_dict())
    if args.load_g is not None:
        checkpoint = torch.load(args.load_g, map_location=device)
        if checkpoint.get("obs_dim") != obs_dim or checkpoint.get("action_dim") != action_dim or checkpoint.get("hidden") != args.hidden:
            raise SystemExit(f"--load-g shape mismatch for {args.env_id}")
        g_value.load_state_dict(checkpoint["g_state_dict"])
        target_g.load_state_dict(g_value.state_dict())
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_policy)
    g_opt = torch.optim.Adam(g_value.parameters(), lr=args.lr_value)
    baseline_opt = torch.optim.Adam(baseline.parameters(), lr=args.lr_value)
    memory: deque[ContinuousTransition] = deque(maxlen=args.memory_size)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    eval_history = []
    with args.out_csv.open("w", newline="", encoding="ascii") as f:
        fieldnames = [
            "episode",
            "return",
            "noise",
            "g_loss",
            "actor_loss",
            "baseline_loss",
            "eval_mean_return",
            "diag_g_abs_td_error",
            "diag_g_td_std",
            "diag_g_action_std",
            "diag_g_actor_margin",
            "diag_g_actor_top_frac",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for episode in range(args.episodes):
            if args.lr_decay_start is not None and episode >= args.lr_decay_start:
                for group in actor_opt.param_groups:
                    group["lr"] = args.lr_policy * args.lr_decay_factor
                for group in g_opt.param_groups:
                    group["lr"] = args.lr_value * args.lr_decay_factor
                for group in baseline_opt.param_groups:
                    group["lr"] = args.lr_value * args.lr_decay_factor
            env = gym.make(args.env_id)
            obs, _info = env.reset(seed=args.seed + episode)
            total = 0.0
            g_losses = []
            actor_losses = []
            baseline_losses = []
            trajectory: list[ContinuousTransition] = []
            noise_decay_episodes = args.epsilon_decay_episodes if args.epsilon_decay_episodes is not None else args.episodes
            noise = args.epsilon_end + (args.epsilon_start - args.epsilon_end) * max(
                0.0, 1.0 - episode / max(noise_decay_episodes - 1, 1)
            )
            for _step in range(args.steps):
                encoded_state = encode_obs(obs, obs_scale)
                if obs_norm is not None:
                    obs_norm.update(encoded_state)
                    state = obs_norm.normalize(encoded_state)
                else:
                    state = encoded_state
                with torch.no_grad():
                    action = actor(torch.as_tensor(state[None, :], device=device)).detach().cpu().numpy()[0]
                action = np.clip(action + np.random.normal(0.0, noise, size=action_dim).astype(np.float32), action_low, action_high)
                next_obs, reward, terminated, truncated, _info = env.step(action.astype(np.float32))
                done = bool(terminated or truncated)
                encoded_next_state = encode_obs(next_obs, obs_scale)
                if obs_norm is not None:
                    obs_norm.update(encoded_next_state)
                    next_state = obs_norm.normalize(encoded_next_state)
                else:
                    next_state = encoded_next_state
                train_reward = shaped_reward(args.env_id, args.reward_mode, obs, action, float(reward), next_obs, done)
                transition = ContinuousTransition(state, action.astype(np.float32), train_reward, next_state, done)
                memory.append(transition)
                trajectory.append(transition)
                if len(memory) >= args.batch_size and not args.rollout_advantage:
                    for _idx in range(args.updates_per_step):
                        if args.stochastic_aif:
                            g_loss, actor_loss, baseline_loss = stochastic_continuous_aif_update(
                                memory,
                                actor,  # type: ignore[arg-type]
                                target_actor,  # type: ignore[arg-type]
                                g_value,
                                target_g,
                                baseline,
                                actor_opt,
                                g_opt,
                                baseline_opt,
                                batch_size=args.batch_size,
                                sample_mode=args.sample_mode,
                                gamma=args.gamma,
                                reward_scale=args.reward_scale,
                                entropy_coef=args.entropy_coef,
                                grad_clip=args.grad_clip,
                                freeze_g=args.freeze_g,
                                device=device,
                            )
                            baseline_losses.append(baseline_loss)
                        else:
                            actor_loss_scale = 0.0 if args.freeze_actor_after is not None and episode >= args.freeze_actor_after else args.actor_loss_scale
                            g_loss, actor_loss = continuous_aif_update(
                                memory,
                                actor,  # type: ignore[arg-type]
                                target_actor,  # type: ignore[arg-type]
                                g_value,
                                target_g,
                                actor_opt,
                                g_opt,
                                batch_size=args.batch_size,
                                sample_mode=args.sample_mode,
                                gamma=args.gamma,
                                reward_scale=args.reward_scale,
                                actor_loss_scale=actor_loss_scale,
                                grad_clip=args.grad_clip,
                                freeze_g=args.freeze_g,
                                device=device,
                            )
                        g_losses.append(g_loss)
                        actor_losses.append(actor_loss)
                        soft_update(target_actor, actor, args.target_tau)
                        if not args.freeze_g:
                            soft_update(target_g, g_value, args.target_tau)
                total += float(reward)
                obs = next_obs
                if done:
                    break
            env.close()

            if args.rollout_advantage:
                g_loss, actor_loss, baseline_loss = rollout_advantage_update(
                    trajectory,
                    actor,  # type: ignore[arg-type]
                    g_value,
                    baseline,
                    actor_opt,
                    g_opt,
                    baseline_opt,
                    gamma=args.gamma,
                    reward_scale=args.reward_scale,
                    entropy_coef=args.entropy_coef,
                    grad_clip=args.grad_clip,
                    epochs=args.rollout_epochs,
                    minibatch_size=args.batch_size,
                    device=device,
                )
                g_losses.append(g_loss)
                actor_losses.append(actor_loss)
                baseline_losses.append(baseline_loss)
                soft_update(target_actor, actor, args.target_tau)
                if not args.freeze_g:
                    soft_update(target_g, g_value, args.target_tau)

            eval_mean: float | str = ""
            if episode == 0 or (episode + 1) % args.eval_every == 0 or episode == args.episodes - 1:
                evaluation = evaluate_continuous(
                    args.env_id,
                    actor,
                    obs_scale,
                    obs_norm=obs_norm,
                    episodes=args.eval_episodes,
                    steps=args.steps,
                    seed=args.seed + 10000 + episode,
                    device=device,
                )
                evaluation["episode"] = episode
                eval_history.append(evaluation)
                eval_mean = evaluation["mean_return"]
            diag = {}
            if len(memory) >= args.batch_size and (
                episode == 0 or (episode + 1) % args.eval_every == 0 or episode == args.episodes - 1
            ):
                diag = continuous_g_diagnostics(
                    memory,
                    actor,
                    g_value,
                    target_actor,
                    target_g,
                    action_low,
                    action_high,
                    batch_size=args.batch_size,
                    sample_mode=args.sample_mode,
                    gamma=args.gamma,
                    reward_scale=args.reward_scale,
                    candidate_actions=args.g_diagnostic_actions,
                    device=device,
                )
            row = {
                "episode": episode,
                "return": total,
                "noise": noise,
                "g_loss": float(np.mean(g_losses)) if g_losses else 0.0,
                "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
                "baseline_loss": float(np.mean(baseline_losses)) if baseline_losses else 0.0,
                "eval_mean_return": eval_mean,
                "diag_g_abs_td_error": diag.get("diag_g_abs_td_error", ""),
                "diag_g_td_std": diag.get("diag_g_td_std", ""),
                "diag_g_action_std": diag.get("diag_g_action_std", ""),
                "diag_g_actor_margin": diag.get("diag_g_actor_margin", ""),
                "diag_g_actor_top_frac": diag.get("diag_g_actor_top_frac", ""),
            }
            writer.writerow(row)
            f.flush()
            if args.log_every > 0 and (episode == 0 or (episode + 1) % args.log_every == 0 or episode == args.episodes - 1):
                eval_text = "" if eval_mean == "" else f" eval={float(eval_mean):.2f}"
                print(
                    f"episode={episode + 1}/{args.episodes} return={total:.2f}{eval_text} "
                    f"g_loss={row['g_loss']:.5f} actor_loss={row['actor_loss']:.5f} "
                    f"baseline_loss={row['baseline_loss']:.5f}",
                    flush=True,
                )

    final_eval = eval_history[-1] if eval_history else {}
    summary = {
        "status": "pass" if float(final_eval.get("mean_return", -1e9)) >= args.solved_return else "fail",
        "env_id": args.env_id,
        "method": "continuous_action_deep_active_inference_actor_g_replay_minibatch",
        "bridge_mode": {
            "batch_size": args.batch_size,
            "memory_size": args.memory_size,
            "sample_mode": args.sample_mode,
            "target_tau": args.target_tau,
            "continuous_actor": True,
            "stochastic_aif": args.stochastic_aif,
            "rollout_advantage": args.rollout_advantage,
            "rollout_epochs": args.rollout_epochs,
            "normalize_obs": args.normalize_obs,
            "entropy_coef": args.entropy_coef,
            "freeze_actor_after": args.freeze_actor_after,
            "freeze_g": args.freeze_g,
            "load_g": str(args.load_g) if args.load_g is not None else None,
            "save_g": str(args.save_g) if args.save_g is not None else None,
        },
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "reward_mode": args.reward_mode,
        "normalize_obs": args.normalize_obs,
        "stochastic_aif": args.stochastic_aif,
        "rollout_advantage": args.rollout_advantage,
        "rollout_epochs": args.rollout_epochs,
        "entropy_coef": args.entropy_coef,
        "freeze_actor_after": args.freeze_actor_after,
        "freeze_g": args.freeze_g,
        "load_g": str(args.load_g) if args.load_g is not None else None,
        "save_g": str(args.save_g) if args.save_g is not None else None,
        "episodes": args.episodes,
        "batch_size": args.batch_size,
        "memory_size": args.memory_size,
        "device": str(device),
        "solved_return": args.solved_return,
        "final_eval": final_eval,
        "final_g_diagnostics": {
            key: value
            for key, value in row.items()
            if key.startswith("diag_g_") and value != ""
        },
        "eval_history": eval_history,
        "csv": str(args.out_csv),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    if args.save_g is not None:
        args.save_g.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "env_id": args.env_id,
                "obs_dim": obs_dim,
                "action_dim": action_dim,
                "hidden": args.hidden,
                "normalize_obs": args.normalize_obs,
                "g_state_dict": g_value.state_dict(),
            },
            args.save_g,
        )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


def model_value_action(
    state: np.ndarray,
    transition_model: MLP,
    reward_model: MLP,
    target_value: MLP,
    *,
    action_count: int,
    gamma: float,
    device: torch.device,
) -> int:
    s = torch.as_tensor(state[None, :], device=device).repeat(action_count, 1)
    a = torch.arange(action_count, device=device)
    sa = torch.cat([s, one_hot_actions(a, action_count)], dim=1)
    with torch.no_grad():
        pred_next = transition_model(sa)
        pred_reward = reward_model(sa).squeeze(1)
        scores = pred_reward + gamma * target_value(pred_next).max(dim=1).values
        return int(torch.argmax(scores).item())


def model_rollout_action(
    state: np.ndarray,
    transition_model: MLP,
    reward_model: MLP,
    target_value: MLP,
    *,
    action_count: int,
    gamma: float,
    horizon: int,
    candidates: int,
    device: torch.device,
) -> int:
    if horizon <= 1:
        return model_value_action(
            state,
            transition_model,
            reward_model,
            target_value,
            action_count=action_count,
            gamma=gamma,
            device=device,
        )
    candidate_count = max(candidates, action_count)
    first_actions = torch.arange(action_count, device=device)
    if candidate_count > action_count:
        extra = torch.randint(0, action_count, (candidate_count - action_count, horizon), device=device)
        sequences = torch.cat(
            [
                torch.cat([first_actions[:, None], torch.randint(0, action_count, (action_count, horizon - 1), device=device)], dim=1),
                extra,
            ],
            dim=0,
        )
    else:
        sequences = first_actions[:, None].repeat(1, horizon)
    states = torch.as_tensor(state[None, :], device=device).repeat(sequences.shape[0], 1)
    scores = torch.zeros(sequences.shape[0], device=device)
    discount = 1.0
    with torch.no_grad():
        for step in range(horizon):
            actions = sequences[:, step]
            sa = torch.cat([states, one_hot_actions(actions, action_count)], dim=1)
            scores = scores + discount * reward_model(sa).squeeze(1)
            states = transition_model(sa)
            discount *= gamma
        scores = scores + discount * target_value(states).max(dim=1).values
        best_idx = int(torch.argmax(scores).item())
        return int(sequences[best_idx, 0].item())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preset",
        choices=["pendulum_mem1_lr2x", "mountaincar_batch1"],
        default=None,
        help="Known-good restored configurations.",
    )
    parser.add_argument("--env-id", default="Pendulum-v1")
    parser.add_argument("--ppo-aif", action="store_true")
    parser.add_argument("--continuous-aif", action="store_true")
    parser.add_argument("--normalize-obs", action="store_true")
    parser.add_argument("--stochastic-aif", action="store_true")
    parser.add_argument("--rollout-advantage", action="store_true")
    parser.add_argument("--rollout-epochs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--total-timesteps", type=int, default=200000)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--actions", type=int, default=31)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--memory-size", type=int, default=100000)
    parser.add_argument("--sample-mode", choices=["random", "recent"], default="random")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr-value", type=float, default=1e-3)
    parser.add_argument("--lr-policy", type=float, default=1e-3)
    parser.add_argument("--lr-model", type=float, default=1e-3)
    parser.add_argument("--lr-decay-start", type=int, default=None)
    parser.add_argument("--lr-decay-factor", type=float, default=1.0)
    parser.add_argument("--freeze-actor-after", type=int, default=None)
    parser.add_argument("--freeze-g", action="store_true", help="Treat continuous G as a fixed supplied objective circuit.")
    parser.add_argument("--load-g", type=Path, default=None, help="Load a continuous G checkpoint before training/evaluation.")
    parser.add_argument("--save-g", type=Path, default=None, help="Save the final continuous G checkpoint.")
    parser.add_argument("--reward-scale", type=float, default=0.05)
    parser.add_argument("--value-loss", choices=["mse", "huber"], default="mse")
    parser.add_argument("--ranking-loss-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin", type=float, default=0.05)
    parser.add_argument("--reward-mode", choices=["env", "shaped", "energy"], default="env")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--actor-loss-scale", type=float, default=1.0)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--policy-loss", choices=["expectation", "cross_entropy"], default="expectation")
    parser.add_argument("--actor", choices=["policy", "value", "model_value", "model_rollout"], default="policy")
    parser.add_argument("--select-mode", choices=["sample", "argmax"], default="sample")
    parser.add_argument("--plan-horizon", type=int, default=1)
    parser.add_argument("--plan-candidates", type=int, default=128)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-episodes", type=int, default=None)
    parser.add_argument("--target-update-every", type=int, default=20, help="Use 0 to bootstrap from the live value net.")
    parser.add_argument("--target-tau", type=float, default=0.0, help="Per-step Polyak update for the target value net. 0 disables it.")
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--eligibility-lambda", type=float, default=0.0)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--contrast-updates-per-step", type=int, default=0)
    parser.add_argument("--policy-updates-per-step", type=int, default=1)
    parser.add_argument("--model-updates-per-step", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-every-steps", type=int, default=25000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--g-diagnostic-actions", type=int, default=64)
    parser.add_argument("--solved-return", type=float, default=-250.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "runs" / "pendulum_millidge_replay.csv")
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "pendulum_millidge_replay.json")
    args = parser.parse_args()

    if args.preset == "pendulum_mem1_lr2x":
        args.env_id = "Pendulum-v1"
        args.episodes = 500
        args.steps = 200
        args.hidden = 128
        args.actions = 31
        args.batch_size = 1
        args.memory_size = 1
        args.sample_mode = "recent"
        args.gamma = 0.99
        args.lr_value = 0.00025
        args.lr_policy = 0.00003125
        args.reward_scale = 0.05
        args.reward_mode = "env"
        args.ranking_loss_weight = 0.0
        args.temperature = 0.5
        args.policy_loss = "cross_entropy"
        args.actor = "value"
        args.select_mode = "sample"
        args.epsilon_start = 1.0
        args.epsilon_end = 0.05
        args.target_update_every = 20
        args.updates_per_step = 4
        args.policy_updates_per_step = 1
        args.eval_every = 50
        args.eval_episodes = 5
        args.solved_return = -250.0
        if args.out_csv == ROOT / "runs" / "pendulum_millidge_replay.csv":
            args.out_csv = ROOT / "runs" / "pendulum_millidge_online_mem1_actor_value_lr2x_500.csv"
        if args.out_json == ROOT / "runs" / "pendulum_millidge_replay.json":
            args.out_json = ROOT / "runs" / "pendulum_millidge_online_mem1_actor_value_lr2x_500.json"
    elif args.preset == "mountaincar_batch1":
        args.env_id = "MountainCarContinuous-v0"
        args.episodes = 300
        args.steps = 999
        args.hidden = 128
        args.actions = 31
        args.batch_size = 1
        args.memory_size = 100000
        args.sample_mode = "random"
        args.gamma = 0.995
        args.lr_value = 0.0005
        args.lr_policy = 0.001
        args.lr_decay_start = 150
        args.lr_decay_factor = 0.001
        args.reward_scale = 0.05
        args.reward_mode = "shaped"
        args.ranking_loss_weight = 0.025
        args.ranking_margin = 0.05
        args.temperature = 1.0
        args.policy_loss = "expectation"
        args.actor = "value"
        args.select_mode = "argmax"
        args.epsilon_start = 1.0
        args.epsilon_end = 0.15
        args.target_update_every = 200
        args.updates_per_step = 1
        args.policy_updates_per_step = 0
        args.eval_every = 50
        args.eval_episodes = 5
        args.solved_return = 90.0
        if args.out_csv == ROOT / "runs" / "pendulum_millidge_replay.csv":
            args.out_csv = ROOT / "runs" / "mountaincarcontinuous_rank0025_batch1_eps15_t200_nopol_lrdecay150x0001_300.csv"
        if args.out_json == ROOT / "runs" / "pendulum_millidge_replay.json":
            args.out_json = ROOT / "runs" / "mountaincarcontinuous_rank0025_batch1_eps15_t200_nopol_lrdecay150x0001_300.json"

    if args.episodes <= 0 or args.steps <= 0 or args.actions <= 1 or args.batch_size <= 0:
        raise SystemExit("--episodes/--steps/--batch-size must be positive and --actions must be > 1")
    if args.memory_size < args.batch_size:
        raise SystemExit("--memory-size must be >= --batch-size")
    if args.target_update_every < 0:
        raise SystemExit("--target-update-every must be nonnegative")
    if args.target_tau < 0.0 or args.target_tau > 1.0:
        raise SystemExit("--target-tau must be in [0, 1]")
    if args.eligibility_lambda < 0.0 or args.eligibility_lambda >= 1.0:
        raise SystemExit("--eligibility-lambda must be in [0, 1)")
    if args.plan_horizon <= 0 or args.plan_candidates <= 0:
        raise SystemExit("--plan-horizon and --plan-candidates must be positive")

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.ppo_aif:
        return run_ppo_aif(args, device)
    if args.continuous_aif:
        return run_continuous_aif(args, device)

    env_probe = gym.make(args.env_id)
    obs_scale = obs_scale_for(env_probe.observation_space)
    action_table, action_mode = action_table_for(env_probe.action_space, args.actions, args.seed)
    env_probe.close()
    env_id = args.env_id
    obs_dim = int(obs_scale.shape[0])
    action_count = len(action_table)
    value = MLP(obs_dim, args.hidden, action_count).to(device)
    target_value = MLP(obs_dim, args.hidden, action_count).to(device)
    policy = MLP(obs_dim, args.hidden, action_count).to(device)
    transition_model = MLP(obs_dim + action_count, args.hidden, obs_dim).to(device)
    reward_model = MLP(obs_dim + action_count, args.hidden, 1).to(device)
    target_value.load_state_dict(value.state_dict())
    value_opt = torch.optim.Adam(value.parameters(), lr=args.lr_value)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=args.lr_policy)
    model_opt = torch.optim.Adam(list(transition_model.parameters()) + list(reward_model.parameters()), lr=args.lr_model)
    eligibility_traces: dict[str, torch.Tensor] = {}
    memory: deque[Transition] = deque(maxlen=args.memory_size)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    eval_history = []
    with args.out_csv.open("w", newline="", encoding="ascii") as f:
        fieldnames = [
            "episode",
            "return",
            "epsilon",
            "value_loss",
            "policy_loss",
            "model_loss",
            "contrast_loss",
            "eval_mean_return",
            "diag_td_mean",
            "diag_td_std",
            "diag_abs_td_error",
            "diag_q_gap",
            "diag_q_std",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for episode in range(args.episodes):
            if args.lr_decay_start is not None and episode >= args.lr_decay_start:
                for group in value_opt.param_groups:
                    group["lr"] = args.lr_value * args.lr_decay_factor
                for group in policy_opt.param_groups:
                    group["lr"] = args.lr_policy * args.lr_decay_factor
                for group in model_opt.param_groups:
                    group["lr"] = args.lr_model * args.lr_decay_factor
            env = gym.make(env_id)
            obs, _info = env.reset(seed=args.seed + episode)
            total = 0.0
            value_losses = []
            policy_losses = []
            model_losses = []
            contrast_losses = []
            epsilon_decay_episodes = args.episodes if args.epsilon_decay_episodes is None else args.epsilon_decay_episodes
            epsilon = args.epsilon_end + (args.epsilon_start - args.epsilon_end) * max(
                0.0, 1.0 - episode / max(epsilon_decay_episodes - 1, 1)
            )
            for _step in range(args.steps):
                state = encode_obs(obs, obs_scale)
                if random.random() < epsilon or len(memory) < args.batch_size:
                    action_idx = random.randrange(action_count)
                else:
                    with torch.no_grad():
                        if args.actor == "model_value":
                            action_idx = model_value_action(
                                state,
                                transition_model,
                                reward_model,
                                value if args.target_update_every == 0 else target_value,
                                action_count=action_count,
                                gamma=args.gamma,
                                device=device,
                            )
                        elif args.actor == "model_rollout":
                            action_idx = model_rollout_action(
                                state,
                                transition_model,
                                reward_model,
                                value if args.target_update_every == 0 else target_value,
                                action_count=action_count,
                                gamma=args.gamma,
                                horizon=args.plan_horizon,
                                candidates=args.plan_candidates,
                                device=device,
                            )
                        else:
                            actor_net = (value if args.target_update_every == 0 else target_value) if args.actor == "value" else policy
                            logits = actor_net(torch.as_tensor(state[None, :], device=device))
                            if args.select_mode == "argmax":
                                action_idx = int(torch.argmax(logits, dim=1).item())
                            else:
                                probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
                                action_idx = int(np.random.choice(action_count, p=probs / np.sum(probs)))
                action = action_table[action_idx]
                next_obs, reward, terminated, truncated, _info = env.step(action)
                done = bool(terminated or truncated)
                next_state = encode_obs(next_obs, obs_scale)
                train_reward = shaped_reward(env_id, args.reward_mode, obs, action, float(reward), next_obs, done)
                memory.append(Transition(state, action_idx, train_reward, next_state, done))

                if len(memory) >= args.batch_size:
                    for _idx in range(args.updates_per_step):
                        value_losses.append(
                            replay_update(
                                memory,
                                value,
                                value if args.target_update_every == 0 else target_value,
                                value_opt,
                                batch_size=args.batch_size,
                                sample_mode=args.sample_mode,
                                gamma=args.gamma,
                                reward_scale=args.reward_scale,
                                value_loss=args.value_loss,
                                ranking_loss_weight=args.ranking_loss_weight,
                                ranking_margin=args.ranking_margin,
                                grad_clip=args.grad_clip,
                                eligibility_lambda=args.eligibility_lambda,
                                eligibility_traces=eligibility_traces,
                                device=device,
                            )
                        )
                    for _idx in range(args.model_updates_per_step):
                        model_losses.append(
                            model_update(
                                memory,
                                transition_model,
                                reward_model,
                                model_opt,
                                batch_size=args.batch_size,
                                sample_mode=args.sample_mode,
                                action_count=action_count,
                                reward_scale=args.reward_scale,
                                grad_clip=args.grad_clip,
                                device=device,
                            )
                        )
                    for _idx in range(args.contrast_updates_per_step):
                        contrast_losses.append(
                            current_state_action_contrast_update(
                                memory,
                                value,
                                value if args.target_update_every == 0 else target_value,
                                transition_model,
                                reward_model,
                                value_opt,
                                batch_size=args.batch_size,
                                sample_mode=args.sample_mode,
                                action_count=action_count,
                                gamma=args.gamma,
                                grad_clip=args.grad_clip,
                                device=device,
                            )
                        )
                    for _idx in range(args.policy_updates_per_step):
                        policy_losses.append(
                            policy_update(
                                memory,
                                policy,
                                value,
                                policy_opt,
                                batch_size=args.batch_size,
                                sample_mode=args.sample_mode,
                                temperature=args.temperature,
                                policy_loss=args.policy_loss,
                                device=device,
                            )
                        )

                total += float(reward)
                obs = next_obs
                if args.target_tau > 0.0:
                    soft_update(target_value, value, args.target_tau)
                if done:
                    eligibility_traces.clear()
                    break
            env.close()

            if args.target_update_every > 0 and episode % args.target_update_every == 0:
                target_value.load_state_dict(value.state_dict())
            if args.target_update_every == 0:
                target_value.load_state_dict(value.state_dict())

            eval_mean = ""
            if episode == 0 or (episode + 1) % args.eval_every == 0 or episode == args.episodes - 1:
                evaluation = evaluate(
                    env_id,
                    policy,
                    value if args.target_update_every == 0 else target_value,
                    transition_model,
                    reward_model,
                    action_table,
                    obs_scale,
                    actor=args.actor,
                    episodes=args.eval_episodes,
                    steps=args.steps,
                    seed=args.seed + 10000 + episode,
                    gamma=args.gamma,
                    plan_horizon=args.plan_horizon,
                    plan_candidates=args.plan_candidates,
                    device=device,
                )
                evaluation["episode"] = episode
                eval_history.append(evaluation)
                eval_mean = evaluation["mean_return"]

            diag = {}
            if len(memory) >= args.batch_size and (
                episode == 0 or (episode + 1) % args.eval_every == 0 or episode == args.episodes - 1
            ):
                diag = value_diagnostics(
                    memory,
                    value,
                    value if args.target_update_every == 0 else target_value,
                    batch_size=args.batch_size,
                    sample_mode=args.sample_mode,
                    gamma=args.gamma,
                    reward_scale=args.reward_scale,
                    device=device,
                )

            row = {
                "episode": episode,
                "return": total,
                "epsilon": epsilon,
                "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
                "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
                "model_loss": float(np.mean(model_losses)) if model_losses else 0.0,
                "contrast_loss": float(np.mean(contrast_losses)) if contrast_losses else 0.0,
                "eval_mean_return": eval_mean,
                "diag_td_mean": diag.get("diag_td_mean", ""),
                "diag_td_std": diag.get("diag_td_std", ""),
                "diag_abs_td_error": diag.get("diag_abs_td_error", ""),
                "diag_q_gap": diag.get("diag_q_gap", ""),
                "diag_q_std": diag.get("diag_q_std", ""),
            }
            rows.append(row)
            writer.writerow(row)
            f.flush()
            if args.log_every > 0 and (episode == 0 or (episode + 1) % args.log_every == 0 or episode == args.episodes - 1):
                eval_text = "" if eval_mean == "" else f" eval={float(eval_mean):.2f}"
                print(
                    f"episode={episode + 1}/{args.episodes} return={total:.2f}{eval_text} "
                    f"value_loss={row['value_loss']:.5f} policy_loss={row['policy_loss']:.5f} "
                    f"model_loss={row['model_loss']:.5f} contrast_loss={row['contrast_loss']:.5f}",
                    flush=True,
                )

    final_eval = eval_history[-1] if eval_history else {}
    summary = {
        "status": "pass" if float(final_eval.get("mean_return", -1e9)) >= args.solved_return else "fail",
        "env_id": env_id,
        "method": "paper_shaped_deep_active_inference_replay_minibatch_target_value",
        "bridge_mode": {
            "batch_size": args.batch_size,
            "memory_size": args.memory_size,
            "sample_mode": args.sample_mode,
            "target_update_every": args.target_update_every,
            "target_tau": args.target_tau,
            "target_value": "live" if args.target_update_every == 0 else "lagged",
            "value_loss": args.value_loss,
            "policy_loss": args.policy_loss,
            "actor": args.actor,
            "select_mode": args.select_mode,
            "plan_horizon": args.plan_horizon,
            "plan_candidates": args.plan_candidates,
            "epsilon_decay_episodes": args.epsilon_decay_episodes,
            "model_updates_per_step": args.model_updates_per_step,
            "contrast_updates_per_step": args.contrast_updates_per_step,
            "ranking_loss_weight": args.ranking_loss_weight,
            "ranking_margin": args.ranking_margin,
            "grad_clip": args.grad_clip,
            "eligibility_lambda": args.eligibility_lambda,
            "lr_decay_start": args.lr_decay_start,
            "lr_decay_factor": args.lr_decay_factor,
        },
        "continuous_action_handling": "discretized_torque_bins",
        "action_mode": action_mode,
        "obs_dim": obs_dim,
        "action_count": action_count,
        "reward_mode": args.reward_mode,
        "episodes": args.episodes,
        "batch_size": args.batch_size,
        "memory_size": args.memory_size,
        "sample_mode": args.sample_mode,
        "target_update_every": args.target_update_every,
        "target_tau": args.target_tau,
        "value_loss": args.value_loss,
        "policy_loss": args.policy_loss,
        "actor": args.actor,
        "select_mode": args.select_mode,
        "plan_horizon": args.plan_horizon,
        "plan_candidates": args.plan_candidates,
        "epsilon_decay_episodes": args.epsilon_decay_episodes,
        "model_updates_per_step": args.model_updates_per_step,
        "contrast_updates_per_step": args.contrast_updates_per_step,
        "ranking_loss_weight": args.ranking_loss_weight,
        "ranking_margin": args.ranking_margin,
        "grad_clip": args.grad_clip,
        "eligibility_lambda": args.eligibility_lambda,
        "lr_decay_start": args.lr_decay_start,
        "lr_decay_factor": args.lr_decay_factor,
        "device": str(device),
        "solved_return": args.solved_return,
        "final_eval": final_eval,
        "eval_history": eval_history,
        "csv": str(args.out_csv),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
