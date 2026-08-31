#!/usr/bin/env python3
"""Adaptive AIF software simulations for Gym control tasks.

This file is the main software-simulation workbench for the adaptive inference
engine story. Its strongest current path is fixed/pretrained G with online
world/sensor/policy adaptation. It also preserves the older paper-shaped replay
baseline as a comparison point.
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

    def state_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
        }


def save_ppo_checkpoint(
    path: Path,
    *,
    env_id: str,
    actor: StochasticContinuousActor,
    value: MLP,
    obs_norm: RunningNorm | None,
    obs_dim: int,
    action_dim: int,
    hidden: int,
    normalize_obs: bool,
    eval_result: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "env_id": env_id,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden": hidden,
            "normalize_obs": normalize_obs,
            "obs_norm": obs_norm.state_dict() if obs_norm is not None else None,
            "actor_state_dict": actor.state_dict(),
            "value_state_dict": value.state_dict(),
            "eval_result": eval_result,
        },
        path,
    )


def load_running_norm(state: dict[str, object] | None, shape: int) -> RunningNorm | None:
    if state is None:
        return None
    out = RunningNorm(shape)
    out.count = float(state["count"])
    out.mean = np.asarray(state["mean"], dtype=np.float64)
    out.m2 = np.asarray(state["m2"], dtype=np.float64)
    return out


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


def fixed_g_perturb_policy_update(
    memory: deque[ContinuousTransition],
    actor: ContinuousActor,
    g_value: ContinuousG,
    actor_opt: torch.optim.Optimizer,
    action_low: np.ndarray,
    action_high: np.ndarray,
    *,
    batch_size: int,
    sample_mode: str,
    candidates: int,
    sigma: float,
    min_improvement: float,
    grad_clip: float,
    device: torch.device,
) -> tuple[float, float]:
    states, _actions, _rewards, _next_states, _dones = sample_continuous_batch(memory, batch_size, sample_mode)
    s = torch.as_tensor(states, device=device)
    low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=device)
    action_radius = (high - low) * 0.5

    with torch.no_grad():
        current_action = actor(s)
        current_score = g_value(s, current_action)
        candidate_count = max(candidates, 1)
        noise = torch.randn((s.shape[0], candidate_count, action_low.shape[0]), device=device)
        candidate_actions = current_action[:, None, :] + sigma * action_radius * noise
        candidate_actions = torch.maximum(torch.minimum(candidate_actions, high), low)
        tiled_states = s[:, None, :].expand(-1, candidate_count, -1).reshape(-1, s.shape[1])
        candidate_scores = g_value(
            tiled_states,
            candidate_actions.reshape(-1, action_low.shape[0]),
        ).reshape(s.shape[0], candidate_count)
        best_score, best_idx = torch.max(candidate_scores, dim=1)
        best_action = candidate_actions[torch.arange(s.shape[0], device=device), best_idx]
        improved = best_score > current_score + min_improvement
        target_action = torch.where(improved[:, None], best_action, current_action)

    actor_action = actor(s)
    actor_loss = F.mse_loss(actor_action, target_action)
    actor_opt.zero_grad()
    actor_loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(actor.parameters(), grad_clip)
    actor_opt.step()
    score_gain = torch.where(improved, best_score - current_score, torch.zeros_like(current_score))
    return float(score_gain.mean().detach().cpu()), float(actor_loss.detach().cpu())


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
    best_eval_mean = -float("inf")
    best_checkpoint_path = args.save_best_ppo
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
                if best_checkpoint_path is not None and float(eval_mean) > best_eval_mean:
                    best_eval_mean = float(eval_mean)
                    save_ppo_checkpoint(
                        best_checkpoint_path,
                        env_id=args.env_id,
                        actor=actor,
                        value=value,
                        obs_norm=obs_norm,
                        obs_dim=obs_dim,
                        action_dim=action_dim,
                        hidden=args.hidden,
                        normalize_obs=args.normalize_obs,
                        eval_result=evaluation,
                    )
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
        "save_ppo": str(args.save_ppo) if args.save_ppo is not None else None,
        "save_best_ppo": str(args.save_best_ppo) if args.save_best_ppo is not None else None,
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
    if args.save_ppo is not None:
        save_ppo_checkpoint(
            args.save_ppo,
            env_id=args.env_id,
            actor=actor,
            value=value,
            obs_norm=obs_norm,
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden=args.hidden,
            normalize_obs=args.normalize_obs,
            eval_result=final_eval,
        )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


def fit_g_from_ppo(args: argparse.Namespace, device: torch.device) -> int:
    if args.load_ppo is None or args.save_g is None:
        raise SystemExit("--fit-g-from-ppo requires --load-ppo and --save-g")
    checkpoint = torch.load(args.load_ppo, map_location=device, weights_only=False)
    env_id = str(checkpoint["env_id"])
    env_probe = gym.make(env_id)
    if not isinstance(env_probe.action_space, gym.spaces.Box):
        raise SystemExit("--fit-g-from-ppo requires a Box action space")
    obs_scale = obs_scale_for(env_probe.observation_space)
    action_low = np.asarray(env_probe.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env_probe.action_space.high, dtype=np.float32).reshape(-1)
    env_probe.close()

    obs_dim = int(checkpoint["obs_dim"])
    action_dim = int(checkpoint["action_dim"])
    hidden = int(checkpoint["hidden"])
    actor = StochasticContinuousActor(obs_dim, hidden, action_low, action_high).to(device)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()
    obs_norm = load_running_norm(checkpoint.get("obs_norm"), obs_dim)
    g_value = ContinuousG(obs_dim, action_dim, args.hidden).to(device)
    g_opt = torch.optim.Adam(g_value.parameters(), lr=args.lr_value)

    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    returns: list[float] = []
    rollout_returns: list[float] = []
    for episode in range(args.g_fit_episodes):
        env = gym.make(env_id)
        obs, _info = env.reset(seed=args.seed + episode)
        episode_states: list[np.ndarray] = []
        episode_actions: list[np.ndarray] = []
        episode_rewards: list[float] = []
        total = 0.0
        for _step in range(args.steps):
            encoded = encode_obs(obs, obs_scale)
            if obs_norm is not None:
                encoded = obs_norm.normalize(encoded)
            state_t = torch.as_tensor(encoded[None, :], device=device)
            with torch.no_grad():
                action = actor(state_t).detach().cpu().numpy()[0].astype(np.float32)
            next_obs, reward, terminated, truncated, _info = env.step(action)
            done = bool(terminated or truncated)
            train_reward = shaped_reward(env_id, args.reward_mode, obs, action, float(reward), next_obs, done)
            episode_states.append(encoded.astype(np.float32))
            episode_actions.append(action)
            episode_rewards.append(float(train_reward))
            total += float(reward)
            obs = next_obs
            if done:
                break
        env.close()
        episode_returns = discounted_returns(episode_rewards, args.gamma, args.reward_scale)
        states.extend(episode_states)
        actions.extend(episode_actions)
        returns.extend([float(v) for v in episode_returns])
        rollout_returns.append(total)

    s_all = torch.as_tensor(np.stack(states).astype(np.float32), device=device)
    a_all = torch.as_tensor(np.stack(actions).astype(np.float32), device=device)
    ret_all = torch.as_tensor(np.asarray(returns, dtype=np.float32), device=device)
    count = s_all.shape[0]
    batch = min(args.batch_size, count)
    losses: list[float] = []
    for _epoch in range(args.g_fit_epochs):
        order = torch.randperm(count, device=device)
        for start in range(0, count, batch):
            idx = order[start : start + batch]
            pred = g_value(s_all[idx], a_all[idx])
            loss = F.smooth_l1_loss(pred, ret_all[idx])
            g_opt.zero_grad()
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(g_value.parameters(), args.grad_clip)
            g_opt.step()
            losses.append(float(loss.detach().cpu()))

    args.save_g.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "env_id": env_id,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden": args.hidden,
            "normalize_obs": bool(checkpoint["normalize_obs"]),
            "obs_norm": checkpoint.get("obs_norm"),
            "g_state_dict": g_value.state_dict(),
            "source_ppo": str(args.load_ppo),
        },
        args.save_g,
    )
    summary = {
        "status": "pass",
        "env_id": env_id,
        "method": "fit_state_action_g_from_ppo_policy_returns",
        "source_ppo": str(args.load_ppo),
        "save_g": str(args.save_g),
        "samples": count,
        "g_fit_episodes": args.g_fit_episodes,
        "g_fit_epochs": args.g_fit_epochs,
        "mean_rollout_return": float(np.mean(rollout_returns)),
        "best_rollout_return": float(np.max(rollout_returns)),
        "worst_rollout_return": float(np.min(rollout_returns)),
        "final_g_loss": losses[-1] if losses else None,
        "mean_g_loss": float(np.mean(losses)) if losses else None,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0


def load_g_checkpoint(args: argparse.Namespace, device: torch.device) -> tuple[
    str,
    np.ndarray,
    np.ndarray,
    int,
    int,
    int,
    RunningNorm | None,
    ContinuousG,
]:
    if args.load_g is None:
        raise SystemExit("G checkpoint load requires --load-g")
    checkpoint = torch.load(args.load_g, map_location=device, weights_only=False)
    env_id = str(checkpoint["env_id"])
    env_probe = gym.make(env_id)
    if not isinstance(env_probe.action_space, gym.spaces.Box):
        raise SystemExit("G checkpoint requires a Box action space")
    action_low = np.asarray(env_probe.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env_probe.action_space.high, dtype=np.float32).reshape(-1)
    env_probe.close()
    obs_dim = int(checkpoint["obs_dim"])
    action_dim = int(checkpoint["action_dim"])
    hidden = int(checkpoint["hidden"])
    obs_norm = load_running_norm(checkpoint.get("obs_norm"), obs_dim) if checkpoint.get("normalize_obs") else None
    g_value = ContinuousG(obs_dim, action_dim, hidden).to(device)
    g_value.load_state_dict(checkpoint["g_state_dict"])
    g_value.eval()
    return env_id, action_low, action_high, obs_dim, action_dim, hidden, obs_norm, g_value


def extract_policy_from_g(args: argparse.Namespace, device: torch.device) -> int:
    if args.save_ppo is None:
        raise SystemExit("--extract-policy-from-g requires --save-ppo")
    env_id, action_low, action_high, obs_dim, action_dim, hidden, obs_norm, g_value = load_g_checkpoint(args, device)
    env_probe = gym.make(env_id)
    obs_scale = obs_scale_for(env_probe.observation_space)
    env_probe.close()
    actor = ContinuousActor(obs_dim, hidden, action_low, action_high).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_policy)
    low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=device)

    states: list[np.ndarray] = []
    env = gym.make(env_id)
    obs, _info = env.reset(seed=args.seed)
    for step in range(args.policy_extract_states):
        encoded = encode_obs(obs, obs_scale)
        if obs_norm is not None:
            encoded = obs_norm.normalize(encoded)
        states.append(encoded.astype(np.float32))
        if random.random() < 0.5:
            action = np.random.uniform(action_low, action_high).astype(np.float32)
        else:
            with torch.no_grad():
                action = actor(torch.as_tensor(encoded[None, :], device=device)).detach().cpu().numpy()[0].astype(np.float32)
        obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            obs, _info = env.reset(seed=args.seed + step + 1)
    env.close()

    s_all = torch.as_tensor(np.stack(states).astype(np.float32), device=device)
    with torch.no_grad():
        candidate_count = args.policy_extract_candidates
        state_count = s_all.shape[0]
        best_scores = torch.full((state_count,), -float("inf"), dtype=torch.float32, device=device)
        target_actions = torch.zeros((state_count, action_dim), dtype=torch.float32, device=device)
        chunk = max(1, args.policy_extract_score_chunk)
        for start in range(0, candidate_count, chunk):
            current_count = min(chunk, candidate_count - start)
            candidate_actions = low + (high - low) * torch.rand((state_count, current_count, action_dim), device=device)
            tiled_states = s_all[:, None, :].expand(-1, current_count, -1).reshape(-1, obs_dim)
            scores = g_value(tiled_states, candidate_actions.reshape(-1, action_dim)).reshape(state_count, current_count)
            chunk_scores, chunk_idx = torch.max(scores, dim=1)
            improved = chunk_scores > best_scores
            target_actions[improved] = candidate_actions[torch.arange(state_count, device=device), chunk_idx][improved]
            best_scores = torch.where(improved, chunk_scores, best_scores)

    batch = min(args.batch_size, s_all.shape[0])
    losses: list[float] = []
    for _epoch in range(args.policy_extract_epochs):
        order = torch.randperm(s_all.shape[0], device=device)
        for start in range(0, s_all.shape[0], batch):
            idx = order[start : start + batch]
            pred = actor(s_all[idx])
            loss = F.mse_loss(pred, target_actions[idx])
            actor_opt.zero_grad()
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
            actor_opt.step()
            losses.append(float(loss.detach().cpu()))

    evaluation = evaluate_continuous(
        env_id,
        actor,
        obs_scale,
        obs_norm=obs_norm,
        episodes=args.eval_episodes,
        steps=args.steps,
        seed=args.seed + 10000,
        device=device,
    )
    args.save_ppo.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "env_id": env_id,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden": hidden,
            "normalize_obs": obs_norm is not None,
            "obs_norm": obs_norm.state_dict() if obs_norm is not None else None,
            "actor_state_dict": actor.state_dict(),
            "source_g": str(args.load_g),
            "eval_result": evaluation,
        },
        args.save_ppo,
    )
    summary = {
        "status": "pass" if evaluation["mean_return"] >= args.solved_return else "fail",
        "env_id": env_id,
        "method": "extract_actor_policy_from_fixed_g",
        "source_g": str(args.load_g),
        "save_policy": str(args.save_ppo),
        "states": args.policy_extract_states,
        "candidates": args.policy_extract_candidates,
        "epochs": args.policy_extract_epochs,
        "final_loss": losses[-1] if losses else None,
        "mean_loss": float(np.mean(losses)) if losses else None,
        "solved_return": args.solved_return,
        "final_eval": evaluation,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


def load_actor_checkpoint(
    path: Path,
    *,
    obs_dim: int,
    action_dim: int,
    hidden: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    device: torch.device,
) -> ContinuousActor:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if int(checkpoint["obs_dim"]) != obs_dim or int(checkpoint["action_dim"]) != action_dim:
        raise SystemExit("policy checkpoint dimensions do not match fixed G checkpoint")
    if int(checkpoint["hidden"]) != hidden:
        raise SystemExit("policy checkpoint hidden size does not match fixed G checkpoint")
    actor = ContinuousActor(obs_dim, hidden, action_low, action_high).to(device)
    state = checkpoint["actor_state_dict"]
    if any(key.startswith("mean.") for key in state):
        converted = {
            "center": state["center"],
            "radius": state["radius"],
        }
        for key, value in state.items():
            if key.startswith("mean."):
                converted["net." + key[len("mean.") :]] = value
        state = converted
    actor.load_state_dict(state)
    return actor


def tail_mean(values: list[float], count: int) -> float | None:
    if not values:
        return None
    return float(np.mean(values[-min(count, len(values)) :]))


def set_grad_enabled(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def artifact_mask(lower_width: int, upper_width: int, degree: int) -> np.ndarray:
    mask = np.zeros((lower_width, upper_width), dtype=np.float64)
    for lower_idx in range(lower_width):
        center_num = lower_idx * max(upper_width - 1, 0)
        center_den = max(lower_width - 1, 1)
        for upper_idx in centered_window(upper_width, center_num, center_den, degree):
            mask[lower_idx, upper_idx] = 1.0
    for upper_idx in range(upper_width):
        center_num = upper_idx * max(lower_width - 1, 0)
        center_den = max(upper_width - 1, 1)
        for lower_idx in centered_window(lower_width, center_num, center_den, degree):
            mask[lower_idx, upper_idx] = 1.0
    return mask


def centered_window(length: int, center_num: int, center_den: int, count: int) -> range:
    if length <= 0 or count <= 0:
        return range(0, 0)
    if count >= length:
        return range(0, length)
    center = int(round(center_num / max(center_den, 1)))
    start = center - (count // 2)
    start = max(0, min(start, length - count))
    return range(start, start + count)


def mlp_linears(module: MLP) -> list[nn.Linear]:
    return [layer for layer in module.net if isinstance(layer, nn.Linear)]


def add_mlp_role(
    payload: dict[str, object],
    roles: dict[str, object],
    role: str,
    module: MLP,
    *,
    degree: int,
    source: str,
) -> None:
    linears = mlp_linears(module)
    if not linears:
        raise ValueError(f"{role} has no linear layers")
    widths = [int(linears[0].in_features)] + [int(layer.out_features) for layer in linears]
    roles[role] = {
        "widths": widths,
        "act_kinds": [0] + [1 for _ in widths[1:-1]] + [0],
        "source": source,
        "local_projection": True,
    }
    for idx, layer in enumerate(linears):
        weight = layer.weight.detach().cpu().numpy().T.astype(np.float64)
        bias = layer.bias.detach().cpu().numpy().astype(np.float64)
        mask = artifact_mask(widths[idx], widths[idx + 1], degree)
        payload[f"{role}_W{idx}"] = (weight * mask).astype(np.float64)
        payload[f"{role}_b{idx}"] = bias
        payload[f"{role}_mask{idx}"] = mask


def write_fixed_g_artifact(
    path: Path,
    *,
    env_id: str,
    obs_dim: int,
    action_dim: int,
    hidden: int,
    degree: int,
    encoder: MLP,
    decoder: MLP,
    transition_model: MLP,
    actor: ContinuousActor,
    g_value: ContinuousG,
    summary: dict[str, object],
) -> None:
    payload: dict[str, object] = {}
    roles: dict[str, object] = {}
    add_mlp_role(payload, roles, "encoder", encoder, degree=degree, source="online_robustness_encoder")
    add_mlp_role(payload, roles, "decoder", decoder, degree=degree, source="online_robustness_decoder")
    add_mlp_role(payload, roles, "transition", transition_model, degree=degree, source="online_robustness_transition")
    add_mlp_role(payload, roles, "policy", actor.net, degree=degree, source="fixed_g_policy_actor_raw_head")
    add_mlp_role(payload, roles, "value", g_value.net, degree=degree, source="fixed_pretrained_state_action_g")
    meta = {
        "format": "fixed_g_adaptive_artifact_v1",
        "task_name": env_id.lower().replace("-", "_").replace("/", "_"),
        "artifact_source": "adaptive_aif_sim_fixed_g_robustness",
        "env_id": env_id,
        "state_size": obs_dim,
        "action_size": action_dim,
        "transition_input_size": obs_dim + action_dim,
        "hidden": hidden,
        "locality": {"enabled": True, "degree": degree},
        "online_learning": {
            "algorithm": "fixed_g_online_world_policy_adaptation",
            "batch_size": 1,
            "memory_size": 1,
            "fixed_g": True,
            "online_encoder_decoder_transition": True,
            "policy_adaptation": "frozen" if summary.get("freeze_policy") else summary.get("robustness_policy_update"),
        },
        "roles": roles,
        "verification": summary,
        "ops": [],
    }
    payload["meta_json"] = np.asarray(json.dumps(meta, indent=2))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)


def run_fixed_g_robustness(args: argparse.Namespace, device: torch.device) -> int:
    if args.load_policy is None:
        raise SystemExit("--fixed-g-robustness requires --load-policy")
    env_id, action_low, action_high, obs_dim, action_dim, hidden, obs_norm, g_value = load_g_checkpoint(args, device)
    env_probe = gym.make(env_id)
    obs_scale = obs_scale_for(env_probe.observation_space)
    env_probe.close()

    actor = load_actor_checkpoint(
        args.load_policy,
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden=hidden,
        action_low=action_low,
        action_high=action_high,
        device=device,
    )
    anchor_actor = load_actor_checkpoint(
        args.load_policy,
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden=hidden,
        action_low=action_low,
        action_high=action_high,
        device=device,
    )
    anchor_actor.eval()
    for parameter in anchor_actor.parameters():
        parameter.requires_grad_(False)
    encoder = MLP(obs_dim, hidden, obs_dim).to(device)
    decoder = MLP(obs_dim, hidden, obs_dim).to(device)
    transition_model = MLP(obs_dim + action_dim, hidden, obs_dim).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_policy)
    model_opt = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()) + list(transition_model.parameters()),
        lr=args.lr_model,
    )
    for parameter in g_value.parameters():
        parameter.requires_grad_(False)

    rows: list[dict[str, object]] = []
    returns: list[float] = []
    transition_losses: list[float] = []
    reconstruction_losses: list[float] = []
    policy_losses: list[float] = []
    rng = np.random.default_rng(args.seed)
    previous_episode_return: float | None = None
    previous_episode_below_floor_count = 0
    policy_adapt_episode_count = 0

    for episode in range(args.episodes):
        env = gym.make(env_id)
        obs, _info = env.reset(seed=args.seed + episode)
        total = 0.0
        ep_transition_losses: list[float] = []
        ep_reconstruction_losses: list[float] = []
        ep_policy_losses: list[float] = []
        policy_adapted_this_episode = False
        perturbed = episode >= args.perturb_after_episodes
        sensor_filter_state: np.ndarray | None = None
        for _step in range(args.steps):
            encoded = encode_obs(obs, obs_scale)
            if obs_norm is not None:
                encoded = obs_norm.normalize(encoded)
            if perturbed and args.sensor_noise_after > 0.0:
                encoded = (
                    encoded
                    + rng.normal(0.0, args.sensor_noise_after, size=encoded.shape).astype(np.float32)
                ).astype(np.float32)
            if args.sensor_filter_alpha > 0.0:
                if sensor_filter_state is None:
                    sensor_filter_state = encoded.astype(np.float32)
                else:
                    sensor_filter_state = (
                        args.sensor_filter_alpha * sensor_filter_state
                        + (1.0 - args.sensor_filter_alpha) * encoded
                    ).astype(np.float32)
                encoded = sensor_filter_state
            state = torch.as_tensor(encoded[None, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                action_tensor = actor(state)
            action = action_tensor.detach().cpu().numpy()[0].astype(np.float32)
            env_action = action * (args.action_scale_after if perturbed else 1.0)
            next_obs, reward, terminated, truncated, _info = env.step(env_action.astype(np.float32))
            next_encoded = encode_obs(next_obs, obs_scale)
            if obs_norm is not None:
                next_encoded = obs_norm.normalize(next_encoded)
            if perturbed and args.sensor_noise_after > 0.0:
                next_encoded = (
                    next_encoded
                    + rng.normal(0.0, args.sensor_noise_after, size=next_encoded.shape).astype(np.float32)
                ).astype(np.float32)
            if args.sensor_filter_alpha > 0.0:
                assert sensor_filter_state is not None
                next_sensor_filter_state = (
                    args.sensor_filter_alpha * sensor_filter_state
                    + (1.0 - args.sensor_filter_alpha) * next_encoded
                ).astype(np.float32)
                next_encoded = next_sensor_filter_state
            else:
                next_sensor_filter_state = None
            next_state = torch.as_tensor(next_encoded[None, :], dtype=torch.float32, device=device)
            action_for_model = torch.as_tensor(action[None, :], dtype=torch.float32, device=device)

            for _update in range(max(args.model_updates_per_step, 1)):
                latent = encoder(state)
                next_latent = encoder(next_state).detach()
                reconstructed = decoder(latent)
                transition_input = torch.cat(
                    [state if args.robustness_transition_model == "state_delta" else latent, action_for_model],
                    dim=1,
                )
                predicted_transition = transition_model(transition_input)
                reconstruction_loss = F.smooth_l1_loss(reconstructed, state)
                if args.robustness_transition_model == "state_delta":
                    transition_target = next_state - state
                    transition_loss = F.smooth_l1_loss(predicted_transition, transition_target)
                else:
                    transition_loss = F.smooth_l1_loss(predicted_transition, next_latent)
                model_loss = reconstruction_loss + transition_loss
                model_opt.zero_grad()
                model_loss.backward()
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        list(encoder.parameters()) + list(decoder.parameters()) + list(transition_model.parameters()),
                        args.grad_clip,
                    )
                model_opt.step()
            ep_transition_losses.append(float(transition_loss.detach().cpu()))
            ep_reconstruction_losses.append(float(reconstruction_loss.detach().cpu()))

            warmup_done = (not perturbed) or (episode >= args.perturb_after_episodes + args.policy_warmup_episodes)
            if (not args.freeze_policy) and ((not args.adapt_after_perturb_only) or perturbed) and warmup_done:
                adapt_policy_now = True
                if args.policy_adapt_return_floor is not None and perturbed:
                    adapt_policy_now = total < args.policy_adapt_return_floor
                if args.policy_adapt_prev_return_floor is not None and perturbed:
                    adapt_policy_now = (
                        previous_episode_return is not None
                        and previous_episode_below_floor_count >= args.policy_adapt_prev_return_patience
                    )
                if args.policy_adapt_max_episodes is not None:
                    adapt_policy_now = adapt_policy_now and policy_adapt_episode_count < args.policy_adapt_max_episodes
                for _update in range(max(args.policy_updates_per_step, 1) if adapt_policy_now else 0):
                    policy_adapted_this_episode = True
                    proposed_action = actor(state)
                    score_scale = args.action_scale_after if (args.policy_score_env_action and perturbed) else 1.0
                    if args.robustness_policy_update == "local_perturb_g":
                        candidates = proposed_action[:, None, :] + args.policy_perturb_sigma * torch.randn(
                            proposed_action.shape[0],
                            args.policy_perturb_candidates,
                            proposed_action.shape[1],
                            dtype=proposed_action.dtype,
                            device=device,
                        )
                        low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
                        high = torch.as_tensor(action_high, dtype=torch.float32, device=device)
                        candidates = torch.maximum(torch.minimum(candidates, high), low)
                        flat_candidates = candidates.reshape(-1, proposed_action.shape[1])
                        tiled_state = state.repeat_interleave(args.policy_perturb_candidates, dim=0)
                        with torch.no_grad():
                            if args.robustness_transition_model == "state_delta":
                                predicted_delta = transition_model(torch.cat([tiled_state, flat_candidates], dim=1))
                                predicted_state = (tiled_state + predicted_delta).clamp(-5.0, 5.0)
                            else:
                                latent_for_policy = encoder(tiled_state)
                                predicted_latent = transition_model(torch.cat([latent_for_policy, flat_candidates], dim=1))
                                predicted_state = decoder(predicted_latent)
                            predicted_action = actor(predicted_state)
                            scores = g_value(predicted_state, predicted_action * score_scale).reshape(
                                proposed_action.shape[0],
                                args.policy_perturb_candidates,
                            )
                            best_idx = torch.argmax(scores, dim=1)
                            best_action = candidates[torch.arange(proposed_action.shape[0], device=device), best_idx]
                        policy_score = scores.max(dim=1).values.mean()
                        policy_loss = F.mse_loss(proposed_action, best_action)
                    elif args.robustness_policy_update == "direct_g":
                        policy_score = g_value(state, proposed_action * score_scale).mean()
                    elif args.robustness_policy_update == "transition_g":
                        set_grad_enabled(encoder, False)
                        set_grad_enabled(decoder, False)
                        set_grad_enabled(transition_model, False)
                        latent_for_policy = encoder(state).detach()
                        if args.robustness_transition_model == "state_delta":
                            predicted_delta = transition_model(torch.cat([state, proposed_action], dim=1))
                            predicted_state = (state + predicted_delta).clamp(-5.0, 5.0)
                        else:
                            predicted_latent = transition_model(torch.cat([latent_for_policy, proposed_action], dim=1))
                            predicted_state = decoder(predicted_latent)
                        predicted_action = actor(predicted_state)
                        policy_score = g_value(predicted_state, predicted_action * score_scale).mean()
                        set_grad_enabled(encoder, True)
                        set_grad_enabled(decoder, True)
                        set_grad_enabled(transition_model, True)
                    else:
                        raise ValueError(f"unknown robustness policy update: {args.robustness_policy_update}")
                    trust_loss = torch.zeros((), dtype=torch.float32, device=device)
                    if args.policy_trust_coef > 0.0:
                        with torch.no_grad():
                            anchor_action = anchor_actor(state)
                        trust_loss = F.mse_loss(proposed_action, anchor_action)
                    if args.robustness_policy_update != "local_perturb_g":
                        policy_loss = -args.actor_loss_scale * policy_score + args.policy_trust_coef * trust_loss
                    else:
                        policy_loss = args.actor_loss_scale * policy_loss + args.policy_trust_coef * trust_loss
                    actor_opt.zero_grad()
                    policy_loss.backward()
                    if args.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                    actor_opt.step()
                    ep_policy_losses.append(float(policy_loss.detach().cpu()))

            total += float(reward)
            obs = next_obs
            sensor_filter_state = next_sensor_filter_state
            if terminated or truncated:
                break
        env.close()

        mean_transition = float(np.mean(ep_transition_losses)) if ep_transition_losses else 0.0
        mean_reconstruction = float(np.mean(ep_reconstruction_losses)) if ep_reconstruction_losses else 0.0
        mean_policy = float(np.mean(ep_policy_losses)) if ep_policy_losses else 0.0
        returns.append(total)
        if policy_adapted_this_episode:
            policy_adapt_episode_count += 1
        previous_episode_return = total
        if args.policy_adapt_prev_return_floor is not None and total < args.policy_adapt_prev_return_floor:
            previous_episode_below_floor_count += 1
        else:
            previous_episode_below_floor_count = 0
        transition_losses.append(mean_transition)
        reconstruction_losses.append(mean_reconstruction)
        policy_losses.append(mean_policy)
        row = {
            "episode": episode,
            "return": total,
            "perturbed": perturbed,
            "transition_loss": mean_transition,
            "reconstruction_loss": mean_reconstruction,
            "policy_loss": mean_policy,
        }
        rows.append(row)
        if args.log_every and (episode + 1) % args.log_every == 0:
            print(json.dumps(row))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["episode", "return", "perturbed", "transition_loss", "reconstruction_loss", "policy_loss"],
        )
        writer.writeheader()
        writer.writerows(rows)

    window = max(args.robustness_window, 1)
    pre_returns = returns[: args.perturb_after_episodes]
    post_returns = returns[args.perturb_after_episodes :]
    post_initial = post_returns[:window]
    post_final = post_returns[-window:]
    summary = {
        "status": "pass" if post_final and float(np.mean(post_final)) >= args.solved_return else "fail",
        "env_id": env_id,
        "method": "fixed_g_online_robustness",
        "fixed_g": str(args.load_g),
        "initial_policy": str(args.load_policy),
        "episodes": args.episodes,
        "steps": args.steps,
        "batch_size": 1,
        "memory_size": 1,
        "perturb_after_episodes": args.perturb_after_episodes,
        "action_scale_after": args.action_scale_after,
        "sensor_noise_after": args.sensor_noise_after,
        "sensor_filter_alpha": args.sensor_filter_alpha,
        "adapt_after_perturb_only": args.adapt_after_perturb_only,
        "robustness_policy_update": args.robustness_policy_update,
        "robustness_transition_model": args.robustness_transition_model,
        "policy_warmup_episodes": args.policy_warmup_episodes,
        "freeze_policy": args.freeze_policy,
        "policy_trust_coef": args.policy_trust_coef,
        "policy_adapt_return_floor": args.policy_adapt_return_floor,
        "policy_adapt_prev_return_floor": args.policy_adapt_prev_return_floor,
        "policy_adapt_prev_return_patience": args.policy_adapt_prev_return_patience,
        "policy_adapt_max_episodes": args.policy_adapt_max_episodes,
        "policy_score_env_action": args.policy_score_env_action,
        "pre_perturb_mean_return": float(np.mean(pre_returns)) if pre_returns else None,
        "post_perturb_initial_mean_return": float(np.mean(post_initial)) if post_initial else None,
        "post_perturb_final_mean_return": float(np.mean(post_final)) if post_final else None,
        "transition_loss_first_window": tail_mean(transition_losses[:window], window),
        "transition_loss_final_window": tail_mean(transition_losses, window),
        "reconstruction_loss_first_window": tail_mean(reconstruction_losses[:window], window),
        "reconstruction_loss_final_window": tail_mean(reconstruction_losses, window),
        "policy_loss_final_window": tail_mean(policy_losses, window),
        "solved_return": args.solved_return,
        "csv": str(args.out_csv),
    }
    if args.export_artifact is not None:
        artifact_path = args.export_artifact if args.export_artifact.is_absolute() else ROOT / args.export_artifact
        write_fixed_g_artifact(
            artifact_path,
            env_id=env_id,
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden=hidden,
            degree=args.artifact_degree,
            encoder=encoder,
            decoder=decoder,
            transition_model=transition_model,
            actor=actor,
            g_value=g_value,
            summary=summary,
        )
        summary["artifact"] = str(artifact_path)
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
    obs_norm_fixed = False
    actor_cls = StochasticContinuousActor if args.stochastic_aif else ContinuousActor
    actor = actor_cls(obs_dim, args.hidden, action_low, action_high).to(device)
    target_actor = actor_cls(obs_dim, args.hidden, action_low, action_high).to(device)
    g_value = ContinuousG(obs_dim, action_dim, args.hidden).to(device)
    target_g = ContinuousG(obs_dim, action_dim, args.hidden).to(device)
    baseline = MLP(obs_dim, args.hidden, 1).to(device)
    target_actor.load_state_dict(actor.state_dict())
    target_g.load_state_dict(g_value.state_dict())
    if args.load_g is not None:
        checkpoint = torch.load(args.load_g, map_location=device, weights_only=False)
        if checkpoint.get("obs_dim") != obs_dim or checkpoint.get("action_dim") != action_dim or checkpoint.get("hidden") != args.hidden:
            raise SystemExit(f"--load-g shape mismatch for {args.env_id}")
        if checkpoint.get("normalize_obs"):
            loaded_norm = load_running_norm(checkpoint.get("obs_norm"), obs_dim)
            if loaded_norm is None:
                raise SystemExit("--load-g checkpoint expects observation normalization but has no obs_norm")
            obs_norm = loaded_norm
            obs_norm_fixed = True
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
                    if not obs_norm_fixed:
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
                    if not obs_norm_fixed:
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
                        elif args.fixed_g_perturb_policy:
                            g_loss, actor_loss = fixed_g_perturb_policy_update(
                                memory,
                                actor,  # type: ignore[arg-type]
                                g_value,
                                actor_opt,
                                action_low,
                                action_high,
                                batch_size=args.batch_size,
                                sample_mode=args.sample_mode,
                                candidates=args.policy_perturb_candidates,
                                sigma=args.policy_perturb_sigma,
                                min_improvement=args.policy_perturb_min_improvement,
                                grad_clip=args.grad_clip,
                                device=device,
                            )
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
            "obs_norm_fixed": obs_norm_fixed,
            "entropy_coef": args.entropy_coef,
            "freeze_actor_after": args.freeze_actor_after,
            "freeze_g": args.freeze_g,
            "load_g": str(args.load_g) if args.load_g is not None else None,
            "save_g": str(args.save_g) if args.save_g is not None else None,
            "fixed_g_perturb_policy": args.fixed_g_perturb_policy,
            "policy_perturb_candidates": args.policy_perturb_candidates,
            "policy_perturb_sigma": args.policy_perturb_sigma,
            "policy_perturb_min_improvement": args.policy_perturb_min_improvement,
        },
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "reward_mode": args.reward_mode,
        "normalize_obs": args.normalize_obs,
        "obs_norm_fixed": obs_norm_fixed,
        "stochastic_aif": args.stochastic_aif,
        "rollout_advantage": args.rollout_advantage,
        "rollout_epochs": args.rollout_epochs,
        "entropy_coef": args.entropy_coef,
        "freeze_actor_after": args.freeze_actor_after,
        "freeze_g": args.freeze_g,
        "load_g": str(args.load_g) if args.load_g is not None else None,
        "save_g": str(args.save_g) if args.save_g is not None else None,
        "fixed_g_perturb_policy": args.fixed_g_perturb_policy,
        "policy_perturb_candidates": args.policy_perturb_candidates,
        "policy_perturb_sigma": args.policy_perturb_sigma,
        "policy_perturb_min_improvement": args.policy_perturb_min_improvement,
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
                "obs_norm": obs_norm.state_dict() if obs_norm is not None else None,
                "g_state_dict": g_value.state_dict(),
            },
            args.save_g,
        )
    if args.save_ppo is not None:
        args.save_ppo.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "env_id": args.env_id,
                "obs_dim": obs_dim,
                "action_dim": action_dim,
                "hidden": args.hidden,
                "normalize_obs": obs_norm is not None,
                "obs_norm": obs_norm.state_dict() if obs_norm is not None else None,
                "actor_state_dict": actor.state_dict(),
                "source_g": str(args.load_g) if args.load_g is not None else None,
                "eval_result": final_eval,
            },
            args.save_ppo,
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
    parser.add_argument("--fit-g-from-ppo", action="store_true")
    parser.add_argument("--extract-policy-from-g", action="store_true")
    parser.add_argument("--fixed-g-robustness", action="store_true")
    parser.add_argument("--export-artifact", type=Path, default=None, help="During --fixed-g-robustness, export the final five-role fixed-G artifact.")
    parser.add_argument("--artifact-degree", type=int, default=4, help="Local-neighbor degree used when projecting fixed-G sim weights into the artifact.")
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
    parser.add_argument("--load-policy", type=Path, default=None, help="Load an extracted continuous policy checkpoint.")
    parser.add_argument("--freeze-policy", action="store_true", help="During fixed-G robustness, keep the loaded policy fixed and update only sensor/world models.")
    parser.add_argument("--save-g", type=Path, default=None, help="Save the final continuous G checkpoint.")
    parser.add_argument("--save-ppo", type=Path, default=None, help="Save the final PPO-shaped actor/value checkpoint.")
    parser.add_argument("--save-best-ppo", type=Path, default=None, help="Save the best PPO-shaped checkpoint seen at evaluation time.")
    parser.add_argument("--load-ppo", type=Path, default=None, help="Load a PPO-shaped checkpoint.")
    parser.add_argument("--g-fit-episodes", type=int, default=20)
    parser.add_argument("--g-fit-epochs", type=int, default=20)
    parser.add_argument("--policy-extract-states", type=int, default=5000)
    parser.add_argument("--policy-extract-candidates", type=int, default=256)
    parser.add_argument("--policy-extract-score-chunk", type=int, default=64)
    parser.add_argument("--policy-extract-epochs", type=int, default=30)
    parser.add_argument("--fixed-g-perturb-policy", action="store_true", help="Update actor by local action perturbations scored by frozen G.")
    parser.add_argument("--policy-perturb-candidates", type=int, default=32)
    parser.add_argument("--policy-perturb-sigma", type=float, default=0.25)
    parser.add_argument("--policy-perturb-min-improvement", type=float, default=0.0)
    parser.add_argument("--perturb-after-episodes", type=int, default=20)
    parser.add_argument("--action-scale-after", type=float, default=0.8)
    parser.add_argument("--sensor-noise-after", type=float, default=0.0)
    parser.add_argument("--sensor-filter-alpha", type=float, default=0.0)
    parser.add_argument("--robustness-window", type=int, default=5)
    parser.add_argument("--adapt-after-perturb-only", action="store_true")
    parser.add_argument(
        "--robustness-policy-update",
        choices=["direct_g", "transition_g", "local_perturb_g"],
        default="direct_g",
    )
    parser.add_argument("--robustness-transition-model", choices=["latent_absolute", "state_delta"], default="latent_absolute")
    parser.add_argument("--policy-warmup-episodes", type=int, default=0)
    parser.add_argument("--policy-trust-coef", type=float, default=0.0)
    parser.add_argument("--policy-adapt-return-floor", type=float, default=None)
    parser.add_argument("--policy-adapt-prev-return-floor", type=float, default=None)
    parser.add_argument("--policy-adapt-prev-return-patience", type=int, default=1)
    parser.add_argument("--policy-adapt-max-episodes", type=int, default=None)
    parser.add_argument(
        "--policy-score-env-action",
        action="store_true",
        help="Score the post-perturbation actuator action in fixed-G policy updates.",
    )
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
    parser.add_argument("--out-csv", type=Path, default=ROOT / "runs" / "adaptive_aif_sim.csv")
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "adaptive_aif_sim.json")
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
        if args.out_csv == ROOT / "runs" / "adaptive_aif_sim.csv":
            args.out_csv = ROOT / "runs" / "pendulum_millidge_online_mem1_actor_value_lr2x_500.csv"
        if args.out_json == ROOT / "runs" / "adaptive_aif_sim.json":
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
        if args.out_csv == ROOT / "runs" / "adaptive_aif_sim.csv":
            args.out_csv = ROOT / "runs" / "mountaincarcontinuous_rank0025_batch1_eps15_t200_nopol_lrdecay150x0001_300.csv"
        if args.out_json == ROOT / "runs" / "adaptive_aif_sim.json":
            args.out_json = ROOT / "runs" / "mountaincarcontinuous_rank0025_batch1_eps15_t200_nopol_lrdecay150x0001_300.json"

    if args.episodes <= 0 or args.steps <= 0 or args.actions <= 1 or args.batch_size <= 0:
        raise SystemExit("--episodes/--steps/--batch-size must be positive and --actions must be > 1")
    if args.artifact_degree <= 0:
        raise SystemExit("--artifact-degree must be positive")
    if args.export_artifact is not None and not args.fixed_g_robustness:
        raise SystemExit("--export-artifact is currently supported only with --fixed-g-robustness")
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
    if args.fixed_g_perturb_policy and not args.freeze_g:
        raise SystemExit("--fixed-g-perturb-policy requires --freeze-g")
    if args.policy_perturb_candidates <= 0 or args.policy_perturb_sigma <= 0.0:
        raise SystemExit("--policy-perturb-candidates and --policy-perturb-sigma must be positive")
    if args.g_fit_episodes <= 0 or args.g_fit_epochs <= 0:
        raise SystemExit("--g-fit-episodes and --g-fit-epochs must be positive")
    if (
        args.policy_extract_states <= 0
        or args.policy_extract_candidates <= 0
        or args.policy_extract_score_chunk <= 0
        or args.policy_extract_epochs <= 0
    ):
        raise SystemExit("--policy-extract-* values must be positive")
    if args.perturb_after_episodes < 0 or args.robustness_window <= 0:
        raise SystemExit("--perturb-after-episodes must be nonnegative and --robustness-window must be positive")
    if args.action_scale_after < 0.0:
        raise SystemExit("--action-scale-after must be nonnegative")
    if args.sensor_noise_after < 0.0:
        raise SystemExit("--sensor-noise-after must be nonnegative")
    if args.policy_warmup_episodes < 0 or args.policy_trust_coef < 0.0:
        raise SystemExit("--policy-warmup-episodes and --policy-trust-coef must be nonnegative")

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.ppo_aif:
        return run_ppo_aif(args, device)
    if args.fit_g_from_ppo:
        return fit_g_from_ppo(args, device)
    if args.extract_policy_from_g:
        return extract_policy_from_g(args, device)
    if args.fixed_g_robustness:
        return run_fixed_g_robustness(args, device)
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
