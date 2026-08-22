#!/usr/bin/env python3
"""Emit a small Pendulum artifact for the local PC Python->RTL->GDS flow."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


STATE_SIZE = 3
ACTION_SIZE = 1
TRANSITION_INPUT_SIZE = STATE_SIZE + ACTION_SIZE


def centered_window(length: int, center_num: int, center_den: int, count: int) -> range:
    if length <= 0 or count <= 0:
        return range(0, 0)
    if count >= length:
        return range(0, length)
    center = int(round(center_num / max(center_den, 1)))
    start = center - count // 2
    start = max(0, min(start, length - count))
    return range(start, start + count)


def adjacent_weight_mask(lower_width: int, upper_width: int, degree: int) -> np.ndarray:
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


def angle_normalize(theta: float) -> float:
    return ((theta + math.pi) % (2.0 * math.pi)) - math.pi


def pendulum_step(theta: float, theta_dot: float, action: float) -> tuple[float, float, float]:
    reward = -(angle_normalize(theta) ** 2 + 0.1 * theta_dot**2 + 0.001 * action**2)
    theta_dot += 0.05 * (-3.0 * 9.8 / 2.0 * math.sin(theta + math.pi) + 3.0 * action)
    theta_dot = float(np.clip(theta_dot, -8.0, 8.0))
    theta += theta_dot * 0.05
    return theta, theta_dot, float(reward)


def state_vec(theta: float, theta_dot: float) -> np.ndarray:
    return np.asarray([math.cos(theta), math.sin(theta), theta_dot / 8.0], dtype=np.float64)


def controller(theta: float, theta_dot: float, rng: np.random.Generator, noise: float) -> float:
    action = -2.0 * angle_normalize(theta) - 0.5 * theta_dot + rng.normal(0.0, noise)
    return float(np.clip(action, -2.0, 2.0))


def pendulum_rollout(steps: int, seed: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    theta = 0.1
    theta_dot = 0.0
    rows: list[dict[str, float]] = []
    for step in range(steps):
        action = controller(theta, theta_dot, rng, noise=0.1)
        reward_theta = theta
        reward_theta_dot = theta_dot
        rows.append(
            {
                "step": float(step),
                "cos_theta": float(math.cos(theta)),
                "sin_theta": float(math.sin(theta)),
                "theta_dot": float(theta_dot),
                "action": action,
                "reward": float(
                    -(angle_normalize(reward_theta) ** 2 + 0.1 * reward_theta_dot**2 + 0.001 * action**2)
                ),
            }
        )
        theta, theta_dot, _reward = pendulum_step(theta, theta_dot, action)
    return rows


def pendulum_dataset(episodes: int, steps: int, seed: int, discount: float) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    states = []
    actions = []
    next_states = []
    rewards = []
    for _episode in range(episodes):
        theta = float(rng.uniform(-math.pi, math.pi))
        theta_dot = float(rng.uniform(-1.0, 1.0))
        episode_rewards = []
        start = len(states)
        for _step in range(steps):
            action = controller(theta, theta_dot, rng, noise=0.35)
            states.append(state_vec(theta, theta_dot))
            actions.append([action / 2.0])
            theta, theta_dot, reward = pendulum_step(theta, theta_dot, action)
            next_states.append(state_vec(theta, theta_dot))
            episode_rewards.append(reward)
        running = 0.0
        for idx, reward in reversed(list(enumerate(episode_rewards))):
            running = reward + discount * running
            rewards.append((start + idx, running))
    returns = np.zeros((len(states), 1), dtype=np.float64)
    for idx, value in rewards:
        returns[idx, 0] = value
    max_abs_return = max(float(np.max(np.abs(returns))), 1.0)
    returns /= max_abs_return
    return {
        "states": np.asarray(states, dtype=np.float64),
        "actions": np.asarray(actions, dtype=np.float64),
        "next_states": np.asarray(next_states, dtype=np.float64),
        "returns": returns,
    }


def role_specs(hidden: int) -> dict[str, dict[str, list[int]]]:
    return {
        "encoder": {"widths": [STATE_SIZE, hidden, STATE_SIZE], "act_kinds": [0, 1, 0]},
        "decoder": {"widths": [STATE_SIZE, hidden, STATE_SIZE], "act_kinds": [0, 1, 0]},
        "transition": {"widths": [TRANSITION_INPUT_SIZE, hidden, STATE_SIZE], "act_kinds": [0, 1, 0]},
        "policy": {"widths": [ACTION_SIZE, hidden, STATE_SIZE], "act_kinds": [1, 0, 0]},
        "value": {"widths": [1, hidden, STATE_SIZE], "act_kinds": [1, 0, 0]},
    }


def solve_masked_readout(features: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = np.zeros(mask.shape, dtype=np.float64)
    bias = np.zeros(mask.shape[1], dtype=np.float64)
    for out_idx in range(mask.shape[1]):
        active = np.flatnonzero(mask[:, out_idx])
        if active.size == 0:
            bias[out_idx] = float(np.mean(targets[:, out_idx]))
            continue
        design = np.column_stack([features[:, active], np.ones(features.shape[0])])
        coeffs, *_ = np.linalg.lstsq(design, targets[:, out_idx], rcond=None)
        weights[active, out_idx] = coeffs[:-1]
        bias[out_idx] = coeffs[-1]
    return np.clip(weights, -1.0, 1.0), np.clip(bias, -1.0, 1.0)


def add_random_role_arrays(payload: dict[str, object], role: str, widths: list[int], degree: int, rng: np.random.Generator) -> None:
    for layer_idx, (lower_width, upper_width) in enumerate(zip(widths, widths[1:])):
        mask = adjacent_weight_mask(lower_width, upper_width, degree)
        weights = rng.normal(0.0, 0.05, size=(lower_width, upper_width)) * mask
        bias = rng.normal(0.0, 0.01, size=(upper_width,))
        payload[f"{role}_W{layer_idx}"] = weights.astype(np.float64)
        payload[f"{role}_b{layer_idx}"] = bias.astype(np.float64)
        payload[f"{role}_mask{layer_idx}"] = mask


def add_learned_role_arrays(
    payload: dict[str, object],
    role: str,
    widths: list[int],
    degree: int,
    inputs: np.ndarray,
    targets: np.ndarray,
    rng: np.random.Generator,
) -> float:
    mask0 = adjacent_weight_mask(widths[0], widths[1], degree)
    mask1 = adjacent_weight_mask(widths[1], widths[2], degree)
    w0 = rng.normal(0.0, 0.35, size=mask0.shape) * mask0
    b0 = rng.normal(0.0, 0.05, size=(widths[1],))
    hidden = np.maximum(inputs @ w0 + b0, 0.0)
    w1, b1 = solve_masked_readout(hidden, targets, mask1)
    prediction = hidden @ w1 + b1
    rmse = float(np.sqrt(np.mean((prediction - targets) ** 2)))
    payload[f"{role}_W0"] = w0.astype(np.float64)
    payload[f"{role}_b0"] = b0.astype(np.float64)
    payload[f"{role}_mask0"] = mask0
    payload[f"{role}_W1"] = w1.astype(np.float64)
    payload[f"{role}_b1"] = b1.astype(np.float64)
    payload[f"{role}_mask1"] = mask1
    return rmse


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/pendulum_online_ops/pendulum_online_ops.npz"))
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--train-steps", type=int, default=64)
    parser.add_argument("--discount", type=float, default=0.97)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-init", action="store_true")
    args = parser.parse_args()

    if args.hidden <= 0:
        raise SystemExit("--hidden must be positive")
    if args.degree <= 0:
        raise SystemExit("--degree must be positive")

    rng = np.random.default_rng(args.seed)
    roles = role_specs(args.hidden)
    data = pendulum_dataset(args.episodes, args.train_steps, args.seed, args.discount)
    role_data = {
        "encoder": (data["states"], data["states"]),
        "decoder": (data["states"], data["states"]),
        "transition": (np.column_stack([data["states"], data["actions"]]), data["next_states"]),
        "policy": (data["actions"], data["states"]),
        "value": (data["returns"], data["states"]),
    }
    fit_rmse: dict[str, float] = {}
    meta = {
        "format": "pendulum_online_ops_v1",
        "task_name": "pendulum",
        "artifact_source": "random_init" if args.random_init else "learned_pendulum_rollouts",
        "state_size": STATE_SIZE,
        "action_size": ACTION_SIZE,
        "transition_input_size": TRANSITION_INPUT_SIZE,
        "hidden": int(args.hidden),
        "training_samples": int(data["states"].shape[0]),
        "discount": float(args.discount),
        "locality": {"enabled": True, "degree": int(args.degree)},
        "roles": roles,
        "fit_rmse": fit_rmse,
        "ops": [],
        "sample_rollout": pendulum_rollout(args.steps, args.seed),
    }
    payload: dict[str, object] = {"meta_json": np.asarray(json.dumps(meta, indent=2))}
    for role, spec in roles.items():
        if args.random_init:
            add_random_role_arrays(payload, role, spec["widths"], args.degree, rng)
        else:
            inputs, targets = role_data[role]
            fit_rmse[role] = add_learned_role_arrays(payload, role, spec["widths"], args.degree, inputs, targets, rng)
    payload["meta_json"] = np.asarray(json.dumps(meta, indent=2))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **payload)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
