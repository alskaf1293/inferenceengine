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


def pendulum_rollout(steps: int, seed: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    theta = 0.1
    theta_dot = 0.0
    rows: list[dict[str, float]] = []
    for step in range(steps):
        action = float(np.clip(rng.normal(0.0, 0.5), -2.0, 2.0))
        reward = -(angle_normalize(theta) ** 2 + 0.1 * theta_dot**2 + 0.001 * action**2)
        rows.append(
            {
                "step": float(step),
                "cos_theta": float(math.cos(theta)),
                "sin_theta": float(math.sin(theta)),
                "theta_dot": float(theta_dot),
                "action": action,
                "reward": float(reward),
            }
        )
        theta_dot += 0.05 * (-3.0 * 9.8 / 2.0 * math.sin(theta + math.pi) + 3.0 * action)
        theta_dot = float(np.clip(theta_dot, -8.0, 8.0))
        theta += theta_dot * 0.05
    return rows


def role_specs(hidden: int) -> dict[str, dict[str, list[int]]]:
    return {
        "encoder": {"widths": [STATE_SIZE, hidden, STATE_SIZE], "act_kinds": [0, 1, 0]},
        "decoder": {"widths": [STATE_SIZE, hidden, STATE_SIZE], "act_kinds": [0, 1, 0]},
        "transition": {"widths": [TRANSITION_INPUT_SIZE, hidden, STATE_SIZE], "act_kinds": [0, 1, 0]},
        "policy": {"widths": [ACTION_SIZE, hidden, STATE_SIZE], "act_kinds": [1, 0, 0]},
        "value": {"widths": [1, hidden, STATE_SIZE], "act_kinds": [1, 0, 0]},
    }


def add_role_arrays(payload: dict[str, object], role: str, widths: list[int], degree: int, rng: np.random.Generator) -> None:
    for layer_idx, (lower_width, upper_width) in enumerate(zip(widths, widths[1:])):
        mask = adjacent_weight_mask(lower_width, upper_width, degree)
        weights = rng.normal(0.0, 0.05, size=(lower_width, upper_width)) * mask
        bias = rng.normal(0.0, 0.01, size=(upper_width,))
        payload[f"{role}_W{layer_idx}"] = weights.astype(np.float64)
        payload[f"{role}_b{layer_idx}"] = bias.astype(np.float64)
        payload[f"{role}_mask{layer_idx}"] = mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/pendulum_online_ops/pendulum_online_ops.npz"))
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.hidden <= 0:
        raise SystemExit("--hidden must be positive")
    if args.degree <= 0:
        raise SystemExit("--degree must be positive")

    rng = np.random.default_rng(args.seed)
    roles = role_specs(args.hidden)
    meta = {
        "format": "pendulum_online_ops_v1",
        "task_name": "pendulum",
        "state_size": STATE_SIZE,
        "action_size": ACTION_SIZE,
        "transition_input_size": TRANSITION_INPUT_SIZE,
        "hidden": int(args.hidden),
        "locality": {"enabled": True, "degree": int(args.degree)},
        "roles": roles,
        "ops": [],
        "sample_rollout": pendulum_rollout(args.steps, args.seed),
    }
    payload: dict[str, object] = {"meta_json": np.asarray(json.dumps(meta, indent=2))}
    for role, spec in roles.items():
        add_role_arrays(payload, role, spec["widths"], args.degree, rng)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **payload)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
