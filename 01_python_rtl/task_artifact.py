#!/usr/bin/env python3
"""Emit task artifacts for the local PC Python->RTL->GDS flow.

The shared contract is intentionally small:
task dynamics -> online batch-size-1 role training -> .npz roles/weights/masks.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    state_size: int
    action_size: int
    initial_state: Callable[[np.random.Generator], object]
    encode_state: Callable[[object], np.ndarray]
    controller: Callable[[object, np.random.Generator, float], np.ndarray]
    step: Callable[[object, np.ndarray], tuple[object, float, bool]]
    success_metric: Callable[[list[dict[str, float]]], dict[str, float]]
    fit_tolerance: float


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


def pendulum_initial(rng: np.random.Generator) -> tuple[float, float]:
    return float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(-1.0, 1.0))


def pendulum_encode(state: object) -> np.ndarray:
    theta, theta_dot = state  # type: ignore[misc]
    return np.asarray([math.cos(theta), math.sin(theta), theta_dot / 8.0], dtype=np.float64)


def pendulum_controller(state: object, rng: np.random.Generator, noise: float) -> np.ndarray:
    theta, theta_dot = state  # type: ignore[misc]
    energy = 0.5 * theta_dot**2 + 9.8 * (1.0 - math.cos(theta))
    action = -5.0 * theta_dot * math.cos(theta) * energy - 5.0 * angle_normalize(theta) + rng.normal(0.0, noise)
    return np.asarray([np.clip(action / 2.0, -1.0, 1.0)], dtype=np.float64)


def pendulum_step(state: object, action_vec: np.ndarray) -> tuple[object, float, bool]:
    theta, theta_dot = state  # type: ignore[misc]
    action = float(np.clip(action_vec[0] * 2.0, -2.0, 2.0))
    reward = -(angle_normalize(theta) ** 2 + 0.1 * theta_dot**2 + 0.001 * action**2)
    theta_dot += 0.05 * (-3.0 * 9.8 / 2.0 * math.sin(theta + math.pi) + 3.0 * action)
    theta_dot = float(np.clip(theta_dot, -8.0, 8.0))
    theta += theta_dot * 0.05
    return (theta, theta_dot), float(reward), False


def pendulum_success(rows: list[dict[str, float]]) -> dict[str, float]:
    last = rows[-1]
    return {
        "final_abs_angle": abs(angle_normalize(math.atan2(last["state_1"], last["state_0"]))),
        "final_abs_velocity": abs(last["state_2"] * 8.0),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
    }


def gym_pendulum_encode_obs(obs: np.ndarray) -> np.ndarray:
    return gym_pendulum_features(obs)


GYM_PENDULUM_POLICY_THETA = np.asarray(
    [
        0.3922878359872223,
        -1.8631360225691609,
        0.5699169474686392,
        0.31719718978795575,
        -9.203449622520154,
        0.47540150144012294,
        -0.4503737123205405,
        0.33604670704126943,
        0.3382038201237895,
        -3.6081232265979724,
        0.8400021059411512,
        0.07224936089165562,
        0.2543931607693374,
        0.487186315585446,
        -0.24752624829999137,
        1.9983709774652785,
    ],
    dtype=np.float64,
)


def gym_pendulum_features(obs: np.ndarray) -> np.ndarray:
    c = float(obs[0])
    s = float(obs[1])
    v = float(obs[2]) / 8.0
    return np.asarray(
        [
            c,
            s,
            v,
            1.0,
            c * v,
            s * v,
            c * c,
            s * s,
            v * v,
            c * s,
            c * c * v,
            s * s * v,
            c * v * v,
            s * v * v,
            c * c * c,
            s * s * s,
        ],
        dtype=np.float64,
    )


def gym_pendulum_controller(obs: np.ndarray, rng: np.random.Generator, noise: float) -> np.ndarray:
    action = float(np.tanh(GYM_PENDULUM_POLICY_THETA @ gym_pendulum_features(obs)))
    action += float(rng.normal(0.0, noise))
    return np.asarray([np.clip(action, -1.0, 1.0)], dtype=np.float64)


def gym_pendulum_rollout(steps: int, seed: int, noise: float) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
    try:
        import gymnasium as gym
    except ImportError as exc:
        raise SystemExit("pendulum_gym requires gymnasium; install it with `python3 -m pip install gymnasium`.") from exc

    env = gym.make("Pendulum-v1")
    rng = np.random.default_rng(seed)
    obs, _info = env.reset(seed=seed)
    rows: list[dict[str, float]] = []
    states = []
    actions = []
    next_states = []
    rewards = []
    dones = []
    for step_idx in range(steps):
        encoded = gym_pendulum_encode_obs(np.asarray(obs, dtype=np.float64))
        action = gym_pendulum_controller(np.asarray(obs, dtype=np.float64), rng, noise)
        next_obs, reward, terminated, truncated, _info = env.step(np.asarray([float(action[0] * 2.0)], dtype=np.float32))
        done = bool(terminated or truncated)
        next_encoded = gym_pendulum_encode_obs(np.asarray(next_obs, dtype=np.float64))
        theta = math.atan2(float(obs[1]), float(obs[0]))
        row = {
            "step": float(step_idx),
            "reward": float(reward),
            "done": float(done),
            "raw_cos": float(obs[0]),
            "raw_sin": float(obs[1]),
            "raw_theta": float(theta),
            "raw_theta_dot": float(obs[2]),
        }
        for idx, value in enumerate(encoded):
            row[f"state_{idx}"] = float(value)
        for idx, value in enumerate(action):
            row[f"action_{idx}"] = float(value)
        rows.append(row)
        states.append(encoded)
        actions.append(action)
        next_states.append(next_encoded)
        rewards.append(float(reward))
        dones.append(float(done))
        obs = env.reset(seed=seed + step_idx + 1)[0] if done else next_obs
    env.close()
    arrays = {
        "states": np.asarray(states, dtype=np.float64),
        "actions": np.asarray(actions, dtype=np.float64),
        "next_states": np.asarray(next_states, dtype=np.float64),
        "rewards": np.asarray(rewards, dtype=np.float64).reshape(-1, 1),
        "dones": np.asarray(dones, dtype=np.float64).reshape(-1, 1),
    }
    return rows, arrays


def gym_pendulum_success(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        "final_abs_angle": abs(angle_normalize(rows[-1]["raw_theta"])),
        "final_abs_velocity": abs(rows[-1]["raw_theta_dot"]),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
    }


def cartpole_initial(rng: np.random.Generator) -> tuple[float, float, float, float]:
    return tuple(float(v) for v in rng.uniform(-0.05, 0.05, size=4))  # type: ignore[return-value]


def cartpole_encode(state: object) -> np.ndarray:
    x, x_dot, theta, theta_dot = state  # type: ignore[misc]
    return np.asarray(
        [
            np.clip(x / 2.4, -1.0, 1.0),
            np.clip(x_dot / 3.0, -1.0, 1.0),
            np.clip(theta / 0.20943951, -1.0, 1.0),
            np.clip(theta_dot / 3.5, -1.0, 1.0),
        ],
        dtype=np.float64,
    )


def cartpole_controller(state: object, rng: np.random.Generator, noise: float) -> np.ndarray:
    _x, x_dot, theta, theta_dot = state  # type: ignore[misc]
    score = 1.8 * theta + 0.35 * theta_dot + 0.08 * x_dot + rng.normal(0.0, noise)
    action_idx = 1 if score >= 0.0 else 0
    action = np.zeros(2, dtype=np.float64)
    action[action_idx] = 1.0
    return action


def cartpole_step(state: object, action_vec: np.ndarray) -> tuple[object, float, bool]:
    x, x_dot, theta, theta_dot = state  # type: ignore[misc]
    action_idx = int(np.argmax(action_vec))
    force = 10.0 if action_idx == 1 else -10.0
    gravity = 9.8
    masscart = 1.0
    masspole = 0.1
    total_mass = masscart + masspole
    length = 0.5
    polemass_length = masspole * length
    tau = 0.02

    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    temp = (force + polemass_length * theta_dot**2 * sin_theta) / total_mass
    theta_acc = (gravity * sin_theta - cos_theta * temp) / (
        length * (4.0 / 3.0 - masspole * cos_theta**2 / total_mass)
    )
    x_acc = temp - polemass_length * theta_acc * cos_theta / total_mass
    x = x + tau * x_dot
    x_dot = x_dot + tau * x_acc
    theta = theta + tau * theta_dot
    theta_dot = theta_dot + tau * theta_acc
    done = bool(abs(x) > 2.4 or abs(theta) > 0.20943951)
    reward = 1.0 if not done else 0.0
    return (float(x), float(x_dot), float(theta), float(theta_dot)), reward, done


def cartpole_success(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        "survival_steps": float(sum(1 for row in rows if row["done"] < 0.5)),
        "final_abs_position": abs(rows[-1]["raw_x"]),
        "final_abs_angle": abs(rows[-1]["raw_theta"]),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
    }


def mountaincar_initial(rng: np.random.Generator) -> tuple[float, float]:
    return float(rng.uniform(-0.6, -0.4)), 0.0


def mountaincar_encode(state: object) -> np.ndarray:
    position, velocity = state  # type: ignore[misc]
    return np.asarray([position / 1.2, velocity / 0.07], dtype=np.float64)


def mountaincar_controller(state: object, rng: np.random.Generator, noise: float) -> np.ndarray:
    _position, velocity = state  # type: ignore[misc]
    action = (1.0 if velocity >= 0.0 else -1.0) + rng.normal(0.0, noise)
    return np.asarray([np.clip(action, -1.0, 1.0)], dtype=np.float64)


def mountaincar_step(state: object, action_vec: np.ndarray) -> tuple[object, float, bool]:
    position, velocity = state  # type: ignore[misc]
    action = float(np.clip(action_vec[0], -1.0, 1.0))
    velocity += action * 0.0015 - 0.0025 * math.cos(3.0 * position)
    velocity = float(np.clip(velocity, -0.07, 0.07))
    position += velocity
    position = float(np.clip(position, -1.2, 0.6))
    if position <= -1.2 and velocity < 0.0:
        velocity = 0.0
    done = position >= 0.45
    reward = (100.0 if done else 0.0) - 0.1 * action * action
    return (position, velocity), float(reward), done


def mountaincar_success(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        "final_position": rows[-1]["raw_position"],
        "max_position": max(row["raw_position"] for row in rows),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
        "reached_goal": float(any(row["done"] > 0.5 for row in rows)),
    }


def acrobot_initial(rng: np.random.Generator) -> tuple[float, float, float, float]:
    return (
        float(rng.uniform(-0.1, 0.1)),
        float(rng.uniform(-0.1, 0.1)),
        float(rng.uniform(-0.05, 0.05)),
        float(rng.uniform(-0.05, 0.05)),
    )


def acrobot_encode(state: object) -> np.ndarray:
    theta1, theta2, dtheta1, dtheta2 = state  # type: ignore[misc]
    return np.asarray(
        [
            math.cos(theta1),
            math.sin(theta1),
            math.cos(theta2),
            math.sin(theta2),
            np.clip(dtheta1 / 4.0, -1.0, 1.0),
            np.clip(dtheta2 / 9.0, -1.0, 1.0),
        ],
        dtype=np.float64,
    )


def acrobot_controller(state: object, rng: np.random.Generator, noise: float) -> np.ndarray:
    _theta1, _theta2, dtheta1, dtheta2 = state  # type: ignore[misc]
    score = dtheta1 + dtheta2 + rng.normal(0.0, noise)
    action_idx = 2 if score >= 0.15 else 0 if score <= -0.15 else 1
    action = np.zeros(3, dtype=np.float64)
    action[action_idx] = 1.0
    return action


def acrobot_step(state: object, action_vec: np.ndarray) -> tuple[object, float, bool]:
    theta1, theta2, dtheta1, dtheta2 = state  # type: ignore[misc]
    torque = float(int(np.argmax(action_vec)) - 1)
    dt = 0.05
    dtheta2 += dt * (torque - 0.25 * math.sin(theta2) - 0.05 * dtheta2)
    dtheta1 += dt * (-0.45 * math.sin(theta1) + 0.12 * dtheta2 - 0.04 * dtheta1)
    dtheta1 = float(np.clip(dtheta1, -4.0, 4.0))
    dtheta2 = float(np.clip(dtheta2, -9.0, 9.0))
    theta1 = angle_normalize(theta1 + dt * dtheta1)
    theta2 = angle_normalize(theta2 + dt * dtheta2)
    tip_height = -math.cos(theta1) - math.cos(theta1 + theta2)
    done = tip_height > 1.0
    reward = 0.0 if done else -1.0
    return (theta1, theta2, dtheta1, dtheta2), reward, done


def acrobot_success(rows: list[dict[str, float]]) -> dict[str, float]:
    tip_heights = [
        -row["state_0"] - (row["state_0"] * row["state_2"] - row["state_1"] * row["state_3"])
        for row in rows
    ]
    return {
        "max_tip_height": float(max(tip_heights)),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
        "reached_height": float(any(row["done"] > 0.5 for row in rows)),
    }


def lunar_initial(rng: np.random.Generator) -> tuple[float, float, float, float, float, float, float, float]:
    return (
        float(rng.uniform(-0.2, 0.2)),
        float(rng.uniform(0.8, 1.2)),
        float(rng.uniform(-0.1, 0.1)),
        float(rng.uniform(-0.15, 0.0)),
        float(rng.uniform(-0.08, 0.08)),
        float(rng.uniform(-0.05, 0.05)),
        0.0,
        0.0,
    )


def lunar_encode(state: object) -> np.ndarray:
    x, y, vx, vy, angle, angular_v, left_contact, right_contact = state  # type: ignore[misc]
    return np.asarray(
        [
            np.clip(x, -1.0, 1.0),
            np.clip(y, -1.0, 1.0),
            np.clip(vx, -1.0, 1.0),
            np.clip(vy, -1.0, 1.0),
            np.clip(angle, -1.0, 1.0),
            np.clip(angular_v, -1.0, 1.0),
            left_contact,
            right_contact,
        ],
        dtype=np.float64,
    )


def lunar_controller(state: object, rng: np.random.Generator, noise: float) -> np.ndarray:
    x, y, vx, vy, angle, angular_v, _left_contact, _right_contact = state  # type: ignore[misc]
    main = 0.55 + 0.75 * max(0.0, -vy) + 0.25 * max(0.0, y - 0.15)
    side = -0.9 * x - 0.35 * vx - 0.55 * angle - 0.18 * angular_v
    action = np.asarray([main, side], dtype=np.float64) + rng.normal(0.0, noise, size=2)
    return np.clip(action, -1.0, 1.0)


def lunar_step(state: object, action_vec: np.ndarray) -> tuple[object, float, bool]:
    x, y, vx, vy, angle, angular_v, _left_contact, _right_contact = state  # type: ignore[misc]
    main = float(np.clip(action_vec[0], 0.0, 1.0))
    side = float(np.clip(action_vec[1], -1.0, 1.0))
    dt = 0.05
    vx += dt * (0.22 * side - 0.05 * vx)
    vy += dt * (0.55 * main - 0.35 - 0.04 * vy)
    angular_v += dt * (-0.35 * side - 0.18 * angle - 0.05 * angular_v)
    x += dt * vx
    y += dt * vy
    angle += dt * angular_v
    landed = y <= 0.0 and abs(x) < 0.12 and abs(vx) < 0.12 and abs(vy) < 0.18 and abs(angle) < 0.15
    crashed = y <= -0.1 or abs(x) > 1.2 or abs(angle) > 1.2
    left_contact = 1.0 if y <= 0.0 and abs(angle) < 0.25 else 0.0
    right_contact = left_contact
    reward = -(abs(x) + abs(y) + 0.3 * abs(vx) + 0.3 * abs(vy) + 0.2 * abs(angle))
    if landed:
        reward += 10.0
    if crashed:
        reward -= 10.0
    done = landed or crashed
    return (
        float(x),
        float(max(y, -0.2)),
        float(np.clip(vx, -1.0, 1.0)),
        float(np.clip(vy, -1.0, 1.0)),
        float(np.clip(angle, -1.5, 1.5)),
        float(np.clip(angular_v, -1.5, 1.5)),
        left_contact,
        right_contact,
    ), float(reward), bool(done)


def lunar_success(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        "final_height": rows[-1]["state_1"],
        "final_abs_x": abs(rows[-1]["state_0"]),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
        "landed_or_terminal": float(any(row["done"] > 0.5 for row in rows)),
    }


def reacher_initial(rng: np.random.Generator) -> tuple[float, float, float, float, float, float]:
    target_angle = float(rng.uniform(-math.pi, math.pi))
    target_radius = float(rng.uniform(0.35, 0.75))
    return (
        float(rng.uniform(-math.pi, math.pi)),
        float(rng.uniform(-math.pi, math.pi)),
        0.0,
        0.0,
        target_radius * math.cos(target_angle),
        target_radius * math.sin(target_angle),
    )


def reacher_tip(theta1: float, theta2: float) -> tuple[float, float]:
    return (
        0.5 * math.cos(theta1) + 0.5 * math.cos(theta1 + theta2),
        0.5 * math.sin(theta1) + 0.5 * math.sin(theta1 + theta2),
    )


def reacher_encode(state: object) -> np.ndarray:
    theta1, theta2, dtheta1, dtheta2, target_x, target_y = state  # type: ignore[misc]
    tip_x, tip_y = reacher_tip(theta1, theta2)
    return np.asarray(
        [
            math.cos(theta1),
            math.sin(theta1),
            math.cos(theta2),
            math.sin(theta2),
            np.clip(target_x - tip_x, -1.0, 1.0),
            np.clip(target_y - tip_y, -1.0, 1.0),
        ],
        dtype=np.float64,
    )


def reacher_controller(state: object, rng: np.random.Generator, noise: float) -> np.ndarray:
    theta1, theta2, dtheta1, dtheta2, target_x, target_y = state  # type: ignore[misc]
    tip_x, tip_y = reacher_tip(theta1, theta2)
    error_angle = math.atan2(target_y - tip_y, target_x - tip_x)
    action = np.asarray(
        [
            0.7 * angle_normalize(error_angle - theta1) - 0.15 * dtheta1,
            0.45 * angle_normalize(error_angle - theta1 - theta2) - 0.12 * dtheta2,
        ],
        dtype=np.float64,
    )
    action += rng.normal(0.0, noise, size=2)
    return np.clip(action, -1.0, 1.0)


def reacher_step(state: object, action_vec: np.ndarray) -> tuple[object, float, bool]:
    theta1, theta2, dtheta1, dtheta2, target_x, target_y = state  # type: ignore[misc]
    action = np.clip(action_vec, -1.0, 1.0)
    dt = 0.05
    dtheta1 = float(np.clip(0.94 * dtheta1 + dt * action[0], -3.0, 3.0))
    dtheta2 = float(np.clip(0.94 * dtheta2 + dt * action[1], -3.0, 3.0))
    theta1 = angle_normalize(theta1 + dt * dtheta1)
    theta2 = angle_normalize(theta2 + dt * dtheta2)
    tip_x, tip_y = reacher_tip(theta1, theta2)
    dist = math.hypot(target_x - tip_x, target_y - tip_y)
    reward = -dist - 0.01 * float(np.sum(action * action))
    done = dist < 0.04
    return (theta1, theta2, dtheta1, dtheta2, target_x, target_y), float(reward), done


def reacher_success(rows: list[dict[str, float]]) -> dict[str, float]:
    distances = [math.hypot(row["state_4"], row["state_5"]) for row in rows]
    return {
        "final_distance": float(distances[-1]),
        "min_distance": float(min(distances)),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
        "reached_target": float(any(row["done"] > 0.5 for row in rows)),
    }


TASKS: dict[str, TaskSpec] = {
    "acrobot": TaskSpec(
        name="acrobot",
        state_size=6,
        action_size=3,
        initial_state=acrobot_initial,
        encode_state=acrobot_encode,
        controller=acrobot_controller,
        step=acrobot_step,
        success_metric=acrobot_success,
        fit_tolerance=0.8,
    ),
    "cartpole": TaskSpec(
        name="cartpole",
        state_size=4,
        action_size=2,
        initial_state=cartpole_initial,
        encode_state=cartpole_encode,
        controller=cartpole_controller,
        step=cartpole_step,
        success_metric=cartpole_success,
        fit_tolerance=0.75,
    ),
    "pendulum": TaskSpec(
        name="pendulum",
        state_size=3,
        action_size=1,
        initial_state=pendulum_initial,
        encode_state=pendulum_encode,
        controller=pendulum_controller,
        step=pendulum_step,
        success_metric=pendulum_success,
        fit_tolerance=0.75,
    ),
    "pendulum_gym": TaskSpec(
        name="pendulum_gym",
        state_size=16,
        action_size=1,
        initial_state=pendulum_initial,
        encode_state=pendulum_encode,
        controller=pendulum_controller,
        step=pendulum_step,
        success_metric=gym_pendulum_success,
        fit_tolerance=0.75,
    ),
    "mountaincar_continuous": TaskSpec(
        name="mountaincar_continuous",
        state_size=2,
        action_size=1,
        initial_state=mountaincar_initial,
        encode_state=mountaincar_encode,
        controller=mountaincar_controller,
        step=mountaincar_step,
        success_metric=mountaincar_success,
        fit_tolerance=0.45,
    ),
    "lunarlander_continuous": TaskSpec(
        name="lunarlander_continuous",
        state_size=8,
        action_size=2,
        initial_state=lunar_initial,
        encode_state=lunar_encode,
        controller=lunar_controller,
        step=lunar_step,
        success_metric=lunar_success,
        fit_tolerance=0.8,
    ),
    "reacher": TaskSpec(
        name="reacher",
        state_size=6,
        action_size=2,
        initial_state=reacher_initial,
        encode_state=reacher_encode,
        controller=reacher_controller,
        step=reacher_step,
        success_metric=reacher_success,
        fit_tolerance=0.8,
    ),
}

TASK_ORDER = [
    "cartpole",
    "pendulum",
    "pendulum_gym",
    "mountaincar_continuous",
    "acrobot",
    "lunarlander_continuous",
    "reacher",
]


def role_specs(task: TaskSpec, hidden: int) -> dict[str, dict[str, list[int]]]:
    transition_input = task.state_size + task.action_size
    return {
        "encoder": {"widths": [task.state_size, hidden, task.state_size], "act_kinds": [0, 1, 0]},
        "decoder": {"widths": [task.state_size, hidden, task.state_size], "act_kinds": [0, 1, 0]},
        "transition": {"widths": [transition_input, hidden, task.state_size], "act_kinds": [0, 1, 0]},
        "policy": {"widths": [task.state_size, hidden, task.action_size], "act_kinds": [0, 1, 0]},
        "value": {"widths": [task.state_size, hidden, 1], "act_kinds": [0, 1, 0]},
    }


def rollout(task: TaskSpec, steps: int, seed: int, noise: float) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
    if task.name == "pendulum_gym":
        return gym_pendulum_rollout(steps, seed, noise)

    rng = np.random.default_rng(seed)
    state = task.initial_state(rng)
    rows: list[dict[str, float]] = []
    states = []
    actions = []
    next_states = []
    rewards = []
    dones = []
    for step_idx in range(steps):
        encoded = task.encode_state(state)
        action = task.controller(state, rng, noise)
        next_state, reward, done = task.step(state, action)
        next_encoded = task.encode_state(next_state)
        row = {
            "step": float(step_idx),
            "reward": float(reward),
            "done": float(done),
        }
        for idx, value in enumerate(encoded):
            row[f"state_{idx}"] = float(value)
        for idx, value in enumerate(action):
            row[f"action_{idx}"] = float(value)
        if task.name == "cartpole":
            row["raw_x"] = float(next_state[0])  # type: ignore[index]
            row["raw_x_dot"] = float(next_state[1])  # type: ignore[index]
            row["raw_theta"] = float(next_state[2])  # type: ignore[index]
            row["raw_theta_dot"] = float(next_state[3])  # type: ignore[index]
        if task.name == "mountaincar_continuous":
            row["raw_position"] = float(next_state[0])  # type: ignore[index]
            row["raw_velocity"] = float(next_state[1])  # type: ignore[index]
        rows.append(row)
        states.append(encoded)
        actions.append(action)
        next_states.append(next_encoded)
        rewards.append(float(reward))
        dones.append(float(done))
        state = task.initial_state(rng) if done else next_state
    arrays = {
        "states": np.asarray(states, dtype=np.float64),
        "actions": np.asarray(actions, dtype=np.float64),
        "next_states": np.asarray(next_states, dtype=np.float64),
        "rewards": np.asarray(rewards, dtype=np.float64).reshape(-1, 1),
        "dones": np.asarray(dones, dtype=np.float64).reshape(-1, 1),
    }
    return rows, arrays


def build_dataset(task: TaskSpec, episodes: int, steps: int, seed: int, discount: float, noise: float) -> dict[str, np.ndarray]:
    all_states = []
    all_actions = []
    all_next_states = []
    all_returns = []
    all_rewards = []
    all_dones = []
    for episode in range(episodes):
        _rows, arrays = rollout(task, steps, seed + episode, noise=noise)
        rewards = arrays["rewards"].reshape(-1)
        returns = np.zeros_like(rewards)
        running = 0.0
        for idx in range(len(rewards) - 1, -1, -1):
            running = float(rewards[idx]) + discount * running
            returns[idx] = running
        all_states.append(arrays["states"])
        all_actions.append(arrays["actions"])
        all_next_states.append(arrays["next_states"])
        all_rewards.append(arrays["rewards"])
        all_returns.append(returns.reshape(-1, 1))
        all_dones.append(arrays["dones"])
    returns = np.vstack(all_returns)
    returns /= max(float(np.max(np.abs(returns))), 1.0)
    return {
        "states": np.vstack(all_states),
        "actions": np.vstack(all_actions),
        "next_states": np.vstack(all_next_states),
        "returns": returns,
        "rewards": np.vstack(all_rewards),
        "dones": np.vstack(all_dones),
    }


def action_from_policy_vector(task: TaskSpec, state: object, theta: np.ndarray) -> np.ndarray:
    features = np.append(task.encode_state(state), 1.0)
    weights = theta.reshape(task.action_size, task.state_size + 1)
    raw = weights @ features
    if task.name in {"cartpole", "acrobot"}:
        action = np.zeros(task.action_size, dtype=np.float64)
        action[int(np.argmax(raw))] = 1.0
        return action
    return np.tanh(raw)


def policy_episode(task: TaskSpec, theta: np.ndarray, steps: int, seed: int) -> tuple[float, list[dict[str, float]]]:
    rng = np.random.default_rng(seed)
    state = task.initial_state(rng)
    rows: list[dict[str, float]] = []
    total_reward = 0.0
    for step_idx in range(steps):
        encoded = task.encode_state(state)
        action = solve_action(task, state, theta)
        next_state, reward, done = task.step(state, action)
        total_reward += reward
        row = {"step": float(step_idx), "reward": float(reward), "done": float(done)}
        for idx, value in enumerate(encoded):
            row[f"state_{idx}"] = float(value)
        for idx, value in enumerate(action):
            row[f"action_{idx}"] = float(value)
        if task.name == "cartpole":
            row["raw_x"] = float(next_state[0])  # type: ignore[index]
            row["raw_theta"] = float(next_state[2])  # type: ignore[index]
        if task.name == "mountaincar_continuous":
            row["raw_position"] = float(next_state[0])  # type: ignore[index]
        rows.append(row)
        state = next_state
        if done:
            break
    return float(total_reward), rows


def evaluate_policy(task: TaskSpec, theta: np.ndarray, episodes: int, steps: int, seed: int) -> dict[str, object]:
    rewards = []
    all_rows: list[dict[str, float]] = []
    for episode in range(episodes):
        reward, rows = policy_episode(task, theta, steps, seed + episode)
        rewards.append(reward)
        all_rows.extend(rows)
    return {
        "mean_return": float(np.mean(rewards)),
        "best_return": float(np.max(rewards)),
        "worst_return": float(np.min(rewards)),
        "task_metric": task.success_metric(all_rows),
    }


def seed_policy_from_controller(task: TaskSpec, samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    features = []
    actions = []
    for idx in range(samples):
        state = task.initial_state(rng)
        for _step in range(8):
            features.append(np.append(task.encode_state(state), 1.0))
            action = task.controller(state, rng, noise=0.0)
            actions.append(action)
            state, _reward, done = task.step(state, action)
            if done:
                state = task.initial_state(rng)
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(actions, dtype=np.float64)
    weights, *_ = np.linalg.lstsq(x, y, rcond=None)
    return weights.T.reshape(-1)


SOLVE_THRESHOLDS = {
    "cartpole": 0.95,
    "pendulum": 0.35,
    "mountaincar_continuous": 1.0,
    "acrobot": 1.0,
    "lunarlander_continuous": -0.75,
    "reacher": 0.08,
}


def solve_policy_dim(task: TaskSpec) -> int:
    if task.name == "pendulum":
        return 3
    if task.name == "lunarlander_continuous":
        return 7
    if task.name == "reacher":
        return 4
    if task.name == "mountaincar_continuous":
        return 1
    return task.action_size * (task.state_size + 1)


def solve_seed_policy(task: TaskSpec, seed: int, population: int) -> np.ndarray:
    if task.name == "pendulum":
        return np.asarray([5.0, 5.0, 0.0], dtype=np.float64)
    if task.name == "lunarlander_continuous":
        return np.asarray([0.6, -0.5, 1.3, -0.9, -0.35, -0.55, -0.18], dtype=np.float64)
    if task.name == "reacher":
        return np.asarray([0.7, 0.45, 0.15, 0.12], dtype=np.float64)
    if task.name == "mountaincar_continuous":
        return np.asarray([0.0], dtype=np.float64)
    return seed_policy_from_controller(task, samples=max(32, population), seed=seed)


def solve_action(task: TaskSpec, state: object, theta: np.ndarray) -> np.ndarray:
    if task.name == "pendulum":
        angle, velocity = state  # type: ignore[misc]
        k_energy, k_angle, k_vel = theta
        energy = 0.5 * velocity**2 + 9.8 * (1.0 - math.cos(angle))
        torque = -k_energy * velocity * math.cos(angle) * energy - k_angle * angle_normalize(angle) - k_vel * velocity
        return np.asarray([np.clip(torque / 2.0, -1.0, 1.0)], dtype=np.float64)
    if task.name == "lunarlander_continuous":
        x, y, vx, vy, angle, angular_v, _left_contact, _right_contact = state  # type: ignore[misc]
        base, ky, kvy, sx, svx, sangle, sav = theta
        main = base + ky * y + kvy * (-vy)
        side = sx * x + svx * vx + sangle * angle + sav * angular_v
        return np.asarray([np.clip(main, -1.0, 1.0), np.clip(side, -1.0, 1.0)], dtype=np.float64)
    if task.name == "reacher":
        theta1, theta2, dtheta1, dtheta2, target_x, target_y = state  # type: ignore[misc]
        k1, k2, d1, d2 = theta
        tip_x, tip_y = reacher_tip(theta1, theta2)
        error_angle = math.atan2(target_y - tip_y, target_x - tip_x)
        return np.asarray(
            [
                np.clip(k1 * angle_normalize(error_angle - theta1) - d1 * dtheta1, -1.0, 1.0),
                np.clip(k2 * angle_normalize(error_angle - theta1 - theta2) - d2 * dtheta2, -1.0, 1.0),
            ],
            dtype=np.float64,
        )
    if task.name == "mountaincar_continuous":
        _position, velocity = state  # type: ignore[misc]
        return np.asarray([1.0 if velocity >= float(theta[0]) else -1.0], dtype=np.float64)
    return action_from_policy_vector(task, state, theta)


def solve_status(task: TaskSpec, final: dict[str, object]) -> tuple[str, str, float, float]:
    metric = final["task_metric"]
    assert isinstance(metric, dict)
    if task.name == "cartpole":
        value = float(metric["mean_reward"])
        return ("pass" if value >= SOLVE_THRESHOLDS[task.name] else "fail", "mean_return_per_step", value, SOLVE_THRESHOLDS[task.name])
    if task.name == "pendulum":
        value = float(metric["final_abs_angle"])
        return ("pass" if value <= SOLVE_THRESHOLDS[task.name] else "fail", "final_abs_angle", value, SOLVE_THRESHOLDS[task.name])
    if task.name == "mountaincar_continuous":
        value = float(metric["reached_goal"])
        return ("pass" if value >= SOLVE_THRESHOLDS[task.name] else "fail", "reached_goal", value, SOLVE_THRESHOLDS[task.name])
    if task.name == "acrobot":
        value = float(metric["reached_height"])
        return ("pass" if value >= SOLVE_THRESHOLDS[task.name] else "fail", "reached_height", value, SOLVE_THRESHOLDS[task.name])
    if task.name == "lunarlander_continuous":
        value = float(metric["mean_reward"])
        return ("pass" if value >= SOLVE_THRESHOLDS[task.name] else "fail", "mean_return_per_step", value, SOLVE_THRESHOLDS[task.name])
    if task.name == "reacher":
        value = float(metric["min_distance"])
        return ("pass" if value <= SOLVE_THRESHOLDS[task.name] else "fail", "min_distance", value, SOLVE_THRESHOLDS[task.name])
    raise ValueError(f"unknown solve task: {task.name}")


def solve_task(task_name: str, args: argparse.Namespace) -> dict[str, object]:
    task = TASKS[task_name]
    if task.name == "pendulum_gym":
        raise SystemExit("pendulum_gym uses real Gymnasium rollouts; --solve is only wired for the built-in toy dynamics.")
    rng = np.random.default_rng(args.seed)
    dim = solve_policy_dim(task)
    mean = solve_seed_policy(task, args.seed, args.solve_population)
    sigma = np.full(dim, args.solve_sigma, dtype=np.float64)
    baseline = evaluate_policy(task, mean, args.solve_eval_episodes, args.steps, args.seed)
    history = []
    best_theta = mean.copy()
    best_score = float(baseline["mean_return"])
    elite_count = max(2, int(args.solve_population * args.solve_elite_frac))

    for iteration in range(args.solve_iters):
        candidates = rng.normal(mean, sigma, size=(args.solve_population, dim))
        candidates[0] = mean
        scores = np.asarray(
            [
                float(evaluate_policy(task, candidate, args.solve_eval_episodes, args.steps, args.seed + 1000 * iteration)["mean_return"])
                for candidate in candidates
            ],
            dtype=np.float64,
        )
        order = np.argsort(scores)[::-1]
        elites = candidates[order[:elite_count]]
        mean = np.mean(elites, axis=0)
        sigma = np.maximum(np.std(elites, axis=0), 0.05)
        if float(scores[order[0]]) > best_score:
            best_score = float(scores[order[0]])
            best_theta = candidates[order[0]].copy()
        history.append({"iteration": iteration, "best_mean_return": float(scores[order[0]]), "elite_mean_return": float(np.mean(scores[order[:elite_count]]))})

    final = evaluate_policy(task, best_theta, args.solve_eval_episodes, args.steps, args.seed + 9999)
    mean_per_step = float(final["mean_return"]) / float(args.steps)
    status, criterion, criterion_value, threshold = solve_status(task, final)
    summary = {
        "status": status,
        "task": task.name,
        "criterion": criterion,
        "threshold": threshold,
        "criterion_value": criterion_value,
        "baseline_mean_return_per_step": float(baseline["mean_return"]) / float(args.steps),
        "final_mean_return_per_step": mean_per_step,
        "final": final,
        "online_learning": {
            "outer_loop": "cross_entropy_episode_return_search",
            "policy": "task_parameterized_state_to_action",
            "episodes_per_candidate": args.solve_eval_episodes,
        },
        "history": history,
    }
    out = ROOT / "runs" / f"{task.name}_online_ops" / f"{task.name}_solve.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    return summary


def forward(inputs: np.ndarray, w0: np.ndarray, b0: np.ndarray, w1: np.ndarray, b1: np.ndarray) -> np.ndarray:
    hidden = np.maximum(inputs @ w0 + b0, 0.0)
    return hidden @ w1 + b1


def rmse(inputs: np.ndarray, targets: np.ndarray, w0: np.ndarray, b0: np.ndarray, w1: np.ndarray, b1: np.ndarray) -> float:
    return float(np.sqrt(np.mean((forward(inputs, w0, b0, w1, b1) - targets) ** 2)))


def train_online_role(
    payload: dict[str, object],
    role: str,
    widths: list[int],
    degree: int,
    inputs: np.ndarray,
    targets: np.ndarray,
    rng: np.random.Generator,
    *,
    epochs: int,
    lr: float,
) -> dict[str, float]:
    mask0 = adjacent_weight_mask(widths[0], widths[1], degree)
    mask1 = adjacent_weight_mask(widths[1], widths[2], degree)
    w0 = rng.normal(0.0, 0.25, size=mask0.shape) * mask0
    b0 = rng.normal(0.0, 0.02, size=(widths[1],))
    w1 = rng.normal(0.0, 0.25, size=mask1.shape) * mask1
    b1 = np.zeros(widths[2], dtype=np.float64)
    initial = rmse(inputs, targets, w0, b0, w1, b1)
    samples = inputs.shape[0]
    for _epoch in range(epochs):
        for sample_idx in rng.permutation(samples):
            x = inputs[sample_idx]
            y = targets[sample_idx]
            pre = x @ w0 + b0
            hidden = np.maximum(pre, 0.0)
            pred = hidden @ w1 + b1
            err = pred - y
            grad_w1 = np.outer(hidden, err) * mask1
            grad_b1 = err
            back = (err @ w1.T) * (pre > 0.0)
            grad_w0 = np.outer(x, back) * mask0
            w1 = np.clip(w1 - lr * grad_w1, -1.0, 1.0) * mask1
            b1 = np.clip(b1 - lr * grad_b1, -1.0, 1.0)
            w0 = np.clip(w0 - lr * grad_w0, -1.0, 1.0) * mask0
            b0 = np.clip(b0 - lr * back, -1.0, 1.0)
    final = rmse(inputs, targets, w0, b0, w1, b1)
    payload[f"{role}_W0"] = w0.astype(np.float64)
    payload[f"{role}_b0"] = b0.astype(np.float64)
    payload[f"{role}_mask0"] = mask0
    payload[f"{role}_W1"] = w1.astype(np.float64)
    payload[f"{role}_b1"] = b1.astype(np.float64)
    payload[f"{role}_mask1"] = mask1
    return {
        "initial_rmse": initial,
        "final_rmse": final,
        "improvement": initial - final,
        "convergence_ratio": final / max(initial, 1e-12),
    }


def role_training_data(task: TaskSpec, data: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    states = data["states"]
    actions = data["actions"]
    return {
        "encoder": (states, states),
        "decoder": (states, states),
        "transition": (np.column_stack([states, actions]), data["next_states"]),
        "policy": (states, actions),
        "value": (states, data["returns"]),
    }


def q4_10_int(value: float) -> int:
    return int(np.clip(np.rint(float(value) * 1024.0), -(1 << 13), (1 << 13) - 1))


def load_tb_gen_module():
    import importlib.util

    path = ROOT / "02_scripts" / "tb_gen.py"
    spec = importlib.util.spec_from_file_location("task_artifact_tb_gen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def role_manifest_from_payload(payload: dict[str, object], role: str, spec: dict[str, list[int]]) -> dict[str, object]:
    widths = spec["widths"]
    pairs = []
    for idx in range(len(widths) - 1):
        mask = np.asarray(payload[f"{role}_mask{idx}"], dtype=np.float64)
        weights = np.asarray(payload[f"{role}_W{idx}"], dtype=np.float64)
        edges = [
            {"lower": int(lower), "upper": int(upper), "weight_q": q4_10_int(weights[lower, upper])}
            for lower, upper in zip(*np.nonzero(mask))
        ]
        possible = widths[idx] * widths[idx + 1]
        pairs.append(
            {
                "from_layer": idx,
                "to_layer": idx + 1,
                "lower_width": widths[idx],
                "upper_width": widths[idx + 1],
                "active_edges": len(edges),
                "possible_edges": possible,
                "edges": edges,
            }
        )
    bias_arrays = [np.asarray(payload[f"{role}_b{idx}"], dtype=np.float64) for idx in range(len(widths) - 1)]
    bias_arrays.append(np.zeros(widths[-1], dtype=np.float64))
    return {
        "widths": widths,
        "layers": len(widths),
        "networks": 1,
        "act_kinds": spec["act_kinds"],
        "layer_pairs": pairs,
        "init_bias_q": [[q4_10_int(value) for value in bias] for bias in bias_arrays],
    }


def evaluate_gym_pendulum_pc_policy(
    payload: dict[str, object],
    roles: dict[str, dict[str, list[int]]],
    *,
    episodes: int,
    steps: int,
    seed: int,
    ticks: int,
    gamma: float,
) -> dict[str, object]:
    try:
        import gymnasium as gym
    except ImportError as exc:
        raise SystemExit("pendulum_gym policy evaluation requires gymnasium.") from exc

    tb_gen = load_tb_gen_module()
    policy_manifest = role_manifest_from_payload(payload, "policy", roles["policy"])
    output_layer = len(roles["policy"]["widths"]) - 1
    gamma_q = q4_10_int(gamma)
    returns = []
    for episode in range(episodes):
        env = gym.make("Pendulum-v1")
        obs, _info = env.reset(seed=seed + episode)
        total = 0.0
        for _step in range(steps):
            encoded = gym_pendulum_encode_obs(np.asarray(obs, dtype=np.float64))
            x_trace, *_ = tb_gen.simulate(
                policy_manifest,
                ticks=ticks,
                act_kind=1,
                gamma_q=gamma_q,
                alpha_q=0,
                learn=False,
                initial_x_q={0: [q4_10_int(value) for value in encoded]},
            )
            action = np.asarray([np.clip(x_trace[-1][output_layer][0] / 1024.0, -1.0, 1.0)], dtype=np.float64)
            obs, reward, terminated, truncated, _info = env.step(np.asarray([float(action[0] * 2.0)], dtype=np.float32))
            total += float(reward)
            if terminated or truncated:
                break
        env.close()
        returns.append(total)
    return {
        "episodes": episodes,
        "steps": steps,
        "policy_ticks": ticks,
        "policy_gamma": gamma,
        "mean_return": float(np.mean(returns)),
        "best_return": float(np.max(returns)),
        "worst_return": float(np.min(returns)),
    }


def evaluate_gym_pendulum_controller(*, episodes: int, steps: int, seed: int) -> dict[str, object]:
    try:
        import gymnasium as gym
    except ImportError as exc:
        raise SystemExit("pendulum_gym controller evaluation requires gymnasium.") from exc

    rng = np.random.default_rng(seed)
    returns = []
    for episode in range(episodes):
        env = gym.make("Pendulum-v1")
        obs, _info = env.reset(seed=seed + episode)
        total = 0.0
        for _step in range(steps):
            action = gym_pendulum_controller(np.asarray(obs, dtype=np.float64), rng, noise=0.0)
            obs, reward, terminated, truncated, _info = env.step(np.asarray([float(action[0] * 2.0)], dtype=np.float32))
            total += float(reward)
            if terminated or truncated:
                break
        env.close()
        returns.append(total)
    return {
        "episodes": episodes,
        "steps": steps,
        "mean_return": float(np.mean(returns)),
        "best_return": float(np.max(returns)),
        "worst_return": float(np.min(returns)),
    }


def write_reports(json_path: Path, md_path: Path, summary: dict[str, object]) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    lines = [
        f"# {summary['task']} Artifact Verification",
        "",
        f"- status: `{summary['status']}`",
        f"- online batch size: `{summary['online_learning']['batch_size']}`",
        f"- samples: `{summary['dataset']['samples']}`",
        f"- fit tolerance: `{summary['fit_tolerance']}`",
        "",
        "## Role Fit",
    ]
    role_fit = summary["role_fit"]
    assert isinstance(role_fit, dict)
    for role, values in role_fit.items():
        assert isinstance(values, dict)
        lines.append(f"- {role}: final_rmse `{values['final_rmse']:.6f}`, improvement `{values['improvement']:.6f}`")
    lines.extend(["", "## Task Metric"])
    metric = summary["task_metric"]
    assert isinstance(metric, dict)
    for key, value in metric.items():
        lines.append(f"- {key}: `{value}`")
    md_path.write_text("\n".join(lines) + "\n", encoding="ascii")


def default_artifact_path(task_name: str) -> Path:
    return ROOT / "runs" / f"{task_name}_online_ops" / f"{task_name}_online_ops.npz"


def emit_task_artifact(task_name: str, args: argparse.Namespace) -> dict[str, object]:
    task = TASKS[task_name]
    out = args.out or default_artifact_path(task.name)
    out = out if out.is_absolute() else ROOT / out
    verify_json = args.verify_json or out.with_suffix(".verify.json")
    verify_md = args.verify_md or out.with_suffix(".verify.md")
    verify_json = verify_json if verify_json.is_absolute() else ROOT / verify_json
    verify_md = verify_md if verify_md.is_absolute() else ROOT / verify_md

    rng = np.random.default_rng(args.seed)
    roles = role_specs(task, args.hidden)
    data = build_dataset(task, args.episodes, args.steps, args.seed, args.discount, args.rollout_noise)
    training = role_training_data(task, data)
    sample_rows, _sample_arrays = rollout(task, min(args.steps, 64), args.seed, noise=0.05)
    payload: dict[str, object] = {}
    payload["observations"] = data["states"].astype(np.float64)
    payload["actions"] = data["actions"].astype(np.float64)
    payload["next_observations"] = data["next_states"].astype(np.float64)
    payload["rewards"] = data["rewards"].astype(np.float64)
    payload["dones"] = data["dones"].astype(np.float64)
    role_fit = {}
    for role, spec in roles.items():
        inputs, targets = training[role]
        role_fit[role] = train_online_role(
            payload,
            role,
            spec["widths"],
            args.degree,
            inputs,
            targets,
            rng,
            epochs=args.epochs,
            lr=args.lr,
        )
    worst_final = max(values["final_rmse"] for values in role_fit.values())
    closed_loop_eval = None
    if task.name == "pendulum_gym":
        controller_eval = evaluate_gym_pendulum_controller(episodes=args.policy_eval_episodes, steps=args.steps, seed=args.seed + 5000)
        pc_policy_eval = evaluate_gym_pendulum_pc_policy(
            payload,
            roles,
            episodes=args.policy_eval_episodes,
            steps=args.steps,
            seed=args.seed + 5000,
            ticks=args.policy_eval_ticks,
            gamma=args.policy_eval_gamma,
        )
        solved_return = -200.0
        closed_loop_eval = {
            "status": "pass" if pc_policy_eval["mean_return"] >= solved_return else "fail",
            "criterion": "pc_policy_mean_return >= solved_return",
            "solved_return": solved_return,
            "controller": controller_eval,
            "pc_policy": pc_policy_eval,
        }
    status = "pass" if worst_final <= task.fit_tolerance else "fail"
    if closed_loop_eval is not None and closed_loop_eval["status"] != "pass":
        status = "fail"
    summary: dict[str, object] = {
        "status": status,
        "task": task.name,
        "artifact": str(out),
        "fit_tolerance": task.fit_tolerance,
        "dataset": {
            "episodes": args.episodes,
            "steps_per_episode": args.steps,
            "samples": int(data["states"].shape[0]),
        },
        "online_learning": {
            "algorithm": "single-sample local masked SGD artifact training",
            "batch_size": 1,
            "epochs": args.epochs,
            "lr": args.lr,
            "role_order": list(roles),
        },
        "role_fit": role_fit,
        "task_metric": task.success_metric(sample_rows),
    }
    if closed_loop_eval is not None:
        summary["closed_loop_eval"] = closed_loop_eval
    meta = {
        "format": "task_online_ops_v1",
        "task_name": task.name,
        "artifact_source": "online_batch1_rollouts",
        "state_size": task.state_size,
        "action_size": task.action_size,
        "transition_input_size": task.state_size + task.action_size,
        "hidden": int(args.hidden),
        "training_samples": int(data["states"].shape[0]),
        "discount": float(args.discount),
        "locality": {"enabled": True, "degree": int(args.degree)},
        "online_learning": summary["online_learning"],
        "roles": roles,
        "fit_rmse": {role: values["final_rmse"] for role, values in role_fit.items()},
        "verification": summary,
        "ops": [],
        "sample_rollout": sample_rows,
    }
    payload["meta_json"] = np.asarray(json.dumps(meta, indent=2))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload)
    write_reports(verify_json, verify_md, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=[*TASK_ORDER, "all"], default="pendulum")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--verify-json", type=Path, default=None)
    parser.add_argument("--verify-md", type=Path, default=None)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--discount", type=float, default=0.97)
    parser.add_argument("--rollout-noise", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-eval-episodes", type=int, default=8)
    parser.add_argument("--policy-eval-ticks", type=int, default=2)
    parser.add_argument("--policy-eval-gamma", type=float, default=1.4)
    parser.add_argument("--solve", action="store_true", help="Optimize policies against episode return instead of emitting artifacts.")
    parser.add_argument("--solve-iters", type=int, default=12)
    parser.add_argument("--solve-population", type=int, default=24)
    parser.add_argument("--solve-elite-frac", type=float, default=0.25)
    parser.add_argument("--solve-sigma", type=float, default=0.6)
    parser.add_argument("--solve-eval-episodes", type=int, default=4)
    args = parser.parse_args()

    if args.hidden <= 0:
        raise SystemExit("--hidden must be positive")
    if args.degree <= 0:
        raise SystemExit("--degree must be positive")
    if args.episodes <= 0 or args.steps <= 0:
        raise SystemExit("--episodes and --steps must be positive")
    if args.task == "all" and (args.out is not None or args.verify_json is not None or args.verify_md is not None):
        raise SystemExit("--out/--verify-json/--verify-md can only be used with one --task")
    if args.solve_population <= 0 or args.solve_iters <= 0 or args.solve_eval_episodes <= 0:
        raise SystemExit("--solve-* counts must be positive")
    if args.policy_eval_episodes <= 0 or args.policy_eval_ticks <= 0:
        raise SystemExit("--policy-eval-episodes and --policy-eval-ticks must be positive")
    if args.policy_eval_gamma <= 0.0:
        raise SystemExit("--policy-eval-gamma must be positive")
    if not (0.0 < args.solve_elite_frac <= 1.0):
        raise SystemExit("--solve-elite-frac must be in (0, 1]")

    task_names = TASK_ORDER if args.task == "all" else [args.task]
    summaries = [solve_task(task_name, args) for task_name in task_names] if args.solve else [emit_task_artifact(task_name, args) for task_name in task_names]
    result: object = summaries if args.task == "all" else summaries[0]
    print(json.dumps(result, indent=2))
    return 0 if all(summary["status"] == "pass" for summary in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
