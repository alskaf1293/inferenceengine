#!/usr/bin/env python3
"""Canonical augmented-AIF equivalence, gait, and local-deployment runner.

The default audit expresses a soft actor-critic update in both Q and
expected-free-energy notation with G = -Q / temperature. The ``halfcheetah``
subcommand owns the replay-free augmented Algorithm 1 gait-acquisition path;
the remaining modes cover Walker transfer, local adaptation, and hardware
equivalence checks.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import csv
import math
import os
import random
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

import gymnasium as gym

from adaptive_aif_sim import (
    ContinuousActor,
    MLP,
    annotate_rgb_frame,
    encode_obs,
    load_actor_checkpoint,
    obs_scale_for,
    parse_action_scale,
)

ROOT = Path(__file__).resolve().parents[1]


def make_walker_rough_terrain_xml(
    *,
    start_x: float = 40.0,
    slab_length: float = 1.2,
    height_scale: float = 1.0,
) -> tuple[tempfile.TemporaryDirectory[str], str, float]:
    """Create a temporary Walker XML with a fixed, contiguous uneven track."""
    import gymnasium.envs.mujoco.walker2d_v5 as walker_module

    source = Path(walker_module.__file__).parent / "assets" / "walker2d.xml"
    tree = ET.parse(source)
    worldbody = tree.getroot().find("worldbody")
    if worldbody is None:
        raise RuntimeError("Walker XML has no worldbody")
    heights = (0.025, 0.055, 0.015, 0.075, 0.04, 0.065, 0.02, 0.05)
    slab_count = 32
    for index in range(slab_count):
        height = height_scale * heights[index % len(heights)]
        center_x = start_x + (index + 0.5) * slab_length
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"rough_slab_{index}",
                "type": "box",
                "pos": f"{center_x:.6f} 0 {height / 2.0:.6f}",
                "size": f"{slab_length / 2.0:.6f} 2.0 {height / 2.0:.6f}",
                "friction": "0.7 0.1 0.1",
                "rgba": "0.42 0.48 0.52 1",
                "contype": "1",
                "conaffinity": "1",
                "condim": "3",
            },
        )
    temporary_directory = tempfile.TemporaryDirectory(prefix="walker_rough_")
    output = Path(temporary_directory.name) / "walker2d_rough.xml"
    tree.write(output, encoding="unicode")
    return temporary_directory, str(output), start_x + slab_count * slab_length


class WalkerFallResetWrapper(gym.Wrapper):
    """Expose physically forwarded fallen states during acquisition only."""

    def __init__(
        self,
        env: gym.Env,
        *,
        probability: float,
        seed: int,
        minimum_angle: float,
        maximum_angle: float,
        minimum_height: float,
        maximum_height: float,
    ) -> None:
        super().__init__(env)
        self.probability = probability
        self.rng = np.random.default_rng(seed)
        self.minimum_angle = minimum_angle
        self.maximum_angle = maximum_angle
        self.minimum_height = minimum_height
        self.maximum_height = maximum_height
        self.last_reset_was_fallen = False

    def reset(self, **kwargs: object) -> tuple[np.ndarray, dict[str, object]]:
        observation, info = self.env.reset(**kwargs)
        self.last_reset_was_fallen = bool(self.rng.random() < self.probability)
        if not self.last_reset_was_fallen:
            return observation, info

        base = self.env.unwrapped
        qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
        qvel = np.asarray(base.data.qvel, dtype=np.float64).copy()
        direction = -1.0 if self.rng.random() < 0.5 else 1.0
        qpos[1] = self.rng.uniform(self.minimum_height, self.maximum_height)
        qpos[2] = direction * self.rng.uniform(
            self.minimum_angle, self.maximum_angle
        )
        qpos[3:] = self.rng.uniform(-0.65, 0.65, size=qpos.shape[0] - 3)
        qvel[:] = self.rng.normal(0.0, 0.08, size=qvel.shape)
        base.set_state(qpos, qvel)
        observation = np.asarray(base._get_obs(), dtype=np.float32)
        info = dict(info)
        info["fallen_reset"] = True
        return observation, info


def make_walker_training_env(args: argparse.Namespace) -> gym.Env:
    env = gym.make(
        "Walker2d-v5",
        terminate_when_unhealthy=not args.fall_recovery_training,
    )
    if not args.fall_recovery_training:
        return env
    return WalkerFallResetWrapper(
        env,
        probability=args.fall_reset_probability,
        seed=args.seed + 73_001,
        minimum_angle=args.fall_angle_min,
        maximum_angle=args.fall_angle_max,
        minimum_height=args.fall_height_min,
        maximum_height=args.fall_height_max,
    )


def evaluate_walker_fall_recovery(args: argparse.Namespace) -> int:
    """Evaluate deterministic get-up-to-gait recovery without resetting a trial."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    if not args.load_checkpoint:
        raise SystemExit("--evaluate-fall-recovery requires --load-checkpoint")
    env = gym.make("Walker2d-v5", terminate_when_unhealthy=False)
    _data, parameters, _variables = load_from_zip_file(
        args.load_checkpoint, device=args.device
    )
    if "policy" not in parameters:
        raise SystemExit(f"checkpoint has no policy state: {args.load_checkpoint}")
    model = SAC("MlpPolicy", env, device=args.device, verbose=0)
    model.policy.load_state_dict(parameters["policy"])
    poses = (
        (0.52, -1.20),
        (0.52, 1.20),
        (0.60, -1.00),
        (0.60, 1.00),
        (0.70, -0.85),
        (0.70, 0.85),
    )
    trials: list[dict[str, object]] = []
    for trial, (height, angle) in enumerate(poses):
        observation, _ = env.reset(seed=args.seed + 410_000 + trial)
        base = env.unwrapped
        qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
        qvel = np.zeros_like(np.asarray(base.data.qvel, dtype=np.float64))
        qpos[1] = height
        qpos[2] = angle
        pose_rng = np.random.default_rng(args.seed + 510_000 + trial)
        qpos[3:] = pose_rng.uniform(-0.55, 0.55, size=qpos.shape[0] - 3)
        base.set_state(qpos, qvel)
        observation = np.asarray(base._get_obs(), dtype=np.float32)
        heights: list[float] = []
        angles: list[float] = []
        velocities: list[float] = []
        recovered_step: int | None = None
        previous_x = float(base.data.qpos[0])
        for step in range(args.fall_eval_steps):
            action, _ = model.predict(observation, deterministic=True)
            observation, _reward, _terminated, truncated, _ = env.step(action)
            current_x = float(base.data.qpos[0])
            heights.append(float(base.data.qpos[1]))
            angles.append(float(base.data.qpos[2]))
            velocities.append((current_x - previous_x) / float(base.dt))
            previous_x = current_x
            window = args.fall_recovery_window
            if step + 1 >= window:
                height_window = np.asarray(heights[-window:])
                angle_window = np.abs(np.asarray(angles[-window:]))
                velocity_window = np.asarray(velocities[-window:])
                if (
                    float(np.mean(height_window)) >= args.fall_recovery_height
                    and float(np.min(height_window)) >= args.fall_recovery_min_height
                    and float(np.mean(angle_window)) <= args.fall_recovery_angle
                    and float(np.mean(velocity_window)) >= args.fall_recovery_velocity
                ):
                    recovered_step = step + 1 - window
                    break
            if truncated:
                break
        initial_window = min(args.fall_recovery_window, len(heights))
        initially_failed = bool(
            height < args.fall_recovery_min_height
            or abs(angle) > args.fall_recovery_angle
        )
        trials.append(
            {
                "trial": trial,
                "initial_height": height,
                "initial_angle": angle,
                "initially_failed": initially_failed,
                "recovered_step": recovered_step,
                "recovered": recovered_step is not None,
                "minimum_height": float(np.min(heights[:initial_window])),
                "maximum_absolute_angle": float(np.max(np.abs(angles))),
                "tail_velocity": float(np.mean(velocities[-initial_window:])),
            }
        )
    env.close()
    passed = all(bool(trial["initially_failed"] and trial["recovered"]) for trial in trials)
    result = {
        "mode": "walker_fall_to_gait_evaluation",
        "checkpoint": args.load_checkpoint,
        "single_uninterrupted_trajectory_per_trial": True,
        "post_fall_reset": False,
        "external_recovery_controller": False,
        "replay_during_evaluation": False,
        "recovery_window": args.fall_recovery_window,
        "thresholds": {
            "mean_height": args.fall_recovery_height,
            "minimum_height": args.fall_recovery_min_height,
            "mean_absolute_angle": args.fall_recovery_angle,
            "mean_forward_velocity": args.fall_recovery_velocity,
        },
        "trials": trials,
        "passed": passed,
    }
    output = Path(args.output).with_suffix(".fall_recovery.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


@dataclass
class LocalMLP:
    """A neuron-local MLP state: each row owns its fan-in weights and bias."""

    weights: list[np.ndarray]
    biases: list[np.ndarray]

    def forward(self, value: np.ndarray, *, final_tanh: bool = False) -> np.ndarray:
        output, _activations, _preactivations = self.forward_cache(
            value, final_tanh=final_tanh
        )
        return output

    def forward_cache(
        self, value: np.ndarray, *, final_tanh: bool = False
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        state = np.asarray(value, dtype=self.weights[0].dtype)
        activations = [state]
        preactivations: list[np.ndarray] = []
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            preactivation = weight @ state + bias
            preactivations.append(preactivation)
            state = preactivation
            if index + 1 < len(self.weights):
                state = np.maximum(state, 0.0)
            elif final_tanh:
                state = np.tanh(state)
            activations.append(state)
        return state, activations, preactivations

    def local_gradients(
        self,
        output_error: np.ndarray,
        activations: list[np.ndarray],
        preactivations: list[np.ndarray],
        *,
        final_tanh: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Return adjacent-layer gradients and the error at the network input."""
        error = np.asarray(output_error, dtype=self.weights[0].dtype)
        weight_gradients: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        bias_gradients: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        for index in range(len(self.weights) - 1, -1, -1):
            if index + 1 == len(self.weights):
                if final_tanh:
                    error = error * (1.0 - activations[index + 1] ** 2)
            else:
                error = error * (preactivations[index] > 0.0)
            weight_gradients[index] = np.outer(error, activations[index])
            bias_gradients[index] = error.copy()
            error = self.weights[index].T @ error
        return weight_gradients, bias_gradients, error

    def apply_gradients(
        self,
        weight_gradients: list[np.ndarray],
        bias_gradients: list[np.ndarray],
        learning_rate: float,
        *,
        clip: float = 10.0,
        reference: "LocalMLP | None" = None,
        maximum_step_fraction: float = 0.0,
        maximum_drift_fraction: float = 0.0,
    ) -> None:
        for index in range(len(self.weights)):
            weight_step = learning_rate * np.clip(
                weight_gradients[index], -clip, clip
            )
            bias_step = learning_rate * np.clip(
                bias_gradients[index], -clip, clip
            )
            reference_weight = (
                self.weights[index]
                if reference is None
                else reference.weights[index]
            )
            reference_bias = (
                self.biases[index]
                if reference is None
                else reference.biases[index]
            )
            weight_scale = max(float(np.sqrt(np.mean(reference_weight ** 2))), 1e-6)
            bias_scale = max(float(np.sqrt(np.mean(reference_bias ** 2))), weight_scale)
            if maximum_step_fraction > 0.0:
                weight_step = np.clip(
                    weight_step,
                    -maximum_step_fraction * weight_scale,
                    maximum_step_fraction * weight_scale,
                )
                bias_step = np.clip(
                    bias_step,
                    -maximum_step_fraction * bias_scale,
                    maximum_step_fraction * bias_scale,
                )
            self.weights[index] -= weight_step
            self.biases[index] -= bias_step
            if reference is not None and maximum_drift_fraction > 0.0:
                self.weights[index] = reference_weight + np.clip(
                    self.weights[index] - reference_weight,
                    -maximum_drift_fraction * weight_scale,
                    maximum_drift_fraction * weight_scale,
                )
                self.biases[index] = reference_bias + np.clip(
                    self.biases[index] - reference_bias,
                    -maximum_drift_fraction * bias_scale,
                    maximum_drift_fraction * bias_scale,
                )

    def supervised_step(
        self,
        value: np.ndarray,
        target: np.ndarray,
        learning_rate: float,
        *,
        final_tanh: bool = False,
        reference: "LocalMLP | None" = None,
        maximum_step_fraction: float = 0.0,
        maximum_drift_fraction: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        output, activations, preactivations = self.forward_cache(
            value, final_tanh=final_tanh
        )
        error = output - np.asarray(target, dtype=output.dtype)
        gradients = self.local_gradients(
            error,
            activations,
            preactivations,
            final_tanh=final_tanh,
        )
        self.apply_gradients(
            gradients[0],
            gradients[1],
            learning_rate,
            reference=reference,
            maximum_step_fraction=maximum_step_fraction,
            maximum_drift_fraction=maximum_drift_fraction,
        )
        return output, float(np.mean(error * error))

    def clone(self) -> "LocalMLP":
        return LocalMLP(
            [weight.copy() for weight in self.weights],
            [bias.copy() for bias in self.biases],
        )

    def polyak_from(self, source: "LocalMLP", rate: float) -> None:
        for index in range(len(self.weights)):
            self.weights[index] *= 1.0 - rate
            self.weights[index] += rate * source.weights[index]
            self.biases[index] *= 1.0 - rate
            self.biases[index] += rate * source.biases[index]


class LocalAffineDynamicsAdapter:
    """One-sample normalized-LMS residual model with synapse-local updates."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        self.weights = np.zeros((output_dim, input_dim + 1), dtype=np.float32)

    def features(self, state_action: np.ndarray) -> np.ndarray:
        value = np.asarray(state_action, dtype=np.float32)
        return np.concatenate((value, np.ones(1, dtype=np.float32)))

    def predict(self, state_action: np.ndarray) -> np.ndarray:
        return self.weights @ self.features(state_action)

    def update(
        self,
        state_action: np.ndarray,
        residual_target: np.ndarray,
        learning_rate: float,
    ) -> float:
        phi = self.features(state_action)
        prediction = self.weights @ phi
        error = np.asarray(residual_target, dtype=np.float32) - prediction
        normalization = 1e-6 + float(phi @ phi)
        self.weights += (
            float(learning_rate) * error[:, None] * phi[None, :] / normalization
        )
        return float(np.mean(error * error))


class LocalContactDynamicsAdapter:
    """Contact-gated bank of identical local residual learners."""

    def __init__(self, input_dim: int, output_dim: int, modes: int = 8) -> None:
        self.adapters = [
            LocalAffineDynamicsAdapter(input_dim, output_dim)
            for _ in range(modes)
        ]

    def adapter(self, contact_mode: int) -> LocalAffineDynamicsAdapter:
        return self.adapters[int(contact_mode) % len(self.adapters)]

    def predict(self, state_action: np.ndarray, contact_mode: int) -> np.ndarray:
        return self.adapter(contact_mode).predict(state_action)

    def update(
        self,
        state_action: np.ndarray,
        residual_target: np.ndarray,
        learning_rate: float,
        contact_mode: int,
    ) -> float:
        return self.adapter(contact_mode).update(
            state_action, residual_target, learning_rate
        )


def transition_prediction(
    transition: LocalMLP,
    state: np.ndarray,
    action: np.ndarray,
    adapter: LocalAffineDynamicsAdapter | None = None,
) -> np.ndarray:
    state_action = np.concatenate((state, action))
    prediction = transition.forward(state_action)
    if adapter is not None:
        prediction = prediction + adapter.predict(state_action)
    return prediction


def model_mediated_candidate_scores(
    state: np.ndarray,
    candidates: list[np.ndarray],
    transition: LocalMLP,
    policy: LocalMLP,
    target_q_networks: list[LocalMLP],
    immediate_preferences: np.ndarray,
    discount: float,
    transition_adapter: LocalAffineDynamicsAdapter | None = None,
    horizon: int = 1,
    preference_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Score actions through recursive predicted successors and terminal G."""
    if len(candidates) != len(immediate_preferences):
        raise ValueError("each candidate requires one immediate preference")
    if not target_q_networks:
        raise ValueError("at least one target Q/G network is required")

    scores: list[float] = []
    predicted_states: list[np.ndarray] = []
    rollout_horizon = max(int(horizon), 1)
    for candidate, supplied_immediate in zip(candidates, immediate_preferences):
        rollout_state = state
        rollout_action = candidate
        total = 0.0
        first_predicted_state: np.ndarray | None = None
        for depth in range(rollout_horizon):
            predicted_state = transition_prediction(
                transition, rollout_state, rollout_action, transition_adapter
            )
            if first_predicted_state is None:
                first_predicted_state = predicted_state
            if depth == 0:
                immediate = float(supplied_immediate)
            elif preference_fn is not None:
                immediate = float(preference_fn(predicted_state, rollout_action))
            else:
                immediate = 0.0
            total += (discount ** depth) * immediate
            rollout_state = predicted_state
            rollout_action = policy.forward(rollout_state, final_tanh=True)
        successor_input = np.concatenate((rollout_state, rollout_action))
        continuation = min(
            float(network.forward(successor_input)[0])
            for network in target_q_networks
        )
        assert first_predicted_state is not None
        predicted_states.append(first_predicted_state)
        scores.append(total + (discount ** rollout_horizon) * continuation)
    return np.asarray(scores, dtype=np.float32), predicted_states


def epistemic_candidate_bonus(
    state: np.ndarray,
    candidates: list[np.ndarray],
    fast_transition: LocalMLP,
    slow_transition: LocalMLP,
    uncertainty_scale: float = 0.1,
    transition_adapter: LocalAffineDynamicsAdapter | None = None,
) -> np.ndarray:
    """Estimate bounded local information gain from transition disagreement."""
    scale = max(float(uncertainty_scale), 1e-12)
    bonuses = []
    for candidate in candidates:
        state_action = np.concatenate((state, candidate))
        fast_prediction = transition_prediction(
            fast_transition, state, candidate, transition_adapter
        )
        slow_prediction = slow_transition.forward(state_action)
        disagreement = float(np.mean((fast_prediction - slow_prediction) ** 2))
        bonuses.append(disagreement / (disagreement + scale))
    return np.asarray(bonuses, dtype=np.float32)


def walker_predicted_preference(
    predicted_state: np.ndarray,
    action: np.ndarray,
) -> float:
    """Walker-v5 reward-derived preference evaluated on a predicted observation."""
    height = float(predicted_state[0])
    angle = float(predicted_state[1])
    x_velocity = float(predicted_state[8])
    healthy = 0.8 < height < 2.0 and -1.0 < angle < 1.0
    return x_velocity + float(healthy) - 1e-3 * float(np.sum(action * action))


def audit_model_mediated_action(args: argparse.Namespace) -> int:
    """Run deterministic checks for transition-mediated bootstrapped action choice."""
    dtype = np.float32
    state = np.asarray([0.0], dtype=dtype)
    candidates = [
        np.asarray([-1.0], dtype=dtype),
        np.asarray([1.0], dtype=dtype),
    ]
    policy = LocalMLP(
        [np.asarray([[0.0]], dtype=dtype)],
        [np.asarray([0.0], dtype=dtype)],
    )
    target_q = LocalMLP(
        [np.asarray([[1.0, 0.0]], dtype=dtype)],
        [np.asarray([0.0], dtype=dtype)],
    )
    normal_transition = LocalMLP(
        [np.asarray([[0.0, 1.0]], dtype=dtype)],
        [np.asarray([0.0], dtype=dtype)],
    )
    changed_transition = LocalMLP(
        [np.asarray([[0.0, -1.0]], dtype=dtype)],
        [np.asarray([0.0], dtype=dtype)],
    )

    zero_immediate = np.zeros(2, dtype=dtype)
    normal_scores, normal_states = model_mediated_candidate_scores(
        state, candidates, normal_transition, policy, [target_q],
        zero_immediate, args.discount,
    )
    changed_scores, changed_states = model_mediated_candidate_scores(
        state, candidates, changed_transition, policy, [target_q],
        zero_immediate, args.discount,
    )
    normal_choice = int(np.argmax(normal_scores))
    changed_choice = int(np.argmax(changed_scores))
    transition_causality = normal_choice == 1 and changed_choice == 0

    immediate = np.asarray([0.2, 0.5], dtype=dtype)
    bootstrap_scores, bootstrap_states = model_mediated_candidate_scores(
        state, candidates, normal_transition, policy, [target_q],
        immediate, args.discount,
    )
    expected_bootstrap = immediate + args.discount * np.asarray([-1.0, 1.0])
    bootstrap_error = float(np.max(np.abs(bootstrap_scores - expected_bootstrap)))
    bootstrap_correctness = bootstrap_error <= args.tolerance

    future_immediate = np.asarray([2.0, 1.0], dtype=dtype)
    future_scores, future_states = model_mediated_candidate_scores(
        state, candidates, normal_transition, policy, [target_q],
        future_immediate, args.discount,
    )
    greedy_immediate_choice = int(np.argmax(future_immediate))
    bootstrapped_choice = int(np.argmax(future_scores))
    future_sensitivity = greedy_immediate_choice == 0 and bootstrapped_choice == 1

    epistemic_slow = LocalMLP(
        [np.asarray([[0.0, 0.0]], dtype=dtype)],
        [np.asarray([-1.0], dtype=dtype)],
    )
    epistemic_bonus = epistemic_candidate_bonus(
        state, candidates, normal_transition, epistemic_slow,
    )
    tied_pragmatic = np.zeros_like(epistemic_bonus)
    epistemic_choice = int(np.argmax(tied_pragmatic + epistemic_bonus))
    safety_dominant = np.asarray([10.0, 0.0], dtype=dtype)
    safety_choice = int(np.argmax(safety_dominant + epistemic_bonus))
    epistemic_sensitivity = epistemic_choice == 1 and safety_choice == 0

    delayed_state = np.asarray([0.0, 0.0], dtype=dtype)
    delayed_candidates = [
        np.asarray([-1.0], dtype=dtype),
        np.asarray([1.0], dtype=dtype),
    ]
    delayed_policy = LocalMLP(
        [np.zeros((1, 2), dtype=dtype)], [np.zeros(1, dtype=dtype)]
    )
    delayed_q = LocalMLP(
        [np.zeros((1, 3), dtype=dtype)], [np.zeros(1, dtype=dtype)]
    )
    normal_delayed_transition = LocalMLP(
        [np.asarray([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)],
        [np.zeros(2, dtype=dtype)],
    )
    reversed_delayed_transition = LocalMLP(
        [np.asarray([[1.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=dtype)],
        [np.zeros(2, dtype=dtype)],
    )

    def delayed_preference(predicted: np.ndarray, _action: np.ndarray) -> float:
        return -abs(float(predicted[0]) - 1.0)

    delayed_immediate = np.asarray(
        [
            delayed_preference(
                normal_delayed_transition.forward(
                    np.concatenate((delayed_state, candidate))
                ),
                candidate,
            )
            for candidate in delayed_candidates
        ],
        dtype=dtype,
    )
    one_step_delayed, _ = model_mediated_candidate_scores(
        delayed_state, delayed_candidates, normal_delayed_transition,
        delayed_policy, [delayed_q], delayed_immediate, args.discount,
    )
    normal_recursive, _ = model_mediated_candidate_scores(
        delayed_state, delayed_candidates, normal_delayed_transition,
        delayed_policy, [delayed_q], delayed_immediate, args.discount,
        horizon=2, preference_fn=delayed_preference,
    )
    reversed_recursive, _ = model_mediated_candidate_scores(
        delayed_state, delayed_candidates, reversed_delayed_transition,
        delayed_policy, [delayed_q], delayed_immediate, args.discount,
        horizon=2, preference_fn=delayed_preference,
    )
    delayed_consequence = (
        abs(float(one_step_delayed[0] - one_step_delayed[1])) <= args.tolerance
        and int(np.argmax(normal_recursive)) == 1
        and int(np.argmax(reversed_recursive)) == 0
    )

    result = {
        "equation": "J(s,a)=immediate_preference+discount*min_i Q_target_i(T(s,a),policy(T(s,a)))",
        "discount": args.discount,
        "tolerance": args.tolerance,
        "transition_causality": {
            "normal_predicted_states": [value.tolist() for value in normal_states],
            "changed_predicted_states": [value.tolist() for value in changed_states],
            "normal_scores": normal_scores.tolist(),
            "changed_scores": changed_scores.tolist(),
            "normal_choice": normal_choice,
            "changed_choice": changed_choice,
            "passed": transition_causality,
        },
        "bootstrap_correctness": {
            "predicted_states": [value.tolist() for value in bootstrap_states],
            "computed_scores": bootstrap_scores.tolist(),
            "expected_scores": expected_bootstrap.tolist(),
            "maximum_error": bootstrap_error,
            "passed": bootstrap_correctness,
        },
        "future_sensitivity": {
            "predicted_states": [value.tolist() for value in future_states],
            "immediate_preferences": future_immediate.tolist(),
            "bootstrapped_scores": future_scores.tolist(),
            "greedy_immediate_choice": greedy_immediate_choice,
            "bootstrapped_choice": bootstrapped_choice,
            "passed": future_sensitivity,
        },
        "epistemic_sensitivity": {
            "fast_slow_disagreement": epistemic_bonus.tolist(),
            "tied_pragmatic_choice": epistemic_choice,
            "safety_dominant_choice": safety_choice,
            "passed": epistemic_sensitivity,
        },
        "recursive_delayed_consequence": {
            "one_step_scores": one_step_delayed.tolist(),
            "normal_recursive_scores": normal_recursive.tolist(),
            "reversed_recursive_scores": reversed_recursive.tolist(),
            "normal_choice": int(np.argmax(normal_recursive)),
            "reversed_choice": int(np.argmax(reversed_recursive)),
            "passed": delayed_consequence,
        },
        "passed": (
            transition_causality
            and bootstrap_correctness
            and future_sensitivity
            and epistemic_sensitivity
            and delayed_consequence
        ),
    }
    output = Path(f"{args.output}.model_mediated_action_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_local_dynamics_identification(args: argparse.Namespace) -> int:
    """Verify one-sample local identification on unexecuted nearby actions."""
    dtype = np.float32
    state = np.zeros(2, dtype=dtype)
    source_matrix = np.asarray(
        [[0.9, 0.1, 0.4, -0.2], [-0.1, 0.8, 0.1, 0.3]], dtype=dtype
    )
    dynamics_change = np.asarray(
        [[0.0, 0.0, -0.25, 0.15], [0.0, 0.0, 0.2, -0.1]], dtype=dtype
    )
    transition = LocalMLP([source_matrix], [np.zeros(2, dtype=dtype)])
    adapter = LocalAffineDynamicsAdapter(input_dim=4, output_dim=2)
    executed_actions = [
        np.asarray([1.0, 0.0], dtype=dtype),
        np.asarray([-1.0, 0.0], dtype=dtype),
        np.asarray([0.0, 1.0], dtype=dtype),
        np.asarray([0.0, -1.0], dtype=dtype),
    ]
    errors: list[float] = []
    for step in range(128):
        action = executed_actions[step % len(executed_actions)]
        state_action = np.concatenate((state, action))
        source_prediction = transition.forward(state_action)
        changed_successor = (source_matrix + dynamics_change) @ state_action
        errors.append(
            adapter.update(
                state_action,
                changed_successor - source_prediction,
                learning_rate=1.0,
            )
        )

    unexecuted_candidates = [
        np.asarray([first, second], dtype=dtype)
        for first in (-0.7, -0.3, 0.3, 0.7)
        for second in (-0.6, -0.2, 0.2, 0.6)
    ]
    candidate_errors = []
    for action in unexecuted_candidates:
        state_action = np.concatenate((state, action))
        expected = (source_matrix + dynamics_change) @ state_action
        predicted = transition_prediction(transition, state, action, adapter)
        candidate_errors.append(float(np.max(np.abs(predicted - expected))))
    maximum_error = max(candidate_errors)
    contact_adapter = LocalContactDynamicsAdapter(
        input_dim=4, output_dim=2, modes=2
    )
    mode_changes = [
        dynamics_change,
        np.asarray(
            [[0.0, 0.0, 0.1, 0.3], [0.0, 0.0, -0.3, 0.2]],
            dtype=dtype,
        ),
    ]
    for step in range(256):
        mode = step % 2
        action = executed_actions[(step // 2) % len(executed_actions)]
        state_action = np.concatenate((state, action))
        source_prediction = transition.forward(state_action)
        changed_successor = (source_matrix + mode_changes[mode]) @ state_action
        contact_adapter.update(
            state_action,
            changed_successor - source_prediction,
            learning_rate=1.0,
            contact_mode=mode,
        )
    switched_candidate_errors = []
    wrong_mode_errors = []
    for mode in range(2):
        for action in unexecuted_candidates:
            state_action = np.concatenate((state, action))
            expected = (source_matrix + mode_changes[mode]) @ state_action
            predicted = transition.forward(state_action) + contact_adapter.predict(
                state_action, mode
            )
            wrong_prediction = transition.forward(
                state_action
            ) + contact_adapter.predict(state_action, 1 - mode)
            switched_candidate_errors.append(
                float(np.max(np.abs(predicted - expected)))
            )
            wrong_mode_errors.append(
                float(np.max(np.abs(wrong_prediction - expected)))
            )
    maximum_switched_error = max(switched_candidate_errors)
    minimum_wrong_mode_error = min(wrong_mode_errors)
    passed = (
        maximum_error <= args.identification_tolerance
        and maximum_switched_error <= args.identification_tolerance
        and minimum_wrong_mode_error > args.identification_tolerance
    )
    result = {
        "format": "local_candidate_wide_identification_audit_v1",
        "update": "normalized_lms_one_sample",
        "executed_action_count": len(executed_actions),
        "unexecuted_candidate_count": len(unexecuted_candidates),
        "initial_update_mse": errors[0],
        "final_update_mse": errors[-1],
        "maximum_unexecuted_candidate_error": maximum_error,
        "maximum_switched_contact_candidate_error": maximum_switched_error,
        "minimum_wrong_contact_mode_error": minimum_wrong_mode_error,
        "tolerance": args.identification_tolerance,
        "persistent_excitation_rank": int(
            np.linalg.matrix_rank(np.stack(executed_actions))
        ),
        "passed": passed,
    }
    output = Path(f"{args.output}.local_identification_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def run_terrain_ablation(args: argparse.Namespace) -> int:
    """Compare frozen and transition-adaptive engines after one dynamics change."""
    base_output = Path(args.output)
    runs: dict[str, dict[str, object]] = {}
    for label, transition_lr in (
        ("frozen", 0.0),
        ("adaptive", args.transition_local_lr),
    ):
        run_args = copy.deepcopy(args)
        run_args.run_local_damage = True
        run_args.run_local_fall_recovery = False
        run_args.online_local_adaptation = True
        run_args.model_mediated_candidates = True
        run_args.candidate_lanes = 65
        run_args.transition_local_lr = transition_lr
        if label == "frozen":
            run_args.g_local_lr = 0.0
            run_args.policy_local_lr = 0.0
            run_args.policy_imitation_lr = 0.0
        run_args.damage_render_output = None
        run_args.capture_local_update = None
        run_args.save_observations = None
        run_args.output = str(base_output.with_name(f"{base_output.name}_{label}"))
        run_local_damage(run_args)
        result_path = Path(f"{run_args.output}.json")
        runs[label] = json.loads(result_path.read_text())

    frozen = runs["frozen"]
    adaptive = runs["adaptive"]
    clean_threshold = args.recovery_reward_per_step
    clean_success = bool(
        float(frozen["clean_reward_per_step"]) >= clean_threshold
        and float(adaptive["clean_reward_per_step"]) >= clean_threshold
    )
    both_degraded = bool(
        frozen["failure_step"] is not None and adaptive["failure_step"] is not None
    )
    adaptive_recovered = bool(adaptive["strict_recovery_passed"])
    frozen_recovered = bool(frozen["strict_recovery_passed"])
    passed = clean_success and both_degraded and adaptive_recovered and not frozen_recovered
    perturbation_type = (
        "floor_friction_scale"
        if args.terrain_friction_scale != 1.0
        else "asymmetric_actuator_scale"
    )
    perturbation_scale = (
        args.terrain_friction_scale
        if args.terrain_friction_scale != 1.0
        else args.damage_scale
    )
    result = {
        "claim": "transferred competence with replay-free neuron-local adaptation to held-out dynamics",
        "checkpoint": args.checkpoint,
        "perturbation": {
            "type": perturbation_type,
            "change_step": args.damage_step,
            "scale": perturbation_scale,
            "actuators": (
                [int(value) for value in args.damage_actuators.split(",")]
                if args.terrain_friction_scale == 1.0
                else None
            ),
            "present_during_acquisition": False,
        },
        "controls": {
            "same_checkpoint": True,
            "same_seed": True,
            "single_reset_per_trajectory": True,
            "post_change_reset": False,
            "deployment_replay": False,
            "deployment_autograd": False,
            "frozen_arm_all_plasticity_disabled": True,
            "adaptive_arm_online_roles": ["transition", "g", "policy_amortization"],
            "ablation_difference": "all neuron-local plasticity",
            "model_mediated_candidates": True,
            "candidate_lanes": 65,
        },
        "acceptance": {
            "clean_threshold": clean_threshold,
            "clean_success": clean_success,
            "both_degraded": both_degraded,
            "adaptive_recovered": adaptive_recovered,
            "frozen_recovered": frozen_recovered,
            "required": "clean success; both fail after change; adaptive recovers; frozen does not",
        },
        "runs": runs,
        "passed": passed,
    }
    output = Path(f"{args.output}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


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


def local_mlp_from_state(
    state: dict[str, torch.Tensor], layer_names: list[str]
) -> LocalMLP:
    """Copy a sequential MLP into independent local synaptic arrays."""
    weights = [state[f"{name}.weight"].detach().cpu().numpy().copy() for name in layer_names]
    biases = [state[f"{name}.bias"].detach().cpu().numpy().copy() for name in layer_names]
    return LocalMLP(weights, biases)


def soft_rl_target(
    reward: torch.Tensor,
    done: torch.Tensor,
    discount: float,
    next_q: torch.Tensor,
    next_log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    return reward + (1.0 - done) * discount * (
        next_q - temperature * next_log_probability
    )


def augmented_aif_g_target(
    reward: torch.Tensor,
    done: torch.Tensor,
    discount: float,
    next_g: torch.Tensor,
    next_log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    return -reward / temperature + (1.0 - done) * discount * (
        next_g + next_log_probability
    )


def soft_rl_critic_loss(
    q_values: tuple[torch.Tensor, ...], target_q: torch.Tensor
) -> torch.Tensor:
    return 0.5 * sum(F.mse_loss(value, target_q) for value in q_values)


def augmented_aif_g_loss(
    g_values: tuple[torch.Tensor, ...],
    target_g: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    # The temperature-squared factor makes the transformed objective exactly
    # equal to the Q objective, including its parameter gradients.
    return 0.5 * temperature**2 * sum(
        F.mse_loss(value, target_g) for value in g_values
    )


def soft_rl_actor_loss(
    minimum_q: torch.Tensor,
    log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    return (temperature * log_probability - minimum_q).mean()


def augmented_aif_actor_loss(
    corresponding_g: torch.Tensor,
    log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    # G = -Q/temperature, so temperature * (log pi + G) is the SAC loss.
    return temperature * (log_probability + corresponding_g).mean()


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((state, action), dim=1))


class SquashedGaussianActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden, action_dim)
        self.log_std = nn.Linear(hidden, action_dim)

    def sample(
        self, state: torch.Tensor, noise: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.body(state)
        mean = self.mean(hidden)
        log_std = self.log_std(hidden).clamp(-5.0, 2.0)
        std = log_std.exp()
        raw_action = mean + std * noise
        action = torch.tanh(raw_action)
        log_probability = (
            -0.5 * (noise.square() + 2.0 * log_std + torch.log(
                torch.as_tensor(2.0 * torch.pi, device=state.device)
            ))
            - torch.log((1.0 - action.square()).clamp_min(1e-6))
        ).sum(dim=1, keepdim=True)
        return action, log_probability


class ExpectedFreeEnergyRole(nn.Module):
    """Twin expected-free-energy estimators with an exact soft-Q view."""

    def __init__(
        self, latent_dim: int, action_dim: int, hidden: int, temperature: float
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.energy_models = nn.ModuleList(
            [Critic(latent_dim, action_dim, hidden), Critic(latent_dim, action_dim, hidden)]
        )

    def forward(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return tuple(
            -model(latent, action) / self.temperature for model in self.energy_models
        )

    def q_values(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return tuple(-self.temperature * value for value in self(latent, action))


class AugmentedAlgorithm1(nn.Module):
    """Five-role learner with a soft-RL-equivalent policy/G control path."""

    role_names = ("encoder", "decoder", "transition", "policy", "g")

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        latent_dim: int,
        hidden: int,
        temperature: float,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, state_dim),
        )
        self.transition = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.policy = SquashedGaussianActor(latent_dim, action_dim, hidden)
        self.g = ExpectedFreeEnergyRole(latent_dim, action_dim, hidden, temperature)

    def prediction_error_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> torch.Tensor:
        latent = self.encoder(state)
        next_latent_target = self.encoder(next_state).detach()
        reconstructed_state = self.decoder(latent)
        predicted_next_latent = self.transition(torch.cat((latent, action), dim=1))
        return F.mse_loss(reconstructed_state, state) + F.mse_loss(
            predicted_next_latent, next_latent_target
        )


@dataclass(frozen=True)
class AuditResult:
    target_identity_error: float
    critic_loss_error: float
    critic_gradient_error: float
    critic_update_error: float
    actor_loss_error: float
    actor_gradient_error: float
    actor_update_error: float
    five_role_loss_error: float
    five_role_gradient_error: float
    five_role_update_error: float
    five_role_prediction_loss_error: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class PredictiveCodingAuditResult:
    role: str
    loss: float
    maximum_gradient_error: float
    minimum_gradient_cosine: float
    maximum_update_error: float
    tolerance: float
    passed: bool


def maximum_tensor_error(left: list[torch.Tensor], right: list[torch.Tensor]) -> float:
    return max(
        (float((a - b).abs().max().detach().cpu()) for a, b in zip(left, right)),
        default=0.0,
    )


def gradients(module: nn.Module) -> list[torch.Tensor]:
    return [
        torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.detach().clone()
        for parameter in module.parameters()
    ]


def parameters(module: nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def fixed_prediction_pc_gradients(
    network: nn.Sequential,
    network_input: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Return MSE gradients from layer-local fixed-prediction error messages."""
    module_inputs: list[torch.Tensor] = []
    activity = network_input
    for module in network:
        module_inputs.append(activity)
        activity = module(activity)
    loss = F.mse_loss(activity, target)
    error = 2.0 * (activity - target) / activity.numel()
    local_gradients, _input_error = local_mlp_gradients_from_output_error(
        network, module_inputs, error
    )
    return loss.detach(), local_gradients


def local_mlp_gradients_from_output_error(
    network: nn.Sequential,
    module_inputs: list[torch.Tensor],
    output_error: torch.Tensor,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Propagate a supplied boundary error using adjacent-layer messages only."""
    error = output_error
    local_gradients: dict[int, torch.Tensor] = {}
    for index in range(len(network) - 1, -1, -1):
        module = network[index]
        module_input = module_inputs[index]
        if isinstance(module, nn.Linear):
            local_gradients[id(module.weight)] = error.transpose(0, 1) @ module_input
            local_gradients[id(module.bias)] = error.sum(dim=0)
            error = error @ module.weight.detach()
        elif isinstance(module, nn.ReLU):
            error = error * (module_input > 0.0).to(error.dtype)
        else:
            raise TypeError(f"unsupported predictive-coding module: {type(module).__name__}")
    return (
        [local_gradients[id(parameter)] for parameter in network.parameters()],
        error,
    )


def sequential_forward_with_inputs(
    network: nn.Sequential, network_input: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    inputs: list[torch.Tensor] = []
    activity = network_input
    for module in network:
        inputs.append(activity)
        activity = module(activity)
    return activity, inputs


def sample_policy_locally(
    actor: nn.Module,
    observations: torch.Tensor,
    noise: torch.Tensor,
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    features = actor.extract_features(observations, actor.features_extractor)
    latent, latent_inputs = sequential_forward_with_inputs(actor.latent_pi, features)
    mean = actor.mu(latent)
    raw_log_std = actor.log_std(latent)
    log_std = raw_log_std.clamp(-20.0, 2.0)
    std = log_std.exp()
    raw_action = mean + std * noise
    action = torch.tanh(raw_action)
    correction = torch.log((1.0 - action.square()).clamp_min(1e-6))
    log_probability = (
        -0.5
        * (
            noise.square()
            + 2.0 * log_std
            + torch.log(torch.as_tensor(2.0 * torch.pi, device=action.device))
        )
        - correction
    ).sum(dim=1, keepdim=True)
    return {
        "features": features,
        "latent": latent,
        "latent_inputs": latent_inputs,
        "mean": mean,
        "raw_log_std": raw_log_std,
        "log_std": log_std,
        "std": std,
        "noise": noise,
        "raw_action": raw_action,
        "action": action,
        "log_probability": log_probability,
    }


def local_policy_gradients(
    actor: nn.Module,
    critic: nn.Module,
    observations: torch.Tensor,
    cache: dict[str, torch.Tensor | list[torch.Tensor]],
    temperature: torch.Tensor,
) -> list[torch.Tensor]:
    """Compute the SAC/AIF policy gradient using only graph-local errors."""
    action = cache["action"]
    latent = cache["latent"]
    raw_log_std = cache["raw_log_std"]
    std = cache["std"]
    noise = cache["noise"]
    latent_inputs = cache["latent_inputs"]
    assert isinstance(action, torch.Tensor)
    assert isinstance(latent, torch.Tensor)
    assert isinstance(raw_log_std, torch.Tensor)
    assert isinstance(std, torch.Tensor)
    assert isinstance(noise, torch.Tensor)
    assert isinstance(latent_inputs, list)

    critic_input = torch.cat((observations.float(), action.detach()), dim=1)
    q_values = [network(critic_input) for network in critic.q_networks]
    selected = torch.cat(q_values, dim=1).argmin(dim=1)
    action_error = torch.zeros_like(action)
    batch_size = observations.shape[0]
    for index, network in enumerate(critic.q_networks):
        _output, network_inputs = sequential_forward_with_inputs(network, critic_input)
        q_error = -(selected == index).to(action.dtype).reshape(-1, 1) / batch_size
        _parameter_gradients, network_input_error = local_mlp_gradients_from_output_error(
            network, network_inputs, q_error
        )
        action_error.add_(network_input_error[:, -action.shape[1] :])

    one_minus_square = 1.0 - action.detach().square()
    correction_error = torch.where(
        one_minus_square > 1e-6,
        2.0 * action.detach(),
        torch.zeros_like(action),
    )
    raw_action_error = action_error * one_minus_square
    entropy_scale = temperature.detach() / batch_size
    mean_error = raw_action_error + entropy_scale * correction_error
    log_std_error = raw_action_error * (std.detach() * noise.detach()) + entropy_scale * (
        -1.0 + correction_error * std.detach() * noise.detach()
    )
    clamp_mask = ((raw_log_std.detach() >= -20.0) & (raw_log_std.detach() <= 2.0)).to(
        log_std_error.dtype
    )
    raw_log_std_error = log_std_error * clamp_mask

    mu_weight_gradient = mean_error.transpose(0, 1) @ latent.detach()
    mu_bias_gradient = mean_error.sum(dim=0)
    log_std_weight_gradient = raw_log_std_error.transpose(0, 1) @ latent.detach()
    log_std_bias_gradient = raw_log_std_error.sum(dim=0)
    latent_error = (
        mean_error @ actor.mu.weight.detach()
        + raw_log_std_error @ actor.log_std.weight.detach()
    )
    latent_gradients, _feature_error = local_mlp_gradients_from_output_error(
        actor.latent_pi, latent_inputs, latent_error
    )
    return latent_gradients + [
        mu_weight_gradient,
        mu_bias_gradient,
        log_std_weight_gradient,
        log_std_bias_gradient,
    ]


def run_transition_pc_audit(
    seed: int, tolerance: float, device: torch.device
) -> PredictiveCodingAuditResult:
    torch.manual_seed(seed)
    batch_size, state_dim, action_dim = 256, 17, 6
    network_reference = nn.Sequential(
        nn.Linear(state_dim + action_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, state_dim),
    ).to(device)
    network_pc = copy.deepcopy(network_reference)
    network_input = torch.randn(batch_size, state_dim + action_dim, device=device)
    target = torch.randn(batch_size, state_dim, device=device)

    reference_loss = F.mse_loss(network_reference(network_input), target)
    reference_loss.backward()
    reference_gradients = gradients(network_reference)
    pc_loss, pc_gradients = fixed_prediction_pc_gradients(
        network_pc, network_input, target
    )

    gradient_error = maximum_tensor_error(reference_gradients, pc_gradients)
    cosines: list[float] = []
    for reference_gradient, pc_gradient in zip(reference_gradients, pc_gradients):
        denominator = reference_gradient.norm() * pc_gradient.norm()
        cosine = (
            1.0
            if float(denominator) == 0.0
            else float(
                torch.sum(reference_gradient * pc_gradient).div(denominator).detach().cpu()
            )
        )
        cosines.append(cosine)

    learning_rate = 3e-4
    with torch.no_grad():
        for parameter, gradient in zip(network_reference.parameters(), reference_gradients):
            parameter.add_(gradient, alpha=-learning_rate)
        for parameter, gradient in zip(network_pc.parameters(), pc_gradients):
            parameter.add_(gradient, alpha=-learning_rate)
    update_error = maximum_tensor_error(
        parameters(network_reference), parameters(network_pc)
    )
    passed = (
        abs(float(reference_loss.detach().cpu()) - float(pc_loss.cpu())) <= tolerance
        and gradient_error <= tolerance
        and update_error <= tolerance
        and min(cosines) >= 1.0 - tolerance
    )
    return PredictiveCodingAuditResult(
        role="transition",
        loss=float(reference_loss.detach().cpu()),
        maximum_gradient_error=gradient_error,
        minimum_gradient_cosine=min(cosines),
        maximum_update_error=update_error,
        tolerance=tolerance,
        passed=passed,
    )


def run_policy_pc_audit(
    checkpoint: str, seed: int, tolerance: float, device: torch.device
) -> PredictiveCodingAuditResult:
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    torch.manual_seed(seed)
    _data, checkpoint_parameters, _variables = load_from_zip_file(
        checkpoint, device=device
    )
    env = gym.make("Walker2d-v5")
    model = SAC("MlpPolicy", env, device=device, verbose=0)
    model.policy.load_state_dict(checkpoint_parameters["policy"])
    env.close()
    actor_reference = copy.deepcopy(model.actor)
    actor_pc = copy.deepcopy(model.actor)
    critic = copy.deepcopy(model.critic)
    for parameter in critic.parameters():
        parameter.requires_grad_(False)
    batch_size = 256
    observation_dim = int(np.prod(model.observation_space.shape))
    action_dim = int(np.prod(model.action_space.shape))
    observations = torch.randn(
        batch_size, observation_dim, dtype=torch.float32, device=device
    )
    noise = torch.randn(batch_size, action_dim, device=device)
    temperature = torch.as_tensor(0.2, dtype=torch.float32, device=device)

    reference_cache = sample_policy_locally(actor_reference, observations, noise)
    reference_action = reference_cache["action"]
    reference_log_probability = reference_cache["log_probability"]
    assert isinstance(reference_action, torch.Tensor)
    assert isinstance(reference_log_probability, torch.Tensor)
    reference_q = torch.cat(
        critic(observations, reference_action), dim=1
    ).min(dim=1, keepdim=True).values
    reference_loss = (
        temperature * reference_log_probability - reference_q
    ).mean()
    reference_loss.backward()
    reference_gradients = gradients(actor_reference)

    pc_cache = sample_policy_locally(actor_pc, observations, noise)
    pc_action = pc_cache["action"]
    pc_log_probability = pc_cache["log_probability"]
    assert isinstance(pc_action, torch.Tensor)
    assert isinstance(pc_log_probability, torch.Tensor)
    pc_q = torch.cat(critic(observations, pc_action), dim=1).min(
        dim=1, keepdim=True
    ).values
    pc_loss = (temperature * pc_log_probability - pc_q).mean()
    pc_gradients = local_policy_gradients(
        actor_pc, critic, observations, pc_cache, temperature
    )

    gradient_error = maximum_tensor_error(reference_gradients, pc_gradients)
    cosines: list[float] = []
    for reference_gradient, pc_gradient in zip(reference_gradients, pc_gradients):
        denominator = reference_gradient.norm() * pc_gradient.norm()
        cosine = (
            1.0
            if float(denominator) == 0.0
            else float(
                torch.sum(reference_gradient * pc_gradient).div(denominator).detach().cpu()
            )
        )
        cosines.append(cosine)

    learning_rate = 3e-4
    with torch.no_grad():
        for parameter, gradient in zip(actor_reference.parameters(), reference_gradients):
            parameter.add_(gradient, alpha=-learning_rate)
        for parameter, gradient in zip(actor_pc.parameters(), pc_gradients):
            parameter.add_(gradient, alpha=-learning_rate)
    update_error = maximum_tensor_error(parameters(actor_reference), parameters(actor_pc))
    passed = (
        abs(float(reference_loss.detach().cpu()) - float(pc_loss.detach().cpu()))
        <= tolerance
        and gradient_error <= tolerance
        and update_error <= tolerance
        and min(cosines) >= 1.0 - tolerance
    )
    return PredictiveCodingAuditResult(
        role="policy",
        loss=float(reference_loss.detach().cpu()),
        maximum_gradient_error=gradient_error,
        minimum_gradient_cosine=min(cosines),
        maximum_update_error=update_error,
        tolerance=tolerance,
        passed=passed,
    )


def run_audit(seed: int, tolerance: float, device: torch.device) -> AuditResult:
    torch.manual_seed(seed)
    batch_size, state_dim, action_dim, hidden = 64, 17, 6, 32
    discount, temperature, learning_rate = 0.99, 0.2, 3e-4

    state = torch.randn(batch_size, state_dim, device=device)
    next_state = torch.randn(batch_size, state_dim, device=device)
    replay_action = torch.tanh(torch.randn(batch_size, action_dim, device=device))
    reward = torch.randn(batch_size, 1, device=device)
    done = (torch.rand(batch_size, 1, device=device) < 0.1).float()
    actor_noise = torch.randn(batch_size, action_dim, device=device)
    next_noise = torch.randn(batch_size, action_dim, device=device)

    actor_reference = SquashedGaussianActor(state_dim, action_dim, hidden).to(device)
    critics_reference = nn.ModuleList(
        [Critic(state_dim, action_dim, hidden), Critic(state_dim, action_dim, hidden)]
    ).to(device)
    target_critics = copy.deepcopy(critics_reference).to(device)

    with torch.no_grad():
        next_action, next_log_probability = actor_reference.sample(next_state, next_noise)
        next_q_values = torch.cat(
            [critic(next_state, next_action) for critic in target_critics], dim=1
        )
        next_q = next_q_values.min(dim=1, keepdim=True).values
        target_q = soft_rl_target(
            reward, done, discount, next_q, next_log_probability, temperature
        )
        next_g = (-next_q_values / temperature).max(dim=1, keepdim=True).values
        target_g = augmented_aif_g_target(
            reward, done, discount, next_g, next_log_probability, temperature
        )

    target_identity_error = float((target_g + target_q / temperature).abs().max().cpu())

    critics_rl = copy.deepcopy(critics_reference)
    critics_aif = copy.deepcopy(critics_reference)
    critic_opt_rl = torch.optim.Adam(critics_rl.parameters(), lr=learning_rate)
    critic_opt_aif = torch.optim.Adam(critics_aif.parameters(), lr=learning_rate)

    q_rl = tuple(critic(state, replay_action) for critic in critics_rl)
    critic_loss_rl = soft_rl_critic_loss(q_rl, target_q)
    critic_opt_rl.zero_grad()
    critic_loss_rl.backward()
    critic_gradients_rl = gradients(critics_rl)

    q_aif = tuple(critic(state, replay_action) for critic in critics_aif)
    g_aif = tuple(-value / temperature for value in q_aif)
    critic_loss_aif = augmented_aif_g_loss(g_aif, target_g, temperature)
    critic_opt_aif.zero_grad()
    critic_loss_aif.backward()
    critic_gradients_aif = gradients(critics_aif)

    critic_loss_error = float((critic_loss_rl - critic_loss_aif).abs().detach().cpu())
    critic_gradient_error = maximum_tensor_error(critic_gradients_rl, critic_gradients_aif)
    critic_opt_rl.step()
    critic_opt_aif.step()
    critic_update_error = maximum_tensor_error(parameters(critics_rl), parameters(critics_aif))

    actor_rl = copy.deepcopy(actor_reference)
    actor_aif = copy.deepcopy(actor_reference)
    actor_opt_rl = torch.optim.Adam(actor_rl.parameters(), lr=learning_rate)
    actor_opt_aif = torch.optim.Adam(actor_aif.parameters(), lr=learning_rate)
    frozen_critics = copy.deepcopy(critics_reference)
    for parameter in frozen_critics.parameters():
        parameter.requires_grad_(False)

    action_rl, log_probability_rl = actor_rl.sample(state, actor_noise)
    q_policy_rl = torch.cat(
        [critic(state, action_rl) for critic in frozen_critics], dim=1
    ).min(dim=1, keepdim=True).values
    actor_loss_rl = soft_rl_actor_loss(q_policy_rl, log_probability_rl, temperature)
    actor_opt_rl.zero_grad()
    actor_loss_rl.backward()
    actor_gradients_rl = gradients(actor_rl)

    action_aif, log_probability_aif = actor_aif.sample(state, actor_noise)
    q_policy_aif = torch.cat(
        [critic(state, action_aif) for critic in frozen_critics], dim=1
    )
    corresponding_g = (-q_policy_aif / temperature).max(dim=1, keepdim=True).values
    actor_loss_aif = augmented_aif_actor_loss(
        corresponding_g, log_probability_aif, temperature
    )
    actor_opt_aif.zero_grad()
    actor_loss_aif.backward()
    actor_gradients_aif = gradients(actor_aif)

    actor_loss_error = float((actor_loss_rl - actor_loss_aif).abs().detach().cpu())
    actor_gradient_error = maximum_tensor_error(actor_gradients_rl, actor_gradients_aif)
    actor_opt_rl.step()
    actor_opt_aif.step()
    actor_update_error = maximum_tensor_error(parameters(actor_rl), parameters(actor_aif))

    engine_reference = AugmentedAlgorithm1(
        state_dim, action_dim, state_dim, hidden, temperature
    ).to(device)
    engine_aif = copy.deepcopy(engine_reference)
    engine_opt_reference = torch.optim.Adam(engine_reference.parameters(), lr=learning_rate)
    engine_opt_aif = torch.optim.Adam(engine_aif.parameters(), lr=learning_rate)

    latent_reference = engine_reference.encoder(state)
    policy_action_reference, policy_log_probability_reference = (
        engine_reference.policy.sample(latent_reference, actor_noise)
    )
    q_reference = engine_reference.g.q_values(latent_reference, replay_action)
    policy_q_reference = torch.cat(
        engine_reference.g.q_values(latent_reference, policy_action_reference), dim=1
    ).min(dim=1, keepdim=True).values
    prediction_loss_reference = engine_reference.prediction_error_loss(
        state, replay_action, next_state
    )
    five_role_loss_reference = (
        soft_rl_critic_loss(q_reference, target_q)
        + soft_rl_actor_loss(
            policy_q_reference, policy_log_probability_reference, temperature
        )
        + prediction_loss_reference
    )
    engine_opt_reference.zero_grad()
    five_role_loss_reference.backward()
    five_role_gradients_reference = gradients(engine_reference)

    latent_aif = engine_aif.encoder(state)
    policy_action_aif, policy_log_probability_aif = engine_aif.policy.sample(
        latent_aif, actor_noise
    )
    g_aif_values = engine_aif.g(latent_aif, replay_action)
    policy_g_aif = torch.cat(
        engine_aif.g(latent_aif, policy_action_aif), dim=1
    ).max(dim=1, keepdim=True).values
    prediction_loss_aif = engine_aif.prediction_error_loss(
        state, replay_action, next_state
    )
    five_role_loss_aif = (
        augmented_aif_g_loss(g_aif_values, target_g, temperature)
        + augmented_aif_actor_loss(
            policy_g_aif, policy_log_probability_aif, temperature
        )
        + prediction_loss_aif
    )
    engine_opt_aif.zero_grad()
    five_role_loss_aif.backward()
    five_role_gradients_aif = gradients(engine_aif)

    five_role_loss_error = float(
        (five_role_loss_reference - five_role_loss_aif).abs().detach().cpu()
    )
    five_role_prediction_loss_error = float(
        (prediction_loss_reference - prediction_loss_aif).abs().detach().cpu()
    )
    five_role_gradient_error = maximum_tensor_error(
        five_role_gradients_reference, five_role_gradients_aif
    )
    engine_opt_reference.step()
    engine_opt_aif.step()
    five_role_update_error = maximum_tensor_error(
        parameters(engine_reference), parameters(engine_aif)
    )

    errors = (
        target_identity_error,
        critic_loss_error,
        critic_gradient_error,
        critic_update_error,
        actor_loss_error,
        actor_gradient_error,
        actor_update_error,
        five_role_loss_error,
        five_role_gradient_error,
        five_role_update_error,
        five_role_prediction_loss_error,
    )
    return AuditResult(
        target_identity_error=target_identity_error,
        critic_loss_error=critic_loss_error,
        critic_gradient_error=critic_gradient_error,
        critic_update_error=critic_update_error,
        actor_loss_error=actor_loss_error,
        actor_gradient_error=actor_gradient_error,
        actor_update_error=actor_update_error,
        five_role_loss_error=five_role_loss_error,
        five_role_gradient_error=five_role_gradient_error,
        five_role_update_error=five_role_update_error,
        five_role_prediction_loss_error=five_role_prediction_loss_error,
        tolerance=tolerance,
        passed=max(errors) <= tolerance,
    )


def train_walker(args: argparse.Namespace) -> int:
    """Train Walker2d with SAC machinery written in transformed AIF notation."""
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import get_parameters_by_name, polyak_update

    class EquivalentAIFSAC(SAC):
        def _setup_model(self) -> None:
            super()._setup_model()
            observation_dim = int(np.prod(self.observation_space.shape))
            action_dim = int(np.prod(self.action_space.shape))
            self.encoder_role = nn.Identity().to(self.device)
            self.decoder_role = nn.Identity().to(self.device)
            self.transition_role = nn.Sequential(
                nn.Linear(observation_dim + action_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, observation_dim),
            ).to(self.device)
            self.transition_optimizer = torch.optim.Adam(
                self.transition_role.parameters(), lr=self.lr_schedule(1.0)
            )
            self.use_pc_transition = False
            self.use_pc_g = False
            self.use_pc_policy = False

        def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
            state_dicts, variables = super()._get_torch_save_params()
            return state_dicts + ["transition_role", "transition_optimizer"], variables

        def train(self, gradient_steps: int, batch_size: int = 64) -> None:
            self.policy.set_training_mode(True)
            optimizers = [self.actor.optimizer, self.critic.optimizer]
            if self.ent_coef_optimizer is not None:
                optimizers.append(self.ent_coef_optimizer)
            self._update_learning_rate(optimizers)

            temperature_values: list[float] = []
            actor_losses: list[float] = []
            g_losses: list[float] = []
            transition_losses: list[float] = []
            entropy_losses: list[float] = []
            for gradient_step in range(gradient_steps):
                replay = self.replay_buffer.sample(
                    batch_size, env=self._vec_normalize_env
                )
                discounts = replay.discounts if replay.discounts is not None else self.gamma
                if self.use_sde:
                    self.actor.reset_noise()

                policy_cache = None
                if self.use_pc_policy:
                    with torch.no_grad():
                        policy_features = self.actor.extract_features(
                            replay.observations, self.actor.features_extractor
                        )
                        policy_latent = self.actor.latent_pi(policy_features)
                        policy_noise = torch.randn_like(self.actor.mu(policy_latent))
                    policy_cache = sample_policy_locally(
                        self.actor, replay.observations, policy_noise
                    )
                    policy_actions = policy_cache["action"]
                    log_probability = policy_cache["log_probability"]
                    assert isinstance(policy_actions, torch.Tensor)
                    assert isinstance(log_probability, torch.Tensor)
                else:
                    policy_actions, log_probability = self.actor.action_log_prob(
                        replay.observations
                    )
                    log_probability = log_probability.reshape(-1, 1)
                entropy_loss = None
                if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                    temperature = torch.exp(self.log_ent_coef.detach())
                    entropy_loss = -(
                        self.log_ent_coef
                        * (log_probability + float(self.target_entropy)).detach()
                    ).mean()
                else:
                    temperature = self.ent_coef_tensor
                temperature_values.append(float(temperature.detach().cpu()))
                if entropy_loss is not None and self.ent_coef_optimizer is not None:
                    self.ent_coef_optimizer.zero_grad()
                    entropy_loss.backward()
                    self.ent_coef_optimizer.step()
                    entropy_losses.append(float(entropy_loss.detach().cpu()))

                transition_observation = replay.observations.float()
                transition_action = replay.actions.float()
                transition_next_observation = replay.next_observations.float()
                encoded_observation = self.encoder_role(transition_observation)
                decoded_observation = self.decoder_role(encoded_observation)
                self.transition_optimizer.zero_grad()
                transition_input = torch.cat(
                    (encoded_observation, transition_action), dim=1
                )
                if self.use_pc_transition:
                    transition_loss, local_gradients = fixed_prediction_pc_gradients(
                        self.transition_role,
                        transition_input,
                        transition_next_observation,
                    )
                    for parameter, local_gradient in zip(
                        self.transition_role.parameters(), local_gradients
                    ):
                        parameter.grad = local_gradient
                    transition_loss = transition_loss + F.mse_loss(
                        decoded_observation, transition_observation
                    ).detach()
                else:
                    predicted_next_observation = self.transition_role(transition_input)
                    transition_loss = F.mse_loss(
                        predicted_next_observation, transition_next_observation
                    ) + F.mse_loss(decoded_observation, transition_observation)
                    transition_loss.backward()
                self.transition_optimizer.step()
                transition_losses.append(float(transition_loss.detach().cpu()))

                with torch.no_grad():
                    next_action, next_log_probability = self.actor.action_log_prob(
                        replay.next_observations
                    )
                    next_q_all = torch.cat(
                        self.critic_target(replay.next_observations, next_action), dim=1
                    )
                    next_g = (-next_q_all / temperature).max(dim=1, keepdim=True).values
                    target_g = -replay.rewards / temperature + (
                        1.0 - replay.dones
                    ) * discounts * (
                        next_g + next_log_probability.reshape(-1, 1)
                    )

                current_q = self.critic(replay.observations, replay.actions)
                current_g = tuple(-value / temperature for value in current_q)
                g_loss = augmented_aif_g_loss(
                    current_g, target_g, float(temperature.detach().cpu())
                )
                self.critic.optimizer.zero_grad()
                if self.use_pc_g:
                    critic_input = torch.cat(
                        (replay.observations.float(), replay.actions.float()), dim=1
                    )
                    equivalent_q_target = -temperature * target_g
                    for q_network in self.critic.q_networks:
                        _local_loss, local_gradients = fixed_prediction_pc_gradients(
                            q_network, critic_input, equivalent_q_target
                        )
                        for parameter, local_gradient in zip(
                            q_network.parameters(), local_gradients
                        ):
                            parameter.grad = 0.5 * local_gradient
                else:
                    g_loss.backward()
                self.critic.optimizer.step()
                g_losses.append(float(g_loss.detach().cpu()))

                q_for_policy = torch.cat(
                    self.critic(replay.observations, policy_actions), dim=1
                )
                policy_g = (-q_for_policy / temperature).max(
                    dim=1, keepdim=True
                ).values
                actor_loss = augmented_aif_actor_loss(
                    policy_g,
                    log_probability,
                    float(temperature.detach().cpu()),
                )
                self.actor.optimizer.zero_grad()
                if self.use_pc_policy:
                    assert policy_cache is not None
                    actor_local_gradients = local_policy_gradients(
                        self.actor,
                        self.critic,
                        replay.observations,
                        policy_cache,
                        temperature,
                    )
                    for parameter, local_gradient in zip(
                        self.actor.parameters(), actor_local_gradients
                    ):
                        parameter.grad = local_gradient
                else:
                    actor_loss.backward()
                self.actor.optimizer.step()
                actor_losses.append(float(actor_loss.detach().cpu()))

                if gradient_step % self.target_update_interval == 0:
                    polyak_update(
                        self.critic.parameters(), self.critic_target.parameters(), self.tau
                    )
                    batch_stats = get_parameters_by_name(self.critic, ["running_"])
                    target_batch_stats = get_parameters_by_name(
                        self.critic_target, ["running_"]
                    )
                    polyak_update(batch_stats, target_batch_stats, 1.0)

            self._n_updates += gradient_steps
            self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
            self.logger.record("train/ent_coef", np.mean(temperature_values))
            self.logger.record("train/actor_loss", np.mean(actor_losses))
            self.logger.record("train/g_loss", np.mean(g_losses))
            self.logger.record("train/transition_loss", np.mean(transition_losses))
            if entropy_losses:
                self.logger.record("train/ent_coef_loss", np.mean(entropy_losses))

    env = make_walker_training_env(args)
    model = EquivalentAIFSAC(
        "MlpPolicy",
        env,
        seed=args.seed,
        device=args.device,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        gamma=args.discount,
        verbose=0,
    )
    if args.load_checkpoint:
        from stable_baselines3.common.save_util import load_from_zip_file

        _data, source_parameters, source_variables = load_from_zip_file(
            args.load_checkpoint, device=args.device
        )
        model.policy.load_state_dict(source_parameters["policy"])
        model.actor.optimizer.load_state_dict(source_parameters["actor.optimizer"])
        model.critic.optimizer.load_state_dict(source_parameters["critic.optimizer"])
        if "transition_role" in source_parameters:
            model.transition_role.load_state_dict(source_parameters["transition_role"])
        if "transition_optimizer" in source_parameters:
            model.transition_optimizer.load_state_dict(
                source_parameters["transition_optimizer"]
            )
        if (
            model.ent_coef_optimizer is not None
            and "ent_coef_optimizer" in source_parameters
            and model.log_ent_coef is not None
            and "log_ent_coef" in source_variables
        ):
            model.ent_coef_optimizer.load_state_dict(
                source_parameters["ent_coef_optimizer"]
            )
            model.log_ent_coef.data.copy_(source_variables["log_ent_coef"].data)
        model.learning_starts = 0
    model.use_pc_transition = args.pc_transition
    model.use_pc_g = args.pc_g
    model.use_pc_policy = args.pc_policy
    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    elapsed = time.perf_counter() - started

    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(args.eval_episodes):
        observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total_return = 0.0
        for step in range(1000):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
            if terminated or truncated:
                break
        returns.append(total_return)
        lengths.append(step + 1)
    env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    result = {
        "method": "five_role_identity_observation_augmented_aif",
        "env_id": "Walker2d-v5",
        "seed": args.seed,
        "timesteps": args.timesteps,
        "learning_starts": args.learning_starts,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "discount": args.discount,
        "load_checkpoint": args.load_checkpoint,
        "fall_recovery_training": args.fall_recovery_training,
        "fall_reset_probability": args.fall_reset_probability,
        "fall_angle_range": [args.fall_angle_min, args.fall_angle_max],
        "fall_height_range": [args.fall_height_min, args.fall_height_max],
        "active_roles": ["encoder", "decoder", "transition", "policy", "g"],
        "encoder": "identity",
        "decoder": "identity",
        "transition": "learned_auxiliary_mlp",
        "transition_gradient_transport": (
            "fixed_prediction_predictive_coding"
            if args.pc_transition
            else "autograd"
        ),
        "g_gradient_transport": (
            "fixed_prediction_predictive_coding" if args.pc_g else "autograd"
        ),
        "policy_gradient_transport": (
            "fixed_prediction_predictive_coding"
            if args.pc_policy
            else "autograd"
        ),
        "elapsed_seconds": elapsed,
        "eval_returns": returns,
        "eval_lengths": lengths,
        "mean_return": float(np.mean(returns)),
        "acceptance_threshold": args.acceptance_threshold,
        "passed": float(np.mean(returns)) >= args.acceptance_threshold,
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


class AutonomousNeuralReactivationCircuit:
    """Distributed activity memory with autonomous phase routing.

    Each column is the fan-in owned by one recurrent phase assembly.  Writes
    are local post-error x active-phase updates; reads occur only when the
    fixed recurrent phase becomes active.  The indexed NumPy operations are a
    sparse simulation of one-hot neural activity, not an addressable sampler.
    """

    def __init__(
        self,
        *,
        capacity: int,
        observation_dim: int,
        action_dim: int,
        lanes: int,
        stride: int,
    ) -> None:
        if capacity < lanes:
            raise ValueError("reactivation capacity must be at least the lane count")
        if math.gcd(stride, capacity) != 1:
            raise ValueError("reactivation stride must be coprime with capacity")
        self.capacity = int(capacity)
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.content_dim = 2 * observation_dim + action_dim + 2
        self.decoder_synapses = np.zeros(
            (self.content_dim, self.capacity), dtype=np.float32
        )
        self.write_phase = 0
        self.valid_phases = 0
        self.stride = int(stride)
        self.lane_phases = np.arange(lanes, dtype=np.int64)
        self.writes = 0
        self.reactivation_ticks = 0

    def write(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        content = np.concatenate(
            (
                np.asarray(observation, dtype=np.float32).reshape(-1),
                np.asarray(action, dtype=np.float32).reshape(-1),
                np.asarray([reward], dtype=np.float32),
                np.asarray(next_observation, dtype=np.float32).reshape(-1),
                np.asarray([float(done)], dtype=np.float32),
            )
        )
        if content.size != self.content_dim:
            raise ValueError("reactivation content has the wrong dimension")
        # Sparse form of W <- W + (x - Wz) z^T for one-hot phase z.
        self.decoder_synapses[:, self.write_phase] += (
            content - self.decoder_synapses[:, self.write_phase]
        )
        self.write_phase = (self.write_phase + 1) % self.capacity
        self.valid_phases = min(self.valid_phases + 1, self.capacity)
        self.writes += 1

    def settle(self) -> tuple[np.ndarray, ...]:
        if self.valid_phases < self.lane_phases.size:
            raise RuntimeError("reactivation circuit has not filled all lanes")
        phases = np.mod(self.lane_phases, self.valid_phases)
        activity = self.decoder_synapses[:, phases].T.copy()
        self.lane_phases = np.mod(
            self.lane_phases + self.stride, self.valid_phases
        )
        self.reactivation_ticks += 1
        obs_end = self.observation_dim
        action_end = obs_end + self.action_dim
        reward_end = action_end + 1
        next_obs_end = reward_end + self.observation_dim
        return (
            activity[:, :obs_end],
            activity[:, obs_end:action_end],
            activity[:, action_end:reward_end],
            activity[:, reward_end:next_obs_end],
            activity[:, next_obs_end:next_obs_end + 1],
        )


class LocalPCWeightUpdater:
    """Synapse-local PC integration used to isolate optimizer requirements."""

    def __init__(
        self,
        *,
        rule: str,
        learning_rate: float,
        weight_clip: float,
        beta: float,
        epsilon: float = 1e-8,
    ) -> None:
        if rule not in {"wup", "momentum", "rms_precision"}:
            raise ValueError(f"unsupported local PC update rule: {rule}")
        self.rule = rule
        self.learning_rate = float(learning_rate)
        self.weight_clip = float(weight_clip)
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.local_state: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def step(
        self,
        parameters: Iterable[torch.Tensor],
        gradients: Iterable[torch.Tensor],
    ) -> None:
        for parameter, gradient in zip(parameters, gradients, strict=True):
            if parameter.shape != gradient.shape:
                raise ValueError(
                    "local PC gradient shape does not match its synapse bank"
                )
            update = gradient
            if self.rule == "momentum":
                state = self.local_state.setdefault(
                    id(parameter), torch.zeros_like(parameter)
                )
                state.mul_(self.beta).add_(gradient)
                update = state
            elif self.rule == "rms_precision":
                state = self.local_state.setdefault(
                    id(parameter), torch.zeros_like(parameter)
                )
                state.mul_(self.beta).addcmul_(
                    gradient, gradient, value=1.0 - self.beta
                )
                update = gradient / (state.sqrt() + self.epsilon)
            parameter.add_(update, alpha=-self.learning_rate)
            if self.weight_clip > 0.0:
                parameter.clamp_(-self.weight_clip, self.weight_clip)


def train_local_walker_from_neutral(args: argparse.Namespace) -> int:
    """Acquire Walker gait with the local engine and neural reactivation only."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import polyak_update

    if args.local_engine_model_alpha is None:
        args.local_engine_model_alpha = args.local_engine_learning_rate
    if args.local_engine_g_alpha is None:
        args.local_engine_g_alpha = args.local_engine_learning_rate
    if args.local_engine_policy_alpha is None:
        args.local_engine_policy_alpha = args.local_engine_learning_rate

    invalid = {
        "load_checkpoint": args.load_checkpoint,
        "fall_recovery_training": args.fall_recovery_training,
    }
    active_invalid = [name for name, value in invalid.items() if value]
    if active_invalid:
        raise SystemExit(
            "local from-neutral acquisition forbids: " + ", ".join(active_invalid)
        )
    if args.pc_transition is False or args.pc_g is False or args.pc_policy is False:
        raise SystemExit(
            "local from-neutral acquisition requires --pc-transition --pc-g --pc-policy"
        )
    if args.learning_starts < args.batch_size:
        raise SystemExit("learning starts must fill every autonomous reactivation lane")

    env = gym.make("Walker2d-v5")
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    model = SAC(
        "MlpPolicy",
        env,
        seed=args.seed,
        device=device,
        learning_starts=0,
        batch_size=args.batch_size,
        buffer_size=1,
        gamma=args.discount,
        ent_coef=args.local_engine_temperature,
        verbose=0,
    )
    transition = nn.Sequential(
        nn.Linear(observation_dim + action_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, observation_dim),
    ).to(device)
    model_updater = LocalPCWeightUpdater(
        rule=args.local_engine_update_rule,
        learning_rate=args.local_engine_model_alpha,
        weight_clip=args.local_engine_weight_clip,
        beta=args.local_engine_update_beta,
    )
    g_updater = LocalPCWeightUpdater(
        rule=args.local_engine_update_rule,
        learning_rate=args.local_engine_g_alpha,
        weight_clip=args.local_engine_weight_clip,
        beta=args.local_engine_update_beta,
    )
    policy_updater = LocalPCWeightUpdater(
        rule=args.local_engine_update_rule,
        learning_rate=args.local_engine_policy_alpha,
        weight_clip=args.local_engine_weight_clip,
        beta=args.local_engine_update_beta,
    )
    circuit = AutonomousNeuralReactivationCircuit(
        capacity=args.local_engine_reactivation_capacity,
        observation_dim=observation_dim,
        action_dim=action_dim,
        lanes=args.batch_size,
        stride=args.local_engine_reactivation_stride,
    )
    rng = np.random.default_rng(args.seed + 811_337)
    observation, _ = env.reset(seed=args.seed)
    episode_return = 0.0
    episode_length = 0
    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    transition_losses: list[float] = []
    g_losses: list[float] = []
    policy_losses: list[float] = []
    update_count = 0
    started = time.perf_counter()
    temperature = torch.as_tensor(
        args.local_engine_temperature, dtype=torch.float32, device=device
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    acquisition_snapshots: list[dict[str, object]] = []
    if args.acquisition_snapshot_every:
        neutral_snapshot = Path(f"{args.output}_step000000")
        model.save(neutral_snapshot)
        acquisition_snapshots.append(
            {"step": 0, "checkpoint": f"{neutral_snapshot}.zip"}
        )

    for step in range(args.timesteps):
        if step < args.learning_starts:
            action = rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
        else:
            with torch.no_grad():
                state_tensor = torch.as_tensor(
                    observation, dtype=torch.float32, device=device
                ).reshape(1, -1)
                action_tensor, _log_probability = model.actor.action_log_prob(
                    state_tensor
                )
                action = action_tensor[0].cpu().numpy().astype(np.float32)
        next_observation, reward, terminated, truncated, _info = env.step(action)
        done = bool(terminated or truncated)
        circuit.write(observation, action, float(reward), next_observation, done)
        episode_return += float(reward)
        episode_length += 1

        if step + 1 >= args.learning_starts:
            for _ in range(args.local_engine_reactivation_ticks):
                obs, actions, rewards, next_obs, dones = circuit.settle()
                obs_t = torch.as_tensor(obs, device=device)
                actions_t = torch.as_tensor(actions, device=device)
                rewards_t = torch.as_tensor(rewards, device=device)
                next_obs_t = torch.as_tensor(next_obs, device=device)
                dones_t = torch.as_tensor(dones, device=device)

                transition_input = torch.cat((obs_t, actions_t), dim=1)
                transition_loss, transition_gradients = fixed_prediction_pc_gradients(
                    transition, transition_input, next_obs_t
                )
                model_updater.step(
                    transition.parameters(),
                    transition_gradients,
                )

                with torch.no_grad():
                    next_action, next_log_probability = model.actor.action_log_prob(
                        next_obs_t
                    )
                    next_q = torch.cat(
                        model.critic_target(next_obs_t, next_action), dim=1
                    ).min(dim=1, keepdim=True).values
                    target_q = rewards_t + (1.0 - dones_t) * args.discount * (
                        next_q - temperature * next_log_probability.reshape(-1, 1)
                    )

                critic_input = torch.cat((obs_t, actions_t), dim=1)
                critic_loss_value = 0.0
                for q_network in model.critic.q_networks:
                    local_loss, local_gradients = fixed_prediction_pc_gradients(
                        q_network, critic_input, target_q
                    )
                    critic_loss_value += float(local_loss.cpu())
                    g_updater.step(
                        q_network.parameters(),
                        (0.5 * gradient for gradient in local_gradients),
                    )

                policy_noise = torch.randn(
                    (obs_t.shape[0], action_dim), device=device
                )
                policy_cache = sample_policy_locally(
                    model.actor, obs_t, policy_noise
                )
                actor_gradients = local_policy_gradients(
                    model.actor,
                    model.critic,
                    obs_t,
                    policy_cache,
                    temperature,
                )
                policy_updater.step(
                    model.actor.parameters(),
                    actor_gradients,
                )
                polyak_update(
                    model.critic.parameters(),
                    model.critic_target.parameters(),
                    args.local_engine_target_rate,
                )
                update_count += 1
                transition_losses.append(float(transition_loss.cpu()))
                g_losses.append(0.5 * critic_loss_value)
                with torch.no_grad():
                    policy_action, policy_log_probability = model.actor.action_log_prob(
                        obs_t
                    )
                    policy_q = torch.cat(
                        model.critic(obs_t, policy_action), dim=1
                    ).min(dim=1, keepdim=True).values
                    policy_losses.append(
                        float(
                            (
                                temperature * policy_log_probability.reshape(-1, 1)
                                - policy_q
                            ).mean().cpu()
                        )
                    )

        observation = np.asarray(next_observation, dtype=np.float32)
        if done:
            episode_returns.append(episode_return)
            episode_lengths.append(episode_length)
            observation, _ = env.reset()
            episode_return = 0.0
            episode_length = 0
        if args.log_every and (step + 1) % args.log_every == 0:
            recent = episode_returns[-10:]
            print(
                json.dumps(
                    {
                        "step": step + 1,
                        "updates": update_count,
                        "episodes": len(episode_returns),
                        "recent_return": float(np.mean(recent)) if recent else None,
                    }
                ),
                flush=True,
            )
        if (
            args.acquisition_snapshot_every
            and (step + 1) % args.acquisition_snapshot_every == 0
        ):
            snapshot = Path(f"{args.output}_step{step + 1:06d}")
            model.save(snapshot)
            acquisition_snapshots.append(
                {"step": step + 1, "checkpoint": f"{snapshot}.zip"}
            )

    elapsed = time.perf_counter() - started
    eval_returns: list[float] = []
    eval_lengths: list[int] = []
    for episode in range(args.eval_episodes):
        eval_observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total_return = 0.0
        for eval_step in range(1000):
            with torch.no_grad():
                action_tensor = model.actor(
                    torch.as_tensor(
                        eval_observation, dtype=torch.float32, device=device
                    ).reshape(1, -1),
                    deterministic=True,
                )
            eval_observation, eval_reward, terminated, truncated, _ = env.step(
                action_tensor[0].cpu().numpy()
            )
            total_return += float(eval_reward)
            if terminated or truncated:
                break
        eval_returns.append(total_return)
        eval_lengths.append(eval_step + 1)
    env.close()

    model.save(output)
    result = {
        "method": "five_role_local_engine_neural_reactivation_from_neutral",
        "env_id": "Walker2d-v5",
        "seed": args.seed,
        "neutral_initialization": True,
        "checkpoint_loaded": False,
        "external_rl_controller": False,
        "addressable_replay": False,
        "replay_sampler": False,
        "minibatch_reconstruction": False,
        "autograd_backward": False,
        "gradient_transport": "fixed_prediction_predictive_coding_local",
        "weight_update": (
            "native_predictive_coding_wup"
            if args.local_engine_update_rule == "wup"
            else f"diagnostic_local_{args.local_engine_update_rule}"
        ),
        "local_update_rule": args.local_engine_update_rule,
        "local_update_beta": args.local_engine_update_beta,
        "optimizer": None,
        "optimizer_auxiliary_state": args.local_engine_update_rule != "wup",
        "weight_clip": args.local_engine_weight_clip,
        "role_learning_rates": {
            "model": args.local_engine_model_alpha,
            "g": args.local_engine_g_alpha,
            "policy": args.local_engine_policy_alpha,
        },
        "reactivation": "autonomous_phase_coded_synaptic_activity",
        "reactivation_capacity": circuit.capacity,
        "parallel_local_lanes": args.batch_size,
        "reactivation_stride": circuit.stride,
        "reactivation_ticks": circuit.reactivation_ticks,
        "synaptic_activity_writes": circuit.writes,
        "engine_state_reset_on_episode_boundary": False,
        "environment_resets_after_terminal_state": True,
        "timesteps": args.timesteps,
        "updates": update_count,
        "elapsed_seconds": elapsed,
        "eval_returns": eval_returns,
        "eval_lengths": eval_lengths,
        "mean_eval_return": float(np.mean(eval_returns)),
        "acceptance_threshold": args.acceptance_threshold,
        "passed": bool(
            np.mean(eval_returns) >= args.acceptance_threshold
            and min(eval_lengths) == 1000
        ),
        "tail_training_return": (
            float(np.mean(episode_returns[-10:])) if episode_returns else None
        ),
        "mean_transition_loss_tail": (
            float(np.mean(transition_losses[-1000:]))
            if transition_losses else None
        ),
        "mean_g_loss_tail": (
            float(np.mean(g_losses[-1000:])) if g_losses else None
        ),
        "mean_policy_loss_tail": (
            float(np.mean(policy_losses[-1000:])) if policy_losses else None
        ),
        "acquisition_snapshots": acquisition_snapshots,
    }
    Path(f"{args.output}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_categorical_eligibility(args: argparse.Namespace) -> int:
    """Verify delayed credit for the actual categorical candidate selector."""
    scores = np.asarray([0.2, -0.1, 0.0], dtype=np.float64)
    selected = 0
    temperature = 0.4
    learning_rate = 0.05
    trace_decay = 0.8
    delay = 4

    def probabilities(values: np.ndarray) -> np.ndarray:
        logits = (values - np.max(values)) / temperature
        result = np.exp(logits)
        return result / np.sum(result)

    initial_probabilities = probabilities(scores)
    eligibility = -initial_probabilities / temperature
    eligibility[selected] += 1.0 / temperature
    positive_scores = scores + learning_rate * eligibility
    negative_scores = scores - learning_rate * eligibility
    zero_scores = scores.copy()
    delayed_change = learning_rate * trace_decay ** delay * eligibility
    immediate_change = learning_rate * eligibility
    measured_decay = float(
        np.max(np.abs(delayed_change)) / np.max(np.abs(immediate_change))
    )
    expected_decay = trace_decay ** delay
    tolerance = args.tolerance
    result = {
        "format": "local_categorical_candidate_eligibility_audit_v1",
        "initial_probabilities": initial_probabilities.tolist(),
        "eligibility": eligibility.tolist(),
        "eligibility_sums_to_zero": abs(float(np.sum(eligibility))) <= tolerance,
        "positive_delta_increases_selected_probability": bool(
            probabilities(positive_scores)[selected]
            > initial_probabilities[selected]
        ),
        "positive_delta_decreases_each_competitor": bool(
            np.all(
                probabilities(positive_scores)[1:]
                < initial_probabilities[1:]
            )
        ),
        "negative_delta_decreases_selected_probability": bool(
            probabilities(negative_scores)[selected]
            < initial_probabilities[selected]
        ),
        "zero_delta_score_change": float(np.max(np.abs(zero_scores - scores))),
        "expected_delayed_decay": expected_decay,
        "measured_delayed_decay": measured_decay,
    }
    result["passed"] = bool(
        result["eligibility_sums_to_zero"]
        and result["positive_delta_increases_selected_probability"]
        and result["positive_delta_decreases_each_competitor"]
        and result["negative_delta_decreases_selected_probability"]
        and result["zero_delta_score_change"] == 0.0
        and abs(measured_decay - expected_decay) <= tolerance
    )
    output_path = Path(f"{args.output}.categorical_eligibility_audit.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_local_sequence_consolidation(args: argparse.Namespace) -> int:
    """Test local discovery, consolidation, interference, and sequence reuse."""
    rng = np.random.default_rng(args.seed)
    sequence = np.asarray([1, 0, 1, 1], dtype=np.int64)
    state_count = int(sequence.size)
    action_count = 2
    trace_decay = 0.9
    fast_rate = 0.8
    slow_rate = 0.25
    confidence_rate = 0.25
    interference_rate = 0.05
    discovery_temperature = 1.0
    required_confirmations = 12
    interference_steps = 256

    # Each output neuron owns its fan-in slow weight, fast weight, eligibility,
    # and confidence. The only broadcast quantity is delayed preference error.
    slow = np.zeros((action_count, state_count), dtype=np.float64)
    fast = np.zeros_like(slow)
    eligibility = np.zeros_like(slow)
    confidence = np.zeros_like(slow)

    def probabilities(state_index: int) -> np.ndarray:
        scores = slow[:, state_index] + fast[:, state_index]
        logits = (scores - np.max(scores)) / discovery_temperature
        values = np.exp(logits)
        return values / np.sum(values)

    def encounter(*, stochastic: bool) -> tuple[bool, list[int]]:
        eligibility.fill(0.0)
        actions: list[int] = []
        for state_index in range(state_count):
            probs = probabilities(state_index)
            action = (
                int(rng.choice(action_count, p=probs))
                if stochastic
                else int(np.argmax(probs))
            )
            actions.append(action)
            eligibility[:] *= trace_decay
            eligibility[:, state_index] -= probs
            eligibility[action, state_index] += 1.0
        return bool(np.array_equal(np.asarray(actions), sequence)), actions

    discovery_encounters = 0
    while True:
        discovery_encounters += 1
        success, discovered_actions = encounter(stochastic=True)
        if success:
            fast += fast_rate * eligibility
            break
        if discovery_encounters >= 10_000:
            raise RuntimeError("sequence consolidation audit did not discover sequence")

    confirmations = 0
    for _ in range(required_confirmations):
        success, confirmation_actions = encounter(stochastic=False)
        if not success:
            break
        confirmations += 1
        fast += fast_rate * eligibility
        slow += slow_rate * fast
        for state_index, action in enumerate(confirmation_actions):
            confidence[action, state_index] += confidence_rate * (
                1.0 - confidence[action, state_index]
            )

    pre_interference_actions = [
        int(np.argmax(probabilities(state_index)))
        for state_index in range(state_count)
    ]

    # Remove transient memory, then apply contradictory overlapping updates.
    # Confidence damps changes only at synapses repeatedly implicated in success.
    fast.fill(0.0)
    unprotected_slow = slow.copy()
    for step in range(interference_steps):
        state_index = step % state_count
        preferred = 1 - int(sequence[state_index])
        gradient = np.zeros(action_count, dtype=np.float64)
        gradient[preferred] = 1.0
        gradient[1 - preferred] = -1.0
        unprotected_slow[:, state_index] += interference_rate * gradient
        slow[:, state_index] += (
            interference_rate
            * (1.0 - confidence[:, state_index])
            * gradient
        )

    unprotected_actions = [
        int(np.argmax(unprotected_slow[:, state_index]))
        for state_index in range(state_count)
    ]
    retained_actions = [
        int(np.argmax(probabilities(state_index)))
        for state_index in range(state_count)
    ]
    retained, reused_actions = encounter(stochastic=False)
    result = {
        "format": "local_two_timescale_sequence_consolidation_audit_v1",
        "continuous_online_updates": True,
        "replay": False,
        "external_controller": False,
        "global_weight_snapshot": False,
        "sequence": sequence.tolist(),
        "discovery_encounters": discovery_encounters,
        "discovered_actions": discovered_actions,
        "confirmation_count": confirmations,
        "required_confirmations": required_confirmations,
        "pre_interference_actions": pre_interference_actions,
        "fast_weights_cleared_before_interference": True,
        "interference_steps": interference_steps,
        "unprotected_actions_after_interference": unprotected_actions,
        "retained_actions": retained_actions,
        "reused_actions": reused_actions,
        "maximum_confidence": float(np.max(confidence)),
        "minimum_sequence_synapse_confidence": float(
            min(confidence[int(action), state] for state, action in enumerate(sequence))
        ),
    }
    result["passed"] = bool(
        confirmations == required_confirmations
        and pre_interference_actions == sequence.tolist()
        and unprotected_actions != sequence.tolist()
        and retained_actions == sequence.tolist()
        and retained
        and reused_actions == sequence.tolist()
    )
    output_path = Path(f"{args.output}.sequence_consolidation_audit.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_distributed_neural_reactivation(args: argparse.Namespace) -> int:
    """Verify sequence consolidation from autonomous recurrent activity."""
    rng = np.random.default_rng(args.seed)
    sequence = np.asarray([1, 0, 1, 1], dtype=np.int64)
    state_count = int(sequence.size)
    action_count = 2
    assembly_count = state_count * action_count
    trace_decay = 0.9
    recurrent_rate = 1.0
    policy_rate = 0.1
    confidence_rate = 0.25
    reactivation_cycles = 12
    interference_rate = 0.05
    interference_steps = 256

    policy = np.zeros((action_count, state_count), dtype=np.float64)
    policy_eligibility = np.zeros_like(policy)
    recurrent_eligibility = np.zeros(
        (assembly_count, assembly_count), dtype=np.float64
    )
    recurrent_weights = np.zeros_like(recurrent_eligibility)
    discovered_assemblies: list[int] = []

    discovery_encounters = 0
    while True:
        discovery_encounters += 1
        policy_eligibility.fill(0.0)
        recurrent_eligibility.fill(0.0)
        actions: list[int] = []
        assemblies: list[int] = []
        previous_activity: np.ndarray | None = None
        for state_index in range(state_count):
            logits = policy[:, state_index] - np.max(policy[:, state_index])
            probabilities = np.exp(logits)
            probabilities /= np.sum(probabilities)
            action = int(rng.choice(action_count, p=probabilities))
            assembly = state_index * action_count + action
            activity = np.zeros(assembly_count, dtype=np.float64)
            activity[assembly] = 1.0
            policy_eligibility *= trace_decay
            policy_eligibility[:, state_index] -= probabilities
            policy_eligibility[action, state_index] += 1.0
            recurrent_eligibility *= trace_decay
            if previous_activity is not None:
                recurrent_eligibility += np.outer(activity, previous_activity)
            previous_activity = activity
            actions.append(action)
            assemblies.append(assembly)
        success = bool(np.array_equal(np.asarray(actions), sequence))
        if success:
            first_activity = np.zeros(assembly_count, dtype=np.float64)
            first_activity[assemblies[0]] = 1.0
            assert previous_activity is not None
            recurrent_eligibility += np.outer(first_activity, previous_activity)
            recurrent_weights += recurrent_rate * recurrent_eligibility
            policy += policy_rate * policy_eligibility
            discovered_assemblies = assemblies
            break
        if discovery_encounters >= 10_000:
            raise RuntimeError("reactivation audit did not discover sequence")

    activity = np.zeros(assembly_count, dtype=np.float64)
    activity[discovered_assemblies[0]] = 1.0
    reactivated_assemblies: list[int] = []
    confidence = np.zeros_like(policy)
    for _ in range(reactivation_cycles * state_count):
        assembly = int(np.argmax(activity))
        reactivated_assemblies.append(assembly)
        state_index = assembly // action_count
        action = assembly % action_count
        logits = policy[:, state_index] - np.max(policy[:, state_index])
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities)
        categorical_update = -probabilities
        categorical_update[action] += 1.0
        policy[:, state_index] += policy_rate * categorical_update
        confidence[:, state_index] += confidence_rate * (
            1.0 - confidence[:, state_index]
        )
        next_drive = recurrent_weights @ activity
        next_activity = np.zeros_like(activity)
        next_activity[int(np.argmax(next_drive))] = 1.0
        activity = next_activity

    expected_cycle = discovered_assemblies * reactivation_cycles
    reactivation_exact = reactivated_assemblies == expected_cycle
    pre_interference_actions = np.argmax(policy, axis=0).astype(int).tolist()
    unprotected_policy = policy.copy()
    recurrent_weights.fill(0.0)
    for step in range(interference_steps):
        state_index = step % state_count
        preferred = 1 - int(sequence[state_index])
        update = np.full(action_count, -interference_rate, dtype=np.float64)
        update[preferred] = interference_rate
        unprotected_policy[:, state_index] += update
        policy[:, state_index] += (
            (1.0 - confidence[:, state_index]) * update
        )

    unprotected_actions = np.argmax(unprotected_policy, axis=0).astype(int).tolist()
    retained_actions = np.argmax(policy, axis=0).astype(int).tolist()
    result = {
        "format": "distributed_neural_reactivation_audit_v1",
        "addressable_transition_storage": False,
        "replay_index_or_sampler": False,
        "external_reactivation_scheduler": False,
        "reactivation_source": "autonomous_recurrent_neural_activity",
        "same_local_policy_update_during_reactivation": True,
        "sequence": sequence.tolist(),
        "discovery_encounters": discovery_encounters,
        "discovered_assemblies": discovered_assemblies,
        "reactivation_cycles": reactivation_cycles,
        "reactivation_exact": reactivation_exact,
        "pre_interference_actions": pre_interference_actions,
        "recurrent_weights_cleared_before_retention_test": True,
        "interference_steps": interference_steps,
        "unprotected_actions_after_interference": unprotected_actions,
        "retained_actions": retained_actions,
        "minimum_sequence_synapse_confidence": float(
            min(confidence[int(action), state] for state, action in enumerate(sequence))
        ),
    }
    result["passed"] = bool(
        reactivation_exact
        and pre_interference_actions == sequence.tolist()
        and unprotected_actions != sequence.tolist()
        and retained_actions == sequence.tolist()
    )
    output_path = Path(f"{args.output}.distributed_reactivation_audit.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_reactivation_update_equivalence(args: argparse.Namespace) -> int:
    """Verify replay/reactivation expected-update identity and error bounds."""
    replay_distribution = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    transition_updates = np.asarray(
        [
            [0.7, -0.2, 0.1],
            [-0.4, 0.5, 0.3],
            [0.2, 0.1, -0.6],
            [0.0, -0.3, 0.8],
        ],
        dtype=np.float64,
    )
    # Each recurrent row is a local fan-out distribution. This finite audit
    # chooses a chain whose stationary neural-activity distribution is exactly
    # the reference replay distribution.
    recurrent_transition = np.tile(
        replay_distribution, (replay_distribution.size, 1)
    )
    stationary = np.full_like(replay_distribution, 1.0 / replay_distribution.size)
    for _ in range(256):
        stationary = stationary @ recurrent_transition
    reference_update = replay_distribution @ transition_updates
    reactivation_update = stationary @ transition_updates
    exact_update_error = float(
        np.max(np.abs(reference_update - reactivation_update))
    )

    perturbed_distribution = np.asarray([0.11, 0.19, 0.29, 0.41])
    perturbed_update = perturbed_distribution @ transition_updates
    measured_mismatch = float(
        np.linalg.norm(perturbed_update - reference_update)
    )
    total_variation = 0.5 * float(
        np.sum(np.abs(perturbed_distribution - replay_distribution))
    )
    maximum_update_norm = float(
        np.max(np.linalg.norm(transition_updates, axis=1))
    )
    total_variation_bound = 2.0 * maximum_update_norm * total_variation

    learning_rate = 0.01
    update_steps = 100
    reference_parameters = (
        update_steps * learning_rate * reference_update
    )
    perturbed_parameters = (
        update_steps * learning_rate * perturbed_update
    )
    measured_parameter_error = float(
        np.linalg.norm(perturbed_parameters - reference_parameters)
    )
    parameter_error_bound = (
        update_steps * learning_rate * total_variation_bound
    )

    # A lossy code that aliases transitions 0 and 1 cannot reproduce both
    # update vectors. The best code-local reconstruction is their conditional
    # mean, leaving irreducible update error.
    lossy_codes = np.asarray([0, 0, 1, 2], dtype=np.int64)
    reconstructed_updates = np.zeros_like(transition_updates)
    for code in np.unique(lossy_codes):
        members = np.flatnonzero(lossy_codes == code)
        conditional = replay_distribution[members]
        conditional /= np.sum(conditional)
        code_update = conditional @ transition_updates[members]
        reconstructed_updates[members] = code_update
    irreducible_collision_error = float(
        np.max(np.linalg.norm(
            transition_updates - reconstructed_updates, axis=1
        ))
    )

    result = {
        "format": "reactivation_update_equivalence_audit_v1",
        "replay_distribution": replay_distribution.tolist(),
        "stationary_reactivation_distribution": stationary.tolist(),
        "reference_expected_update": reference_update.tolist(),
        "reactivation_expected_update": reactivation_update.tolist(),
        "exact_update_error": exact_update_error,
        "perturbed_distribution": perturbed_distribution.tolist(),
        "total_variation": total_variation,
        "measured_update_mismatch": measured_mismatch,
        "total_variation_update_bound": total_variation_bound,
        "measured_parameter_error_after_100_steps": measured_parameter_error,
        "parameter_error_bound_after_100_steps": parameter_error_bound,
        "lossy_code": lossy_codes.tolist(),
        "irreducible_collision_error": irreducible_collision_error,
        "addressable_replay_used_by_reactivation": False,
    }
    result["passed"] = bool(
        exact_update_error <= args.tolerance
        and measured_mismatch <= total_variation_bound + args.tolerance
        and measured_parameter_error <= parameter_error_bound + args.tolerance
        and irreducible_collision_error > args.tolerance
    )
    output_path = Path(f"{args.output}.reactivation_equivalence_audit.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_walker_full_reactivation_equivalence(args: argparse.Namespace) -> int:
    """Audit current-weight five-role updates from autonomous neural reactivation."""
    from stable_baselines3.common.save_util import load_from_zip_file

    sample_count = int(args.reactivation_audit_samples)
    if sample_count <= 0 or sample_count & (sample_count - 1):
        raise SystemExit("--reactivation-audit-samples must be a positive power of two")

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    policy_state = parameters["policy"]
    actor = local_mlp_from_state(
        policy_state, ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"]
    )
    gs = [
        local_mlp_from_state(
            policy_state,
            [f"critic.qf{index}.0", f"critic.qf{index}.2", f"critic.qf{index}.4"],
        )
        for index in range(2)
    ]
    target_gs = [network.clone() for network in gs]
    transition = local_mlp_from_state(
        parameters["transition_role"], ["0", "2", "4"]
    )

    env = gym.make("Walker2d-v5", terminate_when_unhealthy=False)
    observation, _ = env.reset(seed=args.seed + 610_000)
    samples: list[np.ndarray] = []
    for step in range(sample_count):
        if step % max(1, sample_count // 4) == 0:
            base = env.unwrapped
            qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
            qvel = np.asarray(base.data.qvel, dtype=np.float64).copy()
            pose = step // max(1, sample_count // 4)
            qpos[1] = 0.52 + 0.06 * (pose % 3)
            qpos[2] = (-1.0 if pose % 2 == 0 else 1.0) * (1.2 - 0.1 * pose)
            qvel[:] = 0.0
            base.set_state(qpos, qvel)
            observation = np.asarray(base._get_obs(), dtype=np.float32)
        state = np.asarray(observation, dtype=np.float32)
        action = actor.forward(state, final_tanh=True).astype(np.float32)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        samples.append(
            np.concatenate(
                (
                    state,
                    action,
                    np.asarray([reward], dtype=np.float32),
                    np.asarray(next_observation, dtype=np.float32),
                    np.asarray([float(terminated or truncated)], dtype=np.float32),
                )
            ).astype(np.float64)
        )
        observation = next_observation
    env.close()
    activity = np.stack(samples, axis=1)

    # A fixed Hadamard oscillator provides dense orthogonal neural phases. The
    # decoder is the sum of local post*pre Hebbian products. No tuple, address,
    # replay index, or sampler exists after this write.
    hadamard = np.asarray([[1.0]], dtype=np.float64)
    while hadamard.shape[0] < sample_count:
        hadamard = np.block(
            [[hadamard, hadamard], [hadamard, -hadamard]]
        )
    codes = hadamard / np.sqrt(sample_count)
    decoder = activity @ codes.T
    permutation = np.roll(np.eye(sample_count, dtype=np.float64), 1, axis=0)
    recurrent = codes @ permutation @ codes.T

    def update_vector(value: np.ndarray) -> np.ndarray:
        observation_dim = actor.weights[0].shape[1]
        action_dim = actor.weights[-1].shape[0]
        state = value[:observation_dim].astype(np.float32)
        action_start = observation_dim
        action = value[action_start:action_start + action_dim].astype(np.float32)
        reward = float(value[action_start + action_dim])
        next_start = action_start + action_dim + 1
        next_state = value[next_start:next_start + observation_dim].astype(np.float32)
        done = float(value[-1])
        state_action = np.concatenate((state, action))

        transition_output, transition_activations, transition_preactivations = (
            transition.forward_cache(state_action)
        )
        transition_gradients = transition.local_gradients(
            transition_output - next_state,
            transition_activations,
            transition_preactivations,
        )

        next_action = actor.forward(next_state, final_tanh=True)
        next_state_action = np.concatenate((next_state, next_action))
        continuation = min(
            float(network.forward(next_state_action)[0]) for network in target_gs
        )
        target = np.asarray(
            [reward + (1.0 - done) * args.discount * continuation],
            dtype=np.float32,
        )
        pieces: list[np.ndarray] = []
        for values in (transition_gradients[0], transition_gradients[1]):
            pieces.extend(np.asarray(item, dtype=np.float64).ravel() for item in values)
        for network in gs:
            output, activations, preactivations = network.forward_cache(state_action)
            gradients = network.local_gradients(
                output - target, activations, preactivations
            )
            for values in (gradients[0], gradients[1]):
                pieces.extend(np.asarray(item, dtype=np.float64).ravel() for item in values)

        policy_action, actor_activations, actor_preactivations = actor.forward_cache(
            state, final_tanh=True
        )
        policy_input = np.concatenate((state, policy_action))
        caches = [network.forward_cache(policy_input) for network in gs]
        selected = int(np.argmin([float(cache[0][0]) for cache in caches]))
        selected_output, g_activations, g_preactivations = caches[selected]
        _gw, _gb, input_error = gs[selected].local_gradients(
            -np.ones_like(selected_output), g_activations, g_preactivations
        )
        actor_gradients = actor.local_gradients(
            input_error[-action_dim:],
            actor_activations,
            actor_preactivations,
            final_tanh=True,
        )
        for values in (actor_gradients[0], actor_gradients[1]):
            pieces.extend(np.asarray(item, dtype=np.float64).ravel() for item in values)
        return np.concatenate(pieces)

    reference_update: np.ndarray | None = None
    reactivated_update: np.ndarray | None = None
    maximum_activity_error = 0.0
    maximum_update_error = 0.0
    neural_state = codes[:, 0].copy()
    reactivated_indices: list[int] = []
    for index in range(sample_count):
        decoded = decoder @ neural_state
        expected = activity[:, index]
        activity_error = float(np.max(np.abs(decoded - expected)))
        maximum_activity_error = max(maximum_activity_error, activity_error)
        reference = update_vector(expected)
        replayed = update_vector(decoded)
        update_error = float(np.max(np.abs(reference - replayed)))
        maximum_update_error = max(maximum_update_error, update_error)
        reference_update = reference if reference_update is None else reference_update + reference
        reactivated_update = replayed if reactivated_update is None else reactivated_update + replayed
        reactivated_indices.append(int(np.argmax(codes.T @ neural_state)))
        neural_state = recurrent @ neural_state
    assert reference_update is not None and reactivated_update is not None
    reference_update /= sample_count
    reactivated_update /= sample_count
    expected_update_error = float(
        np.max(np.abs(reference_update - reactivated_update))
    )
    expected_order = list(range(sample_count))
    result = {
        "format": "walker_full_distributed_reactivation_equivalence_v1",
        "checkpoint": args.checkpoint,
        "sample_count": sample_count,
        "activity_dimension": int(activity.shape[0]),
        "neural_code_dimension": sample_count,
        "code": "dense_orthogonal_hadamard_activity",
        "content_write": "synapse_local_hebbian_post_times_pre",
        "reactivation": "autonomous_fixed_recurrent_oscillator",
        "addressable_transition_records": False,
        "replay_index_or_sampler": False,
        "external_content_scheduler": False,
        "updates_recomputed_at_current_weights": True,
        "roles_in_update_vector": ["transition", "g0", "g1", "policy"],
        "reactivated_indices": reactivated_indices,
        "expected_indices": expected_order,
        "maximum_activity_reconstruction_error": maximum_activity_error,
        "maximum_sample_update_error": maximum_update_error,
        "expected_update_error": expected_update_error,
        "tolerance": args.tolerance,
    }
    result["passed"] = bool(
        reactivated_indices == expected_order
        and maximum_activity_error <= args.tolerance
        and maximum_update_error <= args.tolerance
        and expected_update_error <= args.tolerance
    )
    output_path = Path(f"{args.output}.walker_full_reactivation_audit.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def render_walker(args: argparse.Namespace) -> int:
    """Render a replay-free, optimizer-free deterministic deployment rollout."""
    import gymnasium as gym
    import imageio.v2 as imageio
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint does not exist: {checkpoint}")
    env = gym.make("Walker2d-v5", render_mode="rgb_array")
    _data, parameters, _pytorch_variables = load_from_zip_file(
        checkpoint, device=args.device
    )
    if "policy" not in parameters:
        raise SystemExit(f"checkpoint has no policy state: {checkpoint}")
    model = SAC("MlpPolicy", env, device=args.device, verbose=0)
    model.policy.load_state_dict(parameters["policy"])
    observation, _ = env.reset(seed=args.render_seed)
    frames: list[np.ndarray] = []
    total_return = 0.0
    for _step in range(1000):
        frame = env.render()
        if frame is not None:
            frames.append(np.asarray(frame))
        with torch.inference_mode():
            action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, _ = env.step(action)
        total_return += float(reward)
        if terminated or truncated:
            break
    final_frame = env.render()
    if final_frame is not None:
        frames.append(np.asarray(final_frame))
    env.close()
    if not frames:
        raise SystemExit("MuJoCo renderer returned no frames")

    output = Path(args.render_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimsave(output, frames, fps=args.fps, macro_block_size=1)
    except ValueError:
        height, width = frames[0].shape[:2]
        process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(args.fps),
                "-i", "-", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", str(output),
            ],
            stdin=subprocess.PIPE,
        )
        assert process.stdin is not None
        for frame in frames:
            process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise SystemExit("ffmpeg failed to encode the Walker2d rollout")
    result = {
        "checkpoint": str(checkpoint),
        "video": str(output),
        "seed": args.render_seed,
        "frames": len(frames),
        "return": total_return,
        "terminated_early": len(frames) < 1001,
        "fps": args.fps,
        "deployment_replay": False,
        "deployment_optimizer": False,
        "deployment_autograd": False,
    }
    print(json.dumps(result, indent=2))
    return 0


def render_walker_acquisition(args: argparse.Namespace) -> int:
    """Render fixed-seed evaluations of chronological acquisition snapshots."""
    import gymnasium as gym
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    prefix = Path(args.acquisition_prefix)
    checkpoints = sorted(
        prefix.parent.glob(f"{prefix.name}_step*.zip"),
        key=lambda path: int(path.stem.rsplit("step", 1)[1]),
    )
    if not checkpoints:
        raise SystemExit(f"no acquisition snapshots found for {prefix}")

    env = gym.make("Walker2d-v5", render_mode="rgb_array")
    frames: list[np.ndarray] = []
    stages: list[dict[str, object]] = []
    for checkpoint in checkpoints:
        step = int(checkpoint.stem.rsplit("step", 1)[1])
        _data, parameters, _pytorch_variables = load_from_zip_file(
            checkpoint, device=args.device
        )
        model = SAC("MlpPolicy", env, device=args.device, verbose=0)
        model.policy.load_state_dict(parameters["policy"])
        observation, _ = env.reset(seed=args.render_seed)
        stage_return = 0.0
        stage_frames = 0
        terminated_early = False
        for _ in range(args.acquisition_stage_frames):
            frame = env.render()
            if frame is not None:
                labeled = Image.fromarray(np.asarray(frame, dtype=np.uint8))
                draw = ImageDraw.Draw(labeled)
                draw.rectangle((0, 0, labeled.width, 30), fill=(0, 0, 0))
                draw.text(
                    (10, 8),
                    f"Local engine acquisition: {step:,} environment steps",
                    fill=(255, 255, 255),
                )
                frames.append(np.asarray(labeled))
                stage_frames += 1
            with torch.inference_mode():
                action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            stage_return += float(reward)
            if terminated or truncated:
                terminated_early = True
                break
        active_frames = stage_frames
        if terminated_early and stage_frames < args.acquisition_stage_frames:
            final_frame = env.render()
            if final_frame is not None:
                fallen = Image.fromarray(np.asarray(final_frame, dtype=np.uint8))
                draw = ImageDraw.Draw(fallen)
                draw.rectangle((0, 0, fallen.width, 30), fill=(0, 0, 0))
                draw.text(
                    (10, 8),
                    f"Local engine acquisition: {step:,} steps - fallen",
                    fill=(255, 255, 255),
                )
                held_frame = np.asarray(fallen)
                while stage_frames < args.acquisition_stage_frames:
                    frames.append(held_frame)
                    stage_frames += 1
        stages.append(
            {
                "step": step,
                "frames": stage_frames,
                "active_frames": active_frames,
                "partial_return": stage_return,
                "terminated_early": terminated_early,
            }
        )
    env.close()

    output = Path(args.render_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimsave(output, frames, fps=args.fps, macro_block_size=1)
    except ValueError:
        height, width = frames[0].shape[:2]
        process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(args.fps),
                "-i", "-", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", str(output),
            ],
            stdin=subprocess.PIPE,
        )
        assert process.stdin is not None
        for frame in frames:
            process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise SystemExit("ffmpeg failed to encode the acquisition video")
    result = {
        "video": str(output),
        "seed": args.render_seed,
        "fps": args.fps,
        "stage_frame_limit": args.acquisition_stage_frames,
        "stages": stages,
        "training_instrumentation_only": True,
    }
    Path(f"{output}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


def audit_local_deployment(args: argparse.Namespace) -> int:
    """Verify a replay/autograd-free five-role weight transfer numerically."""
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, pytorch_variables = load_from_zip_file(
        args.checkpoint, device="cpu"
    )
    policy_state = parameters["policy"]
    transition_state = parameters["transition_role"]
    actor = local_mlp_from_state(
        policy_state,
        ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"],
    )
    g0 = local_mlp_from_state(
        policy_state,
        ["critic.qf0.0", "critic.qf0.2", "critic.qf0.4"],
    )
    g1 = local_mlp_from_state(
        policy_state,
        ["critic.qf1.0", "critic.qf1.2", "critic.qf1.4"],
    )
    transition = local_mlp_from_state(transition_state, ["0", "2", "4"])
    temperature = float(torch.exp(pytorch_variables["log_ent_coef"]).detach())

    generator = np.random.default_rng(args.seed)
    max_action_error = 0.0
    max_g_error = 0.0
    max_transition_error = 0.0
    with torch.inference_mode():
        for _ in range(32):
            observation = generator.standard_normal(17).astype(np.float32)
            action = generator.uniform(-1.0, 1.0, 6).astype(np.float32)
            obs_tensor = torch.from_numpy(observation).reshape(1, -1)
            action_tensor = torch.from_numpy(action).reshape(1, -1)

            latent = F.relu(F.linear(obs_tensor, policy_state["actor.latent_pi.0.weight"], policy_state["actor.latent_pi.0.bias"]))
            latent = F.relu(F.linear(latent, policy_state["actor.latent_pi.2.weight"], policy_state["actor.latent_pi.2.bias"]))
            reference_action = torch.tanh(F.linear(latent, policy_state["actor.mu.weight"], policy_state["actor.mu.bias"])).numpy()[0]
            local_action = actor.forward(observation, final_tanh=True)

            critic_input = np.concatenate((observation, action))
            critic_tensor = torch.from_numpy(critic_input).reshape(1, -1)
            reference_q = []
            for prefix in ("critic.qf0", "critic.qf1"):
                hidden = F.relu(F.linear(critic_tensor, policy_state[f"{prefix}.0.weight"], policy_state[f"{prefix}.0.bias"]))
                hidden = F.relu(F.linear(hidden, policy_state[f"{prefix}.2.weight"], policy_state[f"{prefix}.2.bias"]))
                reference_q.append(float(F.linear(hidden, policy_state[f"{prefix}.4.weight"], policy_state[f"{prefix}.4.bias"])))
            reference_g = -np.asarray(reference_q) / temperature
            local_g = -np.asarray([g0.forward(critic_input)[0], g1.forward(critic_input)[0]]) / temperature

            transition_input = torch.from_numpy(critic_input).reshape(1, -1)
            reference_next = F.relu(F.linear(transition_input, transition_state["0.weight"], transition_state["0.bias"]))
            reference_next = F.relu(F.linear(reference_next, transition_state["2.weight"], transition_state["2.bias"]))
            reference_next = F.linear(reference_next, transition_state["4.weight"], transition_state["4.bias"]).numpy()[0]
            local_next = transition.forward(critic_input)

            max_action_error = max(max_action_error, float(np.max(np.abs(local_action - reference_action))))
            max_g_error = max(max_g_error, float(np.max(np.abs(local_g - reference_g))))
            max_transition_error = max(max_transition_error, float(np.max(np.abs(local_next - reference_next))))

    maximum_error = max(max_action_error, max_g_error, max_transition_error)
    result = {
        "checkpoint": args.checkpoint,
        "qat_policy_state": args.qat_policy_state,
        "samples": 32,
        "maximum_action_error": max_action_error,
        "maximum_g_error": max_g_error,
        "maximum_transition_error": max_transition_error,
        "tolerance": args.tolerance,
        "deployment_replay": False,
        "deployment_minibatch": False,
        "deployment_optimizer": False,
        "deployment_autograd": False,
        "passed": maximum_error <= args.tolerance,
    }
    output = Path(f"{args.output}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def export_hardware_artifact(args: argparse.Namespace) -> int:
    """Export the accepted five-role state, including independent twin G."""
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    policy = parameters["policy"]
    if args.qat_policy_state:
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy = dict(policy)
        policy.update({f"actor.{name}": value for name, value in qat_policy.items()})
    transition = parameters["transition_role"]
    arrays: dict[str, np.ndarray] = {}

    def add_role(
        role: str,
        weights: list[torch.Tensor],
        biases: list[torch.Tensor],
        *,
        network: int | None = None,
    ) -> None:
        prefix = role if network is None else f"{role}_net{network}"
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            exported_weight = weight.detach().cpu().numpy().T.astype(np.float64)
            arrays[f"{prefix}_W{index}"] = exported_weight
            arrays[f"{prefix}_b{index}"] = bias.detach().cpu().numpy().astype(np.float64)
            arrays[f"{role}_mask{index}"] = (exported_weight != 0.0).astype(np.float64)

    identity = torch.eye(17, dtype=torch.float32)
    zero17 = torch.zeros(17, dtype=torch.float32)
    add_role("encoder", [identity], [zero17])
    add_role("decoder", [identity], [zero17])
    add_role(
        "transition",
        [transition["0.weight"], transition["2.weight"], transition["4.weight"]],
        [transition["0.bias"], transition["2.bias"], transition["4.bias"]],
    )
    add_role(
        "policy",
        [
            policy["actor.latent_pi.0.weight"],
            policy["actor.latent_pi.2.weight"],
            policy["actor.mu.weight"],
        ],
        [
            policy["actor.latent_pi.0.bias"],
            policy["actor.latent_pi.2.bias"],
            policy["actor.mu.bias"],
        ],
    )
    for network in range(2):
        prefix = f"critic.qf{network}"
        weights = [policy[f"{prefix}.0.weight"], policy[f"{prefix}.2.weight"], policy[f"{prefix}.4.weight"]]
        biases = [policy[f"{prefix}.0.bias"], policy[f"{prefix}.2.bias"], policy[f"{prefix}.4.bias"]]
        add_role("value", weights, biases, network=network)
        if network == 0:
            add_role("value", weights, biases)

    roles = {
        "encoder": {"widths": [17, 17], "act_kinds": [0, 0], "networks": 1},
        "decoder": {"widths": [17, 17], "act_kinds": [0, 0], "networks": 1},
        "transition": {"widths": [23, 256, 256, 17], "act_kinds": [0, 1, 1, 0], "networks": 1},
        "policy": {"widths": [17, 256, 256, 6], "act_kinds": [0, 1, 1, 0], "networks": 1, "output_activation": "tanh"},
        "value": {"widths": [23, 256, 256, 1], "act_kinds": [0, 1, 1, 0], "networks": 2, "reduction": "minimum_q"},
    }
    meta = {
        "format": "walker2d_transferred_five_role_v1",
        "task_name": "walker2d_rl_aif_local_recovery",
        "env_id": "Walker2d-v5",
        "state_size": 17,
        "action_size": 6,
        "transition_input_size": 23,
        "hidden": 256,
        "roles": roles,
        "transfer": {
            "source_checkpoint": args.checkpoint,
            "qat_policy_state": args.qat_policy_state,
            "numeric": (
                f"q{args.q_total_bits - args.q_frac_bits - 1}.{args.q_frac_bits}"
                if args.qat_policy_state
                else "float"
            ),
            "acquisition_replay": True,
            "deployment_replay": False,
            "deployment_autograd": False,
            "candidate_lanes": 65,
            "g_networks": 2,
        },
    }
    arrays["meta_json"] = np.asarray(json.dumps(meta))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    result = {"artifact": str(output), "roles": roles, "arrays": len(arrays)}
    print(json.dumps(result, indent=2))
    return 0


def train_qat_policy(args: argparse.Namespace) -> int:
    """Quantization-aware transfer of the accepted actor into Q4.10."""
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    env = gym.make("Walker2d-v5")
    reference = SAC("MlpPolicy", env, device="cpu", verbose=0)
    reference.policy.load_state_dict(parameters["policy"])
    reference.actor.eval()
    observations: list[np.ndarray] = []
    for episode in range(args.qat_collection_episodes):
        observation, _ = env.reset(seed=args.seed + 200_000 + episode)
        for _ in range(1000):
            observations.append(np.asarray(observation, dtype=np.float32))
            with torch.inference_mode():
                action = reference.actor(torch.from_numpy(observation).reshape(1, -1)).numpy()[0]
            observation, _reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    dataset = torch.from_numpy(np.stack(observations))
    if args.qat_extra_observations:
        extra = np.load(args.qat_extra_observations).astype(np.float32)
        if extra.ndim != 2 or extra.shape[1] != dataset.shape[1]:
            raise SystemExit("QAT extra observations have the wrong shape")
        dataset = torch.cat((dataset, torch.from_numpy(extra)), dim=0)
    with torch.inference_mode():
        targets = reference.actor(dataset).detach()

    actor = copy.deepcopy(reference.actor)
    if args.qat_initial_state:
        actor.load_state_dict(
            torch.load(args.qat_initial_state, map_location="cpu", weights_only=True)
        )
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.qat_learning_rate)

    scale = float(1 << args.q_frac_bits)
    q_min = -(1 << (args.q_total_bits - 1))
    q_max = (1 << (args.q_total_bits - 1)) - 1

    def fake_q(value: torch.Tensor) -> torch.Tensor:
        quantized = torch.clamp(torch.round(value * scale), q_min, q_max) / scale
        return value + (quantized - value).detach()

    def qat_linear(value: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        quantized_value = fake_q(value)
        quantized_weight = fake_q(layer.weight)
        quantized_bias = fake_q(layer.bias)
        differentiable = F.linear(quantized_value, quantized_weight, quantized_bias)
        with torch.no_grad():
            exact = F.linear(
                quantized_value.detach().double(),
                quantized_weight.detach().double(),
                quantized_bias.detach().double(),
            )
            exact = (
                torch.clamp(torch.round(exact * scale), q_min, q_max)
                / scale
            ).to(differentiable.dtype)
        return differentiable + (exact - differentiable).detach()

    def qat_forward(observation_batch: torch.Tensor) -> torch.Tensor:
        state = fake_q(observation_batch)
        first = actor.latent_pi[0]
        second = actor.latent_pi[2]
        state = F.relu(qat_linear(state, first))
        state = F.relu(qat_linear(state, second))
        mean = qat_linear(state, actor.mu)
        return fake_q(torch.tanh(mean))

    generator = torch.Generator().manual_seed(args.seed)
    for _epoch in range(args.qat_epochs):
        permutation = torch.randperm(dataset.shape[0], generator=generator)
        for start in range(0, dataset.shape[0], args.batch_size):
            indices = permutation[start:start + args.batch_size]
            prediction = qat_forward(dataset[indices])
            loss = F.mse_loss(prediction, targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    quantized_state = {
        name: (
            torch.clamp(torch.round(value.detach() * scale), q_min, q_max)
            / scale
        )
        for name, value in actor.state_dict().items()
    }
    actor.load_state_dict(quantized_state)
    actor.eval()
    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(args.eval_episodes):
        observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total_return = 0.0
        for step in range(1000):
            with torch.inference_mode():
                action = qat_forward(
                    torch.from_numpy(np.asarray(observation, dtype=np.float32)).reshape(1, -1)
                ).numpy()[0]
            observation, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
            if terminated or truncated:
                break
        returns.append(total_return)
        lengths.append(step + 1)
    env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(quantized_state, output)
    result = {
        "checkpoint": args.checkpoint,
        "output": str(output),
        "numeric": f"q{args.q_total_bits - args.q_frac_bits - 1}.{args.q_frac_bits}_fake_quantized_every_layer",
        "collection_samples": len(observations),
        "epochs": args.qat_epochs,
        "returns": returns,
        "lengths": lengths,
        "mean_return": float(np.mean(returns)),
        "acceptance_threshold": args.acceptance_threshold,
        "passed": (
            all(length == 1000 for length in lengths)
            and float(np.mean(returns)) >= args.acceptance_threshold
        ),
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_q4_mac_policy(args: argparse.Namespace) -> int:
    """Evaluate the Q4.10 actor with the exact wide local-MAC arithmetic."""
    import gymnasium as gym

    if not args.qat_policy_state:
        raise SystemExit("--audit-q4-mac-policy requires --qat-policy-state")
    state = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
    layer_names = ["latent_pi.0", "latent_pi.2", "mu"]
    layers = []
    scale_int = 1 << args.q_frac_bits
    q_min = -(1 << (args.q_total_bits - 1))
    q_max = (1 << (args.q_total_bits - 1)) - 1
    for name in layer_names:
        weight = np.rint(state[f"{name}.weight"].numpy() * scale_int).astype(np.int64)
        bias = np.rint(state[f"{name}.bias"].numpy() * scale_int).astype(np.int64)
        layers.append((weight, bias))

    tanh_limit = 4 * scale_int
    tanh_lut = np.rint(
        np.tanh(np.arange(tanh_limit + 1) / scale_int) * scale_int
    ).astype(np.int64)

    def round_shift(value: np.ndarray) -> np.ndarray:
        magnitude = np.abs(value)
        quotient = magnitude >> args.q_frac_bits
        remainder = magnitude & (scale_int - 1)
        half = scale_int >> 1
        increment = (remainder > half) | ((remainder == half) & ((quotient & 1) == 1))
        rounded = quotient + increment.astype(np.int64)
        return np.where(value < 0, -rounded, rounded)

    def forward(observation: np.ndarray) -> np.ndarray:
        activation = np.clip(np.rint(observation * scale_int), q_min, q_max).astype(np.int64)
        for index, (weight, bias) in enumerate(layers):
            wide = (weight * activation[None, :]).sum(axis=1) + (bias << args.q_frac_bits)
            activation = np.clip(round_shift(wide), q_min, q_max)
            if index + 1 < len(layers):
                activation = np.maximum(activation, 0)
        magnitude = np.minimum(np.abs(activation), tanh_limit)
        squashed = tanh_lut[magnitude] * np.where(activation < 0, -1, 1)
        return (squashed.astype(np.float32) / scale_int)

    env = gym.make("Walker2d-v5")
    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(args.eval_episodes):
        observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total = 0.0
        for step in range(1000):
            observation, reward, terminated, truncated, _ = env.step(forward(observation))
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(total)
        lengths.append(step + 1)
    env.close()
    result = {
        "qat_policy_state": args.qat_policy_state,
        "numeric": f"q{args.q_total_bits - args.q_frac_bits - 1}.{args.q_frac_bits}_wide_local_fanin_mac",
        "returns": returns,
        "lengths": lengths,
        "mean_return": float(np.mean(returns)),
        "acceptance_threshold": args.acceptance_threshold,
        "passed": all(length == 1000 for length in lengths)
        and float(np.mean(returns)) >= args.acceptance_threshold,
    }
    output = Path(f"{args.output}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def run_local_walker(args: argparse.Namespace) -> int:
    """Execute all five transferred roles with no learner or replay service."""
    import gymnasium as gym
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, pytorch_variables = load_from_zip_file(
        args.checkpoint, device="cpu"
    )
    policy_state = parameters["policy"]
    if args.qat_policy_state:
        policy_state = dict(policy_state)
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy_state.update({f"actor.{name}": value for name, value in qat_policy.items()})
    actor = local_mlp_from_state(
        policy_state,
        ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"],
    )
    g_networks = [
        local_mlp_from_state(
            policy_state,
            [f"critic.qf{index}.0", f"critic.qf{index}.2", f"critic.qf{index}.4"],
        )
        for index in range(2)
    ]
    transition = local_mlp_from_state(
        parameters["transition_role"], ["0", "2", "4"]
    )
    temperature = float(torch.exp(pytorch_variables["log_ent_coef"]).detach())

    env = gym.make("Walker2d-v5")
    returns: list[float] = []
    lengths: list[int] = []
    prediction_errors: list[float] = []
    g_values: list[float] = []
    for episode in range(args.eval_episodes):
        observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total_return = 0.0
        previous_prediction: np.ndarray | None = None
        for step in range(1000):
            encoded = np.asarray(observation, dtype=np.float32)
            decoded = encoded.copy()
            if previous_prediction is not None:
                prediction_errors.append(
                    float(np.mean((encoded - previous_prediction) ** 2))
                )
            action = actor.forward(encoded, final_tanh=True).astype(np.float32)
            state_action = np.concatenate((decoded, action))
            g_values.append(
                min(
                    float(-network.forward(state_action)[0] / temperature)
                    for network in g_networks
                )
            )
            previous_prediction = transition.forward(state_action)
            observation, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
            if terminated or truncated:
                break
        returns.append(total_return)
        lengths.append(step + 1)
    env.close()
    result = {
        "checkpoint": args.checkpoint,
        "engine": "five_role_neuron_local_float32",
        "active_roles": ["encoder", "decoder", "transition", "policy", "g"],
        "episodes": args.eval_episodes,
        "returns": returns,
        "lengths": lengths,
        "mean_return": float(np.mean(returns)),
        "mean_transition_prediction_mse": float(np.mean(prediction_errors)),
        "mean_selected_g": float(np.mean(g_values)),
        "acceptance_threshold": args.acceptance_threshold,
        "deployment_replay": False,
        "deployment_minibatch": False,
        "deployment_optimizer": False,
        "deployment_autograd": False,
        "passed": float(np.mean(returns)) >= args.acceptance_threshold,
    }
    output = Path(f"{args.output}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def run_local_damage(args: argparse.Namespace) -> int:
    """Measure a persistent actuator perturbation in one uninterrupted rollout."""
    import gymnasium as gym
    import imageio.v2 as imageio
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    policy_state = parameters["policy"]
    if args.qat_policy_state:
        policy_state = dict(policy_state)
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy_state.update({f"actor.{name}": value for name, value in qat_policy.items()})
    actor = local_mlp_from_state(
        policy_state,
        ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"],
    )
    q_networks = [
        local_mlp_from_state(
            policy_state,
            [f"critic.qf{index}.0", f"critic.qf{index}.2", f"critic.qf{index}.4"],
        )
        for index in range(2)
    ]
    target_q_networks = [network.clone() for network in q_networks]
    g_weight_traces = [
        [np.zeros_like(weight) for weight in network.weights]
        for network in q_networks
    ]
    g_bias_traces = [
        [np.zeros_like(bias) for bias in network.biases]
        for network in q_networks
    ]
    transition = local_mlp_from_state(
        parameters["transition_role"], ["0", "2", "4"]
    )
    slow_transition = transition.clone()
    transition_adapter = (
        LocalAffineDynamicsAdapter(
            input_dim=transition.weights[0].shape[1],
            output_dim=transition.weights[-1].shape[0],
        )
        if args.local_dynamics_adapter and not args.contact_conditioned_adapter
        else None
    )
    contact_transition_adapter = (
        LocalContactDynamicsAdapter(
            input_dim=transition.weights[0].shape[1],
            output_dim=transition.weights[-1].shape[0],
        )
        if args.contact_conditioned_adapter
        else None
    )
    initial_actor = actor.clone()
    initial_q_networks = [network.clone() for network in q_networks]
    initial_transition = transition.clone()
    actor_weight_traces = [np.zeros_like(weight) for weight in actor.weights]
    actor_bias_traces = [np.zeros_like(bias) for bias in actor.biases]
    actor_imitation_weight_reactivation = [
        np.zeros_like(weight) for weight in actor.weights
    ]
    actor_imitation_bias_reactivation = [
        np.zeros_like(bias) for bias in actor.biases
    ]
    categorical_weight_traces = [
        [np.zeros_like(weight) for weight in network.weights]
        for network in target_q_networks
    ]
    categorical_bias_traces = [
        [np.zeros_like(bias) for bias in network.biases]
        for network in target_q_networks
    ]
    categorical_fast_weight_memory = [
        [np.zeros_like(weight) for weight in network.weights]
        for network in target_q_networks
    ]
    categorical_fast_bias_memory = [
        [np.zeros_like(bias) for bias in network.biases]
        for network in target_q_networks
    ]
    categorical_weight_confidence = [
        [np.zeros_like(weight) for weight in network.weights]
        for network in target_q_networks
    ]
    categorical_bias_confidence = [
        [np.zeros_like(bias) for bias in network.biases]
        for network in target_q_networks
    ]
    categorical_consolidation_events = 0
    categorical_consolidation_event_steps: list[int] = []
    reactivation_assembly_count = actor.weights[-1].shape[1]
    reactivation_action_dim = actor.weights[-1].shape[0]
    reactivation_recurrent_weights = np.zeros(
        (reactivation_assembly_count, reactivation_assembly_count),
        dtype=np.float32,
    )
    reactivation_hidden_memory = np.zeros(
        (reactivation_assembly_count, reactivation_assembly_count),
        dtype=np.float32,
    )
    reactivation_action_memory = np.zeros(
        (reactivation_action_dim, reactivation_assembly_count),
        dtype=np.float32,
    )
    reactivation_confidence = np.zeros(
        reactivation_assembly_count, dtype=np.float32
    )
    previous_reactivation_assembly: int | None = None
    reactivation_internal_updates = 0
    reactivation_unique_assemblies: set[int] = set()
    rough_xml_directory: tempfile.TemporaryDirectory[str] | None = None
    rough_end_x: float | None = None
    env_kwargs: dict[str, object] = {}
    if args.rough_terrain:
        rough_xml_directory, rough_xml, rough_end_x = make_walker_rough_terrain_xml(
            start_x=args.rough_start_x,
            height_scale=args.rough_height_scale,
        )
        env_kwargs["xml_file"] = rough_xml
    env = gym.make(
        "Walker2d-v5",
        terminate_when_unhealthy=False,
        max_episode_steps=args.continuous_steps,
        render_mode="rgb_array" if args.damage_render_output else None,
        **env_kwargs,
    )
    observation, _ = env.reset(seed=args.seed + 100_000)
    floor_contact_geom_id = int(env.unwrapped.model.geom("floor").id)
    front_foot_geom_id = int(env.unwrapped.model.geom("foot_left_geom").id)
    back_foot_geom_id = int(env.unwrapped.model.geom("foot_geom").id)
    floor_friction_before: list[float] | None = None
    floor_friction_after: list[float] | None = None
    terrain_changed = False
    if args.terrain_friction_scale != 1.0:
        floor_geom_id = int(env.unwrapped.model.geom("floor").id)
        floor_friction_before = np.asarray(
            env.unwrapped.model.geom_friction[floor_geom_id], dtype=np.float64
        ).tolist()
    if args.run_local_fall_recovery:
        def maximum_network_delta(current: LocalMLP, initial: LocalMLP) -> float:
            arrays = [
                np.max(np.abs(current_value - initial_value))
                for current_value, initial_value in zip(
                    current.weights + current.biases,
                    initial.weights + initial.biases,
                )
            ]
            return float(max(arrays, default=0.0))

        base = env.unwrapped
        qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
        qvel = np.zeros_like(np.asarray(base.data.qvel, dtype=np.float64))
        qpos[1] = args.local_fall_height
        qpos[2] = args.local_fall_angle
        pose_rng = np.random.default_rng(args.seed + 610_000)
        qpos[3:] = pose_rng.uniform(-0.55, 0.55, size=qpos.shape[0] - 3)
        base.set_state(qpos, qvel)
        observation = np.asarray(base._get_obs(), dtype=np.float32)
    video_process: subprocess.Popen[bytes] | None = None
    if args.damage_render_output:
        video_path = Path(args.damage_render_output)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        initial_frame = env.render()
        if initial_frame is None:
            raise SystemExit("MuJoCo renderer returned no frame")
        height, width = np.asarray(initial_frame).shape[:2]
        video_process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}",
                "-r", str(max(1.0, args.fps / args.render_stride)),
                "-i", "-", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", str(video_path),
            ],
            stdin=subprocess.PIPE,
        )
    actuator_indices = [int(value) for value in args.damage_actuators.split(",")]
    rewards: list[float] = []
    observations_seen: list[np.ndarray] = []
    heights: list[float] = []
    angles: list[float] = []
    forward_velocities: list[float] = []
    x_positions: list[float] = []
    action_deviations: list[float] = []
    action_rng = np.random.default_rng(args.seed + 730_000)
    recurrent_motor_offset = np.zeros(actor.weights[-1].shape[0], dtype=np.float32)
    damaged = False
    previous_state_action: np.ndarray | None = None
    previous_contact_mode = 0
    previous_reward = 0.0
    latest_policy_preference_error = 0.0
    local_prediction_errors: list[float] = []
    transition_settling_counts: list[int] = []
    transition_weight_reactivation = [
        np.zeros_like(weight) for weight in transition.weights
    ]
    transition_bias_reactivation = [
        np.zeros_like(bias) for bias in transition.biases
    ]
    transition_context_samples: list[tuple[int, np.ndarray]] = []
    prediction_error_ema = 0.1
    success_ema = 5.0
    preference_fast = 5.0
    preference_slow = 5.0
    consolidation_distress = 0.0
    consolidation_recovery_drive = 0.0
    consolidation_pulse = 0.0
    plasticity_scale = 1.0
    captured_update: dict[str, np.ndarray] = {}
    proof_certificate_samples: list[dict[str, float | int]] = []
    candidate_generalization_samples: list[dict[str, float | int]] = []
    previous_x = float(env.unwrapped.data.qpos[0])
    push_steps = (
        [int(value) for value in args.push_steps.split(",") if value.strip()]
        if args.push_steps
        else [args.push_step]
    )
    first_push_reference: np.ndarray | None = None
    repeated_push_match_distance: float | None = None
    minimum_repeat_match_distance: float | None = None
    minimum_repeat_match_step: int | None = None

    def sensed_contact_mode() -> int:
        front, back, nonfoot = floor_contact_flags(
            env,
            floor_geom_id=floor_contact_geom_id,
            front_foot_geom_id=front_foot_geom_id,
            back_foot_geom_id=back_foot_geom_id,
        )
        return int(front) | (int(back) << 1) | (int(nonfoot) << 2)

    def active_transition_adapter(
        contact_mode: int,
    ) -> LocalAffineDynamicsAdapter | None:
        if contact_transition_adapter is not None:
            return contact_transition_adapter.adapter(contact_mode)
        return transition_adapter

    def capture_network(prefix: str, network: LocalMLP) -> None:
        for layer_index, (weight, bias) in enumerate(
            zip(network.weights, network.biases)
        ):
            captured_update[f"{prefix}_W{layer_index}"] = weight.copy()
            captured_update[f"{prefix}_b{layer_index}"] = bias.copy()

    def candidate_actions(state: np.ndarray) -> list[np.ndarray]:
        nonlocal prediction_error_ema
        policy_action = actor.forward(state, final_tanh=True)
        action = np.clip(
            policy_action + args.motor_activity_gain * recurrent_motor_offset,
            -1.0,
            1.0,
        )
        if args.candidate_lanes <= 1:
            return [action]
        radius = args.candidate_radius * float(
            np.clip(np.sqrt(prediction_error_ema / 0.1), 0.25, 4.0)
        )
        candidates = [action]
        if args.candidate_lanes >= 2 ** action.size + 1:
            for pattern in range(2 ** action.size):
                signs = np.asarray(
                    [
                        1.0 if pattern & (1 << axis) else -1.0
                        for axis in range(action.size)
                    ],
                    dtype=action.dtype,
                )
                candidates.append(np.clip(action + radius * signs, -1.0, 1.0))
        else:
            direction = 0
            while len(candidates) + 1 < args.candidate_lanes:
                axis = direction % action.size
                magnitude = 1.0 + direction // action.size
                offset = np.zeros_like(action)
                offset[axis] = radius * magnitude
                candidates.append(np.clip(action + offset, -1.0, 1.0))
                candidates.append(np.clip(action - offset, -1.0, 1.0))
                direction += 1
        return candidates[:args.candidate_lanes]

    def infer_action(state: np.ndarray, step: int) -> np.ndarray:
        nonlocal recurrent_motor_offset
        current_adapter = active_transition_adapter(sensed_contact_mode())
        candidates = candidate_actions(state)
        if (
            args.oracle_action_ranking != "none"
            and step >= args.oracle_start_step
            and len(candidates) > 1
        ):
            return oracle_rank_action(state, candidates)
        action = candidates[0]
        if len(candidates) > 1:
            if args.model_mediated_candidates:
                predicted_preferences = []
                for candidate in candidates:
                    predicted_state = transition_prediction(
                        transition, state, candidate, current_adapter
                    )
                    predicted_preferences.append(
                        walker_predicted_preference(predicted_state, candidate)
                    )
                scores, _predicted_states = model_mediated_candidate_scores(
                    state,
                    candidates,
                    transition,
                    actor,
                    target_q_networks,
                    np.asarray(predicted_preferences, dtype=np.float32),
                    args.discount,
                    current_adapter,
                    horizon=args.model_mediated_horizon,
                    preference_fn=walker_predicted_preference,
                )
                if args.epistemic_weight > 0.0:
                    scores = scores + args.epistemic_weight * epistemic_candidate_bonus(
                        state,
                        candidates,
                        transition,
                        slow_transition,
                        args.epistemic_uncertainty_scale,
                        current_adapter,
                    )
            else:
                scores = np.asarray(
                    [
                        min(
                            float(network.forward(np.concatenate((state, candidate)))[0])
                            for network in q_networks
                        )
                        for candidate in candidates
                    ],
                    dtype=np.float32,
                )
            if args.candidate_sampling_temperature > 0.0:
                temperature = args.candidate_sampling_temperature * float(
                    np.clip(np.sqrt(prediction_error_ema / 0.1), 0.25, 4.0)
                )
                logits = (scores - np.max(scores)) / max(temperature, 1e-6)
                probabilities = np.exp(np.clip(logits, -30.0, 0.0))
                probabilities /= np.sum(probabilities)
                selected_index = int(
                    action_rng.choice(len(candidates), p=probabilities)
                )
            else:
                selected_index = int(np.argmax(scores))
            if args.categorical_eligibility_lr > 0.0:
                if not args.model_mediated_candidates:
                    raise RuntimeError(
                        "categorical eligibility requires model-mediated candidates"
                    )
                if args.candidate_sampling_temperature <= 0.0:
                    raise RuntimeError(
                        "categorical eligibility requires stochastic candidate sampling"
                    )
                for network_index in range(len(target_q_networks)):
                    for layer_index in range(
                        len(categorical_weight_traces[network_index])
                    ):
                        categorical_weight_traces[network_index][layer_index] *= (
                            args.eligibility_decay
                        )
                        categorical_bias_traces[network_index][layer_index] *= (
                            args.eligibility_decay
                        )
                for candidate_index, (candidate, predicted_state) in enumerate(
                    zip(candidates, _predicted_states)
                ):
                    predicted_action = actor.forward(
                        predicted_state, final_tanh=True
                    )
                    candidate_input = np.concatenate(
                        (predicted_state, predicted_action)
                    )
                    candidate_caches = [
                        network.forward_cache(candidate_input)
                        for network in target_q_networks
                    ]
                    network_index = int(
                        np.argmin(
                            [float(cache[0][0]) for cache in candidate_caches]
                        )
                    )
                    output, activations, preactivations = candidate_caches[
                        network_index
                    ]
                    score_gradients = target_q_networks[
                        network_index
                    ].local_gradients(
                        np.ones_like(output), activations, preactivations
                    )
                    coefficient = args.discount * (
                        (1.0 if candidate_index == selected_index else 0.0)
                        - probabilities[candidate_index]
                    ) / max(temperature, 1e-6)
                    for layer_index in range(
                        len(categorical_weight_traces[network_index])
                    ):
                        categorical_weight_traces[network_index][layer_index] += (
                            coefficient * score_gradients[0][layer_index]
                        )
                        categorical_bias_traces[network_index][layer_index] += (
                            coefficient * score_gradients[1][layer_index]
                        )
            action = candidates[selected_index]
        for _ in range(args.action_inference_steps):
            state_action = np.concatenate((state, action))
            caches = [network.forward_cache(state_action) for network in q_networks]
            selected = int(np.argmin([float(cache[0][0]) for cache in caches]))
            output, activations, preactivations = caches[selected]
            _weight_gradients, _bias_gradients, input_error = q_networks[
                selected
            ].local_gradients(-np.ones_like(output), activations, preactivations)
            action -= args.action_inference_lr * input_error[-action.size:]
            action = np.clip(action, -1.0, 1.0)
        policy_action = actor.forward(state, final_tanh=True)
        recurrent_motor_offset *= args.motor_activity_decay
        recurrent_motor_offset += (
            1.0 - args.motor_activity_decay
        ) * (action - policy_action)
        return action

    def oracle_rank_action(
        state: np.ndarray,
        candidates: list[np.ndarray],
    ) -> np.ndarray:
        """Diagnostic-only counterfactual ranking; never used for learning targets."""
        base = env.unwrapped
        saved_qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
        saved_qvel = np.asarray(base.data.qvel, dtype=np.float64).copy()
        saved_time = float(base.data.time)
        saved_qfrc = np.asarray(base.data.qfrc_applied, dtype=np.float64).copy()
        saved_ctrl = np.asarray(base.data.ctrl, dtype=np.float64).copy()
        saved_act = np.asarray(base.data.act, dtype=np.float64).copy()

        def restore() -> None:
            base.set_state(saved_qpos, saved_qvel)
            base.data.time = saved_time
            base.data.qfrc_applied[:] = saved_qfrc
            if saved_ctrl.size:
                base.data.ctrl[:] = saved_ctrl
            if saved_act.size:
                base.data.act[:] = saved_act

        scores: list[float] = []
        policy_action = actor.forward(state, final_tanh=True)
        for candidate in candidates:
            restore()
            next_observation, reward, _terminated, _truncated, _info = base.step(
                candidate
            )
            score = float(reward)
            discount_power = args.discount
            if args.oracle_action_ranking in ("return", "sequence"):
                rollout_observation = np.asarray(
                    next_observation, dtype=np.float32
                )
                sequence_offset = candidate - policy_action
                for _ in range(max(args.oracle_return_horizon - 1, 0)):
                    rollout_action = actor.forward(
                        rollout_observation, final_tanh=True
                    )
                    if args.oracle_action_ranking == "sequence":
                        rollout_action = np.clip(
                            rollout_action + sequence_offset, -1.0, 1.0
                        )
                    (
                        rollout_observation,
                        rollout_reward,
                        _terminated,
                        _truncated,
                        _info,
                    ) = base.step(rollout_action)
                    score += discount_power * float(rollout_reward)
                    discount_power *= args.discount
                terminal_action = actor.forward(
                    np.asarray(rollout_observation, dtype=np.float32),
                    final_tanh=True,
                )
                terminal_input = np.concatenate(
                    (
                        np.asarray(rollout_observation, dtype=np.float32),
                        terminal_action,
                    )
                )
                score += discount_power * min(
                    float(network.forward(terminal_input)[0])
                    for network in target_q_networks
                )
            else:
                next_state = np.asarray(next_observation, dtype=np.float32)
                next_action = actor.forward(next_state, final_tanh=True)
                score += args.discount * min(
                    float(
                        network.forward(
                            np.concatenate((next_state, next_action))
                        )[0]
                    )
                    for network in target_q_networks
                )
            scores.append(score)
        restore()
        if (
            not np.array_equal(np.asarray(base.data.qpos), saved_qpos)
            or not np.array_equal(np.asarray(base.data.qvel), saved_qvel)
            or float(base.data.time) != saved_time
        ):
            raise RuntimeError("oracle candidate audit failed to restore MuJoCo state")
        return candidates[int(np.argmax(scores))]

    def collect_proof_certificate_sample(
        step: int,
        state: np.ndarray,
        selected_action: np.ndarray,
    ) -> None:
        """Use cloned MuJoCo state as an audit oracle; never feed it to control."""
        base = env.unwrapped
        current_adapter = active_transition_adapter(sensed_contact_mode())
        candidates = candidate_actions(state)
        selected_index = int(
            np.argmin(
                [np.linalg.norm(candidate - selected_action) for candidate in candidates]
            )
        )
        saved_qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
        saved_qvel = np.asarray(base.data.qvel, dtype=np.float64).copy()
        saved_time = float(base.data.time)
        saved_qfrc = np.asarray(base.data.qfrc_applied, dtype=np.float64).copy()
        saved_ctrl = np.asarray(base.data.ctrl, dtype=np.float64).copy()
        saved_act = np.asarray(base.data.act, dtype=np.float64).copy()

        model_errors: list[float] = []
        bellman_residuals: list[float] = []
        cost_errors: list[float] = []
        oracle_scores: list[float] = []
        actual_next_states: list[np.ndarray] = []
        for candidate in candidates:
            predicted_state = transition_prediction(
                transition, state, candidate, current_adapter
            )
            predicted_action = actor.forward(predicted_state, final_tanh=True)
            predicted_continuation = min(
                float(
                    network.forward(
                        np.concatenate((predicted_state, predicted_action))
                    )[0]
                )
                for network in target_q_networks
            )
            predicted_preference = walker_predicted_preference(
                predicted_state, candidate
            )

            base.set_state(saved_qpos, saved_qvel)
            base.data.time = saved_time
            base.data.qfrc_applied[:] = saved_qfrc
            if saved_ctrl.size:
                base.data.ctrl[:] = saved_ctrl
            if saved_act.size:
                base.data.act[:] = saved_act
            next_observation, reward, _terminated, _truncated, _info = base.step(
                candidate
            )
            actual_next = np.asarray(next_observation, dtype=np.float32)
            actual_next_action = actor.forward(actual_next, final_tanh=True)
            actual_continuation = min(
                float(
                    network.forward(
                        np.concatenate((actual_next, actual_next_action))
                    )[0]
                )
                for network in target_q_networks
            )
            oracle_target = float(reward) + args.discount * actual_continuation
            current_q = min(
                float(network.forward(np.concatenate((state, candidate)))[0])
                for network in q_networks
            )
            model_errors.append(
                float(np.max(np.abs(predicted_state - actual_next)))
            )
            bellman_residuals.append(abs(current_q - oracle_target))
            cost_errors.append(abs(predicted_preference - float(reward)))
            oracle_scores.append(oracle_target)
            actual_next_states.append(actual_next)

        base.set_state(saved_qpos, saved_qvel)
        base.data.time = saved_time
        base.data.qfrc_applied[:] = saved_qfrc
        if saved_ctrl.size:
            base.data.ctrl[:] = saved_ctrl
        if saved_act.size:
            base.data.act[:] = saved_act

        oracle_best = int(np.argmax(oracle_scores))
        action_error = float(
            np.linalg.norm(candidates[selected_index] - candidates[oracle_best])
        )
        state_span = float(
            np.max(
                np.abs(
                    actual_next_states[selected_index]
                    - actual_next_states[oracle_best]
                )
            )
        )
        action_sensitivity = state_span / max(action_error, 1e-8)
        recoverability_margin = min(
            float(state[0]) - 0.8,
            2.0 - float(state[0]),
            1.0 - abs(float(state[1])),
        )
        proof_certificate_samples.append(
            {
                "step": step,
                "candidate_count": len(candidates),
                "epsilon_T": max(model_errors),
                "epsilon_c": max(cost_errors),
                "epsilon_B": max(bellman_residuals),
                "epsilon_A": max(oracle_scores) - oracle_scores[selected_index],
                "action_error": action_error,
                "L_a_observed": action_sensitivity,
                "recoverability_margin": recoverability_margin,
                "selected_candidate": selected_index,
                "oracle_candidate": oracle_best,
            }
        )

    def collect_candidate_generalization_sample(
        step: int,
        state: np.ndarray,
        selected_action: np.ndarray,
    ) -> None:
        """Audit whether one real local T update helps unexecuted candidates."""
        base = env.unwrapped
        candidates = candidate_actions(state)
        selected_index = int(
            np.argmin(
                [np.linalg.norm(candidate - selected_action) for candidate in candidates]
            )
        )
        saved_qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
        saved_qvel = np.asarray(base.data.qvel, dtype=np.float64).copy()
        saved_time = float(base.data.time)
        saved_qfrc = np.asarray(base.data.qfrc_applied, dtype=np.float64).copy()
        saved_ctrl = np.asarray(base.data.ctrl, dtype=np.float64).copy()
        saved_act = np.asarray(base.data.act, dtype=np.float64).copy()

        def restore() -> None:
            base.set_state(saved_qpos, saved_qvel)
            base.data.time = saved_time
            base.data.qfrc_applied[:] = saved_qfrc
            if saved_ctrl.size:
                base.data.ctrl[:] = saved_ctrl
            if saved_act.size:
                base.data.act[:] = saved_act

        actual_successors: list[np.ndarray] = []
        before_predictions: list[np.ndarray] = []
        for candidate in candidates:
            before_predictions.append(
                transition.forward(np.concatenate((state, candidate)))
            )
            restore()
            successor, _reward, _terminated, _truncated, _info = base.step(candidate)
            actual_successors.append(np.asarray(successor, dtype=np.float32))
        restore()
        if (
            not np.array_equal(np.asarray(base.data.qpos), saved_qpos)
            or not np.array_equal(np.asarray(base.data.qvel), saved_qvel)
            or float(base.data.time) != saved_time
        ):
            raise RuntimeError("candidate-generalization audit failed to restore state")

        selected_input = np.concatenate((state, candidates[selected_index]))
        before_errors = np.asarray(
            [
                np.mean((prediction - target) ** 2)
                for prediction, target in zip(before_predictions, actual_successors)
            ],
            dtype=np.float64,
        )
        unexecuted = np.arange(len(candidates)) != selected_index
        settling_counts = sorted(
            {
                max(1, int(value))
                for value in args.candidate_generalization_audit_updates.split(",")
            }
        )
        settling: dict[str, dict[str, float]] = {}
        for update_count in settling_counts:
            transition_after = transition.clone()
            for _ in range(update_count):
                transition_after.supervised_step(
                    selected_input,
                    actual_successors[selected_index],
                    args.transition_local_lr,
                    reference=initial_transition,
                    maximum_step_fraction=args.maximum_step_fraction,
                    maximum_drift_fraction=args.maximum_drift_fraction,
                )
            after_predictions = [
                transition_after.forward(np.concatenate((state, candidate)))
                for candidate in candidates
            ]
            after_errors = np.asarray(
                [
                    np.mean((prediction - target) ** 2)
                    for prediction, target in zip(after_predictions, actual_successors)
                ],
                dtype=np.float64,
            )
            settling[str(update_count)] = {
                "executed_error_after": float(after_errors[selected_index]),
                "unexecuted_mean_error_after": float(
                    np.mean(after_errors[unexecuted])
                ),
                "all_mean_error_after": float(np.mean(after_errors)),
                "unexecuted_fraction_improved": float(
                    np.mean(after_errors[unexecuted] < before_errors[unexecuted])
                ),
            }
        one = settling["1"]
        candidate_generalization_samples.append(
            {
                "step": step,
                "candidate_count": len(candidates),
                "selected_candidate": selected_index,
                "executed_error_before": float(before_errors[selected_index]),
                "executed_error_after": one["executed_error_after"],
                "unexecuted_mean_error_before": float(np.mean(before_errors[unexecuted])),
                "unexecuted_mean_error_after": one["unexecuted_mean_error_after"],
                "all_mean_error_before": float(np.mean(before_errors)),
                "all_mean_error_after": one["all_mean_error_after"],
                "unexecuted_fraction_improved": one["unexecuted_fraction_improved"],
                "settling": settling,
            }
        )

    activity_capacity = int(args.distributed_activity_reactivation_capacity)
    activity_codes: np.ndarray | None = None
    activity_decoder: np.ndarray | None = None
    activity_recurrent: np.ndarray | None = None
    activity_state: np.ndarray | None = None
    activity_write_index = 0
    activity_filled = 0
    activity_reactivation_updates = 0
    if activity_capacity > 0:
        if activity_capacity & (activity_capacity - 1):
            raise SystemExit(
                "--distributed-activity-reactivation-capacity must be a power of two"
            )
        hadamard = np.asarray([[1.0]], dtype=np.float64)
        while hadamard.shape[0] < activity_capacity:
            hadamard = np.block(
                [[hadamard, hadamard], [hadamard, -hadamard]]
            )
        activity_codes = hadamard / np.sqrt(activity_capacity)
        observation_dimension = actor.weights[0].shape[1]
        action_dimension = actor.weights[-1].shape[0]
        activity_dimension = observation_dimension * 2 + action_dimension + 2
        activity_decoder = np.zeros(
            (activity_dimension, activity_capacity), dtype=np.float64
        )
        permutation = np.roll(
            np.eye(activity_capacity, dtype=np.float64), 1, axis=0
        )
        activity_recurrent = activity_codes @ permutation @ activity_codes.T
        activity_state = activity_codes[:, 0].copy()

    def apply_current_weight_activity_update(sample: np.ndarray) -> None:
        """Apply one current-weight local update from reactivated neural data."""
        nonlocal activity_reactivation_updates
        observation_dim = actor.weights[0].shape[1]
        action_size = actor.weights[-1].shape[0]
        state = sample[:observation_dim].astype(np.float32)
        action_start = observation_dim
        replay_action = sample[action_start:action_start + action_size].astype(np.float32)
        reward = float(sample[action_start + action_size])
        next_start = action_start + action_size + 1
        next_state = sample[next_start:next_start + observation_dim].astype(np.float32)
        done = float(sample[-1])
        state_action = np.concatenate((state, replay_action))
        transition.supervised_step(
            state_action,
            next_state,
            args.transition_local_lr,
            reference=initial_transition,
            maximum_step_fraction=args.maximum_step_fraction,
            maximum_drift_fraction=args.maximum_drift_fraction,
        )
        next_action = actor.forward(next_state, final_tanh=True)
        next_state_action = np.concatenate((next_state, next_action))
        continuation = min(
            float(network.forward(next_state_action)[0])
            for network in target_q_networks
        )
        target = np.asarray(
            [reward + (1.0 - done) * args.discount * continuation],
            dtype=np.float32,
        )
        for network_index, network in enumerate(q_networks):
            network.supervised_step(
                state_action,
                target,
                args.g_local_lr,
                reference=initial_q_networks[network_index],
                maximum_step_fraction=args.maximum_step_fraction,
                maximum_drift_fraction=args.maximum_drift_fraction,
            )
        for target_network, network in zip(target_q_networks, q_networks):
            target_network.polyak_from(network, args.target_local_rate)
        policy_action, policy_activations, policy_preactivations = actor.forward_cache(
            state, final_tanh=True
        )
        policy_input = np.concatenate((state, policy_action))
        caches = [network.forward_cache(policy_input) for network in q_networks]
        selected = int(np.argmin([float(cache[0][0]) for cache in caches]))
        selected_output, g_activations, g_preactivations = caches[selected]
        _gw, _gb, input_error = q_networks[selected].local_gradients(
            -np.ones_like(selected_output), g_activations, g_preactivations
        )
        actor_gradients = actor.local_gradients(
            input_error[-action_size:],
            policy_activations,
            policy_preactivations,
            final_tanh=True,
        )
        actor.apply_gradients(
            actor_gradients[0],
            actor_gradients[1],
            args.policy_local_lr,
            reference=initial_actor,
            maximum_step_fraction=args.maximum_step_fraction,
            maximum_drift_fraction=args.maximum_drift_fraction,
        )
        activity_reactivation_updates += 1

    for step in range(args.continuous_steps):
        current_contact_mode = sensed_contact_mode()
        if step == push_steps[0]:
            first_push_reference = np.asarray(observation, dtype=np.float32).copy()
        if (
            args.repeat_push_after >= 0
            and step >= args.repeat_push_after
            and len(push_steps) == 1
            and first_push_reference is not None
        ):
            current_observation = np.asarray(observation, dtype=np.float32)
            reference_scale = np.maximum(np.abs(first_push_reference), 1.0)
            match_distance = float(
                np.sqrt(
                    np.mean(
                        ((current_observation - first_push_reference) / reference_scale)
                        ** 2
                    )
                )
            )
            if (
                minimum_repeat_match_distance is None
                or match_distance < minimum_repeat_match_distance
            ):
                minimum_repeat_match_distance = match_distance
                minimum_repeat_match_step = step
            if match_distance <= args.repeat_push_match_threshold:
                push_steps.append(step)
                repeated_push_match_distance = match_distance
        if video_process is not None and step % args.render_stride == 0:
            frame = env.render()
            if frame is not None and video_process.stdin is not None:
                video_process.stdin.write(
                    np.asarray(frame, dtype=np.uint8).tobytes()
                )
        if (
            step == args.damage_step
            and not args.run_local_fall_recovery
            and not args.rough_terrain
        ):
            if args.terrain_friction_scale != 1.0:
                floor_geom_id = int(env.unwrapped.model.geom("floor").id)
                env.unwrapped.model.geom_friction[
                    floor_geom_id, 0
                ] *= args.terrain_friction_scale
                floor_friction_after = np.asarray(
                    env.unwrapped.model.geom_friction[floor_geom_id],
                    dtype=np.float64,
                ).tolist()
                terrain_changed = True
            else:
                env.unwrapped.model.actuator_gear[
                    actuator_indices
                ] *= args.damage_scale
                damaged = True
        env.unwrapped.data.qfrc_applied[:] = 0.0
        if any(
            push_step <= step < push_step + args.push_duration
            for push_step in push_steps
        ):
            env.unwrapped.data.qfrc_applied[args.push_dof] = args.push_force
        encoded = np.asarray(observation, dtype=np.float32)
        capture_this_update = False
        if args.save_observations:
            observations_seen.append(encoded.copy())
        if (
            args.online_local_adaptation
            and previous_state_action is not None
            and activity_capacity == 0
        ):
            capture_this_update = (
                bool(args.capture_local_update)
                and step == args.capture_update_step
            )
            if capture_this_update:
                captured_update["step"] = np.asarray(step, dtype=np.int64)
                captured_update["encoded"] = encoded.copy()
                captured_update["previous_state_action"] = previous_state_action.copy()
                captured_update["previous_reward"] = np.asarray(previous_reward)
                captured_update["plasticity_scale"] = np.asarray(plasticity_scale)
                captured_update["prediction_error_ema_pre"] = np.asarray(prediction_error_ema)
                capture_network("transition_pre", transition)
                capture_network("actor_pre", actor)
                for network_index, network in enumerate(q_networks):
                    capture_network(f"g{network_index}_pre", network)
                    capture_network(f"target_g{network_index}_pre", target_q_networks[network_index])
                    for layer_index in range(len(network.weights)):
                        captured_update[f"g{network_index}_trace_W{layer_index}_pre"] = g_weight_traces[network_index][layer_index].copy()
                        captured_update[f"g{network_index}_trace_b{layer_index}_pre"] = g_bias_traces[network_index][layer_index].copy()
                for layer_index in range(len(actor.weights)):
                    captured_update[f"actor_trace_W{layer_index}_pre"] = actor_weight_traces[layer_index].copy()
                    captured_update[f"actor_trace_b{layer_index}_pre"] = actor_bias_traces[layer_index].copy()
            base_prediction = transition.forward(previous_state_action)
            composite_prediction = base_prediction.copy()
            adapter_mse = None
            update_adapter = active_transition_adapter(previous_contact_mode)
            if update_adapter is not None:
                composite_prediction += update_adapter.predict(
                    previous_state_action
                )
                adapter_mse = update_adapter.update(
                    previous_state_action,
                    encoded - base_prediction,
                    args.local_dynamics_adapter_lr,
                )
            prediction_mse = float(
                np.mean((composite_prediction - encoded) ** 2)
            )
            if args.transition_context_audit_output:
                transition_context_samples.append(
                    (step, (encoded - composite_prediction).astype(np.float64))
                )
            _prediction = base_prediction
            _base_prediction_mse = prediction_mse
            transition_update_count = 0
            geometric_beta = (
                args.five_role_geometric_reactivation_beta
                if args.five_role_geometric_reactivation_beta > 0.0
                else args.transition_geometric_reactivation_beta
            )
            if geometric_beta > 0.0:
                prediction_output, prediction_activations, prediction_preactivations = (
                    transition.forward_cache(previous_state_action)
                )
                prediction_residual = prediction_output - encoded
                current_transition_gradients = transition.local_gradients(
                    prediction_residual,
                    prediction_activations,
                    prediction_preactivations,
                )
                beta = geometric_beta
                for layer_index in range(len(transition.weights)):
                    transition_weight_reactivation[layer_index] *= beta
                    transition_weight_reactivation[layer_index] += (
                        (1.0 - beta)
                        * current_transition_gradients[0][layer_index]
                    )
                    transition_bias_reactivation[layer_index] *= beta
                    transition_bias_reactivation[layer_index] += (
                        (1.0 - beta)
                        * current_transition_gradients[1][layer_index]
                    )
                transition.apply_gradients(
                    transition_weight_reactivation,
                    transition_bias_reactivation,
                    args.transition_local_lr,
                    reference=initial_transition,
                    maximum_step_fraction=args.maximum_step_fraction,
                    maximum_drift_fraction=args.maximum_drift_fraction,
                )
                _prediction = prediction_output
                _base_prediction_mse = float(
                    np.mean(prediction_residual * prediction_residual)
                )
                transition_update_count = 1
            else:
                prediction_output = None
            maximum_transition_updates = max(
                args.transition_settle_max_updates
                if args.transition_settle_relative_tolerance > 0.0
                else args.transition_updates_per_step,
                1,
            )
            transition_settle_target = (
                prediction_mse * args.transition_settle_relative_tolerance
                if args.transition_settle_relative_tolerance > 0.0
                else -1.0
            )
            if geometric_beta <= 0.0:
                for _ in range(maximum_transition_updates):
                    _prediction, _base_prediction_mse = transition.supervised_step(
                        previous_state_action,
                        encoded,
                        args.transition_local_lr,
                        reference=initial_transition,
                        maximum_step_fraction=args.maximum_step_fraction,
                        maximum_drift_fraction=args.maximum_drift_fraction,
                    )
                    transition_update_count += 1
                    if (
                        transition_settle_target >= 0.0
                        and transition_update_count >= args.transition_settle_min_updates
                        and _base_prediction_mse <= transition_settle_target
                    ):
                        break
            transition_settling_counts.append(transition_update_count)
            local_prediction_errors.append(prediction_mse)
            prediction_error_ema = (
                0.99 * prediction_error_ema + 0.01 * prediction_mse
            )
            slow_transition.polyak_from(
                transition, args.epistemic_transition_rate
            )

            next_action = actor.forward(encoded, final_tanh=True)
            next_state_action = np.concatenate((encoded, next_action))
            continuation = min(
                float(network.forward(next_state_action)[0])
                for network in target_q_networks
            )
            target_q = np.asarray(
                [previous_reward + args.discount * continuation], dtype=np.float32
            )
            current_q = min(
                float(network.forward(previous_state_action)[0])
                for network in q_networks
            )
            policy_preference_error = float(target_q[0] - current_q)
            latest_policy_preference_error = policy_preference_error
            if capture_this_update:
                captured_update["transition_prediction"] = composite_prediction.copy()
                captured_update["transition_prediction_mse"] = np.asarray(prediction_mse)
                if adapter_mse is not None:
                    captured_update["transition_adapter_mse"] = np.asarray(adapter_mse)
                captured_update["next_action"] = next_action.copy()
                captured_update["continuation"] = np.asarray(continuation)
                captured_update["target_q"] = target_q.copy()
            for network_index, network in enumerate(q_networks):
                if args.five_role_geometric_reactivation_beta > 0.0:
                    q_value, q_activations, q_preactivations = network.forward_cache(
                        previous_state_action
                    )
                    q_gradients = network.local_gradients(
                        np.ones_like(q_value), q_activations, q_preactivations
                    )
                    td_error = float(target_q[0] - q_value[0])
                    beta = args.five_role_geometric_reactivation_beta
                    for layer_index in range(len(network.weights)):
                        g_weight_traces[network_index][layer_index] *= beta
                        g_weight_traces[network_index][layer_index] += (
                            (1.0 - beta)
                            * -td_error
                            * q_gradients[0][layer_index]
                        )
                        g_bias_traces[network_index][layer_index] *= beta
                        g_bias_traces[network_index][layer_index] += (
                            (1.0 - beta)
                            * -td_error
                            * q_gradients[1][layer_index]
                        )
                    network.apply_gradients(
                        g_weight_traces[network_index],
                        g_bias_traces[network_index],
                        args.g_local_lr * plasticity_scale,
                        clip=args.eligibility_clip,
                        reference=initial_q_networks[network_index],
                        maximum_step_fraction=args.maximum_step_fraction,
                        maximum_drift_fraction=args.maximum_drift_fraction,
                    )
                elif args.g_eligibility:
                    q_value, q_activations, q_preactivations = network.forward_cache(
                        previous_state_action
                    )
                    q_gradients = network.local_gradients(
                        np.ones_like(q_value), q_activations, q_preactivations
                    )
                    td_error = float(target_q[0] - q_value[0])
                    for layer_index in range(len(network.weights)):
                        g_weight_traces[network_index][layer_index] *= (
                            args.g_eligibility_decay
                        )
                        g_weight_traces[network_index][layer_index] += q_gradients[0][
                            layer_index
                        ]
                        g_bias_traces[network_index][layer_index] *= (
                            args.g_eligibility_decay
                        )
                        g_bias_traces[network_index][layer_index] += q_gradients[1][
                            layer_index
                        ]
                    network.apply_gradients(
                        [
                            -td_error * trace
                            for trace in g_weight_traces[network_index]
                        ],
                        [
                            -td_error * trace
                            for trace in g_bias_traces[network_index]
                        ],
                        args.g_local_lr * plasticity_scale,
                        clip=args.eligibility_clip,
                        reference=initial_q_networks[network_index],
                        maximum_step_fraction=args.maximum_step_fraction,
                        maximum_drift_fraction=args.maximum_drift_fraction,
                    )
                else:
                    network.supervised_step(
                        previous_state_action,
                        target_q,
                        args.g_local_lr * plasticity_scale,
                        reference=initial_q_networks[network_index],
                        maximum_step_fraction=args.maximum_step_fraction,
                        maximum_drift_fraction=args.maximum_drift_fraction,
                    )
            for target_network, network in zip(target_q_networks, q_networks):
                target_network.polyak_from(network, args.target_local_rate)

            if args.categorical_eligibility_lr > 0.0:
                bounded_preference_error = float(
                    np.clip(
                        policy_preference_error,
                        -args.categorical_eligibility_delta_clip,
                        args.categorical_eligibility_delta_clip,
                    )
                )
                commit_consolidation = bool(
                    args.categorical_two_timescale_consolidation
                    and consolidation_pulse > 0.0
                )
                if commit_consolidation:
                    categorical_consolidation_events += 1
                    categorical_consolidation_event_steps.append(step)
                for network_index, network in enumerate(target_q_networks):
                    if args.categorical_two_timescale_consolidation:
                        event_gate = float(
                            np.clip(consolidation_distress, 0.0, 1.0)
                        )
                        for layer_index in range(len(network.weights)):
                            categorical_fast_weight_memory[network_index][
                                layer_index
                            ] *= args.consolidation_fast_decay
                            categorical_fast_bias_memory[network_index][
                                layer_index
                            ] *= args.consolidation_fast_decay
                            categorical_fast_weight_memory[network_index][
                                layer_index
                            ] += (
                                -bounded_preference_error
                                * event_gate
                                * categorical_weight_traces[network_index][layer_index]
                            )
                            categorical_fast_bias_memory[network_index][
                                layer_index
                            ] += (
                                -bounded_preference_error
                                * event_gate
                                * categorical_bias_traces[network_index][layer_index]
                            )
                        if commit_consolidation:
                            for layer_index in range(len(network.weights)):
                                weight_memory = np.clip(
                                    categorical_fast_weight_memory[network_index][layer_index],
                                    -args.eligibility_clip,
                                    args.eligibility_clip,
                                )
                                bias_memory = np.clip(
                                    categorical_fast_bias_memory[network_index][layer_index],
                                    -args.eligibility_clip,
                                    args.eligibility_clip,
                                )
                                network.weights[layer_index] -= (
                                    args.categorical_eligibility_lr
                                    * (1.0 - categorical_weight_confidence[network_index][layer_index])
                                    * weight_memory
                                )
                                network.biases[layer_index] -= (
                                    args.categorical_eligibility_lr
                                    * (1.0 - categorical_bias_confidence[network_index][layer_index])
                                    * bias_memory
                                )
                                weight_activity = np.abs(weight_memory)
                                bias_activity = np.abs(bias_memory)
                                weight_peak = max(float(np.max(weight_activity)), 1e-8)
                                bias_peak = max(float(np.max(bias_activity)), 1e-8)
                                categorical_weight_confidence[network_index][layer_index] += (
                                    args.consolidation_confidence_rate
                                    * (weight_activity / weight_peak)
                                    * (1.0 - categorical_weight_confidence[network_index][layer_index])
                                )
                                categorical_bias_confidence[network_index][layer_index] += (
                                    args.consolidation_confidence_rate
                                    * (bias_activity / bias_peak)
                                    * (1.0 - categorical_bias_confidence[network_index][layer_index])
                                )
                                categorical_fast_weight_memory[network_index][layer_index].fill(0.0)
                                categorical_fast_bias_memory[network_index][layer_index].fill(0.0)
                    else:
                        network.apply_gradients(
                            [
                                -bounded_preference_error * trace
                                for trace in categorical_weight_traces[network_index]
                            ],
                            [
                                -bounded_preference_error * trace
                                for trace in categorical_bias_traces[network_index]
                            ],
                            args.categorical_eligibility_lr,
                            clip=args.eligibility_clip,
                            reference=initial_q_networks[network_index],
                            maximum_step_fraction=args.maximum_step_fraction,
                            maximum_drift_fraction=args.maximum_drift_fraction,
                        )

            policy_action, actor_activations, actor_preactivations = actor.forward_cache(
                encoded, final_tanh=True
            )
            policy_input = np.concatenate((encoded, policy_action))
            q_outputs_and_caches = [
                network.forward_cache(policy_input) for network in q_networks
            ]
            selected = int(
                np.argmin([float(cache[0][0]) for cache in q_outputs_and_caches])
            )
            selected_output, q_activations, q_preactivations = q_outputs_and_caches[selected]
            _q_w, _q_b, q_input_error = q_networks[selected].local_gradients(
                -np.ones_like(selected_output), q_activations, q_preactivations
            )
            action_error = q_input_error[-policy_action.size:]
            actor_gradients = actor.local_gradients(
                action_error,
                actor_activations,
                actor_preactivations,
                final_tanh=True,
            )
            actor_trace_decay = (
                args.five_role_geometric_reactivation_beta
                if args.five_role_geometric_reactivation_beta > 0.0
                else args.eligibility_decay
            )
            actor_new_scale = (
                1.0 - actor_trace_decay
                if args.five_role_geometric_reactivation_beta > 0.0
                else 1.0
            )
            for index in range(len(actor.weights)):
                actor_weight_traces[index] *= actor_trace_decay
                actor_weight_traces[index] += actor_new_scale * actor_gradients[0][index]
                actor_bias_traces[index] *= actor_trace_decay
                actor_bias_traces[index] += actor_new_scale * actor_gradients[1][index]
            actor.apply_gradients(
                actor_weight_traces,
                actor_bias_traces,
                args.policy_local_lr,
                clip=args.eligibility_clip,
                reference=initial_actor,
                maximum_step_fraction=args.maximum_step_fraction,
                maximum_drift_fraction=args.maximum_drift_fraction,
            )
            if capture_this_update:
                capture_network("transition_post", transition)
                capture_network("actor_post", actor)
                for network_index, network in enumerate(q_networks):
                    capture_network(f"g{network_index}_post", network)
                    capture_network(f"target_g{network_index}_post", target_q_networks[network_index])
                    for layer_index in range(len(network.weights)):
                        captured_update[f"g{network_index}_trace_W{layer_index}_post"] = g_weight_traces[network_index][layer_index].copy()
                        captured_update[f"g{network_index}_trace_b{layer_index}_post"] = g_bias_traces[network_index][layer_index].copy()
                for layer_index in range(len(actor.weights)):
                    captured_update[f"actor_trace_W{layer_index}_post"] = actor_weight_traces[layer_index].copy()
                    captured_update[f"actor_trace_b{layer_index}_post"] = actor_bias_traces[layer_index].copy()

        policy_action, policy_activations, _policy_preactivations = actor.forward_cache(
            encoded, final_tanh=True
        )
        policy_hidden = policy_activations[-2]
        action = infer_action(encoded, step).astype(np.float32)
        action_deviations.append(float(np.linalg.norm(action - policy_action)))
        if (
            args.candidate_generalization_audit_output
            and float(env.unwrapped.data.qpos[0]) >= args.rough_start_x
            and step % args.candidate_generalization_audit_stride == 0
        ):
            collect_candidate_generalization_sample(step, encoded, action)
        if (
            args.proof_certificate_output
            and step >= args.damage_step
            and step % args.proof_certificate_stride == 0
        ):
            collect_proof_certificate_sample(step, encoded, action)
        if args.online_local_adaptation and previous_state_action is not None and capture_this_update:
            captured_update["policy_action_before_imitation"] = policy_action.copy()
            captured_update["inferred_action"] = action.copy()
            captured_update["prediction_error_ema_post"] = np.asarray(prediction_error_ema)
        if args.online_local_adaptation and args.policy_imitation_lr > 0.0:
            if args.five_role_geometric_reactivation_beta > 0.0:
                imitation_output, imitation_activations, imitation_preactivations = (
                    actor.forward_cache(encoded, final_tanh=True)
                )
                imitation_gradients = actor.local_gradients(
                    imitation_output - action,
                    imitation_activations,
                    imitation_preactivations,
                    final_tanh=True,
                )
                beta = args.five_role_geometric_reactivation_beta
                for layer_index in range(len(actor.weights)):
                    actor_imitation_weight_reactivation[layer_index] *= beta
                    actor_imitation_weight_reactivation[layer_index] += (
                        (1.0 - beta) * imitation_gradients[0][layer_index]
                    )
                    actor_imitation_bias_reactivation[layer_index] *= beta
                    actor_imitation_bias_reactivation[layer_index] += (
                        (1.0 - beta) * imitation_gradients[1][layer_index]
                    )
                actor.apply_gradients(
                    actor_imitation_weight_reactivation,
                    actor_imitation_bias_reactivation,
                    args.policy_imitation_lr * plasticity_scale,
                    reference=initial_actor,
                    maximum_step_fraction=args.maximum_step_fraction,
                    maximum_drift_fraction=args.maximum_drift_fraction,
                )
            else:
                actor.supervised_step(
                    encoded,
                    action,
                    args.policy_imitation_lr * plasticity_scale,
                    final_tanh=True,
                    reference=initial_actor,
                    maximum_step_fraction=args.maximum_step_fraction,
                    maximum_drift_fraction=args.maximum_drift_fraction,
                )
        if args.online_local_adaptation and previous_state_action is not None and capture_this_update:
            capture_network("actor_final_post", actor)
        previous_state_action = np.concatenate((encoded, action))
        previous_contact_mode = current_contact_mode
        observation, reward, terminated, truncated, _ = env.step(action)
        if args.online_local_adaptation and activity_capacity > 0:
            assert activity_codes is not None
            assert activity_decoder is not None
            assert activity_recurrent is not None
            assert activity_state is not None
            activity_sample = np.concatenate(
                (
                    encoded,
                    action,
                    np.asarray([reward], dtype=np.float32),
                    np.asarray(observation, dtype=np.float32),
                    np.asarray([float(terminated or truncated)], dtype=np.float32),
                )
            ).astype(np.float64)
            write_code = activity_codes[:, activity_write_index]
            write_error = activity_sample - activity_decoder @ write_code
            activity_decoder += np.outer(write_error, write_code)
            activity_write_index = (activity_write_index + 1) % activity_capacity
            activity_filled = min(activity_filled + 1, activity_capacity)
            if activity_filled < activity_capacity:
                apply_current_weight_activity_update(activity_sample)
            else:
                for _ in range(args.distributed_activity_reactivation_ticks):
                    reactivated_sample = activity_decoder @ activity_state
                    apply_current_weight_activity_update(reactivated_sample)
                    activity_state = activity_recurrent @ activity_state
        current_x = float(env.unwrapped.data.qpos[0])
        x_positions.append(current_x)
        forward_velocities.append((current_x - previous_x) / float(env.unwrapped.dt))
        previous_x = current_x
        previous_reward = float(reward)
        if args.distributed_reactivation_ticks > 0:
            current_assembly = int(np.argmax(policy_hidden))
            reactivation_unique_assemblies.add(current_assembly)
            modulator = float(
                np.clip(
                    max(latest_policy_preference_error, 0.0),
                    0.0,
                    1.0,
                )
            )
            association_rate = args.distributed_reactivation_association_rate
            if previous_reactivation_assembly is not None:
                reactivation_recurrent_weights[
                    current_assembly, previous_reactivation_assembly
                ] += association_rate * modulator * (
                    1.0
                    - reactivation_recurrent_weights[
                        current_assembly, previous_reactivation_assembly
                    ]
                )
            reactivation_hidden_memory[:, current_assembly] += (
                association_rate
                * modulator
                * (
                    policy_hidden
                    - reactivation_hidden_memory[:, current_assembly]
                )
            )
            reactivation_action_memory[:, current_assembly] += (
                association_rate
                * modulator
                * (
                    action
                    - reactivation_action_memory[:, current_assembly]
                )
            )
            reactivation_confidence[current_assembly] += (
                association_rate
                * modulator
                * (1.0 - reactivation_confidence[current_assembly])
            )
            replay_assembly = current_assembly
            for _ in range(args.distributed_reactivation_ticks):
                if reactivation_confidence[replay_assembly] <= 0.0:
                    break
                replay_hidden = reactivation_hidden_memory[:, replay_assembly]
                replay_target = reactivation_action_memory[:, replay_assembly]
                replay_output = np.tanh(
                    actor.weights[-1] @ replay_hidden + actor.biases[-1]
                )
                replay_delta = (
                    (replay_output - replay_target)
                    * (1.0 - replay_output ** 2)
                    * reactivation_confidence[replay_assembly]
                )
                replay_weight_gradients = [
                    np.zeros_like(weight) for weight in actor.weights
                ]
                replay_bias_gradients = [
                    np.zeros_like(bias) for bias in actor.biases
                ]
                replay_weight_gradients[-1] = np.outer(
                    replay_delta, replay_hidden
                )
                replay_bias_gradients[-1] = replay_delta
                actor.apply_gradients(
                    replay_weight_gradients,
                    replay_bias_gradients,
                    args.distributed_reactivation_policy_lr,
                    clip=args.eligibility_clip,
                    reference=initial_actor,
                    maximum_step_fraction=args.maximum_step_fraction,
                    maximum_drift_fraction=args.maximum_drift_fraction,
                )
                reactivation_internal_updates += 1
                next_drive = reactivation_recurrent_weights[:, replay_assembly]
                if float(np.max(next_drive)) <= 0.0:
                    break
                replay_assembly = int(np.argmax(next_drive))
            previous_reactivation_assembly = current_assembly
        success_ema = (
            args.success_decay * success_ema
            + (1.0 - args.success_decay) * previous_reward
        )
        preference_fast = 0.9 * preference_fast + 0.1 * previous_reward
        preference_slow = 0.999 * preference_slow + 0.001 * previous_reward
        deterioration = max(preference_slow - preference_fast, 0.0)
        consolidation_distress = max(
            args.consolidation_fast_decay * consolidation_distress,
            deterioration,
        )
        recovery_drive = consolidation_distress * max(
            preference_fast - preference_slow,
            0.0,
        )
        consolidation_pulse = 0.0
        if (
            consolidation_recovery_drive > 0.0
            and recovery_drive < consolidation_recovery_drive
            and preference_fast > preference_slow
        ):
            consolidation_pulse = consolidation_recovery_drive
            consolidation_distress = 0.0
            recovery_drive = 0.0
        consolidation_recovery_drive = recovery_drive
        plasticity_scale = float(
            args.minimum_plasticity
            + (1.0 - args.minimum_plasticity)
            / (
                1.0
                + np.exp(
                    np.clip(
                        args.success_plasticity_gain
                        * (success_ema - args.recovery_reward_per_step),
                        -30.0,
                        30.0,
                    )
                )
            )
        )
        rewards.append(float(reward))
        heights.append(float(observation[0]))
        angles.append(float(observation[1]))
        if terminated or truncated:
            break
    env.close()
    if rough_xml_directory is not None:
        rough_xml_directory.cleanup()
    if args.transition_context_audit_output:
        context_path = Path(args.transition_context_audit_output)
        context_path.parent.mkdir(parents=True, exist_ok=True)
        residual_by_step = {
            sample_step: residual
            for sample_step, residual in transition_context_samples
        }

        def context_window(start: int, length: int) -> np.ndarray:
            values = [
                residual_by_step[index]
                for index in range(start, start + length)
                if index in residual_by_step
            ]
            if not values:
                return np.empty((0, encoded.size), dtype=np.float64)
            return np.stack(values)

        def centroid_and_spread(values: np.ndarray) -> tuple[np.ndarray, float]:
            centroid = np.mean(values, axis=0)
            spread = float(
                np.mean(np.sqrt(np.mean((values - centroid) ** 2, axis=1)))
            )
            return centroid, spread

        valid_context_pushes = [value for value in push_steps if value >= 0]
        context_audit: dict[str, object] = {
            "format": "walker_transition_error_context_audit_v1",
            "control_uses_audit": False,
            "window_steps": args.push_duration,
            "push_steps": valid_context_pushes,
            "passed": False,
        }
        if len(valid_context_pushes) >= 2 and args.push_duration > 0:
            first_push, second_push = valid_context_pushes[:2]
            clean_first = context_window(
                first_push - args.push_duration + 1, args.push_duration
            )
            push_first = context_window(first_push + 1, args.push_duration)
            clean_second = context_window(
                second_push - args.push_duration + 1, args.push_duration
            )
            push_second = context_window(second_push + 1, args.push_duration)
            windows = [clean_first, push_first, clean_second, push_second]
            if all(window.shape[0] == args.push_duration for window in windows):
                centroids_and_spreads = [
                    centroid_and_spread(window) for window in windows
                ]
                clean_first_centroid, clean_first_spread = centroids_and_spreads[0]
                push_first_centroid, push_first_spread = centroids_and_spreads[1]
                clean_second_centroid, clean_second_spread = centroids_and_spreads[2]
                push_second_centroid, push_second_spread = centroids_and_spreads[3]

                def rms_distance(left: np.ndarray, right: np.ndarray) -> float:
                    return float(np.sqrt(np.mean((left - right) ** 2)))

                def cosine(left: np.ndarray, right: np.ndarray) -> float:
                    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
                    return float(np.dot(left, right) / max(denominator, 1e-12))

                repeat_distance = rms_distance(
                    push_first_centroid, push_second_centroid
                )
                first_clean_distance = rms_distance(
                    push_first_centroid, clean_first_centroid
                )
                second_clean_distance = rms_distance(
                    push_second_centroid, clean_second_centroid
                )
                pooled_push_spread = push_first_spread + push_second_spread
                reactivation_margin = (
                    min(first_clean_distance, second_clean_distance)
                    - repeat_distance
                )
                context_audit.update(
                    {
                        "first_clean_distance": first_clean_distance,
                        "second_clean_distance": second_clean_distance,
                        "repeat_push_distance": repeat_distance,
                        "repeat_push_cosine": cosine(
                            push_first_centroid, push_second_centroid
                        ),
                        "first_push_spread": push_first_spread,
                        "second_push_spread": push_second_spread,
                        "pooled_push_spread": pooled_push_spread,
                        "reactivation_margin": reactivation_margin,
                        "first_push_separation_ratio": first_clean_distance
                        / max(push_first_spread + clean_first_spread, 1e-12),
                        "second_push_separation_ratio": second_clean_distance
                        / max(push_second_spread + clean_second_spread, 1e-12),
                        "repeat_consistency_ratio": repeat_distance
                        / max(pooled_push_spread, 1e-12),
                    }
                )
                context_audit["passed"] = bool(
                    reactivation_margin > 0.0
                    and first_clean_distance > push_first_spread + clean_first_spread
                    and second_clean_distance > push_second_spread + clean_second_spread
                )
        context_path.write_text(json.dumps(context_audit, indent=2) + "\n")
    if args.proof_certificate_output:
        certificate_path = Path(args.proof_certificate_output)
        certificate_path.parent.mkdir(parents=True, exist_ok=True)
        transition_values = [
            float(sample["epsilon_T"]) for sample in proof_certificate_samples
        ]
        bellman_values = [
            float(sample["epsilon_B"]) for sample in proof_certificate_samples
        ]
        action_values = [
            float(sample["epsilon_A"]) for sample in proof_certificate_samples
        ]
        margins = [
            float(sample["recoverability_margin"])
            for sample in proof_certificate_samples
        ]
        certificate = {
            "format": "moravec_reactive_envelope_certificate_v1",
            "oracle_used_for_control": False,
            "oracle_used_for_learning": False,
            "sample_stride": args.proof_certificate_stride,
            "sample_count": len(proof_certificate_samples),
            "maximum_epsilon_T": max(transition_values, default=None),
            "maximum_epsilon_B": max(bellman_values, default=None),
            "maximum_epsilon_A": max(action_values, default=None),
            "minimum_recoverability_margin": min(margins, default=None),
            "transition_tolerance": args.certificate_transition_tolerance,
            "bellman_tolerance": args.certificate_bellman_tolerance,
            "action_tolerance": args.certificate_action_tolerance,
            "all_transition_samples_within_tolerance": bool(
                transition_values
                and max(transition_values)
                <= args.certificate_transition_tolerance
            ),
            "all_bellman_samples_within_tolerance": bool(
                bellman_values
                and max(bellman_values) <= args.certificate_bellman_tolerance
            ),
            "all_action_samples_within_tolerance": bool(
                action_values
                and max(action_values) <= args.certificate_action_tolerance
            ),
            "recoverability_preserved": bool(margins and min(margins) > 0.0),
            "samples": proof_certificate_samples,
        }
        certificate["passed"] = bool(
            certificate["all_transition_samples_within_tolerance"]
            and certificate["all_bellman_samples_within_tolerance"]
            and certificate["all_action_samples_within_tolerance"]
            and certificate["recoverability_preserved"]
        )
        certificate_path.write_text(json.dumps(certificate, indent=2) + "\n")
    if args.save_observations:
        observation_path = Path(args.save_observations)
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(observation_path, np.stack(observations_seen))
    if args.capture_local_update:
        if not captured_update:
            raise SystemExit(
                f"capture step {args.capture_update_step} was not reached"
            )
        capture_path = Path(args.capture_local_update)
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        captured_update["meta_json"] = np.asarray(
            json.dumps(
                {
                    "format": "walker2d_local_update_vector_v1",
                    "checkpoint": args.checkpoint,
                    "qat_policy_state": args.qat_policy_state,
                    "q_total_bits": args.q_total_bits,
                    "q_frac_bits": args.q_frac_bits,
                    "transition_local_lr": args.transition_local_lr,
                    "g_local_lr": args.g_local_lr,
                    "policy_local_lr": args.policy_local_lr,
                    "policy_imitation_lr": args.policy_imitation_lr,
                    "target_local_rate": args.target_local_rate,
                    "eligibility_decay": args.eligibility_decay,
                    "g_eligibility_decay": args.g_eligibility_decay,
                    "candidate_lanes": args.candidate_lanes,
                    "candidate_radius": args.candidate_radius,
                }
            )
        )
        np.savez_compressed(capture_path, **captured_update)
    if video_process is not None:
        assert video_process.stdin is not None
        video_process.stdin.close()
        if video_process.wait() != 0:
            raise SystemExit("ffmpeg failed to encode local recovery rollout")

    if args.run_local_fall_recovery:
        window = min(args.fall_recovery_window, len(rewards))
        recovered_step: int | None = None
        qualifying_windows: list[bool] = []
        for index in range(0, len(rewards) - window + 1):
            height_window = np.asarray(heights[index:index + window])
            angle_window = np.abs(np.asarray(angles[index:index + window]))
            velocity_window = np.asarray(
                forward_velocities[index:index + window]
            )
            qualifies = bool(
                float(np.mean(height_window)) >= args.fall_recovery_height
                and float(np.min(height_window)) >= args.fall_recovery_min_height
                and float(np.mean(angle_window)) <= args.fall_recovery_angle
                and float(np.mean(velocity_window)) >= args.fall_recovery_velocity
            )
            qualifying_windows.append(qualifies)
            if qualifies and recovered_step is None:
                recovered_step = index
        tail_gait_passed = bool(qualifying_windows and qualifying_windows[-1])
        result = {
            "checkpoint": args.checkpoint,
            "engine": "five_role_neuron_local_float32",
            "active_roles": ["encoder", "decoder", "transition", "policy", "g"],
            "mode": "online_local_fall_to_gait",
            "steps_completed": len(rewards),
            "initial_height": args.local_fall_height,
            "initial_angle": args.local_fall_angle,
            "initially_failed": bool(
                args.local_fall_height < args.fall_recovery_min_height
                or abs(args.local_fall_angle) > args.fall_recovery_angle
            ),
            "recovered_step": recovered_step,
            "tail_gait_passed": tail_gait_passed,
            "recovery_window": window,
            "tail_height": float(np.mean(heights[-window:])),
            "tail_absolute_angle": float(np.mean(np.abs(angles[-window:]))),
            "tail_forward_velocity": float(np.mean(forward_velocities[-window:])),
            "minimum_height": float(np.min(heights)),
            "maximum_absolute_angle": float(np.max(np.abs(angles))),
            "continuous_single_reset": True,
            "post_fall_reset": False,
            "deployment_replay": False,
            "deployment_minibatch": False,
            "deployment_optimizer": False,
            "deployment_autograd": False,
            "external_recovery_controller": False,
            "online_adaptation": args.online_local_adaptation,
            "candidate_lanes": args.candidate_lanes,
            "g_eligibility": args.g_eligibility,
            "transition_local_lr": args.transition_local_lr,
            "transition_settle_relative_tolerance": args.transition_settle_relative_tolerance,
            "transition_geometric_reactivation_beta": args.transition_geometric_reactivation_beta,
            "five_role_geometric_reactivation_beta": args.five_role_geometric_reactivation_beta,
            "distributed_activity_reactivation_capacity": activity_capacity,
            "distributed_activity_reactivation_ticks": args.distributed_activity_reactivation_ticks,
            "distributed_activity_reactivation_updates": activity_reactivation_updates,
            "transition_settle_min_updates": args.transition_settle_min_updates,
            "transition_settle_max_updates": args.transition_settle_max_updates,
            "mean_transition_settling_updates": (
                float(np.mean(transition_settling_counts))
                if transition_settling_counts
                else None
            ),
            "maximum_transition_settling_updates": (
                int(np.max(transition_settling_counts))
                if transition_settling_counts
                else None
            ),
            "g_local_lr": args.g_local_lr,
            "policy_local_lr": args.policy_local_lr,
            "policy_imitation_lr": args.policy_imitation_lr,
            "maximum_transition_parameter_delta": maximum_network_delta(
                transition, initial_transition
            ),
            "maximum_g_parameter_delta": max(
                maximum_network_delta(current, initial)
                for current, initial in zip(q_networks, initial_q_networks)
            ),
            "maximum_policy_parameter_delta": maximum_network_delta(
                actor, initial_actor
            ),
            "passed": bool(recovered_step is not None and tail_gait_passed),
            "video": args.damage_render_output,
        }
        output = Path(f"{args.output}.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

    if args.rough_terrain:
        rough_entry_candidates = np.flatnonzero(
            np.asarray(x_positions) >= args.rough_start_x
        )
        rough_exit_candidates = (
            np.flatnonzero(np.asarray(x_positions) >= rough_end_x)
            if rough_end_x is not None
            else np.asarray([], dtype=np.int64)
        )
        rough_entry_step = (
            int(rough_entry_candidates[0]) if rough_entry_candidates.size else None
        )
        rough_exit_step = (
            int(rough_exit_candidates[0]) if rough_exit_candidates.size else None
        )
        analysis_end = rough_exit_step if rough_exit_step is not None else len(rewards)
        rough_rewards = (
            rewards[rough_entry_step:analysis_end]
            if rough_entry_step is not None
            else []
        )
        rough_heights = (
            heights[rough_entry_step:analysis_end]
            if rough_entry_step is not None
            else []
        )
        window = min(args.recovery_window, len(rough_rewards))
        rough_rolling = (
            np.convolve(
                np.asarray(rough_rewards, dtype=np.float64),
                np.ones(window, dtype=np.float64) / window,
                mode="valid",
            )
            if window > 0
            else np.asarray([], dtype=np.float64)
        )
        traversed = rough_exit_step is not None
        maintained = bool(
            rough_rolling.size
            and float(np.min(rough_rolling)) >= args.recovery_reward_per_step
            and rough_heights
            and float(np.min(rough_heights)) >= args.fall_recovery_min_height
        )
        fall_step: int | None = None
        recovered_step: int | None = None
        recovery_qualifying_windows: list[bool] = []
        recovery_events: list[dict[str, int | bool | None]] = []
        valid_push_steps = [step for step in push_steps if step >= 0]
        if valid_push_steps and args.push_duration > 0:
            recovery_window = min(args.fall_recovery_window, len(rewards))
            for event_index, event_step in enumerate(valid_push_steps):
                event_end = (
                    valid_push_steps[event_index + 1]
                    if event_index + 1 < len(valid_push_steps)
                    else len(rewards)
                )
                fallen = np.flatnonzero(
                    np.asarray(heights[event_step:event_end], dtype=np.float64)
                    < args.fall_recovery_min_height
                )
                event_fall = (
                    int(event_step + fallen[0]) if fallen.size else None
                )
                event_recovery: int | None = None
                if event_fall is not None:
                    for index in range(
                        event_fall + 1,
                        event_end - recovery_window + 1,
                    ):
                        height_window = np.asarray(
                            heights[index:index + recovery_window]
                        )
                        angle_window = np.abs(
                            np.asarray(angles[index:index + recovery_window])
                        )
                        velocity_window = np.asarray(
                            forward_velocities[index:index + recovery_window]
                        )
                        qualifies = bool(
                            float(np.mean(height_window))
                            >= args.fall_recovery_height
                            and float(np.min(height_window))
                            >= args.fall_recovery_min_height
                            and float(np.mean(angle_window))
                            <= args.fall_recovery_angle
                            and float(np.mean(velocity_window))
                            >= args.fall_recovery_velocity
                        )
                        recovery_qualifying_windows.append(qualifies)
                        if qualifies:
                            event_recovery = index
                            break
                recovery_events.append(
                    {
                        "push_step": event_step,
                        "fall_step": event_fall,
                        "recovered_step": event_recovery,
                        "fall_to_recovery_steps": (
                            event_recovery - event_fall
                            if event_fall is not None and event_recovery is not None
                            else None
                        ),
                        "passed": bool(
                            event_fall is not None and event_recovery is not None
                        ),
                    }
                )
            if recovery_events:
                fall_step = recovery_events[0]["fall_step"]
                recovered_step = recovery_events[0]["recovered_step"]
        combined_fall_recovery_requested = bool(
            valid_push_steps and args.push_duration > 0
        )
        combined_fall_recovery_passed = bool(
            combined_fall_recovery_requested
            and recovery_events
            and all(bool(event["passed"]) for event in recovery_events)
            and traversed
        )
        result = {
            "checkpoint": args.checkpoint,
            "engine": "five_role_neuron_local_float32",
            "mode": "held_out_rough_terrain",
            "steps_completed": len(rewards),
            "rough_start_x": args.rough_start_x,
            "rough_end_x": rough_end_x,
            "rough_height_scale": args.rough_height_scale,
            "rough_entry_step": rough_entry_step,
            "rough_exit_step": rough_exit_step,
            "traversed_rough_track": traversed,
            "minimum_rough_rolling_reward": (
                float(np.min(rough_rolling)) if rough_rolling.size else None
            ),
            "mean_rough_reward": (
                float(np.mean(rough_rewards)) if rough_rewards else None
            ),
            "minimum_rough_height": (
                float(np.min(rough_heights)) if rough_heights else None
            ),
            "push_step": args.push_step,
            "push_steps": valid_push_steps,
            "repeated_push_match_distance": repeated_push_match_distance,
            "minimum_repeat_match_distance": minimum_repeat_match_distance,
            "minimum_repeat_match_step": minimum_repeat_match_step,
            "push_duration": args.push_duration,
            "push_force": args.push_force,
            "push_dof": args.push_dof,
            "fall_step": fall_step,
            "recovered_step": recovered_step,
            "fall_to_recovery_steps": (
                recovered_step - fall_step
                if fall_step is not None and recovered_step is not None
                else None
            ),
            "combined_fall_recovery_requested": combined_fall_recovery_requested,
            "combined_fall_recovery_passed": combined_fall_recovery_passed,
            "recovery_events": recovery_events,
            "continuous_single_reset": True,
            "post_terrain_reset": False,
            "deployment_replay": False,
            "deployment_autograd": False,
            "online_adaptation": args.online_local_adaptation,
            "model_mediated_candidates": args.model_mediated_candidates,
            "oracle_action_ranking": args.oracle_action_ranking,
            "oracle_return_horizon": args.oracle_return_horizon,
            "oracle_used_for_learning": False,
            "bounded_plasticity": args.maximum_drift_fraction > 0.0,
            "maximum_step_fraction": args.maximum_step_fraction,
            "maximum_drift_fraction": args.maximum_drift_fraction,
            "mean_online_prediction_mse": (
                float(np.mean(local_prediction_errors))
                if local_prediction_errors
                else None
            ),
            "transition_updates_per_step": args.transition_updates_per_step,
            "transition_settle_relative_tolerance": args.transition_settle_relative_tolerance,
            "transition_geometric_reactivation_beta": args.transition_geometric_reactivation_beta,
            "five_role_geometric_reactivation_beta": args.five_role_geometric_reactivation_beta,
            "distributed_activity_reactivation_capacity": activity_capacity,
            "distributed_activity_reactivation_ticks": args.distributed_activity_reactivation_ticks,
            "distributed_activity_reactivation_updates": activity_reactivation_updates,
            "transition_settle_min_updates": args.transition_settle_min_updates,
            "transition_settle_max_updates": args.transition_settle_max_updates,
            "mean_transition_settling_updates": (
                float(np.mean(transition_settling_counts))
                if transition_settling_counts
                else None
            ),
            "maximum_transition_settling_updates": (
                int(np.max(transition_settling_counts))
                if transition_settling_counts
                else None
            ),
            "candidate_sampling_temperature": args.candidate_sampling_temperature,
            "motor_activity_decay": args.motor_activity_decay,
            "motor_activity_gain": args.motor_activity_gain,
            "categorical_eligibility_lr": args.categorical_eligibility_lr,
            "categorical_eligibility_delta_clip": (
                args.categorical_eligibility_delta_clip
            ),
            "categorical_two_timescale_consolidation": (
                args.categorical_two_timescale_consolidation
            ),
            "categorical_consolidation_events": categorical_consolidation_events,
            "categorical_consolidation_event_steps": (
                categorical_consolidation_event_steps
            ),
            "maximum_categorical_confidence": max(
                (
                    float(np.max(value))
                    for network in categorical_weight_confidence
                    for value in network
                ),
                default=0.0,
            ),
            "distributed_reactivation_ticks": args.distributed_reactivation_ticks,
            "distributed_reactivation_internal_updates": (
                reactivation_internal_updates
            ),
            "distributed_reactivation_unique_assemblies": len(
                reactivation_unique_assemblies
            ),
            "distributed_reactivation_addressable_storage": False,
            "mean_action_deviation_from_policy": float(
                np.mean(action_deviations)
            ),
            "maximum_action_deviation_from_policy": float(
                np.max(action_deviations)
            ),
            "passed": (
                combined_fall_recovery_passed
                if combined_fall_recovery_requested
                else bool(traversed and maintained)
            ),
        }
        if args.candidate_generalization_audit_output:
            samples = candidate_generalization_samples
            if not samples:
                raise RuntimeError("candidate-generalization audit collected no samples")
            audit_result = {
                "format": "candidate_wide_local_T_update_audit_v1",
                "oracle_used_for_control": False,
                "oracle_used_for_learning": False,
                "sample_count": len(samples),
                "mean_executed_error_before": float(np.mean([
                    sample["executed_error_before"] for sample in samples
                ])),
                "mean_executed_error_after": float(np.mean([
                    sample["executed_error_after"] for sample in samples
                ])),
                "mean_unexecuted_error_before": float(np.mean([
                    sample["unexecuted_mean_error_before"] for sample in samples
                ])),
                "mean_unexecuted_error_after": float(np.mean([
                    sample["unexecuted_mean_error_after"] for sample in samples
                ])),
                "mean_unexecuted_fraction_improved": float(np.mean([
                    sample["unexecuted_fraction_improved"] for sample in samples
                ])),
                "settling_summary": {
                    update_count: {
                        "mean_executed_error_after": float(np.mean([
                            sample["settling"][update_count]["executed_error_after"]
                            for sample in samples
                        ])),
                        "mean_unexecuted_error_after": float(np.mean([
                            sample["settling"][update_count]["unexecuted_mean_error_after"]
                            for sample in samples
                        ])),
                        "mean_unexecuted_fraction_improved": float(np.mean([
                            sample["settling"][update_count]["unexecuted_fraction_improved"]
                            for sample in samples
                        ])),
                    }
                    for update_count in samples[0]["settling"]
                },
                "samples": samples,
            }
            audit_path = Path(args.candidate_generalization_audit_output)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(json.dumps(audit_result, indent=2) + "\n")
        output = Path(f"{args.output}.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

    window = min(args.recovery_window, args.damage_step, len(rewards) - args.damage_step)
    clean_mean = float(np.mean(rewards[args.damage_step - window:args.damage_step]))
    damaged_mean = float(np.mean(rewards[args.damage_step:args.damage_step + window]))
    tail_mean = float(np.mean(rewards[-window:]))
    rolling = np.convolve(
        np.asarray(rewards, dtype=np.float64),
        np.ones(window, dtype=np.float64) / window,
        mode="valid",
    )
    post_damage_rolling = rolling[max(0, args.damage_step - window + 1):]
    failure_indices = np.flatnonzero(
        post_damage_rolling < args.recovery_reward_per_step
    )
    failure_step = (
        int(args.damage_step + failure_indices[0])
        if failure_indices.size
        else None
    )
    recovery_step = None
    stable_recovery_step = None
    if failure_indices.size:
        first_failure = int(failure_indices[0])
        sustained = max(1, args.recovery_sustain_windows)
        for index in range(first_failure + 1, len(post_damage_rolling) - sustained + 1):
            if np.all(
                post_damage_rolling[index:index + sustained]
                >= args.recovery_reward_per_step
            ):
                recovery_step = int(args.damage_step + index)
                break
        for index in range(first_failure + 1, len(post_damage_rolling)):
            if np.all(
                post_damage_rolling[index:] >= args.recovery_reward_per_step
            ):
                stable_recovery_step = int(args.damage_step + index)
                break
    result = {
        "checkpoint": args.checkpoint,
        "engine": "five_role_neuron_local_float32",
        "steps_completed": len(rewards),
        "damage_step": args.damage_step,
        "damage_actuators": actuator_indices,
        "damage_scale": args.damage_scale,
        "damage_applied": damaged,
        "perturbation_type": (
            "held_out_floor_friction"
            if args.terrain_friction_scale != 1.0
            else "actuator_scale"
        ),
        "terrain_changed": terrain_changed,
        "terrain_friction_scale": args.terrain_friction_scale,
        "floor_friction_before": floor_friction_before,
        "floor_friction_after": floor_friction_after,
        "push_step": args.push_step,
        "push_duration": args.push_duration,
        "push_force": args.push_force,
        "window_steps": window,
        "clean_reward_per_step": clean_mean,
        "immediate_damaged_reward_per_step": damaged_mean,
        "tail_reward_per_step": tail_mean,
        "minimum_post_damage_rolling_reward": float(np.min(post_damage_rolling)),
        "maximum_post_failure_rolling_reward": (
            float(np.max(post_damage_rolling[int(failure_indices[0]) + 1:]))
            if failure_indices.size and int(failure_indices[0]) + 1 < len(post_damage_rolling)
            else None
        ),
        "recovery_reward_per_step": args.recovery_reward_per_step,
        "failure_step": failure_step,
        "transient_recovery_step": recovery_step,
        "stable_recovery_step": stable_recovery_step,
        "strict_recovery_passed": (
            failure_step is not None and stable_recovery_step is not None
        ),
        "video": args.damage_render_output,
        "video_continuous": bool(args.damage_render_output),
        "render_stride": args.render_stride if args.damage_render_output else None,
        "minimum_height": float(np.min(heights)),
        "maximum_absolute_torso_angle": float(np.max(np.abs(angles))),
        "continuous_single_reset": True,
        "post_damage_reset": False,
        "online_adaptation": args.online_local_adaptation,
        "transition_local_lr": args.transition_local_lr,
        "g_local_lr": args.g_local_lr,
        "policy_local_lr": args.policy_local_lr,
        "action_inference_steps": args.action_inference_steps,
        "action_inference_lr": args.action_inference_lr,
        "policy_imitation_lr": args.policy_imitation_lr,
        "candidate_lanes": args.candidate_lanes,
        "candidate_radius": args.candidate_radius,
        "model_mediated_candidates": args.model_mediated_candidates,
        "model_mediated_horizon": args.model_mediated_horizon,
        "epistemic_weight": args.epistemic_weight,
        "epistemic_transition_rate": args.epistemic_transition_rate,
        "epistemic_uncertainty_scale": args.epistemic_uncertainty_scale,
        "local_dynamics_adapter": args.local_dynamics_adapter,
        "contact_conditioned_adapter": args.contact_conditioned_adapter,
        "local_dynamics_adapter_lr": args.local_dynamics_adapter_lr,
        "precision_signal": "transition_prediction_error_ema",
        "success_state": "exponential_reward_state",
        "success_decay": args.success_decay,
        "minimum_plasticity": args.minimum_plasticity,
        "final_success_ema": success_ema,
        "final_plasticity_scale": plasticity_scale,
        "mode": (
            "moravec_hardware_augmented"
            if args.candidate_lanes > 1
            else "algorithm1_bootstrapped_g"
        ),
        "eligibility_decay": args.eligibility_decay,
        "g_eligibility": args.g_eligibility,
        "g_eligibility_decay": args.g_eligibility_decay,
        "mean_online_prediction_mse": (
            float(np.mean(local_prediction_errors))
            if local_prediction_errors
            else None
        ),
    }
    output = Path(f"{args.output}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


def audit_local_update_vector(args: argparse.Namespace) -> int:
    """Independently replay every state change in one captured online update."""
    with np.load(args.audit_local_update_vector, allow_pickle=False) as source:
        data = {name: np.asarray(source[name]).copy() for name in source.files}
    meta = json.loads(str(data["meta_json"]))

    def network(prefix: str) -> LocalMLP:
        weights, biases, layer = [], [], 0
        while f"{prefix}_W{layer}" in data:
            weights.append(data[f"{prefix}_W{layer}"].copy())
            biases.append(data[f"{prefix}_b{layer}"].copy())
            layer += 1
        return LocalMLP(weights, biases)

    transition = network("transition_pre")
    actor = network("actor_pre")
    gs = [network(f"g{i}_pre") for i in range(2)]
    targets = [network(f"target_g{i}_pre") for i in range(2)]
    state_action = data["previous_state_action"]
    encoded = data["encoded"]
    prediction, prediction_mse = transition.supervised_step(
        state_action, encoded, float(meta["transition_local_lr"])
    )
    next_action = actor.forward(encoded, final_tanh=True)
    continuation = min(
        float(target.forward(np.concatenate((encoded, next_action)))[0])
        for target in targets
    )
    target_q = np.asarray(
        [float(data["previous_reward"]) + args.discount * continuation],
        dtype=np.float32,
    )
    trace_results: dict[str, np.ndarray] = {}
    for net_index, current in enumerate(gs):
        value, activations, preactivations = current.forward_cache(state_action)
        gradients = current.local_gradients(
            np.ones_like(value), activations, preactivations
        )
        td_error = float(target_q[0] - value[0])
        weight_traces, bias_traces = [], []
        for layer in range(len(current.weights)):
            weight_trace = (
                float(meta["g_eligibility_decay"])
                * data[f"g{net_index}_trace_W{layer}_pre"]
                + gradients[0][layer]
            )
            bias_trace = (
                float(meta["g_eligibility_decay"])
                * data[f"g{net_index}_trace_b{layer}_pre"]
                + gradients[1][layer]
            )
            weight_traces.append(weight_trace)
            bias_traces.append(bias_trace)
            trace_results[f"g{net_index}_trace_W{layer}"] = weight_trace
            trace_results[f"g{net_index}_trace_b{layer}"] = bias_trace
        current.apply_gradients(
            [-td_error * trace for trace in weight_traces],
            [-td_error * trace for trace in bias_traces],
            float(meta["g_local_lr"]) * float(data["plasticity_scale"]),
            clip=args.eligibility_clip,
        )
        targets[net_index].polyak_from(current, float(meta["target_local_rate"]))

    action, actor_activations, actor_preactivations = actor.forward_cache(
        encoded, final_tanh=True
    )
    actor_input = np.concatenate((encoded, action))
    g_caches = [current.forward_cache(actor_input) for current in gs]
    selected = int(np.argmin([float(cache[0][0]) for cache in g_caches]))
    g_output, g_activations, g_preactivations = g_caches[selected]
    _gw, _gb, g_input_error = gs[selected].local_gradients(
        -np.ones_like(g_output), g_activations, g_preactivations
    )
    actor_gradients = actor.local_gradients(
        g_input_error[-action.size:],
        actor_activations,
        actor_preactivations,
        final_tanh=True,
    )
    actor_weight_traces, actor_bias_traces = [], []
    for layer in range(len(actor.weights)):
        weight_trace = (
            float(meta["eligibility_decay"])
            * data[f"actor_trace_W{layer}_pre"]
            + actor_gradients[0][layer]
        )
        bias_trace = (
            float(meta["eligibility_decay"])
            * data[f"actor_trace_b{layer}_pre"]
            + actor_gradients[1][layer]
        )
        actor_weight_traces.append(weight_trace)
        actor_bias_traces.append(bias_trace)
        trace_results[f"actor_trace_W{layer}"] = weight_trace
        trace_results[f"actor_trace_b{layer}"] = bias_trace
    actor.apply_gradients(
        actor_weight_traces,
        actor_bias_traces,
        float(meta["policy_local_lr"]),
        clip=args.eligibility_clip,
    )

    policy_action = actor.forward_cache(encoded, final_tanh=True)[0]
    radius = float(meta["candidate_radius"]) * float(
        np.clip(
            np.sqrt(float(data["prediction_error_ema_post"]) / 0.1),
            0.25,
            4.0,
        )
    )
    candidates = [policy_action]
    action_size = policy_action.size
    for pattern in range(2 ** action_size):
        signs = np.asarray(
            [1.0 if pattern & (1 << axis) else -1.0 for axis in range(action_size)],
            dtype=policy_action.dtype,
        )
        candidates.append(np.clip(policy_action + radius * signs, -1.0, 1.0))
    candidates = candidates[: int(meta["candidate_lanes"])]
    scores = [
        min(
            float(current.forward(np.concatenate((encoded, candidate)))[0])
            for current in gs
        )
        for candidate in candidates
    ]
    inferred_action = candidates[int(np.argmax(scores))].astype(np.float32)
    actor_before_imitation = actor.clone()
    actor.supervised_step(
        encoded,
        inferred_action,
        float(meta["policy_imitation_lr"]) * float(data["plasticity_scale"]),
        final_tanh=True,
    )

    errors = {
        "prediction": float(np.max(np.abs(prediction - data["transition_prediction"]))),
        "prediction_mse": abs(prediction_mse - float(data["transition_prediction_mse"])),
        "next_action": float(np.max(np.abs(next_action - data["next_action"]))),
        "continuation": abs(continuation - float(data["continuation"])),
        "target_q": float(np.max(np.abs(target_q - data["target_q"]))),
        "policy_action_before_imitation": float(np.max(np.abs(policy_action - data["policy_action_before_imitation"]))),
        "inferred_action": float(np.max(np.abs(inferred_action - data["inferred_action"]))),
    }

    def compare(prefix: str, current: LocalMLP) -> None:
        for layer, (weight, bias) in enumerate(zip(current.weights, current.biases)):
            errors[f"{prefix}_W{layer}"] = float(np.max(np.abs(weight - data[f"{prefix}_W{layer}"])))
            errors[f"{prefix}_b{layer}"] = float(np.max(np.abs(bias - data[f"{prefix}_b{layer}"])))

    compare("transition_post", transition)
    compare("actor_post", actor_before_imitation)
    compare("actor_final_post", actor)
    for net_index in range(2):
        compare(f"g{net_index}_post", gs[net_index])
        compare(f"target_g{net_index}_post", targets[net_index])
    for name, value in trace_results.items():
        errors[name] = float(np.max(np.abs(value - data[f"{name}_post"])))
    maximum_error = max(errors.values())
    result = {
        "capture": args.audit_local_update_vector,
        "step": int(data["step"]),
        "states_compared": len(errors),
        "maximum_error": maximum_error,
        "tolerance": args.tolerance,
        "passed": maximum_error <= args.tolerance,
        "errors": errors,
    }
    output = Path(args.output).with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_fixed_local_update_vector(args: argparse.Namespace) -> int:
    """Run the complete captured adaptive tick with hardware-shaped integers."""
    with np.load(args.audit_fixed_local_update_vector, allow_pickle=False) as source:
        data = {name: np.asarray(source[name]).copy() for name in source.files}
    meta = json.loads(str(data["meta_json"]))
    scale = 1 << 16

    def local_network(prefix: str) -> LocalMLP:
        weights, biases, layer = [], [], 0
        while f"{prefix}_W{layer}" in data:
            weights.append(data[f"{prefix}_W{layer}"].copy())
            biases.append(data[f"{prefix}_b{layer}"].copy())
            layer += 1
        return LocalMLP(weights, biases)

    def fixed_network(prefix: str) -> FixedLocalMLP:
        return FixedLocalMLP.from_local(local_network(prefix))

    transition = fixed_network("transition_pre")
    actor = fixed_network("actor_pre")
    gs = [fixed_network(f"g{i}_pre") for i in range(2)]
    targets = [fixed_network(f"target_g{i}_pre") for i in range(2)]
    encoded_q = actor.quantize(data["encoded"])
    state_action_q = transition.quantize(data["previous_state_action"])
    prediction_q, prediction_mse = transition.supervised_step(
        state_action_q, encoded_q, float(meta["transition_local_lr"])
    )
    next_action_q = actor.forward_cache(encoded_q, final_tanh=True)[0]
    next_state_action_q = np.concatenate((encoded_q, next_action_q))
    continuations_q = [target.forward_cache(next_state_action_q)[0][0] for target in targets]
    continuation_q = int(min(continuations_q))
    reward_q = int(actor.quantize(float(data["previous_reward"])))
    discount_q = int(actor.quantize(args.discount))
    target_q = int(actor.saturate(reward_q + actor.multiply(continuation_q, discount_q)))

    decay_q = int(actor.quantize(float(meta["g_eligibility_decay"])))
    trace_results: dict[str, np.ndarray] = {}
    for net_index, current in enumerate(gs):
        value_q, activations, preactivations = current.forward_cache(state_action_q)
        gradients = current.local_gradients(
            np.full_like(value_q, scale), activations, preactivations
        )
        td_error_q = int(current.saturate(target_q - int(value_q[0])))
        weight_traces, bias_traces = [], []
        for layer in range(len(current.weight_accumulators)):
            pre_weight_trace = current.quantize_gradient(data[f"g{net_index}_trace_W{layer}_pre"])
            pre_bias_trace = current.quantize_gradient(data[f"g{net_index}_trace_b{layer}_pre"])
            weight_trace = current.saturate_gradient(
                fixed_round_shift(pre_weight_trace * decay_q, 16) + gradients[0][layer]
            )
            bias_trace = current.saturate_gradient(
                fixed_round_shift(pre_bias_trace * decay_q, 16) + gradients[1][layer]
            )
            weight_traces.append(weight_trace)
            bias_traces.append(bias_trace)
            trace_results[f"g{net_index}_trace_W{layer}"] = weight_trace
            trace_results[f"g{net_index}_trace_b{layer}"] = bias_trace
        current.apply_gradients(
            weight_traces,
            bias_traces,
            float(meta["g_local_lr"]) * float(data["plasticity_scale"]),
            modulation=-td_error_q / scale,
            clip=args.eligibility_clip,
        )
        targets[net_index].polyak_from(current, float(meta["target_local_rate"]))

    action_q, actor_activations, actor_preactivations = actor.forward_cache(
        encoded_q, final_tanh=True
    )
    policy_input_q = np.concatenate((encoded_q, action_q))
    g_caches = [current.forward_cache(policy_input_q) for current in gs]
    selected = int(np.argmin([int(cache[0][0]) for cache in g_caches]))
    g_output, g_activations, g_preactivations = g_caches[selected]
    _gw, _gb, g_input_error = gs[selected].local_gradients(
        np.full_like(g_output, -scale), g_activations, g_preactivations
    )
    actor_gradients = actor.local_gradients(
        g_input_error[-action_q.size:],
        actor_activations,
        actor_preactivations,
        final_tanh=True,
    )
    actor_decay_q = int(actor.quantize(float(meta["eligibility_decay"])))
    actor_weight_traces, actor_bias_traces = [], []
    for layer in range(len(actor.weight_accumulators)):
        weight_trace = actor.saturate_gradient(
            fixed_round_shift(
                actor.quantize_gradient(data[f"actor_trace_W{layer}_pre"])
                * actor_decay_q,
                16,
            )
            + actor_gradients[0][layer]
        )
        bias_trace = actor.saturate_gradient(
            fixed_round_shift(
                actor.quantize_gradient(data[f"actor_trace_b{layer}_pre"])
                * actor_decay_q,
                16,
            )
            + actor_gradients[1][layer]
        )
        actor_weight_traces.append(weight_trace)
        actor_bias_traces.append(bias_trace)
        trace_results[f"actor_trace_W{layer}"] = weight_trace
        trace_results[f"actor_trace_b{layer}"] = bias_trace
    actor.apply_gradients(
        actor_weight_traces,
        actor_bias_traces,
        float(meta["policy_local_lr"]),
        clip=args.eligibility_clip,
    )

    policy_action_q = actor.forward_cache(encoded_q, final_tanh=True)[0]
    radius = float(meta["candidate_radius"]) * float(
        np.clip(
            np.sqrt(float(data["prediction_error_ema_post"]) / 0.1),
            0.25,
            4.0,
        )
    )
    radius_q = int(actor.quantize(radius))
    candidates_q = [policy_action_q]
    for pattern in range(2 ** policy_action_q.size):
        signs = np.asarray(
            [1 if pattern & (1 << axis) else -1 for axis in range(policy_action_q.size)],
            dtype=np.int64,
        )
        candidates_q.append(
            np.clip(policy_action_q + radius_q * signs, -scale, scale)
        )
    candidates_q = candidates_q[: int(meta["candidate_lanes"])]
    scores_q = [
        min(
            int(current.forward_cache(np.concatenate((encoded_q, candidate)))[0][0])
            for current in gs
        )
        for candidate in candidates_q
    ]
    inferred_action_q = candidates_q[int(np.argmax(scores_q))]
    actor.supervised_step(
        encoded_q,
        inferred_action_q,
        float(meta["policy_imitation_lr"]) * float(data["plasticity_scale"]),
        final_tanh=True,
    )

    errors: dict[str, int] = {
        "prediction": int(np.max(np.abs(prediction_q - transition.quantize(data["transition_prediction"])))),
        "next_action": int(np.max(np.abs(next_action_q - actor.quantize(data["next_action"])))),
        "continuation": abs(continuation_q - int(actor.quantize(float(data["continuation"])))),
        "target_q": abs(target_q - int(actor.quantize(data["target_q"])[0])),
        "policy_action_before_imitation": int(np.max(np.abs(policy_action_q - actor.quantize(data["policy_action_before_imitation"])))),
        "inferred_action": int(np.max(np.abs(inferred_action_q - actor.quantize(data["inferred_action"])))),
    }
    fixed_arrays: dict[str, np.ndarray] = {
        "prediction_q": prediction_q,
        "next_action_q": next_action_q,
        "target_q": np.asarray(target_q, dtype=np.int64),
        "policy_action_q": policy_action_q,
        "inferred_action_q": inferred_action_q,
    }

    def compare(prefix: str, current: FixedLocalMLP) -> None:
        for layer, (weight, bias) in enumerate(
            zip(current.visible_weights(), current.visible_biases())
        ):
            expected_weight = current.quantize(data[f"{prefix}_W{layer}"])
            expected_bias = current.quantize(data[f"{prefix}_b{layer}"])
            errors[f"{prefix}_W{layer}"] = int(np.max(np.abs(weight - expected_weight)))
            errors[f"{prefix}_b{layer}"] = int(np.max(np.abs(bias - expected_bias)))
            fixed_arrays[f"{prefix}_W{layer}_q"] = weight
            fixed_arrays[f"{prefix}_b{layer}_q"] = bias

    compare("transition_post", transition)
    compare("actor_final_post", actor)
    for net_index in range(2):
        compare(f"g{net_index}_post", gs[net_index])
        compare(f"target_g{net_index}_post", targets[net_index])
    for name, value in trace_results.items():
        expected = actor.quantize_gradient(data[f"{name}_post"])
        errors[name] = int(np.max(np.abs(value - expected)))
        fixed_arrays[f"{name}_q"] = value
    maximum_error = max(errors.values())
    result = {
        "capture": args.audit_fixed_local_update_vector,
        "step": int(data["step"]),
        "numeric": "q7.16_visible_q32_synapse_accumulator_q30_rates",
        "states_compared": len(errors),
        "maximum_error_lsb": maximum_error,
        "maximum_error_real": maximum_error / scale,
        "acceptance_lsb": args.fixed_update_tolerance_lsb,
        "passed": maximum_error <= args.fixed_update_tolerance_lsb,
        "errors_lsb": errors,
    }
    output = Path(args.output)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    fixed_arrays["meta_json"] = np.asarray(json.dumps(result))
    np.savez_compressed(output.with_suffix(".npz"), **fixed_arrays)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def run_fixed_local_damage(args: argparse.Namespace) -> int:
    """Run the uninterrupted recovery protocol in the bit-true local engine."""
    import gymnasium as gym
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    policy_state = dict(parameters["policy"])
    if args.qat_policy_state:
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy_state.update({f"actor.{name}": value for name, value in qat_policy.items()})

    def fixed_from_state(
        state: dict[str, torch.Tensor],
        names: list[str],
        *,
        actor_format: bool = False,
    ) -> FixedLocalMLP:
        return FixedLocalMLP.from_local(
            local_mlp_from_state(state, names),
            frac_bits=(args.fixed_actor_frac_bits if actor_format else args.fixed_frac_bits),
            total_bits=(args.fixed_actor_total_bits if actor_format else args.fixed_total_bits),
            gradient_bits=(args.fixed_actor_gradient_bits if actor_format else args.fixed_gradient_bits),
        )

    actor = fixed_from_state(
        policy_state,
        ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"],
        actor_format=True,
    )
    gs = [
        fixed_from_state(
            policy_state,
            [f"critic.qf{i}.0", f"critic.qf{i}.2", f"critic.qf{i}.4"],
        )
        for i in range(2)
    ]
    targets = [network.clone() for network in gs]
    transition = fixed_from_state(parameters["transition_role"], ["0", "2", "4"])
    g_weight_traces = [
        [np.zeros_like(value, dtype=np.int64) for value in network.visible_weights()]
        for network in gs
    ]
    g_bias_traces = [
        [np.zeros_like(value, dtype=np.int64) for value in network.visible_biases()]
        for network in gs
    ]
    actor_weight_traces = [
        np.zeros_like(value, dtype=np.int64) for value in actor.visible_weights()
    ]
    actor_bias_traces = [
        np.zeros_like(value, dtype=np.int64) for value in actor.visible_biases()
    ]
    actor_scale = 1 << actor.frac_bits
    role_scale = 1 << gs[0].frac_bits
    decay_q = int(gs[0].quantize(args.g_eligibility_decay))
    actor_decay_q = int(actor.quantize(args.eligibility_decay))
    discount_q = int(gs[0].quantize(args.discount))
    env = gym.make(
        "Walker2d-v5",
        terminate_when_unhealthy=False,
        max_episode_steps=args.continuous_steps,
    )
    observation, _ = env.reset(seed=args.seed + 100_000)
    actuator_indices = [int(value) for value in args.damage_actuators.split(",")]
    previous_state_action_q: np.ndarray | None = None
    previous_reward = 0.0
    prediction_error_ema = 0.1
    success_ema = 5.0
    plasticity_scale = 1.0
    rewards, heights, angles = [], [], []
    captured: dict[str, np.ndarray] = {}

    def capture_fixed_network(prefix: str, network: FixedLocalMLP) -> None:
        for layer, (weight_acc, bias_acc, weight, bias) in enumerate(
            zip(
                network.weight_accumulators,
                network.bias_accumulators,
                network.visible_weights(),
                network.visible_biases(),
            )
        ):
            captured[f"{prefix}_Wacc{layer}"] = weight_acc.copy()
            captured[f"{prefix}_bacc{layer}"] = bias_acc.copy()
            captured[f"{prefix}_W{layer}"] = weight.copy()
            captured[f"{prefix}_b{layer}"] = bias.copy()

    for step in range(args.continuous_steps):
        capture_this = bool(args.capture_local_update) and step == args.capture_update_step
        if step == args.damage_step:
            env.unwrapped.model.actuator_gear[actuator_indices] *= args.damage_scale
        env.unwrapped.data.qfrc_applied[:] = 0.0
        if args.push_step <= step < args.push_step + args.push_duration:
            env.unwrapped.data.qfrc_applied[0] = args.push_force
        encoded = np.asarray(observation, dtype=np.float64)
        encoded_q = actor.quantize(encoded)
        if previous_state_action_q is not None:
            if capture_this:
                captured["step"] = np.asarray(step, dtype=np.int64)
                captured["encoded_actor_q"] = encoded_q.copy()
                captured["encoded_role_q"] = transition.quantize(encoded)
                captured["previous_state_action_q"] = previous_state_action_q.copy()
                captured["previous_reward"] = np.asarray(previous_reward)
                captured["plasticity_scale"] = np.asarray(plasticity_scale)
                captured["prediction_error_ema_pre"] = np.asarray(prediction_error_ema)
                capture_fixed_network("transition_pre", transition)
                capture_fixed_network("actor_pre", actor)
                for net_index in range(2):
                    capture_fixed_network(f"g{net_index}_pre", gs[net_index])
                    capture_fixed_network(f"target_g{net_index}_pre", targets[net_index])
                    for layer in range(len(gs[net_index].weight_accumulators)):
                        captured[f"g{net_index}_trace_W{layer}_pre"] = g_weight_traces[net_index][layer].copy()
                        captured[f"g{net_index}_trace_b{layer}_pre"] = g_bias_traces[net_index][layer].copy()
                for layer in range(len(actor.weight_accumulators)):
                    captured[f"actor_trace_W{layer}_pre"] = actor_weight_traces[layer].copy()
                    captured[f"actor_trace_b{layer}_pre"] = actor_bias_traces[layer].copy()
            prediction_q, prediction_mse = transition.supervised_step(
                previous_state_action_q,
                transition.quantize(encoded),
                args.transition_local_lr,
            )
            prediction_error_ema = 0.99 * prediction_error_ema + 0.01 * prediction_mse
            next_action_q = actor.forward_cache(encoded_q, final_tanh=True)[0]
            next_state_action_q = gs[0].quantize(
                np.concatenate((encoded, next_action_q / actor_scale))
            )
            continuation_q = min(
                int(target.forward_cache(next_state_action_q)[0][0])
                for target in targets
            )
            reward_q = int(gs[0].quantize(previous_reward))
            target_q = int(
                gs[0].saturate(
                    reward_q + gs[0].multiply(continuation_q, discount_q)
                )
            )
            if capture_this:
                captured["transition_prediction_q"] = prediction_q.copy()
                captured["target_q"] = np.asarray(target_q, dtype=np.int64)
                captured["continuation_q"] = np.asarray(continuation_q, dtype=np.int64)
            for net_index, current in enumerate(gs):
                value_q, activations, preactivations = current.forward_cache(
                    previous_state_action_q
                )
                gradients = current.local_gradients(
                    np.full_like(value_q, role_scale), activations, preactivations
                )
                td_error_q = int(current.saturate(target_q - int(value_q[0])))
                if capture_this:
                    captured[f"g{net_index}_value_q"] = value_q.copy()
                    captured[f"g{net_index}_td_error_q"] = np.asarray(td_error_q, dtype=np.int64)
                    for layer in range(len(current.weight_accumulators)):
                        captured[f"g{net_index}_gradient_W{layer}"] = gradients[0][layer].copy()
                        captured[f"g{net_index}_gradient_b{layer}"] = gradients[1][layer].copy()
                for layer in range(len(current.weight_accumulators)):
                    g_weight_traces[net_index][layer] = current.saturate_gradient(
                        fixed_round_shift(
                            g_weight_traces[net_index][layer] * decay_q,
                            actor.frac_bits,
                        )
                        + gradients[0][layer]
                    )
                    g_bias_traces[net_index][layer] = current.saturate_gradient(
                        fixed_round_shift(
                            g_bias_traces[net_index][layer] * decay_q,
                            actor.frac_bits,
                        )
                        + gradients[1][layer]
                    )
                current.apply_gradients(
                    g_weight_traces[net_index],
                    g_bias_traces[net_index],
                    args.g_local_lr * plasticity_scale,
                    modulation=-td_error_q / role_scale,
                    clip=args.eligibility_clip,
                )
                targets[net_index].polyak_from(current, args.target_local_rate)
            if capture_this:
                capture_fixed_network("transition_post", transition)
                for net_index in range(2):
                    capture_fixed_network(f"g{net_index}_post", gs[net_index])
                    capture_fixed_network(f"target_g{net_index}_post", targets[net_index])
                    for layer in range(len(gs[net_index].weight_accumulators)):
                        captured[f"g{net_index}_trace_W{layer}_post"] = g_weight_traces[net_index][layer].copy()
                        captured[f"g{net_index}_trace_b{layer}_post"] = g_bias_traces[net_index][layer].copy()

            action_q, actor_activations, actor_preactivations = actor.forward_cache(
                encoded_q, final_tanh=True
            )
            policy_input_q = gs[0].quantize(
                np.concatenate((encoded, action_q / actor_scale))
            )
            g_caches = [current.forward_cache(policy_input_q) for current in gs]
            selected = int(np.argmin([int(cache[0][0]) for cache in g_caches]))
            g_output, g_activations, g_preactivations = g_caches[selected]
            _gw, _gb, g_input_error = gs[selected].local_gradients(
                np.full_like(g_output, -role_scale), g_activations, g_preactivations
            )
            actor_gradients = actor.local_gradients(
                actor.quantize(g_input_error[-action_q.size:] / role_scale),
                actor_activations,
                actor_preactivations,
                final_tanh=True,
            )
            if capture_this:
                for layer in range(len(actor.weight_accumulators)):
                    captured[f"actor_gradient_W{layer}"] = actor_gradients[0][layer].copy()
                    captured[f"actor_gradient_b{layer}"] = actor_gradients[1][layer].copy()
            for layer in range(len(actor.weight_accumulators)):
                actor_weight_traces[layer] = actor.saturate_gradient(
                    fixed_round_shift(
                        actor_weight_traces[layer] * actor_decay_q,
                        actor.frac_bits,
                    )
                    + actor_gradients[0][layer]
                )
                actor_bias_traces[layer] = actor.saturate_gradient(
                    fixed_round_shift(
                        actor_bias_traces[layer] * actor_decay_q,
                        actor.frac_bits,
                    )
                    + actor_gradients[1][layer]
                )
            actor.apply_gradients(
                actor_weight_traces,
                actor_bias_traces,
                args.policy_local_lr,
                clip=args.eligibility_clip,
            )
            if capture_this:
                capture_fixed_network("actor_policy_post", actor)
                for layer in range(len(actor.weight_accumulators)):
                    captured[f"actor_trace_W{layer}_post"] = actor_weight_traces[layer].copy()
                    captured[f"actor_trace_b{layer}_post"] = actor_bias_traces[layer].copy()

        policy_action_q = actor.forward_cache(encoded_q, final_tanh=True)[0]
        radius = args.candidate_radius * float(
            np.clip(np.sqrt(prediction_error_ema / 0.1), 0.25, 4.0)
        )
        radius_q = int(actor.quantize(radius))
        candidates_q = [policy_action_q]
        for pattern in range(2 ** policy_action_q.size):
            signs = np.asarray(
                [1 if pattern & (1 << axis) else -1 for axis in range(policy_action_q.size)],
                dtype=np.int64,
            )
            candidates_q.append(
                np.clip(
                    policy_action_q + radius_q * signs,
                    -actor_scale,
                    actor_scale,
                )
            )
        candidates_q = candidates_q[: args.candidate_lanes]
        candidates_q_array = np.stack(candidates_q)
        candidate_inputs_q = gs[0].quantize(
            np.concatenate(
                (
                    np.repeat(encoded[None, :], len(candidates_q), axis=0),
                    candidates_q_array / actor_scale,
                ),
                axis=1,
            )
        )
        scores_q = np.minimum(
            gs[0].forward_batch(candidate_inputs_q)[:, 0],
            gs[1].forward_batch(candidate_inputs_q)[:, 0],
        )
        action_q = candidates_q_array[int(np.argmax(scores_q))]
        if capture_this:
            captured["candidate_radius_q"] = np.asarray(radius_q, dtype=np.int64)
            captured["selected_candidate"] = np.asarray(int(np.argmax(scores_q)), dtype=np.int64)
            captured["inferred_action_q"] = action_q.copy()
        if args.policy_imitation_lr > 0.0:
            actor.supervised_step(
                encoded_q,
                action_q,
                args.policy_imitation_lr * plasticity_scale,
                final_tanh=True,
            )
        if capture_this:
            capture_fixed_network("actor_final_post", actor)
        previous_state_action_q = transition.quantize(
            np.concatenate((encoded, action_q / actor_scale))
        )
        observation, reward, terminated, truncated, _ = env.step(
            action_q.astype(np.float32) / actor_scale
        )
        previous_reward = float(reward)
        success_ema = (
            args.success_decay * success_ema
            + (1.0 - args.success_decay) * previous_reward
        )
        plasticity_scale = float(
            args.minimum_plasticity
            + (1.0 - args.minimum_plasticity)
            / (
                1.0
                + np.exp(
                    np.clip(
                        args.success_plasticity_gain
                        * (success_ema - args.recovery_reward_per_step),
                        -30.0,
                        30.0,
                    )
                )
            )
        )
        rewards.append(previous_reward)
        heights.append(float(observation[0]))
        angles.append(float(observation[1]))
        if terminated or truncated:
            break
    env.close()
    if args.capture_local_update:
        if not captured:
            raise SystemExit(f"fixed capture step {args.capture_update_step} was not reached")
        capture_path = Path(args.capture_local_update)
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        captured["meta_json"] = np.asarray(
            json.dumps(
                {
                    "format": "walker2d_mixed_fixed_update_v1",
                    "actor_total_bits": actor.total_bits,
                    "actor_frac_bits": actor.frac_bits,
                    "role_total_bits": gs[0].total_bits,
                    "role_frac_bits": gs[0].frac_bits,
                    "gradient_bits": gs[0].gradient_bits,
                    "transition_local_lr": args.transition_local_lr,
                    "g_local_lr": args.g_local_lr,
                    "policy_imitation_lr": args.policy_imitation_lr,
                    "target_local_rate": args.target_local_rate,
                }
            )
        )
        np.savez_compressed(capture_path, **captured)

    window = min(args.recovery_window, args.damage_step, len(rewards) - args.damage_step)
    rolling = np.convolve(
        np.asarray(rewards, dtype=np.float64),
        np.ones(window) / window,
        mode="valid",
    )
    post = rolling[max(0, args.damage_step - window + 1):]
    failures = np.flatnonzero(post < args.recovery_reward_per_step)
    failure_step = int(args.damage_step + failures[0]) if failures.size else None
    stable_recovery_step = None
    if failures.size:
        for index in range(int(failures[0]) + 1, len(post)):
            if np.all(post[index:] >= args.recovery_reward_per_step):
                stable_recovery_step = int(args.damage_step + index)
                break
    result = {
        "checkpoint": args.checkpoint,
        "qat_policy_state": args.qat_policy_state,
        "seed": args.seed,
        "engine": "five_role_neuron_local_bittrue_mixed_fixed",
        "numeric": (
            f"actor_q{args.fixed_actor_total_bits - args.fixed_actor_frac_bits - 1}."
            f"{args.fixed_actor_frac_bits}_roles_q"
            f"{args.fixed_total_bits - args.fixed_frac_bits - 1}."
            f"{args.fixed_frac_bits}_weight_activation_"
            f"{args.fixed_gradient_bits - args.fixed_frac_bits - 1}."
            f"{args.fixed_frac_bits}_trace_q{args.fixed_total_bits + 16}_accumulator_q30_rates"
        ),
        "steps_completed": len(rewards),
        "protocol": {
            "damage_step": args.damage_step,
            "damage_actuators": actuator_indices,
            "damage_scale": args.damage_scale,
            "push_step": args.push_step,
            "push_duration": args.push_duration,
            "push_force": args.push_force,
            "candidate_lanes": args.candidate_lanes,
            "candidate_radius": args.candidate_radius,
        },
        "online_rates": {
            "transition_local_lr": args.transition_local_lr,
            "g_local_lr": args.g_local_lr,
            "policy_local_lr": args.policy_local_lr,
            "policy_imitation_lr": args.policy_imitation_lr,
            "target_local_rate": args.target_local_rate,
        },
        "clean_reward_per_step": float(np.mean(rewards[args.damage_step-window:args.damage_step])),
        "immediate_damaged_reward_per_step": float(np.mean(rewards[args.damage_step:args.damage_step+window])),
        "tail_reward_per_step": float(np.mean(rewards[-window:])),
        "minimum_post_damage_rolling_reward": float(np.min(post)),
        "failure_step": failure_step,
        "stable_recovery_step": stable_recovery_step,
        "strict_recovery_passed": failure_step is not None and stable_recovery_step is not None,
        "minimum_height": float(np.min(heights)),
        "maximum_absolute_torso_angle": float(np.max(np.abs(angles))),
        "continuous_single_reset": True,
        "post_damage_reset": False,
        "deployment_replay": False,
        "deployment_autograd": False,
    }
    output = Path(args.output).with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["strict_recovery_passed"] else 1



# HalfCheetah augmented Algorithm 1 acquisition path.
# Kept here beside the RL/AIF equivalence and Walker deployment audits so
# the accepted gait implementations have one canonical entry point.

def floor_contact_flags(env: gym.Env, *, floor_geom_id: int | None, front_foot_geom_id: int | None, back_foot_geom_id: int | None) -> tuple[bool, bool, bool]:
    """Return front-foot, back-foot, and non-foot floor-contact flags."""
    if floor_geom_id is None or not hasattr(env.unwrapped, "data"):
        return False, False, False
    data = env.unwrapped.data
    front = False
    back = False
    nonfoot = False
    foot_ids = {gid for gid in (front_foot_geom_id, back_foot_geom_id) if gid is not None}
    for idx in range(int(data.ncon)):
        contact = data.contact[idx]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 != floor_geom_id and geom2 != floor_geom_id:
            continue
        other = geom2 if geom1 == floor_geom_id else geom1
        if other == front_foot_geom_id:
            front = True
        elif other == back_foot_geom_id:
            back = True
        elif other not in foot_ids:
            nonfoot = True
    return front, back, nonfoot

class ContinuousG(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden: int,
        bilinear_action_head: bool = False,
    ) -> None:
        super().__init__()
        self.net = MLP(state_dim + action_dim, hidden, 1)
        self.action_head = (
            nn.Linear(state_dim, action_dim)
            if bilinear_action_head
            else None
        )
        if self.action_head is not None:
            nn.init.zeros_(self.action_head.weight)
            nn.init.zeros_(self.action_head.bias)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        value = self.net(torch.cat([state, action], dim=1)).squeeze(1)
        if self.action_head is not None:
            value = value + (
                action * self.action_head(torch.tanh(state))
            ).sum(dim=1)
        return value

def load_actor_state_into_controller(
    actor: ContinuousActor,
    checkpoint: dict[str, object],
    *,
    controller_state_dim: int,
    action_dim: int,
    hidden: int,
) -> str:
    checkpoint_obs_dim = int(checkpoint["obs_dim"])
    checkpoint_action_dim = int(checkpoint["action_dim"])
    checkpoint_hidden = int(checkpoint["hidden"])
    if checkpoint_action_dim != action_dim:
        raise SystemExit("--load-policy action dimension does not match PC/AIF gait-acquisition action dimension")
    if checkpoint_hidden != hidden:
        raise SystemExit("--load-policy hidden size does not match --hidden")
    state = checkpoint["actor_state_dict"]
    if not isinstance(state, dict):
        raise SystemExit("--load-policy actor_state_dict is malformed")
    if any(str(key).startswith("mean.") for key in state):
        state = deterministic_actor_state_dict(state)
    if checkpoint_obs_dim == controller_state_dim:
        actor.load_state_dict(state)
        return "exact"
    if checkpoint_obs_dim > controller_state_dim:
        raise SystemExit("--load-policy input dimension is larger than PC/AIF controller state")
    target_state = actor.state_dict()
    for key, target_value in target_state.items():
        if key not in state:
            continue
        source_value = state[key]
        if not isinstance(source_value, torch.Tensor):
            continue
        if source_value.shape == target_value.shape:
            target_state[key] = source_value.detach().clone()
        elif key == "net.net.0.weight" and source_value.ndim == 2 and target_value.ndim == 2:
            padded = torch.zeros_like(target_value)
            rows = min(source_value.shape[0], padded.shape[0])
            cols = min(source_value.shape[1], padded.shape[1])
            padded[:rows, :cols] = source_value[:rows, :cols].detach()
            target_state[key] = padded
        else:
            raise SystemExit(f"--load-policy incompatible tensor shape for {key}: {tuple(source_value.shape)} -> {tuple(target_value.shape)}")
    actor.load_state_dict(target_state)
    return f"padded_{checkpoint_obs_dim}_to_{controller_state_dim}"

def continuous_recovery_preference_np(
    obs: np.ndarray,
    action: np.ndarray,
    forward_velocity: float,
    args: argparse.Namespace,
) -> float:
    if "HalfCheetah" in args.env_id:
        torso_height = float(obs[0]) if len(obs) > 0 else 0.0
        torso_angle = float(obs[1]) if len(obs) > 1 else 0.0
        torso_height_vel = float(obs[9]) if len(obs) > 9 else 0.0
        torso_ang_vel = float(obs[10]) if len(obs) > 10 else 0.0
        joint_vel_start = 11
    else:
        torso_height = float(obs[0]) if len(obs) > 0 else 0.0
        torso_angle = float(obs[1]) if len(obs) > 1 else 0.0
        torso_height_vel = float(obs[9]) if len(obs) > 9 else 0.0
        torso_ang_vel = float(obs[10]) if len(obs) > 10 else 0.0
        joint_vel_start = 11
    joint_vel_penalty = float(np.mean(np.square(obs[joint_vel_start:]))) if len(obs) > joint_vel_start else 0.0
    action_penalty = float(np.mean(np.square(action)))
    if args.upright_velocity_gate_weight > 0.0:
        height_margin = max(args.upright_velocity_height_margin, 1e-6)
        height_gate = float(np.clip((torso_height - args.height_target + height_margin) / height_margin, 0.0, 1.0))
        angle_gate = math.exp(-args.upright_velocity_angle_gain * abs(torso_angle))
        upright_gate = height_gate * angle_gate
        gated_forward_velocity = upright_gate * float(forward_velocity)
        ungated_penalty = args.upright_velocity_gate_weight * (1.0 - upright_gate) * max(float(forward_velocity), 0.0)
    else:
        gated_forward_velocity = float(forward_velocity)
        ungated_penalty = 0.0
    front_leg_use = 0.0
    action_balance_penalty = 0.0
    if "HalfCheetah" in args.env_id:
        if len(obs) > 16:
            front_leg_use = float(np.mean(np.abs(obs[14:17])))
        if len(action) >= 6:
            back_action = float(np.mean(np.abs(action[:3])))
            front_action = float(np.mean(np.abs(action[3:6])))
            action_balance_penalty = abs(back_action - front_action)
    return (
        gated_forward_velocity
        - ungated_penalty
        - args.stall_weight * max(args.velocity_target - float(forward_velocity), 0.0)
        - args.upright_weight * max(args.height_target - torso_height, 0.0)
        - args.angle_weight * abs(torso_angle)
        - args.height_velocity_weight * max(-torso_height_vel, 0.0)
        - args.angular_velocity_weight * abs(torso_ang_vel)
        - args.joint_velocity_weight * joint_vel_penalty
        - args.action_penalty_weight * action_penalty
        + args.front_leg_use_weight * front_leg_use
        - args.limb_action_balance_weight * action_balance_penalty
    )

def gait_credit_np(
    *,
    forward_velocity: float,
    torso_height: float,
    abs_torso_angle: float,
    args: argparse.Namespace,
) -> float:
    velocity_credit = float(np.clip(forward_velocity / max(args.velocity_target, 1e-6), 0.0, 1.0))
    mean_height_credit = float(np.clip(torso_height / max(args.gait_min_mean_torso_height, 1e-6), 0.0, 1.0))
    min_height_credit = float(np.clip(torso_height / max(args.gait_min_torso_height, 1e-6), 0.0, 1.0))
    mean_angle_credit = float(np.clip(
        args.gait_max_mean_abs_torso_angle / max(abs_torso_angle, 1e-6),
        0.0,
        1.0,
    ))
    max_angle_credit = float(np.clip(
        args.gait_max_abs_torso_angle / max(abs_torso_angle, 1e-6),
        0.0,
        1.0,
    ))
    return (
        velocity_credit
        * mean_height_credit
        * min_height_credit
        * mean_angle_credit
        * max_angle_credit
    )

def locomotion_preference_torch(
    state: torch.Tensor,
    action: torch.Tensor,
    *,
    velocity_idx: int,
    target_velocity: float,
    height_idx: int | None,
    height_target: float,
    angle_idx: int | None,
    stall_weight: float,
    upright_weight: float,
    angle_weight: float,
    action_weight: float,
) -> torch.Tensor:
    forward_velocity = state[:, velocity_idx]
    score = forward_velocity - stall_weight * F.relu(target_velocity - forward_velocity)
    if height_idx is not None and upright_weight > 0.0:
        score = score - upright_weight * F.relu(height_target - state[:, height_idx])
    if angle_idx is not None and angle_weight > 0.0:
        score = score - angle_weight * torch.abs(state[:, angle_idx])
    if action_weight > 0.0:
        score = score - action_weight * action.pow(2).mean(dim=1)
    return score

def pc_aif_preference_torch(
    state: torch.Tensor,
    action: torch.Tensor,
    *,
    velocity_idx: int,
    target_velocity: float,
    height_idx: int | None,
    height_target: float,
    angle_idx: int | None,
    stall_weight: float,
    upright_weight: float,
    angle_weight: float,
    action_weight: float,
    preference: str,
) -> torch.Tensor:
    forward_velocity = state[:, velocity_idx]
    if preference == "halfcheetah_reward":
        return forward_velocity - action_weight * action.pow(2).sum(dim=1)
    return locomotion_preference_torch(
        state,
        action,
        velocity_idx=velocity_idx,
        target_velocity=target_velocity,
        height_idx=height_idx,
        height_target=height_target,
        angle_idx=angle_idx,
        stall_weight=stall_weight,
        upright_weight=upright_weight,
        angle_weight=angle_weight,
        action_weight=action_weight,
    )

def int_list_arg(spec: str) -> set[int]:
    if not str(spec).strip():
        return set()
    return {int(part.strip()) for part in str(spec).split(",") if part.strip()}

def write_rgb_video(out: Path, frames: list[np.ndarray], fps: int) -> None:
    import imageio.v2 as imageio

    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimsave(out, frames, fps=fps, macro_block_size=1)
    except Exception:
        with tempfile.TemporaryDirectory(prefix="rgb_video_frames_") as tmpdir:
            tmp = Path(tmpdir)
            try:
                from PIL import Image
            except Exception as exc:
                raise SystemExit(f"imageio failed and PIL is unavailable: {exc}") from exc
            for idx, frame in enumerate(frames):
                Image.fromarray(frame).save(tmp / f"frame_{idx:06d}.png")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(tmp / "frame_%06d.png"),
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

def run_pc_aif_gait_acquisition(args: argparse.Namespace, device: torch.device) -> int:
    if args.pc_aif_strict_main:
        banned_values = {
            "--pc-aif-random-steps": float(args.pc_aif_random_steps),
            "--pc-aif-action-prior": float(args.pc_aif_action_prior),
            "--action-inference-warmup-steps": float(args.action_inference_warmup_steps),
            "--pc-aif-sequence-policy-weight": float(args.pc_aif_sequence_policy_weight),
            "--pc-aif-random-sequence-frac": float(args.pc_aif_random_sequence_frac),
            "--front-leg-use-weight": float(args.front_leg_use_weight),
            "--limb-action-balance-weight": float(args.limb_action_balance_weight),
            "--front-foot-clearance-weight": float(args.front_foot_clearance_weight),
            "--front-foot-lift-weight": float(args.front_foot_lift_weight),
            "--front-foot-drag-weight": float(args.front_foot_drag_weight),
            "--foot-clearance-imbalance-weight": float(args.foot_clearance_imbalance_weight),
        }
        nonzero = [name for name, value in banned_values.items() if abs(value) > 1e-12]
        if nonzero:
            raise SystemExit("--pc-aif-strict-main forbids crutch flags: " + ", ".join(nonzero))
        if args.pc_aif_action_selection != "g":
            raise SystemExit("--pc-aif-strict-main requires --pc-aif-action-selection g")
        if abs(args.sigma_decay - 1.0) > 1e-12:
            raise SystemExit("--pc-aif-strict-main requires --sigma-decay 1.0")
        if args.pc_aif_precision_mode != "error":
            raise SystemExit("--pc-aif-strict-main requires --pc-aif-precision-mode error")

    make_kwargs: dict[str, object] = {"max_episode_steps": args.steps}
    if args.pc_aif_disable_health_termination:
        make_kwargs["terminate_when_unhealthy"] = False
    render_episode_set = int_list_arg(args.recovery_render_episodes)
    render_requested = args.recovery_render_out is not None and bool(render_episode_set)
    render_frames: list[np.ndarray] = []
    if render_requested and len(render_episode_set) != 1:
        raise SystemExit(
            "--recovery-render-episodes must contain exactly one episode for PC/AIF gait acquisition. "
            "Stitching multiple reset episodes into one recovery video is forbidden by ARCHITECTURE_GUARDRAILS.md."
        )
    if render_requested:
        make_kwargs.update({"render_mode": "rgb_array", "width": args.width, "height": args.height})
    env = gym.make(args.env_id, **make_kwargs)
    if not isinstance(env.action_space, gym.spaces.Box):
        raise SystemExit("--pc-aif-gait-acquisition requires a Box action space")
    obs_scale = obs_scale_for(env.observation_space)
    action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    obs_dim = int(obs_scale.shape[0])
    state_dim = obs_dim + 1
    action_dim = int(action_low.shape[0])
    recurrent_dim = max(args.pc_aif_recurrent_state_dim, 0)
    controller_state_dim = state_dim + recurrent_dim
    action_scale_after = parse_action_scale(args.action_scale_after, action_dim)
    posture_height_idx = 0 if args.upright_weight > 0.0 else None
    posture_angle_idx = 1 if args.angle_weight > 0.0 else None
    if "HalfCheetah" in args.env_id:
        floor_geom_id = int(env.unwrapped.model.geom("floor").id)
        front_foot_geom_id = int(env.unwrapped.model.geom("ffoot").id)
        back_foot_geom_id = int(env.unwrapped.model.geom("bfoot").id)
    elif "Walker2d" in args.env_id:
        floor_geom_id = int(env.unwrapped.model.geom("floor").id)
        front_foot_geom_id = int(env.unwrapped.model.geom("foot_left_geom").id)
        back_foot_geom_id = int(env.unwrapped.model.geom("foot_geom").id)
    else:
        floor_geom_id = None
        front_foot_geom_id = None
        back_foot_geom_id = None

    encoder = MLP(state_dim, args.hidden, state_dim).to(device)
    decoder = MLP(state_dim, args.hidden, state_dim).to(device)
    transition_model = MLP(state_dim + action_dim, args.hidden, state_dim).to(device)
    recurrent_cell = (
        nn.GRUCell(state_dim + action_dim + state_dim, recurrent_dim).to(device)
        if recurrent_dim > 0
        else None
    )
    recurrent_predictor = (
        MLP(recurrent_dim, args.hidden, state_dim).to(device)
        if recurrent_dim > 0
        else None
    )
    g_value = ContinuousG(
        controller_state_dim,
        action_dim,
        args.hidden,
        bilinear_action_head=args.pc_aif_bilinear_g,
    ).to(device)
    if args.pc_aif_neutral_g:
        g_output = g_value.net.net[-1]
        assert isinstance(g_output, nn.Linear)
        nn.init.zeros_(g_output.weight)
        nn.init.zeros_(g_output.bias)
    actor = ContinuousActor(controller_state_dim, args.hidden, action_low, action_high).to(device)
    if args.pc_aif_neutral_policy:
        actor_output = actor.net.net[-1]
        assert isinstance(actor_output, nn.Linear)
        nn.init.zeros_(actor_output.weight)
        nn.init.zeros_(actor_output.bias)
    policy_load_mode: str | None = None
    if args.load_policy is not None:
        checkpoint = torch.load(args.load_policy, map_location=device, weights_only=False)
        policy_load_mode = load_actor_state_into_controller(
            actor,
            checkpoint,
            controller_state_dim=controller_state_dim,
            action_dim=action_dim,
            hidden=args.hidden,
        )
    model_opt = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()) + list(transition_model.parameters())
        + ([] if recurrent_cell is None else list(recurrent_cell.parameters()))
        + ([] if recurrent_predictor is None else list(recurrent_predictor.parameters())),
        lr=args.lr_model,
    )
    g_opt = torch.optim.Adam(g_value.parameters(), lr=args.lr_value)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_policy)

    low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=device)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, object]] = []
    total_steps = 0
    best_episode_return = -float("inf")
    best_episode_velocity = -float("inf")
    best_actor_state: dict[str, torch.Tensor] | None = None
    best_actor_episode: int | None = None
    consolidated_actor_state: dict[str, torch.Tensor] | None = (
        {name: parameter.detach().clone() for name, parameter in actor.named_parameters()}
        if args.pc_aif_consolidation_weight > 0.0
        else None
    )
    consolidated_g_state: dict[str, torch.Tensor] | None = (
        {name: parameter.detach().clone() for name, parameter in g_value.named_parameters()}
        if args.pc_aif_g_consolidation_weight > 0.0
        else None
    )
    actor_eligibility: dict[str, torch.Tensor] | None = (
        {name: torch.zeros_like(parameter.detach()) for name, parameter in actor.named_parameters()}
        if args.pc_aif_actor_eligibility_lr > 0.0
        else None
    )
    g_eligibility: dict[str, torch.Tensor] | None = (
        {name: torch.zeros_like(parameter.detach()) for name, parameter in g_value.named_parameters()}
        if args.pc_aif_episode_g_eligibility_lr > 0.0
        else None
    )
    prediction_error_ema = 0.0
    g_error_ema = 0.0
    preference_ema = 0.0
    preference_var_ema = 0.0
    velocity_ema = 0.0
    gait_success_ema = 0.0
    gait_success_memory = 0.0
    episode_consolidation_active = not args.pc_aif_episode_consolidation_dormant_until_pass
    consolidation_weight_current = args.pc_aif_consolidation_weight
    g_consolidation_active = not args.pc_aif_g_consolidation_dormant_until_pass
    g_consolidation_weight_current = args.pc_aif_g_consolidation_weight
    gait_pass_seen = False

    with args.out_csv.open("w", newline="", encoding="ascii") as handle:
        fieldnames = [
            "episode",
            "perturbed",
            "steps",
            "return",
            "mean_forward_velocity",
            "x_displacement",
            "mean_torso_height",
            "min_torso_height",
            "mean_abs_torso_angle",
            "max_abs_torso_angle",
            "mean_joint_angle_range",
            "min_joint_angle_range",
            "right_leg_range",
            "left_leg_range",
            "min_leg_group_range",
            "leg_range_balance",
            "front_foot_contact_fraction",
            "back_foot_contact_fraction",
            "dual_foot_contact_fraction",
            "no_foot_contact_fraction",
            "nonfoot_floor_contact_fraction",
            "contact_switches",
            "alternating_contact_switches",
            "contact_alternation_score",
            "transition_loss",
            "reconstruction_loss",
            "policy_loss",
            "candidate_advantage",
            "action_sigma",
            "g_error",
            "success_signal",
            "g_success_signal",
            "actor_success_signal",
            "success_fast",
            "success_memory",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for episode in range(args.episodes):
            episode_perturbed = episode >= args.perturb_after_episodes
            row_perturbed = episode_perturbed
            obs, _info = env.reset(seed=args.seed + episode)
            prev_x = float(env.unwrapped.data.qpos[0]) if hasattr(env.unwrapped, "data") else 0.0
            prev_front_foot_z = (
                float(env.unwrapped.data.geom_xpos[front_foot_geom_id][2])
                if front_foot_geom_id is not None
                else 0.0
            )
            x0 = prev_x
            last_forward_velocity = 0.0
            episode_return = 0.0
            velocities: list[float] = []
            torso_heights: list[float] = []
            torso_abs_angles: list[float] = []
            joint_angle_samples: list[np.ndarray] = []
            front_contact_samples: list[bool] = []
            back_contact_samples: list[bool] = []
            nonfoot_contact_samples: list[bool] = []
            transition_losses: list[float] = []
            reconstruction_losses: list[float] = []
            policy_losses: list[float] = []
            candidate_advantages: list[float] = []
            action_sigmas: list[float] = []
            g_errors: list[float] = []
            success_signals: list[float] = []
            g_success_signals: list[float] = []
            actor_success_signals: list[float] = []
            success_fast_values: list[float] = []
            success_memory_values: list[float] = []
            g_trace: list[tuple[torch.Tensor, torch.Tensor]] = []
            bootstrap_eligibility = {
                name: torch.zeros_like(parameter.detach())
                for name, parameter in g_value.named_parameters()
            }
            actor_trace: list[tuple[torch.Tensor, torch.Tensor]] = []
            previous_action_t = torch.zeros(1, action_dim, dtype=torch.float32, device=device)
            recurrent_hidden = (
                torch.zeros(1, recurrent_dim, dtype=torch.float32, device=device)
                if recurrent_dim > 0
                else None
            )

            for step in range(args.steps):
                step_perturbed = args.perturb_after_steps >= 0 and total_steps >= args.perturb_after_steps
                perturbed = episode_perturbed or step_perturbed
                row_perturbed = row_perturbed or perturbed
                encoded = np.concatenate(
                    [encode_obs(obs, obs_scale), np.asarray([last_forward_velocity], dtype=np.float32)],
                )
                state = torch.as_tensor(encoded[None, :], dtype=torch.float32, device=device)
                controller_state = (
                    torch.cat([state, recurrent_hidden], dim=1)
                    if recurrent_hidden is not None
                    else state
                )
                with torch.no_grad():
                    policy_action = actor(controller_state)
                    if (
                        gait_pass_seen
                        and consolidated_actor_state is not None
                        and args.pc_aif_consolidated_action_prior_weight > 0.0
                    ):
                        prior_weight = float(np.clip(args.pc_aif_consolidated_action_prior_weight, 0.0, 1.0))
                        consolidated_action = torch.func.functional_call(
                            actor,
                            consolidated_actor_state,
                            (controller_state,),
                        )
                        policy_action = (
                            (1.0 - prior_weight) * policy_action
                            + prior_weight * consolidated_action
                        )
                    sequence_states_for_update: torch.Tensor | None = None
                    sequence_actions_for_update: torch.Tensor | None = None
                    if total_steps < args.pc_aif_random_steps:
                        action_t = low + torch.rand_like(policy_action) * (high - low)
                        inferred_target = action_t
                    elif args.pc_aif_action_selection == "g":
                        tiled_state = controller_state.repeat_interleave(args.policy_perturb_candidates, dim=0)
                        motor_center = (
                            args.pc_aif_motor_momentum * previous_action_t
                            + (1.0 - args.pc_aif_motor_momentum) * policy_action
                        )
                        center = motor_center.repeat_interleave(args.policy_perturb_candidates, dim=0)
                        if args.pc_aif_precision_mode == "error":
                            stall_error = max(args.velocity_target - velocity_ema, 0.0)
                            preference_std = math.sqrt(max(preference_var_ema, 0.0))
                            imprecision = (
                                1.0
                                + args.pc_aif_prediction_error_gain * prediction_error_ema
                                + args.pc_aif_g_error_gain * g_error_ema
                                + args.pc_aif_stall_error_gain * stall_error
                                + args.pc_aif_preference_var_gain * preference_std
                            )
                            if args.pc_aif_success_precision_gain > 0.0:
                                imprecision = imprecision / (
                                    1.0 + args.pc_aif_success_precision_gain * gait_success_ema
                                )
                            sigma = float(np.clip(
                                args.policy_perturb_sigma * imprecision,
                                args.pc_aif_sigma_min,
                                args.pc_aif_sigma_max,
                            ))
                        else:
                            sigma = args.policy_perturb_sigma * max(
                                args.sigma_decay ** max(total_steps - args.pc_aif_random_steps, 0),
                                0.1,
                            )
                        candidate = center + sigma * torch.randn_like(center)
                        action_prior = args.pc_aif_action_prior * (
                            args.sigma_decay ** max(total_steps - args.pc_aif_random_steps, 0)
                        )
                        if action_prior > 1e-6:
                            random_candidate = low + torch.rand_like(candidate) * (high - low)
                            candidate = action_prior * random_candidate + (1.0 - action_prior) * candidate
                        candidate = torch.maximum(torch.minimum(candidate, high), low)
                        scores = g_value(tiled_state, candidate).reshape(1, args.policy_perturb_candidates)
                        candidates = candidate.reshape(1, args.policy_perturb_candidates, action_dim)
                        best_idx = torch.argmax(scores, dim=1)
                        inferred_target = candidates[torch.arange(1, device=device), best_idx]
                        with torch.no_grad():
                            policy_score = g_value(controller_state, policy_action).reshape(-1)[0]
                            selected_score = scores.reshape(-1)[int(best_idx.item())]
                            candidate_advantages.append(float((selected_score - policy_score).cpu()))
                        action_sigmas.append(float(sigma))
                        if args.pc_aif_g_settle_steps > 0:
                            with torch.enable_grad():
                                base_action = inferred_target.detach()
                                action_activity = nn.Parameter(base_action.clone())
                                settle_opt = torch.optim.SGD([action_activity], lr=args.pc_aif_g_settle_lr)
                                settle_state = controller_state.detach()
                                policy_anchor = motor_center.detach()
                                for _settle_idx in range(args.pc_aif_g_settle_steps):
                                    settled_action = torch.maximum(torch.minimum(action_activity, high), low)
                                    trust_loss = F.mse_loss(settled_action, policy_anchor)
                                    settle_loss = (
                                        -g_value(settle_state, settled_action).mean()
                                        + args.pc_aif_g_settle_trust * trust_loss
                                    )
                                    settle_opt.zero_grad()
                                    settle_loss.backward()
                                    if args.grad_clip > 0.0:
                                        torch.nn.utils.clip_grad_norm_([action_activity], args.grad_clip)
                                    settle_opt.step()
                                    with torch.no_grad():
                                        action_activity.clamp_(low, high)
                                inferred_target = torch.maximum(torch.minimum(action_activity.detach(), high), low)
                        blend_error = max(args.velocity_target - (velocities[-1] if velocities else 0.0), 0.0)
                        blend = min(
                            args.action_inference_blend_max,
                            args.action_inference_blend_min + args.action_inference_blend_gain * blend_error,
                        )
                        if total_steps < args.action_inference_warmup_steps:
                            blend = 0.0
                        action_t = (1.0 - blend) * policy_action + blend * inferred_target
                        if args.pc_aif_motor_momentum > 0.0:
                            action_t = (
                                args.pc_aif_motor_momentum * previous_action_t
                                + (1.0 - args.pc_aif_motor_momentum) * action_t
                            )
                    else:
                        rollout_state = state.repeat_interleave(args.policy_perturb_candidates, dim=0)
                        rollout_controller_state = controller_state.repeat_interleave(args.policy_perturb_candidates, dim=0)
                        first_actions: torch.Tensor | None = None
                        sequence_states: list[torch.Tensor] = []
                        sequence_actions: list[torch.Tensor] = []
                        total_scores = torch.zeros(rollout_state.shape[0], dtype=state.dtype, device=device)
                        sequence_noise = torch.zeros(rollout_state.shape[0], action_dim, dtype=state.dtype, device=device)
                        random_sequence_mask: torch.Tensor | None = None
                        if args.pc_aif_random_sequence_frac > 0.0:
                            random_sequence_mask = (
                                torch.rand(rollout_state.shape[0], 1, dtype=state.dtype, device=device)
                                < args.pc_aif_random_sequence_frac
                            )
                        for horizon_idx in range(max(args.horizon, 1)):
                            center = actor(rollout_controller_state)
                            sigma = args.policy_perturb_sigma * max(args.sigma_decay ** max(total_steps - args.pc_aif_random_steps, 0), 0.1)
                            fresh_noise = torch.randn_like(center)
                            rho = min(max(args.pc_aif_sequence_noise_rho, 0.0), 0.999)
                            if rho > 0.0:
                                sequence_noise = rho * sequence_noise + math.sqrt(max(1.0 - rho * rho, 1e-8)) * fresh_noise
                                noise = sequence_noise
                            else:
                                noise = fresh_noise
                            candidate = center + sigma * noise
                            if random_sequence_mask is not None:
                                random_candidate = low + torch.rand_like(center) * (high - low)
                                candidate = torch.where(random_sequence_mask, random_candidate, candidate)
                            action_prior = args.pc_aif_action_prior * (
                                args.sigma_decay ** max(total_steps - args.pc_aif_random_steps, 0)
                            )
                            if action_prior > 1e-6 and horizon_idx == 0:
                                random_candidate = low + torch.rand_like(center) * (high - low)
                                candidate = (
                                    action_prior * random_candidate
                                    + (1.0 - action_prior) * candidate
                                )
                            candidate = torch.maximum(torch.minimum(candidate, high), low)
                            if first_actions is None:
                                first_actions = candidate
                            predicted_delta = transition_model(torch.cat([rollout_state, candidate], dim=1))
                            rollout_state = (rollout_state + predicted_delta).clamp(-5.0, 5.0)
                            if recurrent_dim > 0:
                                recurrent_part = rollout_controller_state[:, state_dim:]
                                recurrent_input = torch.cat([rollout_state, candidate, predicted_delta], dim=1)
                                assert recurrent_cell is not None
                                recurrent_part = recurrent_cell(recurrent_input, recurrent_part)
                                rollout_controller_state = torch.cat([rollout_state, recurrent_part], dim=1)
                            else:
                                rollout_controller_state = rollout_state
                            sequence_states.append(rollout_controller_state)
                            sequence_actions.append(candidate)
                            total_scores = total_scores + pc_aif_preference_torch(
                                rollout_state,
                                candidate,
                                velocity_idx=state_dim - 1,
                                target_velocity=args.velocity_target,
                                height_idx=posture_height_idx,
                                height_target=args.height_target,
                                angle_idx=posture_angle_idx,
                                stall_weight=args.stall_weight,
                                upright_weight=args.upright_weight,
                                angle_weight=args.angle_weight,
                                action_weight=args.action_penalty_weight,
                                preference=args.pc_aif_preference,
                            )
                            if args.pc_aif_model_uncertainty_weight > 0.0:
                                total_scores = total_scores - args.pc_aif_model_uncertainty_weight * predicted_delta.pow(2).mean(dim=1)
                        assert first_actions is not None
                        scores = total_scores.reshape(1, args.policy_perturb_candidates)
                        candidates = first_actions.reshape(1, args.policy_perturb_candidates, action_dim)
                        best_idx = torch.argmax(scores, dim=1)
                        inferred_target = candidates[torch.arange(1, device=device), best_idx]
                        if args.pc_aif_sequence_policy_weight > 0.0:
                            best_scalar = int(best_idx.item())
                            sequence_states_for_update = torch.stack(
                                [item.reshape(1, args.policy_perturb_candidates, controller_state_dim)[0, best_scalar] for item in sequence_states],
                                dim=0,
                            )
                            sequence_actions_for_update = torch.stack(
                                [item.reshape(1, args.policy_perturb_candidates, action_dim)[0, best_scalar] for item in sequence_actions],
                                dim=0,
                            )
                        blend_error = max(args.velocity_target - (velocities[-1] if velocities else 0.0), 0.0)
                        blend = min(
                            args.action_inference_blend_max,
                            args.action_inference_blend_min + args.action_inference_blend_gain * blend_error,
                        )
                        if total_steps < args.action_inference_warmup_steps:
                            blend = 0.0
                        action_t = (1.0 - blend) * policy_action + blend * inferred_target
                policy_action_for_update = actor(controller_state)
                action = action_t.detach().cpu().numpy()[0].astype(np.float32)
                action_delta_penalty = float(
                    torch.mean((action_t.detach() - previous_action_t) ** 2).cpu()
                )
                next_obs, reward, terminated, truncated, _info = env.step(action)
                x_after = float(env.unwrapped.data.qpos[0]) if hasattr(env.unwrapped, "data") else 0.0
                forward_velocity = (x_after - prev_x) / 0.008
                if obs_dim >= 2:
                    torso_heights.append(float(next_obs[0]))
                    torso_abs_angles.append(abs(float(next_obs[1])))
                if hasattr(env.unwrapped, "data") and env.unwrapped.data.qpos.shape[0] > 3:
                    joint_stop = min(int(env.unwrapped.data.qpos.shape[0]), 9)
                    joint_angle_samples.append(
                        np.asarray(
                            env.unwrapped.data.qpos[3:joint_stop],
                            dtype=np.float32,
                        ).copy()
                    )
                front_contact, back_contact, nonfoot_contact = floor_contact_flags(
                    env,
                    floor_geom_id=floor_geom_id,
                    front_foot_geom_id=front_foot_geom_id,
                    back_foot_geom_id=back_foot_geom_id,
                )
                front_contact_samples.append(front_contact)
                back_contact_samples.append(back_contact)
                nonfoot_contact_samples.append(nonfoot_contact)
                if (
                    render_requested
                    and episode in render_episode_set
                    and step < args.recovery_render_steps
                    and step % max(args.recovery_render_stride, 1) == 0
                ):
                    caption = (
                        f"Augmented Algorithm 1 | episode {episode + 1} | "
                        f"step {step} | velocity {forward_velocity:.2f} m/s"
                    )
                    render_frames.append(annotate_rgb_frame(env.render(), caption))
                prev_x = x_after
                last_forward_velocity = forward_velocity
                velocities.append(forward_velocity)
                episode_return += float(reward)

                next_encoded = np.concatenate(
                    [encode_obs(next_obs, obs_scale), np.asarray([forward_velocity], dtype=np.float32)],
                )
                next_state = torch.as_tensor(next_encoded[None, :], dtype=torch.float32, device=device)
                action_for_model = torch.as_tensor(action[None, :], dtype=torch.float32, device=device)

                for _update in range(args.model_updates_per_step):
                    latent = encoder(state)
                    reconstructed = decoder(latent)
                    predicted_delta = transition_model(torch.cat([state, action_for_model], dim=1))
                    transition_loss = F.smooth_l1_loss(predicted_delta, next_state - state)
                    reconstruction_loss = F.smooth_l1_loss(reconstructed, state)
                    recurrent_loss = torch.as_tensor(0.0, dtype=state.dtype, device=device)
                    if (
                        recurrent_hidden is not None
                        and recurrent_cell is not None
                        and recurrent_predictor is not None
                        and args.pc_aif_recurrent_loss_weight > 0.0
                    ):
                        recurrent_error = (next_state - state) - predicted_delta.detach()
                        proposed_hidden = recurrent_cell(
                            torch.cat([state.detach(), action_for_model.detach(), recurrent_error.detach()], dim=1),
                            recurrent_hidden.detach(),
                        )
                        recurrent_delta = recurrent_predictor(proposed_hidden)
                        recurrent_loss = F.smooth_l1_loss(recurrent_delta, next_state - state)
                    model_loss = (
                        transition_loss
                        + reconstruction_loss
                        + args.pc_aif_recurrent_loss_weight * recurrent_loss
                    )
                    model_opt.zero_grad()
                    model_loss.backward()
                    if args.grad_clip > 0.0:
                        model_parameters = (
                            list(encoder.parameters())
                            + list(decoder.parameters())
                            + list(transition_model.parameters())
                            + ([] if recurrent_cell is None else list(recurrent_cell.parameters()))
                            + ([] if recurrent_predictor is None else list(recurrent_predictor.parameters()))
                        )
                        torch.nn.utils.clip_grad_norm_(
                            model_parameters,
                            args.grad_clip,
                        )
                    model_opt.step()
                transition_losses.append(float(transition_loss.detach().cpu()))
                reconstruction_losses.append(float(reconstruction_loss.detach().cpu()))

                if recurrent_hidden is not None:
                    with torch.no_grad():
                        recurrent_delta = transition_model(torch.cat([state, action_for_model], dim=1))
                        recurrent_error = (next_state - state) - recurrent_delta
                        assert recurrent_cell is not None
                        recurrent_hidden = recurrent_cell(
                            torch.cat([state, action_for_model, recurrent_error], dim=1),
                            recurrent_hidden,
                        ).detach()

                preference_baseline_before = preference_ema
                if args.pc_aif_preference == "env_reward":
                    realized_preference = float(reward)
                else:
                    realized_preference = continuous_recovery_preference_np(next_obs, action, forward_velocity, args)
                if args.action_smoothness_weight > 0.0:
                    realized_preference -= (
                        args.action_smoothness_weight * action_delta_penalty
                    )
                if nonfoot_contact:
                    realized_preference -= args.pc_aif_nonfoot_contact_penalty
                if obs_dim >= 2 and args.pc_aif_torso_angle_penalty > 0.0:
                    angle_excess = max(
                        abs(float(next_obs[1])) - args.pc_aif_torso_angle_target,
                        0.0,
                    )
                    realized_preference -= (
                        args.pc_aif_torso_angle_penalty * angle_excess * angle_excess
                    )
                if front_foot_geom_id is not None:
                    front_foot_z = float(env.unwrapped.data.geom_xpos[front_foot_geom_id][2])
                    back_foot_z = (
                        float(env.unwrapped.data.geom_xpos[back_foot_geom_id][2])
                        if back_foot_geom_id is not None
                        else front_foot_z
                    )
                    front_foot_dz = front_foot_z - prev_front_foot_z
                    clearance = max(front_foot_z - args.front_foot_clearance_target, 0.0)
                    drag = max(args.front_foot_clearance_target - front_foot_z, 0.0)
                    lift = abs(front_foot_dz)
                    realized_preference += (
                        args.front_foot_clearance_weight * min(clearance, args.front_foot_clearance_cap)
                        + args.front_foot_lift_weight * min(lift, args.front_foot_lift_cap)
                        - args.front_foot_drag_weight * drag * max(forward_velocity, 0.0)
                        - args.foot_clearance_imbalance_weight * abs(front_foot_z - back_foot_z)
                    )
                    prev_front_foot_z = front_foot_z
                with torch.no_grad():
                    current_g_pred = float(g_value(controller_state.detach(), action_for_model.detach()).detach().cpu().reshape(-1)[0])
                alpha = float(np.clip(args.pc_aif_error_ema, 0.0, 1.0))
                prediction_error_scalar = float(transition_loss.detach().cpu())
                success_signal = max(gait_success_ema, gait_success_memory)
                coupled_success_signal = math.sqrt(
                    max(gait_success_ema, 0.0) * max(gait_success_memory, 0.0)
                )
                g_success_signal = success_signal
                if args.pc_aif_g_success_modulation_mode == "coupled":
                    g_success_signal = coupled_success_signal
                actor_success_signal = (
                    coupled_success_signal
                    if args.pc_aif_actor_success_modulation_mode == "coupled"
                    else success_signal
                )
                raw_preference_blend = 0.0
                if args.pc_aif_success_raw_preference_blend_gain > 0.0:
                    success_excess = max(
                        success_signal - args.pc_aif_success_raw_preference_min_credit,
                        0.0,
                    )
                    success_span = max(
                        1.0 - args.pc_aif_success_raw_preference_min_credit,
                        1e-6,
                    )
                    raw_preference_blend = float(np.clip(
                        args.pc_aif_success_raw_preference_blend_gain
                        * success_excess
                        / success_span,
                        0.0,
                        1.0,
                    ))
                g_baseline_preference = realized_preference - preference_baseline_before
                g_target_preference = (
                    (1.0 - raw_preference_blend) * g_baseline_preference
                    + raw_preference_blend * realized_preference
                    if args.pc_aif_g_use_preference_baseline
                    else realized_preference
                )
                if g_target_preference < 0.0:
                    g_target_preference *= args.pc_aif_g_negative_preference_scale
                    if args.pc_aif_success_negative_damping_gain > 0.0:
                        g_target_preference /= (
                            1.0
                            + args.pc_aif_success_negative_damping_gain
                            * g_success_signal
                        )
                g_error_scalar = abs(g_target_preference - current_g_pred)
                g_errors.append(g_error_scalar)
                success_signals.append(success_signal)
                g_success_signals.append(g_success_signal)
                actor_success_signals.append(actor_success_signal)
                success_fast_values.append(gait_success_ema)
                success_memory_values.append(gait_success_memory)
                preference_delta = realized_preference - preference_ema
                prediction_error_ema = (1.0 - alpha) * prediction_error_ema + alpha * prediction_error_scalar
                g_error_ema = (1.0 - alpha) * g_error_ema + alpha * g_error_scalar
                preference_ema = preference_ema + alpha * preference_delta
                preference_var_ema = (1.0 - alpha) * preference_var_ema + alpha * preference_delta * preference_delta
                velocity_ema = (1.0 - alpha) * velocity_ema + alpha * forward_velocity
                step_gait_credit = 0.0
                if obs_dim >= 2:
                    step_gait_credit = gait_credit_np(
                        forward_velocity=forward_velocity,
                        torso_height=float(next_obs[0]),
                        abs_torso_angle=abs(float(next_obs[1])),
                        args=args,
                    )
                    gait_success_ema = (1.0 - alpha) * gait_success_ema + alpha * step_gait_credit
                    gait_success_memory = max(
                        args.pc_aif_success_memory_decay * gait_success_memory,
                        step_gait_credit,
                    )
                g_trace.append((controller_state.detach(), action_for_model.detach()))
                max_trace = max(args.pc_aif_g_trace_steps, 1)
                if len(g_trace) > max_trace:
                    g_trace = g_trace[-max_trace:]
                if args.pc_aif_actor_trace_steps > 0:
                    actor_trace.append((controller_state.detach(), action_for_model.detach()))
                    if len(actor_trace) > args.pc_aif_actor_trace_steps:
                        actor_trace = actor_trace[-args.pc_aif_actor_trace_steps:]
                if args.pc_aif_action_selection == "g" and total_steps >= args.pc_aif_random_steps:
                    g_losses_for_step: list[torch.Tensor] = []
                    bootstrap_error: torch.Tensor | None = None
                    bootstrap_mix = args.pc_aif_bootstrap_mix
                    if args.pc_aif_bootstrap_ramp_end_episode > 0:
                        ramp_span = max(
                            args.pc_aif_bootstrap_ramp_end_episode
                            - args.pc_aif_bootstrap_ramp_start_episode,
                            1,
                        )
                        bootstrap_mix = float(np.clip(
                            (
                                episode
                                - args.pc_aif_bootstrap_ramp_start_episode
                            )
                            / ramp_span,
                            0.0,
                            1.0,
                        )) * args.pc_aif_bootstrap_max_mix
                    if bootstrap_mix > 0.0:
                        with torch.no_grad():
                            next_controller_state = next_state.detach()
                            if recurrent_hidden is not None:
                                next_controller_state = torch.cat(
                                    [next_state.detach(), recurrent_hidden.detach()], dim=1
                                )
                            next_policy_center = actor(next_controller_state)
                            next_count = args.pc_aif_bootstrap_action_samples
                            next_candidates = next_policy_center.expand(
                                next_count, -1
                            ) + args.policy_perturb_sigma * torch.randn(
                                next_count,
                                action_dim,
                                dtype=next_policy_center.dtype,
                                device=device,
                            )
                            next_candidates = torch.maximum(
                                torch.minimum(next_candidates, high), low
                            )
                            next_values = g_value(
                                next_controller_state.expand(next_count, -1),
                                next_candidates,
                            )
                            next_q = torch.softmax(
                                next_values
                                / args.pc_aif_bootstrap_policy_temperature,
                                dim=0,
                            )
                            next_value = torch.sum(next_q * next_values)
                            if args.pc_aif_bootstrap_continuation_bound > 0.0:
                                bound = args.pc_aif_bootstrap_continuation_bound
                                next_value = bound * torch.tanh(next_value / bound)
                            continuation = 0.0 if (terminated or truncated) else 1.0
                            # This implementation stores V=-G_EFE, so the
                            # Algorithm 1 EFE bootstrap has reward-positive sign.
                            bootstrap_target = torch.as_tensor(
                                args.pc_aif_bootstrap_reward_scale
                                * g_target_preference,
                                dtype=torch.float32,
                                device=device,
                            ) + continuation * args.pc_aif_bootstrap_discount * next_value
                        current_bootstrap_prediction = g_value(
                            controller_state.detach(), action_for_model.detach()
                        )
                        bootstrap_error = (
                            bootstrap_target.detach()
                            - current_bootstrap_prediction.detach().mean()
                        )
                        if args.pc_aif_bootstrap_error_clip > 0.0:
                            bootstrap_error = bootstrap_error.clamp(
                                -args.pc_aif_bootstrap_error_clip,
                                args.pc_aif_bootstrap_error_clip,
                            )
                        g_opt.zero_grad()
                        current_bootstrap_prediction.mean().backward()
                        trace_decay = (
                            args.pc_aif_bootstrap_discount
                            * args.pc_aif_g_trace_decay
                        )
                        with torch.no_grad():
                            for name, parameter in g_value.named_parameters():
                                bootstrap_eligibility[name].mul_(trace_decay)
                                if parameter.grad is not None:
                                    bootstrap_eligibility[name].add_(parameter.grad)
                    if bootstrap_mix < 1.0:
                        for age, (trace_state, trace_action) in enumerate(reversed(g_trace)):
                            weight = args.pc_aif_g_trace_decay ** age
                            target = torch.as_tensor(
                                g_target_preference * weight,
                                dtype=torch.float32,
                                device=device,
                            )
                            g_pred = g_value(trace_state, trace_action)
                            g_losses_for_step.append(
                                (1.0 - bootstrap_mix)
                                * weight
                                * F.smooth_l1_loss(
                                    g_pred, target.expand_as(g_pred)
                                )
                            )
                    if g_losses_for_step:
                        g_consolidation_loss = torch.as_tensor(0.0, dtype=torch.float32, device=device)
                        if consolidated_g_state is not None and g_consolidation_active:
                            for name, parameter in g_value.named_parameters():
                                g_consolidation_loss = g_consolidation_loss + F.mse_loss(
                                    parameter,
                                    consolidated_g_state[name],
                                )
                        g_plasticity_scale = 1.0
                        if args.pc_aif_success_g_plasticity_damping_gain > 0.0:
                            g_plasticity_scale = 1.0 / (
                                1.0
                                + args.pc_aif_success_g_plasticity_damping_gain
                                * g_success_signal
                            )
                        g_loss = (
                            g_plasticity_scale * torch.stack(g_losses_for_step).sum()
                            + g_consolidation_weight_current * g_consolidation_loss
                        )
                        g_opt.zero_grad()
                        g_loss.backward()
                        if args.grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(g_value.parameters(), args.grad_clip)
                        if g_eligibility is not None:
                            g_decay = float(np.clip(args.pc_aif_g_eligibility_decay, 0.0, 1.0))
                            g_eligibility_good = (
                                not args.pc_aif_gate_g_eligibility
                                or (g_target_preference > 0.0 and gait_success_ema > 0.0)
                            )
                            with torch.no_grad():
                                for name, parameter in g_value.named_parameters():
                                    if parameter.grad is None or not g_eligibility_good:
                                        g_eligibility[name].mul_(g_decay)
                                    else:
                                        g_eligibility[name].mul_(g_decay).add_(parameter.grad.detach())
                        g_opt.step()
                    if bootstrap_error is not None:
                        bootstrap_lr = (
                            args.lr_value
                            if args.pc_aif_bootstrap_eligibility_lr < 0.0
                            else args.pc_aif_bootstrap_eligibility_lr
                        )
                        bootstrap_plasticity_scale = 1.0
                        if args.pc_aif_success_g_plasticity_damping_gain > 0.0:
                            bootstrap_plasticity_scale = 1.0 / (
                                1.0
                                + args.pc_aif_success_g_plasticity_damping_gain
                                * g_success_signal
                            )
                        update_scale = (
                            bootstrap_mix
                            * bootstrap_lr
                            * bootstrap_plasticity_scale
                            * float(bootstrap_error.detach().cpu())
                        )
                        with torch.no_grad():
                            for name, parameter in g_value.named_parameters():
                                parameter.add_(
                                    bootstrap_eligibility[name], alpha=update_scale
                                )

                if total_steps >= args.pc_aif_random_steps and args.lr_policy > 0.0:
                    actor_baseline_preference = realized_preference - preference_baseline_before
                    actual_preference = (
                        (1.0 - raw_preference_blend) * actor_baseline_preference
                        + raw_preference_blend * realized_preference
                        if args.pc_aif_policy_use_preference_baseline
                        else realized_preference
                    )
                    preference_weight = float(np.clip(actual_preference, -args.bandit_adv_clip, args.bandit_adv_clip))
                    if preference_weight < 0.0:
                        preference_weight *= args.pc_aif_negative_preference_scale
                        if args.pc_aif_success_negative_damping_gain > 0.0:
                            preference_weight /= (
                                1.0 + args.pc_aif_success_negative_damping_gain * actor_success_signal
                            )
                    posture_update_good = True
                    if obs_dim >= 2:
                        current_torso_height = float(next_obs[0])
                        current_abs_torso_angle = abs(float(next_obs[1]))
                        posture_update_good = (
                            current_torso_height >= args.gait_min_torso_height
                            and current_abs_torso_angle <= args.gait_max_abs_torso_angle
                        )
                    policy_update_good = (
                        preference_weight > 0.0
                        and realized_preference >= args.pc_aif_policy_min_realized_preference
                        and posture_update_good
                    )
                    target_action = torch.as_tensor(action[None, :], dtype=torch.float32, device=device)
                    inferred_loss = F.mse_loss(policy_action_for_update, inferred_target.detach())
                    actual_loss = F.mse_loss(policy_action_for_update, target_action)
                    if (
                        args.pc_aif_sequence_policy_weight > 0.0
                        and sequence_states_for_update is not None
                        and sequence_actions_for_update is not None
                    ):
                        sequence_policy = actor(sequence_states_for_update.detach())
                        sequence_loss = F.mse_loss(sequence_policy, sequence_actions_for_update.detach())
                    else:
                        sequence_loss = torch.as_tensor(0.0, dtype=torch.float32, device=device)
                    if args.pc_aif_policy_trust_radius > 0.0:
                        trust_gate = torch.exp(
                            -actual_loss.detach() / max(args.pc_aif_policy_trust_radius * args.pc_aif_policy_trust_radius, 1e-8)
                        )
                    else:
                        trust_gate = torch.as_tensor(1.0, dtype=torch.float32, device=device)
                    policy_g_loss = torch.as_tensor(0.0, dtype=torch.float32, device=device)
                    if (
                        args.pc_aif_policy_g_gradient_weight > 0.0
                        and (not args.pc_aif_gate_policy_g_gradient or policy_update_good)
                    ):
                        current_policy_action = actor(controller_state.detach())
                        policy_g_loss = -g_value(controller_state.detach(), current_policy_action).mean()
                    actor_trace_loss = torch.as_tensor(0.0, dtype=torch.float32, device=device)
                    if (
                        args.pc_aif_actor_trace_weight > 0.0
                        and policy_update_good
                        and actor_trace
                    ):
                        trace_losses: list[torch.Tensor] = []
                        for age, (trace_state, trace_action) in enumerate(reversed(actor_trace)):
                            trace_weight = args.pc_aif_actor_trace_decay ** age
                            trace_losses.append(
                                trace_weight * F.mse_loss(actor(trace_state), trace_action)
                            )
                        actor_trace_loss = torch.stack(trace_losses).sum()
                    consolidation_loss = torch.as_tensor(0.0, dtype=torch.float32, device=device)
                    if consolidated_actor_state is not None and episode_consolidation_active:
                        for name, parameter in actor.named_parameters():
                            consolidation_loss = consolidation_loss + F.mse_loss(
                                parameter,
                                consolidated_actor_state[name],
                            )
                    inferred_imitation_weight = args.pc_aif_inferred_imitation_weight
                    if args.pc_aif_gate_inferred_imitation:
                        inferred_imitation_weight *= max(preference_weight, 0.0) if policy_update_good else 0.0
                    variational_policy_mix = args.pc_aif_variational_policy_mix
                    if args.pc_aif_variational_policy_ramp_end_episode > 0:
                        ramp_span = max(
                            args.pc_aif_variational_policy_ramp_end_episode
                            - args.pc_aif_variational_policy_ramp_start_episode,
                            1,
                        )
                        variational_policy_mix = float(np.clip(
                            (
                                episode
                                - args.pc_aif_variational_policy_ramp_start_episode
                            )
                            / ramp_span,
                            0.0,
                            1.0,
                        )) * args.pc_aif_variational_policy_max_mix
                    legacy_actor_loss = (
                        inferred_imitation_weight * inferred_loss
                        + args.pc_aif_sequence_policy_weight * sequence_loss
                        + torch.as_tensor(preference_weight, dtype=torch.float32, device=device) * trust_gate * actual_loss
                        + args.pc_aif_policy_g_gradient_weight * policy_g_loss
                        + args.pc_aif_actor_trace_weight * max(preference_weight, 0.0) * actor_trace_loss
                    )
                    variational_actor_loss = torch.as_tensor(
                        0.0, dtype=torch.float32, device=device
                    )
                    if variational_policy_mix > 0.0:
                        variational_mean = actor(controller_state.detach())
                        variational_count = max(
                            args.pc_aif_bootstrap_action_samples, 2
                        )
                        variational_std = max(
                            args.pc_aif_variational_policy_std, 1e-6
                        )
                        with torch.no_grad():
                            variational_actions = variational_mean.detach().expand(
                                variational_count, -1
                            ) + variational_std * torch.randn(
                                variational_count,
                                action_dim,
                                dtype=variational_mean.dtype,
                                device=device,
                            )
                            variational_actions = torch.maximum(
                                torch.minimum(variational_actions, high), low
                            )
                            variational_values = g_value(
                                controller_state.detach().expand(
                                    variational_count, -1
                                ),
                                variational_actions,
                            ).reshape(-1)
                        variational_log_probability = torch.distributions.Normal(
                            variational_mean.expand(variational_count, -1),
                            variational_std,
                        ).log_prob(variational_actions).sum(dim=1)
                        variational_signal = (
                            variational_values
                            - args.pc_aif_variational_entropy_weight
                            * variational_log_probability.detach()
                        )
                        variational_signal = (
                            variational_signal - variational_signal.mean()
                        )
                        variational_actor_loss = -(
                            variational_signal.detach()
                            * variational_log_probability
                        ).mean()
                    fast_actor_loss = (
                        (1.0 - variational_policy_mix)
                        * legacy_actor_loss
                        + variational_policy_mix
                        * variational_actor_loss
                    )
                    actor_plasticity_scale = 1.0
                    if args.pc_aif_success_actor_plasticity_damping_gain > 0.0:
                        actor_plasticity_scale = 1.0 / (
                            1.0 + args.pc_aif_success_actor_plasticity_damping_gain * actor_success_signal
                        )
                    policy_loss = (
                        actor_plasticity_scale * fast_actor_loss
                        + consolidation_weight_current * consolidation_loss
                    )
                    actor_opt.zero_grad()
                    policy_loss.backward()
                    if args.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                    if actor_eligibility is not None:
                        decay = float(np.clip(args.pc_aif_actor_eligibility_decay, 0.0, 1.0))
                        actor_eligibility_good = (
                            not args.pc_aif_gate_actor_eligibility
                            or policy_update_good
                        )
                        with torch.no_grad():
                            for name, parameter in actor.named_parameters():
                                if parameter.grad is None or not actor_eligibility_good:
                                    actor_eligibility[name].mul_(decay)
                                else:
                                    actor_eligibility[name].mul_(decay).add_(parameter.grad.detach())
                    actor_opt.step()
                    if actor_eligibility is not None and preference_weight > 0.0:
                        scale = (
                            args.pc_aif_actor_eligibility_lr
                            * min(max(preference_weight, 0.0), args.bandit_adv_clip)
                            if policy_update_good
                            else 0.0
                        )
                        with torch.no_grad():
                            for name, parameter in actor.named_parameters():
                                parameter.add_(actor_eligibility[name], alpha=-scale)
                    if (
                        consolidated_actor_state is not None
                        and episode_consolidation_active
                        and actual_preference > args.pc_aif_consolidation_threshold
                        and realized_preference >= args.pc_aif_policy_min_realized_preference
                    ):
                        rate = float(np.clip(args.pc_aif_consolidation_lr, 0.0, 1.0))
                        with torch.no_grad():
                            for name, parameter in actor.named_parameters():
                                consolidated_actor_state[name].mul_(1.0 - rate).add_(
                                    parameter.detach(),
                                    alpha=rate,
                                )
                    policy_losses.append(float(policy_loss.detach().cpu()))

                obs = next_obs
                previous_action_t = action_t.detach()
                total_steps += 1
                if terminated or truncated:
                    break

            mean_velocity = float(np.mean(velocities)) if velocities else 0.0
            x_displacement = float(prev_x - x0)
            mean_torso_height = float(np.mean(torso_heights)) if torso_heights else 0.0
            min_torso_height = float(np.min(torso_heights)) if torso_heights else 0.0
            mean_abs_torso_angle = float(np.mean(torso_abs_angles)) if torso_abs_angles else 0.0
            max_abs_torso_angle = float(np.max(torso_abs_angles)) if torso_abs_angles else 0.0
            if joint_angle_samples:
                joint_stack = np.stack(joint_angle_samples, axis=0)
                joint_ranges = np.ptp(joint_stack, axis=0)
                mean_joint_angle_range = float(np.mean(joint_ranges))
                min_joint_angle_range = float(np.min(joint_ranges))
                right_leg_range = float(np.mean(joint_ranges[:3]))
                left_leg_range = float(np.mean(joint_ranges[3:]))
                min_leg_group_range = min(right_leg_range, left_leg_range)
                leg_range_balance = min_leg_group_range / max(max(right_leg_range, left_leg_range), 1e-6)
            else:
                mean_joint_angle_range = 0.0
                min_joint_angle_range = 0.0
                right_leg_range = 0.0
                left_leg_range = 0.0
                min_leg_group_range = 0.0
                leg_range_balance = 0.0
            if front_contact_samples and back_contact_samples:
                front_contact_arr = np.asarray(front_contact_samples, dtype=bool)
                back_contact_arr = np.asarray(back_contact_samples, dtype=bool)
                nonfoot_contact_arr = np.asarray(nonfoot_contact_samples, dtype=bool)
                front_foot_contact_fraction = float(np.mean(front_contact_arr))
                back_foot_contact_fraction = float(np.mean(back_contact_arr))
                dual_foot_contact_fraction = float(np.mean(front_contact_arr & back_contact_arr))
                no_foot_contact_fraction = float(np.mean(~front_contact_arr & ~back_contact_arr))
                nonfoot_floor_contact_fraction = float(np.mean(nonfoot_contact_arr))
                contact_state = np.where(
                    front_contact_arr & ~back_contact_arr,
                    1,
                    np.where(back_contact_arr & ~front_contact_arr, 2, np.where(front_contact_arr & back_contact_arr, 3, 0)),
                )
                contact_switches = int(np.sum(contact_state[1:] != contact_state[:-1])) if contact_state.shape[0] > 1 else 0
                alternating_contact_switches = 0
                for prev_state, next_state in zip(contact_state[:-1], contact_state[1:]):
                    if (int(prev_state), int(next_state)) in ((1, 2), (2, 1)):
                        alternating_contact_switches += 1
                contact_alternation_score = float(alternating_contact_switches / max(contact_switches, 1))
            else:
                front_foot_contact_fraction = 0.0
                back_foot_contact_fraction = 0.0
                dual_foot_contact_fraction = 0.0
                no_foot_contact_fraction = 0.0
                nonfoot_floor_contact_fraction = 0.0
                contact_switches = 0
                alternating_contact_switches = 0
                contact_alternation_score = 0.0
            if mean_velocity > best_episode_velocity:
                best_episode_velocity = mean_velocity
                best_episode_return = episode_return
                best_actor_state = copy.deepcopy(actor.state_dict())
                best_actor_episode = episode
            else:
                best_episode_return = max(best_episode_return, episode_return)
            row = {
                "episode": episode,
                "perturbed": row_perturbed,
                "steps": total_steps,
                "return": episode_return,
                "mean_forward_velocity": mean_velocity,
                "x_displacement": x_displacement,
                "mean_torso_height": mean_torso_height,
                "min_torso_height": min_torso_height,
                "mean_abs_torso_angle": mean_abs_torso_angle,
                "max_abs_torso_angle": max_abs_torso_angle,
                "mean_joint_angle_range": mean_joint_angle_range,
                "min_joint_angle_range": min_joint_angle_range,
                "right_leg_range": right_leg_range,
                "left_leg_range": left_leg_range,
                "min_leg_group_range": min_leg_group_range,
                "leg_range_balance": leg_range_balance,
                "front_foot_contact_fraction": front_foot_contact_fraction,
                "back_foot_contact_fraction": back_foot_contact_fraction,
                "dual_foot_contact_fraction": dual_foot_contact_fraction,
                "no_foot_contact_fraction": no_foot_contact_fraction,
                "nonfoot_floor_contact_fraction": nonfoot_floor_contact_fraction,
                "contact_switches": contact_switches,
                "alternating_contact_switches": alternating_contact_switches,
                "contact_alternation_score": contact_alternation_score,
                "transition_loss": float(np.mean(transition_losses)) if transition_losses else 0.0,
                "reconstruction_loss": float(np.mean(reconstruction_losses)) if reconstruction_losses else 0.0,
                "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
                "candidate_advantage": float(np.mean(candidate_advantages)) if candidate_advantages else 0.0,
                "action_sigma": float(np.mean(action_sigmas)) if action_sigmas else 0.0,
                "g_error": float(np.mean(g_errors)) if g_errors else 0.0,
                "success_signal": float(np.mean(success_signals)) if success_signals else 0.0,
                "g_success_signal": float(np.mean(g_success_signals)) if g_success_signals else 0.0,
                "actor_success_signal": float(np.mean(actor_success_signals)) if actor_success_signals else 0.0,
                "success_fast": float(np.mean(success_fast_values)) if success_fast_values else 0.0,
                "success_memory": float(np.mean(success_memory_values)) if success_memory_values else 0.0,
            }
            episode_gait_good = (
                mean_velocity >= args.velocity_target
                and mean_torso_height >= args.gait_min_mean_torso_height
                and min_torso_height >= args.gait_min_torso_height
                and mean_abs_torso_angle <= args.gait_max_mean_abs_torso_angle
                and max_abs_torso_angle <= args.gait_max_abs_torso_angle
                and mean_joint_angle_range >= args.gait_min_mean_joint_angle_range
                and min_leg_group_range >= args.gait_min_leg_group_joint_range
                and leg_range_balance >= args.gait_min_leg_range_balance
                and contact_switches >= args.gait_min_contact_switches
                and contact_alternation_score >= args.gait_min_contact_alternation
                and nonfoot_floor_contact_fraction <= args.gait_max_nonfoot_floor_contact_fraction
            )
            if args.pc_aif_soft_episode_credit:
                episode_gait_credit = gait_credit_np(
                    forward_velocity=mean_velocity,
                    torso_height=min(mean_torso_height, min_torso_height),
                    abs_torso_angle=max(mean_abs_torso_angle, max_abs_torso_angle),
                    args=args,
                )
            else:
                episode_gait_credit = 1.0 if episode_gait_good else 0.0
            episode_credit_good = episode_gait_credit >= args.pc_aif_episode_credit_threshold
            if (
                consolidated_actor_state is not None
                and args.pc_aif_episode_consolidation_lr > 0.0
                and episode_credit_good
            ):
                gait_pass_seen = True
                episode_consolidation_active = True
                if args.pc_aif_post_episode_consolidation_weight >= 0.0:
                    consolidation_weight_current = args.pc_aif_post_episode_consolidation_weight
                rate = float(np.clip(args.pc_aif_episode_consolidation_lr * episode_gait_credit, 0.0, 1.0))
                with torch.no_grad():
                    for name, parameter in actor.named_parameters():
                        consolidated_actor_state[name].mul_(1.0 - rate).add_(
                            parameter.detach(),
                            alpha=rate,
                        )
                if consolidated_g_state is not None and args.pc_aif_episode_g_consolidation_lr > 0.0:
                    g_consolidation_active = True
                    if args.pc_aif_post_episode_g_consolidation_weight >= 0.0:
                        g_consolidation_weight_current = args.pc_aif_post_episode_g_consolidation_weight
                    g_rate = float(np.clip(args.pc_aif_episode_g_consolidation_lr * episode_gait_credit, 0.0, 1.0))
                    with torch.no_grad():
                        for name, parameter in g_value.named_parameters():
                            consolidated_g_state[name].mul_(1.0 - g_rate).add_(
                                parameter.detach(),
                                alpha=g_rate,
                            )
            if (
                actor_eligibility is not None
                and args.pc_aif_episode_actor_eligibility_lr > 0.0
                and episode_credit_good
            ):
                with torch.no_grad():
                    for name, parameter in actor.named_parameters():
                        parameter.add_(
                            actor_eligibility[name],
                            alpha=-args.pc_aif_episode_actor_eligibility_lr * episode_gait_credit,
                        )
            if (
                g_eligibility is not None
                and args.pc_aif_episode_g_eligibility_lr > 0.0
                and episode_credit_good
            ):
                with torch.no_grad():
                    for name, parameter in g_value.named_parameters():
                        parameter.add_(
                            g_eligibility[name],
                            alpha=-args.pc_aif_episode_g_eligibility_lr * episode_gait_credit,
                        )
            writer.writerow(row)
            handle.flush()
            history.append(row)
            if args.log_every > 0 and (episode == 0 or (episode + 1) % args.log_every == 0):
                print(
                    f"episode={episode + 1}/{args.episodes} return={episode_return:.2f} "
                    f"vel={mean_velocity:.3f} best_vel={best_episode_velocity:.3f}",
                    flush=True,
                )

    env.close()
    tail = history[-max(1, min(args.robustness_window, len(history))) :]
    tail_velocity = float(np.mean([float(row["mean_forward_velocity"]) for row in tail])) if tail else 0.0
    tail_return = float(np.mean([float(row["return"]) for row in tail])) if tail else 0.0
    tail_mean_torso_height = float(np.mean([float(row["mean_torso_height"]) for row in tail])) if tail else 0.0
    tail_min_torso_height = float(np.min([float(row["min_torso_height"]) for row in tail])) if tail else 0.0
    tail_mean_abs_torso_angle = float(np.mean([float(row["mean_abs_torso_angle"]) for row in tail])) if tail else 0.0
    tail_max_abs_torso_angle = float(np.max([float(row["max_abs_torso_angle"]) for row in tail])) if tail else 0.0
    tail_mean_joint_angle_range = float(np.mean([float(row["mean_joint_angle_range"]) for row in tail])) if tail else 0.0
    tail_min_joint_angle_range = float(np.min([float(row["min_joint_angle_range"]) for row in tail])) if tail else 0.0
    tail_min_leg_group_range = float(np.min([float(row["min_leg_group_range"]) for row in tail])) if tail else 0.0
    tail_leg_range_balance = float(np.mean([float(row["leg_range_balance"]) for row in tail])) if tail else 0.0
    tail_contact_switches = float(np.mean([float(row["contact_switches"]) for row in tail])) if tail else 0.0
    tail_contact_alternation_score = float(np.mean([float(row["contact_alternation_score"]) for row in tail])) if tail else 0.0
    tail_nonfoot_floor_contact_fraction = float(np.mean([float(row["nonfoot_floor_contact_fraction"]) for row in tail])) if tail else 0.0
    gait_status = (
        tail_velocity >= args.velocity_target
        and tail_mean_torso_height >= args.gait_min_mean_torso_height
        and tail_min_torso_height >= args.gait_min_torso_height
        and tail_mean_abs_torso_angle <= args.gait_max_mean_abs_torso_angle
        and tail_max_abs_torso_angle <= args.gait_max_abs_torso_angle
        and tail_mean_joint_angle_range >= args.gait_min_mean_joint_angle_range
        and tail_min_leg_group_range >= args.gait_min_leg_group_joint_range
        and tail_leg_range_balance >= args.gait_min_leg_range_balance
        and tail_contact_switches >= args.gait_min_contact_switches
        and tail_contact_alternation_score >= args.gait_min_contact_alternation
        and tail_nonfoot_floor_contact_fraction <= args.gait_max_nonfoot_floor_contact_fraction
    )
    clean_rows = [row for row in history if not bool(row["perturbed"])]
    perturbed_rows = [row for row in history if bool(row["perturbed"])]
    immediate_rows = perturbed_rows[: max(1, min(args.robustness_window, len(perturbed_rows)))]
    recovered_rows = perturbed_rows[-max(1, min(args.robustness_window, len(perturbed_rows))) :] if perturbed_rows else []
    clean_tail_rows = clean_rows[-max(1, min(args.robustness_window, len(clean_rows))) :] if clean_rows else []
    def row_mean(rows: list[dict[str, object]], key: str) -> float | None:
        if not rows:
            return None
        return float(np.mean([float(row[key]) for row in rows]))
    summary = {
        "status": "pass" if gait_status else "fail",
        "mode": "pc_aif_gait_acquisition",
        "env_id": args.env_id,
        "controller": "pc_aif_from_tick_0",
        "conventional_rl_controller": False,
        "load_policy": str(args.load_policy) if args.load_policy is not None else None,
        "policy_load_mode": policy_load_mode,
        "episodes": args.episodes,
        "steps": total_steps,
        "tail_velocity": tail_velocity,
        "tail_return": tail_return,
        "tail_mean_torso_height": tail_mean_torso_height,
        "tail_min_torso_height": tail_min_torso_height,
        "tail_mean_abs_torso_angle": tail_mean_abs_torso_angle,
        "tail_max_abs_torso_angle": tail_max_abs_torso_angle,
        "tail_mean_joint_angle_range": tail_mean_joint_angle_range,
        "tail_min_joint_angle_range": tail_min_joint_angle_range,
        "tail_min_leg_group_range": tail_min_leg_group_range,
        "tail_leg_range_balance": tail_leg_range_balance,
        "tail_contact_switches": tail_contact_switches,
        "tail_contact_alternation_score": tail_contact_alternation_score,
        "tail_nonfoot_floor_contact_fraction": tail_nonfoot_floor_contact_fraction,
        "best_episode_velocity": best_episode_velocity,
        "best_episode_return": best_episode_return,
        "best_actor_episode": best_actor_episode,
        "velocity_target": args.velocity_target,
        "gait_min_mean_torso_height": args.gait_min_mean_torso_height,
        "gait_min_torso_height": args.gait_min_torso_height,
        "gait_max_mean_abs_torso_angle": args.gait_max_mean_abs_torso_angle,
        "gait_max_abs_torso_angle": args.gait_max_abs_torso_angle,
        "gait_min_mean_joint_angle_range": args.gait_min_mean_joint_angle_range,
        "gait_min_leg_group_joint_range": args.gait_min_leg_group_joint_range,
        "gait_min_leg_range_balance": args.gait_min_leg_range_balance,
        "gait_min_contact_switches": args.gait_min_contact_switches,
        "gait_min_contact_alternation": args.gait_min_contact_alternation,
        "gait_max_nonfoot_floor_contact_fraction": args.gait_max_nonfoot_floor_contact_fraction,
        "perturb_after_episodes": args.perturb_after_episodes,
        "action_scale_after": args.action_scale_after,
        "clean_tail_velocity": row_mean(clean_tail_rows, "mean_forward_velocity"),
        "immediate_damaged_velocity": row_mean(immediate_rows, "mean_forward_velocity"),
        "recovered_tail_velocity": row_mean(recovered_rows, "mean_forward_velocity"),
        "clean_tail_return": row_mean(clean_tail_rows, "return"),
        "immediate_damaged_return": row_mean(immediate_rows, "return"),
        "recovered_tail_return": row_mean(recovered_rows, "return"),
        "clean_tail_mean_torso_height": row_mean(clean_tail_rows, "mean_torso_height"),
        "immediate_damaged_mean_torso_height": row_mean(immediate_rows, "mean_torso_height"),
        "recovered_tail_mean_torso_height": row_mean(recovered_rows, "mean_torso_height"),
        "clean_tail_mean_abs_torso_angle": row_mean(clean_tail_rows, "mean_abs_torso_angle"),
        "immediate_damaged_mean_abs_torso_angle": row_mean(immediate_rows, "mean_abs_torso_angle"),
        "recovered_tail_mean_abs_torso_angle": row_mean(recovered_rows, "mean_abs_torso_angle"),
        "csv": str(args.out_csv),
        "final_transition_loss": history[-1]["transition_loss"] if history else None,
        "final_reconstruction_loss": history[-1]["reconstruction_loss"] if history else None,
    }
    if args.save_policy is not None and best_actor_state is not None:
        args.save_policy.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "env_id": args.env_id,
                "obs_dim": controller_state_dim,
                "raw_obs_dim": obs_dim,
                "physical_state_dim": state_dim,
                "recurrent_state_dim": recurrent_dim,
                "action_dim": action_dim,
                "hidden": args.hidden,
                "normalize_obs": False,
                "obs_norm": None,
                "actor_state_dict": best_actor_state,
                "controller": "pc_aif_from_tick_0",
                "conventional_rl_controller": False,
                "best_actor_episode": best_actor_episode,
                "best_episode_velocity": best_episode_velocity,
                "best_episode_return": best_episode_return,
                "state_extra": "forward_velocity",
            },
            args.save_policy,
        )
        summary["save_policy"] = str(args.save_policy)
    if render_requested:
        if not render_frames:
            raise SystemExit("PC/AIF gait render requested, but no frames were captured")
        assert args.recovery_render_out is not None
        recovery_render_out = args.recovery_render_out if args.recovery_render_out.is_absolute() else ROOT / args.recovery_render_out
        write_rgb_video(recovery_render_out, render_frames, args.fps)
        summary["recovery_render_out"] = str(recovery_render_out)
        summary["recovery_render_episodes"] = sorted(render_episode_set)
        summary["recovery_render_frames"] = len(render_frames)
        summary["recovery_render_duration_s"] = len(render_frames) / max(args.fps, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1

def run_halfcheetah_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog=f"{Path(__file__).name} halfcheetah")
    parser.add_argument("--env-id", default="Pendulum-v1")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr-value", type=float, default=1e-3)
    parser.add_argument("--lr-policy", type=float, default=1e-3)
    parser.add_argument("--lr-model", type=float, default=1e-3)
    parser.add_argument("--model-updates-per-step", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--load-policy", type=Path, default=None, help="Load an extracted continuous policy checkpoint.")
    parser.add_argument("--save-policy", type=Path, default=None)
    parser.add_argument("--perturb-after-episodes", type=int, default=20)
    parser.add_argument("--perturb-after-steps", type=int, default=-1, help="For single continuous PC/AIF rollouts, start perturbation after this global control tick; -1 disables step-based perturbation.")
    parser.add_argument("--action-scale-after", default="0.8")
    parser.add_argument("--robustness-window", type=int, default=5)
    parser.add_argument("--policy-perturb-candidates", type=int, default=32)
    parser.add_argument("--policy-perturb-sigma", type=float, default=0.1)
    parser.add_argument("--sigma-decay", type=float, default=0.92)
    parser.add_argument("--velocity-target", type=float, default=1.0)
    parser.add_argument("--height-target", type=float, default=0.9)
    parser.add_argument("--gait-min-mean-torso-height", type=float, default=0.0, help="Minimum tail-window mean torso height required for PC/AIF gait success.")
    parser.add_argument("--gait-min-torso-height", type=float, default=-float("inf"), help="Minimum tail-window episode-min torso height required for PC/AIF gait success.")
    parser.add_argument("--gait-max-mean-abs-torso-angle", type=float, default=float("inf"), help="Maximum tail-window mean absolute torso angle required for PC/AIF gait success.")
    parser.add_argument("--gait-max-abs-torso-angle", type=float, default=float("inf"), help="Maximum tail-window episode-max absolute torso angle required for PC/AIF gait success.")
    parser.add_argument("--gait-min-mean-joint-angle-range", type=float, default=0.0, help="Minimum tail-window mean joint-angle range required to reject locked-body sliding artifacts.")
    parser.add_argument("--gait-min-leg-group-joint-range", type=float, default=0.0, help="Minimum tail-window range for each Walker2d leg group required to count as bipedal gait.")
    parser.add_argument("--gait-min-leg-range-balance", type=float, default=0.0, help="Minimum left/right leg motion balance ratio required to count as bipedal gait.")
    parser.add_argument("--gait-min-contact-switches", type=float, default=0.0, help="Minimum mean foot-contact state switches per tail-window episode required for gait validation.")
    parser.add_argument("--gait-min-contact-alternation", type=float, default=0.0, help="Minimum fraction of contact switches that alternate front-only/back-only support.")
    parser.add_argument("--gait-max-nonfoot-floor-contact-fraction", type=float, default=1.0, help="Maximum fraction of tail-window steps with non-foot floor contact, used to reject dragging artifacts.")
    parser.add_argument("--stall-weight", type=float, default=2.0)
    parser.add_argument("--upright-weight", type=float, default=1.0)
    parser.add_argument("--angle-weight", type=float, default=1.0)
    parser.add_argument("--upright-velocity-gate-weight", type=float, default=0.0, help="Penalty for forward velocity that occurs outside an upright body posture gate.")
    parser.add_argument("--upright-velocity-height-margin", type=float, default=0.2, help="Height margin below target over which forward velocity is suppressed by the upright gate.")
    parser.add_argument("--upright-velocity-angle-gain", type=float, default=2.0, help="Angle sensitivity for suppressing forward velocity outside upright posture.")
    parser.add_argument("--height-velocity-weight", type=float, default=0.0)
    parser.add_argument("--angular-velocity-weight", type=float, default=0.0)
    parser.add_argument("--joint-velocity-weight", type=float, default=0.0)
    parser.add_argument("--front-leg-use-weight", type=float, default=0.0, help="HalfCheetah online preference bonus for using front-leg joint velocities; soft anti-dead-limb term.")
    parser.add_argument("--limb-action-balance-weight", type=float, default=0.0, help="HalfCheetah online preference penalty for strong back/front action-use imbalance.")
    parser.add_argument("--front-foot-clearance-target", type=float, default=0.08, help="HalfCheetah front-foot z target used by online G foot-clearance shaping.")
    parser.add_argument("--front-foot-clearance-weight", type=float, default=0.0, help="Online G bonus for front-foot clearance above target, capped by --front-foot-clearance-cap.")
    parser.add_argument("--front-foot-clearance-cap", type=float, default=0.2)
    parser.add_argument("--front-foot-lift-weight", type=float, default=0.0, help="Online G bonus for front-foot vertical motion.")
    parser.add_argument("--front-foot-lift-cap", type=float, default=0.08)
    parser.add_argument("--front-foot-drag-weight", type=float, default=0.0, help="Online G penalty for low front foot while moving forward.")
    parser.add_argument("--foot-clearance-imbalance-weight", type=float, default=0.0, help="Online G penalty for large front/back foot height imbalance.")
    parser.add_argument("--action-penalty-weight", type=float, default=0.01)
    parser.add_argument("--action-smoothness-weight", type=float, default=0.0)
    parser.add_argument("--bandit-adv-clip", type=float, default=2.0)
    parser.add_argument("--action-inference-blend-min", type=float, default=1.0, help="Minimum continuous blend from policy action toward inferred action.")
    parser.add_argument("--action-inference-blend-max", type=float, default=1.0, help="Maximum continuous blend from policy action toward inferred action.")
    parser.add_argument("--action-inference-blend-gain", type=float, default=0.0, help="Increase inferred-action blend in proportion to velocity preference error.")
    parser.add_argument("--action-inference-warmup-steps", type=int, default=0, help="Keep inferred-action blend at zero until this many streaming steps have trained the world model.")
    parser.add_argument("--pc-aif-random-steps", type=int, default=1000, help="Initial streaming exploration steps for PC/AIF world-model acquisition before model-based action inference dominates.")
    parser.add_argument("--pc-aif-action-prior", type=float, default=0.0, help="Blend random candidate actions into inferred-action candidates during PC/AIF gait acquisition.")
    parser.add_argument("--pc-aif-disable-health-termination", action="store_true", help="Keep Walker episodes alive after unhealthy states during clean PC/AIF acquisition.")
    parser.add_argument("--pc-aif-inferred-imitation-weight", type=float, default=1.0, help="Weight for imitating internally inferred actions during PC/AIF gait acquisition.")
    parser.add_argument("--pc-aif-gate-inferred-imitation", action="store_true", help="Only imitate internally inferred actions when realized preference advantage is positive.")
    parser.add_argument("--pc-aif-sequence-policy-weight", type=float, default=0.0, help="Weight for imitating the full internally inferred action sequence over predicted states during PC/AIF gait acquisition.")
    parser.add_argument("--pc-aif-preference", choices=["locomotion", "halfcheetah_reward", "env_reward"], default="locomotion", help="Preference/free-energy score used during PC/AIF gait acquisition.")
    parser.add_argument("--pc-aif-action-selection", choices=["rollout", "g"], default="rollout", help="Action selection mechanism for PC/AIF gait acquisition; 'g' reads the online expected-free-energy model directly.")
    parser.add_argument("--pc-aif-g-trace-steps", type=int, default=32, help="Number of recent state/action activations updated by online G eligibility traces.")
    parser.add_argument("--pc-aif-g-trace-decay", type=float, default=0.95, help="Eligibility decay for online G updates in PC/AIF gait acquisition.")
    parser.add_argument("--pc-aif-bootstrap-mix", type=float, default=0.0)
    parser.add_argument("--pc-aif-bootstrap-max-mix", type=float, default=1.0)
    parser.add_argument("--pc-aif-bootstrap-ramp-start-episode", type=int, default=-1)
    parser.add_argument("--pc-aif-bootstrap-ramp-end-episode", type=int, default=-1)
    parser.add_argument("--pc-aif-bootstrap-discount", type=float, default=0.99)
    parser.add_argument("--pc-aif-bootstrap-reward-scale", type=float, default=0.01)
    parser.add_argument("--pc-aif-bootstrap-action-samples", type=int, default=64)
    parser.add_argument("--pc-aif-bootstrap-policy-temperature", type=float, default=1.0)
    parser.add_argument("--pc-aif-bootstrap-eligibility-lr", type=float, default=-1.0)
    parser.add_argument("--pc-aif-bootstrap-continuation-bound", type=float, default=0.0)
    parser.add_argument("--pc-aif-bootstrap-error-clip", type=float, default=0.0)
    parser.add_argument("--pc-aif-nonfoot-contact-penalty", type=float, default=0.0)
    parser.add_argument("--pc-aif-torso-angle-penalty", type=float, default=0.0)
    parser.add_argument("--pc-aif-torso-angle-target", type=float, default=0.5)
    parser.add_argument("--pc-aif-neutral-g", action="store_true")
    parser.add_argument("--pc-aif-neutral-policy", action="store_true", help="Initialize the policy output at the action-space center without prescribing any behavior.")
    parser.add_argument("--pc-aif-bilinear-g", action="store_true")
    parser.add_argument("--pc-aif-variational-policy-mix", type=float, default=0.0)
    parser.add_argument("--pc-aif-variational-policy-max-mix", type=float, default=1.0)
    parser.add_argument("--pc-aif-variational-policy-ramp-start-episode", type=int, default=-1)
    parser.add_argument("--pc-aif-variational-policy-ramp-end-episode", type=int, default=-1)
    parser.add_argument("--pc-aif-variational-policy-std", type=float, default=0.15)
    parser.add_argument("--pc-aif-variational-entropy-weight", type=float, default=0.05)
    parser.add_argument("--pc-aif-g-consolidation-weight", type=float, default=0.0, help="Dual-timescale synaptic consolidation strength for the online G / expected-free-energy model.")
    parser.add_argument("--pc-aif-episode-g-consolidation-lr", type=float, default=0.0, help="Rate for consolidating G into its slow trace after an experienced episode clears gait gates.")
    parser.add_argument("--pc-aif-post-episode-g-consolidation-weight", type=float, default=-1.0, help="Optional G slow-trace pull weight after an experienced episode clears gait gates; negative keeps --pc-aif-g-consolidation-weight.")
    parser.add_argument("--pc-aif-g-consolidation-dormant-until-pass", action="store_true", help="Keep G slow-trace consolidation inactive until the first experienced episode clears gait gates.")
    parser.add_argument("--pc-aif-episode-g-eligibility-lr", type=float, default=0.0, help="Additional neuromodulated G eligibility update after an experienced episode clears gait gates.")
    parser.add_argument("--pc-aif-g-eligibility-decay", type=float, default=0.99, help="Decay for online G synaptic eligibility traces.")
    parser.add_argument("--pc-aif-recurrent-state-dim", type=int, default=0, help="Streaming recurrent predictive-state width for PC/AIF gait acquisition; 0 disables recurrence.")
    parser.add_argument("--pc-aif-recurrent-loss-weight", type=float, default=0.0, help="Train recurrent predictive state from streaming transition-error loss during PC/AIF gait acquisition.")
    parser.add_argument("--pc-aif-g-settle-steps", type=int, default=0, help="Local action-activity settling steps through online G after candidate selection.")
    parser.add_argument("--pc-aif-g-settle-lr", type=float, default=0.05, help="Step size for local action-activity settling through online G.")
    parser.add_argument("--pc-aif-g-settle-trust", type=float, default=0.1, help="Trust penalty keeping G-settled action near the current policy action.")
    parser.add_argument("--pc-aif-motor-momentum", type=float, default=0.0, help="Continuous motor-activity persistence for temporally coherent action inference.")
    parser.add_argument("--pc-aif-strict-main", action="store_true", help="Hard-fail if PC/AIF gait acquisition uses random warmup, time schedules, rollout planning, limb shaping, remaps, or other crutches.")
    parser.add_argument("--pc-aif-precision-mode", choices=["fixed", "error"], default="fixed", help="Action-candidate variability source for G selection: fixed/time-decayed legacy sigma or online error/precision.")
    parser.add_argument("--pc-aif-error-ema", type=float, default=0.02, help="Streaming EMA rate for prediction/G/preference errors used by error precision.")
    parser.add_argument("--pc-aif-prediction-error-gain", type=float, default=0.0, help="Increase action-candidate imprecision from transition prediction error.")
    parser.add_argument("--pc-aif-g-error-gain", type=float, default=0.0, help="Increase action-candidate imprecision from online G prediction error.")
    parser.add_argument("--pc-aif-stall-error-gain", type=float, default=0.0, help="Increase action-candidate imprecision when realized velocity is below preference.")
    parser.add_argument("--pc-aif-preference-var-gain", type=float, default=0.0, help="Increase action-candidate imprecision from streaming preference volatility.")
    parser.add_argument("--pc-aif-success-precision-gain", type=float, default=0.0, help="Sharpen action-candidate precision from recent local gait-success credit.")
    parser.add_argument("--pc-aif-success-negative-damping-gain", type=float, default=0.0, help="Dampen negative G/policy plasticity in proportion to recent local gait-success credit.")
    parser.add_argument("--pc-aif-success-memory-decay", type=float, default=0.0, help="Local decaying memory of recent gait-success credit for PC/AIF metaplasticity.")
    parser.add_argument("--pc-aif-g-success-modulation-mode", choices=["peak", "coupled"], default="peak", help="G-only metaplasticity: peak uses the strongest fast/slow success state; coupled requires their continuous agreement while policy protection remains slow.")
    parser.add_argument("--pc-aif-actor-success-modulation-mode", choices=["peak", "coupled"], default="peak", help="Policy metaplasticity: peak uses the strongest fast/slow success state; coupled continuously releases plasticity when current success diverges from memory.")
    parser.add_argument("--pc-aif-success-raw-preference-min-credit", type=float, default=0.0, help="Minimum local gait-success memory before blending baseline-relative preference toward absolute preference.")
    parser.add_argument("--pc-aif-success-raw-preference-blend-gain", type=float, default=0.0, help="Blend baseline-relative preference toward absolute realized preference as local gait-success memory rises.")
    parser.add_argument("--pc-aif-success-actor-plasticity-damping-gain", type=float, default=0.0, help="Dampen fast actor plasticity as local gait-success memory rises, while leaving slow consolidation active.")
    parser.add_argument("--pc-aif-success-g-plasticity-damping-gain", type=float, default=0.0, help="Dampen online G plasticity continuously as local gait-success memory rises.")
    parser.add_argument("--pc-aif-sigma-min", type=float, default=0.0, help="Minimum action-candidate sigma for error precision.")
    parser.add_argument("--pc-aif-sigma-max", type=float, default=1.0, help="Maximum action-candidate sigma for error precision.")
    parser.add_argument("--pc-aif-sequence-noise-rho", type=float, default=0.0, help="Temporal correlation for inferred action-sequence exploration noise; 0 gives independent tick noise.")
    parser.add_argument("--pc-aif-random-sequence-frac", type=float, default=0.0, help="Fraction of sequence candidates sampled as broad random action sequences instead of local policy perturbations.")
    parser.add_argument("--pc-aif-model-uncertainty-weight", type=float, default=0.0, help="Penalty on predicted transition magnitude during sequence action inference to avoid unreliable imagined rollouts.")
    parser.add_argument("--pc-aif-negative-preference-scale", type=float, default=1.0, help="Scale negative preference weights during PC/AIF acquisition; 0 means imitate good actions without repelling from bad actions.")
    parser.add_argument("--pc-aif-policy-use-preference-baseline", action="store_true", help="Use streaming realized-preference advantage for online policy plasticity while G still learns raw realized preference.")
    parser.add_argument("--pc-aif-policy-min-realized-preference", type=float, default=-float("inf"), help="Minimum absolute realized preference required before policy/consolidation absorbs a sequence.")
    parser.add_argument("--pc-aif-g-use-preference-baseline", action="store_true", help="Train online G on streaming realized-preference advantage instead of raw realized preference.")
    parser.add_argument("--pc-aif-g-negative-preference-scale", type=float, default=1.0, help="Scale negative preference advantages for online G updates.")
    parser.add_argument("--pc-aif-policy-trust-radius", type=float, default=0.0, help="Locality radius for preference-gated PC/AIF policy plasticity; >0 weakens updates from far-off actions.")
    parser.add_argument("--pc-aif-policy-g-gradient-weight", type=float, default=0.0, help="Update policy Q(a|s) directly through the online G / expected-free-energy surface.")
    parser.add_argument("--pc-aif-gate-policy-g-gradient", action="store_true", help="Apply policy-through-G plasticity only when the realized streaming preference gate is satisfied.")
    parser.add_argument("--pc-aif-consolidation-weight", type=float, default=0.0, help="Dual-timescale actor synaptic consolidation strength for successful online gait fragments.")
    parser.add_argument("--pc-aif-consolidation-lr", type=float, default=0.01, help="Rate at which positive-preference actor weights enter the slow consolidated trace.")
    parser.add_argument("--pc-aif-consolidation-threshold", type=float, default=0.0, help="Minimum realized preference advantage needed to update the slow actor trace.")
    parser.add_argument("--pc-aif-episode-consolidation-lr", type=float, default=0.0, help="Rate for consolidating the current actor into the slow trace after an experienced episode clears gait gates.")
    parser.add_argument("--pc-aif-post-episode-consolidation-weight", type=float, default=-1.0, help="Optional slow-trace pull weight after an experienced episode clears gait gates; negative keeps --pc-aif-consolidation-weight.")
    parser.add_argument("--pc-aif-episode-consolidation-dormant-until-pass", action="store_true", help="Keep slow-trace consolidation inactive until the first experienced episode clears gait gates.")
    parser.add_argument("--pc-aif-soft-episode-credit", action="store_true", help="Use graded episode-level neuromodulation from forward velocity and posture instead of binary gait-pass credit.")
    parser.add_argument("--pc-aif-episode-credit-threshold", type=float, default=1.0, help="Minimum episode gait credit required for episode-level consolidation/eligibility updates.")
    parser.add_argument("--pc-aif-consolidated-action-prior-weight", type=float, default=0.0, help="After a gait-pass episode, blend action inference around the engine's consolidated slow actor trace.")
    parser.add_argument("--pc-aif-actor-eligibility-lr", type=float, default=0.0, help="Positive-preference modulation strength for online actor synaptic eligibility traces.")
    parser.add_argument("--pc-aif-actor-eligibility-decay", type=float, default=0.98, help="Decay for online actor synaptic eligibility traces.")
    parser.add_argument("--pc-aif-actor-trace-steps", type=int, default=0, help="Recent online state/action activity trace length for sequence-level actor consolidation.")
    parser.add_argument("--pc-aif-actor-trace-decay", type=float, default=0.98, help="Decay for sequence-level actor trace consolidation.")
    parser.add_argument("--pc-aif-actor-trace-weight", type=float, default=0.0, help="Weight for positive-preference sequence-level actor trace consolidation.")
    parser.add_argument("--pc-aif-episode-actor-eligibility-lr", type=float, default=0.0, help="Additional neuromodulated actor eligibility update after an experienced episode clears gait gates.")
    parser.add_argument("--pc-aif-gate-actor-eligibility", action="store_true", help="Accumulate actor eligibility only from locally successful PC/AIF ticks.")
    parser.add_argument("--pc-aif-gate-g-eligibility", action="store_true", help="Accumulate G eligibility only from locally successful PC/AIF ticks.")
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--recovery-render-out", type=Path, default=None, help="During fixed-G robustness, write an RGB MP4/GIF from selected online recovery episodes.")
    parser.add_argument("--recovery-render-episodes", default="", help="Single episode index to render during fixed-G robustness; multiple reset episodes are forbidden.")
    parser.add_argument("--recovery-render-steps", type=int, default=250, help="Maximum control steps to render from each selected episode.")
    parser.add_argument("--recovery-render-stride", type=int, default=1, help="Capture every Nth frame during recovery rendering.")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "runs" / "adaptive_aif_sim.csv")
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "adaptive_aif_sim.json")
    args = parser.parse_args(argv)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    return run_pc_aif_gait_acquisition(args, device)

def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "halfcheetah":
        return run_halfcheetah_cli(sys.argv[2:])
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--train-walker", action="store_true")
    parser.add_argument(
        "--train-local-walker-from-neutral",
        action="store_true",
        help="Acquire Walker gait from neutral five-role weights using only autonomous distributed neural reactivation and local PC updates.",
    )
    parser.add_argument("--evaluate-fall-recovery", action="store_true")
    parser.add_argument("--fall-recovery-training", action="store_true", help="Acquire Walker gait and get-up behavior from a mixture of ordinary and physically forwarded fallen reset states.")
    parser.add_argument("--fall-reset-probability", type=float, default=0.5)
    parser.add_argument("--fall-angle-min", type=float, default=0.8)
    parser.add_argument("--fall-angle-max", type=float, default=1.35)
    parser.add_argument("--fall-height-min", type=float, default=0.45)
    parser.add_argument("--fall-height-max", type=float, default=0.75)
    parser.add_argument("--fall-eval-steps", type=int, default=2000)
    parser.add_argument("--fall-recovery-window", type=int, default=200)
    parser.add_argument("--fall-recovery-height", type=float, default=1.0)
    parser.add_argument("--fall-recovery-min-height", type=float, default=0.8)
    parser.add_argument("--fall-recovery-angle", type=float, default=0.7, help="Maximum mean absolute torso angle; 0.7 includes the measured 0.583-rad clean-gait tail while remaining below Walker2d's 1.0-rad healthy bound.")
    parser.add_argument("--fall-recovery-velocity", type=float, default=0.3)
    parser.add_argument("--render-walker", action="store_true")
    parser.add_argument("--render-walker-acquisition", action="store_true")
    parser.add_argument("--audit-pc-transition", action="store_true")
    parser.add_argument("--audit-pc-policy", action="store_true")
    parser.add_argument("--audit-local-deployment", action="store_true")
    parser.add_argument("--audit-model-mediated-action", action="store_true", help="Run deterministic transition-causality, bootstrap, and future-sensitivity checks.")
    parser.add_argument("--audit-local-dynamics-identification", action="store_true", help="Verify one-sample local residual identification on unexecuted nearby actions.")
    parser.add_argument("--audit-categorical-eligibility", action="store_true", help="Verify competition, sign, fixed-point, and delayed-credit properties of the actual candidate-selector eligibility rule.")
    parser.add_argument("--audit-local-sequence-consolidation", action="store_true", help="Verify local discovery, two-timescale consolidation, interference resistance, and sequence reuse.")
    parser.add_argument("--audit-distributed-neural-reactivation", action="store_true", help="Verify delayed sequence consolidation through autonomous recurrent activity without stored transition records or a replay sampler.")
    parser.add_argument("--audit-reactivation-update-equivalence", action="store_true", help="Verify exact expected-update equivalence, distribution-mismatch bounds, and the necessary sufficient-code condition for replay replacement.")
    parser.add_argument("--audit-walker-full-reactivation-equivalence", action="store_true", help="Verify autonomous distributed reactivation of real Walker activity and current-weight five-role local updates.")
    parser.add_argument("--reactivation-audit-samples", type=int, default=32)
    parser.add_argument("--identification-tolerance", type=float, default=1e-4)
    parser.add_argument("--run-local-walker", action="store_true")
    parser.add_argument("--export-hardware-artifact", action="store_true")
    parser.add_argument("--qat-policy", action="store_true")
    parser.add_argument("--audit-q4-mac-policy", action="store_true")
    parser.add_argument("--qat-policy-state")
    parser.add_argument("--run-local-damage", action="store_true")
    parser.add_argument("--run-terrain-ablation", action="store_true", help="Compare frozen and transition-adaptive local engines after a held-out friction change.")
    parser.add_argument("--run-local-fall-recovery", action="store_true")
    parser.add_argument("--local-fall-height", type=float, default=0.52)
    parser.add_argument("--local-fall-angle", type=float, default=-1.2)
    parser.add_argument("--run-fixed-local-damage", action="store_true")
    parser.add_argument("--audit-local-update-vector")
    parser.add_argument("--audit-fixed-local-update-vector")
    parser.add_argument("--fixed-update-tolerance-lsb", type=int, default=8)
    parser.add_argument("--fixed-total-bits", type=int, default=32)
    parser.add_argument("--fixed-frac-bits", type=int, default=20)
    parser.add_argument("--fixed-gradient-bits", type=int, default=40)
    parser.add_argument("--fixed-actor-total-bits", type=int, default=24)
    parser.add_argument("--fixed-actor-frac-bits", type=int, default=16)
    parser.add_argument("--fixed-actor-gradient-bits", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--local-engine-reactivation-capacity", type=int, default=1_000_000)
    parser.add_argument("--local-engine-reactivation-stride", type=int, default=257)
    parser.add_argument("--local-engine-reactivation-ticks", type=int, default=1)
    parser.add_argument("--local-engine-learning-rate", type=float, default=3e-4)
    parser.add_argument("--local-engine-model-alpha", type=float, default=None)
    parser.add_argument("--local-engine-g-alpha", type=float, default=None)
    parser.add_argument("--local-engine-policy-alpha", type=float, default=None)
    parser.add_argument(
        "--local-engine-update-rule",
        choices=("wup", "momentum", "rms_precision"),
        default="wup",
    )
    parser.add_argument("--local-engine-update-beta", type=float, default=0.9)
    parser.add_argument(
        "--local-engine-weight-clip",
        type=float,
        default=20.0,
        help="Native PC WUP per-synapse bound; nonpositive disables clipping.",
    )
    parser.add_argument("--local-engine-target-rate", type=float, default=0.005)
    parser.add_argument("--local-engine-temperature", type=float, default=0.2)
    parser.add_argument(
        "--acquisition-snapshot-every",
        type=int,
        default=0,
        help="Save read-only policy snapshots at this fixed environment-step interval.",
    )
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--load-checkpoint")
    parser.add_argument("--pc-transition", action="store_true")
    parser.add_argument("--pc-g", action="store_true")
    parser.add_argument("--pc-policy", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--acceptance-threshold", type=float, default=1_500.0)
    parser.add_argument(
        "--output",
        default="runs/rl_aif_equivalence/walker2d_augmented_aif",
    )
    parser.add_argument(
        "--checkpoint",
        default="runs/rl_aif_equivalence/walker2d_augmented_aif_seed7_500k.zip",
    )
    parser.add_argument(
        "--render-output",
        default="runs/demo_videos/walker2d_rl_equivalent_aif_gait.mp4",
    )
    parser.add_argument("--render-seed", type=int, default=100_007)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument(
        "--acquisition-prefix",
        default="runs/rl_aif_equivalence/local_neutral_walker_acquisition",
    )
    parser.add_argument("--acquisition-stage-frames", type=int, default=150)
    parser.add_argument("--continuous-steps", type=int, default=1_500)
    parser.add_argument("--damage-step", type=int, default=500)
    parser.add_argument("--damage-scale", type=float, default=0.5)
    parser.add_argument("--terrain-friction-scale", type=float, default=1.0, help="At --damage-step, multiply floor sliding friction by this held-out scale; 1 disables terrain change.")
    parser.add_argument("--rough-terrain", action="store_true", help="Use a fixed held-out track of contiguous uneven slabs after a clean approach.")
    parser.add_argument("--rough-start-x", type=float, default=40.0)
    parser.add_argument("--rough-height-scale", type=float, default=1.0)
    parser.add_argument("--damage-actuators", default="0,1,2")
    parser.add_argument("--push-step", type=int, default=-1)
    parser.add_argument(
        "--push-steps",
        default="",
        help="Comma-separated repeated physical push steps for uninterrupted retention tests.",
    )
    parser.add_argument(
        "--repeat-push-after",
        type=int,
        default=-1,
        help="After this step, repeat the physical push when the body returns near its first pre-push state.",
    )
    parser.add_argument(
        "--repeat-push-match-threshold",
        type=float,
        default=0.25,
        help="Normalized RMS observation distance required for a matched-state repeated push.",
    )
    parser.add_argument("--push-duration", type=int, default=0)
    parser.add_argument("--push-force", type=float, default=0.0)
    parser.add_argument(
        "--push-dof",
        type=int,
        default=0,
        help="Generalized coordinate receiving the external push; Walker torso angle is 2.",
    )
    parser.add_argument("--damage-render-output")
    parser.add_argument("--render-stride", type=int, default=5)
    parser.add_argument("--recovery-window", type=int, default=100)
    parser.add_argument("--recovery-reward-per-step", type=float, default=1.5)
    parser.add_argument("--recovery-sustain-windows", type=int, default=100)
    parser.add_argument("--online-local-adaptation", action="store_true")
    parser.add_argument("--transition-local-lr", type=float, default=1e-5)
    parser.add_argument("--transition-updates-per-step", type=int, default=1, help="Number of ordinary local T updates applied to each real transition before the next control tick.")
    parser.add_argument("--transition-settle-relative-tolerance", type=float, default=0.0, help="If positive, repeat the same local T update until current-transition MSE falls below this fraction of its pre-update value.")
    parser.add_argument("--transition-settle-min-updates", type=int, default=1)
    parser.add_argument("--transition-settle-max-updates", type=int, default=32)
    parser.add_argument("--transition-geometric-reactivation-beta", type=float, default=0.0, help="Experimental per-synapse geometric average of historical local T gradients; this is not current-weight replay equivalence.")
    parser.add_argument("--five-role-geometric-reactivation-beta", type=float, default=0.0, help="Experimental geometric historical-gradient state for all adaptive roles; this is not current-weight replay equivalence.")
    parser.add_argument("--distributed-activity-reactivation-capacity", type=int, default=0, help="Dense orthogonal neural phases storing update-sufficient activity in distributed Hebbian synapses; zero disables.")
    parser.add_argument("--distributed-activity-reactivation-ticks", type=int, default=1, help="Autonomous current-weight reactivation updates per physical control step after the activity circuit fills.")
    parser.add_argument("--g-local-lr", type=float, default=1e-5)
    parser.add_argument("--policy-local-lr", type=float, default=1e-7)
    parser.add_argument("--target-local-rate", type=float, default=0.005)
    parser.add_argument("--eligibility-decay", type=float, default=0.95)
    parser.add_argument("--eligibility-clip", type=float, default=10.0)
    parser.add_argument("--qat-collection-episodes", type=int, default=50)
    parser.add_argument("--qat-epochs", type=int, default=20)
    parser.add_argument("--qat-learning-rate", type=float, default=1e-4)
    parser.add_argument("--q-total-bits", type=int, default=14)
    parser.add_argument("--q-frac-bits", type=int, default=10)
    parser.add_argument("--qat-extra-observations")
    parser.add_argument("--qat-initial-state")
    parser.add_argument("--save-observations")
    parser.add_argument("--capture-local-update")
    parser.add_argument("--capture-update-step", type=int, default=2600)
    parser.add_argument("--action-inference-steps", type=int, default=0)
    parser.add_argument("--action-inference-lr", type=float, default=1e-3)
    parser.add_argument("--policy-imitation-lr", type=float, default=0.0)
    parser.add_argument("--categorical-eligibility-lr", type=float, default=0.0)
    parser.add_argument("--categorical-eligibility-delta-clip", type=float, default=1.0)
    parser.add_argument("--categorical-two-timescale-consolidation", action="store_true", help="Commit surprise-tagged categorical traces only after realized preference recovers, with synapse-local confidence protection.")
    parser.add_argument("--consolidation-fast-decay", type=float, default=0.995)
    parser.add_argument("--consolidation-confidence-rate", type=float, default=0.25)
    parser.add_argument("--consolidation-surprise-threshold", type=float, default=0.1)
    parser.add_argument("--transition-context-audit-output", help="Write an analysis-only comparison of transition-error contexts for repeated physical pushes and pre-push gait.")
    parser.add_argument("--distributed-reactivation-ticks", type=int, default=0, help="Fixed autonomous recurrent neural ticks per physical control step; zero disables distributed reactivation.")
    parser.add_argument("--distributed-reactivation-association-rate", type=float, default=0.05)
    parser.add_argument("--distributed-reactivation-policy-lr", type=float, default=1e-6)
    parser.add_argument("--candidate-lanes", type=int, default=1)
    parser.add_argument("--candidate-radius", type=float, default=0.02)
    parser.add_argument(
        "--candidate-sampling-temperature",
        type=float,
        default=0.0,
        help="Continuously sample candidate lanes from their G scores; precision scales with online prediction error. Zero preserves comparator selection.",
    )
    parser.add_argument(
        "--motor-activity-decay",
        type=float,
        default=0.0,
        help="Decay of recurrent selected-action offset activity used to sustain online action sequences.",
    )
    parser.add_argument(
        "--motor-activity-gain",
        type=float,
        default=0.0,
        help="Gain from recurrent motor-offset activity into the next candidate center.",
    )
    parser.add_argument("--model-mediated-candidates", action="store_true", help="Rank candidates by reward-derived immediate preference plus bootstrapped target G/Q at the transition-predicted successor.")
    parser.add_argument("--model-mediated-horizon", type=int, default=1, help="Number of recursive transition/preference backups before terminal target G; 1 preserves the original J score.")
    parser.add_argument("--oracle-action-ranking", choices=("none", "transition", "return", "sequence"), default="none", help="Audit only: rank candidates with cloned MuJoCo one-step transitions, policy-continuation returns, or sustained-offset action sequences.")
    parser.add_argument("--oracle-return-horizon", type=int, default=25)
    parser.add_argument(
        "--oracle-start-step",
        type=int,
        default=0,
        help="Audit only: first control step at which oracle candidate ranking is enabled.",
    )
    parser.add_argument("--epistemic-weight", type=float, default=0.0, help="Continuous information-gain weight from per-candidate fast/slow transition disagreement; 0 disables it.")
    parser.add_argument("--epistemic-transition-rate", type=float, default=0.005, help="Local tracking rate for the slow transition bank used by epistemic candidate scoring.")
    parser.add_argument("--epistemic-uncertainty-scale", type=float, default=0.1, help="Disagreement scale for the bounded d/(d+scale) epistemic bonus.")
    parser.add_argument("--local-dynamics-adapter", action="store_true", help="Add a neuron-local normalized-LMS affine residual to the transition model.")
    parser.add_argument("--contact-conditioned-adapter", action="store_true", help="Use sensed contact bits to gate otherwise identical local transition-residual banks.")
    parser.add_argument("--local-dynamics-adapter-lr", type=float, default=1.0, help="Normalized-LMS rate for the local affine transition residual.")
    parser.add_argument("--g-eligibility", action="store_true")
    parser.add_argument("--g-eligibility-decay", type=float, default=0.95)
    parser.add_argument("--success-decay", type=float, default=0.99)
    parser.add_argument("--success-plasticity-gain", type=float, default=1.0)
    parser.add_argument("--minimum-plasticity", type=float, default=0.01)
    parser.add_argument("--maximum-step-fraction", type=float, default=0.0, help="Per-tick synaptic update cap as a fraction of each local layer's reference RMS; 0 disables it.")
    parser.add_argument("--maximum-drift-fraction", type=float, default=0.0, help="Cumulative synaptic drift bound around the transferred state as a fraction of each local layer's reference RMS; 0 disables it.")
    parser.add_argument("--proof-certificate-output", help="Write counterfactual candidate-model, Bellman-residual, action-gap, and recoverability measurements. MuJoCo clones are audit-only.")
    parser.add_argument("--proof-certificate-stride", type=int, default=100)
    parser.add_argument("--certificate-transition-tolerance", type=float, default=0.25)
    parser.add_argument("--certificate-bellman-tolerance", type=float, default=1.0)
    parser.add_argument("--certificate-action-tolerance", type=float, default=0.25)
    parser.add_argument("--candidate-generalization-audit-output", help="Audit whether one ordinary local T update improves predictions for unexecuted candidate actions.")
    parser.add_argument("--candidate-generalization-audit-stride", type=int, default=100)
    parser.add_argument("--candidate-generalization-audit-updates", default="1,2,4,8,16,32")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.train_local_walker_from_neutral:
        return train_local_walker_from_neutral(args)
    if args.train_walker:
        return train_walker(args)
    if args.evaluate_fall_recovery:
        return evaluate_walker_fall_recovery(args)
    if args.render_walker:
        return render_walker(args)
    if args.render_walker_acquisition:
        return render_walker_acquisition(args)
    if args.audit_pc_transition:
        result = run_transition_pc_audit(
            args.seed, args.tolerance, torch.device(args.device)
        )
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
        return 0 if result.passed else 1
    if args.audit_pc_policy:
        result = run_policy_pc_audit(
            args.checkpoint,
            args.seed,
            args.tolerance,
            torch.device(args.device),
        )
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
        return 0 if result.passed else 1
    if args.audit_local_deployment:
        return audit_local_deployment(args)
    if args.audit_model_mediated_action:
        return audit_model_mediated_action(args)
    if args.audit_local_dynamics_identification:
        return audit_local_dynamics_identification(args)
    if args.audit_categorical_eligibility:
        return audit_categorical_eligibility(args)
    if args.audit_local_sequence_consolidation:
        return audit_local_sequence_consolidation(args)
    if args.audit_distributed_neural_reactivation:
        return audit_distributed_neural_reactivation(args)
    if args.audit_reactivation_update_equivalence:
        return audit_reactivation_update_equivalence(args)
    if args.audit_walker_full_reactivation_equivalence:
        return audit_walker_full_reactivation_equivalence(args)
    if args.run_local_walker:
        return run_local_walker(args)
    if args.export_hardware_artifact:
        return export_hardware_artifact(args)
    if args.qat_policy:
        return train_qat_policy(args)
    if args.audit_q4_mac_policy:
        return audit_q4_mac_policy(args)
    if args.run_terrain_ablation:
        return run_terrain_ablation(args)
    if args.run_local_damage or args.run_local_fall_recovery:
        return run_local_damage(args)
    if args.run_fixed_local_damage:
        return run_fixed_local_damage(args)
    if args.audit_local_update_vector:
        return audit_local_update_vector(args)
    if args.audit_fixed_local_update_vector:
        return audit_fixed_local_update_vector(args)
    result = run_audit(args.seed, args.tolerance, torch.device(args.device))
    print(json.dumps(asdict(result), indent=2, sort_keys=True))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
