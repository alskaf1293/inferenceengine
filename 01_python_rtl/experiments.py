#!/usr/bin/env python3
"""Artifact execution and predictive-model adaptation experiments.

This module owns artifact I/O, environment boundaries, continuous
deployment, perturbations, rendering, and evidence output. Its local update
mode adapts encoder/decoder/transition only; the authoritative all-role Walker
adaptation experiment lives in rl_aif_equivalence.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RealGymSpec:
    name: str
    env_id: str
    state_size: int
    action_size: int
    discrete: bool
    obs_scale: tuple[float, ...]


def _spec(
    name: str,
    env_id: str,
    state_size: int,
    action_size: int,
    *,
    discrete: bool = False,
    obs_scale: tuple[float, ...] | None = None,
) -> RealGymSpec:
    return RealGymSpec(
        name=name,
        env_id=env_id,
        state_size=state_size,
        action_size=action_size,
        discrete=discrete,
        obs_scale=obs_scale or (1.0,) * state_size,
    )


REAL_GYM_TASKS: dict[str, RealGymSpec] = {
    "cartpole": _spec(
        "cartpole_gym", "CartPole-v1", 4, 2, discrete=True,
        obs_scale=(2.4, 3.0, 0.20943951, 3.5),
    ),
    "pendulum": _spec("pendulum_gym", "Pendulum-v1", 16, 1),
    "pendulum_gym": _spec("pendulum_gym", "Pendulum-v1", 16, 1),
    "reacher": _spec(
        "reacher_gym", "Reacher-v5", 10, 2,
        obs_scale=(1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0, 1.0, 1.0),
    ),
    "walker2d": _spec(
        "walker2d_gym", "Walker2d-v5", 17, 6,
        obs_scale=(2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0),
    ),
    "halfcheetah": _spec(
        "halfcheetah_gym", "HalfCheetah-v5", 17, 6,
        obs_scale=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0),
    ),
    "humanoid": _spec(
        "humanoid_gym", "Humanoid-v5", 348, 17, obs_scale=(10.0,) * 348,
    ),
}


def _pendulum_features(observation: np.ndarray) -> np.ndarray:
    cosine = float(observation[0])
    sine = float(observation[1])
    velocity = float(observation[2]) / 8.0
    return np.asarray(
        [
            cosine, sine, velocity, 1.0,
            cosine * velocity, sine * velocity,
            cosine * cosine, sine * sine, velocity * velocity, cosine * sine,
            cosine * cosine * velocity, sine * sine * velocity,
            cosine * velocity * velocity, sine * velocity * velocity,
            cosine * cosine * cosine, sine * sine * sine,
        ],
        dtype=np.float64,
    )


def real_gym_state_from_obs(observation: np.ndarray, spec: RealGymSpec) -> np.ndarray:
    raw = np.asarray(observation, dtype=np.float64)
    if spec.name == "pendulum_gym":
        return _pendulum_features(raw)
    if raw.shape != (spec.state_size,):
        raise ValueError(
            f"{spec.name} observation has shape {raw.shape}, expected ({spec.state_size},)"
        )
    return np.clip(raw / np.asarray(spec.obs_scale, dtype=np.float64), -1.0, 1.0)


def real_gym_action_for_env(action: np.ndarray, spec: RealGymSpec) -> object:
    normalized = np.asarray(action, dtype=np.float64)
    if spec.discrete:
        return int(np.argmax(normalized))
    scaled = np.clip(normalized, -1.0, 1.0)
    if spec.env_id == "Pendulum-v1":
        scaled = scaled * 2.0
    return np.asarray(scaled, dtype=np.float32)



def encode_obs(obs: np.ndarray, obs_scale: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(obs, dtype=np.float64) / obs_scale, -1.0, 1.0).astype(np.float32)


def obs_scale_for(space: gym.Space) -> np.ndarray:
    if isinstance(space, gym.spaces.Box):
        high = np.asarray(space.high, dtype=np.float64)
        low = np.asarray(space.low, dtype=np.float64)
        scale = np.maximum(np.abs(high), np.abs(low))
        scale[~np.isfinite(scale)] = 1.0
        return np.maximum(scale, 1.0)
    return np.ones(int(np.prod(space.shape)), dtype=np.float64)


def centered_window(length: int, center_num: int, center_den: int, count: int) -> range:
    if length <= 0 or count <= 0:
        return range(0, 0)
    if count >= length:
        return range(0, length)
    center = int(round(center_num / max(center_den, 1)))
    start = max(0, min(center - count // 2, length - count))
    return range(start, start + count)


def artifact_mask(lower_width: int, upper_width: int, degree: int) -> np.ndarray:
    mask = np.zeros((lower_width, upper_width), dtype=np.float64)
    for lower_idx in range(lower_width):
        for upper_idx in centered_window(
            upper_width,
            lower_idx * max(upper_width - 1, 0),
            max(lower_width - 1, 1),
            degree,
        ):
            mask[lower_idx, upper_idx] = 1.0
    for upper_idx in range(upper_width):
        for lower_idx in centered_window(
            lower_width,
            upper_idx * max(lower_width - 1, 0),
            max(upper_width - 1, 1),
            degree,
        ):
            mask[lower_idx, upper_idx] = 1.0
    return mask


def default_real_gym_artifact(task: str) -> Path:
    task = task if task.endswith("_gym") else f"{task}_gym"
    return ROOT / "runs" / f"{task}_online_ops" / f"{task}_online_ops.npz"


class ArtifactRole:
    def __init__(self, weights: list[np.ndarray], biases: list[np.ndarray], masks: list[np.ndarray], act_kinds: list[int]) -> None:
        self.weights = weights
        self.biases = biases
        self.masks = masks
        self.act_kinds = act_kinds
        self.pc_state = [np.zeros(weights[0].shape[0], dtype=np.float64)] + [np.zeros(weight.shape[1], dtype=np.float64) for weight in weights]

    def predict(self, x: np.ndarray) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64)
        for idx, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            y = y @ weight + bias
            if idx < len(self.weights) - 1:
                y = np.maximum(y, 0.0)
        return y

    @staticmethod
    def _activation(x: np.ndarray, kind: int) -> tuple[np.ndarray, np.ndarray]:
        if kind == 0:
            return x, np.ones_like(x)
        if kind == 1:
            return np.maximum(x, 0.0), (x > 0.0).astype(np.float64)
        if kind == 2:
            value = np.tanh(x)
            return value, 1.0 - value * value
        raise ValueError(f"unsupported artifact activation kind {kind}")

    @staticmethod
    def _q4_10(x: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(x * 1024.0), -8192.0, 8191.0) / 1024.0

    def quantize_parameters(self) -> None:
        for idx in range(len(self.weights)):
            self.weights[idx] = self._q4_10(self.weights[idx]) * self.masks[idx]
            self.biases[idx] = self._q4_10(self.biases[idx])

    def local_pc_train_one(self, x: np.ndarray, target: np.ndarray, *, ticks: int, alpha: float, gamma: float, quantized: bool) -> tuple[float, float]:
        """Apply hardware-shaped, batch-1 local PC updates to one role."""
        x = np.asarray(x, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if x.shape != self.pc_state[0].shape or target.shape != self.pc_state[-1].shape:
            raise ValueError(f"PC clamp shape mismatch: input {x.shape}, target {target.shape}")
        first_energy = 0.0
        for tick_idx in range(ticks):
            previous = [state.copy() for state in self.pc_state]
            previous[0] = x
            previous[-1] = target
            predictions = [np.zeros_like(previous[0])]
            errors = [np.zeros_like(previous[0])]
            for idx, (weight, bias) in enumerate(zip(self.weights, self.biases)):
                activated, _derivative = self._activation(previous[idx], self.act_kinds[idx])
                prediction = activated @ weight + bias
                predictions.append(prediction)
                errors.append(previous[idx + 1] - prediction)
            if tick_idx == 0:
                first_energy = float(sum(np.mean(error * error) for error in errors[1:]))
            updated = [state.copy() for state in previous]
            updated[0] = x
            updated[-1] = target
            for layer in range(1, len(previous) - 1):
                _activated, derivative = self._activation(previous[layer], self.act_kinds[layer])
                back = errors[layer + 1] @ self.weights[layer].T
                updated[layer] = previous[layer] + gamma * (derivative * back - errors[layer])
            learn_this_tick = tick_idx == ticks - 1
            for idx in range(len(self.weights)):
                activated, _derivative = self._activation(previous[idx], self.act_kinds[idx])
                if learn_this_tick:
                    self.weights[idx] += alpha * np.outer(activated, errors[idx + 1]) * self.masks[idx]
                    self.biases[idx] += alpha * errors[idx + 1]
                if quantized and learn_this_tick:
                    self.weights[idx] = self._q4_10(self.weights[idx]) * self.masks[idx]
                    self.biases[idx] = self._q4_10(self.biases[idx])
            self.pc_state = [self._q4_10(state) for state in updated] if quantized else updated
        settled = [state.copy() for state in self.pc_state]
        settled[0] = x
        settled[-1] = target
        final_energy = 0.0
        for idx, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            activated, _derivative = self._activation(settled[idx], self.act_kinds[idx])
            error = settled[idx + 1] - (activated @ weight + bias)
            final_energy += float(np.mean(error * error))
        return first_energy, final_energy


def spec_from_artifact_meta(meta: dict[str, object]) -> RealGymSpec:
    env_id = str(meta.get("env_id", ""))
    task_name = str(meta.get("task_name", "")).replace("_gym", "")
    for key, spec in REAL_GYM_TASKS.items():
        if key == task_name or spec.env_id == env_id:
            return spec
    short = task_name.split("_v", 1)[0]
    if short in REAL_GYM_TASKS:
        return REAL_GYM_TASKS[short]
    raise SystemExit(f"no REAL_GYM_TASKS entry for artifact task={task_name!r} env_id={env_id!r}")


def load_artifact_roles(artifact: Path) -> tuple[dict[str, object], object, dict[str, ArtifactRole]]:
    with np.load(artifact, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        spec = spec_from_artifact_meta(meta)
        roles = {}
        for role in meta["roles"]:
            weights = []
            biases = []
            masks = []
            idx = 0
            while f"{role}_W{idx}" in data.files:
                weights.append(np.asarray(data[f"{role}_W{idx}"], dtype=np.float64))
                biases.append(np.asarray(data[f"{role}_b{idx}"], dtype=np.float64))
                mask_key = f"{role}_mask{idx}"
                masks.append(np.asarray(data[mask_key], dtype=np.float64) if mask_key in data.files else np.ones_like(weights[-1]))
                idx += 1
            act_kinds = [int(value) for value in meta["roles"][role].get("act_kinds", [0] + [1] * (len(weights) - 1) + [0])]
            roles[role] = ArtifactRole(weights, biases, masks, act_kinds)
    return meta, spec, roles


def artifact_policy_action(
    policy: ArtifactRole,
    state: np.ndarray,
    spec: object,
    meta: dict[str, object] | None = None,
) -> np.ndarray:
    raw = policy.predict(state)
    if spec.discrete:
        action = np.zeros(spec.action_size, dtype=np.float64)
        action[int(np.argmax(raw))] = 1.0
        return action
    normalized = np.tanh(raw)
    deployment = meta.get("deployment") if isinstance(meta, dict) else None
    postprocess = deployment.get("action_postprocess") if isinstance(deployment, dict) else None
    if isinstance(postprocess, dict):
        center = np.asarray(postprocess.get("center", np.zeros_like(normalized)), dtype=np.float64)
        radius = np.asarray(postprocess.get("radius", np.ones_like(normalized)), dtype=np.float64)
        return center + radius * normalized
    return normalized


def artifact_observation_state(
    observation: np.ndarray,
    meta: dict[str, object],
    spec: object,
    observation_space: gym.Space,
) -> np.ndarray:
    deployment = meta.get("deployment")
    preprocess = deployment.get("observation_preprocess") if isinstance(deployment, dict) else None
    if isinstance(preprocess, dict) and preprocess.get("kind") == "divide":
        scale = np.asarray(preprocess["scale"], dtype=np.float64)
        state = np.asarray(observation, dtype=np.float64) / scale
        clip = preprocess.get("clip")
        if isinstance(clip, list) and len(clip) == 2:
            state = np.clip(state, float(clip[0]), float(clip[1]))
        return state
    if meta.get("artifact_source") == "adaptive_aif_sim_fixed_g_robustness":
        return encode_obs(observation, obs_scale_for(observation_space)).astype(np.float64)
    return real_gym_state_from_obs(np.asarray(observation, dtype=np.float64), spec)


def artifact_role_input(role: ArtifactRole, state: np.ndarray, action: np.ndarray) -> np.ndarray:
    width = int(role.weights[0].shape[0])
    if width == state.size:
        return state
    combined = np.concatenate([state, action])
    if width == combined.size:
        return combined
    raise ValueError(f"role expects input width {width}, got state {state.size} or state+action {combined.size}")


def role_local_degree(role: ArtifactRole) -> int:
    maximum = max(max(mask.shape) for mask in role.masks)
    matches = [degree for degree in range(1, maximum + 1) if all(np.array_equal(mask, artifact_mask(*mask.shape, degree)) for mask in role.masks)]
    if not matches:
        raise ValueError("stored role masks do not match the centered local-neighbor rule")
    return matches[-1]


def write_adapted_artifact(
    source: Path,
    destination: Path,
    roles: dict[str, ArtifactRole],
    summary: dict[str, object],
    *,
    observation_scale: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
    continuous_evidence: dict[str, object],
) -> None:
    raise RuntimeError(
        "partial encoder/decoder/transition adaptation cannot be exported as "
        "a complete adaptive-engine artifact; use rl_aif_equivalence.py "
        "--export-hardware-artifact with --adaptive-capture and matched evidence"
    )
    with np.load(source, allow_pickle=False) as data:
        payload = {key: np.asarray(data[key]) for key in data.files}
    meta = json.loads(str(payload["meta_json"].item()))
    meta["closed_loop_online_adaptation"] = summary
    role_degrees = {name: role_local_degree(role) for name, role in roles.items()}
    meta["locality"] = {"enabled": True, "mask_rule": "bidirectional_centered_window_union", "role_degrees": role_degrees}
    for name, degree in role_degrees.items():
        meta["roles"][name]["local_degree"] = degree
    meta["deployment"] = {
        "observation_preprocess": {"kind": "divide", "scale": observation_scale.tolist(), "clip": None},
        "role_io": {
            "encoder": "encoded_state_to_latent",
            "decoder": "latent_to_reconstructed_encoded_state",
            "transition": "latent_action_to_next_latent",
            "policy": "encoded_state_to_raw_action",
            "value": "encoded_state_action_to_preference_value",
        },
        "action_postprocess": {
            "kind": "tanh_affine",
            "center": (((action_low + action_high) * 0.5).astype(np.float64)).tolist(),
            "radius": (((action_high - action_low) * 0.5).astype(np.float64)).tolist(),
        },
        "online_update": {
            "batch_size": 1,
            "memory_size": 1,
            "fixed_roles": ["policy", "value"],
            "plastic_roles": ["encoder", "decoder", "transition"],
            "rule": "delta_w=alpha*phi(x_lower)*epsilon_upper",
            "alpha": summary["alpha"],
            "gamma": summary["gamma"],
            "settle_ticks": summary["update_ticks"],
            "update_interval": summary["update_interval"],
            "numeric": "q4.10",
        },
        "continuous_experiment": continuous_evidence,
    }
    verification = meta.get("verification", {})
    meta["transfer"] = {
        "numeric": "q4.10",
        "source_checkpoint": verification.get("fixed_g"),
        "qat_policy_state": verification.get("initial_policy"),
        "source_artifact": str(source),
    }
    for role_name in ("encoder", "decoder", "transition"):
        role = roles[role_name]
        for idx, (weight, bias) in enumerate(zip(role.weights, role.biases)):
            payload[f"{role_name}_W{idx}"] = weight
            payload[f"{role_name}_b{idx}"] = bias
    payload["meta_json"] = np.asarray(json.dumps(meta, indent=2))
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **payload)


def run_closed_loop_engine_sim(args: argparse.Namespace) -> int:
    import imageio.v2 as imageio
    if args.closed_loop_update_ticks < 1 or args.closed_loop_update_interval < 1:
        raise SystemExit("--closed-loop-update-ticks and --closed-loop-update-interval must be positive")
    if args.closed_loop_alpha < 0.0 or args.closed_loop_gamma < 0.0 or args.closed_loop_action_scale < 0.0:
        raise SystemExit("closed-loop alpha, gamma, and action scale must be nonnegative")

    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    if not args.closed_loop_human_render:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("MUJOCO_GL", "egl")

    artifact = args.render_artifact or default_real_gym_artifact(args.render_task)
    artifact = artifact if artifact.is_absolute() else ROOT / artifact
    meta, spec, roles = load_artifact_roles(artifact)
    if args.closed_loop_quantized:
        for role in roles.values():
            role.quantize_parameters()

    render_mode = "human" if args.closed_loop_human_render else (None if args.render_format == "none" else "rgb_array")
    env = gym.make(spec.env_id, render_mode=render_mode)
    obs, _info = env.reset(seed=args.seed)
    rows: list[dict[str, object]] = []
    frames = []
    total = 0.0
    online_roles = all(name in roles for name in ("encoder", "decoder", "transition"))
    if args.closed_loop_online_update and not online_roles:
        raise SystemExit("--closed-loop-online-update requires encoder, decoder, and transition roles")
    transition_mode = str(meta.get("verification", {}).get("robustness_transition_model", "latent_absolute"))
    if args.closed_loop_online_update and transition_mode != "latent_absolute":
        raise SystemExit(f"closed-loop local PC update does not yet support transition mode {transition_mode!r}")
    initial_weights = {
        name: [weight.copy() for weight in roles[name].weights]
        for name in ("encoder", "decoder", "transition")
        if name in roles
    }
    for step_idx in range(args.steps):
        if render_mode == "rgb_array":
            frame = env.render()
            if frame is not None and step_idx % max(args.every, 1) == 0:
                frames.append(frame[:: max(args.downsample, 1), :: max(args.downsample, 1), :])
        elif render_mode == "human":
            env.render()

        obs_arr = np.asarray(obs, dtype=np.float64)
        state = artifact_observation_state(obs_arr, meta, spec, env.observation_space)
        latent = roles["encoder"].predict(state) if "encoder" in roles else state
        action = artifact_policy_action(roles["policy"], latent, spec, meta)
        reconstruction = roles["decoder"].predict(latent) if "decoder" in roles else state
        value = float(np.sum(roles["value"].predict(artifact_role_input(roles["value"], latent, action)))) if "value" in roles else 0.0
        pred_next = None
        if "transition" in roles:
            trans_in = np.concatenate([latent, action])
            pred_next = roles["transition"].predict(trans_in)

        perturbed = args.closed_loop_perturb_step >= 0 and step_idx >= args.closed_loop_perturb_step
        env_action = action * (args.closed_loop_action_scale if perturbed else 1.0)
        next_obs, reward, terminated, truncated, _info = env.step(real_gym_action_for_env(env_action, spec))
        next_state = artifact_observation_state(np.asarray(next_obs, dtype=np.float64), meta, spec, env.observation_space)
        next_latent = roles["encoder"].predict(next_state) if "encoder" in roles else next_state
        transition_mse_before = float(np.mean((pred_next - next_latent) ** 2)) if pred_next is not None and pred_next.shape == next_latent.shape else None
        world_state_mse_before = float(np.mean((roles["decoder"].predict(pred_next) - next_state) ** 2)) if pred_next is not None and "decoder" in roles else None
        reconstruction_mse_before = float(np.mean((reconstruction - state) ** 2))
        transition_mse_after = transition_mse_before
        world_state_mse_after = world_state_mse_before
        reconstruction_mse_after = reconstruction_mse_before
        update_now = args.closed_loop_online_update and step_idx % args.closed_loop_update_interval == 0
        if update_now:
            decoder_energy_before, decoder_energy_after = roles["decoder"].local_pc_train_one(latent, state, ticks=args.closed_loop_update_ticks, alpha=args.closed_loop_alpha, gamma=args.closed_loop_gamma, quantized=args.closed_loop_quantized)
            transition_energy_before, transition_energy_after = roles["transition"].local_pc_train_one(trans_in, next_latent, ticks=args.closed_loop_update_ticks, alpha=args.closed_loop_alpha, gamma=args.closed_loop_gamma, quantized=args.closed_loop_quantized)
            encoder_energy_before, encoder_energy_after = roles["encoder"].local_pc_train_one(state, state, ticks=args.closed_loop_update_ticks, alpha=args.closed_loop_alpha, gamma=args.closed_loop_gamma, quantized=args.closed_loop_quantized)
            reconstruction_mse_after = float(np.mean((roles["decoder"].predict(roles["encoder"].predict(state)) - state) ** 2))
            updated_next = roles["encoder"].predict(next_state)
            updated_input = np.concatenate([roles["encoder"].predict(state), action])
            updated_prediction = roles["transition"].predict(updated_input)
            transition_mse_after = float(np.mean((updated_prediction - updated_next) ** 2))
            world_state_mse_after = float(np.mean((roles["decoder"].predict(updated_prediction) - next_state) ** 2))
        total += float(reward)
        rows.append(
            {
                "step": step_idx,
                "reward": float(reward),
                "return": total,
                "value_q": value,
                "action_norm": float(np.linalg.norm(action)),
                "perturbed": perturbed,
                "updated": update_now,
                "transition_mse_before": transition_mse_before,
                "transition_mse_after": transition_mse_after,
                "world_state_mse_before": world_state_mse_before,
                "world_state_mse_after": world_state_mse_after,
                "reconstruction_mse_before": reconstruction_mse_before,
                "reconstruction_mse_after": reconstruction_mse_after,
                "pc_energy_before": encoder_energy_before + decoder_energy_before + transition_energy_before if update_now else None,
                "pc_energy_after": encoder_energy_after + decoder_energy_after + transition_energy_after if update_now else None,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )
        obs = next_obs
        if terminated or truncated:
            break

    env.close()

    out_csv = args.out_csv if args.out_csv != ROOT / "runs" / "adaptive_aif_sim.csv" else ROOT / "runs" / f"{meta['task_name']}_closed_loop_engine.csv"
    out_json = args.out_json if args.out_json != ROOT / "runs" / "adaptive_aif_sim.json" else ROOT / "runs" / f"{meta['task_name']}_closed_loop_engine.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["step"])
        writer.writeheader()
        writer.writerows(rows)
    role_weight_delta = {
        name: float(np.sqrt(sum(np.sum((weight - before) ** 2) for weight, before in zip(roles[name].weights, initial_weights[name]))))
        for name in initial_weights
    }
    pre_rows = [row for row in rows if not row["perturbed"]]
    post_rows = [row for row in rows if row["perturbed"]]
    summary = {
        "mode": "closed_loop_engine_sim",
        "artifact": str(artifact),
        "task_name": meta["task_name"],
        "env_id": spec.env_id,
        "action_path": "observation->encoder->policy->action",
        "steps": len(rows),
        "return": total,
        "continuous_no_reset": True,
        "online_update": bool(args.closed_loop_online_update),
        "batch_size": 1 if args.closed_loop_online_update else 0,
        "memory_size": 1 if args.closed_loop_online_update else 0,
        "fixed_roles": ["policy", "value"],
        "plastic_roles": ["encoder", "decoder", "transition"] if args.closed_loop_online_update else [],
        "perturb_step": args.closed_loop_perturb_step,
        "action_scale_after": args.closed_loop_action_scale,
        "local_rule": "delta_w=alpha*phi(x_lower)*epsilon_upper" if args.closed_loop_online_update else None,
        "alpha": args.closed_loop_alpha if args.closed_loop_online_update else None,
        "gamma": args.closed_loop_gamma if args.closed_loop_online_update else None,
        "update_ticks": args.closed_loop_update_ticks if args.closed_loop_online_update else None,
        "update_interval": args.closed_loop_update_interval if args.closed_loop_online_update else None,
        "quantized_updates": bool(args.closed_loop_quantized),
        "role_weight_l2_delta": role_weight_delta,
        "pre_perturb_mean_reward": float(np.mean([row["reward"] for row in pre_rows])) if pre_rows else None,
        "post_perturb_mean_reward": float(np.mean([row["reward"] for row in post_rows])) if post_rows else None,
        "transition_mse_first_window": float(np.mean([row["transition_mse_before"] for row in rows[: min(25, len(rows))]])) if rows else None,
        "transition_mse_final_window": float(np.mean([row["transition_mse_before"] for row in rows[-min(25, len(rows)) :]])) if rows else None,
        "transition_improved_update_fraction": float(np.mean([row["transition_mse_after"] <= row["transition_mse_before"] for row in rows if row["updated"]])) if any(row["updated"] for row in rows) else None,
        "world_state_mse_first_window": float(np.mean([row["world_state_mse_before"] for row in rows[: min(25, len(rows))]])) if rows else None,
        "world_state_mse_final_window": float(np.mean([row["world_state_mse_before"] for row in rows[-min(25, len(rows)) :]])) if rows else None,
        "world_state_improved_update_fraction": float(np.mean([row["world_state_mse_after"] <= row["world_state_mse_before"] for row in rows if row["updated"]])) if any(row["updated"] for row in rows) else None,
        "reconstruction_mse_first_window": float(np.mean([row["reconstruction_mse_before"] for row in rows[: min(25, len(rows))]])) if rows else None,
        "reconstruction_mse_final_window": float(np.mean([row["reconstruction_mse_before"] for row in rows[-min(25, len(rows)) :]])) if rows else None,
        "reconstruction_improved_update_fraction": float(np.mean([row["reconstruction_mse_after"] <= row["reconstruction_mse_before"] for row in rows if row["updated"]])) if any(row["updated"] for row in rows) else None,
        "pc_energy_improved_update_fraction": float(np.mean([row["pc_energy_after"] <= row["pc_energy_before"] for row in rows if row["updated"]])) if any(row["updated"] for row in rows) else None,
        "trace_csv": str(out_csv),
        "render": None,
    }
    if render_mode == "rgb_array" and frames:
        out = args.render_out or ROOT / "runs" / f"{meta['task_name']}_closed_loop_engine.{args.render_format}"
        out = out if out.is_absolute() else ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, frames, fps=args.fps, **({} if args.render_format == "gif" else {"macro_block_size": 1}))
        summary["render"] = str(out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if args.closed_loop_export_artifact is not None:
        adapted_artifact = args.closed_loop_export_artifact if args.closed_loop_export_artifact.is_absolute() else ROOT / args.closed_loop_export_artifact
        summary["adapted_artifact"] = str(adapted_artifact)
        evidence = json.loads(args.closed_loop_evidence.read_text()) if args.closed_loop_evidence is not None else {
            "clean_gate": {"seed": args.seed, "pre_perturb_mean_reward": summary["pre_perturb_mean_reward"]},
            "perturbation": {"kind": "actuator_scale", "step": args.closed_loop_perturb_step, "scale": args.closed_loop_action_scale, "reset": False},
            "degradation_gate": {"measured": True, "metric": "decoded_next_state_mse"},
            "recovery_gate": {"single_seed_world_state_improved_fraction": summary["world_state_improved_update_fraction"]},
            "seeds": [args.seed],
        }
        action_space = env.action_space
        if not isinstance(action_space, gym.spaces.Box):
            raise SystemExit("adapted continuous artifact export requires a Box action space")
        write_adapted_artifact(
            artifact,
            adapted_artifact,
            roles,
            summary,
            observation_scale=obs_scale_for(env.observation_space),
            action_low=np.asarray(action_space.low, dtype=np.float64).reshape(-1),
            action_high=np.asarray(action_space.high, dtype=np.float64).reshape(-1),
            continuous_evidence=evidence,
        )
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a serialized inference engine continuously in Gym/MuJoCo."
    )
    parser.add_argument("--closed-loop-engine-sim", action="store_true")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-task", default="pendulum")
    parser.add_argument("--render-artifact", type=Path, default=None)
    parser.add_argument("--render-out", type=Path, default=None)
    parser.add_argument("--render-format", choices=["gif", "mp4", "none"], default="gif")
    parser.add_argument("--closed-loop-human-render", action="store_true")
    parser.add_argument("--closed-loop-online-update", action="store_true")
    parser.add_argument("--closed-loop-perturb-step", type=int, default=-1)
    parser.add_argument("--closed-loop-action-scale", type=float, default=0.8)
    parser.add_argument("--closed-loop-update-ticks", type=int, default=4)
    parser.add_argument("--closed-loop-update-interval", type=int, default=1)
    parser.add_argument("--closed-loop-alpha", type=float, default=1e-4)
    parser.add_argument("--closed-loop-gamma", type=float, default=0.05)
    parser.add_argument("--closed-loop-quantized", action="store_true")
    parser.add_argument("--closed-loop-export-artifact", type=Path, default=None)
    parser.add_argument("--closed-loop-evidence", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--out-csv", type=Path, default=ROOT / "runs" / "adaptive_aif_sim.csv")
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "adaptive_aif_sim.json")
    args = parser.parse_args()

    if not args.closed_loop_engine_sim:
        raise SystemExit("choose --closed-loop-engine-sim")
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    return run_closed_loop_engine_sim(args)


if __name__ == "__main__":
    raise SystemExit(main())
