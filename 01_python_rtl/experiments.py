#!/usr/bin/env python3
"""Behavioral experiments for the adaptive inference engine.

This module owns source-policy baselines, fixed-G experiments, artifact-driven
deployment, perturbations, rendering, and evidence output. Engine equations
and the artifact contract live in inference_engine.py and artifact.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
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


def parse_action_scale(spec: str, action_dim: int) -> np.ndarray:
    parts = [part.strip() for part in str(spec).split(",") if part.strip()]
    if len(parts) == 1:
        return np.full(action_dim, float(parts[0]), dtype=np.float32)
    if len(parts) != action_dim:
        raise SystemExit(f"action scale must be scalar or {action_dim} comma-separated values")
    return np.asarray([float(part) for part in parts], dtype=np.float32)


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


def plot_real_gym_learning(args: argparse.Namespace) -> int:
    verify_json = args.verify_json
    if not verify_json:
        verify_json = [
            path
            for path in sorted(ROOT.glob("runs/*_gym_online_ops/*_online_ops.verify.json"))
            if re.search(r"_h[0-9]+_online_ops\.verify\.json$", path.name) is None
        ]
    if not verify_json:
        raise SystemExit("no verify JSON files found")

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".matplotlib"))
    import matplotlib.pyplot as plt

    runs = [json.loads(path.read_text(encoding="ascii")) for path in verify_json]
    runs.sort(key=lambda item: str(item["task"]))
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    ax_train, ax_eval = axes
    for run in runs:
        task = str(run["task"]).replace("_gym", "")
        history = list(run.get("history", []))
        eval_history = list(run.get("eval_history", []))
        if history:
            ax_train.plot([int(row["episode"]) for row in history], [float(row["return"]) for row in history], linewidth=1.5, label=task)
        if eval_history:
            ax_eval.plot([int(row["episode"]) for row in eval_history], [float(row["mean_return"]) for row in eval_history], marker="o", linewidth=1.5, markersize=3, label=task)
    for ax, title in [(ax_train, "Live training episodes"), (ax_eval, "Periodic evaluation")]:
        ax.set_title(title)
        ax.set_xlabel("episode")
        ax.set_ylabel("return" if ax is ax_train else "mean return")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, ncol=2)
    args.plot_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot_out, dpi=160)
    print(args.plot_out)
    return 0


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


def spec_from_artifact_meta(meta: dict[str, object], task_artifact: object) -> object:
    env_id = str(meta.get("env_id", ""))
    task_name = str(meta.get("task_name", "")).replace("_gym", "")
    for key, spec in task_artifact.REAL_GYM_TASKS.items():
        if key == task_name or spec.env_id == env_id:
            return spec
    short = task_name.split("_v", 1)[0]
    if short in task_artifact.REAL_GYM_TASKS:
        return task_artifact.REAL_GYM_TASKS[short]
    raise SystemExit(f"no REAL_GYM_TASKS entry for artifact task={task_name!r} env_id={env_id!r}")


def load_artifact_roles(artifact: Path) -> tuple[dict[str, object], object, dict[str, ArtifactRole]]:
    import artifact as artifact_schema

    with np.load(artifact, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        spec = spec_from_artifact_meta(meta, artifact_schema)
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
    import artifact as artifact_schema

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
    return artifact_schema.real_gym_state_from_obs(np.asarray(observation, dtype=np.float64), spec)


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
    import artifact as artifact_schema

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
        next_obs, reward, terminated, truncated, _info = env.step(artifact_schema.real_gym_action_for_env(env_action, spec))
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


def render_real_gym_rollout(args: argparse.Namespace) -> int:
    import imageio.v2 as imageio
    import artifact as artifact_schema

    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MUJOCO_GL", "egl")

    artifact = args.render_artifact or default_real_gym_artifact(args.render_task)
    artifact = artifact if artifact.is_absolute() else ROOT / artifact
    with np.load(artifact, allow_pickle=True) as data:
        meta = json.loads(str(data["meta_json"].item()))
        spec = artifact_schema.REAL_GYM_TASKS[meta["task_name"].replace("_gym", "")]
        nets = {
            role: artifact_schema.OnlineRole(
                widths=list(role_meta["widths"]),
                mask0=np.asarray(data[f"{role}_mask0"], dtype=np.float64),
                mask1=np.asarray(data[f"{role}_mask1"], dtype=np.float64),
                w0=np.asarray(data[f"{role}_W0"], dtype=np.float64),
                b0=np.asarray(data[f"{role}_b0"], dtype=np.float64),
                w1=np.asarray(data[f"{role}_W1"], dtype=np.float64),
                b1=np.asarray(data[f"{role}_b1"], dtype=np.float64),
            )
            for role, role_meta in meta["roles"].items()
        }
    online_learning = dict(meta.get("online_learning", {}))
    preference_model = None
    if online_learning.get("preference_source") == "reward_optimized_preference":
        preference_model = artifact_schema.PreferenceModel(
            source=str(online_learning["preference_source"]),
            params=dict(online_learning.get("preference_params") or {}),
            summary=dict(online_learning.get("preference_learning") or {}),
        )

    out = args.render_out or ROOT / "runs" / f"{meta['task_name']}_rollout.{args.render_format}"
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    env = gym.make(spec.env_id, render_mode="rgb_array")
    rng = np.random.default_rng(args.seed)
    obs, _info = env.reset(seed=args.seed)
    frames = []
    total = 0.0
    length = 0
    for step_idx in range(args.steps):
        frame = env.render()
        if frame is not None and step_idx % max(args.every, 1) == 0:
            frames.append(frame[:: max(args.downsample, 1), :: max(args.downsample, 1), :])
        obs_arr = np.asarray(obs, dtype=np.float64)
        state = artifact_schema.real_gym_state_from_obs(obs_arr, spec)
        action, _score = artifact_schema.real_gym_aif_select_action(
            state,
            nets,
            spec,
            rng,
            discount=float(meta.get("discount", 0.95)),
            candidates=args.candidates,
            horizon=args.horizon,
            noise=args.noise,
            raw_obs=obs_arr,
            step_idx=step_idx,
            preference_model=preference_model,
        )
        obs, reward, terminated, truncated, _info = env.step(artifact_schema.real_gym_action_for_env(action, spec))
        total += float(reward)
        length += 1
        if terminated or truncated:
            frame = env.render()
            if frame is not None:
                frames.append(frame[:: max(args.downsample, 1), :: max(args.downsample, 1), :])
            break
    env.close()
    if not frames:
        raise SystemExit("Gym did not return any render frames")
    imageio.mimsave(out, frames, fps=args.fps, **({} if args.render_format == "gif" else {"macro_block_size": 1}))
    print(json.dumps({"out": str(out), "task": meta["task_name"], "return": total, "length": length}, indent=2))
    return 0


def collect_teacher_data(env_id: str, model: object, *, samples: int, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    env = gym.make(env_id)
    obs_scale = obs_scale_for(env.observation_space)
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    obs, _info = env.reset(seed=seed)
    for idx in range(samples):
        action, _state = model.predict(obs, deterministic=True)
        states.append(encode_obs(obs, obs_scale).astype(np.float32))
        actions.append(np.asarray(action, dtype=np.float32).reshape(-1))
        obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated or (idx + 1) % steps == 0:
            obs, _info = env.reset(seed=seed + idx + 1)
    env.close()
    return np.stack(states).astype(np.float32), np.stack(actions).astype(np.float32)


def deterministic_actor_state(stochastic_actor: StochasticContinuousActor) -> dict[str, torch.Tensor]:
    source = stochastic_actor.state_dict()
    out = {"center": source["center"], "radius": source["radius"]}
    for key, value in source.items():
        if key.startswith("mean."):
            out["net." + key[len("mean.") :]] = value
    return out


def train_sb3_source_policy(args: argparse.Namespace, device: torch.device) -> int:
    from stable_baselines3 import SAC, TD3
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.noise import NormalActionNoise

    required = {"save_sb3": args.save_sb3, "save_ppo": args.save_ppo, "save_policy": args.save_policy}
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise SystemExit("--train-sb3-source-policy requires " + ", ".join("--" + name.replace("_", "-") for name in missing))

    env = gym.make(args.env_id)
    if not isinstance(env.action_space, gym.spaces.Box):
        raise SystemExit("SB3 source export expects a continuous Box action space")
    obs_scale = obs_scale_for(env.observation_space)
    action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    obs_dim = int(obs_scale.shape[0])
    action_dim = int(action_low.shape[0])
    model_cls = SAC if args.algo == "sac" else TD3
    learning_starts = args.learning_starts if args.learning_starts is not None else min(1000, max(args.total_timesteps // 10, 1))
    if args.load_sb3 is not None:
        model = model_cls.load(str(args.load_sb3), env=env, device=str(device))
    else:
        model_kwargs = {"seed": args.seed, "device": str(device), "verbose": 1 if args.source_eval_freq else 0, "learning_starts": learning_starts, "batch_size": args.batch_size, "buffer_size": args.buffer_size, "gamma": args.gamma}
        if args.algo == "sac":
            model_kwargs["use_sde"] = args.use_sde
        if args.algo == "td3" and args.td3_action_noise > 0.0:
            model_kwargs["action_noise"] = NormalActionNoise(mean=np.zeros(action_dim), sigma=np.full(action_dim, args.td3_action_noise))
        model = model_cls("MlpPolicy", env, **model_kwargs)
        callback = None
        best_model_path = None
        if args.source_eval_freq:
            save_best_dir = (args.save_best_sb3 or args.save_sb3.with_suffix("")).parent
            save_best_dir.mkdir(parents=True, exist_ok=True)
            eval_env = gym.make(args.env_id)
            callback = EvalCallback(eval_env, best_model_save_path=str(save_best_dir), log_path=str(save_best_dir), eval_freq=args.source_eval_freq, n_eval_episodes=args.source_eval_episodes, deterministic=True, verbose=1)
            best_model_path = save_best_dir / "best_model.zip"
        model.learn(total_timesteps=args.total_timesteps, progress_bar=False, callback=callback)
        if callback is not None:
            callback.eval_env.close()
        if best_model_path is not None and best_model_path.exists():
            model = model_cls.load(str(best_model_path), env=env, device=str(device))
            if args.save_best_sb3 is not None:
                args.save_best_sb3.parent.mkdir(parents=True, exist_ok=True)
                model.save(str(args.save_best_sb3))
    args.save_sb3.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.save_sb3))

    states, actions = collect_teacher_data(args.env_id, model, samples=args.distill_samples, steps=args.steps, seed=args.seed + 10000)
    env.close()
    actor = StochasticContinuousActor(obs_dim, args.hidden, action_low, action_high).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=args.distill_lr)
    state_tensor = torch.as_tensor(states, dtype=torch.float32, device=device)
    action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=device)
    losses: list[float] = []
    for _epoch in range(args.distill_epochs):
        order = torch.randperm(state_tensor.shape[0], device=device)
        for start in range(0, state_tensor.shape[0], args.batch_size):
            idx = order[start : start + args.batch_size]
            loss = F.mse_loss(actor(state_tensor[idx]), action_tensor[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

    eval_result = evaluate_continuous(args.env_id, actor, obs_scale, obs_norm=None, episodes=args.eval_episodes, steps=args.steps, seed=args.seed + 20000, device=device)
    args.save_ppo.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"env_id": args.env_id, "obs_dim": obs_dim, "action_dim": action_dim, "hidden": args.hidden, "normalize_obs": False, "obs_norm": None, "actor_state_dict": actor.state_dict(), "value_state_dict": MLP(obs_dim, args.hidden, 1).state_dict(), "eval_result": eval_result, "source": str(args.save_sb3), "source_algo": args.algo}, args.save_ppo)
    deterministic = ContinuousActor(obs_dim, args.hidden, action_low, action_high).to("cpu")
    deterministic.load_state_dict(deterministic_actor_state(actor))
    args.save_policy.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"env_id": args.env_id, "obs_dim": obs_dim, "action_dim": action_dim, "hidden": args.hidden, "normalize_obs": False, "obs_norm": None, "actor_state_dict": deterministic.state_dict(), "source_ppo": str(args.save_ppo), "eval_result": eval_result}, args.save_policy)
    summary = {
        "status": "pass" if eval_result["mean_return"] >= args.solved_return else "fail",
        "env_id": args.env_id,
        "method": "sb3_source_policy_distilled_to_aif_checkpoint",
        "algo": args.algo,
        "load_sb3": str(args.load_sb3) if args.load_sb3 is not None else None,
        "total_timesteps": args.total_timesteps,
        "learning_starts": learning_starts,
        "gamma": args.gamma,
        "use_sde": args.use_sde,
        "td3_action_noise": args.td3_action_noise,
        "distill_samples": args.distill_samples,
        "distill_epochs": args.distill_epochs,
        "final_distill_loss": losses[-1] if losses else None,
        "mean_distill_loss": float(np.mean(losses)) if losses else None,
        "solved_return": args.solved_return,
        "eval_result": eval_result,
        "save_sb3": str(args.save_sb3),
        "save_best_sb3": str(args.save_best_sb3) if args.save_best_sb3 is not None else None,
        "save_ppo": str(args.save_ppo),
        "save_policy": str(args.save_policy),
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


def vector_arg(spec: str, dim: int, name: str) -> np.ndarray:
    parts = [part.strip() for part in str(spec).split(",") if part.strip()]
    if len(parts) == 1:
        return np.full(dim, float(parts[0]), dtype=np.float32)
    if len(parts) != dim:
        raise SystemExit(f"{name} must be scalar or {dim} comma-separated values")
    return np.asarray([float(part) for part in parts], dtype=np.float32)


class ActionScaleWrapper(gym.ActionWrapper):
    def __init__(self, env: gym.Env, scale: str) -> None:
        super().__init__(env)
        self.scale = vector_arg(scale, int(env.action_space.shape[0]), "--action-scale")

    def action(self, action):
        return np.asarray(action, dtype=np.float32) * self.scale


class SensorNoiseWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, noise_std: float, filter_alpha: float, seed: int) -> None:
        super().__init__(env)
        self.noise_std = float(noise_std)
        self.filter_alpha = float(filter_alpha)
        self.rng = np.random.default_rng(seed)
        self.filtered = None

    def observation(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if self.noise_std > 0.0:
            obs = obs + self.rng.normal(0.0, self.noise_std, size=obs.shape).astype(np.float32)
        if self.filter_alpha > 0.0:
            if self.filtered is None:
                self.filtered = obs
            else:
                self.filtered = self.filter_alpha * self.filtered + (1.0 - self.filter_alpha) * obs
            obs = np.asarray(self.filtered, dtype=np.float32)
        return obs

    def reset(self, **kwargs):
        self.filtered = None
        return super().reset(**kwargs)


def experiment_env(env_id: str, action_scale: str, sensor_noise: float, sensor_filter_alpha: float, seed: int):
    env = gym.make(env_id)
    parts = [part.strip() for part in str(action_scale).split(",") if part.strip()]
    if not (len(parts) == 1 and float(parts[0]) == 1.0):
        env = ActionScaleWrapper(env, action_scale)
    if sensor_noise != 0.0 or sensor_filter_alpha != 0.0:
        env = SensorNoiseWrapper(env, sensor_noise, sensor_filter_alpha, seed)
    return env




def evaluate_sb3_recovery(model, env_id: str, action_scale: str, sensor_noise: float, sensor_filter_alpha: float, *, episodes: int, steps: int, seed: int):
    returns = []
    lengths = []
    for episode in range(episodes):
        env = experiment_env(env_id, action_scale, sensor_noise, sensor_filter_alpha, seed + episode)
        obs, _info = env.reset(seed=seed + episode)
        total = 0.0
        length = 0
        for _step in range(steps):
            action, _state = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _info = env.step(action)
            total += float(reward)
            length += 1
            if terminated or truncated:
                break
        env.close()
        returns.append(total)
        lengths.append(length)
    return {
        "mean_return": float(np.mean(returns)),
        "best_return": float(np.max(returns)),
        "worst_return": float(np.min(returns)),
        "mean_length": float(np.mean(lengths)),
    }


def run_vn_recovery_baseline(args: argparse.Namespace, device: torch.device) -> int:
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.noise import NormalActionNoise

    train_env = experiment_env(args.env_id, args.action_scale_after, args.sensor_noise_after, args.sensor_filter_alpha, args.seed)
    if args.algo == "sac":
        cls = SAC
        kwargs = {"batch_size": args.batch_size, "learning_starts": args.learning_starts or 1000, "buffer_size": args.buffer_size, "learning_rate": args.lr_policy, "gamma": args.gamma, "device": str(device), "seed": args.seed, "verbose": 0}
    elif args.algo == "td3":
        cls = TD3
        action_dim = int(train_env.action_space.shape[0])
        kwargs = {"batch_size": args.batch_size, "learning_starts": args.learning_starts or 1000, "buffer_size": args.buffer_size, "learning_rate": args.lr_policy, "gamma": args.gamma, "device": str(device), "seed": args.seed, "verbose": 0, "action_noise": NormalActionNoise(mean=np.zeros(action_dim), sigma=0.1 * np.ones(action_dim))}
    else:
        cls = PPO
        kwargs = {"batch_size": min(args.batch_size, 2048), "learning_rate": args.lr_policy, "gamma": args.gamma, "device": str(device), "seed": args.seed, "verbose": 0}
    if args.load_sb3 is not None:
        load_path = args.load_sb3 if args.load_sb3.is_absolute() else ROOT / args.load_sb3
        model = cls.load(str(load_path), env=train_env, device=str(device))
    else:
        model = cls("MlpPolicy", train_env, **kwargs)
    history = []
    start = time.perf_counter()
    samples_to_threshold = None
    pre_eval = evaluate_sb3_recovery(model, args.env_id, "1.0", 0.0, 0.0, episodes=args.eval_episodes, steps=args.steps, seed=args.seed + 90000)
    eval0 = evaluate_sb3_recovery(model, args.env_id, args.action_scale_after, args.sensor_noise_after, args.sensor_filter_alpha, episodes=args.eval_episodes, steps=args.steps, seed=args.seed + 100000)
    history.append({"timesteps": 0, "wall_s": 0.0, **eval0})
    if eval0["mean_return"] >= args.solved_return:
        samples_to_threshold = 0
    trained = 0
    while trained < args.total_timesteps:
        chunk = min(args.eval_every_steps, args.total_timesteps - trained)
        model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
        trained += chunk
        ev = evaluate_sb3_recovery(model, args.env_id, args.action_scale_after, args.sensor_noise_after, args.sensor_filter_alpha, episodes=args.eval_episodes, steps=args.steps, seed=args.seed + 100000 + trained)
        history.append({"timesteps": trained, "wall_s": time.perf_counter() - start, **ev})
        if samples_to_threshold is None and ev["mean_return"] >= args.solved_return:
            samples_to_threshold = trained
    train_env.close()
    if args.save_sb3 is not None:
        save_path = args.save_sb3 if args.save_sb3.is_absolute() else ROOT / args.save_sb3
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_path))
    perturb_drop = pre_eval["mean_return"] - eval0["mean_return"]
    summary = {
        "mode": "vn_recovery_baseline",
        "env_id": args.env_id,
        "algo": args.algo,
        "action_scale": args.action_scale_after,
        "sensor_noise": args.sensor_noise_after,
        "sensor_filter_alpha": args.sensor_filter_alpha,
        "total_timesteps": args.total_timesteps,
        "eval_freq": args.eval_every_steps,
        "eval_episodes": args.eval_episodes,
        "threshold": args.solved_return,
        "pre_eval": pre_eval,
        "immediate_perturbed_eval": eval0,
        "perturb_drop": float(perturb_drop),
        "samples_to_threshold": samples_to_threshold,
        "wall_s": time.perf_counter() - start,
        "final_eval": history[-1],
        "history": history,
    }
    write_rows_csv(history, args.out_csv)
    write_payload_json(summary, args.out_json)
    print(json.dumps(summary, indent=2))
    return 0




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
    observation_scale: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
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
        "deployment": {
            "observation_preprocess": {
                "kind": "divide",
                "scale": np.asarray(observation_scale, dtype=np.float64).tolist(),
                "clip": None,
            },
            "role_io": {
                "policy": "encoded_state_to_raw_action",
                "transition": "encoded_state_action_to_next_encoded_state",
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
                "fixed_roles": ["policy", "value"] if summary.get("freeze_policy") else ["value"],
                "plastic_roles": ["encoder", "decoder", "transition"] if summary.get("freeze_policy") else ["encoder", "decoder", "transition", "policy"],
            },
        },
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
    action_scale_after = parse_action_scale(args.action_scale_after, action_dim)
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
            env_action = action * (action_scale_after if perturbed else 1.0)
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
                    score_scale = action_scale_after if (args.policy_score_env_action and perturbed) else 1.0
                    if isinstance(score_scale, np.ndarray):
                        score_scale = torch.as_tensor(score_scale, dtype=torch.float32, device=device)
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
        "action_scale_after_vector": action_scale_after.astype(float).tolist(),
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
            observation_scale=obs_scale,
            action_low=action_low,
            action_high=action_high,
            summary=summary,
        )
        summary["artifact"] = str(artifact_path)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    legacy_help = argparse.SUPPRESS
    parser.add_argument("--env-id", default="Pendulum-v1")
    parser.add_argument("--fixed-g-robustness", action="store_true")
    parser.add_argument("--vn-recovery-baseline", action="store_true")
    parser.add_argument("--plot-learning", action="store_true")
    parser.add_argument("--render-rollout", action="store_true")
    parser.add_argument("--closed-loop-engine-sim", action="store_true")
    parser.add_argument("--train-sb3-source-policy", action="store_true")
    parser.add_argument("--export-artifact", type=Path, default=None, help="During --fixed-g-robustness, export the final five-role fixed-G artifact.")
    parser.add_argument("--artifact-degree", type=int, default=4, help="Local-neighbor degree used when projecting fixed-G sim weights into the artifact.")
    parser.add_argument("--total-timesteps", type=int, default=200000)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr-value", type=float, default=1e-3)
    parser.add_argument("--lr-policy", type=float, default=1e-3)
    parser.add_argument("--lr-model", type=float, default=1e-3)
    parser.add_argument("--model-updates-per-step", type=int, default=1)
    parser.add_argument("--policy-updates-per-step", type=int, default=1)
    parser.add_argument("--actor-loss-scale", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--distill-lr", type=float, default=1e-3)
    parser.add_argument("--load-g", type=Path, default=None, help="Load a continuous G checkpoint before training/evaluation.")
    parser.add_argument("--load-policy", type=Path, default=None, help="Load an extracted continuous policy checkpoint.")
    parser.add_argument("--load-sb3", type=Path, default=None)
    parser.add_argument("--freeze-policy", action="store_true", help="During fixed-G robustness, keep the loaded policy fixed and update only sensor/world models.")
    parser.add_argument("--save-g", type=Path, default=None, help="Save the final continuous G checkpoint.")
    parser.add_argument("--save-ppo", type=Path, default=None, help="Save the final PPO-shaped actor/value checkpoint.")
    parser.add_argument("--save-best-ppo", type=Path, default=None, help="Save the best PPO-shaped checkpoint seen at evaluation time.")
    parser.add_argument("--save-sb3", type=Path, default=None)
    parser.add_argument("--save-best-sb3", type=Path, default=None)
    parser.add_argument("--save-policy", type=Path, default=None)
    parser.add_argument("--algo", choices=["sac", "td3", "ppo"], default="sac")
    parser.add_argument("--distill-samples", type=int, default=20000)
    parser.add_argument("--distill-epochs", type=int, default=30)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--use-sde", action="store_true")
    parser.add_argument("--td3-action-noise", type=float, default=0.0)
    parser.add_argument("--source-eval-freq", type=int, default=0)
    parser.add_argument("--source-eval-episodes", type=int, default=5)
    parser.add_argument("--perturb-after-episodes", type=int, default=20)
    parser.add_argument("--action-scale-after", default="0.8")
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
    parser.add_argument("--policy-perturb-candidates", type=int, default=32)
    parser.add_argument("--policy-perturb-sigma", type=float, default=0.1)
    parser.add_argument(
        "--policy-score-env-action",
        action="store_true",
        help=legacy_help,
    )
    parser.add_argument("--eval-every-steps", type=int, default=25000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--solved-return", type=float, default=-250.0)
    parser.add_argument("--verify-json", nargs="*", type=Path, default=None)
    parser.add_argument("--plot-out", type=Path, default=ROOT / "runs" / "real_gym_learning.png")
    parser.add_argument("--render-task", default="pendulum")
    parser.add_argument("--render-artifact", type=Path, default=None)
    parser.add_argument("--render-out", type=Path, default=None)
    parser.add_argument("--render-format", choices=["gif", "mp4", "none"], default="gif")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--closed-loop-human-render", action="store_true", help="Show the closed-loop engine sim in a live Gym window instead of writing video frames.")
    parser.add_argument("--closed-loop-online-update", action="store_true", help="Update encoder, decoder, and transition online with local PC rules during the uninterrupted rollout.")
    parser.add_argument("--closed-loop-perturb-step", type=int, default=-1, help="First step using the perturbed actuator scale; negative disables perturbation.")
    parser.add_argument("--closed-loop-action-scale", type=float, default=0.8, help="Actuator multiplier after --closed-loop-perturb-step.")
    parser.add_argument("--closed-loop-update-ticks", type=int, default=4, help="Local PC inference/update ticks per observed transition.")
    parser.add_argument("--closed-loop-update-interval", type=int, default=1, help="Pulse local learning once per N current transitions; no transitions are stored.")
    parser.add_argument("--closed-loop-alpha", type=float, default=1e-4, help="Local PC parameter learning rate.")
    parser.add_argument("--closed-loop-gamma", type=float, default=0.05, help="Local PC hidden-state inference rate.")
    parser.add_argument("--closed-loop-quantized", action="store_true", help="Quantize updated role state and parameters to Q4.10 after every local tick.")
    parser.add_argument("--closed-loop-export-artifact", type=Path, default=None, help="Write the continuously adapted five-role artifact for RTL/GDS verification.")
    parser.add_argument("--closed-loop-evidence", type=Path, default=None, help="Verified multi-seed continuous-experiment JSON embedded in an exported artifact.")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=11)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "runs" / "adaptive_aif_sim.csv")
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "adaptive_aif_sim.json")
    args = parser.parse_args()

    if args.plot_learning:
        return plot_real_gym_learning(args)
    if args.render_rollout:
        return render_real_gym_rollout(args)
    if args.closed_loop_engine_sim:
        return run_closed_loop_engine_sim(args)
    if args.episodes <= 0 or args.steps <= 0 or args.batch_size <= 0:
        raise SystemExit("--episodes/--steps/--batch-size must be positive")
    if args.artifact_degree <= 0:
        raise SystemExit("--artifact-degree must be positive")
    if args.export_artifact is not None and not args.fixed_g_robustness:
        raise SystemExit("--export-artifact is supported only with --fixed-g-robustness")
    if args.perturb_after_episodes < 0 or args.robustness_window <= 0:
        raise SystemExit("--perturb-after-episodes must be nonnegative and --robustness-window must be positive")
    try:
        scale_values = [float(part.strip()) for part in str(args.action_scale_after).split(",") if part.strip()]
    except Exception as exc:
        raise SystemExit(f"invalid --action-scale-after: {exc}") from exc
    if not scale_values or any(value < 0.0 for value in scale_values):
        raise SystemExit("--action-scale-after must be nonnegative")
    if args.sensor_noise_after < 0.0:
        raise SystemExit("--sensor-noise-after must be nonnegative")
    if args.policy_warmup_episodes < 0 or args.policy_trust_coef < 0.0 or args.policy_perturb_sigma < 0.0:
        raise SystemExit("--policy-warmup-episodes, --policy-trust-coef, and --policy-perturb-sigma must be nonnegative")
    if args.policy_perturb_candidates <= 0:
        raise SystemExit("--policy-perturb-candidates must be positive")
    if args.model_updates_per_step <= 0 or args.policy_updates_per_step <= 0:
        raise SystemExit("--model-updates-per-step and --policy-updates-per-step must be positive")
    if args.actor_loss_scale < 0.0 or args.grad_clip < 0.0:
        raise SystemExit("--actor-loss-scale and --grad-clip must be nonnegative")

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.train_sb3_source_policy:
        return train_sb3_source_policy(args, device)
    if args.vn_recovery_baseline:
        return run_vn_recovery_baseline(args, device)
    if args.fixed_g_robustness:
        return run_fixed_g_robustness(args, device)

    raise SystemExit(
        "choose one current mode: --train-sb3-source-policy, "
        "--fixed-g-robustness, --vn-recovery-baseline, --plot-learning, "
        "--render-rollout, or --closed-loop-engine-sim"
    )


if __name__ == "__main__":
    raise SystemExit(main())
