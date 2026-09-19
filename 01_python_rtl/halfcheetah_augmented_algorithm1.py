#!/usr/bin/env python3
"""Adaptive AIF software simulations for Gym control tasks.

This file is the main software-simulation workbench for the adaptive inference
engine story. Its strongest current path is fixed/pretrained G with online
world/sensor/policy adaptation. It also preserves the older paper-shaped replay
baseline as a comparison point.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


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


class ContextualContinuousActor(nn.Module):
    def __init__(self, base: ContinuousActor, context_dim: int, hidden: int, residual_scale: float) -> None:
        super().__init__()
        self.base = base
        self.context_dim = context_dim
        self.residual_scale = residual_scale
        action_dim = int(base.center.shape[0])
        in_dim = int(base.net.net[0].in_features)
        self.context_policy = MLP(in_dim + context_dim, hidden, action_dim)
        final = self.context_policy.net[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    @property
    def center(self) -> torch.Tensor:
        return self.base.center

    @property
    def radius(self) -> torch.Tensor:
        return self.base.radius

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        base_action = self.base(x)
        if context is None:
            context = torch.zeros(
                x.shape[0],
                self.context_dim,
                dtype=x.dtype,
                device=x.device,
            )
        if context.shape[0] != x.shape[0]:
            context = context.expand(x.shape[0], -1)
        residual = torch.tanh(self.context_policy(torch.cat([x, context], dim=1)))
        raw_action = base_action + self.residual_scale * self.radius * residual
        return torch.maximum(torch.minimum(raw_action, self.center + self.radius), self.center - self.radius)


class LinearContextualContinuousActor(nn.Module):
    def __init__(self, base: ContinuousActor, context_dim: int, residual_scale: float) -> None:
        super().__init__()
        self.base = base
        self.context_dim = context_dim
        action_dim = int(base.center.shape[0])
        in_dim = int(base.net.net[0].in_features)
        self.residual_scale = residual_scale
        self.context_policy = nn.Linear(in_dim + context_dim, action_dim)
        nn.init.zeros_(self.context_policy.weight)
        nn.init.zeros_(self.context_policy.bias)

    @property
    def center(self) -> torch.Tensor:
        return self.base.center

    @property
    def radius(self) -> torch.Tensor:
        return self.base.radius

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        base_action = self.base(x)
        if context is None:
            context = torch.zeros(
                x.shape[0],
                self.context_dim,
                dtype=x.dtype,
                device=x.device,
            )
        if context.shape[0] != x.shape[0]:
            context = context.expand(x.shape[0], -1)
        residual = torch.tanh(self.context_policy(torch.cat([x, context], dim=1)))
        raw_action = base_action + self.residual_scale * self.radius * residual
        return torch.maximum(torch.minimum(raw_action, self.center + self.radius), self.center - self.radius)


class RecurrentPredictiveController(nn.Module):
    def __init__(
        self,
        base: ContinuousActor,
        *,
        state_dim: int,
        action_dim: int,
        context_dim: int,
        hidden: int,
        recurrent_dim: int,
        residual_scale: float,
    ) -> None:
        super().__init__()
        self.base = base
        self.context_dim = context_dim
        self.recurrent_dim = recurrent_dim
        self.residual_scale = residual_scale
        self.recurrent = nn.GRUCell(state_dim + action_dim + state_dim + context_dim, recurrent_dim)
        self.policy = MLP(state_dim + recurrent_dim + context_dim, hidden, action_dim)
        final = self.policy.net[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    @property
    def center(self) -> torch.Tensor:
        return self.base.center

    @property
    def radius(self) -> torch.Tensor:
        return self.base.radius

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch, self.recurrent_dim, dtype=dtype, device=device)

    def update_recurrent(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor,
        action: torch.Tensor,
        prediction_error: torch.Tensor,
        context: torch.Tensor | None,
    ) -> torch.Tensor:
        if context is None:
            context = torch.zeros(state.shape[0], self.context_dim, dtype=state.dtype, device=state.device)
        if context.shape[0] != state.shape[0]:
            context = context.expand(state.shape[0], -1)
        recurrent_input = torch.cat([state, action, prediction_error, context], dim=1)
        return self.recurrent(recurrent_input, hidden)

    def forward(self, state: torch.Tensor, hidden: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        base_action = self.base(state)
        if context is None:
            context = torch.zeros(state.shape[0], self.context_dim, dtype=state.dtype, device=state.device)
        if context.shape[0] != state.shape[0]:
            context = context.expand(state.shape[0], -1)
        residual = torch.tanh(self.policy(torch.cat([state, hidden, context], dim=1)))
        raw_action = base_action + self.residual_scale * self.radius * residual
        return torch.maximum(torch.minimum(raw_action, self.center + self.radius), self.center - self.radius)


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


def discounted_returns(rewards: list[float], gamma: float, scale: float = 1.0) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = float(rewards[idx]) * scale + gamma * running
        out[idx] = running
    return out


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
    def __init__(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        self.weights = weights
        self.biases = biases

    def predict(self, x: np.ndarray) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64)
        for idx, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            y = y @ weight + bias
            if idx < len(self.weights) - 1:
                y = np.maximum(y, 0.0)
        return y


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
    import task_artifact

    with np.load(artifact, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        spec = spec_from_artifact_meta(meta, task_artifact)
        roles = {}
        for role in meta["roles"]:
            weights = []
            biases = []
            idx = 0
            while f"{role}_W{idx}" in data.files:
                weights.append(np.asarray(data[f"{role}_W{idx}"], dtype=np.float64))
                biases.append(np.asarray(data[f"{role}_b{idx}"], dtype=np.float64))
                idx += 1
            roles[role] = ArtifactRole(weights, biases)
    return meta, spec, roles


def artifact_policy_action(policy: ArtifactRole, state: np.ndarray, spec: object) -> np.ndarray:
    raw = policy.predict(state)
    if spec.discrete:
        action = np.zeros(spec.action_size, dtype=np.float64)
        action[int(np.argmax(raw))] = 1.0
        return action
    return np.tanh(raw)


def artifact_role_input(role: ArtifactRole, state: np.ndarray, action: np.ndarray) -> np.ndarray:
    width = int(role.weights[0].shape[0])
    if width == state.size:
        return state
    combined = np.concatenate([state, action])
    if width == combined.size:
        return combined
    raise ValueError(f"role expects input width {width}, got state {state.size} or state+action {combined.size}")


def run_closed_loop_engine_sim(args: argparse.Namespace) -> int:
    import imageio.v2 as imageio
    import task_artifact

    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    if not args.closed_loop_human_render:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("MUJOCO_GL", "egl")

    artifact = args.render_artifact or default_real_gym_artifact(args.render_task)
    artifact = artifact if artifact.is_absolute() else ROOT / artifact
    meta, spec, roles = load_artifact_roles(artifact)

    render_mode = "human" if args.closed_loop_human_render else (None if args.render_format == "none" else "rgb_array")
    env = gym.make(spec.env_id, render_mode=render_mode)
    obs, _info = env.reset(seed=args.seed)
    rows: list[dict[str, object]] = []
    frames = []
    total = 0.0
    for step_idx in range(args.steps):
        if render_mode == "rgb_array":
            frame = env.render()
            if frame is not None and step_idx % max(args.every, 1) == 0:
                frames.append(frame[:: max(args.downsample, 1), :: max(args.downsample, 1), :])
        elif render_mode == "human":
            env.render()

        obs_arr = np.asarray(obs, dtype=np.float64)
        state = task_artifact.real_gym_state_from_obs(obs_arr, spec)
        action = artifact_policy_action(roles["policy"], state, spec)
        value = float(np.sum(roles["value"].predict(artifact_role_input(roles["value"], state, action)))) if "value" in roles else 0.0
        pred_next = None
        if "transition" in roles:
            trans_in = np.concatenate([state, action])
            pred_next = roles["transition"].predict(trans_in)

        next_obs, reward, terminated, truncated, _info = env.step(task_artifact.real_gym_action_for_env(action, spec))
        next_state = task_artifact.real_gym_state_from_obs(np.asarray(next_obs, dtype=np.float64), spec)
        transition_mse = float(np.mean((pred_next - next_state) ** 2)) if pred_next is not None and pred_next.shape == next_state.shape else None
        total += float(reward)
        rows.append(
            {
                "step": step_idx,
                "reward": float(reward),
                "return": total,
                "value_q": value,
                "action_norm": float(np.linalg.norm(action)),
                "transition_mse": transition_mse,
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
    summary = {
        "mode": "closed_loop_engine_sim",
        "artifact": str(artifact),
        "task_name": meta["task_name"],
        "env_id": spec.env_id,
        "steps": len(rows),
        "return": total,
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
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0


def render_real_gym_rollout(args: argparse.Namespace) -> int:
    import imageio.v2 as imageio
    import task_artifact

    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MUJOCO_GL", "egl")

    artifact = args.render_artifact or default_real_gym_artifact(args.render_task)
    artifact = artifact if artifact.is_absolute() else ROOT / artifact
    with np.load(artifact, allow_pickle=True) as data:
        meta = json.loads(str(data["meta_json"].item()))
        spec = task_artifact.REAL_GYM_TASKS[meta["task_name"].replace("_gym", "")]
        nets = {
            role: task_artifact.OnlineRole(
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
        preference_model = task_artifact.PreferenceModel(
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
        state = task_artifact.real_gym_state_from_obs(obs_arr, spec)
        action, _score = task_artifact.real_gym_aif_select_action(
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
        obs, reward, terminated, truncated, _info = env.step(task_artifact.real_gym_action_for_env(action, spec))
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
    best_model_path = None
    if args.load_sb3 is not None:
        model = model_cls.load(str(args.load_sb3), env=env, device=str(device))
        callback = None
        if args.source_eval_freq:
            save_best_dir = (args.save_best_sb3 or args.save_sb3.with_suffix("")).parent
            save_best_dir.mkdir(parents=True, exist_ok=True)
            eval_env = gym.make(args.env_id)
            callback = EvalCallback(eval_env, best_model_save_path=str(save_best_dir), log_path=str(save_best_dir), eval_freq=args.source_eval_freq, n_eval_episodes=args.source_eval_episodes, deterministic=True, verbose=1)
            best_model_path = save_best_dir / "best_model.zip"
        if args.total_timesteps > 0:
            model.learn(total_timesteps=args.total_timesteps, reset_num_timesteps=False, progress_bar=False, callback=callback)
        if callback is not None:
            callback.eval_env.close()
        if best_model_path is not None and best_model_path.exists():
            model = model_cls.load(str(best_model_path), env=env, device=str(device))
            if args.save_best_sb3 is not None:
                args.save_best_sb3.parent.mkdir(parents=True, exist_ok=True)
                model.save(str(args.save_best_sb3))
    else:
        model_kwargs = {"seed": args.seed, "device": str(device), "verbose": 1 if args.source_eval_freq else 0, "learning_starts": learning_starts, "batch_size": args.batch_size, "buffer_size": args.buffer_size, "gamma": args.gamma}
        if args.algo == "sac":
            model_kwargs["use_sde"] = args.use_sde
        if args.algo == "td3" and args.td3_action_noise > 0.0:
            model_kwargs["action_noise"] = NormalActionNoise(mean=np.zeros(action_dim), sigma=np.full(action_dim, args.td3_action_noise))
        model = model_cls("MlpPolicy", env, **model_kwargs)
        callback = None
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
                previous_action_t = action_t.detach()
                env_action = action * (action_scale_after if perturbed else 1.0)
                next_obs, reward, terminated, truncated, _info = env.step(env_action.astype(np.float32))
                done = bool(terminated or truncated)
                train_reward = float(reward)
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
    if recovery_render_out is not None:
        summary["recovery_render_out"] = str(recovery_render_out)
        summary["recovery_render_episodes"] = sorted(render_episode_set)
        summary["recovery_render_frames"] = len(render_frames)
        summary["recovery_render_duration_s"] = len(render_frames) / max(args.fps, 1)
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
            train_reward = float(reward)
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


def tail_mean(values: list[float], count: int) -> float | None:
    if not values:
        return None
    return float(np.mean(values[-min(count, len(values)) :]))


def set_grad_enabled(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def policy_forward(
    actor: ContinuousActor | ContextualContinuousActor | LinearContextualContinuousActor | RecurrentPredictiveController,
    state: torch.Tensor,
    context: torch.Tensor | None = None,
    recurrent_state: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(actor, (ContextualContinuousActor, LinearContextualContinuousActor)):
        return actor(state, context)
    if isinstance(actor, RecurrentPredictiveController):
        if recurrent_state is None:
            recurrent_state = actor.initial_state(state.shape[0], state.device, state.dtype)
        return actor(state, recurrent_state, context)
    return actor(state)


def walker_velocity_recovery_score(
    predicted_state: torch.Tensor,
    action: torch.Tensor,
    *,
    target_velocity: float,
    stall_weight: float,
    upright_weight: float,
    action_weight: float,
) -> torch.Tensor:
    return continuous_recovery_preference_torch(
        predicted_state,
        action,
        target_velocity=target_velocity,
        height_target=0.9,
        stall_weight=stall_weight,
        upright_weight=upright_weight,
        angle_weight=upright_weight,
        height_velocity_weight=0.0,
        angular_velocity_weight=0.0,
        joint_velocity_weight=0.0,
        action_weight=action_weight,
    )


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


def continuous_recovery_preference_torch(
    state: torch.Tensor,
    action: torch.Tensor,
    *,
    target_velocity: float,
    height_target: float,
    stall_weight: float,
    upright_weight: float,
    angle_weight: float,
    height_velocity_weight: float,
    angular_velocity_weight: float,
    joint_velocity_weight: float,
    action_weight: float,
    upright_velocity_gate_weight: float = 0.0,
    upright_velocity_height_margin: float = 0.2,
    upright_velocity_angle_gain: float = 2.0,
) -> torch.Tensor:
    forward_velocity = state[:, 8]
    torso_height = state[:, 0]
    torso_angle = state[:, 1]
    torso_height_vel = state[:, 9] if state.shape[1] > 9 else torch.zeros_like(forward_velocity)
    torso_ang_vel = state[:, 10] if state.shape[1] > 10 else torch.zeros_like(forward_velocity)
    if state.shape[1] > 11:
        joint_velocity_penalty = state[:, 11:].pow(2).mean(dim=1)
    else:
        joint_velocity_penalty = torch.zeros_like(forward_velocity)
    action_penalty = action.pow(2).mean(dim=1)
    if upright_velocity_gate_weight > 0.0:
        height_gate = torch.clamp(
            (torso_height - height_target + max(upright_velocity_height_margin, 1e-6))
            / max(upright_velocity_height_margin, 1e-6),
            0.0,
            1.0,
        )
        angle_gate = torch.exp(-upright_velocity_angle_gain * torch.abs(torso_angle))
        upright_gate = height_gate * angle_gate
        gated_forward_velocity = upright_gate * forward_velocity
        ungated_penalty = upright_velocity_gate_weight * (1.0 - upright_gate) * F.relu(forward_velocity)
    else:
        gated_forward_velocity = forward_velocity
        ungated_penalty = torch.zeros_like(forward_velocity)
    return (
        gated_forward_velocity
        - ungated_penalty
        - stall_weight * F.relu(target_velocity - forward_velocity)
        - upright_weight * F.relu(height_target - torso_height)
        - angle_weight * torch.abs(torso_angle)
        - height_velocity_weight * F.relu(-torso_height_vel)
        - angular_velocity_weight * torch.abs(torso_ang_vel)
        - joint_velocity_weight * joint_velocity_penalty
        - action_weight * action_penalty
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


def settle_action_through_world_model(
    *,
    actor: ContinuousActor | ContextualContinuousActor | LinearContextualContinuousActor,
    transition_model: nn.Module,
    g_value: nn.Module,
    state: torch.Tensor,
    context: torch.Tensor,
    action_scale_after: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    base_action = policy_forward(actor, state, context).detach()
    action_activity = nn.Parameter(base_action.clone())
    opt = torch.optim.SGD([action_activity], lr=args.action_settle_lr)
    low = torch.as_tensor(action_low, dtype=torch.float32, device=state.device)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=state.device)
    score_scale = torch.as_tensor(action_scale_after, dtype=torch.float32, device=state.device)

    final_loss = torch.tensor(0.0, dtype=torch.float32, device=state.device)
    for _settle_step in range(max(args.action_settle_steps, 1)):
        settled_action = torch.maximum(torch.minimum(action_activity, high), low)
        rollout_state = state
        rollout_action = settled_action
        total_score = torch.zeros(state.shape[0], dtype=state.dtype, device=state.device)
        for horizon_idx in range(max(args.horizon, 1)):
            predicted_delta = transition_model(torch.cat([rollout_state, rollout_action, context], dim=1))
            rollout_state = (rollout_state + predicted_delta).clamp(-5.0, 5.0)
            total_score = total_score + walker_velocity_recovery_score(
                rollout_state,
                rollout_action,
                target_velocity=args.velocity_target,
                stall_weight=args.stall_weight,
                upright_weight=args.upright_weight,
                action_weight=args.action_penalty_weight,
            )
            if horizon_idx == max(args.horizon, 1) - 1:
                total_score = total_score + args.value_score_weight * g_value(
                    rollout_state,
                    policy_forward(actor, rollout_state, context) * score_scale,
                ).reshape(-1)
            if horizon_idx < max(args.horizon, 1) - 1:
                rollout_action = policy_forward(actor, rollout_state, context)
        trust_loss = F.mse_loss(settled_action, base_action)
        final_loss = -total_score.mean() + args.policy_trust_coef * trust_loss
        opt.zero_grad()
        final_loss.backward()
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_([action_activity], args.grad_clip)
        opt.step()
        with torch.no_grad():
            action_activity.clamp_(low, high)
    settled = torch.maximum(torch.minimum(action_activity.detach(), high), low)
    return settled, final_loss.detach()


def settle_action_through_g(
    *,
    actor: ContinuousActor | ContextualContinuousActor | LinearContextualContinuousActor,
    g_value: nn.Module,
    state: torch.Tensor,
    context: torch.Tensor,
    action_scale_after: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    base_action = policy_forward(actor, state, context).detach()
    action_activity = nn.Parameter(base_action.clone())
    opt = torch.optim.SGD([action_activity], lr=args.action_settle_lr)
    low = torch.as_tensor(action_low, dtype=torch.float32, device=state.device)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=state.device)
    score_scale = torch.as_tensor(action_scale_after, dtype=torch.float32, device=state.device)

    final_loss = torch.tensor(0.0, dtype=torch.float32, device=state.device)
    for _settle_step in range(max(args.action_settle_steps, 1)):
        settled_action = torch.maximum(torch.minimum(action_activity, high), low)
        trust_loss = F.mse_loss(settled_action, base_action)
        final_loss = -g_value(state, settled_action * score_scale).mean() + args.policy_trust_coef * trust_loss
        opt.zero_grad()
        final_loss.backward()
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_([action_activity], args.grad_clip)
        opt.step()
        with torch.no_grad():
            action_activity.clamp_(low, high)
    settled = torch.maximum(torch.minimum(action_activity.detach(), high), low)
    return settled, final_loss.detach()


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


def int_list_arg(spec: str) -> set[int]:
    if not str(spec).strip():
        return set()
    return {int(part.strip()) for part in str(spec).split(",") if part.strip()}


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


def load_recovery_policy(policy_path: Path, device: torch.device):
    policy = policy_path if policy_path.is_absolute() else ROOT / policy_path
    checkpoint = torch.load(policy, map_location=device, weights_only=False)
    env_id = str(checkpoint["env_id"])
    obs_dim = int(checkpoint["obs_dim"])
    hidden = int(checkpoint["hidden"])
    probe = gym.make(env_id)
    action_low = np.asarray(probe.action_space.low, dtype=np.float32)
    action_high = np.asarray(probe.action_space.high, dtype=np.float32)
    obs_scale = obs_scale_for(probe.observation_space)
    probe.close()
    actor = ContinuousActor(obs_dim, hidden, action_low, action_high).to(device)
    state = checkpoint["actor_state_dict"]
    if any(key.startswith("mean.") for key in state):
        converted = {"center": state["center"], "radius": state["radius"]}
        for key, value in state.items():
            if key.startswith("mean."):
                converted["net." + key[len("mean.") :]] = value
        state = converted
    actor.load_state_dict(state)
    actor.eval()
    obs_norm = load_running_norm(checkpoint.get("obs_norm"), obs_dim)
    return policy, env_id, actor, obs_norm, obs_scale, action_low, action_high


def rollout_recovery_actor(
    actor: ContinuousActor,
    *,
    env_id: str,
    obs_scale: np.ndarray,
    obs_norm: RunningNorm | None,
    action_low: np.ndarray,
    action_high: np.ndarray,
    action_scale: np.ndarray,
    action_remap: np.ndarray,
    seed: int,
    steps: int,
    device: torch.device,
    sensor_noise: float = 0.0,
    sensor_filter_alpha: float = 0.0,
) -> tuple[float, int]:
    env = gym.make(env_id)
    obs, _info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    filtered = None
    total = 0.0
    length = 0
    for _step in range(steps):
        encoded = encode_obs(np.asarray(obs, dtype=np.float32), obs_scale)
        if obs_norm is not None:
            encoded = obs_norm.normalize(encoded)
        if sensor_noise > 0.0:
            encoded = encoded + rng.normal(0.0, sensor_noise, size=encoded.shape).astype(np.float32)
        if sensor_filter_alpha > 0.0:
            filtered = encoded if filtered is None else sensor_filter_alpha * filtered + (1.0 - sensor_filter_alpha) * encoded
            encoded = np.asarray(filtered, dtype=np.float32)
        with torch.no_grad():
            action = actor(torch.as_tensor(encoded[None, :], dtype=torch.float32, device=device))
        raw = action.detach().cpu().numpy()[0].astype(np.float32)
        remapped = np.clip(raw * action_remap, action_low, action_high)
        obs, reward, terminated, truncated, _info = env.step((remapped * action_scale).astype(np.float32))
        total += float(reward)
        length += 1
        if terminated or truncated:
            break
    env.close()
    return total, length


def write_payload_json(payload: dict[str, object], path: Path | None) -> None:
    if path is None:
        return
    out = path if path.is_absolute() else ROOT / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")


def write_rows_csv(rows: list[dict[str, object]], path: Path | None) -> None:
    if path is None:
        return
    out = path if path.is_absolute() else ROOT / path
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with out.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_recovery_actor_eval(args: argparse.Namespace, device: torch.device) -> int:
    if args.load_policy is None:
        raise SystemExit("--recovery-actor-eval requires --load-policy")
    policy, env_id, actor, obs_norm, obs_scale, action_low, action_high = load_recovery_policy(args.load_policy, device)
    action_dim = int(action_low.shape[0])
    action_scale = vector_arg(args.action_scale_after, action_dim, "--action-scale-after")
    action_remap = vector_arg(args.action_remap_after, action_dim, "--action-remap-after")
    returns = []
    lengths = []
    for episode in range(args.eval_episodes):
        ret, length = rollout_recovery_actor(
            actor,
            env_id=env_id,
            obs_scale=obs_scale,
            obs_norm=obs_norm,
            action_low=action_low,
            action_high=action_high,
            action_scale=action_scale,
            action_remap=action_remap,
            seed=args.seed + episode,
            steps=args.steps,
            device=device,
            sensor_noise=args.sensor_noise_after,
            sensor_filter_alpha=args.sensor_filter_alpha,
        )
        returns.append(ret)
        lengths.append(length)
    summary = {
        "mode": "recovery_actor_eval",
        "policy": str(policy),
        "env_id": env_id,
        "action_scale": args.action_scale_after,
        "action_remap": args.action_remap_after,
        "episodes": args.eval_episodes,
        "steps": args.steps,
        "seed": args.seed,
        "mean_return": float(np.mean(returns)),
        "best_return": float(np.max(returns)),
        "worst_return": float(np.min(returns)),
        "mean_length": float(np.mean(lengths)),
        "returns": returns,
    }
    write_payload_json(summary, args.out_json)
    print(json.dumps(summary, indent=2))
    return 0


def run_remap_recovery_experiment(args: argparse.Namespace, device: torch.device) -> int:
    if args.load_policy is None:
        raise SystemExit("--remap-recovery requires --load-policy")
    if not (0.0 < args.elite_frac <= 1.0):
        raise SystemExit("--elite-frac must be in (0, 1]")
    policy, env_id, actor, obs_norm, obs_scale, action_low, action_high = load_recovery_policy(args.load_policy, device)
    action_dim = int(action_low.shape[0])
    damage_scale = vector_arg(args.action_scale_after, action_dim, "--action-scale-after")
    adapt_mask = vector_arg(args.adapt_mask, action_dim, "--adapt-mask") > 0.0
    identity = np.ones(action_dim, dtype=np.float32)
    rows: list[dict[str, object]] = []
    clean_returns = []
    for episode in range(args.clean_episodes):
        ret, length = rollout_recovery_actor(
            actor,
            env_id=env_id,
            obs_scale=obs_scale,
            obs_norm=obs_norm,
            action_low=action_low,
            action_high=action_high,
            action_scale=identity,
            action_remap=identity,
            seed=args.seed + episode,
            steps=args.steps,
            device=device,
        )
        clean_returns.append(ret)
        rows.append({"phase": "clean", "episode": episode, "return": ret, "length": length, "gain_mean": 1.0, "sigma": 0.0, "gain_vector": ""})
    rng = np.random.default_rng(args.seed + 12345)
    gain_mean = np.full(action_dim, args.init_gain, dtype=np.float32)
    gain_mean[~adapt_mask] = 1.0
    sigma = float(args.policy_perturb_sigma)
    best_return = -np.inf
    best_gain = gain_mean.copy()
    samples_to_threshold = None
    post_returns = []
    for episode in range(args.adapt_episodes):
        candidates = [gain_mean.copy(), best_gain.copy()]
        while len(candidates) < args.policy_perturb_candidates:
            candidate = gain_mean.copy()
            noise = rng.normal(0.0, sigma, size=action_dim).astype(np.float32)
            candidate[adapt_mask] = candidate[adapt_mask] + noise[adapt_mask]
            candidate = np.clip(candidate, args.gain_min, args.gain_max)
            candidate[~adapt_mask] = 1.0
            candidates.append(candidate)
        scored = []
        for idx, candidate in enumerate(candidates):
            ret, length = rollout_recovery_actor(
                actor,
                env_id=env_id,
                obs_scale=obs_scale,
                obs_norm=obs_norm,
                action_low=action_low,
                action_high=action_high,
                action_scale=damage_scale,
                action_remap=candidate,
                seed=args.seed + 10000 + episode * args.policy_perturb_candidates + idx,
                steps=args.steps,
                device=device,
            )
            scored.append((ret, length, candidate))
            if ret > best_return:
                best_return = ret
                best_gain = candidate.copy()
        scored.sort(key=lambda item: item[0], reverse=True)
        elite_count = max(1, int(round(args.policy_perturb_candidates * args.elite_frac)))
        elites = np.stack([item[2] for item in scored[:elite_count]], axis=0)
        gain_mean[adapt_mask] = np.mean(elites[:, adapt_mask], axis=0)
        gain_mean[~adapt_mask] = 1.0
        sigma *= args.sigma_decay
        chosen_return, chosen_length, chosen_gain = scored[0]
        post_returns.append(chosen_return)
        if samples_to_threshold is None and chosen_return >= args.solved_return:
            samples_to_threshold = episode + 1
        rows.append(
            {
                "phase": "adapt",
                "episode": episode,
                "return": chosen_return,
                "length": chosen_length,
                "gain_mean": float(np.mean(chosen_gain[adapt_mask])) if np.any(adapt_mask) else 1.0,
                "sigma": sigma,
                "gain_vector": ",".join(f"{x:.4f}" for x in chosen_gain),
            }
        )
    final_window = post_returns[-min(5, len(post_returns)) :] if post_returns else []
    summary = {
        "mode": "remap_recovery",
        "env_id": env_id,
        "policy": str(policy),
        "damage_scale": args.action_scale_after,
        "adapt_mask": args.adapt_mask,
        "threshold": args.solved_return,
        "clean_mean_return": float(np.mean(clean_returns)) if clean_returns else None,
        "post_initial_return": float(post_returns[0]) if post_returns else None,
        "post_final_mean_return": float(np.mean(final_window)) if final_window else None,
        "best_return": float(best_return),
        "best_gain": best_gain.astype(float).tolist(),
        "samples_to_threshold_episodes": samples_to_threshold,
        "status": "pass" if final_window and float(np.mean(final_window)) >= args.solved_return else "fail",
        "rows": rows,
    }
    write_rows_csv(rows, args.out_csv)
    write_payload_json(summary, args.out_json)
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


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


def recovered_linear_layers(actor: ContinuousActor) -> list[nn.Linear]:
    return [layer for layer in actor.net.net if isinstance(layer, nn.Linear)]


def apply_recovered_masks(actor: ContinuousActor, masks: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for layer, mask in zip(recovered_linear_layers(actor), masks):
            layer.weight.mul_(mask)


def deterministic_actor_state_dict(actor_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(key.startswith("mean.") for key in actor_state):
        return actor_state
    return {
        key.replace("mean.", "net.", 1): value
        for key, value in actor_state.items()
        if key.startswith("mean.")
    }


def collect_recovery_teacher_data(
    env_id: str,
    teacher: ContinuousActor | StochasticContinuousActor,
    obs_scale: np.ndarray,
    *,
    obs_norm: RunningNorm | None,
    samples: int,
    steps: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    env = gym.make(env_id)
    obs, _info = env.reset(seed=seed)
    teacher.eval()
    for idx in range(samples):
        encoded = encode_obs(np.asarray(obs, dtype=np.float64), obs_scale)
        if obs_norm is not None:
            encoded = obs_norm.normalize(encoded)
        with torch.no_grad():
            action = teacher(torch.as_tensor(encoded[None, :], dtype=torch.float32, device=device)).detach().cpu().numpy()[0]
        states.append(encoded.astype(np.float32))
        actions.append(action.astype(np.float32))
        obs, _reward, terminated, truncated, _info = env.step(action.astype(np.float32))
        if terminated or truncated or ((idx + 1) % max(steps, 1) == 0):
            obs, _info = env.reset(seed=seed + idx + 1)
    env.close()
    return np.stack(states), np.stack(actions)


def export_recovered_artifact(template: Path, out: Path, actor: ContinuousActor, degree: int, summary: dict[str, object]) -> None:
    with np.load(template, allow_pickle=True) as data:
        payload = {key: np.asarray(data[key]) for key in data.files if key != "meta_json"}
        meta = json.loads(str(data["meta_json"].item()))
    layers = recovered_linear_layers(actor)
    widths = [int(layers[0].in_features)] + [int(layer.out_features) for layer in layers]
    meta["roles"]["policy"]["widths"] = widths
    meta["roles"]["policy"]["source"] = "recovered_sparse_source_policy_distill"
    meta["roles"]["policy"]["local_projection"] = True
    meta["locality"] = {"enabled": True, "degree": degree}
    meta["recovery"] = summary
    for idx, layer in enumerate(layers):
        weight = layer.weight.detach().cpu().numpy().T.astype(np.float64)
        bias = layer.bias.detach().cpu().numpy().astype(np.float64)
        mask = artifact_mask(widths[idx], widths[idx + 1], degree)
        payload[f"policy_W{idx}"] = (weight * mask).astype(np.float64)
        payload[f"policy_b{idx}"] = bias
        payload[f"policy_mask{idx}"] = mask
    payload["meta_json"] = np.asarray(json.dumps(meta, indent=2))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload)


def run_recover_local_policy(args: argparse.Namespace, device: torch.device) -> int:
    if args.load_policy is None or args.template_artifact is None or args.save_policy is None or args.export_artifact is None:
        raise SystemExit("--recover-local-policy requires --load-policy, --template-artifact, --save-policy, and --export-artifact")
    teacher_path = args.load_policy if args.load_policy.is_absolute() else ROOT / args.load_policy
    template = args.template_artifact if args.template_artifact.is_absolute() else ROOT / args.template_artifact
    out_policy = args.save_policy if args.save_policy.is_absolute() else ROOT / args.save_policy
    out_artifact = args.export_artifact if args.export_artifact.is_absolute() else ROOT / args.export_artifact
    checkpoint = torch.load(teacher_path, map_location=device, weights_only=False)
    env_id = str(checkpoint["env_id"])
    obs_dim = int(checkpoint["obs_dim"])
    action_dim = int(checkpoint["action_dim"])
    hidden = int(checkpoint["hidden"])
    env_probe = gym.make(env_id)
    action_low = np.asarray(env_probe.action_space.low, dtype=np.float32)
    action_high = np.asarray(env_probe.action_space.high, dtype=np.float32)
    obs_scale = obs_scale_for(env_probe.observation_space)
    env_probe.close()
    actor_state = checkpoint["actor_state_dict"]
    is_stochastic = any(key.startswith("mean.") for key in actor_state)
    teacher_cls = StochasticContinuousActor if is_stochastic else ContinuousActor
    teacher = teacher_cls(obs_dim, hidden, action_low, action_high).to(device)
    teacher.load_state_dict(actor_state)
    teacher.eval()
    student = ContinuousActor(obs_dim, hidden, action_low, action_high).to(device)
    obs_norm = load_running_norm(checkpoint.get("obs_norm"), obs_dim)
    student.load_state_dict(deterministic_actor_state_dict(actor_state), strict=not is_stochastic)
    masks = [
        torch.as_tensor(artifact_mask(layer.in_features, layer.out_features, args.artifact_degree), dtype=torch.float32, device=device).T
        for layer in recovered_linear_layers(student)
    ]
    apply_recovered_masks(student, masks)
    states_np, actions_np = collect_recovery_teacher_data(
        env_id,
        teacher,
        obs_scale,
        obs_norm=obs_norm,
        samples=args.distill_samples,
        steps=args.steps,
        seed=args.seed + 1000,
        device=device,
    )
    states = torch.as_tensor(states_np, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions_np, dtype=torch.float32, device=device)
    opt = torch.optim.Adam(student.parameters(), lr=args.distill_lr)
    losses: list[float] = []
    batch = min(args.batch_size, states.shape[0])
    for _epoch in range(args.distill_epochs):
        order = torch.randperm(states.shape[0], device=device)
        for start in range(0, states.shape[0], batch):
            idx = order[start : start + batch]
            pred = student(states[idx])
            loss = F.mse_loss(pred, actions[idx])
            opt.zero_grad()
            loss.backward()
            for layer, mask in zip(recovered_linear_layers(student), masks):
                layer.weight.grad.mul_(mask)
            opt.step()
            apply_recovered_masks(student, masks)
            losses.append(float(loss.detach().cpu()))
    evaluation = evaluate_continuous(
        env_id,
        student,
        obs_scale,
        obs_norm=obs_norm,
        episodes=args.eval_episodes,
        steps=args.steps,
        seed=args.seed + 2000,
        device=device,
    )
    summary = {
        "status": "pass" if evaluation["mean_return"] >= args.solved_return else "fail",
        "env_id": env_id,
        "teacher_policy": str(teacher_path),
        "template_artifact": str(template),
        "out_policy": str(out_policy),
        "out_artifact": str(out_artifact),
        "degree": args.artifact_degree,
        "samples": args.distill_samples,
        "epochs": args.distill_epochs,
        "threshold": args.solved_return,
        "teacher_actor_type": "stochastic" if is_stochastic else "continuous",
        "final_distill_loss": losses[-1] if losses else None,
        "mean_distill_loss": float(np.mean(losses)) if losses else None,
        "eval": evaluation,
    }
    out_policy.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "env_id": env_id,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden": hidden,
            "normalize_obs": False,
            "obs_norm": checkpoint.get("obs_norm"),
            "actor_state_dict": student.state_dict(),
            "teacher_policy": str(teacher_path),
            "local_recovery": summary,
        },
        out_policy,
    )
    export_recovered_artifact(template, out_artifact, student, args.artifact_degree, summary)
    write_payload_json(summary, args.out_json)
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


def parse_phase_steps(spec: str) -> list[int]:
    values = [int(part.strip()) for part in str(spec).split(",") if part.strip()]
    if len(values) != 3:
        raise SystemExit("--phase-steps must have three comma-separated integers")
    if any(value < 0 for value in values):
        raise SystemExit("--phase-steps must be nonnegative")
    return values


def annotate_rgb_frame(frame: np.ndarray, text: str) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return frame
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    lines = text.split("\n")
    box_h = 18 * len(lines) + 10
    draw.rectangle([0, 0, img.width, box_h], fill=(255, 255, 255))
    for idx, line in enumerate(lines):
        draw.text((8, 8 + idx * 18), line, fill=(0, 0, 0))
    return np.asarray(img)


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


def render_policy_phase_rgb(args: argparse.Namespace) -> int:
    if args.load_policy is None or args.render_out is None:
        raise SystemExit("--render-policy-phase requires --load-policy and --render-out")
    import imageio.v2 as imageio

    policy_path = args.load_policy if args.load_policy.is_absolute() else ROOT / args.load_policy
    out = None if args.render_out is None else (args.render_out if args.render_out.is_absolute() else ROOT / args.render_out)
    phase_steps = parse_phase_steps(args.phase_steps)
    checkpoint = torch.load(policy_path, map_location="cpu", weights_only=False)
    env_id = str(checkpoint["env_id"])
    obs_dim = int(checkpoint["obs_dim"])
    action_dim = int(checkpoint["action_dim"])
    hidden = int(checkpoint["hidden"])
    env = gym.make(env_id, render_mode="rgb_array", width=args.width, height=args.height)
    action_low = np.asarray(env.action_space.low, dtype=np.float32)
    action_high = np.asarray(env.action_space.high, dtype=np.float32)
    obs_scale = obs_scale_for(env.observation_space)
    damage_scale_vec = vector_arg(args.action_scale_after, int(action_low.shape[0]), "--action-scale-after")
    recovery_remap_vec = vector_arg(args.action_remap_after, int(action_low.shape[0]), "--action-remap-after")
    obs_norm = load_running_norm(checkpoint.get("obs_norm"), obs_dim) if checkpoint.get("normalize_obs") else None
    actor = ContinuousActor(obs_dim, hidden, action_low, action_high)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()
    phases = [
        ("CLEAN", np.ones(action_dim, dtype=np.float32), np.ones(action_dim, dtype=np.float32)),
        ("DAMAGE ON", damage_scale_vec, np.ones(action_dim, dtype=np.float32)),
        ("RECOVERY ON", damage_scale_vec, recovery_remap_vec),
    ]
    obs, _info = env.reset(seed=args.seed)
    frames: list[np.ndarray] = []
    phase_returns = [0.0, 0.0, 0.0]
    global_step = 0
    terminated_early = False
    for phase_idx, (label, scale_vec, remap_vec) in enumerate(phases):
        for _phase_step in range(phase_steps[phase_idx]):
            if global_step % max(args.every, 1) == 0:
                t_s = global_step * 0.008
                frame = env.render()
                frames.append(annotate_rgb_frame(frame, f"{label}\ncontrol step {global_step}  sim time {t_s:.3f}s"))
            encoded = encode_obs(np.asarray(obs, dtype=np.float64), obs_scale)
            if obs_norm is not None:
                encoded = obs_norm.normalize(encoded)
            with torch.no_grad():
                action = actor(torch.as_tensor(encoded[None, :], dtype=torch.float32)).detach().cpu().numpy()[0]
            remapped = np.clip(action * remap_vec, action_low, action_high)
            obs, reward, terminated, truncated, _info = env.step(np.asarray(remapped * scale_vec, dtype=np.float32))
            phase_returns[phase_idx] += float(reward)
            global_step += 1
            if terminated or truncated:
                t_s = global_step * 0.008
                frame = env.render()
                frames.append(annotate_rgb_frame(frame, f"{label} TERMINATED\ncontrol step {global_step}  sim time {t_s:.3f}s"))
                terminated_early = True
                break
        if terminated_early:
            break
    env.close()
    if not frames:
        raise SystemExit("no RGB frames rendered")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimsave(out, frames, fps=args.fps, macro_block_size=1)
    except Exception:
        with tempfile.TemporaryDirectory(prefix="mujoco_rgb_frames_") as tmpdir:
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
                    str(args.fps),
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
    summary = {
        "mode": "render_policy_phase",
        "out": None if out is None else str(out),
        "source": str(policy_path),
        "env_id": env_id,
        "frames": len(frames),
        "fps": args.fps,
        "duration_s": len(frames) / max(args.fps, 1),
        "control_dt_s": 0.008,
        "damage_step": phase_steps[0],
        "damage_sim_time_s": phase_steps[0] * 0.008,
        "recovery_step": phase_steps[0] + phase_steps[1],
        "recovery_sim_time_s": (phase_steps[0] + phase_steps[1]) * 0.008,
        "phase_returns": phase_returns,
        "total_return": float(sum(phase_returns)),
        "terminated_early": terminated_early,
    }
    write_payload_json(summary, args.out_json)
    print(json.dumps(summary, indent=2))
    return 0


def render_continuous_recovery_rgb(args: argparse.Namespace, device: torch.device) -> int:
    if args.load_policy is None or args.load_g is None:
        raise SystemExit("--continuous-recovery-render requires --load-g and --load-policy")
    if args.render_out is None and not args.continuous_recovery_telemetry_only:
        raise SystemExit("--continuous-recovery-render requires --render-out unless --continuous-recovery-telemetry-only is set")
    if args.damage_context_dim <= 0:
        raise SystemExit("--continuous-recovery-render requires --damage-context-dim > 0")
    if args.robustness_policy_update != "local_perturb_g":
        raise SystemExit("--continuous-recovery-render currently supports --robustness-policy-update local_perturb_g")
    if args.robustness_transition_model != "state_delta":
        raise SystemExit("--continuous-recovery-render currently supports --robustness-transition-model state_delta")

    out = args.render_out if args.render_out.is_absolute() else ROOT / args.render_out
    phase_steps = parse_phase_steps(args.phase_steps)
    clean_steps, damage_only_steps, recovery_steps = phase_steps
    total_steps = clean_steps + damage_only_steps + recovery_steps

    env_id, action_low, action_high, obs_dim, action_dim, hidden, obs_norm, g_value = load_g_checkpoint(args, device)
    try:
        make_kwargs = {
            "max_episode_steps": total_steps,
            "terminate_when_unhealthy": False,
        }
        if not args.continuous_recovery_telemetry_only:
            make_kwargs.update({"render_mode": "rgb_array", "width": args.width, "height": args.height})
        env = gym.make(env_id, **make_kwargs)
        termination_disabled = True
    except TypeError:
        if args.continuous_recovery_telemetry_only:
            env = gym.make(env_id, max_episode_steps=total_steps)
        else:
            env = gym.make(env_id, render_mode="rgb_array", width=args.width, height=args.height, max_episode_steps=total_steps)
        termination_disabled = False
    obs_scale = obs_scale_for(env.observation_space)
    action_scale_after = parse_action_scale(args.action_scale_after, action_dim)
    push_force = np.asarray([float(part) for part in args.push_force.split(",")], dtype=np.float64)
    if push_force.shape != (6,):
        raise SystemExit("--push-force must contain 6 comma-separated numbers: fx,fy,fz,tx,ty,tz")
    push_body_id: int | None = None
    if args.push_start_step >= 0 and args.push_duration_steps > 0 and np.any(push_force != 0.0):
        try:
            push_body_id = int(env.unwrapped.model.body(args.push_body).id)
        except KeyError as exc:
            raise SystemExit(f"unknown MuJoCo body for --push-body: {args.push_body}") from exc

    base_actor = load_actor_checkpoint(
        args.load_policy,
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden=hidden,
        action_low=action_low,
        action_high=action_high,
        device=device,
    )
    for parameter in base_actor.parameters():
        parameter.requires_grad_(args.online_base_policy_plasticity)
    if args.always_online_predictive_engine:
        actor = RecurrentPredictiveController(
            base_actor,
            state_dim=obs_dim,
            action_dim=action_dim,
            context_dim=args.damage_context_dim,
            hidden=hidden,
            recurrent_dim=args.predictive_state_dim,
            residual_scale=args.context_policy_residual_scale,
        ).to(device)
    elif args.context_policy_linear:
        actor = LinearContextualContinuousActor(
            base_actor,
            context_dim=args.damage_context_dim,
            residual_scale=args.context_policy_residual_scale,
        ).to(device)
    else:
        actor = ContextualContinuousActor(
            base_actor,
            context_dim=args.damage_context_dim,
            hidden=hidden,
            residual_scale=args.context_policy_residual_scale,
        ).to(device)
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
    context_dim = args.damage_context_dim
    transition_model = MLP(obs_dim + action_dim + context_dim, hidden, obs_dim).to(device)
    damage_context = nn.Parameter(torch.zeros(1, context_dim, device=device))
    model_parameters = list(encoder.parameters()) + list(decoder.parameters()) + list(transition_model.parameters())
    all_model_parameters = model_parameters + [damage_context]
    model_opt = torch.optim.Adam(model_parameters, lr=args.lr_model)
    context_opt = torch.optim.Adam([damage_context], lr=args.lr_context)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_policy)
    for parameter in g_value.parameters():
        parameter.requires_grad_(args.online_g_update)
    g_opt = torch.optim.Adam(g_value.parameters(), lr=args.lr_value) if args.online_g_update else None

    obs, _info = env.reset(seed=args.seed)
    frames: list[np.ndarray] = []
    step_rows: list[dict[str, object]] = []
    rewards: list[float] = []
    transition_losses: list[float] = []
    reconstruction_losses: list[float] = []
    policy_losses: list[float] = []
    g_losses: list[float] = []
    terminated_step: int | None = None
    recovery_locked = False
    bandit_baseline = 0.0
    bandit_baseline_ready = False
    last_forward_velocity = args.velocity_target
    actor_eligibility = {
        name: torch.zeros_like(parameter, device=device)
        for name, parameter in actor.named_parameters()
        if parameter.requires_grad
    }
    online_velocity_window: list[float] = []
    best_online_velocity_window: float | None = None
    best_actor_state: dict[str, torch.Tensor] | None = None
    best_context_state: torch.Tensor | None = None
    guard_rollbacks = 0
    recurrent_state: torch.Tensor | None = None
    prev_prediction_error: torch.Tensor | None = None
    prev_action_for_recurrent: torch.Tensor | None = None
    x0 = float(env.unwrapped.data.qpos[0])
    prev_x = x0

    for step in range(total_steps):
        perturbed = step >= clean_steps
        policy_plastic = (
            (
                step >= clean_steps + damage_only_steps
                or (args.predictive_clean_policy_update and args.always_online_predictive_engine and step < clean_steps)
            )
            and not recovery_locked
        )
        if step < clean_steps:
            phase_label = "CLEAN - single continuous rollout"
            phase_name = "clean"
        elif step < clean_steps + damage_only_steps:
            phase_label = "DAMAGE ON - no policy plasticity"
            phase_name = "damage_no_plasticity"
        elif recovery_locked:
            phase_label = "RECOVERED / PLASTICITY LOCKED"
            phase_name = "recovered_locked"
        else:
            phase_label = "ONLINE LATENT-CONTEXT RECOVERY"
            phase_name = "online_recovery"

        encoded = encode_obs(obs, obs_scale)
        if obs_norm is not None:
            encoded = obs_norm.normalize(encoded)
        state = torch.as_tensor(encoded[None, :], dtype=torch.float32, device=device)
        context_for_step = damage_context if perturbed else None
        if isinstance(actor, RecurrentPredictiveController) and recurrent_state is None:
            recurrent_state = actor.initial_state(state.shape[0], device, state.dtype)
            prev_prediction_error = torch.zeros_like(state)
            prev_action_for_recurrent = torch.zeros(state.shape[0], action_dim, dtype=state.dtype, device=device)
        if (
            isinstance(actor, RecurrentPredictiveController)
            and prev_prediction_error is not None
            and prev_action_for_recurrent is not None
        ):
            recurrent_context = context_for_step if context_for_step is not None else torch.zeros(
                state.shape[0],
                context_dim,
                dtype=state.dtype,
                device=device,
            )
            recurrent_state = actor.update_recurrent(
                recurrent_state.detach(),
                state,
                prev_action_for_recurrent,
                prev_prediction_error,
                recurrent_context,
            )
        if not args.continuous_recovery_telemetry_only and step % max(args.every, 1) == 0:
            context_norm = float(damage_context.detach().norm().cpu())
            x_now = float(env.unwrapped.data.qpos[0])
            dx_now = x_now - x0
            v_now = (x_now - prev_x) / 0.008 if step > 0 else 0.0
            caption = (
                f"{phase_label}\n"
                f"step {step}/{total_steps}  return {sum(rewards):.1f}\n"
                f"x displacement {dx_now:.2f} m  forward velocity {v_now:.2f} m/s\n"
                f"damage second leg 65% after step {clean_steps}; no reset cuts\n"
                f"context norm {context_norm:.2f}  remap [1,1,1,1,1,1]"
            )
            frames.append(annotate_rgb_frame(env.render(), caption))

        bandit_action_tensor: torch.Tensor | None = None
        bandit_executed_tensor: torch.Tensor | None = None
        action_inference_target: torch.Tensor | None = None
        action_settle_loss_value: torch.Tensor | None = None
        proposed_action_for_blend: torch.Tensor | None = None
        if policy_plastic and args.online_policy_objective == "settled_action_g":
            action_inference_target, action_settle_loss_value = settle_action_through_g(
                actor=actor,
                g_value=g_value,
                state=state,
                context=damage_context,
                action_scale_after=action_scale_after,
                action_low=action_low,
                action_high=action_high,
                args=args,
            )
            action = action_inference_target.detach().cpu().numpy()[0].astype(np.float32)
        elif policy_plastic and args.online_policy_objective == "settled_action_velocity_g":
            action_inference_target, action_settle_loss_value = settle_action_through_world_model(
                actor=actor,
                transition_model=transition_model,
                g_value=g_value,
                state=state,
                context=damage_context,
                action_scale_after=action_scale_after,
                action_low=action_low,
                action_high=action_high,
                args=args,
            )
            action = action_inference_target.detach().cpu().numpy()[0].astype(np.float32)
        elif policy_plastic and args.online_policy_objective == "action_inference_velocity":
            with torch.no_grad():
                proposed_action = policy_forward(actor, state, context_for_step, recurrent_state=recurrent_state)
                proposed_action_for_blend = proposed_action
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
                tiled_context = damage_context.expand(tiled_state.shape[0], -1)
                predicted_delta = transition_model(torch.cat([tiled_state, flat_candidates, tiled_context], dim=1))
                rollout_state = (tiled_state + predicted_delta).clamp(-5.0, 5.0)
                rollout_scores = walker_velocity_recovery_score(
                    rollout_state,
                    flat_candidates,
                    target_velocity=args.velocity_target,
                    stall_weight=args.stall_weight,
                    upright_weight=args.upright_weight,
                    action_weight=args.action_penalty_weight,
                )
                for _horizon_step in range(max(args.horizon - 1, 0)):
                    rollout_action = policy_forward(actor, rollout_state, damage_context)
                    rollout_delta = transition_model(torch.cat([rollout_state, rollout_action, tiled_context], dim=1))
                    rollout_state = (rollout_state + rollout_delta).clamp(-5.0, 5.0)
                    rollout_scores = rollout_scores + walker_velocity_recovery_score(
                        rollout_state,
                        rollout_action,
                        target_velocity=args.velocity_target,
                        stall_weight=args.stall_weight,
                        upright_weight=args.upright_weight,
                        action_weight=args.action_penalty_weight,
                    )
                scores = rollout_scores.reshape(proposed_action.shape[0], args.policy_perturb_candidates)
                best_idx = torch.argmax(scores, dim=1)
                action_inference_target = candidates[torch.arange(proposed_action.shape[0], device=device), best_idx]
                blend_error = max(args.velocity_target - last_forward_velocity, 0.0)
                blend = min(
                    args.action_inference_blend_max,
                    args.action_inference_blend_min + args.action_inference_blend_gain * blend_error,
                )
                executed_action = (1.0 - blend) * proposed_action + blend * action_inference_target
                action = executed_action.detach().cpu().numpy()[0].astype(np.float32)
        elif policy_plastic and args.online_policy_objective == "action_sequence_inference_velocity":
            with torch.no_grad():
                proposed_action = policy_forward(actor, state, context_for_step, recurrent_state=recurrent_state)
                proposed_action_for_blend = proposed_action
                rollout_state = state.repeat_interleave(args.policy_perturb_candidates, dim=0)
                tiled_context = damage_context.expand(rollout_state.shape[0], -1)
                low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
                high = torch.as_tensor(action_high, dtype=torch.float32, device=device)
                total_scores = torch.zeros(rollout_state.shape[0], dtype=state.dtype, device=device)
                first_actions: torch.Tensor | None = None
                for _horizon_step in range(max(args.horizon, 1)):
                    center_action = policy_forward(actor, rollout_state, damage_context)
                    candidate_action = center_action + args.policy_perturb_sigma * torch.randn(
                        rollout_state.shape[0],
                        center_action.shape[1],
                        dtype=center_action.dtype,
                        device=device,
                    )
                    candidate_action = torch.maximum(torch.minimum(candidate_action, high), low)
                    if first_actions is None:
                        first_actions = candidate_action
                    predicted_delta = transition_model(torch.cat([rollout_state, candidate_action, tiled_context], dim=1))
                    rollout_state = (rollout_state + predicted_delta).clamp(-5.0, 5.0)
                    total_scores = total_scores + walker_velocity_recovery_score(
                        rollout_state,
                        candidate_action,
                        target_velocity=args.velocity_target,
                        stall_weight=args.stall_weight,
                        upright_weight=args.upright_weight,
                        action_weight=args.action_penalty_weight,
                    )
                assert first_actions is not None
                scores = total_scores.reshape(state.shape[0], args.policy_perturb_candidates)
                candidate_first_actions = first_actions.reshape(
                    state.shape[0],
                    args.policy_perturb_candidates,
                    action_dim,
                )
                best_idx = torch.argmax(scores, dim=1)
                action_inference_target = candidate_first_actions[
                    torch.arange(state.shape[0], device=device),
                    best_idx,
                ]
                blend_error = max(args.velocity_target - last_forward_velocity, 0.0)
                blend = min(
                    args.action_inference_blend_max,
                    args.action_inference_blend_min + args.action_inference_blend_gain * blend_error,
                )
                executed_action = (1.0 - blend) * proposed_action + blend * action_inference_target
                action = executed_action.detach().cpu().numpy()[0].astype(np.float32)
        elif policy_plastic and args.online_policy_objective in {
            "bandit_velocity",
            "eligibility_velocity",
        }:
            action_tensor = policy_forward(actor, state, context_for_step, recurrent_state=recurrent_state)
            clean_imitation_step = (
                args.online_policy_objective == "eligibility_velocity"
                and phase_name == "clean"
                and args.predictive_clean_policy_mode == "imitate_prior"
            )
            noise_sigma = args.bandit_action_sigma
            if args.adaptive_action_noise_gain > 0.0 and not clean_imitation_step:
                velocity_error = max(args.velocity_target - last_forward_velocity, 0.0)
                noise_sigma = min(
                    args.bandit_action_sigma + args.adaptive_action_noise_gain * velocity_error,
                    args.adaptive_action_noise_max,
                )
            noise = torch.zeros_like(action_tensor) if clean_imitation_step else noise_sigma * torch.randn_like(action_tensor)
            low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
            high = torch.as_tensor(action_high, dtype=torch.float32, device=device)
            executed_tensor = torch.maximum(torch.minimum(action_tensor + noise, high), low)
            bandit_action_tensor = action_tensor
            bandit_executed_tensor = executed_tensor.detach()
            action = executed_tensor.detach().cpu().numpy()[0].astype(np.float32)
        else:
            with torch.no_grad():
                action_tensor = policy_forward(actor, state, context_for_step, recurrent_state=recurrent_state)
            action = action_tensor.detach().cpu().numpy()[0].astype(np.float32)
        env_action = action * (action_scale_after if perturbed else 1.0)
        if push_body_id is not None:
            applying_push = args.push_start_step <= step < args.push_start_step + args.push_duration_steps
            env.unwrapped.data.xfrc_applied[:, :] = 0.0
            if applying_push:
                env.unwrapped.data.xfrc_applied[push_body_id, :] = push_force
        next_obs, reward, terminated, truncated, _info = env.step(env_action.astype(np.float32))
        x_after = float(env.unwrapped.data.qpos[0])
        forward_velocity = (x_after - prev_x) / 0.008
        prev_x = x_after
        last_forward_velocity = forward_velocity
        step_rows.append(
            {
                "step": step,
                "phase": phase_name,
                "reward": float(reward),
                "cum_return": float(sum(rewards) + float(reward)),
                "x": x_after,
                "x_displacement": x_after - x0,
                "forward_velocity": forward_velocity,
                "torso_height": float(next_obs[0]) if len(next_obs) > 0 else 0.0,
                "torso_angle": float(next_obs[1]) if len(next_obs) > 1 else 0.0,
                "torso_height_vel": float(next_obs[9]) if len(next_obs) > 9 else 0.0,
                "torso_ang_vel": float(next_obs[10]) if len(next_obs) > 10 else 0.0,
                "damage_context_norm": float(damage_context.detach().norm().cpu()),
                "recovery_locked": recovery_locked,
            }
        )
        next_encoded = encode_obs(next_obs, obs_scale)
        if obs_norm is not None:
            next_encoded = obs_norm.normalize(next_encoded)
        next_state = torch.as_tensor(next_encoded[None, :], dtype=torch.float32, device=device)
        action_for_model = torch.as_tensor(action[None, :], dtype=torch.float32, device=device)

        if not recovery_locked:
            for _update in range(max(args.model_updates_per_step, 1)):
                context_only_model_update = args.context_only_after_perturb and perturbed
                if context_only_model_update:
                    set_grad_enabled(encoder, False)
                    set_grad_enabled(decoder, False)
                    set_grad_enabled(transition_model, False)
                latent = encoder(state)
                reconstructed = decoder(latent)
                context_for_model = damage_context.expand(state.shape[0], -1) if perturbed else torch.zeros(
                    state.shape[0],
                    context_dim,
                    dtype=state.dtype,
                    device=device,
                )
                predicted_delta = transition_model(torch.cat([state, action_for_model, context_for_model], dim=1))
                transition_loss = F.smooth_l1_loss(predicted_delta, next_state - state)
                reconstruction_loss = F.smooth_l1_loss(reconstructed, state)
                context_loss = args.context_l2 * damage_context.pow(2).mean()
                model_loss = reconstruction_loss + transition_loss + context_loss
                model_opt.zero_grad()
                context_opt.zero_grad()
                model_loss.backward()
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(all_model_parameters, args.grad_clip)
                model_opt.step()
                context_opt.step()
                if args.context_clip > 0.0:
                    with torch.no_grad():
                        damage_context.clamp_(-args.context_clip, args.context_clip)
                if context_only_model_update:
                    set_grad_enabled(encoder, True)
                    set_grad_enabled(decoder, True)
                    set_grad_enabled(transition_model, True)
            transition_losses.append(float(transition_loss.detach().cpu()))
            reconstruction_losses.append(float(reconstruction_loss.detach().cpu()))
            if isinstance(actor, RecurrentPredictiveController):
                prev_prediction_error = (next_state - state - predicted_delta.detach()).detach()
                prev_action_for_recurrent = action_for_model.detach()

        if (
            policy_plastic
            and args.online_policy_objective == "bandit_velocity"
            and bandit_action_tensor is not None
            and bandit_executed_tensor is not None
        ):
            anchor_action = anchor_actor(state)
            if phase_name == "clean" and args.predictive_clean_policy_mode == "imitate_prior":
                policy_loss = F.mse_loss(bandit_action_tensor, anchor_action)
            else:
                online_score = continuous_recovery_preference_np(
                    next_obs,
                    action,
                    forward_velocity,
                    args,
                )
                if args.bandit_baseline_mode == "score_zero":
                    advantage = float(np.clip(online_score, -args.bandit_adv_clip, args.bandit_adv_clip))
                else:
                    if not bandit_baseline_ready:
                        bandit_baseline = online_score
                        bandit_baseline_ready = True
                    advantage = float(np.clip(online_score - bandit_baseline, -args.bandit_adv_clip, args.bandit_adv_clip))
                    bandit_baseline = (1.0 - args.bandit_baseline_lr) * bandit_baseline + args.bandit_baseline_lr * online_score
                policy_loss = (
                    torch.as_tensor(advantage, dtype=torch.float32, device=device)
                    * F.mse_loss(bandit_action_tensor, bandit_executed_tensor)
                    + args.policy_trust_coef * F.mse_loss(bandit_action_tensor, anchor_action)
                )
            actor_opt.zero_grad()
            policy_loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
            actor_opt.step()
            policy_losses.append(float(policy_loss.detach().cpu()))

        if (
            policy_plastic
            and args.online_policy_objective == "eligibility_velocity"
            and bandit_action_tensor is not None
            and bandit_executed_tensor is not None
        ):
            if phase_name == "clean" and args.predictive_clean_policy_mode == "imitate_prior":
                anchor_action = anchor_actor(state)
                policy_loss = F.mse_loss(bandit_action_tensor, anchor_action)
                actor_opt.zero_grad()
                policy_loss.backward()
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                actor_opt.step()
                policy_losses.append(float(policy_loss.detach().cpu()))
            else:
                online_score = continuous_recovery_preference_np(
                    next_obs,
                    action,
                    forward_velocity,
                    args,
                )
                if args.bandit_baseline_mode == "score_zero":
                    advantage = float(np.clip(online_score, -args.bandit_adv_clip, args.bandit_adv_clip))
                else:
                    if not bandit_baseline_ready:
                        bandit_baseline = online_score
                        bandit_baseline_ready = True
                    advantage = float(np.clip(online_score - bandit_baseline, -args.bandit_adv_clip, args.bandit_adv_clip))
                    bandit_baseline = (1.0 - args.bandit_baseline_lr) * bandit_baseline + args.bandit_baseline_lr * online_score
                if advantage > 0.0:
                    advantage *= args.eligibility_positive_scale
                sigma = max(args.bandit_action_sigma, 1e-6)
                log_prob = (
                    -0.5 * ((bandit_executed_tensor - bandit_action_tensor) / sigma).pow(2)
                    - math.log(sigma)
                    - 0.5 * math.log(2.0 * math.pi)
                ).sum(dim=1).mean()
                actor.zero_grad(set_to_none=True)
                log_prob.backward()
                with torch.no_grad():
                    for name, parameter in actor.named_parameters():
                        if not parameter.requires_grad or parameter.grad is None:
                            continue
                        trace = actor_eligibility[name]
                        trace.mul_(args.eligibility_decay).add_(parameter.grad)
                        parameter.add_(args.lr_policy * advantage * trace)
                    for trace in actor_eligibility.values():
                        trace.clamp_(-args.eligibility_clip, args.eligibility_clip)
                actor.zero_grad(set_to_none=True)
                policy_losses.append(float(-advantage * float(log_prob.detach().cpu())))

        if args.online_g_update and not recovery_locked:
            assert g_opt is not None
            effective_action = torch.as_tensor(
                (action * (action_scale_after if perturbed else 1.0))[None, :],
                dtype=torch.float32,
                device=device,
            )
            g_immediate_target = float(reward)
            if args.online_g_target == "recovery_score":
                g_immediate_target = continuous_recovery_preference_np(
                    next_obs,
                    action,
                    forward_velocity,
                    args,
                )
            with torch.no_grad():
                target = torch.as_tensor([g_immediate_target], dtype=torch.float32, device=device)
            g_pred = g_value(state, effective_action)
            g_loss = F.smooth_l1_loss(g_pred, target)
            g_opt.zero_grad()
            g_loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(g_value.parameters(), args.grad_clip)
            g_opt.step()
            g_losses.append(float(g_loss.detach().cpu()))

        if policy_plastic and args.online_policy_objective == "local_predictive_energy":
            for _update in range(max(args.policy_updates_per_step, 1)):
                proposed_action = policy_forward(actor, state, damage_context, recurrent_state=recurrent_state)
                context_for_policy_model = damage_context.expand(state.shape[0], -1)
                predicted_delta = transition_model(torch.cat([state, proposed_action, context_for_policy_model], dim=1))
                predicted_state = (state + predicted_delta).clamp(-5.0, 5.0)
                preference = continuous_recovery_preference_torch(
                    predicted_state,
                    proposed_action,
                    target_velocity=args.velocity_target,
                    height_target=args.height_target,
                    stall_weight=args.stall_weight,
                    upright_weight=args.upright_weight,
                    angle_weight=args.angle_weight,
                    height_velocity_weight=args.height_velocity_weight,
                    angular_velocity_weight=args.angular_velocity_weight,
                    joint_velocity_weight=args.joint_velocity_weight,
                    action_weight=args.action_penalty_weight,
                ).mean()
                anchor_action = anchor_actor(state)
                smooth_target = (
                    prev_action_for_recurrent
                    if prev_action_for_recurrent is not None
                    else anchor_action.detach()
                )
                model_error_energy = predicted_delta.pow(2).mean()
                policy_loss = (
                    -args.actor_loss_scale * preference
                    + args.policy_trust_coef * F.mse_loss(proposed_action, anchor_action)
                    + args.action_smoothness_weight * F.mse_loss(proposed_action, smooth_target.detach())
                    + args.prediction_energy_weight * model_error_energy
                )
                actor_opt.zero_grad()
                policy_loss.backward()
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                actor_opt.step()
                policy_losses.append(float(policy_loss.detach().cpu()))

        if (
            policy_plastic
            and args.online_policy_objective in {
                "action_inference_velocity",
                "action_sequence_inference_velocity",
                "settled_action_g",
                "settled_action_velocity_g",
            }
            and action_inference_target is not None
            and args.lr_policy > 0.0
        ):
            proposed_action = (
                proposed_action_for_blend
                if proposed_action_for_blend is not None
                else policy_forward(actor, state, damage_context, recurrent_state=recurrent_state)
            )
            anchor_action = anchor_actor(state)
            policy_loss = (
                args.actor_loss_scale * F.mse_loss(proposed_action, action_inference_target.detach())
                + args.policy_trust_coef * F.mse_loss(proposed_action, anchor_action)
            )
            if action_settle_loss_value is not None:
                policy_loss = policy_loss + 0.0 * action_settle_loss_value
            actor_opt.zero_grad()
            policy_loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
            actor_opt.step()
            policy_losses.append(float(policy_loss.detach().cpu()))

        if policy_plastic and args.online_policy_objective not in {
            "bandit_velocity",
            "eligibility_velocity",
            "action_inference_velocity",
            "action_sequence_inference_velocity",
            "settled_action_velocity_g",
            "settled_action_g",
            "local_predictive_energy",
        }:
            for _update in range(max(args.policy_updates_per_step, 1)):
                proposed_action = policy_forward(actor, state, damage_context, recurrent_state=recurrent_state)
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
                tiled_context = damage_context.expand(tiled_state.shape[0], -1)
                with torch.no_grad():
                    predicted_delta = transition_model(torch.cat([tiled_state, flat_candidates, tiled_context], dim=1))
                    predicted_state = (tiled_state + predicted_delta).clamp(-5.0, 5.0)
                    if args.online_policy_objective in {"walker_velocity", "walker_velocity_g"}:
                        rollout_state = predicted_state
                        rollout_scores = walker_velocity_recovery_score(
                            rollout_state,
                            flat_candidates,
                            target_velocity=args.velocity_target,
                            stall_weight=args.stall_weight,
                            upright_weight=args.upright_weight,
                            action_weight=args.action_penalty_weight,
                        )
                        for _horizon_step in range(max(args.horizon - 1, 0)):
                            rollout_action = policy_forward(actor, rollout_state, damage_context)
                            rollout_delta = transition_model(torch.cat([rollout_state, rollout_action, tiled_context], dim=1))
                            rollout_state = (rollout_state + rollout_delta).clamp(-5.0, 5.0)
                            rollout_scores = rollout_scores + walker_velocity_recovery_score(
                                rollout_state,
                                rollout_action,
                                target_velocity=args.velocity_target,
                                stall_weight=args.stall_weight,
                                upright_weight=args.upright_weight,
                                action_weight=args.action_penalty_weight,
                            )
                        if args.online_policy_objective == "walker_velocity_g":
                            predicted_action = policy_forward(actor, rollout_state, damage_context)
                            score_scale = torch.as_tensor(action_scale_after, dtype=torch.float32, device=device)
                            rollout_scores = rollout_scores + args.value_score_weight * g_value(
                                rollout_state,
                                predicted_action * score_scale,
                            )
                        scores = rollout_scores.reshape(proposed_action.shape[0], args.policy_perturb_candidates)
                    else:
                        predicted_action = policy_forward(actor, predicted_state, damage_context)
                        score_scale = torch.as_tensor(action_scale_after, dtype=torch.float32, device=device)
                        scores = g_value(predicted_state, predicted_action * score_scale).reshape(
                            proposed_action.shape[0],
                            args.policy_perturb_candidates,
                        )
                    best_idx = torch.argmax(scores, dim=1)
                    best_action = candidates[torch.arange(proposed_action.shape[0], device=device), best_idx]
                    anchor_action = anchor_actor(state)
                policy_loss = (
                    args.actor_loss_scale * F.mse_loss(proposed_action, best_action)
                    + args.policy_trust_coef * F.mse_loss(proposed_action, anchor_action)
                )
                actor_opt.zero_grad()
                policy_loss.backward()
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                actor_opt.step()
                policy_losses.append(float(policy_loss.detach().cpu()))

        rewards.append(float(reward))
        if phase_name == "online_recovery" and policy_plastic and args.continuous_policy_guard_window > 0:
            online_velocity_window.append(float(forward_velocity))
            if len(online_velocity_window) > args.continuous_policy_guard_window:
                online_velocity_window.pop(0)
            if len(online_velocity_window) == args.continuous_policy_guard_window:
                window_velocity = float(np.mean(online_velocity_window))
                if best_online_velocity_window is None or window_velocity > best_online_velocity_window + args.continuous_policy_guard_improve_margin:
                    best_online_velocity_window = window_velocity
                    best_actor_state = copy.deepcopy(actor.state_dict())
                    best_context_state = damage_context.detach().clone()
                    if args.continuous_recovery_lock_velocity > 0.0 and window_velocity >= args.continuous_recovery_lock_velocity:
                        damage_context.data.copy_(best_context_state)
                        recovery_locked = True
                elif (
                    best_actor_state is not None
                    and best_online_velocity_window is not None
                    and window_velocity < best_online_velocity_window - args.continuous_policy_guard_drop_tolerance
                ):
                    actor.load_state_dict(best_actor_state)
                    if best_context_state is not None:
                        damage_context.data.copy_(best_context_state)
                    guard_rollbacks += 1

        obs = next_obs
        if (terminated or truncated) and step < total_steps - 1 and terminated_step is None:
            terminated_step = step
            if step % max(args.every, 1) != 0:
                if not args.continuous_recovery_telemetry_only:
                    frames.append(annotate_rgb_frame(env.render(), f"TERMINATED at step {step}; no reset performed"))
            break

    env.close()
    if not args.continuous_recovery_telemetry_only and not frames:
        raise SystemExit("no RGB frames rendered")
    if not args.continuous_recovery_telemetry_only:
        assert out is not None
        write_rgb_video(out, frames, args.fps)
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="ascii") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "step",
                    "phase",
                    "reward",
                    "cum_return",
                    "x",
                    "x_displacement",
                    "forward_velocity",
                    "torso_height",
                    "torso_angle",
                    "torso_height_vel",
                    "torso_ang_vel",
                    "damage_context_norm",
                    "recovery_locked",
                ],
            )
            writer.writeheader()
            writer.writerows(step_rows)

    phase_metrics: dict[str, dict[str, float]] = {}
    for phase in ["clean", "damage_no_plasticity", "online_recovery", "recovered_locked"]:
        phase_rows = [row for row in step_rows if row["phase"] == phase]
        if phase_rows:
            phase_metrics[phase] = {
                "steps": float(len(phase_rows)),
                "mean_reward": float(np.mean([float(row["reward"]) for row in phase_rows])),
                "mean_forward_velocity": float(np.mean([float(row["forward_velocity"]) for row in phase_rows])),
                "x_displacement": float(float(phase_rows[-1]["x"]) - float(phase_rows[0]["x"])),
            }
    summary = {
        "status": "pass" if terminated_step is None else "terminated",
        "mode": "continuous_recovery_render",
        "out": str(out),
        "env_id": env_id,
        "frames": len(frames),
        "duration_s": len(frames) / max(args.fps, 1),
        "telemetry_only": args.continuous_recovery_telemetry_only,
        "steps": len(rewards),
        "phase_steps": phase_steps,
        "damage_step": clean_steps,
        "policy_plasticity_step": clean_steps + damage_only_steps,
        "single_reset_only": True,
        "termination_disabled": termination_disabled,
        "terminated_step": terminated_step,
        "action_scale_after": args.action_scale_after,
        "action_remap_after": "1.0",
        "action_remap_after_vector": [1.0 for _ in range(action_dim)],
        "push_body": args.push_body if push_body_id is not None else None,
        "push_start_step": args.push_start_step if push_body_id is not None else None,
        "push_duration_steps": args.push_duration_steps if push_body_id is not None else None,
        "push_force": push_force.tolist() if push_body_id is not None else None,
        "damage_context_norm": float(damage_context.detach().norm().cpu()),
        "total_reward": float(sum(rewards)),
        "x_displacement": float(step_rows[-1]["x_displacement"]) if step_rows else 0.0,
        "phase_metrics": phase_metrics,
        "csv": str(args.out_csv) if args.out_csv is not None else None,
        "transition_loss_mean": float(np.mean(transition_losses)) if transition_losses else None,
        "reconstruction_loss_mean": float(np.mean(reconstruction_losses)) if reconstruction_losses else None,
        "policy_loss_mean": float(np.mean(policy_losses)) if policy_losses else None,
        "online_g_update": args.online_g_update,
        "g_loss_mean": float(np.mean(g_losses)) if g_losses else None,
        "best_online_velocity_window": best_online_velocity_window,
        "continuous_policy_guard_window": args.continuous_policy_guard_window,
        "continuous_policy_guard_rollbacks": guard_rollbacks,
    }
    write_payload_json(summary, args.out_json)
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "pass" else 1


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
    if "HalfCheetah" in args.env_id:
        posture_height_idx = 0 if args.upright_weight > 0.0 else None
        posture_angle_idx = 1 if args.angle_weight > 0.0 else None
        floor_geom_id = int(env.unwrapped.model.geom("floor").id)
        front_foot_geom_id = int(env.unwrapped.model.geom("ffoot").id)
        back_foot_geom_id = int(env.unwrapped.model.geom("bfoot").id)
    else:
        posture_height_idx = 0 if args.upright_weight > 0.0 else None
        posture_angle_idx = 1 if args.angle_weight > 0.0 else None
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
                            * success_signal
                        )
                g_error_scalar = abs(g_target_preference - current_g_pred)
                preference_delta = realized_preference - preference_ema
                prediction_error_ema = (1.0 - alpha) * prediction_error_ema + alpha * prediction_error_scalar
                g_error_ema = (1.0 - alpha) * g_error_ema + alpha * g_error_scalar
                preference_ema = preference_ema + alpha * preference_delta
                preference_var_ema = (1.0 - alpha) * preference_var_ema + alpha * preference_delta * preference_delta
                velocity_ema = (1.0 - alpha) * velocity_ema + alpha * forward_velocity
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
                        g_loss = torch.stack(g_losses_for_step).sum() + g_consolidation_weight_current * g_consolidation_loss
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
                        update_scale = bootstrap_mix * bootstrap_lr * float(
                            bootstrap_error.detach().cpu()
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
                                1.0 + args.pc_aif_success_negative_damping_gain * success_signal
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
                            1.0 + args.pc_aif_success_actor_plasticity_damping_gain * success_signal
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
    render_frames: list[np.ndarray] = []
    render_episode_set = int_list_arg(args.recovery_render_episodes)
    render_requested = args.recovery_render_out is not None and bool(render_episode_set)
    if render_requested and len(render_episode_set) != 1:
        raise SystemExit(
            "--recovery-render-episodes must contain exactly one episode. "
            "Stitching multiple reset episodes into one recovery video is forbidden by ARCHITECTURE_GUARDRAILS.md."
        )
    if render_requested:
        import imageio.v2 as imageio
    env_id, action_low, action_high, obs_dim, action_dim, hidden, obs_norm, g_value = load_g_checkpoint(args, device)
    env_probe = gym.make(env_id)
    obs_scale = obs_scale_for(env_probe.observation_space)
    env_probe.close()

    base_actor = load_actor_checkpoint(
        args.load_policy,
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden=hidden,
        action_low=action_low,
        action_high=action_high,
        device=device,
    )
    if args.damage_context_dim > 0:
        for parameter in base_actor.parameters():
            parameter.requires_grad_(False)
        if args.context_policy_linear:
            actor: ContinuousActor | ContextualContinuousActor | LinearContextualContinuousActor = LinearContextualContinuousActor(
                base_actor,
                context_dim=args.damage_context_dim,
                residual_scale=args.context_policy_residual_scale,
            ).to(device)
        else:
            actor = ContextualContinuousActor(
                base_actor,
                context_dim=args.damage_context_dim,
                hidden=hidden,
                residual_scale=args.context_policy_residual_scale,
            ).to(device)
    else:
        actor = base_actor
    action_scale_after = parse_action_scale(args.action_scale_after, action_dim)
    action_remap_after = parse_action_scale(args.action_remap_after, action_dim)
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
    context_dim = max(args.damage_context_dim, 0)
    transition_model = MLP(obs_dim + action_dim + context_dim, hidden, obs_dim).to(device)
    damage_context = nn.Parameter(torch.zeros(1, context_dim, device=device)) if context_dim > 0 else None
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_policy)
    model_parameters = list(encoder.parameters()) + list(decoder.parameters()) + list(transition_model.parameters())
    if damage_context is not None:
        model_parameters.append(damage_context)
    model_opt = torch.optim.Adam(
        model_parameters,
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
    best_perturbed_return = -np.inf
    best_perturbed_actor_state = copy.deepcopy(actor.state_dict())
    freeze_policy_after_guarded_success = False
    recovery_locked = False

    for episode in range(args.episodes):
        if render_requested and episode in render_episode_set:
            env = gym.make(env_id, render_mode="rgb_array", width=args.width, height=args.height)
        else:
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
            if render_requested and episode in render_episode_set and _step < args.recovery_render_steps:
                if _step % max(args.every, 1) == 0:
                    if episode < args.perturb_after_episodes:
                        phase_label = "CLEAN"
                    elif episode < args.perturb_after_episodes + args.policy_warmup_episodes:
                        phase_label = "DAMAGE / NO POLICY PLASTICITY"
                    elif recovery_locked:
                        phase_label = "RECOVERED / LOCKED"
                    else:
                        phase_label = "ONLINE LATENT-CONTEXT RECOVERY"
                    context_norm = 0.0 if damage_context is None else float(damage_context.detach().norm().cpu())
                    caption = (
                        f"{phase_label}\n"
                        f"episode {episode}  step {_step}  return {total:.1f}\n"
                        f"damage second leg 65%  remap all ones\n"
                        f"context norm {context_norm:.2f}  locked {recovery_locked}"
                    )
                    render_frames.append(annotate_rgb_frame(env.render(), caption))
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
            context_for_step = damage_context if (damage_context is not None and perturbed) else None
            with torch.no_grad():
                action_tensor = policy_forward(actor, state, context_for_step)
            action = action_tensor.detach().cpu().numpy()[0].astype(np.float32)
            remapped_action = action
            if perturbed:
                remapped_action = np.clip(action * action_remap_after, action_low, action_high)
            env_action = remapped_action * (action_scale_after if perturbed else 1.0)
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
                context_only_model_update = bool(
                    args.context_only_after_perturb and damage_context is not None and perturbed
                )
                model_update_locked = recovery_locked and args.freeze_after_solved_window > 0
                if context_only_model_update:
                    set_grad_enabled(encoder, False)
                    set_grad_enabled(decoder, False)
                    set_grad_enabled(transition_model, False)
                latent = encoder(state)
                next_latent = encoder(next_state).detach()
                reconstructed = decoder(latent)
                transition_source = state if args.robustness_transition_model == "state_delta" else latent
                transition_parts = [transition_source, action_for_model]
                if damage_context is not None:
                    context_for_model = damage_context.expand(state.shape[0], -1) if perturbed else torch.zeros(
                        state.shape[0],
                        context_dim,
                        dtype=state.dtype,
                        device=device,
                    )
                    transition_parts.append(context_for_model)
                transition_input = torch.cat(transition_parts, dim=1)
                predicted_transition = transition_model(transition_input)
                reconstruction_loss = F.smooth_l1_loss(reconstructed, state)
                if args.robustness_transition_model == "state_delta":
                    transition_target = next_state - state
                    transition_loss = F.smooth_l1_loss(predicted_transition, transition_target)
                else:
                    transition_loss = F.smooth_l1_loss(predicted_transition, next_latent)
                context_loss = torch.zeros((), dtype=torch.float32, device=device)
                if damage_context is not None:
                    context_loss = args.context_l2 * damage_context.pow(2).mean()
                model_loss = reconstruction_loss + transition_loss + context_loss
                if not model_update_locked:
                    model_opt.zero_grad()
                    model_loss.backward()
                    if args.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            model_parameters,
                            args.grad_clip,
                        )
                    model_opt.step()
                    if damage_context is not None and args.context_clip > 0.0:
                        with torch.no_grad():
                            damage_context.clamp_(-args.context_clip, args.context_clip)
                if context_only_model_update:
                    set_grad_enabled(encoder, True)
                    set_grad_enabled(decoder, True)
                    set_grad_enabled(transition_model, True)
            ep_transition_losses.append(float(transition_loss.detach().cpu()))
            ep_reconstruction_losses.append(float(reconstruction_loss.detach().cpu()))

            warmup_done = (not perturbed) or (episode >= args.perturb_after_episodes + args.policy_warmup_episodes)
            if (
                (not args.freeze_policy)
                and (not freeze_policy_after_guarded_success)
                and (not recovery_locked)
                and ((not args.adapt_after_perturb_only) or perturbed)
                and warmup_done
            ):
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
                    context_for_policy = damage_context if (damage_context is not None and perturbed) else None
                    proposed_action = policy_forward(actor, state, context_for_policy)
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
                                candidate_parts = [tiled_state, flat_candidates]
                                if damage_context is not None:
                                    candidate_parts.append(
                                        damage_context.expand(tiled_state.shape[0], -1)
                                        if perturbed
                                        else torch.zeros(
                                            tiled_state.shape[0],
                                            context_dim,
                                            dtype=tiled_state.dtype,
                                            device=device,
                                        )
                                    )
                                predicted_delta = transition_model(torch.cat(candidate_parts, dim=1))
                                predicted_state = (tiled_state + predicted_delta).clamp(-5.0, 5.0)
                            else:
                                latent_for_policy = encoder(tiled_state)
                                candidate_parts = [latent_for_policy, flat_candidates]
                                if damage_context is not None:
                                    candidate_parts.append(
                                        damage_context.expand(tiled_state.shape[0], -1)
                                        if perturbed
                                        else torch.zeros(
                                            tiled_state.shape[0],
                                            context_dim,
                                            dtype=tiled_state.dtype,
                                            device=device,
                                        )
                                    )
                                predicted_latent = transition_model(torch.cat(candidate_parts, dim=1))
                                predicted_state = decoder(predicted_latent)
                            predicted_action = policy_forward(actor, predicted_state, context_for_policy)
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
                            transition_parts = [state, proposed_action]
                            if damage_context is not None:
                                transition_parts.append(
                                    damage_context.expand(state.shape[0], -1)
                                    if perturbed
                                    else torch.zeros(
                                        state.shape[0],
                                        context_dim,
                                        dtype=state.dtype,
                                        device=device,
                                    )
                                )
                            predicted_delta = transition_model(torch.cat(transition_parts, dim=1))
                            predicted_state = (state + predicted_delta).clamp(-5.0, 5.0)
                        else:
                            transition_parts = [latent_for_policy, proposed_action]
                            if damage_context is not None:
                                transition_parts.append(
                                    damage_context.expand(state.shape[0], -1)
                                    if perturbed
                                    else torch.zeros(
                                        state.shape[0],
                                        context_dim,
                                        dtype=state.dtype,
                                        device=device,
                                    )
                                )
                            predicted_latent = transition_model(torch.cat(transition_parts, dim=1))
                            predicted_state = decoder(predicted_latent)
                        predicted_action = policy_forward(actor, predicted_state, context_for_policy)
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
        if args.policy_guard_improvement and perturbed and policy_adapted_this_episode:
            if total >= best_perturbed_return:
                best_perturbed_return = total
                best_perturbed_actor_state = copy.deepcopy(actor.state_dict())
                if args.policy_freeze_after_solved and total >= args.solved_return:
                    freeze_policy_after_guarded_success = True
            else:
                actor.load_state_dict(best_perturbed_actor_state)
        if args.freeze_after_solved_window > 0 and perturbed:
            post_so_far = returns[args.perturb_after_episodes :]
            if len(post_so_far) >= args.freeze_after_solved_window:
                solved_window = post_so_far[-args.freeze_after_solved_window :]
                if float(np.mean(solved_window)) >= args.solved_return:
                    recovery_locked = True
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

    recovery_render_out: Path | None = None
    if render_requested:
        if not render_frames:
            raise SystemExit("recovery render requested, but no frames were captured")
        assert args.recovery_render_out is not None
        recovery_render_out = args.recovery_render_out if args.recovery_render_out.is_absolute() else ROOT / args.recovery_render_out
        recovery_render_out.parent.mkdir(parents=True, exist_ok=True)
        try:
            imageio.mimsave(recovery_render_out, render_frames, fps=args.fps, macro_block_size=1)
        except Exception:
            with tempfile.TemporaryDirectory(prefix="recovery_rgb_frames_") as tmpdir:
                tmp = Path(tmpdir)
                try:
                    from PIL import Image
                except Exception as exc:
                    raise SystemExit(f"imageio failed and PIL is unavailable: {exc}") from exc
                for idx, frame in enumerate(render_frames):
                    Image.fromarray(frame).save(tmp / f"frame_{idx:06d}.png")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-framerate",
                        str(args.fps),
                        "-i",
                        str(tmp / "frame_%06d.png"),
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(recovery_render_out),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

    window = max(args.robustness_window, 1)
    pre_returns = returns[: args.perturb_after_episodes]
    post_returns = returns[args.perturb_after_episodes :]
    post_initial = post_returns[:window]
    post_final = post_returns[-window:]
    pre_policy_count = args.policy_warmup_episodes if args.policy_warmup_episodes > 0 else window
    post_pre_policy = post_returns[:pre_policy_count]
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
        "action_remap_after": args.action_remap_after,
        "action_remap_after_vector": action_remap_after.astype(float).tolist(),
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
        "policy_guard_improvement": args.policy_guard_improvement,
        "policy_freeze_after_solved": args.policy_freeze_after_solved,
        "best_perturbed_return": None if best_perturbed_return == -np.inf else float(best_perturbed_return),
        "damage_context_dim": args.damage_context_dim,
        "context_policy_residual_scale": args.context_policy_residual_scale,
        "context_l2": args.context_l2,
        "context_clip": args.context_clip,
        "context_only_after_perturb": args.context_only_after_perturb,
        "freeze_after_solved_window": args.freeze_after_solved_window,
        "recovery_locked": recovery_locked,
        "damage_context_norm": None if damage_context is None else float(damage_context.detach().norm().cpu()),
        "policy_score_env_action": args.policy_score_env_action,
        "pre_perturb_mean_return": float(np.mean(pre_returns)) if pre_returns else None,
        "post_perturb_pre_policy_window": pre_policy_count,
        "post_perturb_pre_policy_mean_return": float(np.mean(post_pre_policy)) if post_pre_policy else None,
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


def main() -> int:
    parser = argparse.ArgumentParser()
    legacy_help = argparse.SUPPRESS
    parser.add_argument(
        "--preset",
        choices=["pendulum_mem1_lr2x"],
        default=None,
        help="Known-good restored configurations.",
    )
    parser.add_argument("--env-id", default="Pendulum-v1")
    parser.add_argument("--ppo-aif", action="store_true")
    parser.add_argument("--fit-g-from-ppo", action="store_true")
    parser.add_argument("--extract-policy-from-g", action="store_true")
    parser.add_argument("--fixed-g-robustness", action="store_true")
    parser.add_argument("--recovery-actor-eval", action="store_true")
    parser.add_argument("--remap-recovery", action="store_true")
    parser.add_argument("--vn-recovery-baseline", action="store_true")
    parser.add_argument("--recover-local-policy", action="store_true")
    parser.add_argument("--plot-learning", action="store_true")
    parser.add_argument("--render-rollout", action="store_true")
    parser.add_argument("--render-policy-phase", action="store_true")
    parser.add_argument("--continuous-recovery-render", action="store_true")
    parser.add_argument("--continuous-recovery-telemetry-only", action="store_true", help="Run the continuous recovery physics/adaptation path without opening a renderer or writing a video.")
    parser.add_argument("--pc-aif-gait-acquisition", action="store_true", help="Train clean gait from tick 0 with PC/AIF action inference, online world model updates, and no conventional RL controller.")
    parser.add_argument("--closed-loop-engine-sim", action="store_true")
    parser.add_argument("--train-sb3-source-policy", action="store_true")
    parser.add_argument("--export-artifact", type=Path, default=None, help="During --fixed-g-robustness, export the final five-role fixed-G artifact.")
    parser.add_argument("--template-artifact", type=Path, default=None, help="Template artifact used by --recover-local-policy.")
    parser.add_argument("--artifact-degree", type=int, default=4, help="Local-neighbor degree used when projecting fixed-G sim weights into the artifact.")
    parser.add_argument("--normalize-obs", action="store_true")
    parser.add_argument("--total-timesteps", type=int, default=200000)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--lr-value", type=float, default=1e-3)
    parser.add_argument("--lr-policy", type=float, default=1e-3)
    parser.add_argument("--lr-model", type=float, default=1e-3)
    parser.add_argument("--lr-context", type=float, default=1e-3, help="Fast latent context settling rate for continuous recovery.")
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
    parser.add_argument("--load-ppo", type=Path, default=None, help="Load a PPO-shaped checkpoint.")
    parser.add_argument("--algo", choices=["sac", "td3", "ppo"], default="sac")
    parser.add_argument("--g-fit-episodes", type=int, default=20)
    parser.add_argument("--g-fit-epochs", type=int, default=20)
    parser.add_argument("--distill-samples", type=int, default=20000)
    parser.add_argument("--distill-epochs", type=int, default=30)
    parser.add_argument("--policy-extract-states", type=int, default=5000)
    parser.add_argument("--policy-extract-candidates", type=int, default=256)
    parser.add_argument("--policy-extract-score-chunk", type=int, default=64)
    parser.add_argument("--policy-extract-epochs", type=int, default=30)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--use-sde", action="store_true")
    parser.add_argument("--td3-action-noise", type=float, default=0.0)
    parser.add_argument("--source-eval-freq", type=int, default=0)
    parser.add_argument("--source-eval-episodes", type=int, default=5)
    parser.add_argument("--perturb-after-episodes", type=int, default=20)
    parser.add_argument("--perturb-after-steps", type=int, default=-1, help="For single continuous PC/AIF rollouts, start perturbation after this global control tick; -1 disables step-based perturbation.")
    parser.add_argument("--action-scale-after", default="0.8")
    parser.add_argument("--action-remap-after", default="1.0")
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
    parser.add_argument("--policy-guard-improvement", action="store_true", help="Keep perturbed policy updates only when the episode return improves; otherwise roll back.")
    parser.add_argument("--policy-freeze-after-solved", action="store_true", help="With --policy-guard-improvement, stop policy updates after a perturbed episode crosses --solved-return.")
    parser.add_argument("--damage-context-dim", type=int, default=0, help="Infer this many latent body-context variables inside the transition model; 0 disables context inference.")
    parser.add_argument("--context-policy-residual-scale", type=float, default=1.0, help="Maximum context-conditioned policy residual as a fraction of action radius.")
    parser.add_argument("--context-policy-linear", action="store_true", help="Use a zero-initialized linear state/context residual policy for lower-dimensional online plasticity.")
    parser.add_argument("--always-online-predictive-engine", action="store_true", help="Use a recurrent predictive-state controller from the start of the rollout; loaded policy is only a bootstrap prior.")
    parser.add_argument("--online-base-policy-plasticity", action="store_true", help="Allow the bootstrapped policy weights themselves to update online inside the policy role.")
    parser.add_argument("--predictive-clean-policy-update", action="store_true", help="Allow the always-online predictive controller to adapt its policy during the clean phase before damage.")
    parser.add_argument("--predictive-clean-policy-mode", choices=["bandit", "imitate_prior"], default="imitate_prior", help="Policy update used during clean pre-damage adaptation for the always-online predictive engine.")
    parser.add_argument("--predictive-state-dim", type=int, default=64, help="Learned recurrent predictive-state width for --always-online-predictive-engine.")
    parser.add_argument("--context-l2", type=float, default=1e-4, help="L2 regularization on the inferred damage context.")
    parser.add_argument("--context-clip", type=float, default=5.0, help="Clamp inferred context coordinates to this absolute value; <=0 disables clipping.")
    parser.add_argument("--context-only-after-perturb", action="store_true", help="After perturbation, freeze encoder/decoder/transition weights and adapt only the inferred context for model prediction.")
    parser.add_argument("--freeze-after-solved-window", type=int, default=0, help="Lock model and policy plasticity after this many consecutive recovered episodes average above --solved-return; 0 disables locking.")
    parser.add_argument("--policy-perturb-candidates", type=int, default=32)
    parser.add_argument("--policy-perturb-sigma", type=float, default=0.1)
    parser.add_argument("--clean-episodes", type=int, default=5)
    parser.add_argument("--adapt-episodes", type=int, default=40)
    parser.add_argument("--adapt-mask", default="0,0,0,1,1,1")
    parser.add_argument("--elite-frac", type=float, default=0.25)
    parser.add_argument("--init-gain", type=float, default=1.0)
    parser.add_argument("--gain-min", type=float, default=0.5)
    parser.add_argument("--gain-max", type=float, default=3.0)
    parser.add_argument("--sigma-decay", type=float, default=0.92)
    parser.add_argument(
        "--policy-score-env-action",
        action="store_true",
        help=legacy_help,
    )
    parser.add_argument(
        "--online-policy-objective",
        choices=[
            "g",
            "walker_velocity",
            "walker_velocity_g",
            "bandit_velocity",
            "policy_gradient_velocity",
            "eligibility_velocity",
            "action_inference_velocity",
            "settled_action_g",
            "settled_action_velocity_g",
            "local_predictive_energy",
        ],
        default="g",
    )
    parser.add_argument("--online-g-update", action="store_true", help="Update G/preference online from the immediate streaming target during continuous recovery.")
    parser.add_argument("--online-g-target", choices=["reward", "recovery_score"], default="reward", help="Immediate target used by online G updates during continuous recovery.")
    parser.add_argument("--online-g-no-bootstrap", action="store_true", help="Deprecated compatibility flag; online G is always fit to the immediate target for hardware-faithful recovery.")
    parser.add_argument("--value-score-weight", type=float, default=0.2)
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
    parser.add_argument("--prediction-energy-weight", type=float, default=0.0)
    parser.add_argument("--bandit-action-sigma", type=float, default=0.05)
    parser.add_argument("--bandit-baseline-lr", type=float, default=0.01)
    parser.add_argument("--bandit-adv-clip", type=float, default=2.0)
    parser.add_argument("--bandit-baseline-mode", choices=["ema", "score_zero"], default="ema", help="Baseline for streaming preference/eligibility updates.")
    parser.add_argument("--adaptive-action-noise-gain", type=float, default=0.0, help="Increase online action exploration in proportion to preference velocity error.")
    parser.add_argument("--adaptive-action-noise-max", type=float, default=0.25, help="Maximum action exploration sigma after adaptive scaling.")
    parser.add_argument("--eligibility-decay", type=float, default=0.97, help="Local synaptic eligibility-trace decay for eligibility_velocity online policy learning.")
    parser.add_argument("--eligibility-clip", type=float, default=5.0, help="Clamp local eligibility traces to this absolute value.")
    parser.add_argument("--eligibility-positive-scale", type=float, default=1.0, help="Scale positive preference advantages in eligibility_velocity updates; 0 uses only negative error for policy plasticity.")
    parser.add_argument("--action-settle-steps", type=int, default=8, help="Local action-activity relaxation steps before emitting an action.")
    parser.add_argument("--action-settle-lr", type=float, default=0.05, help="Learning rate for local action-activity relaxation.")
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
    parser.add_argument("--pc-aif-bootstrapped-g", action="store_true")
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
    parser.add_argument("--pc-aif-success-raw-preference-min-credit", type=float, default=0.0, help="Minimum local gait-success memory before blending baseline-relative preference toward absolute preference.")
    parser.add_argument("--pc-aif-success-raw-preference-blend-gain", type=float, default=0.0, help="Blend baseline-relative preference toward absolute realized preference as local gait-success memory rises.")
    parser.add_argument("--pc-aif-success-actor-plasticity-damping-gain", type=float, default=0.0, help="Dampen fast actor plasticity as local gait-success memory rises, while leaving slow consolidation active.")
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
    parser.add_argument("--continuous-policy-guard-window", type=int, default=0, help="During continuous recovery, keep the best recent online gait window and roll actor updates back if velocity collapses.")
    parser.add_argument("--continuous-policy-guard-improve-margin", type=float, default=0.02)
    parser.add_argument("--continuous-policy-guard-drop-tolerance", type=float, default=0.25)
    parser.add_argument("--continuous-recovery-lock-velocity", type=float, default=0.0, help="Freeze continuous online policy plasticity once the guarded velocity window reaches this value; <=0 disables locking.")
    parser.add_argument("--push-body", default="torso", help="MuJoCo body name for optional continuous-render perturbation impulse.")
    parser.add_argument("--push-start-step", type=int, default=-1)
    parser.add_argument("--push-duration-steps", type=int, default=0)
    parser.add_argument("--push-force", default="0,0,0,0,0,0", help="External force/torque vector fx,fy,fz,tx,ty,tz applied during the push window.")
    parser.add_argument("--eval-every-steps", type=int, default=25000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--solved-return", type=float, default=-250.0)
    parser.add_argument("--verify-json", nargs="*", type=Path, default=None)
    parser.add_argument("--plot-out", type=Path, default=ROOT / "runs" / "real_gym_learning.png")
    parser.add_argument("--render-task", default="pendulum")
    parser.add_argument("--render-artifact", type=Path, default=None)
    parser.add_argument("--render-out", type=Path, default=None)
    parser.add_argument("--recovery-render-out", type=Path, default=None, help="During fixed-G robustness, write an RGB MP4/GIF from selected online recovery episodes.")
    parser.add_argument("--recovery-render-episodes", default="", help="Single episode index to render during fixed-G robustness; multiple reset episodes are forbidden.")
    parser.add_argument("--recovery-render-steps", type=int, default=250, help="Maximum control steps to render from each selected episode.")
    parser.add_argument("--recovery-render-stride", type=int, default=1, help="Capture every Nth frame during recovery rendering.")
    parser.add_argument("--render-format", choices=["gif", "mp4", "none"], default="gif")
    parser.add_argument("--phase-steps", default="160,10,70")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--closed-loop-human-render", action="store_true", help="Show the closed-loop engine sim in a live Gym window instead of writing video frames.")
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
    if args.render_policy_phase:
        return render_policy_phase_rgb(args)
    if args.closed_loop_engine_sim:
        return run_closed_loop_engine_sim(args)
    if args.episodes <= 0 or args.steps <= 0 or args.batch_size <= 0:
        raise SystemExit("--episodes/--steps/--batch-size must be positive")
    if args.artifact_degree <= 0:
        raise SystemExit("--artifact-degree must be positive")
    if args.export_artifact is not None and not (args.fixed_g_robustness or args.recover_local_policy):
        raise SystemExit("--export-artifact is currently supported only with --fixed-g-robustness or --recover-local-policy")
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
    try:
        scale_values = [float(part.strip()) for part in str(args.action_scale_after).split(",") if part.strip()]
    except Exception as exc:
        raise SystemExit(f"invalid --action-scale-after: {exc}") from exc
    if not scale_values or any(value < 0.0 for value in scale_values):
        raise SystemExit("--action-scale-after must be nonnegative")
    try:
        remap_values = [float(part.strip()) for part in str(args.action_remap_after).split(",") if part.strip()]
    except Exception as exc:
        raise SystemExit(f"invalid --action-remap-after: {exc}") from exc
    if not remap_values or any(value < 0.0 for value in remap_values):
        raise SystemExit("--action-remap-after must be nonnegative")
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
    if args.upright_velocity_gate_weight < 0.0 or args.upright_velocity_height_margin <= 0.0 or args.upright_velocity_angle_gain < 0.0:
        raise SystemExit("--upright-velocity-gate-weight/angle-gain must be nonnegative and --upright-velocity-height-margin must be positive")
    if (
        args.gait_min_mean_joint_angle_range < 0.0
        or args.gait_min_leg_group_joint_range < 0.0
        or not (0.0 <= args.gait_min_leg_range_balance <= 1.0)
        or args.gait_min_contact_switches < 0.0
        or not (0.0 <= args.gait_min_contact_alternation <= 1.0)
        or not (0.0 <= args.gait_max_nonfoot_floor_contact_fraction <= 1.0)
    ):
        raise SystemExit("--gait-min-* gates must be nonnegative, and contact/balance fractions must be in [0,1]")
    if args.action_inference_warmup_steps < 0:
        raise SystemExit("--action-inference-warmup-steps must be nonnegative")
    if args.pc_aif_random_steps < 0 or not (0.0 <= args.pc_aif_action_prior <= 1.0):
        raise SystemExit("--pc-aif-random-steps must be nonnegative and --pc-aif-action-prior must be in [0,1]")
    if args.pc_aif_inferred_imitation_weight < 0.0:
        raise SystemExit("--pc-aif-inferred-imitation-weight must be nonnegative")
    if args.pc_aif_negative_preference_scale < 0.0:
        raise SystemExit("--pc-aif-negative-preference-scale must be nonnegative")
    if args.pc_aif_g_negative_preference_scale < 0.0:
        raise SystemExit("--pc-aif-g-negative-preference-scale must be nonnegative")
    if (
        args.pc_aif_g_consolidation_weight < 0.0
        or args.pc_aif_episode_g_consolidation_lr < 0.0
        or args.pc_aif_post_episode_g_consolidation_weight < -1.0
        or args.pc_aif_episode_g_eligibility_lr < 0.0
        or not (0.0 <= args.pc_aif_g_eligibility_decay <= 1.0)
    ):
        raise SystemExit("--pc-aif-g-consolidation/eligibility values must be nonnegative, decay must be in [0,1], and post weight must be >= -1")
    if args.pc_aif_policy_trust_radius < 0.0:
        raise SystemExit("--pc-aif-policy-trust-radius must be nonnegative")
    if (
        args.pc_aif_consolidation_weight < 0.0
        or not (0.0 <= args.pc_aif_consolidation_lr <= 1.0)
    ):
        raise SystemExit("--pc-aif-consolidation-weight must be nonnegative and --pc-aif-consolidation-lr must be in [0,1]")
    if args.pc_aif_episode_consolidation_lr < 0.0 or args.pc_aif_post_episode_consolidation_weight < -1.0:
        raise SystemExit("--pc-aif-episode-consolidation-lr must be nonnegative and --pc-aif-post-episode-consolidation-weight must be >= -1")
    if not (0.0 <= args.pc_aif_episode_credit_threshold <= 1.0):
        raise SystemExit("--pc-aif-episode-credit-threshold must be in [0,1]")
    if not (0.0 <= args.pc_aif_consolidated_action_prior_weight <= 1.0):
        raise SystemExit("--pc-aif-consolidated-action-prior-weight must be in [0,1]")
    if args.pc_aif_actor_eligibility_lr < 0.0 or not (0.0 <= args.pc_aif_actor_eligibility_decay <= 1.0):
        raise SystemExit("--pc-aif-actor-eligibility-lr must be nonnegative and --pc-aif-actor-eligibility-decay must be in [0,1]")
    if (
        args.pc_aif_actor_trace_steps < 0
        or args.pc_aif_actor_trace_weight < 0.0
        or args.pc_aif_episode_actor_eligibility_lr < 0.0
        or not (0.0 <= args.pc_aif_actor_trace_decay <= 1.0)
    ):
        raise SystemExit("--pc-aif-actor-trace-* and --pc-aif-episode-actor-eligibility-lr values must be nonnegative and decay must be in [0,1]")
    if not (0.0 <= args.pc_aif_error_ema <= 1.0):
        raise SystemExit("--pc-aif-error-ema must be in [0,1]")
    if args.pc_aif_sigma_min < 0.0 or args.pc_aif_sigma_max < args.pc_aif_sigma_min:
        raise SystemExit("--pc-aif-sigma-min/max must be nonnegative and ordered")
    if args.pc_aif_success_precision_gain < 0.0:
        raise SystemExit("--pc-aif-success-precision-gain must be nonnegative")
    if args.pc_aif_success_negative_damping_gain < 0.0:
        raise SystemExit("--pc-aif-success-negative-damping-gain must be nonnegative")
    if not (0.0 <= args.pc_aif_success_memory_decay <= 1.0):
        raise SystemExit("--pc-aif-success-memory-decay must be in [0,1]")
    if not (0.0 <= args.pc_aif_success_raw_preference_min_credit <= 1.0):
        raise SystemExit("--pc-aif-success-raw-preference-min-credit must be in [0,1]")
    if args.pc_aif_success_raw_preference_blend_gain < 0.0:
        raise SystemExit("--pc-aif-success-raw-preference-blend-gain must be nonnegative")
    if args.pc_aif_success_actor_plasticity_damping_gain < 0.0:
        raise SystemExit("--pc-aif-success-actor-plasticity-damping-gain must be nonnegative")
    if args.pc_aif_g_settle_steps < 0 or args.pc_aif_g_settle_lr < 0.0 or args.pc_aif_g_settle_trust < 0.0:
        raise SystemExit("--pc-aif-g-settle-* values must be nonnegative")
    if not (0.0 <= args.pc_aif_motor_momentum < 1.0):
        raise SystemExit("--pc-aif-motor-momentum must be in [0,1)")

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.ppo_aif:
        return run_ppo_aif(args, device)
    if args.pc_aif_gait_acquisition:
        return run_pc_aif_gait_acquisition(args, device)
    if args.train_sb3_source_policy:
        return train_sb3_source_policy(args, device)
    if args.recovery_actor_eval:
        return run_recovery_actor_eval(args, device)
    if args.remap_recovery:
        return run_remap_recovery_experiment(args, device)
    if args.vn_recovery_baseline:
        return run_vn_recovery_baseline(args, device)
    if args.recover_local_policy:
        return run_recover_local_policy(args, device)
    if args.continuous_recovery_render:
        return render_continuous_recovery_rgb(args, device)
    if args.fit_g_from_ppo:
        return fit_g_from_ppo(args, device)
    if args.extract_policy_from_g:
        return extract_policy_from_g(args, device)
    if args.fixed_g_robustness:
        return run_fixed_g_robustness(args, device)

    raise SystemExit(
        "choose one current mode: --ppo-aif, --pc-aif-gait-acquisition, --train-sb3-source-policy, "
        "--fit-g-from-ppo, --extract-policy-from-g, --fixed-g-robustness, "
        "--recovery-actor-eval, --remap-recovery, --vn-recovery-baseline, "
        "--recover-local-policy, --plot-learning, --render-rollout, or "
        "--render-policy-phase"
    )


if __name__ == "__main__":
    raise SystemExit(main())
