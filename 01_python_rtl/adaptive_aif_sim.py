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


def render_policy_phase_rgb(args: argparse.Namespace) -> int:
    if args.load_policy is None or args.render_out is None:
        raise SystemExit("--render-policy-phase requires --load-policy and --render-out")
    import imageio.v2 as imageio

    policy_path = args.load_policy if args.load_policy.is_absolute() else ROOT / args.load_policy
    out = args.render_out if args.render_out.is_absolute() else ROOT / args.render_out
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
        "out": str(out),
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

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.ppo_aif:
        return run_ppo_aif(args, device)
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
    if args.fit_g_from_ppo:
        return fit_g_from_ppo(args, device)
    if args.extract_policy_from_g:
        return extract_policy_from_g(args, device)
    if args.fixed_g_robustness:
        return run_fixed_g_robustness(args, device)

    raise SystemExit(
        "choose one current mode: --ppo-aif, --train-sb3-source-policy, "
        "--fit-g-from-ppo, --extract-policy-from-g, --fixed-g-robustness, "
        "--recovery-actor-eval, --remap-recovery, --vn-recovery-baseline, "
        "--recover-local-policy, --plot-learning, --render-rollout, or "
        "--render-policy-phase"
    )


if __name__ == "__main__":
    raise SystemExit(main())
