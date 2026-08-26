#!/usr/bin/env python3
"""Render a learned real-Gym AIF artifact to GIF or MP4."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_task_artifact_module():
    path = ROOT / "01_python_rtl" / "task_artifact.py"
    spec = importlib.util.spec_from_file_location("task_artifact", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_nets(artifact: Path, task_artifact) -> tuple[dict[str, object], object, dict[str, object]]:
    with np.load(artifact, allow_pickle=True) as data:
        meta = json.loads(str(data["meta_json"].item()))
        spec = task_artifact.REAL_GYM_TASKS[meta["task_name"].replace("_gym", "")]
        nets = {}
        for role, role_meta in meta["roles"].items():
            nets[role] = task_artifact.OnlineRole(
                widths=list(role_meta["widths"]),
                mask0=np.asarray(data[f"{role}_mask0"], dtype=np.float64),
                mask1=np.asarray(data[f"{role}_mask1"], dtype=np.float64),
                w0=np.asarray(data[f"{role}_W0"], dtype=np.float64),
                b0=np.asarray(data[f"{role}_b0"], dtype=np.float64),
                w1=np.asarray(data[f"{role}_W1"], dtype=np.float64),
                b1=np.asarray(data[f"{role}_b1"], dtype=np.float64),
            )
    return nets, spec, meta


def default_artifact(task: str) -> Path:
    task = task if task.endswith("_gym") else f"{task}_gym"
    return ROOT / "runs" / f"{task}_online_ops" / f"{task}_online_ops.npz"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pendulum", help="real Gym task name, e.g. pendulum or lunarlander_continuous")
    parser.add_argument("--artifact", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--format", choices=["gif", "mp4"], default="gif")
    parser.add_argument("--every", type=int, default=2, help="Keep one rendered frame every N env steps.")
    parser.add_argument("--downsample", type=int, default=2, help="Keep one pixel every N pixels in each direction.")
    parser.add_argument("--candidates", type=int, default=11)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--noise", type=float, default=0.0)
    args = parser.parse_args()

    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MUJOCO_GL", "egl")

    import gymnasium as gym
    import imageio.v2 as imageio

    task_artifact = load_task_artifact_module()
    artifact = args.artifact or default_artifact(args.task)
    artifact = artifact if artifact.is_absolute() else ROOT / artifact
    nets, spec, meta = load_nets(artifact, task_artifact)
    online_learning = dict(meta.get("online_learning", {}))
    preference_model = None
    if online_learning.get("preference_source") == "reward_optimized_preference":
        preference_model = task_artifact.PreferenceModel(
            source=str(online_learning["preference_source"]),
            params=dict(online_learning.get("preference_params") or {}),
            summary=dict(online_learning.get("preference_learning") or {}),
        )

    suffix = args.format
    out = args.out or ROOT / "runs" / f"{meta['task_name']}_rollout.{suffix}"
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    env = gym.make(spec.env_id, render_mode="rgb_array")
    rng = np.random.default_rng(args.seed)
    obs, _info = env.reset(seed=args.seed)
    frames = []
    total = 0.0
    length = 0
    for _step in range(args.steps):
        frame = env.render()
        if frame is not None and _step % max(args.every, 1) == 0:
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
            step_idx=_step,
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
    if args.format == "gif":
        imageio.mimsave(out, frames, fps=args.fps)
    else:
        imageio.mimsave(out, frames, fps=args.fps, macro_block_size=1)

    print(json.dumps({"out": str(out), "task": meta["task_name"], "return": total, "length": length}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
