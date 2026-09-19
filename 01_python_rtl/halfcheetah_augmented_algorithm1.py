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


from adaptive_aif_sim import (
    ContinuousActor,
    MLP,
    annotate_rgb_frame,
    deterministic_actor_state_dict,
    encode_obs,
    extract_policy_from_g,
    fit_g_from_ppo,
    load_actor_checkpoint,
    load_g_checkpoint,
    obs_scale_for,
    parse_action_scale,
    parse_phase_steps,
    plot_real_gym_learning,
    render_policy_phase_rgb,
    render_real_gym_rollout,
    run_closed_loop_engine_sim,
    run_fixed_g_robustness,
    run_ppo_aif,
    run_recover_local_policy,
    run_recovery_actor_eval,
    run_remap_recovery_experiment,
    run_vn_recovery_baseline,
    set_grad_enabled,
    train_sb3_source_policy,
    write_payload_json,
)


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


def discounted_returns(rewards: list[float], gamma: float, scale: float = 1.0) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = float(rewards[idx]) * scale + gamma * running
        out[idx] = running
    return out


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
                        g_plasticity_scale = 1.0
                        if args.pc_aif_success_g_plasticity_damping_gain > 0.0:
                            g_plasticity_scale = 1.0 / (
                                1.0
                                + args.pc_aif_success_g_plasticity_damping_gain
                                * success_signal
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
                                * success_signal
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
    if args.pc_aif_success_g_plasticity_damping_gain < 0.0:
        raise SystemExit("--pc-aif-success-g-plasticity-damping-gain must be nonnegative")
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
