#!/usr/bin/env python3
"""Continuous-control runners: TD3/AIF, MuJoCo DDPG, SB3 TD3, and Pendulum DDPG."""
from __future__ import annotations

# === TD3 / BP-AIF / PC-PC runner ===

"""TD3 / BP Deep-AIF baseline for MuJoCo continuous control.

The `q` critic semantics are conventional TD3. The `aif` critic semantics are
the Millidge-style amortized expected-free-energy view with G(s, a) = -Q(s, a):
critics learn G, targets use the TD3 min-Q rule as a max-G rule, and the actor
minimizes G instead of maximizing Q.
"""
import argparse
import copy
import csv
import os
import random
import sys
from collections import deque
from dataclasses import dataclass
from typing import Deque
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def select_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('Requested --device cuda but torch.cuda.is_available() is false')
    return torch.device(name)

class Actor(nn.Module):

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, action_scale: np.ndarray):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, act_dim)
        self.register_buffer('action_scale', torch.as_tensor(action_scale, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(states))
        x = F.relu(self.fc2(x))
        return self.action_scale * torch.tanh(self.out(x))

class PCActor(Actor):
    """Exact-local deterministic actor update for TD3/AIF."""

    def exactlocal_update(self, args: argparse.Namespace, critic: nn.Module, optimizer: torch.optim.Optimizer, states: torch.Tensor) -> float:
        z1 = self.fc1(states)
        h1 = F.relu(z1)
        z2 = self.fc2(h1)
        h2 = F.relu(z2)
        z3 = self.out(h2)
        actions = self.action_scale * torch.tanh(z3)
        action_probe = actions.detach().requires_grad_(True)
        actor_loss = actor_objective(args, critic, states, action_probe)
        grad_actions, = torch.autograd.grad(actor_loss, action_probe)
        optimizer.zero_grad()
        with torch.no_grad():
            batch = states.shape[0]
            dz3 = grad_actions * self.action_scale * (1.0 - torch.tanh(z3).square())
            dz2 = dz3 @ self.out.weight * (z2 > 0.0).float()
            dz1 = dz2 @ self.fc2.weight * (z1 > 0.0).float()
            self.out.weight.grad = (dz3.T @ h2 / batch).detach().clone()
            self.out.bias.grad = dz3.mean(dim=0).detach().clone()
            self.fc2.weight.grad = (dz2.T @ h1 / batch).detach().clone()
            self.fc2.bias.grad = dz2.mean(dim=0).detach().clone()
            self.fc1.weight.grad = (dz1.T @ states / batch).detach().clone()
            self.fc1.bias.grad = dz1.mean(dim=0).detach().clone()
        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(actor_loss.detach().cpu().item())

class Critic(nn.Module):

    def __init__(self, obs_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim + act_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([states, actions], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

class AmortizedEFECritic(Critic):
    """BP amortized EFE estimator G(s, a) for the Deep-AIF TD3 bridge."""

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return -super().forward(states, actions)

class PCTickCritic(nn.Module):
    """Two-hidden-layer exact-local PC critic for TD3/AIF.

    Matches the BP Critic architecture (fc1 → relu → fc2 → relu → out).
    In AIF mode the public forward returns G = -Q_raw.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, gamma_pc: float, query_ticks: int, value_scale: float, signed_efe: bool):
        super().__init__()
        self.hidden = hidden
        self.gamma_pc = gamma_pc
        self.query_ticks = query_ticks
        self.value_scale = value_scale
        self.signed_efe = signed_efe
        self.fc1 = nn.Linear(obs_dim + act_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def _input(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return torch.cat([states, actions], dim=1)

    def forward_raw_norm(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(self._input(states, actions)))
        return self.out(F.relu(self.fc2(x)))

    def forward_raw(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.forward_raw_norm(states, actions) * self.value_scale

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        raw = self.forward_raw(states, actions)
        return -raw if self.signed_efe else raw

    def tick_query_raw_norm(self, states: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Settle hidden states via PC dynamics; return (pred_norm, h2_state, h1_state)."""
        inputs = self._input(states, actions)
        batch = inputs.shape[0]
        dtype, device = (inputs.dtype, inputs.device)
        h1 = torch.full((batch, self.hidden), 0.001, dtype=dtype, device=device)
        h2 = torch.full((batch, self.hidden), 0.001, dtype=dtype, device=device)
        x0 = torch.full((batch, 1), 0.001, dtype=dtype, device=device)
        back_h2 = torch.zeros((batch, self.hidden), dtype=dtype, device=device)
        back_h1 = torch.zeros((batch, self.hidden), dtype=dtype, device=device)
        for _ in range(self.query_ticks):
            mu_h1 = F.linear(inputs, self.fc1.weight, self.fc1.bias)
            eps_h1 = h1 - mu_h1
            h1 = h1 + self.gamma_pc * (back_h1 - eps_h1)
            phi_h1 = F.relu(h1)
            mu_h2 = F.linear(phi_h1, self.fc2.weight, self.fc2.bias)
            eps_h2 = h2 - mu_h2
            h2 = h2 + self.gamma_pc * (back_h2 - eps_h2)
            phi_h2 = F.relu(h2)
            mu_out = F.linear(phi_h2, self.out.weight, self.out.bias)
            eps_out = x0 - mu_out
            back_h2 = eps_out @ self.out.weight
            x0 = x0 - self.gamma_pc * eps_out
            back_h1 = eps_h2 @ self.fc2.weight
        return (x0, h2, h1)

    def exactlocal_update(self, optimizer: torch.optim.Optimizer, states: torch.Tensor, actions: torch.Tensor, targets: torch.Tensor) -> float:
        optimizer.zero_grad()
        with torch.no_grad():
            inputs = self._input(states, actions)
            pred_norm, h2, h1 = self.tick_query_raw_norm(states, actions)
            target_raw = -targets if self.signed_efe else targets
            target_norm = target_raw / self.value_scale
            out_delta = pred_norm - target_norm
            phi_h2 = F.relu(h2)
            phi_h1 = F.relu(h1)
            d_h2 = out_delta @ self.out.weight * (h2 > 0.0).float()
            d_h1 = d_h2 @ self.fc2.weight * (h1 > 0.0).float()
            batch = states.shape[0]
            loss = F.mse_loss((-pred_norm if self.signed_efe else pred_norm) * self.value_scale, targets)
            self.out.weight.grad = (out_delta.T @ phi_h2 / batch).detach().clone()
            self.out.bias.grad = out_delta.mean(dim=0).detach().clone()
            self.fc2.weight.grad = (d_h2.T @ phi_h1 / batch).detach().clone()
            self.fc2.bias.grad = d_h2.mean(dim=0).detach().clone()
            self.fc1.weight.grad = (d_h1.T @ inputs / batch).detach().clone()
            self.fc1.bias.grad = d_h1.mean(dim=0).detach().clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(loss.detach().cpu().item())

    def bp_equiv_update(self, optimizer: torch.optim.Optimizer, states: torch.Tensor, actions: torch.Tensor, targets: torch.Tensor, grad_clip: float) -> float:
        """Update the PC critic with the exact BP gradient for this substrate."""
        pred = self.forward(states, actions)
        loss = F.mse_loss(pred, targets)
        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(self.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(loss.detach().cpu().item())

    def measure_bp_cosine(self, states: torch.Tensor, actions: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
        """Return (grad_cosine_vs_bp, tick_vs_direct_mse) for diagnostic."""
        inputs = self._input(states, actions)
        target_norm = (-targets if self.signed_efe else targets) / self.value_scale
        pred_direct = self.forward_raw_norm(states, actions)
        bp_loss = F.mse_loss(pred_direct, target_norm)
        for p in self.parameters():
            p.requires_grad_(True)
        self.zero_grad()
        pred_direct2 = self.forward_raw_norm(states, actions)
        F.mse_loss(pred_direct2, target_norm.detach()).backward()
        bp_grads = torch.cat([self.fc1.weight.grad.flatten(), self.fc1.bias.grad.flatten(), self.fc2.weight.grad.flatten(), self.fc2.bias.grad.flatten(), self.out.weight.grad.flatten(), self.out.bias.grad.flatten()]).clone()
        self.zero_grad()
        for p in self.parameters():
            p.requires_grad_(True)
        with torch.no_grad():
            pred_tick, h2, h1 = self.tick_query_raw_norm(states, actions)
            phi_h2 = F.relu(h2)
            phi_h1 = F.relu(h1)
            out_delta = pred_tick - target_norm
            d_h2 = out_delta @ self.out.weight * (h2 > 0.0).float()
            d_h1 = d_h2 @ self.fc2.weight * (h1 > 0.0).float()
            batch = states.shape[0]
            pc_grads = torch.cat([(d_h1.T @ inputs / batch).flatten(), d_h1.mean(dim=0).flatten(), (d_h2.T @ phi_h1 / batch).flatten(), d_h2.mean(dim=0).flatten(), (out_delta.T @ phi_h2 / batch).flatten(), out_delta.mean(dim=0).flatten()])
            cosine = float(F.cosine_similarity(bp_grads.unsqueeze(0), pc_grads.unsqueeze(0)).item())
            tick_mse = float(F.mse_loss(pred_tick, pred_direct.detach()).item())
        return (cosine, tick_mse)

@dataclass
class Transition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool

class ReplayBuffer:

    def __init__(self, capacity: int):
        self.data: Deque[Transition] = deque(maxlen=capacity)

    def append(self, item: Transition) -> None:
        self.data.append(item)

    def __len__(self) -> int:
        return len(self.data)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        batch = random.sample(self.data, batch_size)
        states = torch.as_tensor(np.stack([t.state for t in batch]), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.stack([t.action for t in batch]), dtype=torch.float32, device=device)
        rewards = torch.as_tensor([[t.reward] for t in batch], dtype=torch.float32, device=device)
        next_states = torch.as_tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32, device=device)
        dones = torch.as_tensor([[t.done] for t in batch], dtype=torch.float32, device=device)
        return (states, actions, rewards, next_states, dones)

def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.mul_(1.0 - tau).add_(source_param, alpha=tau)

def hard_update(target: nn.Module, source: nn.Module) -> None:
    target.load_state_dict(source.state_dict())

def make_env(env_name: str, seed: int | None=None) -> gym.Env:
    env = gym.make(env_name)
    if seed is not None:
        env.reset(seed=seed)
        try:
            env.action_space.seed(seed)
        except AttributeError:
            pass
    return env

def evaluate(actor: nn.Module, env_name: str, seed: int, device: torch.device, episodes: int) -> float:
    env = make_env(env_name)
    rewards = []
    for idx in range(episodes):
        obs, _ = env.reset(seed=seed + 10000 + idx)
        done = False
        total = 0.0
        while not done:
            state_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action = actor(state_t).squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(action.astype(np.float32))
            total += float(reward)
            done = bool(terminated or truncated)
        rewards.append(total)
    env.close()
    return float(np.mean(rewards))

def td3_target(args: argparse.Namespace, critic1_target: nn.Module, critic2_target: nn.Module, next_states: torch.Tensor, next_actions: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
    target1 = critic1_target(next_states, next_actions)
    target2 = critic2_target(next_states, next_actions)
    if args.critic_semantics == 'q':
        target_value = torch.minimum(target1, target2)
        return rewards + args.discount * (1.0 - dones) * target_value
    target_g = torch.maximum(target1, target2)
    return -rewards + args.discount * (1.0 - dones) * target_g

def actor_objective(args: argparse.Namespace, critic: nn.Module, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    value = critic(states, actions)
    if args.critic_semantics == 'q':
        return -value.mean()
    return value.mean()

def run(args: argparse.Namespace) -> list[float]:
    set_seed(args.seed)
    device = select_device(args.device)
    env = make_env(args.env, args.seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    action_low = np.asarray(env.action_space.low, dtype=np.float32)
    action_high = np.asarray(env.action_space.high, dtype=np.float32)
    if not np.allclose(action_low, -action_high):
        raise ValueError('This runner expects symmetric continuous action bounds')
    action_scale = action_high
    action_scale_t = torch.as_tensor(action_scale, dtype=torch.float32, device=device).unsqueeze(0)
    action_noise_scale_t = action_scale_t if args.scale_action_noise else torch.ones_like(action_scale_t)
    action_noise_scale_np = action_scale if args.scale_action_noise else np.ones_like(action_scale)
    if args.print_device:
        print({'device': str(device), 'env': args.env, 'obs_dim': obs_dim, 'act_dim': act_dim, 'action_scale': action_scale.tolist()}, flush=True)
    actor_cls = PCActor if args.actor_backend == 'pc' else Actor
    actor = actor_cls(obs_dim, act_dim, args.hidden, action_scale).to(device)
    actor_target = actor_cls(obs_dim, act_dim, args.hidden, action_scale).to(device)
    if args.critic_backend == 'pc':
        critic1 = PCTickCritic(obs_dim, act_dim, args.hidden, args.gamma_pc, args.pc_query, args.pc_critic_value_scale, args.critic_semantics == 'aif').to(device)
        critic2 = PCTickCritic(obs_dim, act_dim, args.hidden, args.gamma_pc, args.pc_query, args.pc_critic_value_scale, args.critic_semantics == 'aif').to(device)
        critic1_target = PCTickCritic(obs_dim, act_dim, args.hidden, args.gamma_pc, args.pc_query, args.pc_critic_value_scale, args.critic_semantics == 'aif').to(device)
        critic2_target = PCTickCritic(obs_dim, act_dim, args.hidden, args.gamma_pc, args.pc_query, args.pc_critic_value_scale, args.critic_semantics == 'aif').to(device)
    else:
        critic_cls = AmortizedEFECritic if args.critic_semantics == 'aif' else Critic
        critic1 = critic_cls(obs_dim, act_dim, args.hidden).to(device)
        critic2 = critic_cls(obs_dim, act_dim, args.hidden).to(device)
        critic1_target = critic_cls(obs_dim, act_dim, args.hidden).to(device)
        critic2_target = critic_cls(obs_dim, act_dim, args.hidden).to(device)
    hard_update(actor_target, actor)
    hard_update(critic1_target, critic1)
    hard_update(critic2_target, critic2)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_actor)
    critic1_opt = torch.optim.Adam(critic1.parameters(), lr=args.lr_critic)
    critic2_opt = torch.optim.Adam(critic2.parameters(), lr=args.lr_critic)
    replay = ReplayBuffer(args.replay_size)
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    rewards: list[float] = []
    total_steps = 0
    update_steps = 0
    best_eval = -float('inf')
    best_eval_episode = 0
    best_actor_state: dict[str, torch.Tensor] | None = None
    actor_frozen = False

    # writing
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'reward', 'avg10', 'eval_reward', 'best_eval', 'critic_loss', 'actor_loss', 'steps', 'replay_size', 'grad_cosine', 'tick_vs_direct_mse'])
        episode = 0
        next_eval_step = args.eval_every_steps if args.eval_every_steps > 0 else None

        # rl loop
        while args.total_timesteps > 0 and total_steps < args.total_timesteps or (args.total_timesteps <= 0 and episode < args.episodes):
            episode += 1
            obs, _ = env.reset()
            done = False
            episode_reward = 0.0
            ep_critic_losses = []
            ep_actor_losses = []
            while not done:
                # choose action
                if total_steps < args.start_steps:
                    action = env.action_space.sample()
                else:
                    state_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    with torch.no_grad():
                        action = actor(state_t).squeeze(0).cpu().numpy()
                    action = action + np.random.normal(0.0, args.exploration_noise, size=act_dim) * action_noise_scale_np
                    action = np.clip(action, action_low, action_high)

                # step environment
                next_obs, reward, terminated, truncated, _ = env.step(action.astype(np.float32))
                done = bool(terminated or truncated)

                # store transition in replay buffer
                replay.append(Transition(state=np.asarray(obs, dtype=np.float32), action=np.asarray(action, dtype=np.float32), reward=args.reward_scale * float(reward), next_state=np.asarray(next_obs, dtype=np.float32), done=done))
                obs = next_obs
                episode_reward += float(reward)
                total_steps += 1

                # warmup
                if len(replay) >= args.batch_size and total_steps >= args.update_after:
                    for _ in range(args.updates_per_step):
                        update_steps += 1
                        states, actions, batch_rewards, next_states, dones = replay.sample(args.batch_size, device)
                        with torch.no_grad():
                            noise = torch.randn_like(actions) * args.policy_noise * action_noise_scale_t
                            noise = noise.clamp(-args.noise_clip, args.noise_clip)
                            next_actions = (actor_target(next_states) + noise).clamp(-action_scale_t, action_scale_t)
                            y = td3_target(args, critic1_target, critic2_target, next_states, next_actions, batch_rewards, dones)
                        if args.critic_backend == 'pc':
                            if args.pc_critic_gradient_mode == 'bp_equiv':
                                critic1_loss_value = critic1.bp_equiv_update(critic1_opt, states, actions, y, args.grad_clip)
                                critic2_loss_value = critic2.bp_equiv_update(critic2_opt, states, actions, y, args.grad_clip)
                            else:
                                critic1_loss_value = critic1.exactlocal_update(critic1_opt, states, actions, y)
                                critic2_loss_value = critic2.exactlocal_update(critic2_opt, states, actions, y)
                            ep_critic_losses.append(critic1_loss_value + critic2_loss_value)
                        else:
                            q1 = critic1(states, actions)
                            q2 = critic2(states, actions)
                            critic1_loss = F.mse_loss(q1, y)
                            critic2_loss = F.mse_loss(q2, y)
                            critic1_opt.zero_grad()
                            critic1_loss.backward()
                            if args.grad_clip > 0:
                                nn.utils.clip_grad_norm_(critic1.parameters(), args.grad_clip)
                            critic1_opt.step()
                            critic2_opt.zero_grad()
                            critic2_loss.backward()
                            if args.grad_clip > 0:
                                nn.utils.clip_grad_norm_(critic2.parameters(), args.grad_clip)
                            critic2_opt.step()
                            ep_critic_losses.append(float((critic1_loss + critic2_loss).detach().cpu().item()))
                        if update_steps % args.policy_delay == 0:
                            if not actor_frozen:
                                if args.actor_backend == 'pc':
                                    actor_loss_value = actor.exactlocal_update(args, critic1, actor_opt, states)
                                else:
                                    actor_loss = actor_objective(args, critic1, states, actor(states))
                                    actor_opt.zero_grad()
                                    actor_loss.backward()
                                    if args.grad_clip > 0:
                                        nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                                    actor_opt.step()
                                    actor_loss_value = float(actor_loss.detach().cpu().item())
                                soft_update(actor_target, actor, args.tau)
                                ep_actor_losses.append(actor_loss_value)
                            soft_update(critic1_target, critic1, args.tau)
                            soft_update(critic2_target, critic2, args.tau)
            rewards.append(episode_reward)
            avg10 = float(np.mean(rewards[-10:]))
            eval_reward = ''
            should_eval_episode = args.eval_every > 0 and episode % args.eval_every == 0
            should_eval_step = next_eval_step is not None and total_steps >= next_eval_step
            if should_eval_episode or should_eval_step:
                eval_marker_step = total_steps
                eval_reward = evaluate(actor, args.env, args.seed + episode, device, args.eval_episodes)
                if float(eval_reward) > best_eval:
                    best_eval = float(eval_reward)
                    best_eval_episode = episode
                    best_actor_state = copy.deepcopy(actor.state_dict())
                if args.freeze_actor_after_eval > 0 and (not actor_frozen) and (float(eval_reward) >= args.freeze_actor_after_eval):
                    actor_frozen = True
                    print({'actor_frozen': True, 'episode': episode, 'eval_reward': float(eval_reward)}, flush=True)
                if next_eval_step is not None:
                    while next_eval_step <= eval_marker_step:
                        next_eval_step += args.eval_every_steps
            critic_loss = float(np.mean(ep_critic_losses)) if ep_critic_losses else 0.0
            actor_loss = float(np.mean(ep_actor_losses)) if ep_actor_losses else 0.0
            grad_cosine = ''
            tick_vs_direct_mse = ''
            if args.critic_drift_every > 0 and episode % args.critic_drift_every == 0 and (args.critic_backend == 'pc') and (len(replay) >= args.batch_size):
                d_states, d_actions, d_rewards, d_next_states, d_dones = replay.sample(args.batch_size, device)
                with torch.no_grad():
                    d_noise = torch.randn_like(d_actions) * args.policy_noise * action_scale_t
                    d_noise = d_noise.clamp(-args.noise_clip, args.noise_clip)
                    d_next_actions = (actor_target(d_next_states) + d_noise).clamp(-action_scale_t, action_scale_t)
                    d_y = td3_target(args, critic1_target, critic2_target, d_next_states, d_next_actions, d_rewards, d_dones)
                gc, tmse = critic1.measure_bp_cosine(d_states, d_actions, d_y)
                grad_cosine = gc
                tick_vs_direct_mse = tmse
                if episode % args.infotime == 0:
                    print({'episode': episode, 'grad_cosine': gc, 'tick_vs_direct_mse': tmse}, flush=True)
            if episode % args.infotime == 0:
                print({'episode': episode, 'reward': episode_reward, 'avg10': avg10, 'eval_reward': eval_reward, 'best_eval': best_eval if best_eval > -float('inf') else '', 'steps': total_steps}, flush=True)
            writer.writerow([episode, episode_reward, avg10, eval_reward, best_eval if best_eval > -float('inf') else '', critic_loss, actor_loss, total_steps, len(replay), grad_cosine, tick_vs_direct_mse])
    env.close()
    final_eval = ''
    best_checkpoint_eval = ''
    if args.final_eval_episodes > 0:
        final_eval = evaluate(actor, args.env, args.seed + 50000, device, args.final_eval_episodes)
        if best_actor_state is not None:
            actor.load_state_dict(best_actor_state)
            best_checkpoint_eval = evaluate(actor, args.env, args.seed + 60000, device, args.final_eval_episodes)
    if best_eval_episode:
        print({'best_eval': best_eval, 'best_eval_episode': best_eval_episode}, flush=True)
    if args.final_eval_episodes > 0:
        print({'final_policy_eval': final_eval, 'best_checkpoint_eval': best_checkpoint_eval, 'final_eval_episodes': args.final_eval_episodes}, flush=True)
    return rewards

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='InvertedPendulum-v5')
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--total-timesteps', type=int, default=0, help='If > 0, train until this many environment steps instead of using --episodes')
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--discount', type=float, default=0.99)
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--lr-actor', type=float, default=0.001)
    parser.add_argument('--lr-critic', type=float, default=0.001)
    parser.add_argument('--actor-backend', choices=['bp', 'pc'], default='bp')
    parser.add_argument('--critic-backend', choices=['bp', 'pc'], default='bp')
    parser.add_argument('--critic-semantics', choices=['q', 'aif'], default='q')
    parser.add_argument('--gamma-pc', type=float, default=0.2)
    parser.add_argument('--pc-query', type=int, default=100)
    parser.add_argument('--pc-critic-value-scale', type=float, default=100.0)
    parser.add_argument('--pc-critic-gradient-mode', choices=['exactlocal', 'bp_equiv'], default='exactlocal')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--replay-size', type=int, default=1000000)
    parser.add_argument('--start-steps', type=int, default=25000)
    parser.add_argument('--update-after', type=int, default=1000)
    parser.add_argument('--updates-per-step', type=int, default=1)
    parser.add_argument('--policy-delay', type=int, default=2)
    parser.add_argument('--exploration-noise', type=float, default=0.1)
    parser.add_argument('--policy-noise', type=float, default=0.2)
    parser.add_argument('--noise-clip', type=float, default=0.5)
    parser.add_argument('--scale-action-noise', action='store_true', help='Use legacy action-range-relative noise instead of SB3-style absolute action-unit noise')
    parser.add_argument('--reward-scale', type=float, default=1.0)
    parser.add_argument('--grad-clip', type=float, default=0.0)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--eval-every-steps', type=int, default=0, help='Evaluate every N environment steps, matching SB3-style reporting')
    parser.add_argument('--eval-episodes', type=int, default=5)
    parser.add_argument('--final-eval-episodes', type=int, default=10)
    parser.add_argument('--freeze-actor-after-eval', type=float, default=0.0, help='Freeze actor updates once eval reaches this threshold (0 = disabled)')
    parser.add_argument('--critic-drift-every', type=int, default=0, help='Measure PC critic grad cosine vs BP every N episodes (0 = disabled)')
    parser.add_argument('--infotime', type=int, default=10)
    parser.add_argument('--out-csv', default='python_runs/mujoco_td3.csv')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--print-device', action='store_true')
    return parser.parse_args()

# === MuJoCo DDPG runner ===

import argparse
import copy
import csv
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def ddpg_set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def ddpg_select_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('Requested --device cuda but torch.cuda.is_available() is false')
    return torch.device(name)

class ddpg_Actor(nn.Module):

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, action_scale: np.ndarray):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, act_dim)
        self.register_buffer('action_scale', torch.as_tensor(action_scale, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(states))
        x = F.relu(self.fc2(x))
        return self.action_scale * torch.tanh(self.out(x))

class ddpg_PCActor(ddpg_Actor):
    """Exact-local deterministic policy for vector continuous actions."""

    def exactlocal_update(self, critic: nn.Module, optimizer: torch.optim.Optimizer, states: torch.Tensor, grad_clip: float) -> float:
        z1 = self.fc1(states)
        h1 = F.relu(z1)
        z2 = self.fc2(h1)
        h2 = F.relu(z2)
        z3 = self.out(h2)
        actions = self.action_scale * torch.tanh(z3)
        action_probe = actions.detach().requires_grad_(True)
        actor_loss = -critic(states, action_probe).mean()
        grad_actions, = torch.autograd.grad(actor_loss, action_probe)
        with torch.no_grad():
            batch = states.shape[0]
            dz3 = grad_actions * self.action_scale * (1.0 - torch.tanh(z3).square())
            dz2 = dz3 @ self.out.weight * (z2 > 0.0).float()
            dz1 = dz2 @ self.fc2.weight * (z1 > 0.0).float()
            self.out.weight.grad = (dz3.T @ h2 / batch).detach().clone()
            self.out.bias.grad = dz3.mean(dim=0).detach().clone()
            self.fc2.weight.grad = (dz2.T @ h1 / batch).detach().clone()
            self.fc2.bias.grad = dz2.mean(dim=0).detach().clone()
            self.fc1.weight.grad = (dz1.T @ states / batch).detach().clone()
            self.fc1.bias.grad = dz1.mean(dim=0).detach().clone()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(self.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(actor_loss.detach().cpu().item())

class ddpg_Critic(nn.Module):

    def __init__(self, obs_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim + act_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([states, actions], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

class ddpg_PCCritic(nn.Module):

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, gamma_pc: float, query_ticks: int, q_scale: float):
        super().__init__()
        self.hidden = hidden
        self.gamma_pc = gamma_pc
        self.query_ticks = query_ticks
        self.q_scale = q_scale
        self.fc1 = nn.Linear(obs_dim + act_dim, hidden)
        self.out = nn.Linear(hidden, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def _input(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return torch.cat([states, actions], dim=1)

    def forward_norm(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.out(F.relu(self.fc1(self._input(states, actions))))

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.forward_norm(states, actions) * self.q_scale

    def tick_query_norm(self, states: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self._input(states, actions)
        batch = inputs.shape[0]
        x1 = torch.full((batch, self.hidden), 0.001, dtype=inputs.dtype, device=inputs.device)
        x0 = torch.full((batch, 1), 0.001, dtype=inputs.dtype, device=inputs.device)
        back0 = torch.zeros((batch, self.hidden), dtype=inputs.dtype, device=inputs.device)
        for _ in range(self.query_ticks):
            mu1 = F.linear(inputs, self.fc1.weight, self.fc1.bias)
            eps1 = x1 - mu1
            x1 = x1 + self.gamma_pc * (back0 - eps1)
            hidden_phi = F.relu(x1)
            mu0 = F.linear(hidden_phi, self.out.weight, self.out.bias)
            eps0 = x0 - mu0
            back0 = eps0 @ self.out.weight
            x0 = x0 - self.gamma_pc * eps0
        return (x0, x1)

    def exactlocal_update(self, optimizer: torch.optim.Optimizer, states: torch.Tensor, actions: torch.Tensor, targets: torch.Tensor) -> float:
        with torch.no_grad():
            inputs = self._input(states, actions)
            pred_norm, hidden_state = self.tick_query_norm(states, actions)
            target_norm = targets / self.q_scale
            out_delta = pred_norm - target_norm
            hidden_phi = F.relu(hidden_state)
            hidden_delta = out_delta @ self.out.weight * (hidden_state > 0.0).float()
            batch = states.shape[0]
            loss = F.mse_loss(pred_norm * self.q_scale, targets)
            self.out.weight.grad = (out_delta.T @ hidden_phi / batch).detach().clone()
            self.out.bias.grad = out_delta.mean(dim=0).detach().clone()
            self.fc1.weight.grad = (hidden_delta.T @ inputs / batch).detach().clone()
            self.fc1.bias.grad = hidden_delta.mean(dim=0).detach().clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(loss.detach().cpu().item())

@dataclass
class ddpg_Transition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool

class ddpg_ReplayBuffer:

    def __init__(self, capacity: int):
        self.data: Deque[ddpg_Transition] = deque(maxlen=capacity)

    def append(self, item: ddpg_Transition) -> None:
        self.data.append(item)

    def __len__(self) -> int:
        return len(self.data)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        batch = random.sample(self.data, batch_size)
        states = torch.as_tensor(np.stack([t.state for t in batch]), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.stack([t.action for t in batch]), dtype=torch.float32, device=device)
        rewards = torch.as_tensor([[t.reward] for t in batch], dtype=torch.float32, device=device)
        next_states = torch.as_tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32, device=device)
        dones = torch.as_tensor([[t.done] for t in batch], dtype=torch.float32, device=device)
        return (states, actions, rewards, next_states, dones)

def ddpg_soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.mul_(1.0 - tau).add_(source_param, alpha=tau)

def ddpg_hard_update(target: nn.Module, source: nn.Module) -> None:
    target.load_state_dict(source.state_dict())

def ddpg_make_env(env_name: str, seed: int | None=None) -> gym.Env:
    env = gym.make(env_name)
    if seed is not None:
        env.reset(seed=seed)
        try:
            env.action_space.seed(seed)
        except AttributeError:
            pass
    return env

def ddpg_evaluate(actor: nn.Module, env_name: str, seed: int, device: torch.device, episodes: int) -> float:
    env = ddpg_make_env(env_name)
    rewards = []
    for idx in range(episodes):
        obs, _ = env.reset(seed=seed + 10000 + idx)
        done = False
        total = 0.0
        while not done:
            state_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action = actor(state_t).squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(action.astype(np.float32))
            total += float(reward)
            done = bool(terminated or truncated)
        rewards.append(total)
    env.close()
    return float(np.mean(rewards))

def ddpg_current_exploration_noise(args: argparse.Namespace, episode: int) -> float:
    if args.exploration_noise_decay_episodes <= 0:
        return args.exploration_noise
    frac = min(1.0, episode / args.exploration_noise_decay_episodes)
    return args.exploration_noise + frac * (args.exploration_noise_final - args.exploration_noise)

def ddpg_run(args: argparse.Namespace) -> tuple[list[float], list[float], list[float]]:
    ddpg_set_seed(args.seed)
    device = ddpg_select_device(args.device)
    env = ddpg_make_env(args.env, args.seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    action_low = np.asarray(env.action_space.low, dtype=np.float32)
    action_high = np.asarray(env.action_space.high, dtype=np.float32)
    if not np.allclose(action_low, -action_high):
        raise ValueError('This runner currently expects symmetric continuous action bounds')
    action_scale = action_high
    if args.print_device:
        print({'device': str(device), 'env': args.env, 'obs_dim': obs_dim, 'act_dim': act_dim, 'action_scale': action_scale.tolist()}, flush=True)
    actor_cls = ddpg_PCActor if args.actor_backend == 'pc' else ddpg_Actor
    actor = actor_cls(obs_dim, act_dim, args.hidden, action_scale).to(device)
    actor_target = actor_cls(obs_dim, act_dim, args.hidden, action_scale).to(device)
    if args.critic_backend == 'bp':
        critic = ddpg_Critic(obs_dim, act_dim, args.hidden).to(device)
        critic_target = ddpg_Critic(obs_dim, act_dim, args.hidden).to(device)
    else:
        critic = ddpg_PCCritic(obs_dim, act_dim, args.hidden, args.gamma_pc, args.pc_query, args.pc_critic_q_scale).to(device)
        critic_target = ddpg_PCCritic(obs_dim, act_dim, args.hidden, args.gamma_pc, args.pc_query, args.pc_critic_q_scale).to(device)
    ddpg_hard_update(actor_target, actor)
    ddpg_hard_update(critic_target, critic)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_actor)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr_critic)
    replay = ddpg_ReplayBuffer(args.replay_size)
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    rewards: list[float] = []
    critic_losses: list[float] = []
    actor_losses: list[float] = []
    total_steps = 0
    best_eval = -float('inf')
    best_eval_episode = 0
    best_actor_state: dict[str, torch.Tensor] | None = None
    actor_updates_frozen = False
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'reward', 'avg10', 'eval_reward', 'best_eval', 'critic_loss', 'actor_loss', 'steps', 'replay_size', 'exploration_noise', 'actor_updates_frozen'])
        for episode in range(1, args.episodes + 1):
            obs, _ = env.reset()
            noise_std = ddpg_current_exploration_noise(args, episode)
            episode_reward = 0.0
            ep_critic_losses = []
            ep_actor_losses = []
            done = False
            while not done:
                if total_steps < args.start_steps:
                    action = env.action_space.sample()
                else:
                    state_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    with torch.no_grad():
                        action = actor(state_t).squeeze(0).cpu().numpy()
                    action = action + np.random.normal(0.0, noise_std, size=act_dim) * action_scale
                    action = np.clip(action, action_low, action_high)
                next_obs, reward, terminated, truncated, _ = env.step(action.astype(np.float32))
                done = bool(terminated or truncated)
                replay.append(ddpg_Transition(state=np.asarray(obs, dtype=np.float32), action=np.asarray(action, dtype=np.float32), reward=args.reward_scale * float(reward), next_state=np.asarray(next_obs, dtype=np.float32), done=done))
                obs = next_obs
                episode_reward += float(reward)
                total_steps += 1
                if len(replay) >= args.batch_size and total_steps >= args.update_after:
                    for _ in range(args.updates_per_step):
                        states, actions, batch_rewards, next_states, dones = replay.sample(args.batch_size, device)
                        with torch.no_grad():
                            next_actions = actor_target(next_states)
                            target_q = critic_target(next_states, next_actions)
                            y = batch_rewards + args.discount * (1.0 - dones) * target_q
                        if args.critic_backend == 'pc' and args.pc_critic_mode == 'exactlocal':
                            critic_loss_value = critic.exactlocal_update(critic_opt, states, actions, y)
                        else:
                            q = critic(states, actions)
                            if args.critic_backend == 'pc':
                                critic_loss = F.mse_loss(q / args.pc_critic_q_scale, y / args.pc_critic_q_scale)
                            else:
                                critic_loss = F.mse_loss(q, y)
                            critic_opt.zero_grad()
                            critic_loss.backward()
                            if args.grad_clip > 0:
                                nn.utils.clip_grad_norm_(critic.parameters(), args.grad_clip)
                            critic_opt.step()
                            critic_loss_value = float(critic_loss.detach().cpu().item())
                        ep_critic_losses.append(critic_loss_value)
                        if total_steps % args.policy_delay == 0 and (not actor_updates_frozen):
                            if args.actor_backend == 'pc' and args.pc_actor_mode == 'exactlocal':
                                actor_loss_value = actor.exactlocal_update(critic, actor_opt, states, args.grad_clip)
                            else:
                                actor_loss = -critic(states, actor(states)).mean()
                                actor_opt.zero_grad()
                                actor_loss.backward()
                                if args.grad_clip > 0:
                                    nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                                actor_opt.step()
                                actor_loss_value = float(actor_loss.detach().cpu().item())
                            ddpg_soft_update(actor_target, actor, args.tau)
                            ddpg_soft_update(critic_target, critic, args.tau)
                            ep_actor_losses.append(actor_loss_value)
            rewards.append(episode_reward)
            avg10 = float(np.mean(rewards[-10:]))
            eval_reward = ''
            if args.eval_every > 0 and episode % args.eval_every == 0:
                eval_reward = ddpg_evaluate(actor, args.env, args.seed + episode, device, args.eval_episodes)
                if float(eval_reward) > best_eval:
                    best_eval = float(eval_reward)
                    best_eval_episode = episode
                    best_actor_state = copy.deepcopy(actor.state_dict())
                if args.freeze_actor_after_eval > 0 and float(eval_reward) >= args.freeze_actor_after_eval:
                    actor_updates_frozen = True
            critic_loss = float(np.mean(ep_critic_losses)) if ep_critic_losses else 0.0
            actor_loss = float(np.mean(ep_actor_losses)) if ep_actor_losses else 0.0
            critic_losses.append(critic_loss)
            actor_losses.append(actor_loss)
            if episode % args.infotime == 0:
                print({'episode': episode, 'reward': episode_reward, 'avg10': avg10, 'eval_reward': eval_reward, 'best_eval': best_eval if best_eval > -float('inf') else '', 'noise': noise_std, 'actor_frozen': actor_updates_frozen, 'steps': total_steps}, flush=True)
            writer.writerow([episode, episode_reward, avg10, eval_reward, best_eval if best_eval > -float('inf') else '', critic_loss, actor_loss, total_steps, len(replay), noise_std, actor_updates_frozen])
    env.close()
    final_eval = ''
    best_checkpoint_eval = ''
    if args.final_eval_episodes > 0:
        final_eval = ddpg_evaluate(actor, args.env, args.seed + 50000, device, args.final_eval_episodes)
        if best_actor_state is not None:
            actor.load_state_dict(best_actor_state)
            best_checkpoint_eval = ddpg_evaluate(actor, args.env, args.seed + 60000, device, args.final_eval_episodes)
    if best_eval_episode:
        print({'best_eval': best_eval, 'best_eval_episode': best_eval_episode}, flush=True)
    if args.final_eval_episodes > 0:
        print({'final_policy_eval': final_eval, 'best_checkpoint_eval': best_checkpoint_eval, 'final_eval_episodes': args.final_eval_episodes}, flush=True)
    return (rewards, critic_losses, actor_losses)

def ddpg_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='InvertedPendulum-v5')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--discount', type=float, default=0.99)
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--lr-actor', type=float, default=0.0001)
    parser.add_argument('--lr-critic', type=float, default=0.001)
    parser.add_argument('--actor-backend', choices=['bp', 'pc'], default='bp')
    parser.add_argument('--pc-actor-mode', choices=['fast', 'exactlocal'], default='fast')
    parser.add_argument('--critic-backend', choices=['bp', 'pc'], default='bp')
    parser.add_argument('--pc-critic-mode', choices=['fast', 'exactlocal'], default='fast')
    parser.add_argument('--pc-critic-q-scale', type=float, default=100.0)
    parser.add_argument('--pc-query', type=int, default=100)
    parser.add_argument('--gamma-pc', type=float, default=0.2)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--replay-size', type=int, default=500000)
    parser.add_argument('--start-steps', type=int, default=1000)
    parser.add_argument('--update-after', type=int, default=1000)
    parser.add_argument('--updates-per-step', type=int, default=1)
    parser.add_argument('--policy-delay', type=int, default=2)
    parser.add_argument('--exploration-noise', type=float, default=0.1)
    parser.add_argument('--exploration-noise-final', type=float, default=0.1)
    parser.add_argument('--exploration-noise-decay-episodes', type=int, default=0)
    parser.add_argument('--freeze-actor-after-eval', type=float, default=0.0)
    parser.add_argument('--reward-scale', type=float, default=1.0)
    parser.add_argument('--grad-clip', type=float, default=0.0)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--eval-episodes', type=int, default=3)
    parser.add_argument('--final-eval-episodes', type=int, default=5)
    parser.add_argument('--infotime', type=int, default=10)
    parser.add_argument('--out-csv', default='python_runs/mujoco_ddpg.csv')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--print-device', action='store_true')
    return parser.parse_args()

# === Stable-Baselines3 TD3 runner ===

import argparse
import csv
import os
import random
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import set_random_seed

def sb3_evaluate_policy(model: TD3, env_name: str, seed: int, episodes: int) -> float:
    env = gym.make(env_name)
    rewards = []
    for idx in range(episodes):
        obs, _ = env.reset(seed=seed + idx)
        done = False
        total = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = bool(terminated or truncated)
        rewards.append(total)
    env.close()
    return float(np.mean(rewards))

class sb3_EvalCsvCallback(BaseCallback):

    def __init__(self, env_name: str, seed: int, eval_freq: int, eval_episodes: int, csv_path: str):
        super().__init__()
        self.env_name = env_name
        self.seed = seed
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.csv_path = csv_path
        self.best_eval = -float('inf')
        self.best_step = 0

    def _on_training_start(self) -> None:
        os.makedirs(os.path.dirname(self.csv_path) or '.', exist_ok=True)
        self.file = open(self.csv_path, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['timesteps', 'eval_reward', 'best_eval', 'best_step'])

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.num_timesteps % self.eval_freq == 0:
            eval_reward = sb3_evaluate_policy(self.model, self.env_name, self.seed + 100000 + self.num_timesteps, self.eval_episodes)
            if eval_reward > self.best_eval:
                self.best_eval = eval_reward
                self.best_step = self.num_timesteps
            print({'timesteps': self.num_timesteps, 'eval_reward': eval_reward, 'best_eval': self.best_eval, 'best_step': self.best_step}, flush=True)
            self.writer.writerow([self.num_timesteps, eval_reward, self.best_eval, self.best_step])
            self.file.flush()
        return True

    def _on_training_end(self) -> None:
        self.file.close()

def sb3_run(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    set_random_seed(args.seed)
    env = gym.make(args.env)
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    action_dim = int(np.prod(env.action_space.shape))
    action_noise = NormalActionNoise(mean=np.zeros(action_dim), sigma=args.action_noise * np.ones(action_dim))
    policy_kwargs = {'net_arch': [args.hidden, args.hidden]}
    model = TD3('MlpPolicy', env, learning_rate=args.learning_rate, buffer_size=args.buffer_size, learning_starts=args.learning_starts, batch_size=args.batch_size, tau=args.tau, gamma=args.gamma, train_freq=(args.train_freq, 'step'), gradient_steps=args.gradient_steps, action_noise=action_noise, policy_delay=args.policy_delay, target_policy_noise=args.target_policy_noise, target_noise_clip=args.target_noise_clip, policy_kwargs=policy_kwargs, seed=args.seed, device=args.device, verbose=0)
    callback = sb3_EvalCsvCallback(args.env, args.seed, args.eval_freq, args.eval_episodes, args.out_csv)
    model.learn(total_timesteps=args.total_timesteps, callback=callback, progress_bar=False)
    final_eval = sb3_evaluate_policy(model, args.env, args.seed + 500000, args.final_eval_episodes)
    print({'env': args.env, 'timesteps': args.total_timesteps, 'final_eval': final_eval, 'best_eval': callback.best_eval, 'best_step': callback.best_step, 'csv': args.out_csv}, flush=True)
    env.close()

def sb3_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='InvertedPendulum-v5')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--total-timesteps', type=int, default=100000)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=0.0003)
    parser.add_argument('--buffer-size', type=int, default=1000000)
    parser.add_argument('--learning-starts', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--train-freq', type=int, default=1)
    parser.add_argument('--gradient-steps', type=int, default=1)
    parser.add_argument('--policy-delay', type=int, default=2)
    parser.add_argument('--action-noise', type=float, default=0.1)
    parser.add_argument('--target-policy-noise', type=float, default=0.2)
    parser.add_argument('--target-noise-clip', type=float, default=0.5)
    parser.add_argument('--eval-freq', type=int, default=5000)
    parser.add_argument('--eval-episodes', type=int, default=5)
    parser.add_argument('--final-eval-episodes', type=int, default=10)
    parser.add_argument('--out-csv', default='python_runs/mujoco_sb3_td3.csv')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    return parser.parse_args()

# === Pendulum DDPG runner ===

import argparse
import csv
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
pendulum_STATE_SIZE = 3
pendulum_ACTION_SIZE = 1
PENDULUM_ACTION_LIMIT = 2.0

def set_pendulum_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def pendulum_select_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('Requested --device cuda but torch.cuda.is_available() is false')
    return torch.device(name)

class PendulumActor(nn.Module):

    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(pendulum_STATE_SIZE, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, pendulum_ACTION_SIZE)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(states))
        x = F.relu(self.fc2(x))
        return PENDULUM_ACTION_LIMIT * torch.tanh(self.out(x))

class PendulumPCActor(PendulumActor):
    """PC-shaped deterministic policy for continuous actions.

    Fast mode uses the normal autograd bridge. Exact-local mode asks the critic
    for the action-gradient, then applies derivative-gated local layer updates.
    """

    def exactlocal_update(self, critic: nn.Module, optimizer: torch.optim.Optimizer, states: torch.Tensor, grad_clip: float) -> float:
        z1 = self.fc1(states)
        h1 = F.relu(z1)
        z2 = self.fc2(h1)
        h2 = F.relu(z2)
        z3 = self.out(h2)
        actions = PENDULUM_ACTION_LIMIT * torch.tanh(z3)
        action_probe = actions.detach().requires_grad_(True)
        actor_loss = -critic(states, action_probe).mean()
        grad_actions, = torch.autograd.grad(actor_loss, action_probe)
        with torch.no_grad():
            batch = states.shape[0]
            dz3 = grad_actions * PENDULUM_ACTION_LIMIT * (1.0 - torch.tanh(z3).square())
            dz2 = dz3 @ self.out.weight * (z2 > 0.0).float()
            dz1 = dz2 @ self.fc2.weight * (z1 > 0.0).float()
            grad_out_w = dz3.T @ h2 / batch
            grad_out_b = dz3.mean(dim=0)
            grad_fc2_w = dz2.T @ h1 / batch
            grad_fc2_b = dz2.mean(dim=0)
            grad_fc1_w = dz1.T @ states / batch
            grad_fc1_b = dz1.mean(dim=0)
        optimizer.zero_grad()
        self.out.weight.grad = grad_out_w.detach().clone()
        self.out.bias.grad = grad_out_b.detach().clone()
        self.fc2.weight.grad = grad_fc2_w.detach().clone()
        self.fc2.bias.grad = grad_fc2_b.detach().clone()
        self.fc1.weight.grad = grad_fc1_w.detach().clone()
        self.fc1.bias.grad = grad_fc1_b.detach().clone()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(self.parameters(), grad_clip)
        optimizer.step()
        return float(actor_loss.detach().cpu().item())

class PendulumCritic(nn.Module):

    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(pendulum_STATE_SIZE + pendulum_ACTION_SIZE, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([states, actions], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

class PendulumPCCritic(nn.Module):
    """PC-shaped one-hidden-layer Q critic.

    The fast mode trains the same parameters with a normalized MSE loss. The
    exact-local mode uses tick-settled hidden activity plus an explicit output
    error/back-vector update, matching the CartPole exact-local critic story.
    """

    def __init__(self, hidden: int, gamma_pc: float, query_ticks: int, q_scale: float):
        super().__init__()
        self.hidden = hidden
        self.gamma_pc = gamma_pc
        self.query_ticks = query_ticks
        self.q_scale = q_scale
        self.fc1 = nn.Linear(pendulum_STATE_SIZE + pendulum_ACTION_SIZE, hidden)
        self.out = nn.Linear(hidden, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.uniform_(self.out.weight, -0.003, 0.003)
        nn.init.zeros_(self.out.bias)

    def _input(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return torch.cat([states, actions], dim=1)

    def forward_norm(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(self._input(states, actions)))
        return self.out(x)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.forward_norm(states, actions) * self.q_scale

    def tick_query_norm(self, states: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self._input(states, actions)
        batch = inputs.shape[0]
        x1 = torch.full((batch, self.hidden), 0.001, dtype=inputs.dtype, device=inputs.device)
        x0 = torch.full((batch, 1), 0.001, dtype=inputs.dtype, device=inputs.device)
        back0 = torch.zeros((batch, self.hidden), dtype=inputs.dtype, device=inputs.device)
        for _ in range(self.query_ticks):
            mu1 = F.linear(inputs, self.fc1.weight, self.fc1.bias)
            eps1 = x1 - mu1
            x1 = x1 + self.gamma_pc * (back0 - eps1)
            hidden_phi = F.relu(x1)
            mu0 = F.linear(hidden_phi, self.out.weight, self.out.bias)
            eps0 = x0 - mu0
            back0 = eps0 @ self.out.weight
            x0 = x0 - self.gamma_pc * eps0
        return (x0, x1)

    def tick_query(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        q_norm, _ = self.tick_query_norm(states, actions)
        return q_norm * self.q_scale

    def exactlocal_update(self, optimizer: torch.optim.Optimizer, states: torch.Tensor, actions: torch.Tensor, targets: torch.Tensor) -> float:
        with torch.no_grad():
            inputs = self._input(states, actions)
            pred_norm, hidden_state = self.tick_query_norm(states, actions)
            target_norm = targets / self.q_scale
            out_delta = pred_norm - target_norm
            hidden_phi = F.relu(hidden_state)
            hidden_delta = out_delta @ self.out.weight * (hidden_state > 0.0).float()
            batch = states.shape[0]
            grad_out_w = out_delta.T @ hidden_phi / batch
            grad_out_b = out_delta.mean(dim=0)
            grad_fc1_w = hidden_delta.T @ inputs / batch
            grad_fc1_b = hidden_delta.mean(dim=0)
            loss = F.mse_loss(pred_norm * self.q_scale, targets)
        optimizer.zero_grad()
        self.out.weight.grad = grad_out_w.detach().clone()
        self.out.bias.grad = grad_out_b.detach().clone()
        self.fc1.weight.grad = grad_fc1_w.detach().clone()
        self.fc1.bias.grad = grad_fc1_b.detach().clone()
        optimizer.step()
        return float(loss.detach().cpu().item())

@dataclass
class PendulumTransition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool

class pendulum_ReplayBuffer:

    def __init__(self, capacity: int):
        self.data: Deque[PendulumTransition] = deque(maxlen=capacity)

    def append(self, item: PendulumTransition) -> None:
        self.data.append(item)

    def __len__(self) -> int:
        return len(self.data)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        batch = random.sample(self.data, batch_size)
        states = torch.as_tensor(np.stack([t.state for t in batch]), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.stack([t.action for t in batch]), dtype=torch.float32, device=device)
        rewards = torch.as_tensor([[t.reward] for t in batch], dtype=torch.float32, device=device)
        next_states = torch.as_tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32, device=device)
        dones = torch.as_tensor([[t.done] for t in batch], dtype=torch.float32, device=device)
        return (states, actions, rewards, next_states, dones)

def pendulum_soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.mul_(1.0 - tau).add_(source_param, alpha=tau)

def pendulum_hard_update(target: nn.Module, source: nn.Module) -> None:
    target.load_state_dict(source.state_dict())

def pendulum_evaluate(actor: nn.Module, env_name: str, seed: int, device: torch.device, episodes: int) -> float:
    env = gym.make(env_name)
    rewards = []
    for idx in range(episodes):
        obs, _ = env.reset(seed=seed + 10000 + idx)
        total = 0.0
        done = False
        while not done:
            state_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action = actor(state_t).squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = bool(terminated or truncated)
        rewards.append(total)
    env.close()
    return float(np.mean(rewards))

def pendulum_run(args: argparse.Namespace) -> tuple[list[float], list[float], list[float]]:
    set_pendulum_seed(args.seed)
    device = pendulum_select_device(args.device)
    if args.print_device:
        print(f'using device: {device}')
    env = gym.make(args.env)
    env.reset(seed=args.seed)
    try:
        env.action_space.seed(args.seed)
    except AttributeError:
        pass
    actor_cls = PendulumPCActor if args.actor_backend == 'pc' else PendulumActor
    actor = actor_cls(args.hidden).to(device)
    if args.critic_backend == 'bp':
        critic = PendulumCritic(args.hidden).to(device)
        critic_target = PendulumCritic(args.hidden).to(device)
    else:
        critic = PendulumPCCritic(args.hidden, args.gamma_pc, args.pc_query, args.pc_critic_q_scale).to(device)
        critic_target = PendulumPCCritic(args.hidden, args.gamma_pc, args.pc_query, args.pc_critic_q_scale).to(device)
    actor_target = actor_cls(args.hidden).to(device)
    pendulum_hard_update(actor_target, actor)
    pendulum_hard_update(critic_target, critic)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr_actor)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr_critic)
    replay = pendulum_ReplayBuffer(args.replay_size)
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    rewards: list[float] = []
    eval_rewards: list[float] = []
    critic_losses: list[float] = []
    actor_losses: list[float] = []
    total_steps = 0
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'reward', 'avg10', 'eval_reward', 'critic_loss', 'actor_loss', 'steps', 'replay_size'])
        for episode in range(1, args.episodes + 1):
            obs, _ = env.reset()
            episode_reward = 0.0
            ep_critic_losses = []
            ep_actor_losses = []
            done = False
            while not done:
                if total_steps < args.start_steps:
                    action = env.action_space.sample()
                else:
                    state_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    with torch.no_grad():
                        action = actor(state_t).squeeze(0).cpu().numpy()
                    action = action + np.random.normal(0.0, args.exploration_noise, size=pendulum_ACTION_SIZE)
                    action = np.clip(action, -PENDULUM_ACTION_LIMIT, PENDULUM_ACTION_LIMIT)
                next_obs, reward, terminated, truncated, _ = env.step(action.astype(np.float32))
                done = bool(terminated or truncated)
                replay.append(PendulumTransition(state=np.asarray(obs, dtype=np.float32), action=np.asarray(action, dtype=np.float32), reward=args.reward_scale * float(reward), next_state=np.asarray(next_obs, dtype=np.float32), done=done))
                obs = next_obs
                episode_reward += float(reward)
                total_steps += 1
                if len(replay) >= args.batch_size and total_steps >= args.update_after:
                    for _ in range(args.updates_per_step):
                        states, actions, batch_rewards, next_states, dones = replay.sample(args.batch_size, device)
                        with torch.no_grad():
                            next_actions = actor_target(next_states)
                            target_q = critic_target(next_states, next_actions)
                            y = batch_rewards + args.discount * (1.0 - dones) * target_q
                        if args.critic_backend == 'pc' and args.pc_critic_mode == 'exactlocal':
                            critic_loss_value = critic.exactlocal_update(critic_opt, states, actions, y)
                        else:
                            q = critic(states, actions)
                            if args.critic_backend == 'pc':
                                critic_loss = F.mse_loss(q / args.pc_critic_q_scale, y / args.pc_critic_q_scale)
                            else:
                                critic_loss = F.mse_loss(q, y)
                            critic_opt.zero_grad()
                            critic_loss.backward()
                            if args.grad_clip > 0:
                                nn.utils.clip_grad_norm_(critic.parameters(), args.grad_clip)
                            critic_opt.step()
                            critic_loss_value = float(critic_loss.detach().cpu().item())
                        ep_critic_losses.append(critic_loss_value)
                        if total_steps % args.policy_delay == 0:
                            if args.actor_backend == 'pc' and args.pc_actor_mode == 'exactlocal':
                                actor_loss_value = actor.exactlocal_update(critic, actor_opt, states, args.grad_clip)
                            else:
                                actor_loss = -critic(states, actor(states)).mean()
                                actor_opt.zero_grad()
                                actor_loss.backward()
                                if args.grad_clip > 0:
                                    nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                                actor_opt.step()
                                actor_loss_value = float(actor_loss.detach().cpu().item())
                            pendulum_soft_update(actor_target, actor, args.tau)
                            pendulum_soft_update(critic_target, critic, args.tau)
                            ep_actor_losses.append(actor_loss_value)
            rewards.append(episode_reward)
            avg10 = float(np.mean(rewards[-10:]))
            eval_reward = ''
            if args.eval_every > 0 and episode % args.eval_every == 0:
                eval_reward = pendulum_evaluate(actor, args.env, args.seed + episode, device, args.eval_episodes)
                eval_rewards.append(float(eval_reward))
            critic_loss = float(np.mean(ep_critic_losses)) if ep_critic_losses else 0.0
            actor_loss = float(np.mean(ep_actor_losses)) if ep_actor_losses else 0.0
            critic_losses.append(critic_loss)
            actor_losses.append(actor_loss)
            if episode % args.infotime == 0:
                print({'episode': episode, 'reward': episode_reward, 'avg10': avg10, 'eval_reward': eval_reward, 'steps': total_steps}, flush=True)
            writer.writerow([episode, episode_reward, avg10, eval_reward, critic_loss, actor_loss, total_steps, len(replay)])
    env.close()
    return (rewards, critic_losses, actor_losses)

def pendulum_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='Pendulum-v1')
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--discount', type=float, default=0.99)
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--lr-actor', type=float, default=0.0001)
    parser.add_argument('--lr-critic', type=float, default=0.001)
    parser.add_argument('--actor-backend', choices=['bp', 'pc'], default='bp')
    parser.add_argument('--pc-actor-mode', choices=['fast', 'exactlocal'], default='fast')
    parser.add_argument('--critic-backend', choices=['bp', 'pc'], default='bp')
    parser.add_argument('--pc-critic-mode', choices=['fast', 'exactlocal'], default='fast')
    parser.add_argument('--pc-critic-q-scale', type=float, default=10.0)
    parser.add_argument('--pc-query', type=int, default=100)
    parser.add_argument('--gamma-pc', type=float, default=0.2)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--replay-size', type=int, default=200000)
    parser.add_argument('--start-steps', type=int, default=1000)
    parser.add_argument('--update-after', type=int, default=1000)
    parser.add_argument('--updates-per-step', type=int, default=1)
    parser.add_argument('--policy-delay', type=int, default=2)
    parser.add_argument('--exploration-noise', type=float, default=0.1)
    parser.add_argument('--reward-scale', type=float, default=0.1)
    parser.add_argument('--grad-clip', type=float, default=0.0)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--eval-episodes', type=int, default=3)
    parser.add_argument('--infotime', type=int, default=10)
    parser.add_argument('--out-csv', default='python_runs/pendulum_ddpg.csv')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--print-device', action='store_true')
    return parser.parse_args()


MUJOCO_COMMANDS = {
    "td3": (parse_args, run, "td3"),
    "ddpg": (ddpg_parse_args, ddpg_run, "ddpg"),
    "mujoco-ddpg": (ddpg_parse_args, ddpg_run, "ddpg"),
    "sb3-td3": (sb3_parse_args, sb3_run, "sb3"),
    "pendulum-ddpg": (pendulum_parse_args, pendulum_run, "pendulum"),
}


def _run_with_argv(parse_fn, run_fn, argv):
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0], *argv]
        parsed = parse_fn()
        result = run_fn(parsed)
    finally:
        sys.argv = old_argv
    return parsed, result


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in MUJOCO_COMMANDS:
        parse_fn, run_fn, label = MUJOCO_COMMANDS[sys.argv[1]]
        parsed, result = _run_with_argv(parse_fn, run_fn, sys.argv[2:])
        if label == "td3":
            rewards = result
            print({
                "episodes": len(rewards),
                "target_episodes": parsed.episodes,
                "target_timesteps": parsed.total_timesteps,
                "final_avg10": float(np.mean(rewards[-10:])) if rewards else 0.0,
                "best": float(np.max(rewards)) if rewards else 0.0,
                "csv": parsed.out_csv,
            })
        elif label in ("ddpg", "pendulum"):
            rewards, _, _ = result
            print({
                "episodes": parsed.episodes,
                "final_avg10": float(np.mean(rewards[-10:])) if rewards else 0.0,
                "best": float(np.max(rewards)) if rewards else 0.0,
                "csv": parsed.out_csv,
            })
        return
    command_parser = argparse.ArgumentParser(description="Run continuous-control Python RTL experiments.")
    command_parser.add_argument("command", choices=sorted(MUJOCO_COMMANDS))
    command_args, rest = command_parser.parse_known_args()
    parse_fn, run_fn, label = MUJOCO_COMMANDS[command_args.command]
    parsed, result = _run_with_argv(parse_fn, run_fn, rest)
    if label == "td3":
        rewards = result
        print({
            "episodes": len(rewards),
            "target_episodes": parsed.episodes,
            "target_timesteps": parsed.total_timesteps,
            "final_avg10": float(np.mean(rewards[-10:])) if rewards else 0.0,
            "best": float(np.max(rewards)) if rewards else 0.0,
            "csv": parsed.out_csv,
        })
    elif label in ("ddpg", "pendulum"):
        rewards, _, _ = result
        print({
            "episodes": parsed.episodes,
            "final_avg10": float(np.mean(rewards[-10:])) if rewards else 0.0,
            "best": float(np.max(rewards)) if rewards else 0.0,
            "csv": parsed.out_csv,
        })


if __name__ == "__main__":
    main()
