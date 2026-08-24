#!/usr/bin/env python3
"""Millidge-style CartPole runners with swappable BP/PC models."""
from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
try:
    import gymnasium as gym
except ImportError:
    import gym

import cartpole_pc_models
from cartpole_pc_models import (
    BPMLP,
    BPPolicyModel,
    BPTransitionModel,
    BPValueModel,
    PCObservationModel,
    PCPolicyModel,
    PCTransitionModel,
    PCValueModel,
)
from cartpole_trace import CartPoleOnlineTrace, build_aif_step_terms, mse_np


MEM_SIZE = 100000
BATCH_SIZE = 200
STATE_SIZE = 4
ACTION_SIZE = 2


@dataclass
class History:
    nS: int
    nA: int
    gamma: float
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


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
        raise RuntimeError('Requested --device cuda, but torch.cuda.is_available() is false')
    return torch.device(name)


def sample_action_from_probs(probs: torch.Tensor) -> int:
    return int(torch.multinomial(probs, num_samples=1).item())


def softmax_np(logits: np.ndarray, beta: float = 1.0) -> np.ndarray:
    z = beta * np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def cartpole_target_logits(values: np.ndarray, smoothing: float = 0.02, clip: float = 5.0) -> np.ndarray:
    greedy = int(np.argmax(values))
    probs = np.full(ACTION_SIZE, smoothing / max(1, ACTION_SIZE - 1), dtype=np.float64)
    probs[greedy] = 1.0 - smoothing
    logits = np.log(np.clip(probs, 1e-06, 1.0))
    logits -= np.mean(logits)
    return np.clip(logits, -clip, clip)


def make_models(args: argparse.Namespace, device: torch.device):
    if args.value_backend == 'bp':
        value_model = BPValueModel(args.hidden, args.lr_value, args.discount, args.seed, device)
    else:
        value_model = PCValueModel(hidden=args.hidden, lr=args.lr_value, discount=args.discount, seed=args.seed, gamma_pc=args.gamma_pc, n_infer=args.pc_infer, n_learn=args.pc_learn, n_query=args.pc_value_query if args.pc_value_query is not None else args.pc_query, adaptive_inference=not args.no_adaptive_inference, settle_tol=args.settle_tol, max_infer_ticks=args.max_infer_ticks, max_query_ticks=args.max_query_ticks, value_scale=args.pc_value_scale, value_clip=args.pc_value_clip, hidden_clip=args.pc_hidden_clip, eps_clip=args.pc_eps_clip, init=args.pc_init, device=device, optimizer=args.pc_optimizer, trace_scale=args.pc_trace_scale, gradient_mode=args.pc_gradient_mode, nudge_beta=args.pc_nudge_beta, tick_grad_scale=args.pc_value_tick_grad_scale, tick_td_mode=args.pc_tick_td_mode, query_substrate=args.pc_value_substrate, sparse_lower_to_upper=args.pc_sparse_lower_to_upper, sparse_upper_to_lower=args.pc_sparse_upper_to_lower)
    if args.policy_backend == 'bp':
        policy_model = BPPolicyModel(args.hidden, args.lr_policy, args.seed + 1, device)
    else:
        policy_model = PCPolicyModel(hidden=args.hidden, lr=args.lr_policy, seed=args.seed + 1, gamma_pc=args.gamma_pc, n_infer=args.pc_infer, n_learn=args.pc_learn, n_query=args.pc_policy_query if args.pc_policy_query is not None else args.pc_query, adaptive_inference=not args.no_adaptive_inference, settle_tol=args.settle_tol, max_infer_ticks=args.max_infer_ticks, max_query_ticks=args.max_query_ticks, policy_clip=args.pc_policy_clip, hidden_clip=args.pc_hidden_clip, smoothing=args.pc_policy_smoothing, eps_clip=args.pc_eps_clip, init=args.pc_init, device=device, optimizer=args.pc_optimizer, trace_scale=args.pc_trace_scale, gradient_mode=args.pc_policy_gradient_mode, tick_grad_scale=args.pc_policy_tick_grad_scale, batch_histories=args.pc_policy_batch_histories, query_substrate=args.pc_policy_substrate, sparse_lower_to_upper=args.pc_sparse_lower_to_upper, sparse_upper_to_lower=args.pc_sparse_upper_to_lower)
    return (value_model, policy_model)

def main(args: argparse.Namespace) -> tuple[list[int], list[float], list[float]]:
    set_seed(args.seed)
    cartpole_pc_models.BATCH_SIZE = args.batch_size
    device = select_device(args.device)
    if args.print_device:
        print(f'using device: {device}')
    env = gym.make('CartPole-v1')
    env.reset(seed=args.seed)
    value_model, policy_model = make_models(args, device)
    teacher_value_model = None
    if args.value_backend == 'pc' and args.distill_value_from_bp_teacher:
        teacher_value_model = BPValueModel(args.hidden, args.lr_value, args.discount, args.seed + 99, device)
    avgreward = 0.0
    histories: list[History] = []
    rewards: list[int] = []
    plosses: list[float] = []
    vlosses: list[float] = []
    memory: list[tuple[np.ndarray, int, float, np.ndarray, bool]] = []
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'reward', 'avg_reward_ema', 'policy_loss', 'value_loss', 'batch_size', 'value_backend', 'policy_backend', 'pc_value_substrate', 'pc_policy_substrate', 'pc_value_settle_avg_ticks', 'pc_value_settle_cap_rate', 'pc_value_settle_avg_delta', 'pc_policy_settle_avg_ticks', 'pc_policy_settle_cap_rate', 'pc_policy_settle_avg_delta', 'pc_value_query_mse', 'pc_value_query_max_abs', 'pc_value_query_direct_abs_mean', 'pc_value_query_tick_abs_mean', 'pc_value_target_query_mse', 'pc_value_target_query_max_abs', 'pc_value_weight_norm', 'pc_value_target_weight_gap'])
        for episode in range(1, args.episodes + 1):
            obs, _ = env.reset()
            state = np.asarray(obs, dtype=np.float32)
            history = History(STATE_SIZE, ACTION_SIZE, args.discount)
            episode_reward = 0
            step_replay_losses = []
            for _ in range(10000):
                action = policy_model.sample_action(state)
                obs, reward, terminated, truncated, _ = env.step(action)
                next_state = np.asarray(obs, dtype=np.float32)
                done = bool(terminated or truncated)
                history.states.append(state.copy())
                history.actions.append(action)
                history.rewards.append(float(reward))
                if len(memory) == MEM_SIZE:
                    del memory[0]
                memory.append((state.copy(), action, float(reward), next_state.copy(), done))
                for _ in range(args.replay_updates_per_step):
                    step_replay_losses.append(value_model.replay_update(memory, policy_model))
                state = next_state
                episode_reward += reward
                if done:
                    break
            histories.append(history)
            avgreward = 0.1 * episode_reward + 0.9 * avgreward
            if episode % args.infotime == 0:
                print(f'(episode:{episode}, avgreward:{avgreward})', flush=True)
            if episode % args.policy_train_every == 0:
                ploss = policy_model.update_histories(histories, value_model)
                histories = []
            else:
                ploss = policy_model.last_loss
            if episode % args.target_update_every == 0:
                value_model.sync_target()
                if teacher_value_model is not None:
                    teacher_value_model.sync_target()
            replay_losses = []
            for _ in range(args.replay_updates_per_episode):
                if teacher_value_model is not None:
                    teacher_value_model.replay_update(memory, policy_model)
                    replay_losses.append(value_model.distill_from_teacher(memory, teacher_value_model))
                else:
                    replay_losses.append(value_model.replay_update(memory, policy_model))
            all_replay_losses = step_replay_losses + replay_losses
            vloss = float(np.mean(all_replay_losses)) if all_replay_losses else 0.0
            rewards.append(int(episode_reward))
            plosses.append(float(ploss))
            vlosses.append(float(vloss))
            diag = value_model.diagnostics() if hasattr(value_model, 'diagnostics') else {}
            if args.critic_drift_every > 0 and episode % args.critic_drift_every == 0 and hasattr(value_model, 'query_drift_diagnostics') and memory:
                drift_batch = random.sample(memory, min(args.critic_drift_batch, len(memory)))
                drift_states = np.stack([item[0] for item in drift_batch]).astype(np.float32)
                diag.update(value_model.query_drift_diagnostics(drift_states))
            if hasattr(policy_model, 'diagnostics'):
                diag.update(policy_model.diagnostics())
            writer.writerow([episode, episode_reward, avgreward, plosses[-1], vlosses[-1], args.batch_size, args.value_backend, args.policy_backend, args.pc_value_substrate, args.pc_policy_substrate, diag.get('pc_value_settle_avg_ticks', ''), diag.get('pc_value_settle_cap_rate', ''), diag.get('pc_value_settle_avg_delta', ''), diag.get('pc_policy_settle_avg_ticks', ''), diag.get('pc_policy_settle_cap_rate', ''), diag.get('pc_policy_settle_avg_delta', ''), diag.get('pc_value_query_mse', ''), diag.get('pc_value_query_max_abs', ''), diag.get('pc_value_query_direct_abs_mean', ''), diag.get('pc_value_query_tick_abs_mean', ''), diag.get('pc_value_target_query_mse', ''), diag.get('pc_value_target_query_max_abs', ''), diag.get('pc_value_weight_norm', ''), diag.get('pc_value_target_weight_gap', '')])
    env.close()
    return (rewards, plosses, vlosses)

def run_online_loop(args: argparse.Namespace) -> tuple[list[int], list[float], list[float]]:
    """Run the hardware-facing online CartPole loop.

    This is the Millidge-derived streaming loop: query the policy, act, compute
    immediate value/policy targets, learn with PC ticks, and repeat. It does not
    allocate replay memory, collect histories, train at episode boundaries, or
    use a target network.
    """
    set_seed(args.seed)
    cartpole_pc_models.BATCH_SIZE = args.batch_size
    device = select_device(args.device)
    if args.print_device:
        print(f'using device: {device}')
    env = gym.make('CartPole-v1')
    obs, _ = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    value_model, policy_model = make_models(args, device)
    if not isinstance(value_model, PCValueModel) or not isinstance(policy_model, PCPolicyModel):
        raise TypeError("online loop requires PC value and PC policy models")
    trace = None
    if args.export_op_artifact:
        trace = CartPoleOnlineTrace(args, value_model, policy_model)

    rewards: list[int] = []
    plosses: list[float] = []
    vlosses: list[float] = []
    avgreward = 0.0
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'episode',
            'step',
            'reward',
            'episode_reward',
            'avg_reward_ema',
            'action',
            'value_loss',
            'policy_loss',
            'value_target',
            'value_pred_action',
            'policy_entropy',
            'pc_value_substrate',
            'pc_policy_substrate',
            'pc_optimizer',
        ])
        for episode in range(1, args.episodes + 1):
            obs, _ = env.reset()
            state = np.asarray(obs, dtype=np.float64)
            episode_reward = 0.0
            last_policy_loss = 0.0
            last_value_loss = 0.0
            for step in range(1, args.max_steps_per_episode + 1):
                if trace is None:
                    logits = policy_model.logits_np(state)[0]
                else:
                    logits = trace.policy_query(state, name='cartpole_policy_query', episode=episode, step=step)
                probs = softmax_np(logits)
                action = sample_action_from_probs(torch.as_tensor(probs, dtype=torch.float32, device=device))
                obs, reward, terminated, truncated, _ = env.step(action)
                next_state = np.asarray(obs, dtype=np.float64)
                done = bool(terminated or truncated or step >= args.max_steps_per_episode)

                if trace is None:
                    current_values = value_model.predict_np(state)[0]
                    next_values = value_model.predict_np(next_state)[0]
                    next_probs = policy_model.probs_np(next_state)[0]
                else:
                    current_values = trace.value_query(state, name='cartpole_value_query_current', episode=episode, step=step)
                    next_values = trace.value_query(next_state, name='cartpole_value_query_next', episode=episode, step=step)
                    next_logits = trace.policy_query(next_state, name='cartpole_policy_query_next', episode=episode, step=step)
                    next_probs = softmax_np(next_logits)
                bootstrap = 0.0 if done else float(np.dot(next_probs, next_values))
                value_target = float(reward) + args.discount * bootstrap
                target_values = current_values.copy()
                target_values[action] = value_target
                last_value_loss = float((current_values[action] - value_target) ** 2)
                if trace is None:
                    value_model._learn_single_online(state, target_values)
                else:
                    trace.value_learn(state, target_values, episode=episode, step=step)

                if trace is None:
                    policy_values = value_model.predict_np(state)[0]
                else:
                    policy_values = trace.value_query(state, name='cartpole_value_query_after_value_learn', episode=episode, step=step)
                target_logits = policy_model._target_logits_from_values(policy_values)
                if trace is None:
                    pred_logits = policy_model.logits_np(state)[0]
                else:
                    pred_logits = trace.policy_query(state, name='cartpole_policy_query_before_learn', episode=episode, step=step)
                last_policy_loss = float(np.mean((pred_logits - target_logits) ** 2))
                if trace is None:
                    policy_model._learn_single_online(state, target_logits)
                else:
                    trace.policy_learn(state, target_logits, episode=episode, step=step)
                policy_model.last_loss = last_policy_loss

                episode_reward += float(reward)
                entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
                writer.writerow([
                    episode,
                    step,
                    float(reward),
                    episode_reward,
                    avgreward,
                    action,
                    last_value_loss,
                    last_policy_loss,
                    value_target,
                    float(current_values[action]),
                    entropy,
                    args.pc_value_substrate,
                    args.pc_policy_substrate,
                    args.pc_optimizer,
                ])
                state = next_state
                if done:
                    break
            avgreward = 0.1 * episode_reward + 0.9 * avgreward
            rewards.append(int(episode_reward))
            vlosses.append(last_value_loss)
            plosses.append(last_policy_loss)
            if episode % args.infotime == 0:
                print(f'(episode:{episode}, avgreward:{avgreward})', flush=True)
    env.close()
    if trace is not None:
        trace.save(args.export_op_artifact, args.export_op_csv)
        print({
            'op_artifact': args.export_op_artifact,
            'op_csv': args.export_op_csv,
            'ops': len(trace.ops),
        })
    return (rewards, plosses, vlosses)

def run_full_aif_loop(args: argparse.Namespace) -> tuple[list[int], list[float], list[float]]:
    """Run an incremental fuller-AIF CartPole loop.

    This keeps the existing runner shape while exposing the Algorithm 1 network
    roles. For CartPole, Q_theta(s|o) and p_theta(o|s) can either use the
    identity observation shortcut or explicit 4 -> hidden -> 4 online PC
    subnetworks via --observation-backend pc. Existing value_model is G_psi,
    policy_model is Q_xi, and transition_model is p_phi.
    """
    set_seed(args.seed)
    cartpole_pc_models.BATCH_SIZE = args.batch_size
    device = select_device(args.device)
    if args.print_device:
        print(f'using device: {device}')
    env = gym.make('CartPole-v1')
    obs, _ = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    value_model, policy_model = make_models(args, device)
    if args.transition_backend == 'pc':
        transition_model = PCTransitionModel(
            hidden=args.hidden,
            lr=args.lr_transition,
            seed=args.seed + 17,
            gamma_pc=args.gamma_pc,
            n_infer=args.pc_infer,
            n_learn=args.pc_learn,
            n_query=args.pc_query,
            adaptive_inference=not args.no_adaptive_inference,
            max_infer_ticks=args.max_infer_ticks,
            max_query_ticks=args.max_query_ticks,
            hidden_clip=args.pc_hidden_clip,
            eps_clip=args.pc_eps_clip,
            init=args.pc_init,
            query_substrate=args.pc_transition_substrate,
        )
    else:
        transition_model = BPTransitionModel(args.hidden, args.lr_transition, args.seed + 17, device)
    encoder_model = None
    decoder_model = None
    if args.observation_backend == 'pc':
        encoder_model = PCObservationModel(
            name='encoder',
            hidden=args.hidden,
            lr=args.lr_observation,
            seed=args.seed + 31,
            gamma_pc=args.gamma_pc,
            n_infer=args.pc_infer,
            n_learn=args.pc_learn,
            n_query=args.pc_query,
            adaptive_inference=not args.no_adaptive_inference,
            max_infer_ticks=args.max_infer_ticks,
            max_query_ticks=args.max_query_ticks,
            hidden_clip=args.pc_hidden_clip,
            eps_clip=args.pc_eps_clip,
            init=args.pc_init,
            query_substrate=args.pc_observation_substrate,
        )
        decoder_model = PCObservationModel(
            name='decoder',
            hidden=args.hidden,
            lr=args.lr_observation,
            seed=args.seed + 37,
            gamma_pc=args.gamma_pc,
            n_infer=args.pc_infer,
            n_learn=args.pc_learn,
            n_query=args.pc_query,
            adaptive_inference=not args.no_adaptive_inference,
            max_infer_ticks=args.max_infer_ticks,
            max_query_ticks=args.max_query_ticks,
            hidden_clip=args.pc_hidden_clip,
            eps_clip=args.pc_eps_clip,
            init=args.pc_init,
            query_substrate=args.pc_observation_substrate,
        )
    trace = None
    if args.export_op_artifact:
        if (
            not isinstance(value_model, PCValueModel)
            or not isinstance(policy_model, PCPolicyModel)
            or not isinstance(transition_model, PCTransitionModel)
        ):
            raise TypeError("full-aif op export requires PC value, policy, and transition models")
        if args.observation_backend == 'pc' and (encoder_model is None or decoder_model is None):
            raise TypeError("full-aif observation op export requires PC encoder and decoder models")
        trace = CartPoleOnlineTrace(
            args,
            value_model,
            policy_model,
            transition_model=transition_model,
            encoder_model=encoder_model,
            decoder_model=decoder_model,
        )

    rewards: list[int] = []
    plosses: list[float] = []
    vlosses: list[float] = []
    avgreward = 0.0
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'episode',
            'step',
            'reward',
            'episode_reward',
            'avg_reward_ema',
            'action',
            'value_loss',
            'policy_loss',
            'transition_loss',
            'transition_error',
            'intrinsic_term',
            'reward_term',
            'epistemic_term',
            'ambiguity_term',
            'bootstrapped_efe',
            'efe_target',
            'decoder_recon_error',
            'value_target',
            'value_pred_action',
            'policy_entropy',
            'value_backend',
            'policy_backend',
            'transition_backend',
            'observation_backend',
        ])
        for episode in range(1, args.episodes + 1):
            obs, _ = env.reset()
            state = np.asarray(obs, dtype=np.float64)
            episode_reward = 0.0
            last_policy_loss = 0.0
            last_value_loss = 0.0
            last_transition_loss = 0.0
            last_transition_error = 0.0
            last_intrinsic = 0.0
            last_decoder_recon_error = 0.0
            for step in range(1, args.max_steps_per_episode + 1):
                if encoder_model is None:
                    s_hat = state
                elif trace is None:
                    s_hat = encoder_model.predict_np(state)[0]
                    encoder_model.learn_single(state, state)
                else:
                    s_hat = trace.observation_query(encoder_model, state, kernel='encoder', name='cartpole_encoder_query_current', episode=episode, step=step)
                    trace.observation_learn(encoder_model, state, state, kernel='encoder', episode=episode, step=step)
                if decoder_model is not None:
                    if trace is None:
                        decoder_recon_current = decoder_model.predict_np(s_hat)[0]
                        decoder_model.learn_single(s_hat, state)
                    else:
                        decoder_recon_current = trace.observation_query(decoder_model, s_hat, kernel='decoder', name='cartpole_decoder_query_current', episode=episode, step=step)
                        trace.observation_learn(decoder_model, s_hat, state, kernel='decoder', episode=episode, step=step)
                    del decoder_recon_current
                if trace is None:
                    logits = policy_model.logits_np(s_hat)[0]
                else:
                    logits = trace.policy_query(s_hat, name='cartpole_policy_query', episode=episode, step=step)
                probs = softmax_np(logits)
                action = sample_action_from_probs(torch.as_tensor(probs, dtype=torch.float32, device=device))

                if trace is None:
                    pred_next_state = transition_model.predict_np(s_hat, action)[0].astype(np.float64)
                else:
                    pred_next_state = trace.transition_query(s_hat, action, name='cartpole_transition_query', episode=episode, step=step)
                obs, reward, terminated, truncated, _ = env.step(action)
                next_state = np.asarray(obs, dtype=np.float64)
                done = bool(terminated or truncated or step >= args.max_steps_per_episode)
                if encoder_model is None:
                    s_hat_next = next_state
                elif trace is None:
                    s_hat_next = encoder_model.predict_np(next_state)[0]
                    encoder_model.learn_single(next_state, next_state)
                else:
                    s_hat_next = trace.observation_query(encoder_model, next_state, kernel='encoder', name='cartpole_encoder_query_next', episode=episode, step=step)
                    trace.observation_learn(encoder_model, next_state, next_state, kernel='encoder', episode=episode, step=step)
                if decoder_model is not None:
                    if trace is None:
                        decoder_recon_next = decoder_model.predict_np(s_hat_next)[0]
                        last_decoder_recon_error = mse_np(decoder_recon_next, next_state)
                        decoder_model.learn_single(s_hat_next, next_state)
                    else:
                        decoder_recon_next = trace.observation_query(decoder_model, s_hat_next, kernel='decoder', name='cartpole_decoder_query_next', episode=episode, step=step)
                        last_decoder_recon_error = mse_np(decoder_recon_next, next_state)
                        trace.observation_learn(decoder_model, s_hat_next, next_state, kernel='decoder', episode=episode, step=step)
                else:
                    last_decoder_recon_error = 0.0

                transition_delta = s_hat_next - pred_next_state
                last_transition_error = float(np.mean(transition_delta ** 2))
                last_transition_loss = last_transition_error
                if trace is None:
                    last_transition_loss = transition_model.learn_single(s_hat, action, s_hat_next)
                else:
                    trace.transition_learn(s_hat, action, s_hat_next, episode=episode, step=step)

                if trace is None:
                    current_values = value_model.predict_np(s_hat)[0]
                    next_values = value_model.predict_np(s_hat_next)[0]
                    next_probs = policy_model.probs_np(s_hat_next)[0]
                else:
                    current_values = trace.value_query(s_hat, name='cartpole_value_query_current', episode=episode, step=step)
                    next_values = trace.value_query(s_hat_next, name='cartpole_value_query_next', episode=episode, step=step)
                    next_logits = trace.policy_query(s_hat_next, name='cartpole_policy_query_next', episode=episode, step=step)
                    next_probs = softmax_np(next_logits)
                aif_terms = build_aif_step_terms(
                    reward=float(reward),
                    done=done,
                    transition_error=last_transition_error,
                    decoder_recon_error=last_decoder_recon_error,
                    next_probs=next_probs,
                    next_values=next_values,
                    args=args,
                )
                last_intrinsic = aif_terms.epistemic_term
                value_target = aif_terms.efe_target
                if trace is not None:
                    trace.record_aif_terms(aif_terms, episode=episode, step=step, action=action, done=done)
                target_values = current_values.copy()
                target_values[action] = value_target
                last_value_loss = float((current_values[action] - value_target) ** 2)
                if trace is not None:
                    trace.value_learn(s_hat, target_values, episode=episode, step=step)
                elif isinstance(value_model, PCValueModel) and args.pc_optimizer == 'online':
                    value_model._learn_single_online(s_hat, target_values)
                elif isinstance(value_model, PCValueModel):
                    value_model._learn_single(s_hat, target_values)
                else:
                    # Reuse the BP replay-style target update without replay by doing one direct step.
                    x = torch.as_tensor(np.asarray(s_hat, dtype=np.float32)[None, :], device=device)
                    y = torch.as_tensor(target_values.astype(np.float32)[None, :], device=device)
                    pred = value_model.net(x)
                    loss = F.mse_loss(pred, y)
                    value_model.opt.zero_grad()
                    loss.backward()
                    value_model.opt.step()
                    value_model.last_loss = float(loss.detach().cpu().item())

                if trace is None:
                    policy_values = value_model.predict_np(s_hat)[0]
                else:
                    policy_values = trace.value_query(s_hat, name='cartpole_value_query_after_value_learn', episode=episode, step=step)
                target_logits = policy_model._target_logits_from_values(policy_values) if isinstance(policy_model, PCPolicyModel) else cartpole_target_logits(policy_values)
                if trace is None:
                    pred_logits = policy_model.logits_np(s_hat)[0]
                else:
                    pred_logits = trace.policy_query(s_hat, name='cartpole_policy_query_before_learn', episode=episode, step=step)
                last_policy_loss = float(np.mean((pred_logits - target_logits) ** 2))
                if trace is not None:
                    trace.policy_learn(s_hat, target_logits, episode=episode, step=step)
                elif isinstance(policy_model, PCPolicyModel) and args.pc_optimizer == 'online':
                    policy_model._learn_single_online(s_hat, target_logits)
                elif isinstance(policy_model, PCPolicyModel):
                    policy_model._learn_single(s_hat, target_logits)
                else:
                    x = torch.as_tensor(np.asarray(s_hat, dtype=np.float32)[None, :], device=device)
                    y = torch.as_tensor(target_logits.astype(np.float32)[None, :], device=device)
                    pred = policy_model.net(x)
                    loss = F.mse_loss(pred, y)
                    policy_model.opt.zero_grad()
                    loss.backward()
                    policy_model.opt.step()
                    policy_model.last_loss = float(loss.detach().cpu().item())

                if trace is not None:
                    trace.record_machine_step(
                        episode=episode,
                        step=step,
                        observation=state,
                        next_observation=next_state,
                        reward=float(reward),
                        action=action,
                        done=done,
                        terms=aif_terms,
                    )

                episode_reward += float(reward)
                entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
                writer.writerow([
                    episode,
                    step,
                    float(reward),
                    episode_reward,
                    avgreward,
                    action,
                    last_value_loss,
                    last_policy_loss,
                    last_transition_loss,
                    last_transition_error,
                    last_intrinsic,
                    aif_terms.reward_term,
                    aif_terms.epistemic_term,
                    aif_terms.ambiguity_term,
                    aif_terms.bootstrapped_efe,
                    aif_terms.efe_target,
                    aif_terms.decoder_recon_error,
                    value_target,
                    float(current_values[action]),
                    entropy,
                    args.value_backend,
                    args.policy_backend,
                    args.transition_backend,
                    args.observation_backend,
                ])
                state = next_state
                if done:
                    break
            avgreward = 0.1 * episode_reward + 0.9 * avgreward
            rewards.append(int(episode_reward))
            vlosses.append(last_value_loss)
            plosses.append(last_policy_loss)
            if episode % args.infotime == 0:
                print(f'(episode:{episode}, avgreward:{avgreward})', flush=True)
    env.close()
    if trace is not None:
        trace.save(args.export_op_artifact, args.export_op_csv)
        print({
            'op_artifact': args.export_op_artifact,
            'op_csv': args.export_op_csv,
            'machine_trace_json': os.path.join(os.path.dirname(os.path.abspath(args.export_op_artifact)), 'full_aif_machine_trace.json'),
            'machine_trace_csv': os.path.join(os.path.dirname(os.path.abspath(args.export_op_artifact)), 'full_aif_machine_trace.csv'),
            'ops': len(trace.ops),
            'machine_steps': len(trace.machine_steps),
        })
    return (rewards, plosses, vlosses)

def parse_args(argv: Optional[list[str]]=None, default_episodes: int=2000, default_out_csv: str='python_runs/cartpole_millidge_hybrid.csv') -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=default_episodes)
    ap.add_argument('--max-steps-per-episode', type=int, default=10000)
    ap.add_argument('--hidden', type=int, default=100)
    ap.add_argument('--discount', type=float, default=0.99)
    ap.add_argument('--lr-policy', type=float, default=0.001)
    ap.add_argument('--lr-value', type=float, default=0.001)
    ap.add_argument('--lr-transition', type=float, default=0.001)
    ap.add_argument('--lr-observation', type=float, default=0.001)
    ap.add_argument('--aif-epistemic-scale', type=float, default=0.01)
    ap.add_argument('--aif-ambiguity-scale', type=float, default=0.0)
    ap.add_argument('--aif-target-mode', choices=['legacy', 'algorithm1'], default='legacy')
    ap.add_argument('--infotime', type=int, default=50)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-csv', type=str, default=default_out_csv)
    ap.add_argument('--export-op-artifact', type=str, default=None)
    ap.add_argument('--export-op-csv', type=str, default=None)
    ap.add_argument('--continuous-pc-state', action='store_true', help='preserve PC state across exported online ops, matching the RTL engine stream')
    ap.add_argument('--value-backend', choices=['bp', 'pc'], default='bp')
    ap.add_argument('--policy-backend', choices=['bp', 'pc'], default='bp')
    ap.add_argument('--transition-backend', choices=['bp', 'pc'], default='bp')
    ap.add_argument('--observation-backend', choices=['identity', 'pc'], default='identity')
    ap.add_argument('--policy-train-every', type=int, default=5)
    ap.add_argument('--target-update-every', type=int, default=50)
    ap.add_argument('--replay-updates-per-episode', type=int, default=1)
    ap.add_argument('--replay-updates-per-step', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    ap.add_argument('--distill-value-from-bp-teacher', action='store_true')
    ap.add_argument('--gamma-pc', type=float, default=0.1)
    ap.add_argument('--pc-infer', type=int, default=50)
    ap.add_argument('--pc-learn', type=int, default=10)
    ap.add_argument('--pc-query', type=int, default=100)
    ap.add_argument('--settle-tol', type=float, default=0.001)
    ap.add_argument('--max-infer-ticks', type=int, default=200)
    ap.add_argument('--max-query-ticks', type=int, default=300)
    ap.add_argument('--no-adaptive-inference', action='store_true')
    ap.add_argument('--pc-value-query', type=int, default=None)
    ap.add_argument('--pc-policy-query', type=int, default=None)
    ap.add_argument('--pc-value-substrate', choices=['pcnet', 'online'], default='pcnet')
    ap.add_argument('--pc-policy-substrate', choices=['pc3', 'pcnet', 'online'], default='pc3')
    ap.add_argument('--pc-transition-substrate', choices=['pcnet', 'online'], default='online')
    ap.add_argument('--pc-observation-substrate', choices=['pcnet', 'online'], default='online')
    ap.add_argument('--pc-sparse-lower-to-upper', type=int, default=None, help='mask PC value/policy weights to closest local neighbors from each lower-layer neuron to the layer above')
    ap.add_argument('--pc-sparse-upper-to-lower', type=int, default=None, help='mask PC value/policy weights to closest local neighbors from each upper-layer neuron to the layer below')
    ap.add_argument('--pc-value-scale', type=float, default=1.0)
    ap.add_argument('--pc-value-clip', type=float, default=None)
    ap.add_argument('--pc-hidden-clip', type=float, default=None)
    ap.add_argument('--pc-policy-clip', type=float, default=5.0)
    ap.add_argument('--pc-policy-smoothing', type=float, default=0.02)
    ap.add_argument('--pc-eps-clip', type=float, default=None)
    ap.add_argument('--pc-init', choices=['from_bp', 'xavier', 'pc'], default='from_bp')
    ap.add_argument('--pc-optimizer', choices=['adam', 'trace', 'hebbian', 'online'], default='adam')
    ap.add_argument('--pc-trace-scale', type=float, default=1.0)
    ap.add_argument('--pc-gradient-mode', choices=['pc', 'pc_nudge_gated', 'pc_nudge_gated_fast', 'pc_nudge_gated_torch_tick', 'pc_nudge_gated_torch_backvec', 'pc_nudge_gated_torch_exactlocal', 'bp_equiv', 'bp_equiv_fast'], default='pc')
    ap.add_argument('--pc-nudge-beta', type=float, default=0.001)
    ap.add_argument('--pc-policy-gradient-mode', choices=['pc', 'fast', 'torch_tick', 'torch_tick_gated'], default='pc')
    ap.add_argument('--pc-policy-batch-histories', action='store_true')
    ap.add_argument('--pc-value-tick-grad-scale', type=float, default=1.0)
    ap.add_argument('--pc-policy-tick-grad-scale', type=float, default=1.0)
    ap.add_argument('--pc-tick-td-mode', choices=['forward', 'tick'], default='forward')
    ap.add_argument('--critic-drift-every', type=int, default=0)
    ap.add_argument('--critic-drift-batch', type=int, default=128)
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    ap.add_argument('--print-device', action='store_true')
    return ap.parse_args(argv)


CARTPOLE_COMMANDS = {
    "full-aif": (2000, 'python_runs/cartpole_full_aif.csv'),
    "hybrid": (2000, 'python_runs/cartpole_millidge_hybrid.csv'),
    "online": (2000, 'python_runs/cartpole_online_stream.csv'),
    "bp": (15000, 'python_runs/cartpole_millidge_bp.csv'),
    "online-check": (1, 'python_runs/cartpole_online_check.csv'),
}


def run_online_check(args: argparse.Namespace) -> dict[str, float]:
    args.value_backend = 'pc'
    args.policy_backend = 'pc'
    device = select_device(args.device)
    value_model, policy_model = make_models(args, device)
    states = np.asarray([
        [0.02, -0.03, 0.04, -0.05],
        [0.10, 0.00, -0.08, 0.03],
        [-0.04, 0.07, 0.02, -0.01],
    ], dtype=np.float64)
    live = value_model.online_query_equivalence(states, target=False)
    target = value_model.online_query_equivalence(states, target=True)
    policy = policy_model.online_query_equivalence(states)
    out = {
        **live,
        'pc_value_online_target_query_max_abs': target['pc_value_online_query_max_abs'],
        'pc_value_online_target_query_mean_abs': target['pc_value_online_query_mean_abs'],
        **policy,
    }
    print(out)
    return out

def _run_command(label: str, argv: list[str]):
    default_episodes, default_out_csv = CARTPOLE_COMMANDS[label]
    parsed = parse_args(argv, default_episodes=default_episodes, default_out_csv=default_out_csv)
    if label == "bp":
        parsed.value_backend = "bp"
        parsed.policy_backend = "bp"
    if label == "online":
        parsed.value_backend = "pc"
        parsed.policy_backend = "pc"
        parsed.pc_value_substrate = "online"
        parsed.pc_policy_substrate = "online"
        parsed.pc_optimizer = "online"
    if label == "online-check":
        return parsed, run_online_check(parsed)
    if label == "full-aif":
        return parsed, run_full_aif_loop(parsed)
    if label == "online":
        return parsed, run_online_loop(parsed)
    return parsed, main(parsed)

def run_cli() -> None:
    command_parser = argparse.ArgumentParser(description="Run Millidge-style CartPole experiments.")
    command_parser.add_argument("command", choices=sorted(CARTPOLE_COMMANDS))
    command_args, rest = command_parser.parse_known_args()
    label = command_args.command
    parsed, result = _run_command(label, rest)
    if label == "online-check":
        return
    rewards, _, _ = result
    print({
        "mode": label,
        "final_avg50": float(np.mean(rewards[-50:])) if len(rewards) >= 50 else float(np.mean(rewards)),
        "best": int(max(rewards)) if rewards else 0,
        "episodes": len(rewards),
        "csv": parsed.out_csv,
    })


if __name__ == "__main__":
    run_cli()
