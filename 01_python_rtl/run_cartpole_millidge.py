#!/usr/bin/env python3
"""Millidge-style CartPole with swappable BP/PC value and policy networks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import gymnasium as gym
except ImportError:
    import gym
import sys
sys.path.insert(0, os.path.dirname(__file__))
from pc_network import PCNet3Layer, PCNetNLayer
from online_pc_engine import OnlinePCEngine, OnlinePCOp
MEM_SIZE = 100000
BATCH_SIZE = 200
STATE_SIZE = 4
ACTION_SIZE = 2


def as_float_list(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]

@dataclass
class History:
    nS: int
    nA: int
    gamma: float
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


@dataclass
class AIFStepTerms:
    """Named scalar terms used to clamp the G_psi / value PC network."""

    reward_term: float
    epistemic_term: float
    ambiguity_term: float
    bootstrapped_efe: float
    efe_target: float
    transition_error: float
    decoder_recon_error: float

    def as_dict(self) -> dict[str, float]:
        return {
            'reward_term': self.reward_term,
            'epistemic_term': self.epistemic_term,
            'ambiguity_term': self.ambiguity_term,
            'bootstrapped_efe': self.bootstrapped_efe,
            'efe_target': self.efe_target,
            'transition_error': self.transition_error,
            'decoder_recon_error': self.decoder_recon_error,
        }


def mse_np(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(delta ** 2))


def build_aif_step_terms(
    *,
    reward: float,
    done: bool,
    transition_error: float,
    decoder_recon_error: float,
    next_probs: np.ndarray,
    next_values: np.ndarray,
    args: argparse.Namespace,
) -> AIFStepTerms:
    """Build the Algorithm-1-shaped bootstrapped G target.

    The current code still uses a utility-style G_psi proxy where larger values
    drive preferred actions. In `legacy` mode this reproduces the existing
    reward + epistemic + bootstrap target. In `algorithm1` mode the decoder
    reconstruction error is exposed as an ambiguity penalty term.
    """

    reward_term = float(reward)
    epistemic_term = float(args.aif_epistemic_scale * transition_error)
    ambiguity_term = float(args.aif_ambiguity_scale * decoder_recon_error)
    bootstrapped_efe = 0.0 if done else float(np.dot(next_probs, next_values))
    if args.aif_target_mode == 'legacy':
        efe_target = reward_term + epistemic_term + args.discount * bootstrapped_efe
    elif args.aif_target_mode == 'algorithm1':
        efe_target = reward_term + epistemic_term - ambiguity_term + args.discount * bootstrapped_efe
    else:
        raise ValueError(f"Unknown AIF target mode '{args.aif_target_mode}'")
    return AIFStepTerms(
        reward_term=reward_term,
        epistemic_term=epistemic_term,
        ambiguity_term=ambiguity_term,
        bootstrapped_efe=bootstrapped_efe,
        efe_target=float(efe_target),
        transition_error=float(transition_error),
        decoder_recon_error=float(decoder_recon_error),
    )

class BPMLP(nn.Module):

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))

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

def softmax_np(logits: np.ndarray, beta: float=1.0) -> np.ndarray:
    z = beta * np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)

def one_hot_action(action: int) -> np.ndarray:
    out = np.zeros(ACTION_SIZE, dtype=np.float64)
    out[int(action)] = 1.0
    return out

def cartpole_target_logits(values: np.ndarray, smoothing: float = 0.02, clip: float = 5.0) -> np.ndarray:
    greedy = int(np.argmax(values))
    probs = np.full(ACTION_SIZE, smoothing / max(1, ACTION_SIZE - 1), dtype=np.float64)
    probs[greedy] = 1.0 - smoothing
    logits = np.log(np.clip(probs, 1e-06, 1.0))
    logits -= np.mean(logits)
    return np.clip(logits, -clip, clip)

def init_pc3_from_bp_or_xavier(net: PCNet3Layer, init: str, seed: int, hidden: int, device: Optional[torch.device]) -> None:
    if init == 'pc':
        return
    if init == 'from_bp':
        bp = BPMLP(STATE_SIZE, hidden, ACTION_SIZE)
        if device is not None:
            bp = bp.to(device)
        with torch.no_grad():
            net.layer1.W = bp.fc1.weight.detach().cpu().numpy().astype(np.float64).copy()
            net.layer1.bias = bp.fc1.bias.detach().cpu().numpy().astype(np.float64).copy()
            net.layer0.W = bp.fc2.weight.detach().cpu().numpy().astype(np.float64).copy()
            net.layer0.bias = bp.fc2.bias.detach().cpu().numpy().astype(np.float64).copy()
        return
    if init != 'xavier':
        raise ValueError(f"Unknown PC init '{init}'")
    rng = np.random.default_rng(seed)
    for layer in (net.layer1, net.layer0):
        fan_out, fan_in = layer.W.shape
        bound = np.sqrt(6.0 / float(fan_in + fan_out))
        layer.W = rng.uniform(-bound, bound, size=layer.W.shape)
        layer.bias.fill(0.0)

def pc_adam_buffers(hidden: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    m = {
        'W0': np.zeros((ACTION_SIZE, hidden), dtype=np.float64),
        'b0': np.zeros(ACTION_SIZE, dtype=np.float64),
        'W1': np.zeros((hidden, STATE_SIZE), dtype=np.float64),
        'b1': np.zeros(hidden, dtype=np.float64),
    }
    return m, {k: np.zeros_like(v) for k, v in m.items()}

def pc_params(net: PCNet3Layer) -> dict[str, np.ndarray]:
    return {'W0': net.layer0.W, 'b0': net.layer0.bias, 'W1': net.layer1.W, 'b1': net.layer1.bias}

def _centered_window(width: int, center_num: int, center_den: int, count: int) -> list[int]:
    if width <= 0 or count <= 0:
        return []
    count = min(count, width)
    center = (2 * center_num + center_den) // (2 * center_den)
    start = max(0, min(center - count // 2, width - count))
    return list(range(start, start + count))

def adjacent_weight_mask(lower_width: int, upper_width: int, lower_to_upper: int, upper_to_lower: int) -> np.ndarray:
    mask = np.zeros((lower_width, upper_width), dtype=np.float64)
    for lower_idx in range(lower_width):
        center_num = lower_idx * max(upper_width - 1, 0)
        center_den = max(lower_width - 1, 1)
        for upper_idx in _centered_window(upper_width, center_num, center_den, lower_to_upper):
            mask[lower_idx, upper_idx] = 1.0
    for upper_idx in range(upper_width):
        center_num = upper_idx * max(lower_width - 1, 0)
        center_den = max(upper_width - 1, 1)
        for lower_idx in _centered_window(lower_width, center_num, center_den, upper_to_lower):
            mask[lower_idx, upper_idx] = 1.0
    return mask

def pc3_adjacent_masks(net: PCNet3Layer, lower_to_upper: Optional[int], upper_to_lower: Optional[int]) -> dict[str, np.ndarray]:
    if lower_to_upper is None and upper_to_lower is None:
        return {}
    if lower_to_upper is None or upper_to_lower is None:
        raise ValueError("sparse PC masks require both lower_to_upper and upper_to_lower")
    return {
        'W0': adjacent_weight_mask(net.layer0.k, net.layer1.k, lower_to_upper, upper_to_lower),
        'W1': adjacent_weight_mask(net.layer1.k, net.layer2.k, lower_to_upper, upper_to_lower),
    }

def pc_apply_masks(net: PCNet3Layer, masks: dict[str, np.ndarray]) -> None:
    if not masks:
        return
    net.layer0.W *= masks['W0']
    net.layer0.back_kn *= masks['W0']
    net.layer1.W *= masks['W1']
    net.layer1.back_kn *= masks['W1']

def zero_pc_grads(net: PCNet3Layer) -> dict[str, np.ndarray]:
    return {key: np.zeros_like(value) for key, value in pc_params(net).items()}

def pc_diagnostics(prefix: str, calls: int, ticks: int, cap_hits: int, final_delta: float) -> dict[str, float]:
    denom = max(1, calls)
    return {
        f'{prefix}_settle_avg_ticks': ticks / denom,
        f'{prefix}_settle_cap_rate': cap_hits / denom,
        f'{prefix}_settle_avg_delta': final_delta / denom,
    }

def run_pc_ticks(owner: object, state: np.ndarray, y_bottom: Optional[np.ndarray], clamp_bottom: bool, n_ticks: int, max_ticks: int) -> None:
    total_ticks = n_ticks if not owner.adaptive_inference else max(n_ticks, max_ticks)
    final_delta = float('inf')
    ticks_used = 0
    for ticks_run in range(total_ticks):
        prev_hidden = owner.net.layer1.x_state.copy()
        prev_bottom = None if clamp_bottom else owner.net.layer0.x_state.copy()
        owner.net.tick(state, y_bottom, clamp_top=True, clamp_bottom=clamp_bottom)
        ticks_used = ticks_run + 1
        if not owner.adaptive_inference or ticks_run + 1 < n_ticks:
            continue
        max_delta = float(np.max(np.abs(owner.net.layer1.x_state - prev_hidden)))
        if prev_bottom is not None:
            max_delta = max(max_delta, float(np.max(np.abs(owner.net.layer0.x_state - prev_bottom))))
        final_delta = max_delta
        if max_delta <= owner.settle_tol:
            break
    owner.settle_calls += 1
    owner.settle_ticks += ticks_used
    owner.settle_cap_hits += int(owner.adaptive_inference and ticks_used >= total_ticks and (final_delta > owner.settle_tol))
    if final_delta != float('inf'):
        owner.settle_final_delta += final_delta

# applies an Adam optimizer update to the NumPy predictive-coding network weights.
def pc_apply_adam(net: PCNet3Layer, grads: dict[str, np.ndarray], m: dict[str, np.ndarray], v: dict[str, np.ndarray], t: int, lr: float) -> None:
    beta1, beta2, eps = (0.9, 0.999, 1e-08)
    for key, param in pc_params(net).items():
        grad = grads[key]
        m[key] = beta1 * m[key] + (1.0 - beta1) * grad
        v[key] = beta2 * v[key] + (1.0 - beta2) * (grad * grad)
        m_hat = m[key] / (1.0 - beta1 ** t)
        v_hat = v[key] / (1.0 - beta2 ** t)
        param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        np.clip(param, -net.layer0.wclip, net.layer0.wclip, out=param)

# another optimizer-like update for NumPy PC network,
# but applies each sample/update more like an online trace rule
# instead of full Adam with bias correction.
def pc_apply_trace(net: PCNet3Layer, grads: dict[str, np.ndarray], m: dict[str, np.ndarray], v: dict[str, np.ndarray], lr: float, trace_scale: float) -> None:
    beta1, beta2, eps = (0.9, 0.999, 1e-06)
    for key, param in pc_params(net).items():
        grad = grads[key]
        m[key] = beta1 * m[key] + (1.0 - beta1) * grad
        v[key] = beta2 * v[key] + (1.0 - beta2) * (grad * grad)
        param -= trace_scale * lr * m[key] / (np.sqrt(v[key]) + eps)
        np.clip(param, -net.layer0.wclip, net.layer0.wclip, out=param)

def make_torch_pc_state(net: PCNet3Layer, device: torch.device, lr: float):
    dtype = torch.float32
    tW0 = nn.Parameter(torch.as_tensor(net.layer0.W, dtype=dtype, device=device))
    tb0 = nn.Parameter(torch.as_tensor(net.layer0.bias, dtype=dtype, device=device))
    tW1 = nn.Parameter(torch.as_tensor(net.layer1.W, dtype=dtype, device=device))
    tb1 = nn.Parameter(torch.as_tensor(net.layer1.bias, dtype=dtype, device=device))
    return tW0, tb0, tW1, tb1, torch.optim.Adam([tW0, tb0, tW1, tb1], lr=lr)

# batched predictive-coding forward pass
def torch_pc_tick_query(states: torch.Tensor, W0: torch.Tensor, b0: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor, gamma: float, n_ticks: int) -> torch.Tensor:
    batch = states.shape[0]
    x1 = torch.full((batch, W1.shape[0]), 0.001, dtype=states.dtype, device=states.device)
    x0 = torch.full((batch, W0.shape[0]), 0.001, dtype=states.dtype, device=states.device)
    back0 = torch.zeros((batch, W1.shape[0]), dtype=states.dtype, device=states.device)
    for _ in range(n_ticks):
        mu1 = F.linear(states, W1, b1)
        eps1 = x1 - mu1
        x1 = x1 + gamma * (back0 - eps1)
        phi1 = F.relu(x1)
        mu0 = F.linear(phi1, W0, b0)
        eps0 = x0 - mu0
        back0 = eps0 @ W0
        x0 = x0 - gamma * eps0
    return x0

def apply_manual_torch_grads(opt: torch.optim.Optimizer, params: tuple[nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter], grads: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
    opt.zero_grad()
    for param, grad in zip(params, grads):
        param.grad = grad.detach().clone()
    opt.step()

class BPValueModel:

    def __init__(self, hidden: int, lr: float, discount: float, seed: int, device: torch.device):
        set_seed(seed)
        self.device = device
        self.discount = discount
        self.net = BPMLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
        self.target_net = BPMLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
        self.target_net.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.last_loss = 0.0

    # give me action values for these states
    def predict_np(self, states: np.ndarray, target: bool=False) -> np.ndarray:
        model = self.target_net if target else self.net
        x = torch.as_tensor(np.asarray(states, dtype=np.float32), device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            y = model(x).cpu().numpy()
        return y

    # copies the live value network's weights into the target value network
    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.net.state_dict())

    # replay_update() trains the value model using old experience from replay memory
    # the replay memory stores transitions (state, action, reward, next_state, done)
    # the goal is to teach the value model:
    # value(state, action_taken) = reward + discount * expected_value(next_state)
    def replay_update(self, memory: list[tuple[np.ndarray, int, float, np.ndarray, bool]], policy_model: 'PolicyModel') -> float:
        if not memory:
            return 0.0
        batch_size = min(BATCH_SIZE, len(memory))
        minibatch = random.sample(memory, batch_size)
        states = np.stack([item[0] for item in minibatch]).astype(np.float32)
        next_states = np.stack([item[3] for item in minibatch]).astype(np.float32)
        actions = np.asarray([item[1] for item in minibatch], dtype=np.int64)
        rewards = np.asarray([item[2] for item in minibatch], dtype=np.float32)
        dones = np.asarray([item[4] for item in minibatch], dtype=np.bool_)
        x = torch.as_tensor(states, device=self.device)
        with torch.no_grad():
            next_policy = policy_model.probs_np(next_states)
            next_values = self.predict_np(next_states, target=True)
            targets = rewards + (~dones).astype(np.float32) * self.discount * np.sum(next_policy * next_values, axis=1)
            y = self.predict_np(states, target=False)
            y[np.arange(batch_size), actions] = targets
            y_t = torch.as_tensor(y, device=self.device)
        qhats = self.net(x)
        loss = F.mse_loss(qhats, y_t)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.detach().cpu().item())
        return self.last_loss

class BPTransitionModel:
    """Learned p_phi(s_next | s, a) for the fuller AIF loop.

    CartPole exposes state directly as observation, so this first transition
    model operates in observed-state space. It is deliberately small and
    separate from value/policy so the existing runner stays intact.
    """

    def __init__(self, hidden: int, lr: float, seed: int, device: torch.device):
        set_seed(seed)
        self.device = device
        self.net = BPMLP(STATE_SIZE + ACTION_SIZE, hidden, STATE_SIZE).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.last_loss = 0.0

    def _features_np(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        state_arr = np.asarray(states, dtype=np.float32)
        if state_arr.ndim == 1:
            state_arr = state_arr[None, :]
        action_arr = np.asarray(actions, dtype=np.int64).reshape(-1)
        if action_arr.shape[0] == 1 and state_arr.shape[0] > 1:
            action_arr = np.full(state_arr.shape[0], int(action_arr[0]), dtype=np.int64)
        if action_arr.shape[0] != state_arr.shape[0]:
            raise ValueError("actions must have one entry per state")
        action_oh = np.zeros((state_arr.shape[0], ACTION_SIZE), dtype=np.float32)
        action_oh[np.arange(state_arr.shape[0]), action_arr] = 1.0
        return np.concatenate([state_arr, action_oh], axis=1)

    def predict_np(self, states: np.ndarray, actions: np.ndarray | int) -> np.ndarray:
        feats = self._features_np(states, np.asarray(actions))
        x = torch.as_tensor(feats, device=self.device)
        with torch.no_grad():
            return self.net(x).detach().cpu().numpy()

    def learn_single(self, state: np.ndarray, action: int, next_state: np.ndarray) -> float:
        feats = self._features_np(np.asarray(state, dtype=np.float32), np.asarray([action]))
        x = torch.as_tensor(feats, device=self.device)
        y = torch.as_tensor(np.asarray(next_state, dtype=np.float32)[None, :], device=self.device)
        pred = self.net(x)
        loss = F.mse_loss(pred, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.detach().cpu().item())
        return self.last_loss

class PCObservationModel:
    """PC observation/state model for Algorithm-1 encoder and decoder kernels.

    CartPole observes the state directly, so both Q_theta(s|o) and p_theta(o|s)
    are 4 -> hidden -> 4 PC networks in this first explicit Algorithm-1 lane.
    The distinction is semantic: encoder maps observation to expected state;
    decoder maps expected state back to observation.
    """

    def __init__(
        self,
        *,
        name: str,
        hidden: int,
        lr: float,
        seed: int,
        gamma_pc: float,
        n_infer: int,
        n_learn: int,
        n_query: int,
        adaptive_inference: bool,
        max_infer_ticks: int,
        max_query_ticks: int,
        hidden_clip: Optional[float] = None,
        eps_clip: Optional[float] = None,
        init: str = 'from_bp',
        query_substrate: str = 'online',
    ):
        self.name = name
        self.lr = lr
        self.gamma_pc = gamma_pc
        self.n_infer = n_infer
        self.n_learn = n_learn
        self.n_query = n_query
        self.adaptive_inference = adaptive_inference
        self.max_infer_ticks = max_infer_ticks
        self.max_query_ticks = max_query_ticks
        self.query_substrate = query_substrate
        self.net = PCNet3Layer(
            k_lut=[STATE_SIZE, hidden, STATE_SIZE],
            act_lut=['linear', 'relu', 'linear'],
            wclip=20.0,
            xclip_lut=[None, hidden_clip, None],
            eps_clip_lut=[eps_clip, eps_clip, eps_clip],
            gamma=gamma_pc,
            alpha=lr,
            seed=seed,
            rtl_init=False,
            gen_k_lut=None,
        )
        self._init_weights(init, seed)
        self.last_loss = 0.0

    def _init_weights(self, init: str, seed: int) -> None:
        if init == 'pc':
            return
        if init != 'xavier' and init != 'from_bp':
            raise ValueError(f"Unknown PC observation init '{init}'")
        rng = np.random.default_rng(seed)
        for layer in (self.net.layer1, self.net.layer0):
            fan_out, fan_in = layer.W.shape
            bound = np.sqrt(6.0 / float(fan_in + fan_out))
            layer.W = rng.uniform(-bound, bound, size=layer.W.shape)
            layer.bias.fill(0.0)

    def _pcnet_nlayer(self) -> PCNetNLayer:
        net = PCNetNLayer(
            k_lut=[STATE_SIZE, self.net.layer1.k, STATE_SIZE],
            act_lut=['linear', 'relu', 'linear'],
            wclip=self.net.layer0.wclip,
            xclip_lut=[self.net.layer0.xclip, self.net.layer1.xclip, self.net.layer2.xclip],
            eps_clip_lut=[self.net.layer0.eps_clip, self.net.layer1.eps_clip, self.net.layer2.eps_clip],
            gamma=self.gamma_pc,
            alpha=0.0,
            bias_lr_scale=self.net.layer0.bls,
            seed=0,
            rtl_init=False,
            gen_k_lut=None,
            bias_init_scale=0.0,
            top_rtl_width=True,
        )
        net.layers[0].W = self.net.layer0.W.copy()
        net.layers[0].bias = self.net.layer0.bias.copy()
        net.layers[1].W = self.net.layer1.W.copy()
        net.layers[1].bias = self.net.layer1.bias.copy()
        return net

    def _online_engine(self, alpha: float = 0.0) -> OnlinePCEngine:
        engine = OnlinePCEngine(
            k_lut=[STATE_SIZE, self.net.layer1.k, STATE_SIZE],
            act_lut=['linear', 'relu', 'linear'],
            alpha=alpha,
            gamma=self.gamma_pc,
            seed=0,
            rtl_init=False,
            gen_k_lut=None,
            top_rtl_width=True,
        )
        engine.net = self._pcnet_nlayer()
        engine.set_rates(alpha=alpha, gamma=self.gamma_pc)
        return engine

    def _copy_online_weights_to_live(self, engine: OnlinePCEngine) -> None:
        self.net.layer0.W = engine.net.layers[0].W.copy()
        self.net.layer0.bias = engine.net.layers[0].bias.copy()
        self.net.layer1.W = engine.net.layers[1].W.copy()
        self.net.layer1.bias = engine.net.layers[1].bias.copy()

    def _query_state_pcnet(self, top: np.ndarray) -> np.ndarray:
        top64 = np.asarray(top, dtype=np.float64)
        net = self._pcnet_nlayer()
        net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        ticks = self.n_query if not self.adaptive_inference else max(self.n_query, self.max_query_ticks)
        for _ in range(ticks):
            net.tick_parallel(top64, None, clamp_top=True, clamp_bottom=False)
        return np.asarray(net.x0, dtype=np.float64)

    def _query_state_online(self, top: np.ndarray) -> np.ndarray:
        top64 = np.asarray(top, dtype=np.float64)
        engine = self._online_engine(alpha=0.0)
        ticks = self.n_query if not self.adaptive_inference else max(self.n_query, self.max_query_ticks)
        engine.run_op(OnlinePCOp(
            name=f'cartpole_{self.name}_query',
            ticks=ticks,
            alpha=0.0,
            gamma=self.gamma_pc,
            top=top64,
            clamp_top=True,
            clamp_bottom=False,
        ))
        return np.asarray(engine.read_bottom(), dtype=np.float64)

    def predict_np(self, tops: np.ndarray) -> np.ndarray:
        top_arr = np.asarray(tops, dtype=np.float64)
        if top_arr.ndim == 1:
            top_arr = top_arr[None, :]
        query = self._query_state_online if self.query_substrate == 'online' else self._query_state_pcnet
        return np.stack([query(top) for top in top_arr], axis=0)

    def learn_single(self, top: np.ndarray, bottom: np.ndarray) -> float:
        top64 = np.asarray(top, dtype=np.float64)
        target = np.asarray(bottom, dtype=np.float64)
        pred = self.predict_np(top64)[0]
        self.last_loss = float(np.mean((pred - target) ** 2))
        engine = self._online_engine(alpha=0.0)
        infer_ticks = self.n_infer if not self.adaptive_inference else max(self.n_infer, self.max_infer_ticks)
        engine.run_op(OnlinePCOp(
            name=f'cartpole_{self.name}_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=self.gamma_pc,
            top=top64,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
        ))
        engine.run_op(OnlinePCOp(
            name=f'cartpole_{self.name}_learn',
            ticks=self.n_learn,
            alpha=self.lr,
            gamma=0.0,
            top=top64,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
        ))
        self._copy_online_weights_to_live(engine)
        return self.last_loss

class PCTransitionModel:
    """PC version of p_phi(s_next | s, a)."""

    def __init__(
        self,
        hidden: int,
        lr: float,
        seed: int,
        gamma_pc: float,
        n_infer: int,
        n_learn: int,
        n_query: int,
        adaptive_inference: bool,
        max_infer_ticks: int,
        max_query_ticks: int,
        hidden_clip: Optional[float] = None,
        eps_clip: Optional[float] = None,
        init: str = 'from_bp',
        query_substrate: str = 'online',
    ):
        self.lr = lr
        self.gamma_pc = gamma_pc
        self.n_infer = n_infer
        self.n_learn = n_learn
        self.n_query = n_query
        self.adaptive_inference = adaptive_inference
        self.max_infer_ticks = max_infer_ticks
        self.max_query_ticks = max_query_ticks
        self.query_substrate = query_substrate
        self.net = PCNet3Layer(
            k_lut=[STATE_SIZE, hidden, STATE_SIZE + ACTION_SIZE],
            act_lut=['linear', 'relu', 'linear'],
            wclip=20.0,
            xclip_lut=[None, hidden_clip, None],
            eps_clip_lut=[eps_clip, eps_clip, eps_clip],
            gamma=gamma_pc,
            alpha=lr,
            seed=seed,
            rtl_init=False,
            gen_k_lut=None,
        )
        self._init_weights(init, seed)
        self.last_loss = 0.0

    def _features_np(self, state: np.ndarray, action: int) -> np.ndarray:
        return np.concatenate([np.asarray(state, dtype=np.float64), one_hot_action(action)])

    def _init_weights(self, init: str, seed: int) -> None:
        if init == 'pc':
            return
        if init != 'xavier' and init != 'from_bp':
            raise ValueError(f"Unknown PC transition init '{init}'")
        rng = np.random.default_rng(seed)
        for layer in (self.net.layer1, self.net.layer0):
            fan_out, fan_in = layer.W.shape
            bound = np.sqrt(6.0 / float(fan_in + fan_out))
            layer.W = rng.uniform(-bound, bound, size=layer.W.shape)
            layer.bias.fill(0.0)

    def _pcnet_nlayer(self) -> PCNetNLayer:
        net = PCNetNLayer(
            k_lut=[STATE_SIZE, self.net.layer1.k, STATE_SIZE + ACTION_SIZE],
            act_lut=['linear', 'relu', 'linear'],
            wclip=self.net.layer0.wclip,
            xclip_lut=[self.net.layer0.xclip, self.net.layer1.xclip, self.net.layer2.xclip],
            eps_clip_lut=[self.net.layer0.eps_clip, self.net.layer1.eps_clip, self.net.layer2.eps_clip],
            gamma=self.gamma_pc,
            alpha=0.0,
            bias_lr_scale=self.net.layer0.bls,
            seed=0,
            rtl_init=False,
            gen_k_lut=None,
            bias_init_scale=0.0,
            top_rtl_width=True,
        )
        net.layers[0].W = self.net.layer0.W.copy()
        net.layers[0].bias = self.net.layer0.bias.copy()
        net.layers[1].W = self.net.layer1.W.copy()
        net.layers[1].bias = self.net.layer1.bias.copy()
        return net

    def _online_engine(self, alpha: float = 0.0) -> OnlinePCEngine:
        engine = OnlinePCEngine(
            k_lut=[STATE_SIZE, self.net.layer1.k, STATE_SIZE + ACTION_SIZE],
            act_lut=['linear', 'relu', 'linear'],
            alpha=alpha,
            gamma=self.gamma_pc,
            seed=0,
            rtl_init=False,
            gen_k_lut=None,
            top_rtl_width=True,
        )
        engine.net = self._pcnet_nlayer()
        engine.set_rates(alpha=alpha, gamma=self.gamma_pc)
        return engine

    def _copy_online_weights_to_live(self, engine: OnlinePCEngine) -> None:
        self.net.layer0.W = engine.net.layers[0].W.copy()
        self.net.layer0.bias = engine.net.layers[0].bias.copy()
        self.net.layer1.W = engine.net.layers[1].W.copy()
        self.net.layer1.bias = engine.net.layers[1].bias.copy()

    def _query_state_pcnet(self, state: np.ndarray, action: int) -> np.ndarray:
        top = self._features_np(state, action)
        net = self._pcnet_nlayer()
        net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        ticks = self.n_query if not self.adaptive_inference else max(self.n_query, self.max_query_ticks)
        for _ in range(ticks):
            net.tick_parallel(top, None, clamp_top=True, clamp_bottom=False)
        return np.asarray(net.x0, dtype=np.float64)

    def _query_state_online(self, state: np.ndarray, action: int) -> np.ndarray:
        top = self._features_np(state, action)
        engine = self._online_engine(alpha=0.0)
        ticks = self.n_query if not self.adaptive_inference else max(self.n_query, self.max_query_ticks)
        engine.run_op(OnlinePCOp(
            name='cartpole_transition_query',
            ticks=ticks,
            alpha=0.0,
            gamma=self.gamma_pc,
            top=top,
            clamp_top=True,
            clamp_bottom=False,
        ))
        return np.asarray(engine.read_bottom(), dtype=np.float64)

    def predict_np(self, states: np.ndarray, actions: np.ndarray | int) -> np.ndarray:
        state_arr = np.asarray(states, dtype=np.float64)
        if state_arr.ndim == 1:
            state_arr = state_arr[None, :]
        action_arr = np.asarray(actions, dtype=np.int64).reshape(-1)
        if action_arr.shape[0] == 1 and state_arr.shape[0] > 1:
            action_arr = np.full(state_arr.shape[0], int(action_arr[0]), dtype=np.int64)
        if action_arr.shape[0] != state_arr.shape[0]:
            raise ValueError("actions must have one entry per state")
        query = self._query_state_online if self.query_substrate == 'online' else self._query_state_pcnet
        return np.stack([query(s, int(a)) for s, a in zip(state_arr, action_arr)], axis=0)

    def learn_single(self, state: np.ndarray, action: int, next_state: np.ndarray) -> float:
        top = self._features_np(state, action)
        target = np.asarray(next_state, dtype=np.float64)
        pred = self.predict_np(state, action)[0]
        self.last_loss = float(np.mean((pred - target) ** 2))
        engine = self._online_engine(alpha=0.0)
        engine.run_op(OnlinePCOp(
            name='cartpole_transition_infer',
            ticks=self.n_infer if not self.adaptive_inference else max(self.n_infer, self.max_infer_ticks),
            alpha=0.0,
            gamma=self.gamma_pc,
            top=top,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
        ))
        engine.run_op(OnlinePCOp(
            name='cartpole_transition_learn',
            ticks=self.n_learn,
            alpha=self.lr,
            gamma=0.0,
            top=top,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
        ))
        self._copy_online_weights_to_live(engine)
        return self.last_loss

class PCValueModel:

    def __init__(self, hidden: int, lr: float, discount: float, seed: int, gamma_pc: float, n_infer: int, n_learn: int, n_query: int, adaptive_inference: bool, settle_tol: float, max_infer_ticks: int, max_query_ticks: int, value_scale: float=100.0, value_clip: Optional[float]=None, hidden_clip: Optional[float]=None, eps_clip: Optional[float]=None, init: str='from_bp', device: Optional[torch.device]=None, optimizer: str='adam', trace_scale: float=1.0, gradient_mode: str='pc', nudge_beta: float=0.001, tick_grad_scale: float=1.0, tick_td_mode: str='forward', query_substrate: str='pcnet', sparse_lower_to_upper: Optional[int]=None, sparse_upper_to_lower: Optional[int]=None):
        set_seed(seed)
        self.discount = discount
        self.lr = lr
        self.gamma_pc = gamma_pc
        self.n_infer = n_infer
        self.n_learn = n_learn
        self.n_query = n_query
        self.adaptive_inference = adaptive_inference
        self.settle_tol = settle_tol
        self.max_infer_ticks = max_infer_ticks
        self.max_query_ticks = max_query_ticks
        self.value_scale = value_scale
        self.optimizer = optimizer
        self.trace_scale = trace_scale
        self.gradient_mode = gradient_mode
        self.nudge_beta = nudge_beta
        self.tick_grad_scale = tick_grad_scale
        self.tick_td_mode = tick_td_mode
        self.query_substrate = query_substrate
        self.torch_fast = gradient_mode in ('pc_nudge_gated_fast', 'bp_equiv_fast')
        self.torch_tick_exactlocal = gradient_mode == 'pc_nudge_gated_torch_exactlocal'
        self.torch_tick = gradient_mode in ('pc_nudge_gated_torch_tick', 'pc_nudge_gated_torch_backvec', 'pc_nudge_gated_torch_exactlocal')
        self.torch_tick_backvec = gradient_mode == 'pc_nudge_gated_torch_backvec'
        self.device = device if device is not None else torch.device('cpu')
        self.net = PCNet3Layer(k_lut=[ACTION_SIZE, hidden, STATE_SIZE], act_lut=['relu', 'linear', 'linear'], wclip=20.0, xclip_lut=[value_clip, hidden_clip, None], eps_clip_lut=[eps_clip, eps_clip, eps_clip], gamma=gamma_pc, alpha=lr, seed=seed, rtl_init=False, gen_k_lut=None)
        self._init_weights(init, seed, hidden, device)
        self.sparse_masks = pc3_adjacent_masks(self.net, sparse_lower_to_upper, sparse_upper_to_lower)
        if self.sparse_masks and (self.torch_fast or self.torch_tick):
            raise ValueError("sparse PC masks are currently supported on NumPy/PC paths, not Torch fast/tick modes")
        self._apply_sparse_masks()
        self._target_W0 = self.net.layer0.W.copy()
        self._target_b0 = self.net.layer0.bias.copy()
        self._target_W1 = self.net.layer1.W.copy()
        self._target_b1 = self.net.layer1.bias.copy()
        self.last_loss = 0.0
        self.settle_calls = 0
        self.settle_ticks = 0
        self.settle_cap_hits = 0
        self.settle_final_delta = 0.0
        self._adam_t = 0
        self._adam_m, self._adam_v = pc_adam_buffers(hidden)
        if self.torch_fast or self.torch_tick:
            self._init_torch_fast_state()

    def _apply_sparse_masks(self) -> None:
        pc_apply_masks(self.net, self.sparse_masks)

    def _init_weights(self, init: str, seed: int, hidden: int, device: Optional[torch.device]) -> None:
        init_pc3_from_bp_or_xavier(self.net, init, seed, hidden, device)

    def _init_torch_fast_state(self) -> None:
        self.tW0, self.tb0, self.tW1, self.tb1, self.topt = make_torch_pc_state(self.net, self.device, self.lr)
        self._sync_torch_target()

    def _sync_torch_target(self) -> None:
        self.t_target_W0 = self.tW0.detach().clone()
        self.t_target_b0 = self.tb0.detach().clone()
        self.t_target_W1 = self.tW1.detach().clone()
        self.t_target_b1 = self.tb1.detach().clone()

    def _torch_forward(self, states: torch.Tensor, target: bool=False, raw_units: bool=True) -> torch.Tensor:
        W0, b0, W1, b1 = (self.t_target_W0, self.t_target_b0, self.t_target_W1, self.t_target_b1) if target else (self.tW0, self.tb0, self.tW1, self.tb1)
        hidden = F.relu(F.linear(states, W1, b1))
        out_norm = F.linear(hidden, W0, b0)
        return out_norm * self.value_scale if raw_units else out_norm

    # asks the PC value model for predition by running predictive-coding ticks in Torch
    def _torch_tick_query(self, states: torch.Tensor, target: bool=False, ticks: Optional[int]=None, raw_units: bool=True) -> torch.Tensor:
        W0, b0, W1, b1 = (self.t_target_W0, self.t_target_b0, self.t_target_W1, self.t_target_b1) if target else (self.tW0, self.tb0, self.tW1, self.tb1)
        n_ticks = self.n_query if ticks is None else ticks
        x0 = torch_pc_tick_query(states, W0, b0, W1, b1, self.gamma_pc, n_ticks)
        return x0 * self.value_scale if raw_units else x0

    def _value_pcnet_nlayer(self, target: bool=False) -> PCNetNLayer:
        """Build a same-weight PCNetNLayer view of the value PC kernel.

        This is the RTL-facing representation of the CartPole value network:
        bottom action values, one ReLU hidden layer, top CartPole state. The
        older PCNet3Layer object is kept for legacy update modes, but query
        verification should go through this N-layer view because it matches the
        pc_network_nlayer RTL boundary schedule.
        """
        net = PCNetNLayer(
            k_lut=[ACTION_SIZE, self.net.layer1.k, STATE_SIZE],
            act_lut=['relu', 'linear', 'linear'],
            wclip=self.net.layer0.wclip,
            xclip_lut=[self.net.layer0.xclip, self.net.layer1.xclip, self.net.layer2.xclip],
            eps_clip_lut=[self.net.layer0.eps_clip, self.net.layer1.eps_clip, self.net.layer2.eps_clip],
            gamma=self.gamma_pc,
            alpha=0.0,
            bias_lr_scale=self.net.layer0.bls,
            seed=0,
            rtl_init=True,
            gen_k_lut=[8, 64, 64],
            bias_init_scale=0.0,
            top_rtl_width=True,
        )
        if target:
            net.layers[0].W = self._target_W0.copy()
            net.layers[0].bias = self._target_b0.copy()
            net.layers[1].W = self._target_W1.copy()
            net.layers[1].bias = self._target_b1.copy()
        else:
            net.layers[0].W = self.net.layer0.W.copy()
            net.layers[0].bias = self.net.layer0.bias.copy()
            net.layers[1].W = self.net.layer1.W.copy()
            net.layers[1].bias = self.net.layer1.bias.copy()
        return net

    # builds RTL PC Network, then queries it.
    # does the same conceptual job as _torch_tick_query but using RTL
    def _query_state_rtl(self, state: np.ndarray, target: bool=False) -> np.ndarray:
        net = self._value_pcnet_nlayer(target=target)
        net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        total_ticks = self.n_query if not self.adaptive_inference else max(self.n_query, self.max_query_ticks)
        for _ in range(total_ticks):
            net.tick_parallel(np.asarray(state, dtype=np.float64), None, clamp_top=True, clamp_bottom=False)
        return np.asarray(net.x0 * self.value_scale, dtype=np.float64)

    def _value_online_engine(self, target: bool=False, alpha: float=0.0) -> OnlinePCEngine:
        engine = OnlinePCEngine(
            k_lut=[ACTION_SIZE, self.net.layer1.k, STATE_SIZE],
            act_lut=['relu', 'linear', 'linear'],
            alpha=alpha,
            gamma=self.gamma_pc,
            seed=0,
            rtl_init=True,
            gen_k_lut=[8, 64, 64],
            top_rtl_width=True,
        )
        engine.net = self._value_pcnet_nlayer(target=target)
        engine.set_rates(alpha=alpha, gamma=self.gamma_pc)
        return engine

    def _query_state_online(self, state: np.ndarray, target: bool=False) -> np.ndarray:
        engine = self._value_online_engine(target=target, alpha=0.0)
        total_ticks = self.n_query if not self.adaptive_inference else max(self.n_query, self.max_query_ticks)
        engine.run_op(OnlinePCOp(
            name='cartpole_value_query_target' if target else 'cartpole_value_query',
            ticks=total_ticks,
            alpha=0.0,
            gamma=self.gamma_pc,
            top=np.asarray(state, dtype=np.float64),
            clamp_top=True,
            clamp_bottom=False,
        ))
        return np.asarray(engine.read_bottom() * self.value_scale, dtype=np.float64)

    def _copy_online_weights_to_live(self, engine: OnlinePCEngine) -> None:
        self.net.layer0.W = engine.net.layers[0].W.copy()
        self.net.layer0.bias = engine.net.layers[0].bias.copy()
        self.net.layer1.W = engine.net.layers[1].W.copy()
        self.net.layer1.bias = engine.net.layers[1].bias.copy()

    # numpy wrapper around RTL-facing PC query path
    # takes either one state or a batch of states then returns predicted action values
    def pcnet_nlayer_query_np(self, states: np.ndarray, target: bool=False) -> np.ndarray:
        """Public bridge query used by RTL/kernel equivalence checks."""
        arr = np.asarray(states, dtype=np.float64)
        if arr.ndim == 1:
            return self._query_state_rtl(arr, target=target)[None, :]
        return np.stack([self._query_state_rtl(s, target=target) for s in arr], axis=0)

    def online_query_np(self, states: np.ndarray, target: bool=False) -> np.ndarray:
        """Hardware-shaped online-engine query path for the CartPole value kernel."""
        arr = np.asarray(states, dtype=np.float64)
        if arr.ndim == 1:
            return self._query_state_online(arr, target=target)[None, :]
        return np.stack([self._query_state_online(s, target=target) for s in arr], axis=0)

    def online_query_equivalence(self, states: np.ndarray, target: bool=False) -> dict[str, float]:
        pcnet = self.pcnet_nlayer_query_np(states, target=target)
        online = self.online_query_np(states, target=target)
        diff = online - pcnet
        return {
            'pc_value_online_query_max_abs': float(np.max(np.abs(diff))),
            'pc_value_online_query_mean_abs': float(np.mean(np.abs(diff))),
        }

    def diagnostics(self) -> dict[str, float]:
        return pc_diagnostics('pc_value', self.settle_calls, self.settle_ticks, self.settle_cap_hits, self.settle_final_delta)

    # measures whether two different query methods disagree.
    def query_drift_diagnostics(self, states: np.ndarray) -> dict[str, float]:
        if not (self.torch_fast or self.torch_tick):
            return {}
        states_t = torch.as_tensor(np.asarray(states, dtype=np.float32), device=self.device)
        if states_t.ndim == 1:
            states_t = states_t.unsqueeze(0)
        with torch.no_grad():
            direct = self._torch_forward(states_t, target=False, raw_units=True)
            tick = self._torch_tick_query(states_t, target=False, raw_units=True)
            target_direct = self._torch_forward(states_t, target=True, raw_units=True)
            target_tick = self._torch_tick_query(states_t, target=True, raw_units=True)
            drift = tick - direct
            target_drift = target_tick - target_direct
            weight_norm = torch.sqrt((self.tW0 ** 2).sum() + (self.tb0 ** 2).sum() + (self.tW1 ** 2).sum() + (self.tb1 ** 2).sum())
            target_gap = torch.sqrt(((self.tW0 - self.t_target_W0) ** 2).sum() + ((self.tb0 - self.t_target_b0) ** 2).sum() + ((self.tW1 - self.t_target_W1) ** 2).sum() + ((self.tb1 - self.t_target_b1) ** 2).sum())
            return {'pc_value_query_mse': float((drift ** 2).mean().detach().cpu().item()), 'pc_value_query_max_abs': float(drift.abs().max().detach().cpu().item()), 'pc_value_query_direct_abs_mean': float(direct.abs().mean().detach().cpu().item()), 'pc_value_query_tick_abs_mean': float(tick.abs().mean().detach().cpu().item()), 'pc_value_target_query_mse': float((target_drift ** 2).mean().detach().cpu().item()), 'pc_value_target_query_max_abs': float(target_drift.abs().max().detach().cpu().item()), 'pc_value_weight_norm': float(weight_norm.detach().cpu().item()), 'pc_value_target_weight_gap': float(target_gap.detach().cpu().item())}

    # either use the Torch path or the pcnet_nlayer_query_np() path
    def predict_np(self, states: np.ndarray, target: bool=False) -> np.ndarray:
        if self.torch_fast or self.torch_tick:
            x = torch.as_tensor(np.asarray(states, dtype=np.float32), device=self.device)
            if x.ndim == 1:
                x = x.unsqueeze(0)
            with torch.no_grad():
                if self.torch_tick:
                    pred = self._torch_tick_query(x, target=target, raw_units=True)
                else:
                    pred = self._torch_forward(x, target=target, raw_units=True)
                return pred.detach().cpu().numpy()
        arr = np.asarray(states, dtype=np.float64)
        if self.query_substrate == 'online':
            return self.online_query_np(arr, target=target)
        return self.pcnet_nlayer_query_np(arr, target=target)

    def sync_target(self) -> None:
        if self.torch_fast or self.torch_tick:
            self._sync_torch_target()
            return
        self._apply_sparse_masks()
        self._target_W0 = self.net.layer0.W.copy()
        self._target_b0 = self.net.layer0.bias.copy()
        self._target_W1 = self.net.layer1.W.copy()
        self._target_b1 = self.net.layer1.bias.copy()

    # settle internal hidden states,
    # update weights to better predict those settled states/targets
    # clamp input/output -> settle hidden states -> local PC weight update ticks
    def _learn_single(self, state: np.ndarray, target_vec_raw: np.ndarray) -> None:
        target_norm = np.asarray(target_vec_raw, dtype=np.float64) / self.value_scale
        self.net.reset_state()
        self.net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        run_pc_ticks(self, np.asarray(state, dtype=np.float64), target_norm, True, self.n_infer, self.max_infer_ticks)
        self.net.set_rates(alpha=self.lr, gamma=0.0)
        for _ in range(self.n_learn):
            self.net.tick(np.asarray(state, dtype=np.float64), target_norm, clamp_top=True, clamp_bottom=True)
        self._apply_sparse_masks()

    def _learn_single_online(self, state: np.ndarray, target_vec_raw: np.ndarray) -> None:
        state64 = np.asarray(state, dtype=np.float64)
        target_norm = np.asarray(target_vec_raw, dtype=np.float64) / self.value_scale
        engine = self._value_online_engine(target=False, alpha=0.0)
        engine.run_op(OnlinePCOp(
            name='cartpole_value_infer',
            ticks=self.n_infer if not self.adaptive_inference else max(self.n_infer, self.max_infer_ticks),
            alpha=0.0,
            gamma=self.gamma_pc,
            top=state64,
            bottom=target_norm,
            clamp_top=True,
            clamp_bottom=True,
        ))
        engine.run_op(OnlinePCOp(
            name='cartpole_value_learn',
            ticks=self.n_learn,
            alpha=self.lr,
            gamma=0.0,
            top=state64,
            bottom=target_norm,
            clamp_top=True,
            clamp_bottom=True,
        ))
        self._copy_online_weights_to_live(engine)
        self._apply_sparse_masks()

    # does almost the same "clamp and settle" setup as _learn_single()
    # but instead of directly updating the weights,
    # extracts a gradient-like update and returns it
    def _pc_gradient_single(self, state: np.ndarray, target_vec_raw: np.ndarray) -> dict[str, np.ndarray]:
        if self.gradient_mode == 'bp_equiv':
            return self._bp_equiv_gradient_single(state, target_vec_raw)
        if self.gradient_mode == 'pc_nudge_gated':
            return self._pc_nudge_gated_gradient_single(state, target_vec_raw)
        target_norm = np.asarray(target_vec_raw, dtype=np.float64) / self.value_scale
        state64 = np.asarray(state, dtype=np.float64)
        self.net.reset_state()
        self.net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        run_pc_ticks(self, state64, target_norm, True, self.n_infer, self.max_infer_ticks)
        hidden_phi, _ = self.net.layer0.phi_fn(self.net.layer1.x_state)
        input_phi, _ = self.net.layer1.phi_fn(self.net.layer2.x_state)
        return {'W0': -np.outer(self.net.layer0.eps, hidden_phi), 'b0': -self.net.layer0.eps.copy(), 'W1': -np.outer(self.net.layer1.eps, input_phi), 'b1': -self.net.layer1.eps.copy()}

    # a more careful, more BP-like version of _pc_gradient_single()
    def _pc_nudge_gated_gradient_single(self, state: np.ndarray, target_vec_raw: np.ndarray) -> dict[str, np.ndarray]:
        beta = max(float(self.nudge_beta), 1e-12)
        state64 = np.asarray(state, dtype=np.float64)
        pred_norm = self.pcnet_nlayer_query_np(state64, target=False)[0] / self.value_scale
        target_norm = np.asarray(target_vec_raw, dtype=np.float64) / self.value_scale
        nudged_target = pred_norm + beta * (target_norm - pred_norm)
        self.net.reset_state()
        self.net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        run_pc_ticks(self, state64, nudged_target, True, self.n_infer, self.max_infer_ticks)
        hidden_phi, hidden_prime = self.net.layer0.phi_fn(self.net.layer1.x_state)
        input_phi, _ = self.net.layer1.phi_fn(self.net.layer2.x_state)
        gated_hidden_eps = self.net.layer1.eps * hidden_prime
        scale = 1.0 / beta
        return {'W0': -scale * np.outer(self.net.layer0.eps, hidden_phi), 'b0': -scale * self.net.layer0.eps.copy(), 'W1': -scale * np.outer(gated_hidden_eps, input_phi), 'b1': -scale * gated_hidden_eps.copy()}

    # the "forget the PC learning rule, compute the exact backprop gradient by hand" diagnostic path.
    # belongs to PCValueModel, but it does not use PC settling dynamics.
    # Treats the PC value model's weights as a normal two-layer MLP
    def _bp_equiv_gradient_single(self, state: np.ndarray, target_vec_raw: np.ndarray) -> dict[str, np.ndarray]:
        """Exact BP gradient for the PC value net's current two-layer MLP.

        This is a diagnostic bridge, not a substrate claim: it keeps the PC
        model/target/query path intact while isolating whether the CartPole gap
        comes from the outer Millidge loop or from the local PC learning rule.
        """
        state64 = np.asarray(state, dtype=np.float64)
        target_norm = np.asarray(target_vec_raw, dtype=np.float64) / self.value_scale
        z1 = self.net.layer1.W @ state64 + self.net.layer1.bias
        h = np.maximum(0.0, z1)
        y = self.net.layer0.W @ h + self.net.layer0.bias
        dy = 2.0 / ACTION_SIZE * (y - target_norm)
        dh = self.net.layer0.W.T @ dy
        dz1 = dh * (z1 > 0.0)
        return {'W0': np.outer(dy, h), 'b0': dy, 'W1': np.outer(dz1, state64), 'b1': dz1}

    # wrapper around _pc_gradient_single()
    # takes in a batch of states and target value vectors,
    # computes a PC gradient for each sample, averages those gradients,
    # then applies Adam to update the PC value model weights.
    def _learn_batch_adam(self, states: np.ndarray, targets_raw: np.ndarray) -> None:
        grads = zero_pc_grads(self.net)
        for state, target_vec in zip(states, targets_raw):
            sample_grads = self._pc_gradient_single(state, target_vec)
            for key in grads:
                grads[key] += sample_grads[key]
        scale = 1.0 / max(1, len(states))
        for key in grads:
            grads[key] *= scale
        self._adam_t += 1
        pc_apply_adam(self.net, grads, self._adam_m, self._adam_v, self._adam_t, self.lr)
        self._apply_sparse_masks()

    def replay_update(self, memory: list[tuple[np.ndarray, int, float, np.ndarray, bool]], policy_model: 'PolicyModel') -> float:
        if not memory:
            return 0.0
        if (self.torch_fast or self.torch_tick) and self.optimizer == 'adam':
            return self._replay_update_torch_fast(memory, policy_model)
        batch_size = min(BATCH_SIZE, len(memory))
        minibatch = random.sample(memory, batch_size)
        states = []
        targets_raw = []
        losses = []
        for state, action, reward, next_state, done in minibatch:
            target = float(reward)
            if not done:
                next_policy = policy_model.probs_np(np.asarray(next_state, dtype=np.float64))
                next_values = self.predict_np(np.asarray(next_state, dtype=np.float64), target=True)[0]
                target += self.discount * float(np.dot(next_policy[0], next_values))
            current = self.predict_np(np.asarray(state, dtype=np.float64), target=False)[0]
            losses.append(abs(target - current[action]))
            current[action] = target
            states.append(np.asarray(state, dtype=np.float64))
            targets_raw.append(current)
            if self.optimizer == 'hebbian':
                self._learn_single(state, current)
            elif self.optimizer == 'online':
                self._learn_single_online(state, current)
            elif self.optimizer == 'trace':
                pc_apply_trace(self.net, self._pc_gradient_single(state, current), self._adam_m, self._adam_v, self.lr, self.trace_scale)
                self._apply_sparse_masks()
        if self.optimizer == 'adam' and states:
            self._learn_batch_adam(np.stack(states), np.stack(targets_raw))
        self._apply_sparse_masks()
        self.last_loss = float(np.mean(losses)) if losses else 0.0
        return self.last_loss

    def _replay_update_torch_fast(self, memory: list[tuple[np.ndarray, int, float, np.ndarray, bool]], policy_model: 'PolicyModel') -> float:
        batch_size = min(BATCH_SIZE, len(memory))
        minibatch = random.sample(memory, batch_size)
        states = np.stack([item[0] for item in minibatch]).astype(np.float32)
        next_states = np.stack([item[3] for item in minibatch]).astype(np.float32)
        actions = np.asarray([item[1] for item in minibatch], dtype=np.int64)
        rewards = np.asarray([item[2] for item in minibatch], dtype=np.float32)
        dones = np.asarray([item[4] for item in minibatch], dtype=np.bool_)
        states_t = torch.as_tensor(states, device=self.device)
        next_states_t = torch.as_tensor(next_states, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards_t = torch.as_tensor(rewards, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.bool, device=self.device)
        with torch.no_grad():
            next_policy = torch.as_tensor(policy_model.probs_np(next_states), dtype=torch.float32, device=self.device)
            next_values = self._torch_tick_query(next_states_t, target=True, raw_units=True) if self.torch_tick and self.tick_td_mode == 'tick' else self._torch_forward(next_states_t, target=True, raw_units=True)
            targets = rewards_t + (~dones_t).float() * self.discount * (next_policy * next_values).sum(dim=1)
            target_vec = (self._torch_tick_query(states_t, target=False, raw_units=True) if self.torch_tick and self.tick_td_mode == 'tick' else self._torch_forward(states_t, target=False, raw_units=True)).detach()
            target_vec[torch.arange(batch_size, device=self.device), actions_t] = targets
        pred = self._torch_tick_query(states_t, target=False, raw_units=True) if self.torch_tick else self._torch_forward(states_t, target=False, raw_units=True)
        if self.torch_tick:
            if self.torch_tick_exactlocal:
                return self._replay_update_torch_exactlocal(states_t, actions_t, targets, target_vec)
            return self._replay_update_torch_tick(states_t, actions_t, targets, target_vec, pred)
        if self.gradient_mode == 'bp_equiv_fast':
            loss = F.mse_loss(pred, target_vec)
        else:
            pred_norm = pred / self.value_scale
            target_norm = target_vec / self.value_scale
            loss = 0.5 * ((pred_norm - target_norm) ** 2).sum(dim=1).mean()
        self.topt.zero_grad()
        loss.backward()
        self.topt.step()
        with torch.no_grad():
            per_sample_error = torch.abs(targets - pred[torch.arange(batch_size, device=self.device), actions_t])
            self.last_loss = float(per_sample_error.mean().detach().cpu().item())
        return self.last_loss

    def _replay_update_torch_exactlocal(self, states_t: torch.Tensor, actions_t: torch.Tensor, targets: torch.Tensor, target_vec: torch.Tensor) -> float:
        with torch.no_grad():
            batch = states_t.shape[0]
            x1 = torch.full((batch, self.tW1.shape[0]), 0.001, dtype=states_t.dtype, device=self.device)
            x0 = torch.full((batch, self.tW0.shape[0]), 0.001, dtype=states_t.dtype, device=self.device)
            back0 = torch.zeros((batch, self.tW1.shape[0]), dtype=states_t.dtype, device=self.device)

            # predictive coding settling process
            for _ in range(self.n_query):
                mu1 = F.linear(states_t, self.tW1, self.tb1)
                eps1 = x1 - mu1
                x1 = x1 + self.gamma_pc * (back0 - eps1)
                hidden_phi = F.relu(x1)
                mu0 = F.linear(hidden_phi, self.tW0, self.tb0)
                eps0 = x0 - mu0
                back0 = eps0 @ self.tW0
                x0 = x0 - self.gamma_pc * eps0
            pred = x0 * self.value_scale
            pred_norm = pred / self.value_scale
            target_norm = pred_norm.clone()
            target_norm[torch.arange(batch, device=self.device), actions_t] = targets / self.value_scale
            out_delta = pred_norm - target_norm
            hidden_prime = (x1 > 0.0).float()
            hidden_delta = out_delta @ self.tW0 * hidden_prime
            grad_W0 = out_delta.T @ hidden_phi / batch
            grad_b0 = out_delta.mean(dim=0)
            grad_W1 = hidden_delta.T @ states_t / batch
            grad_b1 = hidden_delta.mean(dim=0)
        apply_manual_torch_grads(self.topt, (self.tW0, self.tb0, self.tW1, self.tb1), (grad_W0, grad_b0, grad_W1, grad_b1))
        with torch.no_grad():
            per_sample_error = torch.abs(targets - pred[torch.arange(states_t.shape[0], device=self.device), actions_t])
            self.last_loss = float(per_sample_error.mean().detach().cpu().item())
        return self.last_loss

    def _replay_update_torch_tick(self, states_t: torch.Tensor, actions_t: torch.Tensor, targets: torch.Tensor, target_vec: torch.Tensor, pred: torch.Tensor) -> float:
        beta = max(float(self.nudge_beta), 1e-12)
        pred_norm = pred.detach() / self.value_scale
        target_norm = target_vec.detach() / self.value_scale
        nudged = pred_norm + beta * (target_norm - pred_norm)
        batch = states_t.shape[0]
        x1 = torch.full((batch, self.tW1.shape[0]), 0.001, dtype=states_t.dtype, device=self.device)
        x0 = torch.full((batch, self.tW0.shape[0]), 0.001, dtype=states_t.dtype, device=self.device)
        back0 = torch.zeros((batch, self.tW1.shape[0]), dtype=states_t.dtype, device=self.device)
        eps0 = torch.zeros((batch, self.tW0.shape[0]), dtype=states_t.dtype, device=self.device)
        eps1 = torch.zeros((batch, self.tW1.shape[0]), dtype=states_t.dtype, device=self.device)
        with torch.no_grad():
            for _ in range(self.n_infer):
                mu1 = F.linear(states_t, self.tW1, self.tb1)
                eps1 = x1 - mu1
                x1 = x1 + self.gamma_pc * (back0 - eps1)
                phi1 = F.relu(x1)
                mu0 = F.linear(phi1, self.tW0, self.tb0)
                eps0 = nudged - mu0
                back0 = eps0 @ self.tW0
                x0 = nudged
            hidden_phi = F.relu(x1)
            hidden_prime = (x1 > 0.0).float()
            hidden_signal = back0 if self.torch_tick_backvec else eps1
            gated_eps1 = hidden_signal * hidden_prime
            scale = self.tick_grad_scale / beta
            grad_W0 = -scale * (eps0.T @ hidden_phi) / batch
            grad_b0 = -scale * eps0.mean(dim=0)
            grad_W1 = -scale * (gated_eps1.T @ states_t) / batch
            grad_b1 = -scale * gated_eps1.mean(dim=0)
        apply_manual_torch_grads(self.topt, (self.tW0, self.tb0, self.tW1, self.tb1), (grad_W0, grad_b0, grad_W1, grad_b1))
        with torch.no_grad():
            per_sample_error = torch.abs(targets - pred[torch.arange(states_t.shape[0], device=self.device), actions_t])
            self.last_loss = float(per_sample_error.mean().detach().cpu().item())
        return self.last_loss

    # trains the PC value model to copy a BP value model.
    def distill_from_teacher(self, memory: list[tuple[np.ndarray, int, float, np.ndarray, bool]], teacher_model: BPValueModel) -> float:
        if not memory:
            return 0.0
        batch_size = min(BATCH_SIZE, len(memory))
        minibatch = random.sample(memory, batch_size)
        states = np.stack([item[0] for item in minibatch]).astype(np.float32)
        teacher_targets = teacher_model.predict_np(states)
        losses = []
        for state, target in zip(states, teacher_targets):
            pred = self.predict_np(state, target=False)[0]
            losses.append(float(np.mean((pred - target) ** 2)))
            self._learn_single(state, target)
        self.last_loss = float(np.mean(losses)) if losses else 0.0
        return self.last_loss
PolicyModel = object

class BPPolicyModel:

    def __init__(self, hidden: int, lr: float, seed: int, device: torch.device):
        set_seed(seed)
        self.device = device
        self.net = BPMLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.last_loss = 0.0

    def logits_np(self, states: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(states, dtype=np.float32), device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            y = self.net(x).cpu().numpy()
        return y

    def probs_np(self, states: np.ndarray) -> np.ndarray:
        logits = self.logits_np(states)
        if logits.ndim == 1:
            logits = logits[None, :]
        return np.stack([softmax_np(row) for row in logits], axis=0)

    def sample_action(self, state: np.ndarray) -> int:
        x = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device).unsqueeze(0)
        probs = F.softmax(self.net(x), dim=1).squeeze(0)
        return sample_action_from_probs(probs)

    def update_histories(self, histories: list[History], value_model: object) -> float:
        losses = []
        for hist in histories:
            if not hist.states:
                continue
            states = np.asarray(hist.states, dtype=np.float32)
            states_t = torch.as_tensor(states, device=self.device)
            p = F.softmax(self.net(states_t), dim=1)
            with torch.no_grad():
                v = torch.as_tensor(value_model.predict_np(states), dtype=torch.float32, device=self.device)
            losses.append(-(p * F.log_softmax(v, dim=1)).sum(dim=1).mean())
        if not losses:
            self.last_loss = 0.0
            return 0.0
        loss = torch.stack(losses).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.detach().cpu().item())
        return self.last_loss

class PCPolicyModel:

    def __init__(self, hidden: int, lr: float, seed: int, gamma_pc: float, n_infer: int, n_learn: int, n_query: int, adaptive_inference: bool, settle_tol: float, max_infer_ticks: int, max_query_ticks: int, policy_clip: float=5.0, hidden_clip: Optional[float]=None, smoothing: float=0.02, eps_clip: Optional[float]=None, init: str='from_bp', device: Optional[torch.device]=None, optimizer: str='adam', trace_scale: float=1.0, gradient_mode: str='pc', tick_grad_scale: float=1.0, batch_histories: bool=False, query_substrate: str='pc3', sparse_lower_to_upper: Optional[int]=None, sparse_upper_to_lower: Optional[int]=None):
        set_seed(seed)
        self.lr = lr
        self.gamma_pc = gamma_pc
        self.n_infer = n_infer
        self.n_learn = n_learn
        self.n_query = n_query
        self.adaptive_inference = adaptive_inference
        self.settle_tol = settle_tol
        self.max_infer_ticks = max_infer_ticks
        self.max_query_ticks = max_query_ticks
        self.policy_clip = policy_clip
        self.smoothing = smoothing
        self.optimizer = optimizer
        self.trace_scale = trace_scale
        self.gradient_mode = gradient_mode
        self.tick_grad_scale = tick_grad_scale
        self.batch_histories = batch_histories
        self.query_substrate = query_substrate
        self.torch_fast = gradient_mode == 'fast'
        self.torch_tick = gradient_mode in ('torch_tick', 'torch_tick_gated')
        self.torch_tick_gated = gradient_mode == 'torch_tick_gated'
        self.device = device if device is not None else torch.device('cpu')
        self.net = PCNet3Layer(k_lut=[ACTION_SIZE, hidden, STATE_SIZE], act_lut=['relu', 'linear', 'linear'], wclip=20.0, xclip_lut=[policy_clip, hidden_clip, None], eps_clip_lut=[eps_clip, eps_clip, eps_clip], gamma=gamma_pc, alpha=lr, seed=seed, rtl_init=False, gen_k_lut=None)
        self._init_weights(init, seed, hidden, device)
        self.sparse_masks = pc3_adjacent_masks(self.net, sparse_lower_to_upper, sparse_upper_to_lower)
        if self.sparse_masks and (self.torch_fast or self.torch_tick):
            raise ValueError("sparse PC masks are currently supported on NumPy/PC paths, not Torch fast/tick modes")
        self._apply_sparse_masks()
        self.last_loss = 0.0
        self.settle_calls = 0
        self.settle_ticks = 0
        self.settle_cap_hits = 0
        self.settle_final_delta = 0.0
        self._adam_t = 0
        self._adam_m, self._adam_v = pc_adam_buffers(hidden)
        if self.torch_fast or self.torch_tick:
            self._init_torch_fast_state()

    def _apply_sparse_masks(self) -> None:
        pc_apply_masks(self.net, self.sparse_masks)

    def _init_weights(self, init: str, seed: int, hidden: int, device: Optional[torch.device]) -> None:
        init_pc3_from_bp_or_xavier(self.net, init, seed, hidden, device)

    def _init_torch_fast_state(self) -> None:
        self.tW0, self.tb0, self.tW1, self.tb1, self.topt = make_torch_pc_state(self.net, self.device, self.lr)

    def _torch_forward(self, states: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(F.linear(states, self.tW1, self.tb1))
        return F.linear(hidden, self.tW0, self.tb0)

    def _torch_tick_query(self, states: torch.Tensor, ticks: Optional[int]=None) -> torch.Tensor:
        n_ticks = self.n_query if ticks is None else ticks
        return torch_pc_tick_query(states, self.tW0, self.tb0, self.tW1, self.tb1, self.gamma_pc, n_ticks)

    def diagnostics(self) -> dict[str, float]:
        return pc_diagnostics('pc_policy', self.settle_calls, self.settle_ticks, self.settle_cap_hits, self.settle_final_delta)

    def _policy_pcnet_nlayer(self) -> PCNetNLayer:
        net = PCNetNLayer(
            k_lut=[ACTION_SIZE, self.net.layer1.k, STATE_SIZE],
            act_lut=['relu', 'linear', 'linear'],
            wclip=self.net.layer0.wclip,
            xclip_lut=[self.net.layer0.xclip, self.net.layer1.xclip, self.net.layer2.xclip],
            eps_clip_lut=[self.net.layer0.eps_clip, self.net.layer1.eps_clip, self.net.layer2.eps_clip],
            gamma=self.gamma_pc,
            alpha=0.0,
            bias_lr_scale=self.net.layer0.bls,
            seed=0,
            rtl_init=True,
            gen_k_lut=[8, 64, 64],
            bias_init_scale=0.0,
            top_rtl_width=True,
        )
        net.layers[0].W = self.net.layer0.W.copy()
        net.layers[0].bias = self.net.layer0.bias.copy()
        net.layers[1].W = self.net.layer1.W.copy()
        net.layers[1].bias = self.net.layer1.bias.copy()
        return net

    # creates online engine object
    def _policy_online_engine(self, alpha: float=0.0) -> OnlinePCEngine:
        engine = OnlinePCEngine(
            k_lut=[ACTION_SIZE, self.net.layer1.k, STATE_SIZE],
            act_lut=['relu', 'linear', 'linear'],
            alpha=alpha,
            gamma=self.gamma_pc,
            seed=0,
            rtl_init=True,
            gen_k_lut=[8, 64, 64],
            top_rtl_width=True,
        )
        engine.net = self._policy_pcnet_nlayer()
        engine.set_rates(alpha=alpha, gamma=self.gamma_pc)
        return engine

    def _query_state_pcnet(self, state: np.ndarray) -> np.ndarray:
        net = self._policy_pcnet_nlayer()
        net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        total_ticks = self.n_query if not self.adaptive_inference else max(self.n_query, self.max_query_ticks)
        for _ in range(total_ticks):
            net.tick_parallel(np.asarray(state, dtype=np.float64), None, clamp_top=True, clamp_bottom=False)
        return np.asarray(net.x0, dtype=np.float64)

    def _query_state_online(self, state: np.ndarray) -> np.ndarray:
        engine = self._policy_online_engine(alpha=0.0)
        total_ticks = self.n_query if not self.adaptive_inference else max(self.n_query, self.max_query_ticks)
        engine.run_op(OnlinePCOp(
            name='cartpole_policy_query',
            ticks=total_ticks,
            alpha=0.0,
            gamma=self.gamma_pc,
            top=np.asarray(state, dtype=np.float64),
            clamp_top=True,
            clamp_bottom=False,
        ))
        return np.asarray(engine.read_bottom(), dtype=np.float64)

    def _copy_online_weights_to_live(self, engine: OnlinePCEngine) -> None:
        self.net.layer0.W = engine.net.layers[0].W.copy()
        self.net.layer0.bias = engine.net.layers[0].bias.copy()
        self.net.layer1.W = engine.net.layers[1].W.copy()
        self.net.layer1.bias = engine.net.layers[1].bias.copy()

    def _query_state(self, state: np.ndarray) -> np.ndarray:
        l0_x = self.net.layer0.x_state.copy()
        l1_x = self.net.layer1.x_state.copy()
        l2_x = self.net.layer2.x_state.copy()
        self.net.reset_state()
        self.net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        run_pc_ticks(self, np.asarray(state, dtype=np.float64), None, False, self.n_query, self.max_query_ticks)
        logits = self.net.x0.copy()
        self.net.layer0.x_state[:] = l0_x
        self.net.layer1.x_state[:] = l1_x
        self.net.layer2.x_state[:] = l2_x
        return np.asarray(logits, dtype=np.float64)

    def logits_np(self, states: np.ndarray) -> np.ndarray:
        if self.torch_fast or self.torch_tick:
            x = torch.as_tensor(np.asarray(states, dtype=np.float32), device=self.device)
            if x.ndim == 1:
                x = x.unsqueeze(0)
            with torch.no_grad():
                pred = self._torch_tick_query(x) if self.torch_tick else self._torch_forward(x)
                return pred.detach().cpu().numpy()
        arr = np.asarray(states, dtype=np.float64)
        if self.query_substrate == 'online':
            if arr.ndim == 1:
                return self._query_state_online(arr)[None, :]
            return np.stack([self._query_state_online(s) for s in arr], axis=0)
        if self.query_substrate == 'pcnet':
            if arr.ndim == 1:
                return self._query_state_pcnet(arr)[None, :]
            return np.stack([self._query_state_pcnet(s) for s in arr], axis=0)
        if arr.ndim == 1:
            return self._query_state(arr)[None, :]
        return np.stack([self._query_state(s) for s in arr], axis=0)

    def online_query_equivalence(self, states: np.ndarray) -> dict[str, float]:
        arr = np.asarray(states, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        pcnet = np.stack([self._query_state_pcnet(s) for s in arr], axis=0)
        online = np.stack([self._query_state_online(s) for s in arr], axis=0)
        diff = online - pcnet
        return {
            'pc_policy_online_query_max_abs': float(np.max(np.abs(diff))),
            'pc_policy_online_query_mean_abs': float(np.mean(np.abs(diff))),
        }

    def probs_np(self, states: np.ndarray) -> np.ndarray:
        logits = self.logits_np(states)
        if logits.ndim == 1:
            logits = logits[None, :]
        return np.stack([softmax_np(row) for row in logits], axis=0)

    def sample_action(self, state: np.ndarray) -> int:
        if self.torch_fast:
            x = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device).unsqueeze(0)
            probs_t = F.softmax(self._torch_forward(x), dim=1).squeeze(0)
            return sample_action_from_probs(probs_t)
        if self.torch_tick:
            x = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device).unsqueeze(0)
            probs_t = F.softmax(self._torch_tick_query(x), dim=1).squeeze(0)
            return sample_action_from_probs(probs_t)
        probs = self.probs_np(np.asarray(state, dtype=np.float64))[0]
        probs_t = torch.as_tensor(probs, dtype=torch.float32, device=self.device)
        return sample_action_from_probs(probs_t)

    def _target_logits_from_values(self, values: np.ndarray) -> np.ndarray:
        greedy = int(np.argmax(values))
        probs = np.full(ACTION_SIZE, self.smoothing / max(1, ACTION_SIZE - 1), dtype=np.float64)
        probs[greedy] = 1.0 - self.smoothing
        logits = np.log(np.clip(probs, 1e-06, 1.0))
        logits -= np.mean(logits)
        return np.clip(logits, -self.policy_clip, self.policy_clip)

    def _learn_single(self, state: np.ndarray, target_logits: np.ndarray) -> None:
        target = np.asarray(target_logits, dtype=np.float64)
        self.net.reset_state()
        self.net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        run_pc_ticks(self, np.asarray(state, dtype=np.float64), target, True, self.n_infer, self.max_infer_ticks)
        self.net.set_rates(alpha=self.lr, gamma=0.0)
        for _ in range(self.n_learn):
            self.net.tick(np.asarray(state, dtype=np.float64), target, clamp_top=True, clamp_bottom=True)
        self._apply_sparse_masks()

    def _learn_single_online(self, state: np.ndarray, target_logits: np.ndarray) -> None:
        state64 = np.asarray(state, dtype=np.float64)
        target = np.asarray(target_logits, dtype=np.float64)
        engine = self._policy_online_engine(alpha=0.0)
        engine.run_op(OnlinePCOp(
            name='cartpole_policy_infer',
            ticks=self.n_infer if not self.adaptive_inference else max(self.n_infer, self.max_infer_ticks),
            alpha=0.0,
            gamma=self.gamma_pc,
            top=state64,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
        ))
        engine.run_op(OnlinePCOp(
            name='cartpole_policy_learn',
            ticks=self.n_learn,
            alpha=self.lr,
            gamma=0.0,
            top=state64,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
        ))
        self._copy_online_weights_to_live(engine)
        self._apply_sparse_masks()

    def _policy_loss_grad(self, logits: np.ndarray, values: np.ndarray) -> tuple[float, np.ndarray]:
        probs = softmax_np(logits)
        value_log_probs = np.asarray(values, dtype=np.float64)
        value_log_probs = value_log_probs - np.max(value_log_probs)
        value_log_probs = value_log_probs - np.log(np.sum(np.exp(value_log_probs)))
        expected = float(np.dot(probs, value_log_probs))
        loss = -expected
        grad_logits = probs * (expected - value_log_probs)
        return (loss, grad_logits)

    def _pc_gradient_single(self, state: np.ndarray, values: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        state64 = np.asarray(state, dtype=np.float64)
        logits = self._query_state(state64)
        loss, grad_logits = self._policy_loss_grad(logits, values)
        target = logits - grad_logits
        self.net.reset_state()
        self.net.set_rates(alpha=0.0, gamma=self.gamma_pc)
        run_pc_ticks(self, state64, target, True, self.n_infer, self.max_infer_ticks)
        hidden_phi, _ = self.net.layer0.phi_fn(self.net.layer1.x_state)
        input_phi, _ = self.net.layer1.phi_fn(self.net.layer2.x_state)
        return (loss, {'W0': -np.outer(self.net.layer0.eps, hidden_phi), 'b0': -self.net.layer0.eps.copy(), 'W1': -np.outer(self.net.layer1.eps, input_phi), 'b1': -self.net.layer1.eps.copy()})

    def _update_histories_adam(self, histories: list[History], value_model: object) -> float:
        grads = zero_pc_grads(self.net)
        losses = []
        n = 0
        for hist in histories:
            if not hist.states:
                continue
            states = np.asarray(hist.states, dtype=np.float64)
            values_batch = value_model.predict_np(states)
            for state, values in zip(states, values_batch):
                loss, sample_grads = self._pc_gradient_single(state, values)
                losses.append(loss)
                n += 1
                for key in grads:
                    grads[key] += sample_grads[key]
        if n:
            scale = 1.0 / n
            for key in grads:
                grads[key] *= scale
            self._adam_t += 1
            pc_apply_adam(self.net, grads, self._adam_m, self._adam_v, self._adam_t, self.lr)
            self._apply_sparse_masks()
        return float(np.mean(losses)) if losses else 0.0

    def _update_histories_trace(self, histories: list[History], value_model: object) -> float:
        losses = []
        for hist in histories:
            if not hist.states:
                continue
            states = np.asarray(hist.states, dtype=np.float64)
            values_batch = value_model.predict_np(states)
            for state, values in zip(states, values_batch):
                loss, sample_grads = self._pc_gradient_single(state, values)
                losses.append(loss)
                pc_apply_trace(self.net, sample_grads, self._adam_m, self._adam_v, self.lr, self.trace_scale)
                self._apply_sparse_masks()
        return float(np.mean(losses)) if losses else 0.0

    def update_histories(self, histories: list[History], value_model: object) -> float:
        if self.torch_fast:
            return self._update_histories_torch_fast(histories, value_model)
        if self.torch_tick:
            return self._update_histories_torch_tick(histories, value_model)
        if self.optimizer == 'adam':
            self.last_loss = self._update_histories_adam(histories, value_model)
            return self.last_loss
        if self.optimizer == 'trace':
            self.last_loss = self._update_histories_trace(histories, value_model)
            return self.last_loss
        losses = []
        for hist in histories:
            for state in hist.states:
                values = value_model.predict_np(np.asarray(state, dtype=np.float64))[0]
                target_logits = self._target_logits_from_values(values)
                pred = self.logits_np(np.asarray(state, dtype=np.float64))[0]
                losses.append(float(np.mean((pred - target_logits) ** 2)))
                if self.optimizer == 'online':
                    self._learn_single_online(state, target_logits)
                else:
                    self._learn_single(state, target_logits)
        self.last_loss = float(np.mean(losses)) if losses else 0.0
        return self.last_loss

    def _update_histories_torch_fast(self, histories: list[History], value_model: object) -> float:
        losses = []
        for hist in histories:
            if not hist.states:
                continue
            states = np.asarray(hist.states, dtype=np.float32)
            states_t = torch.as_tensor(states, device=self.device)
            logits = self._torch_forward(states_t)
            p = F.softmax(logits, dim=1)
            with torch.no_grad():
                values = torch.as_tensor(value_model.predict_np(states), dtype=torch.float32, device=self.device)
            losses.append(-(p * F.log_softmax(values, dim=1)).sum(dim=1).mean())
        if not losses:
            self.last_loss = 0.0
            return 0.0
        loss = torch.stack(losses).mean()
        self.topt.zero_grad()
        loss.backward()
        self.topt.step()
        self.last_loss = float(loss.detach().cpu().item())
        return self.last_loss

    def _update_histories_torch_tick(self, histories: list[History], value_model: object) -> float:
        if self.batch_histories:
            return self._update_histories_torch_tick_batched(histories, value_model)
        losses = []
        for hist in histories:
            if not hist.states:
                continue
            states = np.asarray(hist.states, dtype=np.float32)
            states_t = torch.as_tensor(states, device=self.device)
            logits = self._torch_tick_query(states_t)
            probs = F.softmax(logits, dim=1)
            with torch.no_grad():
                values = torch.as_tensor(value_model.predict_np(states), dtype=torch.float32, device=self.device)
                value_log_probs = F.log_softmax(values, dim=1)
                expected = (probs * value_log_probs).sum(dim=1, keepdim=True)
                grad_logits = probs * (expected - value_log_probs)
                target = logits.detach() - grad_logits
            batch = states_t.shape[0]
            x1 = torch.full((batch, self.tW1.shape[0]), 0.001, dtype=states_t.dtype, device=self.device)
            x0 = torch.full((batch, self.tW0.shape[0]), 0.001, dtype=states_t.dtype, device=self.device)
            back0 = torch.zeros((batch, self.tW1.shape[0]), dtype=states_t.dtype, device=self.device)
            eps0 = torch.zeros((batch, self.tW0.shape[0]), dtype=states_t.dtype, device=self.device)
            eps1 = torch.zeros((batch, self.tW1.shape[0]), dtype=states_t.dtype, device=self.device)
            with torch.no_grad():
                for _ in range(self.n_infer):
                    mu1 = F.linear(states_t, self.tW1, self.tb1)
                    eps1 = x1 - mu1
                    x1 = x1 + self.gamma_pc * (back0 - eps1)
                    phi1 = F.relu(x1)
                    mu0 = F.linear(phi1, self.tW0, self.tb0)
                    eps0 = target - mu0
                    back0 = eps0 @ self.tW0
                    x0 = target
                hidden_phi = F.relu(x1)
                scale = self.tick_grad_scale
                grad_W0 = -scale * (eps0.T @ hidden_phi) / batch
                grad_b0 = -scale * eps0.mean(dim=0)
                hidden_eps = eps1 * (x1 > 0.0).float() if self.torch_tick_gated else eps1
                grad_W1 = -scale * (hidden_eps.T @ states_t) / batch
                grad_b1 = -scale * hidden_eps.mean(dim=0)
            apply_manual_torch_grads(self.topt, (self.tW0, self.tb0, self.tW1, self.tb1), (grad_W0, grad_b0, grad_W1, grad_b1))
            losses.append(-expected.mean())
        if not losses:
            self.last_loss = 0.0
            return 0.0
        self.last_loss = float(torch.stack(losses).mean().detach().cpu().item())
        return self.last_loss

    def _update_histories_torch_tick_batched(self, histories: list[History], value_model: object) -> float:
        states_parts = [np.asarray(hist.states, dtype=np.float32) for hist in histories if hist.states]
        if not states_parts:
            self.last_loss = 0.0
            return 0.0
        states = np.concatenate(states_parts, axis=0)
        states_t = torch.as_tensor(states, device=self.device)
        logits = self._torch_tick_query(states_t)
        probs = F.softmax(logits, dim=1)
        with torch.no_grad():
            values = torch.as_tensor(value_model.predict_np(states), dtype=torch.float32, device=self.device)
            value_log_probs = F.log_softmax(values, dim=1)
            expected = (probs * value_log_probs).sum(dim=1, keepdim=True)
            grad_logits = probs * (expected - value_log_probs)
            target = logits.detach() - grad_logits
        batch = states_t.shape[0]
        x1 = torch.full((batch, self.tW1.shape[0]), 0.001, dtype=states_t.dtype, device=self.device)
        back0 = torch.zeros((batch, self.tW1.shape[0]), dtype=states_t.dtype, device=self.device)
        eps0 = torch.zeros((batch, self.tW0.shape[0]), dtype=states_t.dtype, device=self.device)
        eps1 = torch.zeros((batch, self.tW1.shape[0]), dtype=states_t.dtype, device=self.device)
        with torch.no_grad():
            for _ in range(self.n_infer):
                mu1 = F.linear(states_t, self.tW1, self.tb1)
                eps1 = x1 - mu1
                x1 = x1 + self.gamma_pc * (back0 - eps1)
                phi1 = F.relu(x1)
                mu0 = F.linear(phi1, self.tW0, self.tb0)
                eps0 = target - mu0
                back0 = eps0 @ self.tW0
            hidden_phi = F.relu(x1)
            scale = self.tick_grad_scale
            grad_W0 = -scale * (eps0.T @ hidden_phi) / batch
            grad_b0 = -scale * eps0.mean(dim=0)
            hidden_eps = eps1 * (x1 > 0.0).float() if self.torch_tick_gated else eps1
            grad_W1 = -scale * (hidden_eps.T @ states_t) / batch
            grad_b1 = -scale * hidden_eps.mean(dim=0)
        apply_manual_torch_grads(self.topt, (self.tW0, self.tb0, self.tW1, self.tb1), (grad_W0, grad_b0, grad_W1, grad_b1))
        self.last_loss = float((-expected.mean()).detach().cpu().item())
        return self.last_loss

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


class CartPoleOnlineTrace:
    """Frozen operation stream emitted by the online CartPole loop."""

    def __init__(
        self,
        args: argparse.Namespace,
        value_model: PCValueModel,
        policy_model: PCPolicyModel,
        transition_model: PCTransitionModel | None = None,
        encoder_model: PCObservationModel | None = None,
        decoder_model: PCObservationModel | None = None,
    ):
        self.args = args
        self.value_model = value_model
        self.policy_model = policy_model
        self.transition_model = transition_model
        self.encoder_model = encoder_model
        self.decoder_model = decoder_model
        self.continuous_state = bool(args.continuous_pc_state)
        self.ops: list[dict[str, object]] = []
        self.value_initial = self._weights(value_model.net)
        self.policy_initial = self._weights(policy_model.net)
        self.transition_initial = None if transition_model is None else self._weights(transition_model.net)
        self.encoder_initial = None if encoder_model is None else self._weights(encoder_model.net)
        self.decoder_initial = None if decoder_model is None else self._weights(decoder_model.net)
        self.value_engine = value_model._value_online_engine(target=False, alpha=0.0) if self.continuous_state else None
        self.policy_engine = policy_model._policy_online_engine(alpha=0.0) if self.continuous_state else None
        self.transition_engine = transition_model._online_engine(alpha=0.0) if (self.continuous_state and transition_model is not None) else None
        self.encoder_engine = encoder_model._online_engine(alpha=0.0) if (self.continuous_state and encoder_model is not None) else None
        self.decoder_engine = decoder_model._online_engine(alpha=0.0) if (self.continuous_state and decoder_model is not None) else None
        self._last_episode_by_kernel: dict[str, int] = {}
        self.aif_terms: list[dict[str, object]] = []
        self.machine_steps: list[dict[str, object]] = []

    @staticmethod
    def _weights(net: PCNet3Layer) -> dict[str, np.ndarray]:
        return {
            'W0': net.layer0.W.copy(),
            'b0': net.layer0.bias.copy(),
            'W1': net.layer1.W.copy(),
            'b1': net.layer1.bias.copy(),
        }

    @staticmethod
    def _array_checksum(value: np.ndarray) -> str:
        arr = np.asarray(value, dtype=np.float32)
        return hashlib.sha256(arr.tobytes()).hexdigest()[:16]

    @classmethod
    def _weight_checksums(cls, weights: dict[str, np.ndarray]) -> dict[str, object]:
        pieces = {key: cls._array_checksum(value) for key, value in sorted(weights.items())}
        combined = hashlib.sha256()
        for key in sorted(weights):
            combined.update(key.encode("ascii"))
            combined.update(np.asarray(weights[key], dtype=np.float32).tobytes())
        return {**pieces, 'combined': combined.hexdigest()[:16]}

    def _current_weight_sets(self) -> dict[str, dict[str, np.ndarray]]:
        out = {
            'value': self._weights(self.value_model.net),
            'policy': self._weights(self.policy_model.net),
        }
        if self.transition_model is not None:
            out['transition'] = self._weights(self.transition_model.net)
        if self.encoder_model is not None:
            out['encoder'] = self._weights(self.encoder_model.net)
        if self.decoder_model is not None:
            out['decoder'] = self._weights(self.decoder_model.net)
        return out

    def _current_weight_checksums(self) -> dict[str, dict[str, object]]:
        return {
            kernel: self._weight_checksums(weights)
            for kernel, weights in self._current_weight_sets().items()
        }

    def _op_outputs_for_step(self, episode: int, step: int) -> dict[str, dict[str, object]]:
        grouped: dict[str, dict[str, object]] = {}
        for op in self.ops:
            if int(op['episode']) != int(episode) or int(op['step']) != int(step):
                continue
            kernel = str(op['kernel'])
            grouped.setdefault(kernel, {})[str(op['name'])] = {
                'op_index': int(op['op_index']),
                'output': op['output'],
            }
        return grouped

    def _reset_markers_for_step(self, episode: int, step: int) -> dict[str, bool]:
        kernels = ['encoder', 'decoder', 'transition', 'value', 'policy']
        markers = {kernel: False for kernel in kernels}
        for op in self.ops:
            if int(op['episode']) == int(episode) and int(op['step']) == int(step):
                markers[str(op['kernel'])] = markers.get(str(op['kernel']), False) or bool(op['reset_state'])
        return markers

    def _op_reset_state(self, kernel: str, episode: int) -> bool:
        if not self.continuous_state:
            return True
        previous = self._last_episode_by_kernel.get(kernel)
        self._last_episode_by_kernel[kernel] = int(episode)
        return previous is not None and previous != int(episode)

    def _record(
        self,
        *,
        kernel: str,
        name: str,
        ticks: int,
        alpha: float,
        gamma: float,
        top: np.ndarray,
        bottom: np.ndarray | None,
        clamp_bottom: bool,
        reset_state: bool,
        output: np.ndarray,
        episode: int,
        step: int,
    ) -> None:
        self.ops.append({
            'op_index': len(self.ops),
            'episode': episode,
            'step': step,
            'kernel': kernel,
            'name': name,
            'ticks': int(ticks),
            'alpha': float(alpha),
            'gamma': float(gamma),
            'top': as_float_list(top),
            'bottom': None if bottom is None else as_float_list(bottom),
            'clamp_top': True,
            'clamp_bottom': bool(clamp_bottom),
            'reset_state': bool(reset_state),
            'output': as_float_list(output),
        })

    def record_aif_terms(self, terms: AIFStepTerms, *, episode: int, step: int, action: int, done: bool = False) -> None:
        row: dict[str, object] = {
            'episode': int(episode),
            'step': int(step),
            'action': int(action),
            'done': bool(done),
        }
        row.update(terms.as_dict())
        self.aif_terms.append(row)

    def record_machine_step(
        self,
        *,
        episode: int,
        step: int,
        observation: np.ndarray,
        next_observation: np.ndarray,
        reward: float,
        action: int,
        done: bool,
        terms: AIFStepTerms,
    ) -> None:
        self.machine_steps.append({
            'episode': int(episode),
            'step': int(step),
            'reset_before_step': bool(step == 1 and episode > 1),
            'observation': as_float_list(observation),
            'next_observation': as_float_list(next_observation),
            'reward': float(reward),
            'action': int(action),
            'done': bool(done),
            'scalar_terms': terms.as_dict(),
            'kernel_outputs': self._op_outputs_for_step(episode, step),
            'reset_markers': self._reset_markers_for_step(episode, step),
            'learned_weight_checksums': self._current_weight_checksums(),
        })

    def value_query(self, state: np.ndarray, *, name: str, episode: int, step: int) -> np.ndarray:
        state64 = np.asarray(state, dtype=np.float64)
        ticks = self.value_model.n_query if not self.value_model.adaptive_inference else max(self.value_model.n_query, self.value_model.max_query_ticks)
        engine = self.value_engine if self.value_engine is not None else self.value_model._value_online_engine(target=False, alpha=0.0)
        reset_state = self._op_reset_state('value', episode)
        engine.run_op(OnlinePCOp(
            name=name,
            ticks=ticks,
            alpha=0.0,
            gamma=self.value_model.gamma_pc,
            top=state64,
            clamp_top=True,
            clamp_bottom=False,
            reset_state=reset_state,
        ))
        output = np.asarray(engine.read_bottom() * self.value_model.value_scale, dtype=np.float64)
        self._record(
            kernel='value',
            name=name,
            ticks=ticks,
            alpha=0.0,
            gamma=self.value_model.gamma_pc,
            top=state64,
            bottom=None,
            clamp_bottom=False,
            reset_state=reset_state,
            output=output,
            episode=episode,
            step=step,
        )
        return output

    def value_learn(self, state: np.ndarray, target_values: np.ndarray, *, episode: int, step: int) -> None:
        state64 = np.asarray(state, dtype=np.float64)
        target_raw = np.asarray(target_values, dtype=np.float64)
        target_norm = target_raw / self.value_model.value_scale
        infer_ticks = self.value_model.n_infer if not self.value_model.adaptive_inference else max(self.value_model.n_infer, self.value_model.max_infer_ticks)
        engine = self.value_engine if self.value_engine is not None else self.value_model._value_online_engine(target=False, alpha=0.0)
        reset_state = self._op_reset_state('value', episode)
        engine.run_op(OnlinePCOp(
            name='cartpole_value_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=self.value_model.gamma_pc,
            top=state64,
            bottom=target_norm,
            clamp_top=True,
            clamp_bottom=True,
            reset_state=reset_state,
        ))
        self._record(
            kernel='value',
            name='cartpole_value_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=self.value_model.gamma_pc,
            top=state64,
            bottom=target_norm,
            clamp_bottom=True,
            reset_state=reset_state,
            output=np.asarray(engine.read_bottom() * self.value_model.value_scale, dtype=np.float64),
            episode=episode,
            step=step,
        )
        engine.run_op(OnlinePCOp(
            name='cartpole_value_learn',
            ticks=self.value_model.n_learn,
            alpha=self.value_model.lr,
            gamma=0.0,
            top=state64,
            bottom=target_norm,
            clamp_top=True,
            clamp_bottom=True,
            reset_state=False,
        ))
        self._record(
            kernel='value',
            name='cartpole_value_learn',
            ticks=self.value_model.n_learn,
            alpha=self.value_model.lr,
            gamma=0.0,
            top=state64,
            bottom=target_norm,
            clamp_bottom=True,
            reset_state=False,
            output=np.asarray(engine.read_bottom() * self.value_model.value_scale, dtype=np.float64),
            episode=episode,
            step=step,
        )
        self.value_model._copy_online_weights_to_live(engine)

    def policy_query(self, state: np.ndarray, *, name: str, episode: int, step: int) -> np.ndarray:
        state64 = np.asarray(state, dtype=np.float64)
        ticks = self.policy_model.n_query if not self.policy_model.adaptive_inference else max(self.policy_model.n_query, self.policy_model.max_query_ticks)
        engine = self.policy_engine if self.policy_engine is not None else self.policy_model._policy_online_engine(alpha=0.0)
        reset_state = self._op_reset_state('policy', episode)
        engine.run_op(OnlinePCOp(
            name=name,
            ticks=ticks,
            alpha=0.0,
            gamma=self.policy_model.gamma_pc,
            top=state64,
            clamp_top=True,
            clamp_bottom=False,
            reset_state=reset_state,
        ))
        output = np.asarray(engine.read_bottom(), dtype=np.float64)
        self._record(
            kernel='policy',
            name=name,
            ticks=ticks,
            alpha=0.0,
            gamma=self.policy_model.gamma_pc,
            top=state64,
            bottom=None,
            clamp_bottom=False,
            reset_state=reset_state,
            output=output,
            episode=episode,
            step=step,
        )
        return output

    def policy_learn(self, state: np.ndarray, target_logits: np.ndarray, *, episode: int, step: int) -> None:
        state64 = np.asarray(state, dtype=np.float64)
        target = np.asarray(target_logits, dtype=np.float64)
        infer_ticks = self.policy_model.n_infer if not self.policy_model.adaptive_inference else max(self.policy_model.n_infer, self.policy_model.max_infer_ticks)
        engine = self.policy_engine if self.policy_engine is not None else self.policy_model._policy_online_engine(alpha=0.0)
        reset_state = self._op_reset_state('policy', episode)
        engine.run_op(OnlinePCOp(
            name='cartpole_policy_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=self.policy_model.gamma_pc,
            top=state64,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
            reset_state=reset_state,
        ))
        self._record(
            kernel='policy',
            name='cartpole_policy_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=self.policy_model.gamma_pc,
            top=state64,
            bottom=target,
            clamp_bottom=True,
            reset_state=reset_state,
            output=np.asarray(engine.read_bottom(), dtype=np.float64),
            episode=episode,
            step=step,
        )
        engine.run_op(OnlinePCOp(
            name='cartpole_policy_learn',
            ticks=self.policy_model.n_learn,
            alpha=self.policy_model.lr,
            gamma=0.0,
            top=state64,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
            reset_state=False,
        ))
        self._record(
            kernel='policy',
            name='cartpole_policy_learn',
            ticks=self.policy_model.n_learn,
            alpha=self.policy_model.lr,
            gamma=0.0,
            top=state64,
            bottom=target,
            clamp_bottom=True,
            reset_state=False,
            output=np.asarray(engine.read_bottom(), dtype=np.float64),
            episode=episode,
            step=step,
        )
        self.policy_model._copy_online_weights_to_live(engine)

    def transition_query(self, state: np.ndarray, action: int, *, name: str, episode: int, step: int) -> np.ndarray:
        if self.transition_model is None:
            raise RuntimeError("transition_query requires a PCTransitionModel")
        top = self.transition_model._features_np(state, action)
        ticks = self.transition_model.n_query if not self.transition_model.adaptive_inference else max(self.transition_model.n_query, self.transition_model.max_query_ticks)
        engine = self.transition_engine if self.transition_engine is not None else self.transition_model._online_engine(alpha=0.0)
        reset_state = self._op_reset_state('transition', episode)
        engine.run_op(OnlinePCOp(
            name=name,
            ticks=ticks,
            alpha=0.0,
            gamma=self.transition_model.gamma_pc,
            top=top,
            clamp_top=True,
            clamp_bottom=False,
            reset_state=reset_state,
        ))
        output = np.asarray(engine.read_bottom(), dtype=np.float64)
        self._record(
            kernel='transition',
            name=name,
            ticks=ticks,
            alpha=0.0,
            gamma=self.transition_model.gamma_pc,
            top=top,
            bottom=None,
            clamp_bottom=False,
            reset_state=reset_state,
            output=output,
            episode=episode,
            step=step,
        )
        return output

    def transition_learn(self, state: np.ndarray, action: int, next_state: np.ndarray, *, episode: int, step: int) -> None:
        if self.transition_model is None:
            raise RuntimeError("transition_learn requires a PCTransitionModel")
        top = self.transition_model._features_np(state, action)
        target = np.asarray(next_state, dtype=np.float64)
        infer_ticks = self.transition_model.n_infer if not self.transition_model.adaptive_inference else max(self.transition_model.n_infer, self.transition_model.max_infer_ticks)
        engine = self.transition_engine if self.transition_engine is not None else self.transition_model._online_engine(alpha=0.0)
        reset_state = self._op_reset_state('transition', episode)
        engine.run_op(OnlinePCOp(
            name='cartpole_transition_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=self.transition_model.gamma_pc,
            top=top,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
            reset_state=reset_state,
        ))
        self._record(
            kernel='transition',
            name='cartpole_transition_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=self.transition_model.gamma_pc,
            top=top,
            bottom=target,
            clamp_bottom=True,
            reset_state=reset_state,
            output=np.asarray(engine.read_bottom(), dtype=np.float64),
            episode=episode,
            step=step,
        )
        engine.run_op(OnlinePCOp(
            name='cartpole_transition_learn',
            ticks=self.transition_model.n_learn,
            alpha=self.transition_model.lr,
            gamma=0.0,
            top=top,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
            reset_state=False,
        ))
        self._record(
            kernel='transition',
            name='cartpole_transition_learn',
            ticks=self.transition_model.n_learn,
            alpha=self.transition_model.lr,
            gamma=0.0,
            top=top,
            bottom=target,
            clamp_bottom=True,
            reset_state=False,
            output=np.asarray(engine.read_bottom(), dtype=np.float64),
            episode=episode,
            step=step,
        )
        self.transition_model._copy_online_weights_to_live(engine)

    def observation_query(self, model: PCObservationModel, top: np.ndarray, *, kernel: str, name: str, episode: int, step: int) -> np.ndarray:
        engine_attr = f'{kernel}_engine'
        top64 = np.asarray(top, dtype=np.float64)
        ticks = model.n_query if not model.adaptive_inference else max(model.n_query, model.max_query_ticks)
        engine = getattr(self, engine_attr)
        if engine is None:
            engine = model._online_engine(alpha=0.0)
        reset_state = self._op_reset_state(kernel, episode)
        engine.run_op(OnlinePCOp(
            name=name,
            ticks=ticks,
            alpha=0.0,
            gamma=model.gamma_pc,
            top=top64,
            clamp_top=True,
            clamp_bottom=False,
            reset_state=reset_state,
        ))
        output = np.asarray(engine.read_bottom(), dtype=np.float64)
        self._record(
            kernel=kernel,
            name=name,
            ticks=ticks,
            alpha=0.0,
            gamma=model.gamma_pc,
            top=top64,
            bottom=None,
            clamp_bottom=False,
            reset_state=reset_state,
            output=output,
            episode=episode,
            step=step,
        )
        return output

    def observation_learn(self, model: PCObservationModel, top: np.ndarray, bottom: np.ndarray, *, kernel: str, episode: int, step: int) -> None:
        engine_attr = f'{kernel}_engine'
        top64 = np.asarray(top, dtype=np.float64)
        target = np.asarray(bottom, dtype=np.float64)
        infer_ticks = model.n_infer if not model.adaptive_inference else max(model.n_infer, model.max_infer_ticks)
        engine = getattr(self, engine_attr)
        if engine is None:
            engine = model._online_engine(alpha=0.0)
        reset_state = self._op_reset_state(kernel, episode)
        engine.run_op(OnlinePCOp(
            name=f'cartpole_{kernel}_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=model.gamma_pc,
            top=top64,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
            reset_state=reset_state,
        ))
        self._record(
            kernel=kernel,
            name=f'cartpole_{kernel}_infer',
            ticks=infer_ticks,
            alpha=0.0,
            gamma=model.gamma_pc,
            top=top64,
            bottom=target,
            clamp_bottom=True,
            reset_state=reset_state,
            output=np.asarray(engine.read_bottom(), dtype=np.float64),
            episode=episode,
            step=step,
        )
        engine.run_op(OnlinePCOp(
            name=f'cartpole_{kernel}_learn',
            ticks=model.n_learn,
            alpha=model.lr,
            gamma=0.0,
            top=top64,
            bottom=target,
            clamp_top=True,
            clamp_bottom=True,
            reset_state=False,
        ))
        self._record(
            kernel=kernel,
            name=f'cartpole_{kernel}_learn',
            ticks=model.n_learn,
            alpha=model.lr,
            gamma=0.0,
            top=top64,
            bottom=target,
            clamp_bottom=True,
            reset_state=False,
            output=np.asarray(engine.read_bottom(), dtype=np.float64),
            episode=episode,
            step=step,
        )
        model._copy_online_weights_to_live(engine)

    def save(self, artifact_path: str, csv_path: str | None = None) -> None:
        initial_weight_checksums = {
            'value': self._weight_checksums(self.value_initial),
            'policy': self._weight_checksums(self.policy_initial),
        }
        if self.transition_initial is not None:
            initial_weight_checksums['transition'] = self._weight_checksums(self.transition_initial)
        if self.encoder_initial is not None:
            initial_weight_checksums['encoder'] = self._weight_checksums(self.encoder_initial)
        if self.decoder_initial is not None:
            initial_weight_checksums['decoder'] = self._weight_checksums(self.decoder_initial)
        machine_trace = {
            'format': 'cartpole_machine_trace_v1',
            'state_size': STATE_SIZE,
            'action_size': ACTION_SIZE,
            'hidden': int(self.args.hidden),
            'discount': float(self.args.discount),
            'aif_target_mode': str(self.args.aif_target_mode),
            'aif_epistemic_scale': float(self.args.aif_epistemic_scale),
            'aif_ambiguity_scale': float(self.args.aif_ambiguity_scale),
            'continuous_state': self.continuous_state,
            'initial_weight_checksums': initial_weight_checksums,
            'final_weight_checksums': self._current_weight_checksums(),
            'steps': self.machine_steps,
        }
        meta = {
            'format': 'cartpole_online_ops_v1',
            'state_size': STATE_SIZE,
            'action_size': ACTION_SIZE,
            'hidden': int(self.args.hidden),
            'discount': float(self.args.discount),
            'aif_target_mode': str(self.args.aif_target_mode),
            'aif_epistemic_scale': float(self.args.aif_epistemic_scale),
            'aif_ambiguity_scale': float(self.args.aif_ambiguity_scale),
            'value_scale': float(self.value_model.value_scale),
            'continuous_state': self.continuous_state,
            'has_transition': self.transition_model is not None,
            'has_encoder': self.encoder_model is not None,
            'has_decoder': self.decoder_model is not None,
            'ops': self.ops,
            'aif_terms': self.aif_terms,
            'machine_trace': machine_trace,
        }
        os.makedirs(os.path.dirname(artifact_path) or '.', exist_ok=True)
        payload = {
            'meta_json': np.asarray(json.dumps(meta, indent=2)),
            'value_W0': self.value_initial['W0'],
            'value_b0': self.value_initial['b0'],
            'value_W1': self.value_initial['W1'],
            'value_b1': self.value_initial['b1'],
            'policy_W0': self.policy_initial['W0'],
            'policy_b0': self.policy_initial['b0'],
            'policy_W1': self.policy_initial['W1'],
            'policy_b1': self.policy_initial['b1'],
        }
        if self.transition_initial is not None:
            payload.update({
                'transition_W0': self.transition_initial['W0'],
                'transition_b0': self.transition_initial['b0'],
                'transition_W1': self.transition_initial['W1'],
                'transition_b1': self.transition_initial['b1'],
            })
        if self.encoder_initial is not None:
            payload.update({
                'encoder_W0': self.encoder_initial['W0'],
                'encoder_b0': self.encoder_initial['b0'],
                'encoder_W1': self.encoder_initial['W1'],
                'encoder_b1': self.encoder_initial['b1'],
            })
        if self.decoder_initial is not None:
            payload.update({
                'decoder_W0': self.decoder_initial['W0'],
                'decoder_b0': self.decoder_initial['b0'],
                'decoder_W1': self.decoder_initial['W1'],
                'decoder_b1': self.decoder_initial['b1'],
            })
        np.savez(artifact_path, **payload)
        if csv_path:
            os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
            with open(csv_path, 'w', newline='') as f:
                fields = ['op_index', 'episode', 'step', 'kernel', 'name', 'ticks', 'alpha', 'gamma', 'clamp_top', 'clamp_bottom', 'reset_state', 'top', 'bottom', 'output']
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for op in self.ops:
                    row = dict(op)
                    row['top'] = json.dumps(row['top'])
                    row['bottom'] = json.dumps(row['bottom'])
                    row['output'] = json.dumps(row['output'])
                    writer.writerow(row)
        artifact = os.path.abspath(artifact_path)
        trace_base = os.path.join(os.path.dirname(artifact), 'full_aif_machine_trace')
        with open(trace_base + '.json', 'w') as f:
            json.dump(machine_trace, f, indent=2)
        with open(trace_base + '.csv', 'w', newline='') as f:
            fields = [
                'episode', 'step', 'reset_before_step', 'done', 'action', 'reward',
                'efe_target', 'transition_error', 'decoder_recon_error',
                'encoder_checksum', 'decoder_checksum', 'transition_checksum',
                'value_checksum', 'policy_checksum',
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in self.machine_steps:
                terms = row['scalar_terms']
                checksums = row['learned_weight_checksums']
                writer.writerow({
                    'episode': row['episode'],
                    'step': row['step'],
                    'reset_before_step': int(bool(row['reset_before_step'])),
                    'done': int(bool(row['done'])),
                    'action': row['action'],
                    'reward': row['reward'],
                    'efe_target': terms['efe_target'],
                    'transition_error': terms['transition_error'],
                    'decoder_recon_error': terms['decoder_recon_error'],
                    'encoder_checksum': checksums.get('encoder', {}).get('combined', ''),
                    'decoder_checksum': checksums.get('decoder', {}).get('combined', ''),
                    'transition_checksum': checksums.get('transition', {}).get('combined', ''),
                    'value_checksum': checksums.get('value', {}).get('combined', ''),
                    'policy_checksum': checksums.get('policy', {}).get('combined', ''),
                })

def main(args: argparse.Namespace) -> tuple[list[int], list[float], list[float]]:
    set_seed(args.seed)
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
        writer.writerow(['episode', 'reward', 'avg_reward_ema', 'policy_loss', 'value_loss', 'value_backend', 'policy_backend', 'pc_value_substrate', 'pc_policy_substrate', 'pc_value_settle_avg_ticks', 'pc_value_settle_cap_rate', 'pc_value_settle_avg_delta', 'pc_policy_settle_avg_ticks', 'pc_policy_settle_cap_rate', 'pc_policy_settle_avg_delta', 'pc_value_query_mse', 'pc_value_query_max_abs', 'pc_value_query_direct_abs_mean', 'pc_value_query_tick_abs_mean', 'pc_value_target_query_mse', 'pc_value_target_query_max_abs', 'pc_value_weight_norm', 'pc_value_target_weight_gap'])
        for episode in range(1, args.episodes + 1):
            obs, _ = env.reset()
            state = np.asarray(obs, dtype=np.float32)
            history = History(STATE_SIZE, ACTION_SIZE, args.discount)
            episode_reward = 0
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
            vloss = float(np.mean(replay_losses)) if replay_losses else 0.0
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
            writer.writerow([episode, episode_reward, avgreward, plosses[-1], vlosses[-1], args.value_backend, args.policy_backend, args.pc_value_substrate, args.pc_policy_substrate, diag.get('pc_value_settle_avg_ticks', ''), diag.get('pc_value_settle_cap_rate', ''), diag.get('pc_value_settle_avg_delta', ''), diag.get('pc_policy_settle_avg_ticks', ''), diag.get('pc_policy_settle_cap_rate', ''), diag.get('pc_policy_settle_avg_delta', ''), diag.get('pc_value_query_mse', ''), diag.get('pc_value_query_max_abs', ''), diag.get('pc_value_query_direct_abs_mean', ''), diag.get('pc_value_query_tick_abs_mean', ''), diag.get('pc_value_target_query_mse', ''), diag.get('pc_value_target_query_max_abs', ''), diag.get('pc_value_weight_norm', ''), diag.get('pc_value_target_weight_gap', '')])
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
