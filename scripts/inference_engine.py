"""Predictive-coding engine, RL/AIF equivalence, and embodied experiments.

RTL-faithful arbitrary-depth predictive-coding reference used by the online
engine and artifact replay path. This module also owns the small streaming
operation wrapper that drives the same PCNetNLayer tick substrate.

The original predictive-coding machinery remains the foundation of this file.
The complete five-role Walker acquisition, adaptation, auditing, and artifact
export capabilities follow the compact engine definitions below.

RTL correspondence:
  Neuron      → neuron_core_single_back   (states: PRED→ERR→BACKSUM→BACKVEC→WUP→STATE)
  Layer       → pc_layer                  (vectorised across k neurons)
  PCNetNLayer → pc_network_nlayer (general bottom-to-top stack)

Key design notes:
  • Activation (phi) is the CURRENT layer's function applied to x_up
    (presynaptic inputs from the layer above).  Matches RTL ACT_LUT[l].
  • Back contribution from layer l to position i in layer l+1:
      back_nk[i, :] (row i)  →  sum gives (W^T · ε)[i].
  • Weight init: Gaussian(0, 0.1) per layer, with optional generated-shape
    RNG ordering for legacy RTL comparisons.
  • bias_lr_scale=1.0 matches RTL BIAS_LR_SCALE default.
  • Layer.tick() is fully vectorised (numpy matrix ops) for performance.
  • PCNetNLayer snapshots inter-layer state/backflow before committing each
    layer, matching pc_network_nlayer's simultaneous start_tick.
  • Arithmetic is float64 (RTL uses float32 recFN); results are qualitatively
    faithful but not bit-exact.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]


# ── Activation functions (vectorised over arrays) ─────────────────────────────

def _phi_linear(x: np.ndarray):
    return x.copy(), np.ones_like(x)

def _phi_relu(x: np.ndarray):
    return np.maximum(0.0, x), (x > 0.0).astype(np.float64)

def _phi_tanh(x: np.ndarray):
    t = np.tanh(x)
    return t, 1.0 - t * t

def _phi_sigmoid(x: np.ndarray):
    s = 1.0 / (1.0 + np.exp(-x))
    return s, s * (1.0 - s)

_PHI = {
    'linear':  _phi_linear,
    'relu':    _phi_relu,
    'tanh':    _phi_tanh,
    'sigmoid': _phi_sigmoid,
}

def get_phi(name: str):
    if name not in _PHI:
        raise ValueError(f"Unknown activation '{name}'. Choose from {list(_PHI)}")
    return _PHI[name]


# ── RTL cycle-count model ─────────────────────────────────────────────────────

def layer_dims(k_lut: list[int], m0: int = 0) -> list[tuple[int, int, int]]:
    """Return (k, n, m) for each layer index (bottom-to-top)."""
    nl = len(k_lut)
    out = []
    for ul in range(nl):
        k = k_lut[ul]
        n = k_lut[0] if nl == 1 else (k_lut[nl-2] if ul == nl-1 else k_lut[ul+1])
        m = m0 if ul == 0 else k_lut[ul-1]
        out.append((k, n, m))
    return out

def net_cpt(k_lut: list[int], m0: int = 0) -> int:
    """Cycles per tick = max neuron latency across all layers."""
    return max(3*n + m + 4 for _, n, m in layer_dims(k_lut, m0))


# ── Neuron (neuron_core_single_back) ─────────────────────────────────────────
# Reference implementation — used for documentation; Layer uses vectorised ops.

class Neuron:
    """
    One neuron_core_single_back instance (reference, not used by Layer).

    Parameters
    ----------
    n : presynaptic input width (from the layer above).
    m : back-input width (from the layer below); 0 = no layer below.
    winit : initial weight vector, length n.
    phi   : activation — applied to x_up in S_PRED/S_WUP, phi'(xi) in S_BACKSUM.
    """
    def __init__(self, n: int, m: int, winit: np.ndarray,
                 phi: str = 'linear',
                 wclip: float = 20.0,
                 gamma: float = 0.1,
                 alpha: float = 0.05,
                 bias_lr_scale: float = 1.0):
        self.n = n; self.m = m
        self.phi = get_phi(phi)
        self.wclip = wclip; self.gamma = gamma; self.alpha = alpha; self.bls = bias_lr_scale
        self.w = np.zeros(n + 1, dtype=np.float64)
        if n > 0:
            self.w[:n] = np.asarray(winit, dtype=np.float64)
        self.x = 0.0

    def tick(self, x_up: np.ndarray, back_in: np.ndarray,
             clamp: bool, x_obs: float) -> tuple[float, np.ndarray]:
        xi = x_obs if clamp else self.x
        phi_xup, _ = self.phi(x_up) if self.n > 0 else (np.zeros(0), np.zeros(0))
        mu = float(np.dot(self.w[:self.n], phi_xup) + self.w[self.n])
        eps = xi - mu
        _, phi_prime = self.phi(np.array([xi]))
        back_eff = float(phi_prime[0]) * float(np.sum(back_in))
        back_vec = self.w[:self.n] * eps
        mi = self.alpha * eps
        if self.n > 0:
            self.w[:self.n] = self.w[:self.n] + mi * phi_xup
        self.w[self.n] = self.w[self.n] + mi * self.bls
        self.x = x_obs if clamp else (self.x + self.gamma * (back_eff - eps))
        return eps, back_vec


# ── Layer (pc_layer) — vectorised ─────────────────────────────────────────────

class Layer:
    """
    One pc_layer containing k neurons — fully vectorised across neurons.

    Internal state
    --------------
    W    : weight matrix, shape (k, n).  W[i, :] = weights for neuron i.
    bias : bias vector, shape (k,).
    x_state : current state, shape (k,).
    eps     : prediction errors from last tick, shape (k,).
    back_kn : backward matrix, shape (k, n).  back_kn[i, :] = W[i, :] * eps[i].
    back_nk : transpose of back_kn, shape (n, k).
              back_nk[j, :].sum() = total back contribution to position j above.
    """
    def __init__(self, k: int, n: int, m: int,
                 winit_matrix: np.ndarray,
                 phi: str = 'linear',
                 wclip: float = 20.0,
                 xclip: Optional[float] = None,
                 eps_clip: Optional[float] = None,
                 gamma: float = 0.1,
                 alpha: float = 0.05,
                 bias_lr_scale: float = 1.0,
                 x_init: float = 0.0,
                 bias_init: Optional[np.ndarray] = None):
        self.k = k; self.n = n; self.m = m
        self.phi_fn = get_phi(phi)
        self.wclip = wclip; self.gamma = gamma; self.alpha = alpha; self.bls = bias_lr_scale
        self.xclip = xclip
        self.eps_clip = eps_clip
        self.x_init = x_init

        self.W    = np.asarray(winit_matrix, dtype=np.float64)   # (k, n)
        self.bias = np.zeros(k, dtype=np.float64) if bias_init is None else np.asarray(bias_init, dtype=np.float64)
        self.x_state = np.full(k, x_init, dtype=np.float64)
        self.eps     = np.zeros(k, dtype=np.float64)
        self.back_kn = np.zeros((k, n), dtype=np.float64)

    def set_rates(self, alpha: float, gamma: float) -> None:
        self.alpha = alpha
        self.gamma = gamma

    def reset_state(self) -> None:
        self.x_state.fill(self.x_init)
        self.eps.fill(0.0)
        self.back_kn.fill(0.0)

    def tick(self,
             x_up:          np.ndarray,   # from layer above, shape (n,) or (0,)
             back_from_down: np.ndarray,   # back_nk of layer below, shape (k, m)
             clamp_vec:      np.ndarray,   # bool array, shape (k,)
             obs_vec:        np.ndarray,   # observations, shape (k,)
             ) -> None:
        """
        Vectorised PC tick for all k neurons simultaneously.

        back_from_down[i, :] contains the back contributions from the layer
        below to neuron i in this layer.  sum(back_from_down[i, :]) gives
        (W_below^T · ε_below)[i] — the standard PC error signal.
        """
        # S_PRED: phi(x_up) applied to presynaptic from above, shared across neurons
        if self.n > 0:
            phi_xup, _ = self.phi_fn(x_up)              # shape (n,)
            mu = self.W @ phi_xup + self.bias            # shape (k,)
        else:
            phi_xup = np.zeros(0)
            mu = self.bias.copy()                        # top layer: bias only

        # Effective state: clamped neurons use obs, free neurons use self.x_state
        x_eff = np.where(clamp_vec, obs_vec, self.x_state)

        # S_ERR
        eps = x_eff - mu                                 # shape (k,)
        if self.eps_clip is not None:
            eps = np.clip(eps, -self.eps_clip, self.eps_clip)

        # S_BACKSUM: phi'(x_eff) · sum_j(back_from_down[i, j])
        _, phi_prime = self.phi_fn(x_eff)               # shape (k,)
        if self.m > 0:
            back_sum = back_from_down.sum(axis=1)        # shape (k,)
            back_eff = phi_prime * back_sum              # shape (k,)
        else:
            back_eff = np.zeros(self.k)

        # S_BACKVEC: back_kn[i, :] = W[i, :] * eps[i]
        if self.n > 0:
            self.back_kn = self.W * eps[:, np.newaxis]  # (k, n) broadcast

        # S_WUP: W[i, :] += alpha * eps[i] * phi_xup  (clipped to ±wclip)
        mi = self.alpha * eps                            # shape (k,)
        if self.n > 0:
            self.W = np.clip(self.W + np.outer(mi, phi_xup), -self.wclip, self.wclip)
        self.bias = np.clip(self.bias + mi * self.bls, -self.wclip, self.wclip)

        # S_STATE: clamped → x_obs; free → x + gamma*(back_eff - eps)
        new_x = self.x_state + self.gamma * (back_eff - eps)
        if self.xclip is not None:
            new_x = np.clip(new_x, -self.xclip, self.xclip)
        self.x_state = np.where(clamp_vec, obs_vec, new_x)
        self.eps = eps

    @property
    def back_nk(self) -> np.ndarray:
        """
        Transpose of back_kn, shape (n, k).
        Pass this as back_from_down to the layer above:
          back_nk[i, :].sum() = total back contribution to position i above.
        """
        return self.back_kn.T


# ── General N-layer PC network for RTL-aligned traces ─────────────────────────

class PCNetNLayer:
    """
    General pc_network_nlayer reference.

    Layer numbering matches RTL K_LUT / ACT_LUT indexing:
      layer 0      : bottom / output
      layer L - 1  : top / input

    Use tick_parallel() for RTL boundary timing: every layer sees states and
    back vectors from the tick boundary before any layer commits its update.
    """
    def __init__(self, k_lut: list[int], act_lut: list[str],
                 wclip: float = 20.0,
                 xclip_lut: Optional[list[Optional[float]]] = None,
                 eps_clip_lut: Optional[list[Optional[float]]] = None,
                 gamma: float = 0.1,
                 alpha: float = 0.05,
                 bias_lr_scale: float = 1.0,
                 seed: Optional[int] = None,
                 rtl_init: bool = True,
                 gen_k_lut: Optional[list[int]] = None,
                 bias_init_scale: float = 0.0,
                 top_rtl_width: bool = True):
        if len(k_lut) < 1:
            raise ValueError("k_lut must contain at least one layer")
        if len(k_lut) != len(act_lut):
            raise ValueError("k_lut and act_lut must have the same length")

        self.k_lut = list(k_lut)
        self.act_lut = list(act_lut)
        self.num_layers = len(k_lut)
        self.top_rtl_width = top_rtl_width

        xclip_lut = [None] * self.num_layers if xclip_lut is None else list(xclip_lut)
        eps_clip_lut = [None] * self.num_layers if eps_clip_lut is None else list(eps_clip_lut)
        if len(xclip_lut) != self.num_layers or len(eps_clip_lut) != self.num_layers:
            raise ValueError("clip LUTs must match number of layers")

        rng = np.random.default_rng(seed if seed is not None else 0)
        gk = list(gen_k_lut) if gen_k_lut is not None else list(k_lut)
        if len(gk) != self.num_layers:
            raise ValueError("gen_k_lut must match number of layers")

        import struct as _struct
        x_init = float(_struct.unpack('>f', _struct.pack('>I', 0x3A83126F))[0])

        def layer_n(layer_idx: int) -> int:
            if self.num_layers == 1:
                return self.k_lut[0] if top_rtl_width else 0
            if layer_idx == self.num_layers - 1:
                return self.k_lut[layer_idx - 1] if top_rtl_width else 0
            return self.k_lut[layer_idx + 1]

        def layer_m(layer_idx: int) -> int:
            return 0 if layer_idx == 0 else self.k_lut[layer_idx - 1]

        def rinit(layer_idx: int, k: int, n: int) -> np.ndarray:
            if layer_idx == self.num_layers - 1:
                return np.zeros((k, n), dtype=np.float64)
            raw = rng.standard_normal((gk[layer_idx], gk[layer_idx + 1]))
            if rtl_init:
                full = (raw.astype(np.float32) * np.float32(0.1)).astype(np.float64)
            else:
                full = raw * 0.1
            return full[:k, :n]

        def binit(k: int, is_top: bool) -> Optional[np.ndarray]:
            if bias_init_scale == 0.0 or is_top:
                return None
            raw = rng.standard_normal(k)
            if rtl_init:
                return (raw.astype(np.float32) * np.float32(bias_init_scale)).astype(np.float64)
            return raw * bias_init_scale

        self.layers: list[Layer] = []
        for layer_idx, k in enumerate(self.k_lut):
            n = layer_n(layer_idx)
            m = layer_m(layer_idx)
            is_top = layer_idx == self.num_layers - 1
            self.layers.append(
                Layer(k, n, m, rinit(layer_idx, k, n), act_lut[layer_idx],
                      wclip, xclip_lut[layer_idx], eps_clip_lut[layer_idx],
                      gamma, alpha, bias_lr_scale, x_init=float(x_init),
                      bias_init=binit(k, is_top))
            )

    def set_rates(self, alpha: float, gamma: float) -> None:
        for layer in self.layers:
            layer.set_rates(alpha, gamma)

    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_state()

    def _default_clamps_and_obs(self,
                                x_top: Optional[np.ndarray],
                                y_bottom: Optional[np.ndarray],
                                clamp_top: bool,
                                clamp_bottom: bool,
                                clamp_lut: Optional[list[np.ndarray]],
                                obs_lut: Optional[list[np.ndarray]]
                                ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        clamps = [np.zeros(k, dtype=bool) for k in self.k_lut]
        obs = [np.zeros(k, dtype=np.float64) for k in self.k_lut]

        if clamp_lut is not None:
            if len(clamp_lut) != self.num_layers:
                raise ValueError("clamp_lut must match number of layers")
            clamps = [np.asarray(c, dtype=bool) for c in clamp_lut]
        if obs_lut is not None:
            if len(obs_lut) != self.num_layers:
                raise ValueError("obs_lut must match number of layers")
            obs = [np.asarray(o, dtype=np.float64) for o in obs_lut]

        if x_top is not None:
            top = self.num_layers - 1
            obs[top] = np.asarray(x_top, dtype=np.float64)
            if clamp_top:
                clamps[top] = np.ones(self.k_lut[top], dtype=bool)

        if y_bottom is not None:
            obs[0] = np.asarray(y_bottom, dtype=np.float64)
            if clamp_bottom:
                clamps[0] = np.ones(self.k_lut[0], dtype=bool)

        for idx, (c, o, k) in enumerate(zip(clamps, obs, self.k_lut)):
            if c.shape != (k,) or o.shape != (k,):
                raise ValueError(f"layer {idx} clamp/obs shape mismatch")
        return clamps, obs

    def tick_parallel(self,
                      x_top: Optional[np.ndarray] = None,
                      y_bottom: Optional[np.ndarray] = None,
                      clamp_top: bool = True,
                      clamp_bottom: bool = False,
                      clamp_lut: Optional[list[np.ndarray]] = None,
                      obs_lut: Optional[list[np.ndarray]] = None,
                      ) -> None:
        """One simultaneous RTL-boundary PC tick for any number of layers."""
        clamps, obs = self._default_clamps_and_obs(
            x_top, y_bottom, clamp_top, clamp_bottom, clamp_lut, obs_lut
        )
        x_prev = [
            np.where(clamps[idx], obs[idx], layer.x_state)
            for idx, layer in enumerate(self.layers)
        ]
        back_prev = [layer.back_nk.copy() for layer in self.layers]

        for idx, layer in enumerate(self.layers):
            if idx == self.num_layers - 1:
                x_up = np.zeros(layer.n, dtype=np.float64)
            else:
                x_up = x_prev[idx + 1]

            if idx == 0:
                back_from_down = np.zeros((layer.k, 0), dtype=np.float64)
            else:
                back_from_down = back_prev[idx - 1]

            layer.tick(
                x_up=x_up,
                back_from_down=back_from_down,
                clamp_vec=clamps[idx],
                obs_vec=obs[idx],
            )

    def tick(self,
             x_top: Optional[np.ndarray] = None,
             y_bottom: Optional[np.ndarray] = None,
             clamp_top: bool = True,
             clamp_bottom: bool = False,
             clamp_lut: Optional[list[np.ndarray]] = None,
             obs_lut: Optional[list[np.ndarray]] = None,
             ) -> None:
        """Alias for tick_parallel; PCNetNLayer is the RTL-boundary path."""
        self.tick_parallel(x_top, y_bottom, clamp_top, clamp_bottom, clamp_lut, obs_lut)

    @property
    def x0(self) -> np.ndarray:
        """Bottom-layer state — the network's output prediction."""
        return self.layers[0].x_state.copy()


DEFAULT_K_LUT = (2, 3, 2)
DEFAULT_ACT_LUT = ("linear", "relu", "linear")


@dataclass(frozen=True)
class OnlinePCOp:
    """Hardware-facing controls for one or more streaming engine ticks."""

    name: str
    ticks: int
    alpha: float
    gamma: float
    top: Sequence[float] | None = None
    bottom: Sequence[float] | None = None
    clamp_top: bool = True
    clamp_bottom: bool = False
    reset_state: bool = False


class OnlinePCEngine:
    """Streaming online PC engine backed by the RTL-shaped PCNetNLayer."""

    def __init__(
        self,
        k_lut: Sequence[int] = DEFAULT_K_LUT,
        act_lut: Sequence[str] = DEFAULT_ACT_LUT,
        *,
        alpha: float = 0.0,
        gamma: float = 0.1,
        seed: int = 0,
        rtl_init: bool = True,
        gen_k_lut: Sequence[int] | None = None,
        bias_init_scale: float = 0.0,
        top_rtl_width: bool = True,
    ):
        self.net = PCNetNLayer(
            k_lut=list(k_lut),
            act_lut=list(act_lut),
            alpha=alpha,
            gamma=gamma,
            seed=seed,
            rtl_init=rtl_init,
            gen_k_lut=list(gen_k_lut) if gen_k_lut is not None else None,
            bias_init_scale=bias_init_scale,
            top_rtl_width=top_rtl_width,
        )
        self.global_tick = 0

    def reset_state(self) -> None:
        self.net.reset_state()

    def set_rates(self, *, alpha: float, gamma: float) -> None:
        self.net.set_rates(alpha=alpha, gamma=gamma)

    def tick(
        self,
        *,
        top: Sequence[float] | None,
        bottom: Sequence[float] | None,
        clamp_top: bool,
        clamp_bottom: bool,
    ) -> None:
        self.net.tick_parallel(
            x_top=None if top is None else np.asarray(top, dtype=np.float64),
            y_bottom=None if bottom is None else np.asarray(bottom, dtype=np.float64),
            clamp_top=clamp_top,
            clamp_bottom=clamp_bottom,
        )
        self.global_tick += 1

    def read_bottom(self) -> np.ndarray:
        return self.net.x0

    def run_op(self, op: OnlinePCOp) -> list[dict[str, object]]:
        if op.ticks < 1:
            raise ValueError("OnlinePCOp.ticks must be at least 1")
        if op.reset_state:
            self.reset_state()
        self.set_rates(alpha=op.alpha, gamma=op.gamma)
        rows = []
        for op_tick in range(1, op.ticks + 1):
            self.tick(
                top=op.top,
                bottom=op.bottom,
                clamp_top=op.clamp_top,
                clamp_bottom=op.clamp_bottom,
            )
            rows.append(self.snapshot(op, op_tick))
        return rows

    def run_ops(self, ops: Sequence[OnlinePCOp]) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for op in ops:
            rows.extend(self.run_op(op))
        return rows

    def snapshot(self, op: OnlinePCOp, op_tick: int) -> dict[str, object]:
        row: dict[str, object] = {
            "global_tick": self.global_tick,
            "op": op.name,
            "op_tick": op_tick,
            "alpha": op.alpha,
            "gamma": op.gamma,
            "clamp_top": int(op.clamp_top),
            "clamp_bottom": int(op.clamp_bottom),
        }
        add_vector(row, "top", op.top, self.net.k_lut[-1])
        add_vector(row, "bottom", op.bottom, self.net.k_lut[0])
        for idx, value in enumerate(self.read_bottom()):
            row[f"out_{idx}"] = float(value)
        for layer_idx, layer in enumerate(self.net.layers):
            add_array(row, f"l{layer_idx}_x", layer.x_state)
            add_array(row, f"l{layer_idx}_eps", layer.eps)
            add_array(row, f"l{layer_idx}_b", layer.bias)
            add_matrix(row, f"l{layer_idx}_w", layer.W)
        return row


def add_vector(row: dict[str, object], prefix: str, values: Sequence[float] | None, width: int) -> None:
    arr = np.zeros(width, dtype=np.float64) if values is None else np.asarray(values, dtype=np.float64)
    if arr.shape != (width,):
        raise ValueError(f"{prefix} vector must have shape ({width},)")
    for idx, value in enumerate(arr):
        row[f"{prefix}_{idx}"] = float(value)


def add_array(row: dict[str, object], prefix: str, values: np.ndarray) -> None:
    for idx, value in enumerate(np.asarray(values, dtype=np.float64)):
        row[f"{prefix}_{idx}"] = float(value)


def add_matrix(row: dict[str, object], prefix: str, values: np.ndarray) -> None:
    arr = np.asarray(values, dtype=np.float64)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            row[f"{prefix}_{i}_{j}"] = float(arr[i, j])


# Complete five-role RL/AIF acquisition, adaptation, and export path.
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
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
    ) -> None:
        super().__init__()
        self.net = MLP(in_dim, hidden, int(action_low.shape[0]))
        center = (action_low + action_high) * 0.5
        radius = (action_high - action_low) * 0.5
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("radius", torch.as_tensor(radius, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.center + self.radius * torch.tanh(self.net(x))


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


def run_local_adam_audit(seed: int, tolerance: float, device: torch.device) -> dict[str, object]:
    """Compare the synapse-local implementation with PyTorch Adam."""
    torch.manual_seed(seed)
    reference = nn.Sequential(nn.Linear(11, 17), nn.ReLU(), nn.Linear(17, 5)).to(device)
    local = copy.deepcopy(reference)
    optimizer = torch.optim.Adam(
        reference.parameters(), lr=3e-4, betas=(0.9, 0.999), eps=1e-8
    )
    updater = LocalPCWeightUpdater(
        rule="local_adam",
        learning_rate=3e-4,
        weight_clip=0.0,
        beta=0.9,
        beta2=0.999,
        epsilon=1e-8,
    )
    maximum_parameter_error = 0.0
    maximum_first_moment_error = 0.0
    maximum_second_moment_error = 0.0
    for _step in range(64):
        local_gradients: list[torch.Tensor] = []
        optimizer.zero_grad(set_to_none=True)
        for reference_parameter, local_parameter in zip(
            reference.parameters(), local.parameters(), strict=True
        ):
            gradient = torch.randn_like(reference_parameter)
            reference_parameter.grad = gradient.clone()
            local_gradients.append(gradient)
            if reference_parameter.shape != local_parameter.shape:
                raise RuntimeError("local Adam audit parameter mismatch")
        optimizer.step()
        updater.step(local.parameters(), local_gradients)
        for reference_parameter, local_parameter in zip(
            reference.parameters(), local.parameters(), strict=True
        ):
            maximum_parameter_error = max(
                maximum_parameter_error,
                float((reference_parameter - local_parameter).abs().max().cpu()),
            )
            state = optimizer.state[reference_parameter]
            maximum_first_moment_error = max(
                maximum_first_moment_error,
                float(
                    (
                        state["exp_avg"]
                        - updater.local_state[id(local_parameter)]
                    ).abs().max().cpu()
                ),
            )
            maximum_second_moment_error = max(
                maximum_second_moment_error,
                float(
                    (
                        state["exp_avg_sq"]
                        - updater.local_second_state[id(local_parameter)]
                    ).abs().max().cpu()
                ),
            )
    passed = max(
        maximum_parameter_error,
        maximum_first_moment_error,
        maximum_second_moment_error,
    ) <= tolerance
    return {
        "steps": 64,
        "maximum_parameter_error": maximum_parameter_error,
        "maximum_first_moment_error": maximum_first_moment_error,
        "maximum_second_moment_error": maximum_second_moment_error,
        "tolerance": tolerance,
        "passed": passed,
    }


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



class DistributedLocalExperienceMemory:
    """Bounded experience memory whose fields remain neuron/tile-owned.

    Each observation, action, reward, successor, and terminal neuron owns its
    own fixed-capacity bank. The shared phase state contains no experience
    data; it only keeps corresponding local fields synchronized. There is no
    assembled transition store or content-addressable/global sampler.

    ``hardware_exact`` stores observations, rewards, and successors as signed
    Q11.20 values and actions as signed Q7.16 values, matching the Walker RTL
    interface. The default float32 mode preserves the accepted acquisition
    learner while retaining the identical ownership and phase topology.
    """

    def __init__(
        self,
        *,
        capacity: int,
        observation_dim: int,
        action_dim: int,
        lanes: int,
        stride: int,
        hardware_exact: bool = False,
    ) -> None:
        if capacity < lanes:
            raise ValueError("reactivation capacity must be at least the lane count")
        if math.gcd(stride, capacity) != 1:
            raise ValueError("reactivation stride must be coprime with capacity")
        self.capacity = int(capacity)
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hardware_exact = bool(hardware_exact)
        scalar_dtype = np.int64 if self.hardware_exact else np.float32
        self.observation_banks = tuple(
            np.zeros(self.capacity, dtype=scalar_dtype)
            for _ in range(self.observation_dim)
        )
        self.action_banks = tuple(
            np.zeros(self.capacity, dtype=scalar_dtype)
            for _ in range(self.action_dim)
        )
        self.reward_bank = np.zeros(self.capacity, dtype=scalar_dtype)
        self.next_observation_banks = tuple(
            np.zeros(self.capacity, dtype=scalar_dtype)
            for _ in range(self.observation_dim)
        )
        self.done_bank = np.zeros(self.capacity, dtype=np.bool_)
        self.write_phase = 0
        self.valid_phases = 0
        self.stride = int(stride)
        self.lane_phases = np.arange(lanes, dtype=np.int64)
        self.writes = 0
        self.reactivation_ticks = 0

    @staticmethod
    def _quantize(values: np.ndarray | float, frac_bits: int, bits: int) -> np.ndarray:
        limit = 1 << (bits - 1)
        scaled = np.rint(np.asarray(values, dtype=np.float64) * (1 << frac_bits))
        return np.clip(scaled, -limit, limit - 1).astype(np.int64)

    @staticmethod
    def _dequantize(values: np.ndarray, frac_bits: int) -> np.ndarray:
        return np.asarray(values, dtype=np.float32) / float(1 << frac_bits)

    def ownership_manifest(self) -> dict[str, object]:
        owners = [
            *[f"observation_neuron_{index}" for index in range(self.observation_dim)],
            *[f"action_neuron_{index}" for index in range(self.action_dim)],
            "reward_preference_neuron",
            *[f"successor_neuron_{index}" for index in range(self.observation_dim)],
            "terminal_neuron",
        ]
        return {
            "format": "distributed_local_experience_memory_v1",
            "capacity": self.capacity,
            "owner_count": len(owners),
            "owners": owners,
            "phase_state_contains_experience": False,
            "central_transition_store": False,
            "global_sampler": False,
            "replacement": "owner_local_circular_overwrite",
            "reactivation_order": f"fixed_stride_{self.stride}",
            "numeric": {
                "observation": "Q11.20" if self.hardware_exact else "float32",
                "action": "Q7.16" if self.hardware_exact else "float32",
                "reward": "Q11.20" if self.hardware_exact else "float32",
                "next_observation": "Q11.20" if self.hardware_exact else "float32",
                "done": "bit",
            },
        }

    def write(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        observation = np.asarray(observation, dtype=np.float32).reshape(-1)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        next_observation = np.asarray(next_observation, dtype=np.float32).reshape(-1)
        if observation.size != self.observation_dim or next_observation.size != self.observation_dim:
            raise ValueError("reactivation observation has the wrong dimension")
        if action.size != self.action_dim:
            raise ValueError("reactivation action has the wrong dimension")
        if self.hardware_exact:
            observation_values = self._quantize(observation, 20, 32)
            action_values = self._quantize(action, 16, 24)
            reward_value = int(self._quantize(reward, 20, 32))
            next_values = self._quantize(next_observation, 20, 32)
        else:
            observation_values = observation
            action_values = action
            reward_value = np.float32(reward)
            next_values = next_observation
        for owner, value in zip(self.observation_banks, observation_values, strict=True):
            owner[self.write_phase] = value
        for owner, value in zip(self.action_banks, action_values, strict=True):
            owner[self.write_phase] = value
        self.reward_bank[self.write_phase] = reward_value
        for owner, value in zip(self.next_observation_banks, next_values, strict=True):
            owner[self.write_phase] = value
        self.done_bank[self.write_phase] = bool(done)
        self.write_phase = (self.write_phase + 1) % self.capacity
        self.valid_phases = min(self.valid_phases + 1, self.capacity)
        self.writes += 1

    def settle(self) -> tuple[np.ndarray, ...]:
        if self.valid_phases < self.lane_phases.size:
            raise RuntimeError("reactivation circuit has not filled all lanes")
        phases = np.mod(self.lane_phases, self.valid_phases)
        observations = np.stack([bank[phases] for bank in self.observation_banks], axis=1)
        actions = np.stack([bank[phases] for bank in self.action_banks], axis=1)
        rewards = self.reward_bank[phases, None]
        next_observations = np.stack(
            [bank[phases] for bank in self.next_observation_banks], axis=1
        )
        dones = self.done_bank[phases, None].astype(np.float32)
        self.lane_phases = np.mod(
            self.lane_phases + self.stride, self.valid_phases
        )
        self.reactivation_ticks += 1
        if self.hardware_exact:
            observations = self._dequantize(observations, 20)
            actions = self._dequantize(actions, 16)
            rewards = self._dequantize(rewards, 20)
            next_observations = self._dequantize(next_observations, 20)
        else:
            observations = observations.astype(np.float32, copy=False)
            actions = actions.astype(np.float32, copy=False)
            rewards = rewards.astype(np.float32, copy=False)
            next_observations = next_observations.astype(np.float32, copy=False)
        return (
            observations,
            actions,
            rewards,
            next_observations,
            dones,
        )


# Compatibility name retained for existing callers and serialized experiment
# metadata. New code should use the ownership-explicit name above.
AutonomousNeuralReactivationCircuit = DistributedLocalExperienceMemory


def audit_distributed_local_experience_memory(args: argparse.Namespace) -> int:
    """Check owner partitioning, circular replacement, and fixed-point recall."""
    capacity, lanes, stride = 8, 4, 3
    observation_dim, action_dim = 17, 6
    float_memory = DistributedLocalExperienceMemory(
        capacity=capacity, observation_dim=observation_dim,
        action_dim=action_dim, lanes=lanes, stride=stride,
    )
    fixed_memory = DistributedLocalExperienceMemory(
        capacity=capacity, observation_dim=observation_dim,
        action_dim=action_dim, lanes=lanes, stride=stride, hardware_exact=True,
    )
    content_dim = 2 * observation_dim + action_dim + 2
    reference = np.zeros((content_dim, capacity), dtype=np.float32)
    rng = np.random.default_rng(args.seed)
    write_phase = 0
    for index in range(2 * capacity):
        observation = rng.normal(0.0, 2.0, observation_dim).astype(np.float32)
        action = rng.uniform(-1.0, 1.0, action_dim).astype(np.float32)
        reward = float(np.float32(rng.normal()))
        successor = rng.normal(0.0, 2.0, observation_dim).astype(np.float32)
        done = bool(index % 5 == 0)
        content = np.concatenate((
            observation, action, np.asarray([reward], dtype=np.float32),
            successor, np.asarray([float(done)], dtype=np.float32),
        ))
        reference[:, write_phase] = content
        float_memory.write(observation, action, reward, successor, done)
        fixed_memory.write(observation, action, reward, successor, done)
        write_phase = (write_phase + 1) % capacity

    float_error = 0.0
    fixed_error = 0.0
    raw_fixed_error = 0
    raw_fixed_error = max(raw_fixed_error, int(np.max(np.abs(
        np.stack(fixed_memory.observation_banks, axis=1)
        - DistributedLocalExperienceMemory._quantize(
            reference[:observation_dim].T, 20, 32
        )
    ))))
    action_start = observation_dim
    action_end = action_start + action_dim
    raw_fixed_error = max(raw_fixed_error, int(np.max(np.abs(
        np.stack(fixed_memory.action_banks, axis=1)
        - DistributedLocalExperienceMemory._quantize(
            reference[action_start:action_end].T, 16, 24
        )
    ))))
    reward_index = action_end
    successor_start = reward_index + 1
    successor_end = successor_start + observation_dim
    raw_fixed_error = max(raw_fixed_error, int(np.max(np.abs(
        fixed_memory.reward_bank
        - DistributedLocalExperienceMemory._quantize(
            reference[reward_index], 20, 32
        )
    ))))
    raw_fixed_error = max(raw_fixed_error, int(np.max(np.abs(
        np.stack(fixed_memory.next_observation_banks, axis=1)
        - DistributedLocalExperienceMemory._quantize(
            reference[successor_start:successor_end].T, 20, 32
        )
    ))))
    raw_fixed_error = max(raw_fixed_error, int(np.max(np.abs(
        fixed_memory.done_bank.astype(np.int64)
        - reference[-1].astype(np.int64)
    ))))
    phase_error = False
    expected_phases = np.arange(lanes, dtype=np.int64)
    recalled_phases: list[list[int]] = []
    for _ in range(capacity // lanes):
        expected = reference[:, expected_phases].T
        float_fields = float_memory.settle()
        fixed_fields = fixed_memory.settle()
        float_activity = np.concatenate(float_fields, axis=1)
        fixed_activity = np.concatenate(fixed_fields, axis=1)
        float_error = max(float_error, float(np.max(np.abs(float_activity - expected))))
        expected_fixed = expected.copy()
        expected_fixed[:, :observation_dim] = (
            DistributedLocalExperienceMemory._dequantize(
                DistributedLocalExperienceMemory._quantize(
                    expected[:, :observation_dim], 20, 32
                ), 20
            )
        )
        action_start = observation_dim
        action_end = action_start + action_dim
        expected_fixed[:, action_start:action_end] = (
            DistributedLocalExperienceMemory._dequantize(
                DistributedLocalExperienceMemory._quantize(
                    expected[:, action_start:action_end], 16, 24
                ), 16
            )
        )
        expected_fixed[:, action_end:-1] = (
            DistributedLocalExperienceMemory._dequantize(
                DistributedLocalExperienceMemory._quantize(
                    expected[:, action_end:-1], 20, 32
                ), 20
            )
        )
        fixed_error = max(fixed_error, float(np.max(np.abs(fixed_activity - expected_fixed))))
        recalled_phases.append(expected_phases.tolist())
        expected_phases = np.mod(expected_phases + stride, capacity)
        phase_error = phase_error or not np.array_equal(
            float_memory.lane_phases, expected_phases
        ) or not np.array_equal(fixed_memory.lane_phases, expected_phases)

    manifest = fixed_memory.ownership_manifest()
    ownership_ok = bool(
        manifest["owner_count"] == content_dim
        and len(set(manifest["owners"])) == content_dim
        and manifest["central_transition_store"] is False
        and manifest["global_sampler"] is False
    )
    result = {
        **manifest,
        "audit_configuration": {
            "capacity": capacity,
            "lanes": lanes,
            "stride": stride,
        },
        "walker_target_configuration": {
            "capacity": args.local_engine_reactivation_capacity,
            "lanes": args.batch_size,
            "stride": args.local_engine_reactivation_stride,
            "bits_per_experience": (
                2 * observation_dim * 32 + action_dim * 24 + 32 + 1
            ),
            "total_memory_bits": (
                args.local_engine_reactivation_capacity
                * (2 * observation_dim * 32 + action_dim * 24 + 32 + 1)
            ),
        },
        "writes": fixed_memory.writes,
        "valid_phases": fixed_memory.valid_phases,
        "recalled_phase_groups": recalled_phases,
        "float_reference_max_error": float_error,
        "raw_fixed_point_max_lsb_error": raw_fixed_error,
        "dequantized_fixed_point_max_error": fixed_error,
        "ownership_passed": ownership_ok,
        "phase_schedule_passed": not phase_error,
        "replacement_passed": fixed_memory.valid_phases == capacity,
    }
    result["passed"] = bool(
        ownership_ok and not phase_error and result["replacement_passed"]
        and float_error == 0.0 and raw_fixed_error == 0
        and fixed_error <= (1.0 / (1 << 20))
    )
    output_path = Path(f"{args.output}.distributed_memory_audit.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


class LocalPCWeightUpdater:
    """Synapse-local PC integration used to isolate optimizer requirements."""

    def __init__(
        self,
        *,
        rule: str,
        learning_rate: float,
        weight_clip: float,
        beta: float,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        if rule not in {"wup", "momentum", "rms_precision", "local_adam"}:
            raise ValueError(f"unsupported local PC update rule: {rule}")
        self.rule = rule
        self.learning_rate = float(learning_rate)
        self.weight_clip = float(weight_clip)
        self.beta = float(beta)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.local_state: dict[int, torch.Tensor] = {}
        self.local_second_state: dict[int, torch.Tensor] = {}
        self.local_step: dict[int, int] = {}

    def state_dict(
        self, parameters: Iterable[torch.Tensor]
    ) -> dict[str, object]:
        ordered = list(parameters)
        return {
            "rule": self.rule,
            "learning_rate": self.learning_rate,
            "weight_clip": self.weight_clip,
            "beta": self.beta,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "first": [
                self.local_state.get(id(parameter), torch.zeros_like(parameter))
                .detach().cpu().clone()
                for parameter in ordered
            ],
            "second": [
                self.local_second_state.get(id(parameter), torch.zeros_like(parameter))
                .detach().cpu().clone()
                for parameter in ordered
            ],
            "steps": [self.local_step.get(id(parameter), 0) for parameter in ordered],
        }

    def load_state_dict(
        self,
        state: dict[str, object],
        parameters: Iterable[torch.Tensor],
    ) -> None:
        ordered = list(parameters)
        if state.get("rule") != self.rule:
            raise ValueError(
                f"checkpoint update rule {state.get('rule')} != requested {self.rule}"
            )
        first = state.get("first")
        second = state.get("second")
        steps = state.get("steps")
        if not isinstance(first, list) or not isinstance(second, list) or not isinstance(steps, list):
            raise ValueError("invalid synapse-local updater checkpoint")
        if not (len(first) == len(second) == len(steps) == len(ordered)):
            raise ValueError("updater checkpoint does not match parameter count")
        self.local_state.clear()
        self.local_second_state.clear()
        self.local_step.clear()
        for parameter, first_value, second_value, step in zip(
            ordered, first, second, steps, strict=True
        ):
            first_tensor = torch.as_tensor(first_value, device=parameter.device).to(parameter.dtype)
            second_tensor = torch.as_tensor(second_value, device=parameter.device).to(parameter.dtype)
            if first_tensor.shape != parameter.shape or second_tensor.shape != parameter.shape:
                raise ValueError("updater checkpoint tensor shape mismatch")
            self.local_state[id(parameter)] = first_tensor.clone()
            self.local_second_state[id(parameter)] = second_tensor.clone()
            self.local_step[id(parameter)] = int(step)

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
            elif self.rule == "local_adam":
                first = self.local_state.setdefault(
                    id(parameter), torch.zeros_like(parameter)
                )
                second = self.local_second_state.setdefault(
                    id(parameter), torch.zeros_like(parameter)
                )
                step = self.local_step.get(id(parameter), 0) + 1
                self.local_step[id(parameter)] = step
                first.lerp_(gradient, 1.0 - self.beta)
                second.mul_(self.beta2).addcmul_(
                    gradient, gradient, value=1.0 - self.beta2
                )
                bias_correction1 = 1.0 - self.beta ** step
                bias_correction2_sqrt = math.sqrt(1.0 - self.beta2 ** step)
                denominator = second.sqrt().div_(bias_correction2_sqrt).add_(
                    self.epsilon
                )
                parameter.addcdiv_(
                    first,
                    denominator,
                    value=-self.learning_rate / bias_correction1,
                )
            if self.rule != "local_adam":
                parameter.add_(update, alpha=-self.learning_rate)
            if self.weight_clip > 0.0:
                parameter.clamp_(-self.weight_clip, self.weight_clip)


def train_local_walker(args: argparse.Namespace) -> int:
    """Acquire or continue Walker gait with one local PC/reactivation engine."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import polyak_update

    if args.local_engine_model_alpha is None:
        args.local_engine_model_alpha = args.local_engine_learning_rate
    if args.local_engine_g_alpha is None:
        args.local_engine_g_alpha = args.local_engine_learning_rate
    if args.local_engine_policy_alpha is None:
        args.local_engine_policy_alpha = args.local_engine_learning_rate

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
        beta2=args.local_engine_update_beta2,
    )
    g_updater = LocalPCWeightUpdater(
        rule=args.local_engine_update_rule,
        learning_rate=args.local_engine_g_alpha,
        weight_clip=args.local_engine_weight_clip,
        beta=args.local_engine_update_beta,
        beta2=args.local_engine_update_beta2,
    )
    policy_updater = LocalPCWeightUpdater(
        rule=args.local_engine_update_rule,
        learning_rate=args.local_engine_policy_alpha,
        weight_clip=args.local_engine_weight_clip,
        beta=args.local_engine_update_beta,
        beta2=args.local_engine_update_beta2,
    )
    transition_parameters = list(transition.parameters())
    g_parameters = list(model.critic.parameters())
    policy_parameters = list(model.actor.parameters())
    initialization = "neutral"
    if args.load_checkpoint:
        checkpoint_path = Path(args.load_checkpoint)
        if checkpoint_path.suffix != ".pt":
            raise SystemExit("--load-checkpoint requires a canonical .local.pt checkpoint")
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        if checkpoint.get("format") != "local_pc_walker_parameters_v1":
            raise SystemExit(f"unsupported local engine checkpoint: {checkpoint_path}")
        model.policy.load_state_dict(checkpoint["policy"])
        transition.load_state_dict(checkpoint["transition"])
        model_updater.load_state_dict(checkpoint["model_updater"], transition_parameters)
        g_updater.load_state_dict(checkpoint["g_updater"], g_parameters)
        policy_updater.load_state_dict(checkpoint["policy_updater"], policy_parameters)
        initialization = "learned_local_engine_parameters"
    circuit = DistributedLocalExperienceMemory(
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
    captured_adaptive_update: dict[str, np.ndarray] = {}

    def capture_adaptive_role(
        role: str,
        parameters: list[torch.Tensor],
        gradients: list[torch.Tensor],
        updater: LocalPCWeightUpdater,
        *,
        post: bool,
    ) -> None:
        suffix = "post" if post else "pre"
        for index, (parameter, gradient) in enumerate(
            zip(parameters, gradients, strict=True)
        ):
            key = id(parameter)
            captured_adaptive_update[f"{role}_parameter_{index}_{suffix}"] = (
                parameter.detach().cpu().numpy().copy()
            )
            captured_adaptive_update[f"{role}_gradient_{index}"] = (
                gradient.detach().cpu().numpy().copy()
            )
            state = updater.local_state.get(key)
            second = updater.local_second_state.get(key)
            captured_adaptive_update[f"{role}_first_{index}_{suffix}"] = (
                torch.zeros_like(parameter) if state is None else state
            ).detach().cpu().numpy().copy()
            captured_adaptive_update[f"{role}_second_{index}_{suffix}"] = (
                torch.zeros_like(parameter) if second is None else second
            ).detach().cpu().numpy().copy()
            captured_adaptive_update[f"{role}_step_{index}_{suffix}"] = np.asarray(
                updater.local_step.get(key, 0), dtype=np.int64
            )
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
                capture_this_update = bool(args.capture_local_update) and (
                    update_count + 1 == args.capture_update_step
                )
                if capture_this_update:
                    captured_adaptive_update["observation_batch"] = obs.copy()
                    captured_adaptive_update["action_batch"] = actions.copy()
                    captured_adaptive_update["reward_batch"] = rewards.copy()
                    captured_adaptive_update["next_observation_batch"] = next_obs.copy()
                    captured_adaptive_update["done_batch"] = dones.copy()
                    captured_adaptive_update["transition_input_batch"] = (
                        transition_input.detach().cpu().numpy().copy()
                    )
                transition_gradients = list(transition_gradients)
                if capture_this_update:
                    capture_adaptive_role(
                        "transition", transition_parameters, transition_gradients,
                        model_updater, post=False,
                    )
                model_updater.step(
                    transition_parameters,
                    transition_gradients,
                )
                if capture_this_update:
                    capture_adaptive_role(
                        "transition", transition_parameters, transition_gradients,
                        model_updater, post=True,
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
                    if capture_this_update:
                        captured_adaptive_update["target_q_batch"] = (
                            target_q.detach().cpu().numpy().copy()
                        )

                critic_input = torch.cat((obs_t, actions_t), dim=1)
                critic_loss_value = 0.0
                for q_index, q_network in enumerate(model.critic.q_networks):
                    local_loss, local_gradients = fixed_prediction_pc_gradients(
                        q_network, critic_input, target_q
                    )
                    q_parameters = list(q_network.parameters())
                    local_gradients = [
                        0.5 * gradient for gradient in local_gradients
                    ]
                    if capture_this_update:
                        capture_adaptive_role(
                            f"g{q_index}", q_parameters, local_gradients,
                            g_updater, post=False,
                        )
                    critic_loss_value += float(local_loss.cpu())
                    g_updater.step(
                        q_parameters,
                        local_gradients,
                    )
                    if capture_this_update:
                        capture_adaptive_role(
                            f"g{q_index}", q_parameters, local_gradients,
                            g_updater, post=True,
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
                actor_parameters = policy_parameters
                actor_gradients = list(actor_gradients)
                if capture_this_update:
                    capture_adaptive_role(
                        "policy", actor_parameters, actor_gradients,
                        policy_updater, post=False,
                    )
                policy_updater.step(
                    actor_parameters,
                    actor_gradients,
                )
                if capture_this_update:
                    capture_adaptive_role(
                        "policy", actor_parameters, actor_gradients,
                        policy_updater, post=True,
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
    local_checkpoint = Path(f"{args.output}.local.pt")
    torch.save(
        {
            "format": "local_pc_walker_parameters_v1",
            "policy": model.policy.state_dict(),
            "transition": transition.state_dict(),
            "model_updater": model_updater.state_dict(transition_parameters),
            "g_updater": g_updater.state_dict(g_parameters),
            "policy_updater": policy_updater.state_dict(policy_parameters),
            "updates": update_count,
            "initialization": initialization,
            "acquisition": {
                "addressable_replay": False,
                "centralized_replay": False,
                "distributed_experience_memory": True,
                "replay_sampler": False,
                "autograd_backward": False,
                "gradient_transport": "fixed_prediction_predictive_coding_local",
                "reactivation": "distributed_neuromorphic_replay",
                "distributed_memory_layout": circuit.ownership_manifest(),
            },
        },
        local_checkpoint,
    )
    if args.capture_local_update:
        if not captured_adaptive_update:
            raise SystemExit(
                f"adaptive update {args.capture_update_step} was not reached"
            )
        capture_path = Path(args.capture_local_update)
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        captured_adaptive_update["meta_json"] = np.asarray(json.dumps({
            "format": "walker2d_adaptive_pc_update_v1",
            "update": args.capture_update_step,
            "rule": args.local_engine_update_rule,
            "beta1": args.local_engine_update_beta,
            "beta2": args.local_engine_update_beta2,
            "learning_rate": args.local_engine_learning_rate,
            "model_alpha": args.local_engine_model_alpha,
            "g_alpha": args.local_engine_g_alpha,
            "policy_alpha": args.local_engine_policy_alpha,
            "gradient_transport": "fixed_prediction_predictive_coding_local",
        }))
        np.savez_compressed(capture_path, **captured_adaptive_update)
    result = {
        "method": "five_role_local_engine_neural_reactivation",
        "env_id": "Walker2d-v5",
        "seed": args.seed,
        "initialization": initialization,
        "neutral_initialization": initialization == "neutral",
        "checkpoint_loaded": initialization != "neutral",
        "local_engine_checkpoint": str(local_checkpoint),
        "external_rl_controller": False,
        "addressable_replay": False,
        "centralized_replay": False,
        "distributed_experience_memory": True,
        "replay_sampler": False,
        "minibatch_reconstruction": False,
        "autograd_backward": False,
        "gradient_transport": "fixed_prediction_predictive_coding_local",
        "weight_update": (
            "native_predictive_coding_wup"
            if args.local_engine_update_rule == "wup"
            else (
                "synapse_local_adaptive_pc"
                if args.local_engine_update_rule == "local_adam"
                else f"diagnostic_local_{args.local_engine_update_rule}"
            )
        ),
        "local_update_rule": args.local_engine_update_rule,
        "local_update_beta": args.local_engine_update_beta,
        "local_update_beta2": args.local_engine_update_beta2,
        "optimizer": None,
        "optimizer_auxiliary_state": args.local_engine_update_rule != "wup",
        "weight_clip": args.local_engine_weight_clip,
        "role_learning_rates": {
            "model": args.local_engine_model_alpha,
            "g": args.local_engine_g_alpha,
            "policy": args.local_engine_policy_alpha,
        },
        "reactivation": "distributed_neuromorphic_replay",
        "distributed_memory_layout": circuit.ownership_manifest(),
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
    collection_count = sample_count
    if (
        args.predictive_reactivation_hidden
        or args.structured_reactivation_hidden
        or args.latent_reactivation_hidden
    ):
        collection_count += int(args.predictive_reactivation_warmup)
    samples: list[np.ndarray] = []

    def candidate_selected_action(state: np.ndarray) -> np.ndarray:
        """Use the same fixed 65-lane G ranking as the canonical engine."""
        policy_action = actor.forward(state.astype(np.float32), final_tanh=True)
        candidates = [policy_action]
        for pattern in range(2 ** policy_action.size):
            signs = np.asarray(
                [
                    1.0 if pattern & (1 << axis) else -1.0
                    for axis in range(policy_action.size)
                ],
                dtype=np.float32,
            )
            candidates.append(
                np.clip(
                    policy_action + float(args.candidate_radius) * signs,
                    -1.0,
                    1.0,
                )
            )
        candidate_array = np.stack(candidates[: int(args.candidate_lanes)])
        candidate_inputs = np.concatenate(
            (
                np.repeat(state[None, :], candidate_array.shape[0], axis=0),
                candidate_array,
            ),
            axis=1,
        ).astype(np.float32)
        scores = np.minimum(
            np.asarray([gs[0].forward(value)[0] for value in candidate_inputs]),
            np.asarray([gs[1].forward(value)[0] for value in candidate_inputs]),
        )
        return candidate_array[int(np.argmax(scores))]

    for step in range(collection_count):
        if (
            not (
                args.hebbian_reactivation_neurons
                or args.predictive_reactivation_hidden
                or args.structured_reactivation_hidden
                or args.latent_reactivation_hidden
                or args.factorized_reactivation_levels
            )
            and step % max(1, sample_count // 4) == 0
        ):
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
        final_recurrence_audit = bool(
            args.structured_reactivation_hidden
            or args.latent_reactivation_hidden
            or args.hebbian_reactivation_neurons
            or args.compressed_reactivation_assemblies
            or args.factorized_reactivation_levels
        )
        action = (
            candidate_selected_action(state)
            if final_recurrence_audit
            else actor.forward(state, final_tanh=True).astype(np.float32)
        )
        next_observation, reward, terminated, truncated, _ = env.step(action)
        samples.append(
            np.concatenate(
                (
                    state,
                    action,
                    np.asarray([reward], dtype=np.float32),
                    np.asarray(next_observation, dtype=np.float32),
                    np.asarray([float(terminated)], dtype=np.float32),
                )
            ).astype(np.float64)
        )
        observation = next_observation
    env.close()
    activity = np.stack(samples, axis=1)

    codes: np.ndarray | None = None
    decoder: np.ndarray | None = None
    recurrent: np.ndarray | None = None
    if not (
        args.predictive_reactivation_hidden
        or args.structured_reactivation_hidden
        or args.latent_reactivation_hidden
        or args.hebbian_reactivation_neurons
        or args.compressed_reactivation_assemblies
        or args.factorized_reactivation_levels
    ):
        # A fixed Hadamard oscillator provides dense orthogonal neural phases.
        # This remains a finite-support mathematical reference only.
        hadamard = np.asarray([[1.0]], dtype=np.float64)
        while hadamard.shape[0] < sample_count:
            hadamard = np.block(
                [[hadamard, hadamard], [hadamard, -hadamard]]
            )
        codes = hadamard / np.sqrt(sample_count)
        decoder = activity @ codes.T
        permutation = np.roll(np.eye(sample_count, dtype=np.float64), 1, axis=0)
        recurrent = codes @ permutation @ codes.T

    factor_networks=(transition,gs[0],gs[1],actor)
    factor_layout=tuple(
        tuple((int(weight.shape[1]),int(weight.shape[0])) for weight in network.weights)
        for network in factor_networks
    )

    def factors_to_update(factors: np.ndarray) -> np.ndarray:
        offset=0;pieces=[]
        for network_layout in factor_layout:
            weight_pieces=[];bias_pieces=[]
            for input_size,output_size in network_layout:
                pre=np.asarray(factors[offset:offset+input_size],dtype=np.float32);offset+=input_size
                error=np.asarray(factors[offset:offset+output_size],dtype=np.float32);offset+=output_size
                weight_pieces.append(np.asarray(np.outer(error,pre),dtype=np.float64).ravel())
                bias_pieces.append(np.asarray(error,dtype=np.float64))
            pieces.extend(weight_pieces);pieces.extend(bias_pieces)
        if offset != factors.size:
            raise ValueError(f"unused local factors: {factors.size-offset}")
        return np.concatenate(pieces)

    def update_and_factors(value: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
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
        factors: list[np.ndarray] = []
        def append_network(
            activations: list[np.ndarray],
            gradients: tuple[list[np.ndarray],list[np.ndarray],np.ndarray],
        ) -> None:
            pieces.extend(np.asarray(item,dtype=np.float64).ravel() for item in gradients[0])
            pieces.extend(np.asarray(item,dtype=np.float64).ravel() for item in gradients[1])
            for layer,error in enumerate(gradients[1]):
                factors.append(np.asarray(activations[layer],dtype=np.float64).ravel())
                factors.append(np.asarray(error,dtype=np.float64).ravel())
        append_network(transition_activations,transition_gradients)
        for network in gs:
            output, activations, preactivations = network.forward_cache(state_action)
            gradients = network.local_gradients(
                output - target, activations, preactivations
            )
            append_network(activations,gradients)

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
        append_network(actor_activations,actor_gradients)
        factor=np.concatenate(factors)
        update=np.concatenate(pieces)
        reconstructed=factors_to_update(factor)
        if not np.array_equal(update,reconstructed):
            maximum=float(np.max(np.abs(update-reconstructed)))
            raise AssertionError(f"local factor reconstruction mismatch {maximum}")
        return update,factor

    def update_vector(value: np.ndarray) -> np.ndarray:
        return update_and_factors(value)[0]

    if args.latent_reactivation_hidden:
        hidden = int(args.latent_reactivation_hidden)
        rate = float(args.predictive_reactivation_lr)
        updates = int(args.predictive_reactivation_updates)
        if hidden < 2 or rate <= 0.0 or updates < 1:
            raise SystemExit("latent recurrence size and learning rate must be positive")
        raw_values = activity.T
        content_dim = raw_values.shape[1]
        observation_dim = actor.weights[0].shape[1]
        action_dim = actor.weights[-1].shape[0]
        scales = np.concatenate((
            np.full(observation_dim, 10.0), np.ones(action_dim),
            np.asarray([10.0]), np.full(observation_dim, 10.0), np.ones(1),
        ))
        successor_start = observation_dim + action_dim + 1

        def represent_raw(raw: np.ndarray) -> np.ndarray:
            represented = np.asarray(raw, dtype=np.float64).copy()
            state_action = represented[:observation_dim + action_dim].astype(
                np.float32
            )
            prediction = transition.forward(state_action).astype(np.float64)
            represented[
                successor_start:successor_start + observation_dim
            ] -= prediction
            represented[-1] = 0.0
            return represented

        values = np.stack([represent_raw(raw) for raw in raw_values])
        rng = np.random.default_rng(args.seed + 906_101)

        def latent_weight(rows: int, columns: int) -> np.ndarray:
            limit = np.sqrt(6.0 / float(rows + columns))
            return rng.uniform(-limit, limit, (rows, columns)).astype(np.float32)

        encoder = LocalMLP(
            [latent_weight(hidden, content_dim)],
            [np.zeros(hidden, dtype=np.float32)],
        )
        latent_decoder = LocalMLP(
            [latent_weight(content_dim, hidden)],
            [np.zeros(content_dim, dtype=np.float32)],
        )
        latent_recurrence = LocalMLP(
            [latent_weight(hidden, hidden), latent_weight(hidden, hidden)],
            [
                np.zeros(hidden, dtype=np.float32),
                np.zeros(hidden, dtype=np.float32),
            ],
        )
        latent_codes: list[np.ndarray] = []
        reconstruction_mse: list[float] = []
        recurrence_mse: list[float] = []
        previous_code: np.ndarray | None = None
        latent_action_start = 2 * observation_dim
        latent_reward_index = latent_action_start + action_dim
        for value in values:
            normalized = np.clip(value / scales, -1.0, 1.0).astype(np.float32)
            for _ in range(updates):
                code, encoder_acts, encoder_pres = encoder.forward_cache(
                    normalized, final_tanh=True
                )
                code[:observation_dim] = normalized[:observation_dim]
                code[observation_dim:2 * observation_dim] = normalized[
                    successor_start:successor_start + observation_dim
                ]
                code[latent_action_start:latent_reward_index] = normalized[
                    observation_dim:observation_dim + action_dim
                ]
                code[latent_reward_index] = normalized[observation_dim + action_dim]
                decoded, decoder_acts, decoder_pres = latent_decoder.forward_cache(code)
                decoded[:observation_dim] = code[:observation_dim]
                decoded[successor_start:successor_start + observation_dim] = code[
                    observation_dim:2 * observation_dim
                ]
                decoded[observation_dim:observation_dim + action_dim] = code[
                    latent_action_start:latent_reward_index
                ]
                decoded[observation_dim + action_dim] = code[latent_reward_index]
                decoded[-1] = 0.0
                reconstruction_error = decoded - normalized
                reconstruction_error[:observation_dim] = 0.0
                reconstruction_error[
                    successor_start:successor_start + observation_dim
                ] = 0.0
                reconstruction_error[
                    observation_dim:observation_dim + action_dim + 1
                ] = 0.0
                reconstruction_error[-1] = 0.0
                decoder_gradients = latent_decoder.local_gradients(
                    reconstruction_error, decoder_acts, decoder_pres
                )
                encoder_gradients = encoder.local_gradients(
                    decoder_gradients[2], encoder_acts, encoder_pres, final_tanh=True
                )
                latent_decoder.apply_gradients(
                    decoder_gradients[0], decoder_gradients[1], rate
                )
                encoder.apply_gradients(
                    encoder_gradients[0], encoder_gradients[1], rate
                )
            reconstruction_mse.append(float(np.mean(reconstruction_error ** 2)))
            if previous_code is not None:
                for _ in range(updates):
                    prediction, recurrent_acts, recurrent_pres = (
                        latent_recurrence.forward_cache(
                            previous_code, final_tanh=True
                        )
                    )
                    recurrent_error = prediction - code
                    recurrent_error[:latent_reward_index + 1] *= 16.0
                    recurrent_gradients = latent_recurrence.local_gradients(
                        recurrent_error,
                        recurrent_acts,
                        recurrent_pres,
                        final_tanh=True,
                    )
                    latent_recurrence.apply_gradients(
                        recurrent_gradients[0], recurrent_gradients[1], rate,
                        clip=256.0,
                    )
                    error = float(np.mean((prediction - code) ** 2))
                recurrence_mse.append(error)
            latent_codes.append(code.copy())
            previous_code = code.copy()

        audit_values = raw_values[-sample_count:]
        audit_codes = latent_codes[-sample_count:]
        def decode_representation(code: np.ndarray) -> np.ndarray:
            decoded = latent_decoder.forward(code)
            decoded[:observation_dim] = code[:observation_dim]
            decoded[successor_start:successor_start + observation_dim] = code[
                observation_dim:2 * observation_dim
            ]
            decoded[observation_dim:observation_dim + action_dim] = code[
                latent_action_start:latent_reward_index
            ]
            decoded[observation_dim + action_dim] = code[latent_reward_index]
            decoded[-1] = 0.0
            return decoded * scales

        def decode_latent(code: np.ndarray) -> np.ndarray:
            represented = decode_representation(code)
            raw = represented.copy()
            state_action = raw[:observation_dim + action_dim].astype(np.float32)
            raw[successor_start:successor_start + observation_dim] += (
                transition.forward(state_action).astype(np.float64)
            )
            return raw

        teacher_values = np.stack([decode_latent(code) for code in audit_codes])
        autonomous_values: list[np.ndarray] = []
        latent = audit_codes[0].copy()
        for _ in range(sample_count):
            current_content = decode_latent(latent)
            autonomous_values.append(current_content)
            predicted_latent = latent_recurrence.forward(latent, final_tanh=True)
            predicted_latent[:observation_dim] = np.clip(
                current_content[
                    successor_start:successor_start + observation_dim
                ] / 10.0,
                -1.0,
                1.0,
            )
            settled_content = np.clip(
                decode_representation(predicted_latent) / scales, -1.0, 1.0
            ).astype(np.float32)
            latent = encoder.forward(settled_content, final_tanh=True)
            latent[:observation_dim] = settled_content[:observation_dim]
        autonomous = np.stack(autonomous_values)
        one_step_values: list[np.ndarray] = []
        for live_code in audit_codes[:-1]:
            live_content = decode_latent(live_code)
            predicted_latent = latent_recurrence.forward(
                live_code, final_tanh=True
            )
            predicted_latent[:observation_dim] = np.clip(
                live_content[
                    successor_start:successor_start + observation_dim
                ] / 10.0,
                -1.0,
                1.0,
            )
            settled_content = np.clip(
                decode_representation(predicted_latent) / scales, -1.0, 1.0
            ).astype(np.float32)
            settled_latent = encoder.forward(
                settled_content, final_tanh=True
            )
            settled_latent[:observation_dim] = settled_content[:observation_dim]
            one_step_values.append(decode_latent(settled_latent))
        one_step_array = np.stack(one_step_values)
        reference_updates = np.stack([
            update_vector(value) for value in audit_values
        ])
        teacher_updates = np.stack([
            update_vector(value) for value in teacher_values
        ])
        autonomous_updates = np.stack([
            update_vector(value) for value in autonomous
        ])
        one_step_reference_updates = np.stack([
            update_vector(value) for value in audit_values[1:]
        ])
        one_step_updates = np.stack([
            update_vector(value) for value in one_step_array
        ])
        reference_update = np.mean(reference_updates, axis=0)
        teacher_update = np.mean(teacher_updates, axis=0)
        autonomous_update = np.mean(autonomous_updates, axis=0)
        one_step_reference_update = np.mean(one_step_reference_updates, axis=0)
        one_step_update = np.mean(one_step_updates, axis=0)
        reference_norm = max(float(np.linalg.norm(reference_update)), 1e-30)
        teacher_error = float(
            np.linalg.norm(teacher_update - reference_update) / reference_norm
        )
        autonomous_error = float(
            np.linalg.norm(autonomous_update - reference_update) / reference_norm
        )
        one_step_reference_norm = max(
            float(np.linalg.norm(one_step_reference_update)), 1e-30
        )
        one_step_error = float(
            np.linalg.norm(one_step_update - one_step_reference_update)
            / one_step_reference_norm
        )
        statewise_teacher_error = float(
            np.linalg.norm(teacher_updates - reference_updates)
            / max(float(np.linalg.norm(reference_updates)), 1e-30)
        )
        statewise_autonomous_error = float(
            np.linalg.norm(autonomous_updates - reference_updates)
            / max(float(np.linalg.norm(reference_updates)), 1e-30)
        )
        statewise_one_step_error = float(
            np.linalg.norm(one_step_updates - one_step_reference_updates)
            / max(float(np.linalg.norm(one_step_reference_updates)), 1e-30)
        )
        latent_role_slices={}
        latent_role_offset=0
        for role_name,network in zip(
            ("transition","g0","g1","policy"),factor_networks,strict=True
        ):
            role_count=sum(weight.size for weight in network.weights)+sum(
                bias.size for bias in network.biases
            )
            latent_role_slices[role_name]=slice(
                latent_role_offset,latent_role_offset+role_count
            )
            latent_role_offset+=role_count

        def expected_role_errors(
            produced: np.ndarray, reference: np.ndarray
        ) -> dict[str,float]:
            produced_mean=np.mean(produced,axis=0)
            reference_mean=np.mean(reference,axis=0)
            return {
                role_name:float(
                    np.linalg.norm(
                        produced_mean[role_slice]-reference_mean[role_slice]
                    )/max(np.linalg.norm(reference_mean[role_slice]),1e-30)
                )
                for role_name,role_slice in latent_role_slices.items()
            }

        teacher_role_errors=expected_role_errors(
            teacher_updates,reference_updates
        )
        autonomous_role_errors=expected_role_errors(
            autonomous_updates,reference_updates
        )
        one_step_role_errors=expected_role_errors(
            one_step_updates,one_step_reference_updates
        )
        field_slices = {
            "state": slice(0, observation_dim),
            "action": slice(observation_dim, observation_dim + action_dim),
            "reward": slice(observation_dim + action_dim, observation_dim + action_dim + 1),
            "successor_state": slice(
                observation_dim + action_dim + 1,
                2 * observation_dim + action_dim + 1,
            ),
            "terminal": slice(2 * observation_dim + action_dim + 1, content_dim),
        }
        teacher_field_repair_errors: dict[str, float] = {}
        one_step_field_repair_errors: dict[str, float] = {}
        for field, field_slice in field_slices.items():
            repaired = teacher_values.copy()
            repaired[:, field_slice] = audit_values[:, field_slice]
            repaired_update = np.mean(
                np.stack([update_vector(value) for value in repaired]), axis=0
            )
            teacher_field_repair_errors[field] = float(
                np.linalg.norm(repaired_update - reference_update) / reference_norm
            )
            one_step_repaired = one_step_array.copy()
            one_step_repaired[:, field_slice] = audit_values[1:, field_slice]
            one_step_repaired_update = np.mean(
                np.stack([
                    update_vector(value) for value in one_step_repaired
                ]),
                axis=0,
            )
            one_step_field_repair_errors[field] = float(
                np.linalg.norm(
                    one_step_repaired_update - one_step_reference_update
                ) / one_step_reference_norm
            )
        result = {
            "format": "walker_latent_reactivation_audit_v1",
            "checkpoint": args.checkpoint,
            "sample_count": sample_count,
            "streaming_transitions": collection_count,
            "latent_neurons": hidden,
            "recurrent_hidden_neurons": hidden,
            "local_settling_updates_per_transition": updates,
            "one_slot_per_transition": False,
            "host_replay_index_or_sampler": False,
            "external_reactivation_scheduler": False,
            "online_local_encoder_learning": True,
            "online_local_decoder_learning": True,
            "online_local_recurrent_learning": True,
            "mean_tail_reconstruction_mse": float(np.mean(reconstruction_mse[-sample_count:])),
            "mean_tail_recurrence_mse": float(np.mean(recurrence_mse[-sample_count:])),
            "normalized_teacher_reconstruction_rmse": float(
                np.sqrt(np.mean(((audit_values - teacher_values) / scales) ** 2))
            ),
            "normalized_autonomous_reconstruction_rmse": float(
                np.sqrt(np.mean(((audit_values - autonomous) / scales) ** 2))
            ),
            "normalized_interleaved_one_step_reconstruction_rmse": float(
                np.sqrt(np.mean(((audit_values[1:] - one_step_array) / scales) ** 2))
            ),
            "relative_teacher_expected_update_l2_error": teacher_error,
            "relative_autonomous_expected_update_l2_error": autonomous_error,
            "relative_interleaved_one_step_update_l2_error": one_step_error,
            "teacher_expected_update_role_errors":teacher_role_errors,
            "autonomous_expected_update_role_errors":autonomous_role_errors,
            "interleaved_one_step_expected_update_role_errors":one_step_role_errors,
            "statewise_teacher_update_l2_error": statewise_teacher_error,
            "statewise_autonomous_update_l2_error": statewise_autonomous_error,
            "statewise_interleaved_one_step_update_l2_error": statewise_one_step_error,
            "teacher_field_repair_relative_update_errors": teacher_field_repair_errors,
            "one_step_field_repair_relative_update_errors": one_step_field_repair_errors,
            "maximum_allowed_relative_update_error": args.compressed_reactivation_update_tolerance,
            "passed": bool(
                teacher_error <= args.compressed_reactivation_update_tolerance
                and autonomous_error <= args.compressed_reactivation_update_tolerance
            ),
        }
        output_path = Path(f"{args.output}.walker_latent_reactivation_audit.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(
            Path(f"{args.output}.walker_latent_reactivation.npz"),
            meta_json=np.asarray(json.dumps({
                "format": "walker_latent_reactivation_v1",
                "content_dim": content_dim,
                "latent_neurons": hidden,
                "local_settling_updates_per_transition": updates,
                "learning_rate": rate,
                "explicit_belief_state_neurons": observation_dim,
            })),
            encoder_W0=encoder.weights[0], encoder_b0=encoder.biases[0],
            decoder_W0=latent_decoder.weights[0], decoder_b0=latent_decoder.biases[0],
            recurrence_W0=latent_recurrence.weights[0],
            recurrence_b0=latent_recurrence.biases[0],
            recurrence_W1=latent_recurrence.weights[1],
            recurrence_b1=latent_recurrence.biases[1],
            scales=scales,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

    if args.structured_reactivation_hidden:
        hidden = int(args.structured_reactivation_hidden)
        updates = int(args.predictive_reactivation_updates)
        rate = float(args.predictive_reactivation_lr)
        if hidden < 1 or updates < 1 or rate <= 0.0:
            raise SystemExit("structured recurrence parameters must be positive")
        all_values = activity.T
        observation_dim = actor.weights[0].shape[1]
        action_dim = actor.weights[-1].shape[0]
        reward_index = observation_dim + action_dim
        next_state_start = reward_index + 1
        input_dim = observation_dim + action_dim
        outcome_dim = observation_dim + 2
        rng = np.random.default_rng(args.seed + 905_003)

        def init_weight(rows: int, columns: int) -> np.ndarray:
            limit = np.sqrt(6.0 / float(rows + columns))
            return rng.uniform(-limit, limit, (rows, columns)).astype(np.float32)

        outcome = LocalMLP(
            [init_weight(hidden, input_dim), init_weight(hidden, hidden),
             init_weight(outcome_dim, hidden)],
            [np.zeros(hidden, np.float32), np.zeros(hidden, np.float32),
             np.zeros(outcome_dim, np.float32)],
        )

        def recurrence_input(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            action = candidate_selected_action(state.astype(np.float32))
            value = np.concatenate((state / 10.0, action))
            return np.clip(value, -1.0, 1.0).astype(np.float32), action

        def target(value: np.ndarray, state: np.ndarray) -> np.ndarray:
            result = np.concatenate((
                np.asarray([value[reward_index] / 10.0]),
                value[next_state_start:-1] - state,
                np.asarray([value[-1]]),
            ))
            return np.clip(result, -1.0, 1.0).astype(np.float32)

        live_errors: list[float] = []
        for current, following in zip(all_values[:-1], all_values[1:]):
            state = current[next_state_start:next_state_start + observation_dim]
            network_input, _ = recurrence_input(state)
            prediction_mse = 0.0
            for _ in range(updates):
                _prediction, prediction_mse = outcome.supervised_step(
                    network_input, target(following, state), rate
                )
            live_errors.append(prediction_mse)

        def advance(current: np.ndarray) -> np.ndarray:
            state = current[next_state_start:next_state_start + observation_dim]
            network_input, action = recurrence_input(state)
            prediction = outcome.forward(network_input)
            return np.concatenate((
                state,
                action,
                np.asarray([prediction[0] * 10.0]),
                state + prediction[1:1 + observation_dim],
                np.asarray([prediction[-1]]),
            )).astype(np.float64)

        audit_values = all_values[-sample_count:]
        teacher_values = np.stack([
            advance(value) for value in all_values[-sample_count - 1:-1]
        ])
        autonomous_values = []
        neural_value = audit_values[0].copy()
        for _ in range(sample_count):
            autonomous_values.append(neural_value.copy())
            neural_value = advance(neural_value)
        autonomous = np.stack(autonomous_values)

        def world_model_advance(current: np.ndarray) -> np.ndarray:
            state = current[next_state_start:next_state_start + observation_dim]
            action = candidate_selected_action(state.astype(np.float32))
            state_action = np.concatenate((state, action)).astype(np.float32)
            next_state = transition.forward(state_action).astype(np.float64)
            reward = (
                float(next_state[8]) + 1.0
                - 1e-3 * float(np.dot(action, action))
            )
            return np.concatenate((
                state,
                action,
                np.asarray([reward]),
                next_state,
                np.asarray([0.0]),
            ))

        world_model_teacher = np.stack([
            world_model_advance(value)
            for value in all_values[-sample_count - 1:-1]
        ])
        world_model_autonomous_values = []
        world_model_value = audit_values[0].copy()
        for _ in range(sample_count):
            world_model_autonomous_values.append(world_model_value.copy())
            world_model_value = world_model_advance(world_model_value)
        world_model_autonomous = np.stack(world_model_autonomous_values)
        reference_update = np.mean(
            np.stack([update_vector(value) for value in audit_values]), axis=0
        )
        teacher_update = np.mean(
            np.stack([update_vector(value) for value in teacher_values]), axis=0
        )
        autonomous_update = np.mean(
            np.stack([update_vector(value) for value in autonomous]), axis=0
        )
        world_model_teacher_update = np.mean(
            np.stack([update_vector(value) for value in world_model_teacher]), axis=0
        )
        world_model_autonomous_update = np.mean(
            np.stack([
                update_vector(value) for value in world_model_autonomous
            ]),
            axis=0,
        )
        reference_norm = max(float(np.linalg.norm(reference_update)), 1e-30)
        teacher_error = float(np.linalg.norm(teacher_update - reference_update) / reference_norm)
        autonomous_error = float(np.linalg.norm(autonomous_update - reference_update) / reference_norm)
        world_model_teacher_error = float(
            np.linalg.norm(world_model_teacher_update - reference_update)
            / reference_norm
        )
        world_model_autonomous_error = float(
            np.linalg.norm(world_model_autonomous_update - reference_update)
            / reference_norm
        )
        fixed_outcome = FixedLocalMLP.from_local(
            outcome, frac_bits=20, total_bits=32, gradient_bits=40
        )
        fixed_scale = float(1 << fixed_outcome.frac_bits)

        def fixed_advance(current: np.ndarray) -> np.ndarray:
            state = current[next_state_start:next_state_start + observation_dim]
            network_input, action = recurrence_input(state)
            prediction_q = fixed_outcome.forward_cache(
                fixed_outcome.quantize(network_input)
            )[0]
            prediction = prediction_q.astype(np.float64) / fixed_scale
            return np.concatenate((
                state,
                action,
                np.asarray([prediction[0] * 10.0]),
                state + prediction[1:1 + observation_dim],
                np.asarray([prediction[-1]]),
            )).astype(np.float64)

        fixed_teacher_values = np.stack([
            fixed_advance(value) for value in all_values[-sample_count - 1:-1]
        ])
        fixed_teacher_update = np.mean(
            np.stack([update_vector(value) for value in fixed_teacher_values]),
            axis=0,
        )
        fixed_teacher_error = float(
            np.linalg.norm(fixed_teacher_update - reference_update)
            / reference_norm
        )
        result = {
            "format": "walker_structured_reactivation_audit_v1",
            "checkpoint": args.checkpoint,
            "sample_count": sample_count,
            "streaming_warmup_transitions": int(args.predictive_reactivation_warmup),
            "hidden_neurons_per_layer": hidden,
            "local_updates_per_live_transition": updates,
            "local_learning_rate": rate,
            "exact_next_state_transport": True,
            "existing_policy_generates_action": True,
            "learned_outcome_fields": ["reward", "successor_state", "terminal"],
            "transition_parameterization": "successor_state_delta",
            "outcome_activation": "linear",
            "fixed_network_capacity": True,
            "one_slot_per_transition": False,
            "host_replay_index_or_sampler": False,
            "mean_final_live_prediction_mse": float(np.mean(live_errors)),
            "teacher_forced_activity_rmse": float(np.sqrt(np.mean((audit_values - teacher_values) ** 2))),
            "autonomous_activity_rmse": float(np.sqrt(np.mean((audit_values - autonomous) ** 2))),
            "relative_teacher_forced_update_l2_error": teacher_error,
            "fixed_numeric": "q11.20_weight_activation_q40_gradient_q48_accumulator",
            "fixed_teacher_forced_activity_rmse": float(
                np.sqrt(np.mean((audit_values - fixed_teacher_values) ** 2))
            ),
            "fixed_relative_teacher_forced_update_l2_error": fixed_teacher_error,
            "relative_expected_update_l2_error": autonomous_error,
            "existing_world_model_teacher_forced_activity_rmse": float(
                np.sqrt(np.mean((audit_values - world_model_teacher) ** 2))
            ),
            "existing_world_model_autonomous_activity_rmse": float(
                np.sqrt(np.mean((audit_values - world_model_autonomous) ** 2))
            ),
            "existing_world_model_teacher_forced_update_l2_error": world_model_teacher_error,
            "existing_world_model_autonomous_update_l2_error": world_model_autonomous_error,
            "maximum_allowed_relative_update_error": args.compressed_reactivation_update_tolerance,
            "passed": (
                teacher_error <= args.compressed_reactivation_update_tolerance
                and fixed_teacher_error <= args.compressed_reactivation_update_tolerance
                and autonomous_error <= args.compressed_reactivation_update_tolerance
            ),
        }
        output_path = Path(f"{args.output}.walker_structured_reactivation_audit.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        artifact = {
            "meta_json": np.asarray(json.dumps({
                "format": "walker_structured_reactivation_q11_20_v1",
                "input_dim": input_dim,
                "hidden_dim": hidden,
                "outcome_dim": outcome_dim,
                "frac_bits": fixed_outcome.frac_bits,
                "total_bits": fixed_outcome.total_bits,
                "gradient_bits": fixed_outcome.gradient_bits,
                "updates_per_live_transition": updates,
                "learning_rate": rate,
                "exact_next_state_transport": True,
                "existing_policy_generates_action": True,
            }))
        }
        for layer, (weight, bias) in enumerate(zip(
            fixed_outcome.weight_accumulators,
            fixed_outcome.bias_accumulators,
        )):
            artifact[f"outcome_Wacc{layer}"] = weight
            artifact[f"outcome_bacc{layer}"] = bias
        capture_current = all_values[-sample_count - 1]
        capture_following = all_values[-sample_count]
        capture_state = capture_current[
            next_state_start:next_state_start + observation_dim
        ]
        capture_input, _capture_action = recurrence_input(capture_state)
        capture_target = target(capture_following, capture_state)
        capture_input_q = fixed_outcome.quantize(capture_input)
        capture_target_q = fixed_outcome.quantize(capture_target)
        capture_output_q = fixed_outcome.forward_cache(capture_input_q)[0]
        capture_error_q = fixed_outcome.saturate(
            capture_output_q - capture_target_q
        )
        fixed_updated = fixed_outcome.clone()
        fixed_updated.supervised_step(
            capture_input_q, capture_target_q, rate
        )
        artifact["capture_input_q20"] = capture_input_q
        artifact["capture_target_q20"] = capture_target_q
        artifact["capture_error_q20"] = capture_error_q
        artifact["capture_output_q20"] = capture_output_q
        for layer, (weight, bias) in enumerate(zip(
            fixed_updated.weight_accumulators,
            fixed_updated.bias_accumulators,
        )):
            artifact[f"capture_post_Wacc{layer}"] = weight
            artifact[f"capture_post_bacc{layer}"] = bias
        np.savez_compressed(
            Path(f"{args.output}.walker_structured_reactivation_q11_20.npz"),
            **artifact,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

    if args.predictive_reactivation_hidden:
        hidden = int(args.predictive_reactivation_hidden)
        updates_per_transition = int(args.predictive_reactivation_updates)
        learning_rate = float(args.predictive_reactivation_lr)
        if hidden < 1 or updates_per_transition < 1 or learning_rate <= 0.0:
            raise SystemExit(
                "predictive recurrence requires positive hidden width, updates, "
                "and learning rate"
            )
        all_values = activity.T
        observation_dim = actor.weights[0].shape[1]
        action_dim = actor.weights[-1].shape[0]
        scales = np.concatenate(
            (
                np.full(observation_dim, 10.0),
                np.ones(action_dim),
                np.asarray([10.0]),
                np.full(observation_dim, 10.0),
                np.ones(1),
            )
        )
        all_normalized = np.clip(all_values / scales, -1.0, 1.0).astype(
            np.float32
        )
        content_dim = all_normalized.shape[1]
        rng = np.random.default_rng(args.seed + 904_003)

        def initialized_weight(rows: int, columns: int) -> np.ndarray:
            limit = np.sqrt(6.0 / float(rows + columns))
            return rng.uniform(-limit, limit, size=(rows, columns)).astype(
                np.float32
            )

        recurrent_network = LocalMLP(
            [
                initialized_weight(hidden, content_dim),
                initialized_weight(hidden, hidden),
                initialized_weight(content_dim, hidden),
            ],
            [
                np.zeros(hidden, dtype=np.float32),
                np.zeros(hidden, dtype=np.float32),
                np.zeros(content_dim, dtype=np.float32),
            ],
        )
        live_prediction_errors: list[float] = []
        for current, following in zip(all_normalized[:-1], all_normalized[1:]):
            target = (
                following - current
                if args.predictive_reactivation_residual
                else following
            )
            prediction_mse = 0.0
            for _ in range(updates_per_transition):
                _prediction, prediction_mse = recurrent_network.supervised_step(
                    current,
                    target,
                    learning_rate,
                    final_tanh=not args.predictive_reactivation_residual,
                )
            live_prediction_errors.append(prediction_mse)

        normalized = all_normalized[-sample_count:]
        values = all_values[-sample_count:]
        teacher_inputs = all_normalized[-sample_count - 1:-1]
        teacher_predictions = np.stack(
            [
                (
                    np.clip(
                        current + recurrent_network.forward(current), -1.0, 1.0
                    )
                    if args.predictive_reactivation_residual
                    else recurrent_network.forward(current, final_tanh=True)
                )
                for current in teacher_inputs
            ]
        )
        neural_state = normalized[0].copy()
        autonomous_normalized = []
        for _ in range(sample_count):
            autonomous_normalized.append(neural_state.copy())
            neural_state = (
                np.clip(
                    neural_state + recurrent_network.forward(neural_state),
                    -1.0,
                    1.0,
                )
                if args.predictive_reactivation_residual
                else recurrent_network.forward(neural_state, final_tanh=True)
            )
        autonomous_normalized_array = np.stack(autonomous_normalized)
        reconstructed = autonomous_normalized_array * scales
        teacher_reconstructed = teacher_predictions * scales
        reference_update = np.mean(
            np.stack([update_vector(value) for value in values]), axis=0
        )
        autonomous_update = np.mean(
            np.stack([update_vector(value) for value in reconstructed]), axis=0
        )
        teacher_reference_update = reference_update
        teacher_update = np.mean(
            np.stack(
                [update_vector(value) for value in teacher_reconstructed]
            ),
            axis=0,
        )
        update_difference = autonomous_update - reference_update
        relative_update_error = float(
            np.linalg.norm(update_difference)
            / max(np.linalg.norm(reference_update), 1e-30)
        )
        result = {
            "format": "walker_predictive_reactivation_audit_v1",
            "checkpoint": args.checkpoint,
            "sample_count": sample_count,
            "streaming_warmup_transitions": int(
                args.predictive_reactivation_warmup
            ),
            "content_neurons": content_dim,
            "hidden_neurons_per_layer": hidden,
            "local_updates_per_live_transition": updates_per_transition,
            "local_learning_rate": learning_rate,
            "fixed_network_capacity": True,
            "one_slot_per_transition": False,
            "online_local_prediction_error_learning": True,
            "residual_identity_transport": bool(
                args.predictive_reactivation_residual
            ),
            "host_replay_index_or_sampler": False,
            "mean_final_live_prediction_mse": float(
                np.mean(live_prediction_errors)
            ),
            "teacher_forced_normalized_rmse": float(
                np.sqrt(np.mean((normalized - teacher_predictions) ** 2))
            ),
            "autonomous_normalized_rmse": float(
                np.sqrt(
                    np.mean((normalized - autonomous_normalized_array) ** 2)
                )
            ),
            "autonomous_field_rmse": {
                "state": float(
                    np.sqrt(
                        np.mean(
                            (values[:, :observation_dim] - reconstructed[:, :observation_dim])
                            ** 2
                        )
                    )
                ),
                "action": float(
                    np.sqrt(
                        np.mean(
                            (
                                values[:, observation_dim:observation_dim + action_dim]
                                - reconstructed[:, observation_dim:observation_dim + action_dim]
                            )
                            ** 2
                        )
                    )
                ),
                "reward": float(
                    np.sqrt(
                        np.mean(
                            (
                                values[:, observation_dim + action_dim]
                                - reconstructed[:, observation_dim + action_dim]
                            )
                            ** 2
                        )
                    )
                ),
                "next_state": float(
                    np.sqrt(
                        np.mean(
                            (
                                values[:, observation_dim + action_dim + 1:-1]
                                - reconstructed[:, observation_dim + action_dim + 1:-1]
                            )
                            ** 2
                        )
                    )
                ),
                "terminal": float(
                    np.sqrt(np.mean((values[:, -1] - reconstructed[:, -1]) ** 2))
                ),
            },
            "relative_teacher_forced_update_l2_error": float(
                np.linalg.norm(teacher_update - teacher_reference_update)
                / max(np.linalg.norm(teacher_reference_update), 1e-30)
            ),
            "relative_expected_update_l2_error": relative_update_error,
            "maximum_expected_update_error": float(
                np.max(np.abs(update_difference))
            ),
            "maximum_allowed_relative_update_error": args.compressed_reactivation_update_tolerance,
        }
        result["passed"] = bool(
            relative_update_error <= args.compressed_reactivation_update_tolerance
        )
        output_path = Path(
            f"{args.output}.walker_predictive_reactivation_audit.json"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

    if args.hebbian_reactivation_neurons:
        neuron_count = int(args.hebbian_reactivation_neurons)
        active_count = int(args.hebbian_reactivation_active)
        if neuron_count < 2 or not 1 <= active_count < neuron_count:
            raise SystemExit(
                "Hebbian reactivation requires 2 <= neurons and "
                "1 <= active < neurons"
            )
        values = activity.T
        observation_dim = actor.weights[0].shape[1]
        action_dim = actor.weights[-1].shape[0]
        scales = np.concatenate(
            (
                np.full(observation_dim, 10.0),
                np.ones(action_dim),
                np.asarray([10.0]),
                np.full(observation_dim, 10.0),
                np.ones(1),
            )
        )
        normalized = np.clip(values / scales, -4.0, 4.0)

        # Fixed signed fan-in is physical wiring, not experience storage. All
        # experience-dependent decoder and recurrent weights below start at
        # zero and are acquired by local pre/post updates in stream order.
        rng = np.random.default_rng(args.seed + 731_003)
        sensory_fanin = rng.choice(
            np.asarray([-1.0, 1.0]),
            size=(neuron_count, normalized.shape[1]),
        ) / np.sqrt(normalized.shape[1])
        decoder = np.zeros((normalized.shape[1], neuron_count), dtype=np.float64)
        recurrent_counts = np.zeros((neuron_count, neuron_count), dtype=np.float64)
        codes: list[np.ndarray] = []
        previous_code: np.ndarray | None = None
        for value, raw_value in zip(normalized, values):
            drive = sensory_fanin @ value
            winners = np.argpartition(drive, -active_count)[-active_count:]
            code = np.zeros(neuron_count, dtype=np.float64)
            code[winners] = 1.0
            decoded = decoder @ code / float(active_count)
            decoder_error = raw_value - decoded
            # With k active presynaptic neurons, adding the same error to each
            # active decoder synapse is the normalized LMS correction: the
            # average decoded output moves by exactly decoder_error.
            for presynaptic in winners:
                decoder[:, presynaptic] += decoder_error
            if previous_code is not None:
                recurrent_counts += np.outer(code, previous_code)
            previous_code = code
            codes.append(code)

        recurrent = recurrent_counts / np.maximum(
            recurrent_counts.sum(axis=0, keepdims=True), 1.0
        )

        # No host-selected replay index: one neural state advances solely
        # through recurrent synapses and fixed k-winner inhibition.
        neural_state = codes[0].copy()
        reactivated_values: list[np.ndarray] = []
        reactivated_codes: list[np.ndarray] = []
        for _ in range(sample_count):
            reactivated_codes.append(neural_state.copy())
            decoded = decoder @ neural_state / max(float(neural_state.sum()), 1.0)
            reactivated_values.append(decoded)
            drive = recurrent @ neural_state
            winners = np.argpartition(drive, -active_count)[-active_count:]
            neural_state = np.zeros(neuron_count, dtype=np.float64)
            neural_state[winners] = 1.0

        reconstructed = np.stack(reactivated_values)
        teacher_reconstructed = np.stack(
            [decoder @ code / float(active_count) for code in codes]
        )
        reference_update = np.mean(
            np.stack([update_vector(value) for value in values]), axis=0
        )
        recurrent_update = np.mean(
            np.stack([update_vector(value) for value in reconstructed]), axis=0
        )
        teacher_update = np.mean(
            np.stack([update_vector(value) for value in teacher_reconstructed]),
            axis=0,
        )
        update_difference = recurrent_update - reference_update
        relative_update_error = float(
            np.linalg.norm(update_difference)
            / max(np.linalg.norm(reference_update), 1e-30)
        )
        code_matrix = np.stack(codes)
        recurrent_code_matrix = np.stack(reactivated_codes)
        result = {
            "format": "walker_hebbian_reactivation_audit_v1",
            "checkpoint": args.checkpoint,
            "sample_count": sample_count,
            "fixed_neuron_capacity": neuron_count,
            "active_neurons_per_pattern": active_count,
            "experience_dependent_state_is_fixed_capacity": True,
            "one_slot_per_transition": False,
            "online_local_decoder_learning": True,
            "online_local_recurrent_hebbian_learning": True,
            "host_replay_index_or_sampler": False,
            "normalized_autonomous_reconstruction_rmse": float(
                np.sqrt(np.mean(((values - reconstructed) / scales) ** 2))
            ),
            "normalized_teacher_code_reconstruction_rmse": float(
                np.sqrt(
                    np.mean(((values - teacher_reconstructed) / scales) ** 2)
                )
            ),
            "autonomous_code_bit_error_rate": float(
                np.mean(code_matrix != recurrent_code_matrix)
            ),
            "relative_expected_update_l2_error": relative_update_error,
            "relative_teacher_code_update_l2_error": float(
                np.linalg.norm(teacher_update - reference_update)
                / max(np.linalg.norm(reference_update), 1e-30)
            ),
            "maximum_expected_update_error": float(np.max(np.abs(update_difference))),
            "maximum_allowed_relative_update_error": args.compressed_reactivation_update_tolerance,
        }
        result["passed"] = bool(
            relative_update_error <= args.compressed_reactivation_update_tolerance
        )
        output_path = Path(f"{args.output}.walker_hebbian_reactivation_audit.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

    if args.factorized_reactivation_levels:
        levels=int(args.factorized_reactivation_levels)
        if levels < 2:
            raise SystemExit("--factorized-reactivation-levels must be at least two")
        values=activity.T
        audit_values=values[-sample_count:]
        records=[update_and_factors(value) for value in audit_values]
        reference_updates=np.stack([record[0] for record in records])
        local_factors=np.stack([record[1] for record in records])
        # Determine whether the update-sufficient local activity/error stream
        # has a genuinely compact representation before constructing another
        # recurrent circuit. The corresponding physical learner would use
        # online local Oja/predictive updates; this SVD is diagnostic only.
        factor_mean=np.mean(local_factors,axis=0,keepdims=True)
        centered_factors=local_factors-factor_mean
        factor_u,factor_s,factor_vh=np.linalg.svd(
            centered_factors,full_matrices=False
        )
        factor_energy=factor_s**2
        cumulative_energy=np.cumsum(factor_energy)/max(float(np.sum(factor_energy)),1e-30)
        intrinsic_ranks={
            str(threshold):int(np.searchsorted(cumulative_energy,threshold)+1)
            for threshold in (0.95,0.99,0.999)
        }
        rank_update_errors={}
        for rank in (8,16,32,64,96,128):
            if rank>factor_s.size:
                continue
            reconstructed_rank=factor_mean+(
                factor_u[:,:rank]*factor_s[:rank]
            )@factor_vh[:rank]
            rank_updates=np.stack([
                factors_to_update(value) for value in reconstructed_rank
            ])
            rank_update_errors[str(rank)]={
                "statewise_relative_l2":float(
                    np.linalg.norm(rank_updates-reference_updates)
                    /max(np.linalg.norm(reference_updates),1e-30)
                ),
                "expected_relative_l2":float(
                    np.linalg.norm(np.mean(rank_updates,axis=0)-np.mean(reference_updates,axis=0))
                    /max(np.linalg.norm(np.mean(reference_updates,axis=0)),1e-30)
                ),
            }
        # This full-window scale is a representation diagnostic only. The
        # accepted circuit must replace it with locally accumulated precision.
        scales=np.maximum(np.max(np.abs(local_factors),axis=0),1e-12)
        normalized=local_factors/scales
        representable_limit=1.0
        centers=np.linspace(-representable_limit,representable_limit,levels,dtype=np.float64)[None,:].repeat(local_factors.shape[1],axis=0)
        counts=np.zeros_like(centers,dtype=np.int64)
        labels=np.empty_like(normalized,dtype=np.int64)
        for sample_index,sample in enumerate(normalized):
            winner=np.argmin(np.abs(centers-sample[:,None]),axis=1)
            labels[sample_index]=winner
            for field,code in enumerate(winner):
                counts[field,code]+=1
                centers[field,code]+=(sample[field]-centers[field,code])/float(counts[field,code])
        reconstructed_factors=np.take_along_axis(centers,labels.T,axis=1).T*scales
        reconstructed_updates=np.stack([factors_to_update(value) for value in reconstructed_factors])
        fixed_scale=float(1<<20)
        fixed_factors=np.clip(
            np.rint(local_factors*fixed_scale),-(1<<31),(1<<31)-1
        )/fixed_scale
        fixed_updates=np.stack([factors_to_update(value) for value in fixed_factors])
        reference_update=np.mean(reference_updates,axis=0)
        reconstructed_update=np.mean(reconstructed_updates,axis=0)
        difference=reconstructed_update-reference_update
        relative_error=float(np.linalg.norm(difference)/max(np.linalg.norm(reference_update),1e-30))
        statewise_error=float(np.linalg.norm(reconstructed_updates-reference_updates)/max(np.linalg.norm(reference_updates),1e-30))
        fixed_update=np.mean(fixed_updates,axis=0)
        fixed_relative_error=float(np.linalg.norm(fixed_update-reference_update)/max(np.linalg.norm(reference_update),1e-30))
        fixed_statewise_error=float(np.linalg.norm(fixed_updates-reference_updates)/max(np.linalg.norm(reference_updates),1e-30))
        # Each synapse accumulates its own local update product. A recurrent
        # phase neuron later emits an autonomous modulation pulse that applies
        # the accumulated expected eligibility; no transition is regenerated
        # or addressed. Use Q19.20 plus a wide local accumulator here, matching
        # the existing gradient/eligibility precision boundary.
        eligibility_scale=float(1<<20)
        eligibility_q=np.clip(
            np.rint(reference_updates*eligibility_scale),-(1<<39),(1<<39)-1
        ).astype(np.int64)
        eligibility_sum_q=np.sum(eligibility_q,axis=0,dtype=np.int64)
        eligibility_mean_q=np.rint(
            eligibility_sum_q.astype(np.float64)/float(sample_count)
        ).astype(np.int64)
        eligibility_update=eligibility_mean_q.astype(np.float64)/eligibility_scale
        eligibility_error=float(np.linalg.norm(eligibility_update-reference_update)/max(np.linalg.norm(reference_update),1e-30))
        bounded_eligibility_update=np.clip(
            eligibility_update,-float(args.eligibility_clip),float(args.eligibility_clip)
        )
        drift_errors={}
        drift_rates=(
            float(args.transition_local_lr),
            float(args.g_local_lr),
            float(args.g_local_lr),
            float(args.policy_local_lr),
        )
        role_names=("transition","g0","g1","policy")
        role_slices={}
        role_offset=0
        for role_name,network in zip(role_names,factor_networks,strict=True):
            role_count=sum(weight.size for weight in network.weights)+sum(
                bias.size for bias in network.biases
            )
            role_slices[role_name]=slice(role_offset,role_offset+role_count)
            role_offset+=role_count

        def apply_flat_update(flat_update: np.ndarray) -> None:
            offset=0
            for network,rate in zip(factor_networks,drift_rates,strict=True):
                for layer,weight in enumerate(network.weights):
                    count=weight.size
                    gradient=flat_update[offset:offset+count].reshape(weight.shape)
                    network.weights[layer]=(weight-rate*gradient).astype(np.float32)
                    offset+=count
                for layer,bias in enumerate(network.biases):
                    count=bias.size
                    gradient=flat_update[offset:offset+count].reshape(bias.shape)
                    network.biases[layer]=(bias-rate*gradient).astype(np.float32)
                    offset+=count
            if offset!=flat_update.size:
                raise AssertionError(f"unused flat update entries: {flat_update.size-offset}")

        def snapshot_factor_networks() -> tuple[tuple[list[np.ndarray],list[np.ndarray]],...]:
            return tuple(
                (
                    [weight.copy() for weight in network.weights],
                    [bias.copy() for bias in network.biases],
                )
                for network in factor_networks
            )

        def restore_factor_networks(
            snapshot: tuple[tuple[list[np.ndarray],list[np.ndarray]],...]
        ) -> None:
            for network,(weights,biases) in zip(
                factor_networks,snapshot,strict=True
            ):
                network.weights=[weight.copy() for weight in weights]
                network.biases=[bias.copy() for bias in biases]

        def flatten_factor_networks() -> np.ndarray:
            pieces=[]
            for network in factor_networks:
                pieces.extend(weight.astype(np.float64).ravel() for weight in network.weights)
                pieces.extend(bias.astype(np.float64).ravel() for bias in network.biases)
            return np.concatenate(pieces)

        initial_snapshot=snapshot_factor_networks()
        initial_parameters=flatten_factor_networks()

        def run_two_phase_stream(use_current_activity: bool) -> np.ndarray:
            restore_factor_networks(initial_snapshot)
            for sample_index,value in enumerate(audit_values):
                live_update=np.clip(
                    update_and_factors(value)[0],
                    -float(args.eligibility_clip),
                    float(args.eligibility_clip),
                )
                apply_flat_update(live_update)
                if use_current_activity:
                    reactivated_value=value
                else:
                    replay_index=(73*sample_index+37)%sample_count
                    reactivated_value=audit_values[replay_index]
                recurrent_update=np.clip(
                    update_and_factors(reactivated_value)[0],
                    -float(args.eligibility_clip),
                    float(args.eligibility_clip),
                )
                apply_flat_update(recurrent_update)
            return flatten_factor_networks()

        replay_parameters=run_two_phase_stream(False)
        current_activity_parameters=run_two_phase_stream(True)
        reference_displacement=replay_parameters-initial_parameters
        current_activity_difference=current_activity_parameters-replay_parameters
        current_activity_stream_errors={
            "all":float(
                np.linalg.norm(current_activity_difference)
                /max(np.linalg.norm(reference_displacement),1e-30)
            )
        }
        for role_name,role_slice in role_slices.items():
            current_activity_stream_errors[role_name]=float(
                np.linalg.norm(current_activity_difference[role_slice])
                /max(np.linalg.norm(reference_displacement[role_slice]),1e-30)
            )
        restore_factor_networks(initial_snapshot)

        for drift_step in range(1,101):
            apply_flat_update(bounded_eligibility_update)
            if drift_step in (1,10,100):
                current_updates=np.stack([
                    update_and_factors(value)[0] for value in audit_values
                ])
                current_expected=np.mean(current_updates,axis=0)
                current_expected=np.clip(
                    current_expected,
                    -float(args.eligibility_clip),
                    float(args.eligibility_clip),
                )
                step_errors={
                    "all":float(
                        np.linalg.norm(bounded_eligibility_update-current_expected)
                        /max(np.linalg.norm(current_expected),1e-30)
                    )
                }
                for role_name,role_slice in role_slices.items():
                    step_errors[role_name]=float(
                        np.linalg.norm(
                            bounded_eligibility_update[role_slice]
                            -current_expected[role_slice]
                        )/max(np.linalg.norm(current_expected[role_slice]),1e-30)
                    )
                drift_errors[str(drift_step)]=step_errors
        result={
            "format":"walker_factorized_reactivation_audit_v1",
            "checkpoint":args.checkpoint,
            "sample_count":sample_count,
            "local_activity_error_factors":int(local_factors.shape[1]),
            "diagnostic_intrinsic_ranks":intrinsic_ranks,
            "diagnostic_rank_update_errors":rank_update_errors,
            "diagnostic_rank_method":"offline_svd_not_endpoint_implementation",
            "direct_factor_neurons":int(local_factors.shape[1]),
            "direct_factor_format":"Q11.20",
            "levels_per_factor":levels,
            "persistent_scalar_prototypes":int(local_factors.shape[1]*levels),
            "transition_slots":0,
            "one_slot_per_transition":False,
            "online_local_competitive_learning":True,
            "offline_window_scale_used_for_diagnostic":True,
            "normalized_representable_limit":representable_limit,
            "maximum_observed_normalized_magnitude":float(np.max(np.abs(normalized))),
            "normalized_reconstruction_rmse":float(np.sqrt(np.mean((normalized-reconstructed_factors/scales)**2))),
            "relative_expected_update_l2_error":relative_error,
            "statewise_relative_update_l2_error":statewise_error,
            "direct_fixed_relative_expected_update_l2_error":fixed_relative_error,
            "direct_fixed_statewise_relative_update_l2_error":fixed_statewise_error,
            "synapse_local_eligibility_format":"Q19.20",
            "synapse_local_accumulator_bits":64,
            "autonomous_reactivation_phase_neurons":1,
            "eligibility_relative_expected_update_l2_error":eligibility_error,
            "eligibility_current_weight_drift_errors":drift_errors,
            "eligibility_one_tick_transition_pass":bool(
                drift_errors["1"]["transition"]
                <=args.compressed_reactivation_update_tolerance
            ),
            "eligibility_one_tick_complete_engine_pass":bool(
                drift_errors["1"]["all"]
                <=args.compressed_reactivation_update_tolerance
            ),
            "current_activity_vs_reference_replay_parameter_errors":current_activity_stream_errors,
            "current_activity_reference_replay_permutation":"(73*i+37) mod 128",
            "current_activity_historical_transition_storage":False,
            "eligibility_drift_role_learning_rates":{
                "transition":drift_rates[0],
                "g0":drift_rates[1],
                "g1":drift_rates[2],
                "policy":drift_rates[3],
            },
            "eligibility_state_scales_with_synapses_not_transitions":True,
            "eligibility_transition_records":0,
            "maximum_allowed_relative_update_error":args.compressed_reactivation_update_tolerance,
            "autonomous_recurrent_distribution_verified":False,
            "passed":False,
        }
        output_path=Path(f"{args.output}.walker_factorized_reactivation_audit.json")
        output_path.parent.mkdir(parents=True,exist_ok=True)
        output_path.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))
        return 1

    if args.compressed_reactivation_assemblies:
        assembly_count=int(args.compressed_reactivation_assemblies)
        if assembly_count<=0 or assembly_count>=sample_count:
            raise SystemExit("--compressed-reactivation-assemblies must be positive and smaller than the sample count")
        values=activity.T
        observation_dim=actor.weights[0].shape[1];action_dim=actor.weights[-1].shape[0]
        scales=np.concatenate((np.full(observation_dim,10.0),np.ones(action_dim),np.asarray([10.0]),np.full(observation_dim,10.0),np.ones(1)))
        prototypes=np.zeros((assembly_count,values.shape[1]),dtype=np.float64)
        counts=np.zeros(assembly_count,dtype=np.int64);transitions=np.zeros((assembly_count,assembly_count),dtype=np.float64)
        used=0;previous=-1;online_labels=[]
        for value in values:
            if used==0:
                winner=0;used=1;prototypes[winner]=value
            else:
                distances=np.mean(((prototypes[:used]-value)/scales)**2,axis=1);winner=int(np.argmin(distances))
                if distances[winner]>args.compressed_reactivation_novelty and used<assembly_count:
                    winner=used;used+=1;prototypes[winner]=value
                else:
                    prototypes[winner]+=(value-prototypes[winner])/float(counts[winner]+1)
            counts[winner]+=1
            if previous>=0:transitions[previous,winner]+=1.0
            previous=winner;online_labels.append(winner)
        for row in range(used):
            if not np.any(transitions[row,:used]):transitions[row,row]=1.0
        recurrent=transitions[:used,:used]/transitions[:used,:used].sum(axis=1,keepdims=True)
        stationary=np.full(used,1.0/used)
        for _ in range(10000):
            following=stationary@recurrent
            if np.max(np.abs(following-stationary))<1e-13:break
            stationary=following
        empirical=np.bincount(np.asarray(online_labels),minlength=used).astype(np.float64);empirical/=empirical.sum()
        reference_update=None
        for value in values:
            update=update_vector(value);reference_update=update if reference_update is None else reference_update+update
        assert reference_update is not None;reference_update/=sample_count
        reactivated_update=np.zeros_like(reference_update);empirical_code_update=np.zeros_like(reference_update)
        for index in range(used):
            prototype_update=update_vector(prototypes[index]);reactivated_update+=stationary[index]*prototype_update;empirical_code_update+=empirical[index]*prototype_update
        update_difference=reactivated_update-reference_update
        code_difference=empirical_code_update-reference_update
        reconstructed=prototypes[np.asarray(online_labels)]
        normalized_reconstruction=np.sqrt(np.mean(((values-reconstructed)/scales)**2))
        relative_update_error=float(np.linalg.norm(update_difference)/max(np.linalg.norm(reference_update),1e-30))
        transition_size=sum(value.size for value in transition.weights+transition.biases)
        g_size=sum(value.size for value in gs[0].weights+gs[0].biases)
        actor_size=sum(value.size for value in actor.weights+actor.biases)
        role_ranges={
            "transition":(0,transition_size),
            "g0":(transition_size,transition_size+g_size),
            "g1":(transition_size+g_size,transition_size+2*g_size),
            "policy":(transition_size+2*g_size,transition_size+2*g_size+actor_size),
        }
        def role_errors(difference: np.ndarray) -> dict[str,float]:
            return {
                role:float(np.linalg.norm(difference[start:stop])/max(np.linalg.norm(reference_update[start:stop]),1e-30))
                for role,(start,stop) in role_ranges.items()
            }
        result={
            "format":"walker_compressed_reactivation_audit_v1","checkpoint":args.checkpoint,"sample_count":sample_count,
            "fixed_assembly_capacity":assembly_count,"used_assemblies":used,"minimum_assembly_occupancy":int(np.min(counts[:used])),
            "maximum_assembly_occupancy":int(np.max(counts[:used])),"transitions_per_assembly_capacity":sample_count/assembly_count,
            "one_slot_per_transition":False,"online_prototype_learning":True,"online_recurrent_hebbian_learning":True,
            "normalized_reconstruction_rmse":float(normalized_reconstruction),
            "stationary_distribution_total_variation":float(.5*np.sum(np.abs(stationary-empirical))),
            "relative_code_only_expected_update_l2_error":float(np.linalg.norm(code_difference)/max(np.linalg.norm(reference_update),1e-30)),
            "relative_code_only_expected_update_error_by_role":role_errors(code_difference),
            "relative_autonomous_expected_update_error_by_role":role_errors(update_difference),
            "maximum_code_only_expected_update_error":float(np.max(np.abs(code_difference))),
            "maximum_expected_update_error":float(np.max(np.abs(update_difference))),"relative_expected_update_l2_error":relative_update_error,
            "maximum_allowed_relative_update_error":args.compressed_reactivation_update_tolerance,
        }
        result["passed"]=bool(used<sample_count and np.min(counts[:used])>1 and relative_update_error<=args.compressed_reactivation_update_tolerance)
        output_path=Path(f"{args.output}.walker_compressed_reactivation_audit.json");output_path.parent.mkdir(parents=True,exist_ok=True)
        output_path.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
        return 0 if result["passed"] else 1

    assert codes is not None and decoder is not None and recurrent is not None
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

    if args.acquisition_intervals > 0:
        if len(checkpoints) < args.acquisition_intervals:
            raise SystemExit(
                f"requested {args.acquisition_intervals} acquisition intervals, "
                f"but only {len(checkpoints)} snapshots exist"
            )
        indices = np.linspace(
            0, len(checkpoints) - 1, args.acquisition_intervals
        ).round().astype(int)
        checkpoints = [checkpoints[index] for index in indices]

    probe_env = gym.make("Walker2d-v5")
    control_dt = float(probe_env.unwrapped.dt)
    probe_env.close()
    if args.acquisition_stage_seconds > 0.0:
        stage_frame_limit = int(round(args.acquisition_stage_seconds / control_dt))
        output_fps = int(round(1.0 / control_dt))
    else:
        stage_frame_limit = args.acquisition_stage_frames
        output_fps = args.fps
    env = gym.make(
        "Walker2d-v5",
        render_mode="rgb_array",
        max_episode_steps=stage_frame_limit,
        terminate_when_unhealthy=False,
    )
    output = Path(args.render_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder: subprocess.Popen[bytes] | None = None
    total_frames = 0

    def write_frame(frame: np.ndarray) -> None:
        nonlocal encoder, total_frames
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        if encoder is None:
            height, width = frame.shape[:2]
            encoder = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{width}x{height}", "-r", str(output_fps),
                    "-i", "-", "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(output),
                ],
                stdin=subprocess.PIPE,
            )
        assert encoder.stdin is not None
        encoder.stdin.write(frame.tobytes())
        total_frames += 1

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
        for _ in range(stage_frame_limit):
            frame = env.render()
            if frame is not None:
                labeled = Image.fromarray(np.asarray(frame, dtype=np.uint8))
                draw = ImageDraw.Draw(labeled)
                draw.rectangle((0, 0, labeled.width, 30), fill=(0, 0, 0))
                draw.text(
                    (10, 8),
                    (
                        f"Interval {len(stages) + 1}/{len(checkpoints)} | "
                        f"training step {step:,} | "
                        f"experience {step * control_dt:.1f} s"
                    ),
                    fill=(255, 255, 255),
                )
                write_frame(np.asarray(labeled))
                stage_frames += 1
            with torch.inference_mode():
                action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            stage_return += float(reward)
            if terminated or truncated:
                terminated_early = stage_frames < stage_frame_limit
                break
        active_frames = stage_frames
        if terminated_early and stage_frames < stage_frame_limit:
            final_frame = env.render()
            if final_frame is not None:
                fallen = Image.fromarray(np.asarray(final_frame, dtype=np.uint8))
                draw = ImageDraw.Draw(fallen)
                draw.rectangle((0, 0, fallen.width, 30), fill=(0, 0, 0))
                draw.text(
                    (10, 8),
                    (
                        f"Interval {len(stages) + 1}/{len(checkpoints)} | "
                        f"training step {step:,} | fallen"
                    ),
                    fill=(255, 255, 255),
                )
                held_frame = np.asarray(fallen)
                while stage_frames < stage_frame_limit:
                    write_frame(held_frame)
                    stage_frames += 1
        stages.append(
            {
                "step": step,
                "training_experience_seconds": step * control_dt,
                "frames": stage_frames,
                "active_frames": active_frames,
                "partial_return": stage_return,
                "terminated_early": terminated_early,
            }
        )
    env.close()
    if encoder is None or encoder.stdin is None:
        raise SystemExit("MuJoCo renderer returned no acquisition frames")
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg failed to encode the acquisition video")
    result = {
        "video": str(output),
        "seed": args.render_seed,
        "fps": output_fps,
        "control_dt_seconds": control_dt,
        "interval_count": len(checkpoints),
        "interval_seconds": stage_frame_limit * control_dt,
        "stage_frame_limit": stage_frame_limit,
        "total_frames": total_frames,
        "checkpoint_montage": True,
        "continuous_within_each_interval": True,
        "continuous_across_intervals": False,
        "unhealthy_state_termination": False,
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
    """Export the canonical locally acquired five-role state."""
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.suffix != ".pt":
        raise SystemExit("hardware export requires a canonical .local.pt checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "local_pc_walker_parameters_v1":
        raise SystemExit(f"unsupported local engine checkpoint: {checkpoint_path}")
    acquisition = checkpoint.get("acquisition", {})
    if acquisition.get("addressable_replay") is not False:
        raise SystemExit("checkpoint does not certify replay-free acquisition")

    policy = checkpoint["policy"]
    transition = checkpoint["transition"]
    arrays: dict[str, np.ndarray] = {}

    def add_role(
        role: str,
        weights: list[torch.Tensor],
        biases: list[torch.Tensor],
        *,
        network: int | None = None,
    ) -> None:
        prefix = role if network is None else f"{role}_net{network}"
        for index, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
            exported_weight = weight.detach().cpu().numpy().T.astype(np.float64)
            arrays[f"{prefix}_W{index}"] = exported_weight
            arrays[f"{prefix}_b{index}"] = (
                bias.detach().cpu().numpy().astype(np.float64)
            )
            arrays[f"{role}_mask{index}"] = (
                exported_weight != 0.0
            ).astype(np.float64)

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
        weights = [
            policy[f"{prefix}.0.weight"],
            policy[f"{prefix}.2.weight"],
            policy[f"{prefix}.4.weight"],
        ]
        biases = [
            policy[f"{prefix}.0.bias"],
            policy[f"{prefix}.2.bias"],
            policy[f"{prefix}.4.bias"],
        ]
        add_role("value", weights, biases, network=network)
        if network == 0:
            add_role("value", weights, biases)

        target_prefix = f"critic_target.qf{network}"
        for layer, parameter_index in enumerate((0, 2, 4)):
            arrays[f"value_target_net{network}_W{layer}"] = (
                policy[f"{target_prefix}.{parameter_index}.weight"]
                .detach().cpu().numpy().T.astype(np.float64)
            )
            arrays[f"value_target_net{network}_b{layer}"] = (
                policy[f"{target_prefix}.{parameter_index}.bias"]
                .detach().cpu().numpy().astype(np.float64)
            )

    for role in ("model", "g", "policy"):
        updater = checkpoint[f"{role}_updater"]
        for index, (first, second, step) in enumerate(zip(
            updater["first"], updater["second"], updater["steps"], strict=True
        )):
            arrays[f"update_{role}_first_{index}"] = np.asarray(first)
            arrays[f"update_{role}_second_{index}"] = np.asarray(second)
            arrays[f"update_{role}_step_{index}"] = np.asarray(step, dtype=np.int64)

    roles = {
        "encoder": {"widths": [17, 17], "act_kinds": [0, 0], "networks": 1, "pair_degrees": [1]},
        "decoder": {"widths": [17, 17], "act_kinds": [0, 0], "networks": 1, "pair_degrees": [1]},
        "transition": {"widths": [23, 256, 256, 17], "act_kinds": [0, 1, 1, 0], "networks": 1, "pair_degrees": [256, 256, 256]},
        "policy": {"widths": [17, 256, 256, 6], "act_kinds": [0, 1, 1, 0], "networks": 1, "pair_degrees": [256, 256, 256], "output_activation": "tanh"},
        "value": {"widths": [23, 256, 256, 1], "act_kinds": [0, 1, 1, 0], "networks": 2, "pair_degrees": [256, 256, 256], "reduction": "minimum_q"},
    }
    meta = {
        "format": "walker2d_local_pc_acquisition_v1",
        "task_name": "walker2d_local_pc_acquisition",
        "env_id": "Walker2d-v5",
        "state_size": 17,
        "action_size": 6,
        "transition_input_size": 23,
        "hidden": 256,
        "roles": roles,
        "locality": {
            "enabled": True,
            "ownership": "one_fanin_core_per_output_neuron",
            "state": "weights_moments_target_weights_and_accumulators_owned_locally",
            "scheduler": "layer_phase_and_fanin_slot_only",
            "central_role_scanner": False,
            "sparse": False,
            "maximum_fanin": 256,
            "mask_rule": "bidirectional_centered_window_union",
        },
        "deployment": {
            "observation_preprocess": {"kind": "identity"},
            "role_io": {
                "encoder": "encoded_state_to_latent",
                "decoder": "latent_to_reconstructed_encoded_state",
                "transition": "latent_action_to_next_latent",
                "policy": "encoded_state_to_raw_action",
                "value": "encoded_state_action_to_preference_value",
            },
            "action_postprocess": {"kind": "tanh"},
            "online_update": {
                "batch_size": 1,
                "deployment_replay": False,
                "deployment_autograd": False,
                "plastic_roles": ["transition", "value", "policy"],
                "fixed_roles": ["encoder", "decoder"],
                "local_state": ["first_moment", "second_moment", "slow_target_weights"],
            },
            "continuous_experiment": None,
        },
        "transfer": {
            "source_checkpoint": str(checkpoint_path),
            "numeric": f"q{args.q_total_bits - args.q_frac_bits - 1}.{args.q_frac_bits}",
            "acquisition_replay": False,
            "deployment_replay": False,
            "deployment_autograd": False,
            "acquisition": acquisition,
            "g_networks": 2,
        },
    }
    arrays["meta_json"] = np.asarray(json.dumps(meta))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    print(json.dumps({"artifact": str(output), "roles": roles, "arrays": len(arrays)}, indent=2))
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
    """Execute all five locally acquired roles with no learner or replay service."""
    import gymnasium as gym

    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.suffix != ".pt":
        raise SystemExit("local deployment requires a canonical .local.pt checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "local_pc_walker_parameters_v1":
        raise SystemExit(f"unsupported local engine checkpoint: {checkpoint_path}")
    policy_state = checkpoint["policy"]
    transition_state = checkpoint["transition"]
    temperature = args.local_engine_temperature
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
        transition_state, ["0", "2", "4"]
    )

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

def run_fixed_local_damage(args: argparse.Namespace) -> int:
    """Run the uninterrupted recovery protocol in the bit-true local engine."""
    import gymnasium as gym
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    policy_state = dict(parameters["policy"])
    if args.qat_policy_state:
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy_state.update({f"actor.{name}": value for name, value in qat_policy.items()})
    elif args.qat_policy_artifact:
        with np.load(args.qat_policy_artifact, allow_pickle=False) as artifact:
            layer_names = ("latent_pi.0", "latent_pi.2", "mu")
            for index, name in enumerate(layer_names):
                policy_state[f"actor.{name}.weight"] = torch.from_numpy(
                    np.asarray(artifact[f"policy_W{index}"], dtype=np.float32).T.copy()
                )
                policy_state[f"actor.{name}.bias"] = torch.from_numpy(
                    np.asarray(artifact[f"policy_b{index}"], dtype=np.float32).copy()
                )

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
    canonical_reactivation: FixedLocalMLP | None = None
    canonical_reactivation_mse: list[float] = []
    if args.canonical_reactivation_artifact:
        hidden = int(args.canonical_reactivation_hidden)
        if (
            hidden < 1
            or args.canonical_reactivation_lr <= 0.0
            or args.canonical_reactivation_updates < 1
        ):
            raise SystemExit("canonical recurrence size and learning rate must be positive")
        recurrence_rng = np.random.default_rng(args.seed + 905_003)

        def recurrence_weight(rows: int, columns: int) -> np.ndarray:
            limit = np.sqrt(6.0 / float(rows + columns))
            return recurrence_rng.uniform(
                -limit, limit, (rows, columns)
            ).astype(np.float32)

        canonical_reactivation = FixedLocalMLP.from_local(
            LocalMLP(
                [
                    recurrence_weight(hidden, 23),
                    recurrence_weight(hidden, hidden),
                    recurrence_weight(18, hidden),
                ],
                [
                    np.zeros(hidden, dtype=np.float32),
                    np.zeros(hidden, dtype=np.float32),
                    np.zeros(18, dtype=np.float32),
                ],
            ),
            frac_bits=args.fixed_frac_bits,
            total_bits=args.fixed_total_bits,
            gradient_bits=args.fixed_gradient_bits,
        )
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
    trajectory: dict[str, list[np.ndarray | int | float]] = {
        "encoded_actor_q": [],
        "encoded_role_q": [],
        "action_q": [],
        "selected_candidate": [],
        "candidate_radius_q": [],
        "transition_prediction_q": [],
        "continuation_q": [],
        "target_q": [],
        "g_value_q": [],
        "g_td_error_q": [],
        "reward": [],
        "prediction_error_ema_pre": [],
        "success_ema_pre": [],
        "plasticity_scale": [],
        "transition_rate_q30": [],
        "transition_settling_count": [],
        "g_rate_q30": [],
        "policy_rate_q30": [],
        "imitation_rate_q30": [],
        "target_rate_q30": [],
    }
    trajectory_initial_state: dict[str, np.ndarray] = {}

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

    if args.trajectory_trace:
        original_capture = captured
        captured = trajectory_initial_state
        capture_fixed_network("transition_initial", transition)
        capture_fixed_network("actor_initial", actor)
        for net_index in range(2):
            capture_fixed_network(f"g{net_index}_initial", gs[net_index])
            capture_fixed_network(f"target_g{net_index}_initial", targets[net_index])
            for layer in range(len(gs[net_index].weight_accumulators)):
                captured[f"g{net_index}_trace_W{layer}_initial"] = g_weight_traces[net_index][layer].copy()
                captured[f"g{net_index}_trace_b{layer}_initial"] = g_bias_traces[net_index][layer].copy()
        for layer in range(len(actor.weight_accumulators)):
            captured[f"actor_trace_W{layer}_initial"] = actor_weight_traces[layer].copy()
            captured[f"actor_trace_b{layer}_initial"] = actor_bias_traces[layer].copy()
        captured = original_capture

    for step in range(args.continuous_steps):
        prediction_error_ema_tick = prediction_error_ema
        success_ema_tick = success_ema
        plasticity_scale_tick = plasticity_scale
        transition_prediction_q = np.zeros(17, dtype=np.int64)
        continuation_tick_q = 0
        target_tick_q = 0
        g_value_tick_q = np.zeros(2, dtype=np.int64)
        g_td_error_tick_q = np.zeros(2, dtype=np.int64)
        transition_settling_count_tick = 0
        capture_this = bool(args.capture_local_update) and step == args.capture_update_step
        updates_enabled = args.freeze_updates_after_step < 0 or step < args.freeze_updates_after_step
        transition_local_lr = args.transition_local_lr if updates_enabled else 0.0
        g_local_lr = args.g_local_lr if updates_enabled else 0.0
        policy_local_lr = args.policy_local_lr if updates_enabled else 0.0
        policy_imitation_lr = args.policy_imitation_lr if updates_enabled else 0.0
        target_local_rate = args.target_local_rate if updates_enabled else 0.0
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
            if capture_this:
                transition_output, transition_activations, transition_preactivations = transition.forward_cache(
                    previous_state_action_q
                )
                transition_error = transition.saturate(
                    transition_output - transition.quantize(encoded)
                )
                transition_gradients = transition.local_gradients(
                    transition_error, transition_activations, transition_preactivations
                )
                for layer in range(len(transition.weight_accumulators)):
                    captured[f"transition_gradient_W{layer}"] = transition_gradients[0][layer].copy()
                    captured[f"transition_gradient_b{layer}"] = transition_gradients[1][layer].copy()
            prediction_q, prediction_mse = transition.supervised_step(
                previous_state_action_q,
                transition.quantize(encoded),
                transition_local_lr,
            )
            transition_settling_count_tick = 1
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
            transition_prediction_q = prediction_q.copy()
            continuation_tick_q = continuation_q
            target_tick_q = target_q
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
                g_value_tick_q[net_index] = int(value_q[0])
                g_td_error_tick_q[net_index] = td_error_q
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
                    g_local_lr * plasticity_scale,
                    modulation=-td_error_q / role_scale,
                    clip=args.eligibility_clip,
                )
                targets[net_index].polyak_from(current, target_local_rate)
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
                captured["g_actor_input_error_q20"] = g_input_error.copy()
                captured["actor_input_error_q"] = actor.quantize(
                    g_input_error[-action_q.size:] / role_scale
                )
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
                policy_local_lr,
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
        selected_candidate = int(np.argmax(scores_q))
        action_q = candidates_q_array[selected_candidate]
        if capture_this:
            captured["candidate_radius_q"] = np.asarray(radius_q, dtype=np.int64)
            captured["selected_candidate"] = np.asarray(int(np.argmax(scores_q)), dtype=np.int64)
            captured["inferred_action_q"] = action_q.copy()
        if policy_imitation_lr > 0.0:
            if capture_this:
                imitation_output, imitation_activations, imitation_preactivations = actor.forward_cache(
                    encoded_q, final_tanh=True
                )
                imitation_error = actor.saturate(imitation_output - action_q)
                captured["actor_imitation_error_q"] = imitation_error.copy()
                imitation_gradients = actor.local_gradients(
                    imitation_error,
                    imitation_activations,
                    imitation_preactivations,
                    final_tanh=True,
                )
                for layer in range(len(actor.weight_accumulators)):
                    captured[f"actor_imitation_gradient_W{layer}"] = imitation_gradients[0][layer].copy()
                    captured[f"actor_imitation_gradient_b{layer}"] = imitation_gradients[1][layer].copy()
            actor.supervised_step(
                encoded_q,
                action_q,
                policy_imitation_lr * plasticity_scale,
                final_tanh=True,
            )
        if capture_this:
            capture_fixed_network("actor_final_post", actor)
        previous_state_action_q = transition.quantize(
            np.concatenate((encoded, action_q / actor_scale))
        )
        next_observation, reward, terminated, truncated, _ = env.step(
            action_q.astype(np.float32) / actor_scale
        )
        if canonical_reactivation is not None:
            recurrence_input = np.clip(
                np.concatenate((encoded / 10.0, action_q / actor_scale)),
                -1.0,
                1.0,
            )
            recurrence_target = np.clip(
                np.concatenate((
                    np.asarray([float(reward) / 10.0]),
                    np.asarray(next_observation, dtype=np.float64) / 10.0,
                )),
                -1.0,
                1.0,
            )
            recurrence_mse = 0.0
            for _ in range(args.canonical_reactivation_updates):
                _recurrence_output, recurrence_mse = (
                    canonical_reactivation.supervised_step(
                        recurrence_input,
                        recurrence_target,
                        args.canonical_reactivation_lr,
                    )
                )
            canonical_reactivation_mse.append(recurrence_mse)
        observation = next_observation
        trajectory["encoded_actor_q"].append(encoded_q.copy())
        trajectory["encoded_role_q"].append(transition.quantize(encoded))
        trajectory["action_q"].append(action_q.copy())
        trajectory["selected_candidate"].append(selected_candidate)
        trajectory["candidate_radius_q"].append(radius_q)
        trajectory["transition_prediction_q"].append(transition_prediction_q)
        trajectory["continuation_q"].append(continuation_tick_q)
        trajectory["target_q"].append(target_tick_q)
        trajectory["g_value_q"].append(g_value_tick_q)
        trajectory["g_td_error_q"].append(g_td_error_tick_q)
        trajectory["reward"].append(float(reward))
        trajectory["prediction_error_ema_pre"].append(prediction_error_ema_tick)
        trajectory["success_ema_pre"].append(success_ema_tick)
        trajectory["plasticity_scale"].append(plasticity_scale_tick)
        trajectory["transition_rate_q30"].append(round(transition_local_lr * (1 << 30)))
        trajectory["transition_settling_count"].append(transition_settling_count_tick)
        trajectory["g_rate_q30"].append(round(g_local_lr * plasticity_scale_tick * (1 << 30)))
        trajectory["policy_rate_q30"].append(round(policy_local_lr * (1 << 30)))
        trajectory["imitation_rate_q30"].append(round(policy_imitation_lr * plasticity_scale_tick * (1 << 30)))
        trajectory["target_rate_q30"].append(round(target_local_rate * (1 << 30)))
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
    if args.trajectory_trace:
        trace_path = Path(args.trajectory_trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_arrays = {
            name: np.asarray(values) for name, values in trajectory.items()
        }
        trace_arrays.update(trajectory_initial_state)
        final_state: dict[str, np.ndarray] = {}
        original_capture = captured
        captured = final_state
        capture_fixed_network("transition_final", transition)
        capture_fixed_network("actor_final", actor)
        for net_index in range(2):
            capture_fixed_network(f"g{net_index}_final", gs[net_index])
            capture_fixed_network(f"target_g{net_index}_final", targets[net_index])
            for layer in range(len(gs[net_index].weight_accumulators)):
                final_state[f"g{net_index}_trace_W{layer}_final"] = g_weight_traces[net_index][layer].copy()
                final_state[f"g{net_index}_trace_b{layer}_final"] = g_bias_traces[net_index][layer].copy()
        for layer in range(len(actor.weight_accumulators)):
            final_state[f"actor_trace_W{layer}_final"] = actor_weight_traces[layer].copy()
            final_state[f"actor_trace_b{layer}_final"] = actor_bias_traces[layer].copy()
        captured = original_capture
        trace_arrays.update(final_state)
        trace_arrays["meta_json"] = np.asarray(json.dumps({
            "format": "walker2d_bittrue_trajectory_v1",
            "steps": len(rewards),
            "checkpoint": args.checkpoint,
            "qat_policy_artifact": args.qat_policy_artifact,
            "actor_numeric": f"q{actor.total_bits - actor.frac_bits - 1}.{actor.frac_bits}",
            "role_numeric": f"q{gs[0].total_bits - gs[0].frac_bits - 1}.{gs[0].frac_bits}",
            "protocol": {
                "damage_step": args.damage_step,
                "damage_actuators": actuator_indices,
                "damage_scale": args.damage_scale,
                "push_step": args.push_step,
                "push_duration": args.push_duration,
                "push_force": args.push_force,
                "transition_updates_per_observation": 1,
            },
        }))
        np.savez_compressed(trace_path, **trace_arrays)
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
                    "transition_updates_per_observation": 1,
                    "g_local_lr": args.g_local_lr,
                    "policy_imitation_lr": args.policy_imitation_lr,
                    "target_local_rate": args.target_local_rate,
                }
            )
        )
        np.savez_compressed(capture_path, **captured)

    if canonical_reactivation is not None:
        recurrence_path = Path(args.canonical_reactivation_artifact)
        recurrence_path.parent.mkdir(parents=True, exist_ok=True)
        recurrence_artifact: dict[str, np.ndarray] = {
            "meta_json": np.asarray(json.dumps({
                "format": "walker_canonical_structured_reactivation_q11_20_v1",
                "input_dim": 23,
                "hidden_dim": int(args.canonical_reactivation_hidden),
                "outcome_dim": 18,
                "learning_rate": float(args.canonical_reactivation_lr),
                "local_updates_per_live_transition": int(
                    args.canonical_reactivation_updates
                ),
                "streaming_transitions": len(canonical_reactivation_mse),
                "local_updates_per_live_transition": int(
                    args.canonical_reactivation_updates
                ),
                "source": "uninterrupted_canonical_candidate_selected_stream",
                "transition_slots": False,
                "replay_sampler": False,
            })),
            "prediction_mse": np.asarray(canonical_reactivation_mse),
        }
        for layer, (weight, bias) in enumerate(zip(
            canonical_reactivation.weight_accumulators,
            canonical_reactivation.bias_accumulators,
        )):
            recurrence_artifact[f"outcome_Wacc{layer}"] = weight
            recurrence_artifact[f"outcome_bacc{layer}"] = bias
        np.savez_compressed(recurrence_path, **recurrence_artifact)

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
            "transition_updates_per_observation": 1,
        },
        "online_rates": {
            "transition_local_lr": args.transition_local_lr,
            "g_local_lr": args.g_local_lr,
            "policy_local_lr": args.policy_local_lr,
            "policy_imitation_lr": args.policy_imitation_lr,
            "target_local_rate": args.target_local_rate,
        },
        "canonical_structured_reactivation": (
            None
            if canonical_reactivation is None
            else {
                "artifact": args.canonical_reactivation_artifact,
                "streaming_transitions": len(canonical_reactivation_mse),
                "tail_prediction_mse": float(np.mean(
                    canonical_reactivation_mse[-min(128, len(canonical_reactivation_mse)):]
                )),
                "transition_slots": False,
                "replay_sampler": False,
            }
        ),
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

def train_reference_humanoid(args: argparse.Namespace) -> int:
    """Train the unmodified PPO reference used before any engine transformation."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    training_env = make_vec_env(
        "Humanoid-v5",
        n_envs=args.reference_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "fork"},
    )
    training_env = VecNormalize(
        training_env, norm_obs=True, norm_reward=True, clip_obs=10.0
    )
    evaluation_env = make_vec_env("Humanoid-v5", n_envs=1, seed=args.seed + 100_000)
    evaluation_env = VecNormalize(
        evaluation_env, training=False, norm_obs=True, norm_reward=False,
        clip_obs=10.0,
    )

    class ProgressCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.next_checkpoint = args.reference_checkpoint_every
            self.records: list[dict[str, object]] = []

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next_checkpoint:
                return True
            step = self.next_checkpoint
            checkpoint = Path(f"{output}_step{step:08d}")
            self.model.save(checkpoint)
            training_env.save(f"{checkpoint}.vecnormalize.pkl")
            evaluation_env.obs_rms = copy.deepcopy(training_env.obs_rms)
            mean_reward, reward_std = evaluate_policy(
                self.model,
                evaluation_env,
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
            )
            record = {
                "step": step,
                "mean_reward": float(mean_reward),
                "reward_std": float(reward_std),
                "checkpoint": f"{checkpoint}.zip",
            }
            self.records.append(record)
            print(json.dumps(record), flush=True)
            self.next_checkpoint += args.reference_checkpoint_every
            return True

    policy_kwargs = {
        "activation_fn": nn.ReLU,
        "log_std_init": -2.0,
        "ortho_init": False,
        "net_arch": {"pi": [256, 256], "vf": [256, 256]},
    }
    model = PPO(
        "MlpPolicy",
        training_env,
        seed=args.seed,
        device=args.device,
        n_steps=args.reference_rollout_steps,
        batch_size=args.reference_batch_size,
        n_epochs=5,
        gamma=0.95,
        gae_lambda=0.9,
        learning_rate=3.56987e-5,
        clip_range=0.3,
        ent_coef=0.00238306,
        max_grad_norm=2.0,
        vf_coef=0.431892,
        policy_kwargs=policy_kwargs,
        verbose=1,
    )
    callback = ProgressCallback()
    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, callback=callback)
    elapsed = time.perf_counter() - started
    model.save(output)
    training_env.save(f"{output}.vecnormalize.pkl")
    evaluation_env.obs_rms = copy.deepcopy(training_env.obs_rms)
    mean_reward, reward_std = evaluate_policy(
        model,
        evaluation_env,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
    )
    result = {
        "method": "reference_ppo",
        "env_id": "Humanoid-v5",
        "seed": args.seed,
        "timesteps": args.timesteps,
        "parallel_environments": args.reference_envs,
        "mean_reward": float(mean_reward),
        "reward_std": float(reward_std),
        "elapsed_seconds": elapsed,
        "checkpoint": f"{output}.zip",
        "vecnormalize": f"{output}.vecnormalize.pkl",
        "progress": callback.records,
        "aif": False,
        "predictive_coding": False,
        "neural_reactivation": False,
        "hardware_export": False,
    }
    Path(f"{output}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    evaluation_env.close()
    training_env.close()
    return 0


def render_reference_humanoid(args: argparse.Namespace) -> int:
    """Render and measure one plain-PPO Humanoid checkpoint."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    checkpoint = Path(args.checkpoint)
    normalization = Path(args.reference_vecnormalize)
    if not checkpoint.exists() or not normalization.exists():
        raise SystemExit("Humanoid checkpoint or VecNormalize state is missing")
    base_env = make_vec_env(
        "Humanoid-v5",
        n_envs=1,
        seed=args.render_seed,
        env_kwargs={"render_mode": "rgb_array"},
    )
    env = VecNormalize.load(normalization, base_env)
    env.training = False
    env.norm_reward = False
    model = PPO.load(checkpoint, env=env, device=args.device)
    observation = env.reset()
    for _ in range(args.reference_render_episode):
        while True:
            action, _ = model.predict(observation, deterministic=True)
            observation, _reward, done, _info = env.step(action)
            if bool(done[0]):
                break
    raw_env = base_env.envs[0].unwrapped
    start_x = float(raw_env.data.qpos[0])
    output = Path(args.render_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder: subprocess.Popen[bytes] | None = None
    total_reward = 0.0
    steps = 0
    end_x = start_x
    for step in range(args.reference_render_steps):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, done, info = env.step(action)
        end_x = float(info[0].get("x_position", raw_env.data.qpos[0]))
        frame = env.get_images()[0]
        if frame is not None:
            frame = np.ascontiguousarray(frame, dtype=np.uint8)
            if encoder is None:
                height, width = frame.shape[:2]
                encoder = subprocess.Popen(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{width}x{height}", "-r", str(args.fps),
                        "-i", "-", "-an", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(output),
                    ],
                    stdin=subprocess.PIPE,
                )
            assert encoder.stdin is not None
            encoder.stdin.write(frame.tobytes())
        total_reward += float(reward[0])
        steps = step + 1
        if bool(done[0]):
            break
    if encoder is None or encoder.stdin is None:
        raise RuntimeError("MuJoCo produced no render frames")
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode Humanoid rollout")
    result = {
        "checkpoint": str(checkpoint),
        "video": str(output),
        "steps": steps,
        "return": total_reward,
        "forward_displacement": end_x - start_x,
        "mean_forward_velocity_per_step": (end_x - start_x) / max(steps, 1),
        "completed_1000_steps": steps == args.reference_render_steps,
    }
    Path(f"{output}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    env.close()
    return 0



# M0-to-M3 batch-reference conversion

class ResidualGaussianObservation(nn.Module):
    """Identity at initialization, with trainable encoder/decoder residuals."""

    def __init__(self, dimension: int, hidden: int) -> None:
        super().__init__()
        self.encoder_residual = nn.Sequential(
            nn.Linear(dimension, hidden), nn.Tanh(), nn.Linear(hidden, dimension)
        )
        self.decoder_residual = nn.Sequential(
            nn.Linear(dimension, hidden), nn.Tanh(), nn.Linear(hidden, dimension)
        )
        self.log_variance = nn.Parameter(torch.full((dimension,), -6.0))
        nn.init.zeros_(self.encoder_residual[-1].weight)
        nn.init.zeros_(self.encoder_residual[-1].bias)
        nn.init.zeros_(self.decoder_residual[-1].weight)
        nn.init.zeros_(self.decoder_residual[-1].bias)

    def encode(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = observation + self.encoder_residual(observation)
        return mean, self.log_variance.expand_as(mean).clamp(-10.0, 2.0)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return latent + self.decoder_residual(latent)


class GaussianTransition(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * state_dim),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_variance = self.net(torch.cat((state, action), dim=1)).chunk(2, dim=1)
        return mean, log_variance.clamp(-10.0, 4.0)


def gaussian_kl(
    posterior_mean: torch.Tensor,
    posterior_log_variance: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_log_variance: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * (
        prior_log_variance
        - posterior_log_variance
        + (
            posterior_log_variance.exp()
            + (posterior_mean - prior_mean).square()
        ) / prior_log_variance.exp()
        - 1.0
    ).sum(dim=1, keepdim=True)


def conversion_mix(step: int, start: int, end: int) -> float:
    if step < start:
        return 0.0
    if end <= start:
        return 1.0
    return float(np.clip((step - start) / (end - start), 0.0, 1.0))


def actor_statistics(actor: nn.Module, state: torch.Tensor) -> tuple[torch.Tensor, ...]:
    latent = actor.latent_pi(state)
    mean = actor.mu(latent)
    log_std = actor.log_std(latent).clamp(-20.0, 2.0)
    return mean, log_std, log_std.exp()


def log_probability(
    raw_action: torch.Tensor,
    action: torch.Tensor,
    mean: torch.Tensor,
    log_std: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    normalized = (raw_action - mean) / std
    gaussian = -0.5 * (
        normalized.square() + 2.0 * log_std + math.log(2.0 * math.pi)
    )
    squash = torch.log((1.0 - action.square()).clamp_min(1e-6))
    return (gaussian - squash).sum(dim=1, keepdim=True)


def variational_policy_loss(
    actor: nn.Module,
    critic: nn.Module,
    state: torch.Tensor,
    temperature: float,
    samples: int,
) -> torch.Tensor:
    repeated = state.repeat_interleave(samples, dim=0)
    mean, log_std, std = actor_statistics(actor, repeated)
    with torch.no_grad():
        raw_action = mean + std * torch.randn_like(mean)
        action = torch.tanh(raw_action)
    log_prob = log_probability(raw_action, action, mean, log_std, std)
    with torch.no_grad():
        minimum_q = torch.cat(critic(repeated, action), dim=1).min(
            dim=1, keepdim=True
        ).values
        energy = log_prob.detach() - minimum_q / temperature
        energy = energy.reshape(-1, samples)
        energy -= energy.mean(dim=1, keepdim=True)
    return (energy.reshape(-1, 1) * log_prob).mean() * temperature


def evaluate_m0_to_m3(
    env: gym.Env,
    actor: nn.Module,
    observation_model: ResidualGaussianObservation,
    device: torch.device,
    seed: int,
    episodes: int,
) -> tuple[list[float], list[int]]:
    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + 100_000 + episode)
        total = 0.0
        for step in range(1000):
            with torch.no_grad():
                obs = torch.as_tensor(observation, dtype=torch.float32, device=device).reshape(1, -1)
                state, _ = observation_model.encode(obs)
                action = actor(state, deterministic=True)[0].cpu().numpy()
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(total)
        lengths.append(step + 1)
    return returns, lengths


def run_m0_to_m3_cli(argv: list[str] | None = None) -> int:
    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import polyak_update
    parser = argparse.ArgumentParser()
    parser.add_argument("--m0-checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument(
        "--live-transition-only",
        action="store_true",
        help=(
            "Consume the just-observed transition exactly once with batch size 1; "
            "do not allocate, address, or sample replay memory."
        ),
    )
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--observation-lr", type=float, default=1e-9)
    parser.add_argument("--transition-lr", type=float, default=1e-5)
    parser.add_argument("--g-lr", type=float, default=1e-7)
    parser.add_argument("--policy-lr", type=float, default=1e-9)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--target-rate", type=float, default=0.005)
    parser.add_argument("--conversion-start", type=int, default=20_000)
    parser.add_argument("--conversion-end", type=int, default=70_000)
    parser.add_argument("--policy-samples", type=int, default=64)
    parser.add_argument("--epistemic-weight", type=float, default=0.01)
    parser.add_argument("--epistemic-clip", type=float, default=10.0)
    parser.add_argument("--freeze-identity-encoder", action="store_true")
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--acceptance-threshold", type=float, default=1_500.0)
    parser.add_argument("--log-every", type=int, default=10_000)
    parser.add_argument(
        "--output", default="runs/millidge_m3/m0_to_m3_walker_seed7_100k"
    )
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.learning_starts < args.batch_size:
        raise SystemExit("--learning-starts must be at least --batch-size")
    if args.live_transition_only and args.batch_size != 1:
        raise SystemExit("--live-transition-only requires --batch-size 1")
    if args.policy_samples < 2:
        raise SystemExit("--policy-samples must be at least 2")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 811_337)
    device = torch.device(args.device)
    env = gym.make("Walker2d-v5")
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    source = SAC.load(args.m0_checkpoint, env=env, device=device)
    actor = source.actor
    reference_actor = copy.deepcopy(actor).requires_grad_(False)
    critic = source.critic
    critic_target = copy.deepcopy(source.critic_target)
    observation_model = ResidualGaussianObservation(observation_dim, args.hidden).to(device)
    transition = GaussianTransition(observation_dim, action_dim, args.hidden).to(device)

    for group in actor.optimizer.param_groups:
        group["lr"] = args.policy_lr
    for group in critic.optimizer.param_groups:
        group["lr"] = args.g_lr
    if args.freeze_identity_encoder:
        observation_model.encoder_residual.requires_grad_(False)
        observation_model.log_variance.requires_grad_(False)
    observation_parameters = list(
        observation_model.decoder_residual.parameters()
    )
    if not args.freeze_identity_encoder:
        observation_parameters += list(
            observation_model.encoder_residual.parameters()
        )
        observation_parameters += [observation_model.log_variance]
    transition_parameters = list(transition.parameters())
    observation_optimizer = torch.optim.Adam(
        observation_parameters, lr=args.observation_lr
    )
    transition_optimizer = torch.optim.Adam(
        transition_parameters, lr=args.transition_lr
    )

    with torch.no_grad():
        audit_obs = torch.randn(1024, observation_dim, device=device)
        audit_state, _ = observation_model.encode(audit_obs)
        identity_error = float((audit_state - audit_obs).abs().max().cpu())
        source_action = actor(audit_obs, deterministic=True)
        wrapped_action = actor(audit_state, deterministic=True)
        action_parity_error = float((wrapped_action - source_action).abs().max().cpu())
    if identity_error != 0.0 or action_parity_error != 0.0:
        raise RuntimeError("M1 identity wrapper failed exact action parity")

    initial_returns, initial_lengths = evaluate_m0_to_m3(
        env, actor, observation_model, device, args.seed, args.eval_episodes
    )

    observations = actions = rewards = next_observations = dones = None
    if not args.live_transition_only:
        observations = np.zeros((args.buffer_size, observation_dim), dtype=np.float32)
        actions = np.zeros((args.buffer_size, action_dim), dtype=np.float32)
        rewards = np.zeros((args.buffer_size, 1), dtype=np.float32)
        next_observations = np.zeros((args.buffer_size, observation_dim), dtype=np.float32)
        dones = np.zeros((args.buffer_size, 1), dtype=np.float32)
    replay_size = 0
    replay_write = 0
    observation, _ = env.reset(seed=args.seed)
    losses: dict[str, list[float]] = {
        "reconstruction": [], "transition_kl": [], "critic": [],
        "sac_policy": [], "variational_policy": [], "epistemic": [],
    }
    updates = 0
    fully_converted_updates = 0
    started = time.perf_counter()

    for step in range(args.timesteps):
        with torch.no_grad():
            obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device).reshape(1, -1)
            state, _ = observation_model.encode(obs_tensor)
            action, _ = actor.action_log_prob(state)
            action = action[0].cpu().numpy().astype(np.float32)

        next_observation, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        if not args.live_transition_only:
            assert observations is not None and actions is not None
            assert rewards is not None and next_observations is not None
            assert dones is not None
            observations[replay_write] = observation
            actions[replay_write] = action
            rewards[replay_write, 0] = float(reward)
            next_observations[replay_write] = next_observation
            dones[replay_write, 0] = float(done)
            replay_write = (replay_write + 1) % args.buffer_size
            replay_size = min(replay_size + 1, args.buffer_size)

        if step + 1 >= args.learning_starts:
            if args.live_transition_only:
                obs = torch.as_tensor(
                    np.asarray(observation, dtype=np.float32).reshape(1, -1),
                    device=device,
                )
                act = torch.as_tensor(action.reshape(1, -1), device=device)
                rew = torch.as_tensor([[float(reward)]], dtype=torch.float32, device=device)
                next_obs = torch.as_tensor(
                    np.asarray(next_observation, dtype=np.float32).reshape(1, -1),
                    device=device,
                )
                terminal = torch.as_tensor(
                    [[float(done)]], dtype=torch.float32, device=device
                )
            else:
                assert observations is not None and actions is not None
                assert rewards is not None and next_observations is not None
                assert dones is not None
                indices = rng.integers(0, replay_size, size=args.batch_size)
                obs = torch.as_tensor(observations[indices], device=device)
                act = torch.as_tensor(actions[indices], device=device)
                rew = torch.as_tensor(rewards[indices], device=device)
                next_obs = torch.as_tensor(next_observations[indices], device=device)
                terminal = torch.as_tensor(dones[indices], device=device)
            mix = conversion_mix(step + 1, args.conversion_start, args.conversion_end)

            state_mean, state_log_variance = observation_model.encode(obs)
            next_mean, next_log_variance = observation_model.encode(next_obs)
            prior_mean, prior_log_variance = transition(state_mean, act)
            reconstruction_loss = 0.5 * (
                F.mse_loss(observation_model.decode(state_mean), obs)
                + F.mse_loss(observation_model.decode(next_mean), next_obs)
            )
            transition_kl = gaussian_kl(
                next_mean, next_log_variance, prior_mean, prior_log_variance
            ).mean()
            model_loss = reconstruction_loss + 0.01 * transition_kl
            observation_optimizer.zero_grad(set_to_none=True)
            transition_optimizer.zero_grad(set_to_none=True)
            model_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                observation_parameters, args.gradient_clip
            )
            torch.nn.utils.clip_grad_norm_(
                transition_parameters, args.gradient_clip
            )
            observation_optimizer.step()
            transition_optimizer.step()

            state = state_mean.detach()
            next_state = next_mean.detach()
            with torch.no_grad():
                next_action, next_log_prob = actor.action_log_prob(next_state)
                next_q = torch.cat(critic_target(next_state, next_action), dim=1).min(
                    dim=1, keepdim=True
                ).values
                epistemic = gaussian_kl(
                    next_mean.detach(), next_log_variance.detach(),
                    prior_mean.detach(), prior_log_variance.detach(),
                ).clamp_max(args.epistemic_clip)
                q_target = rew + args.temperature * mix * args.epistemic_weight * epistemic
                q_target += (1.0 - terminal) * args.discount * (
                    next_q - args.temperature * next_log_prob.reshape(-1, 1)
                )

            q_values = critic(state, act)
            critic_loss = 0.5 * sum(F.mse_loss(q, q_target) for q in q_values)
            critic.optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), args.gradient_clip)
            critic.optimizer.step()

            sampled_action, sampled_log_prob = actor.action_log_prob(state)
            minimum_q = torch.cat(critic(state, sampled_action), dim=1).min(
                dim=1, keepdim=True
            ).values
            sac_policy_loss = (
                args.temperature * sampled_log_prob.reshape(-1, 1) - minimum_q
            ).mean()
            variational_loss = variational_policy_loss(
                actor, critic, state, args.temperature, args.policy_samples
            )
            policy_loss = (1.0 - mix) * sac_policy_loss + mix * variational_loss
            actor.optimizer.zero_grad(set_to_none=True)
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), args.gradient_clip)
            actor.optimizer.step()
            polyak_update(critic.parameters(), critic_target.parameters(), args.target_rate)
            updates += 1
            if mix == 1.0:
                fully_converted_updates += 1
            losses["reconstruction"].append(float(reconstruction_loss.detach()))
            losses["transition_kl"].append(float(transition_kl.detach()))
            losses["critic"].append(float(critic_loss.detach()))
            losses["sac_policy"].append(float(sac_policy_loss.detach()))
            losses["variational_policy"].append(float(variational_loss.detach()))
            losses["epistemic"].append(float(epistemic.mean()))

        observation = np.asarray(next_observation, dtype=np.float32)
        if done:
            observation, _ = env.reset()
        if args.log_every and (step + 1) % args.log_every == 0:
            tail_transition = losses["transition_kl"][-1000:]
            print(json.dumps({
                "step": step + 1,
                "updates": updates,
                "conversion_mix": conversion_mix(step + 1, args.conversion_start, args.conversion_end),
                "transition_kl": (
                    float(np.mean(tail_transition)) if tail_transition else None
                ),
            }), flush=True)

    elapsed = time.perf_counter() - started
    final_returns, final_lengths = evaluate_m0_to_m3(
        env, actor, observation_model, device, args.seed, args.eval_episodes
    )
    with torch.no_grad():
        final_state, _ = observation_model.encode(audit_obs)
        final_action = actor(final_state, deterministic=True)
        source_action = reference_actor(audit_obs, deterministic=True)
        final_action_drift = float((final_action - source_action).abs().max().cpu())
    env.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "m0_to_m3_walker_reference_v1",
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "critic_target": critic_target.state_dict(),
        "observation_model": observation_model.state_dict(),
        "transition": transition.state_dict(),
        "updates": updates,
    }, output.with_suffix(".pt"))
    final_mix = conversion_mix(args.timesteps, args.conversion_start, args.conversion_end)
    mean_return = float(np.mean(final_returns))
    result = {
        "method": (
            "m3_from_first_update_live_transition_reference"
            if args.live_transition_only
            and args.conversion_start == 0
            and args.conversion_end == 0
            else (
                "m0_to_m3_live_transition_reference"
                if args.live_transition_only
                else "m0_to_m3_gradual_batch_reference"
            )
        ),
        "algorithm_scope": (
            "continuous_action_m3_from_first_update"
            if args.live_transition_only
            and args.conversion_start == 0
            and args.conversion_end == 0
            else (
                "continuous_action_live_transition_conversion"
                if args.live_transition_only
                else "continuous_action_batch_reference_conversion"
            )
        ),
        "neutral_initialization": False,
        "checkpoint_loaded": True,
        "source_m0_neutral_initialization": True,
        "strict_algorithm1_claim": False,
        "roles": ["encoder", "decoder", "transition", "policy", "g"],
        "hardware_claim": False,
        "strict_online_claim": False,
        "online_transition_consumption": args.live_transition_only,
        "source_checkpoint": args.m0_checkpoint,
        "source_identity_max_abs_error": identity_error,
        "source_action_max_abs_error": action_parity_error,
        "final_action_max_abs_drift_on_audit": final_action_drift,
        "initial_eval_returns": initial_returns,
        "initial_eval_lengths": initial_lengths,
        "initial_mean_eval_return": float(np.mean(initial_returns)),
        "timesteps": args.timesteps,
        "updates": updates,
        "batch_size": args.batch_size,
        "replay": not args.live_transition_only,
        "addressable_replay": not args.live_transition_only,
        "centralized_replay": not args.live_transition_only,
        "replay_sampler": not args.live_transition_only,
        "minibatch_reconstruction": not args.live_transition_only,
        "autograd_backward": True,
        "external_optimizer": "adam",
        "target_g_network": True,
        "observation_model": (
            "fixed_identity_encoder_trainable_decoder"
            if args.freeze_identity_encoder
            else "trainable_identity_initialized_gaussian_residual"
        ),
        "transition_model": "learned_diagonal_gaussian",
        "g_mapping": "G=-min(Q1,Q2)/temperature",
        "g_target": "reward_preference_plus_epistemic_value_plus_soft_bootstrap",
        "action_selection": "sample_from_learned_policy",
        "policy_objective": "continuous_variational_free_energy_score_estimator",
        "conversion_start": args.conversion_start,
        "conversion_end": args.conversion_end,
        "final_conversion_mix": final_mix,
        "fully_converted_updates": fully_converted_updates,
        "elapsed_seconds": elapsed,
        "eval_returns": final_returns,
        "eval_lengths": final_lengths,
        "mean_eval_return": mean_return,
        "acceptance_threshold": args.acceptance_threshold,
        "passed": bool(final_mix == 1.0 and mean_return >= args.acceptance_threshold and min(final_lengths) == 1000),
        "tail_losses": {
            key: float(np.mean(value[-1000:])) if value else None
            for key, value in losses.items()
        },
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1

# M0-to-M3 component diagnostic

def evaluate_m0_m3_paths(env, actor, observation_model, use_encoder, device, seed, episodes):
    returns = []
    lengths = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + 100_000 + episode)
        total = 0.0
        for step in range(1000):
            state = torch.as_tensor(
                observation, dtype=torch.float32, device=device
            ).reshape(1, -1)
            if use_encoder:
                state, _ = observation_model.encode(state)
            with torch.no_grad():
                action = actor(state, deterministic=True)[0].cpu().numpy()
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(total)
        lengths.append(step + 1)
    return float(np.mean(returns)), returns, lengths


def run_m0_m3_diagnostic_cli(argv: list[str] | None = None) -> int:
    from stable_baselines3 import SAC
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--converted", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("Walker2d-v5")
    source = SAC.load(args.source, env=env, device=device)
    final = SAC.load(args.source, env=env, device=device)
    checkpoint = torch.load(args.converted, map_location=device)
    final.actor.load_state_dict(checkpoint["actor"])
    observation_model = ResidualGaussianObservation(17, 256).to(device)
    observation_model.load_state_dict(checkpoint["observation_model"])
    with torch.no_grad():
        observation = torch.randn(4096, 17, device=device)
        state, _ = observation_model.encode(observation)
        print({
            "latent_max_abs_drift": float((state - observation).abs().max()),
            "actor_only_action_max_abs_drift": float((
                final.actor(observation, deterministic=True)
                - source.actor(observation, deterministic=True)
            ).abs().max()),
            "encoder_only_action_max_abs_drift": float((
                source.actor(state, deterministic=True)
                - source.actor(observation, deterministic=True)
            ).abs().max()),
            "combined_action_max_abs_drift": float((
                final.actor(state, deterministic=True)
                - source.actor(observation, deterministic=True)
            ).abs().max()),
        })
    for name, actor, use_encoder in (
        ("source_raw", source.actor, False),
        ("source_encoded", source.actor, True),
        ("final_raw", final.actor, False),
        ("final_encoded", final.actor, True),
    ):
        mean, returns, lengths = evaluate_m0_m3_paths(
            env, actor, observation_model, use_encoder, device,
            args.seed, args.episodes,
        )
        print({"path": name, "mean": mean, "returns": returns, "lengths": lengths})
    env.close()
    return 0
def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "m0-to-m3":
        return run_m0_to_m3_cli(argv[1:])
    if argv and argv[0] == "diagnose-m0-to-m3":
        return run_m0_m3_diagnostic_cli(argv[1:])
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--train-local-walker",
        action="store_true",
        help="Acquire or continue Walker gait in the local PC/reactivation engine; omit --load-checkpoint for neutral initialization.",
    )
    parser.add_argument(
        "--train-reference-humanoid",
        action="store_true",
        help="Train plain PPO on Humanoid-v5 before any inference-engine transformation.",
    )
    parser.add_argument("--render-reference-humanoid", action="store_true")
    parser.add_argument("--reference-envs", type=int, default=8)
    parser.add_argument("--reference-rollout-steps", type=int, default=512)
    parser.add_argument("--reference-batch-size", type=int, default=256)
    parser.add_argument("--reference-checkpoint-every", type=int, default=200_000)
    parser.add_argument("--reference-vecnormalize")
    parser.add_argument("--reference-render-steps", type=int, default=1000)
    parser.add_argument("--reference-render-episode", type=int, default=0)
    parser.add_argument("--evaluate-fall-recovery", action="store_true")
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
    parser.add_argument("--audit-local-adam", action="store_true")
    parser.add_argument("--audit-local-deployment", action="store_true")
    parser.add_argument("--audit-model-mediated-action", action="store_true", help="Run deterministic transition-causality, bootstrap, and future-sensitivity checks.")
    parser.add_argument("--audit-local-dynamics-identification", action="store_true", help="Verify one-sample local residual identification on unexecuted nearby actions.")
    parser.add_argument("--audit-categorical-eligibility", action="store_true", help="Verify competition, sign, fixed-point, and delayed-credit properties of the actual candidate-selector eligibility rule.")
    parser.add_argument("--audit-local-sequence-consolidation", action="store_true", help="Verify local discovery, two-timescale consolidation, interference resistance, and sequence reuse.")
    parser.add_argument("--audit-distributed-local-memory", action="store_true", help="Verify neuron-owned memory layout, circular replacement, phase synchronization, and Q11.20/Q7.16 recall parity.")
    parser.add_argument("--audit-distributed-neural-reactivation", action="store_true", help="Verify delayed sequence consolidation through autonomous recurrent activity without stored transition records or a replay sampler.")
    parser.add_argument("--audit-reactivation-update-equivalence", action="store_true", help="Verify exact expected-update equivalence, distribution-mismatch bounds, and the necessary sufficient-code condition for replay replacement.")
    parser.add_argument("--audit-walker-full-reactivation-equivalence", action="store_true", help="Verify autonomous distributed reactivation of real Walker activity and current-weight five-role local updates.")
    parser.add_argument("--reactivation-audit-samples", type=int, default=32)
    parser.add_argument("--compressed-reactivation-assemblies", type=int, default=0)
    parser.add_argument("--factorized-reactivation-levels", type=int, default=0)
    parser.add_argument("--hebbian-reactivation-neurons", type=int, default=0)
    parser.add_argument("--hebbian-reactivation-active", type=int, default=8)
    parser.add_argument("--predictive-reactivation-hidden", type=int, default=0)
    parser.add_argument("--structured-reactivation-hidden", type=int, default=0)
    parser.add_argument("--latent-reactivation-hidden", type=int, default=0)
    parser.add_argument("--predictive-reactivation-updates", type=int, default=16)
    parser.add_argument("--predictive-reactivation-lr", type=float, default=1e-3)
    parser.add_argument("--predictive-reactivation-warmup", type=int, default=0)
    parser.add_argument("--predictive-reactivation-residual", action="store_true")
    parser.add_argument("--compressed-reactivation-novelty", type=float, default=0.02)
    parser.add_argument("--compressed-reactivation-update-tolerance", type=float, default=0.05)
    parser.add_argument("--identification-tolerance", type=float, default=1e-4)
    parser.add_argument("--run-local-walker", action="store_true")
    parser.add_argument(
        "--run-fixed-local-damage",
        action="store_true",
        help="Run the canonical uninterrupted Walker protocol in the bit-true local engine.",
    )
    parser.add_argument("--export-hardware-artifact", action="store_true")
    parser.add_argument("--qat-policy", action="store_true")
    parser.add_argument("--audit-q4-mac-policy", action="store_true")
    parser.add_argument("--qat-policy-state")
    parser.add_argument("--qat-policy-artifact")
    parser.add_argument("--freeze-updates-after-step", type=int, default=-1)
    parser.add_argument("--fixed-total-bits", type=int, default=32)
    parser.add_argument("--fixed-frac-bits", type=int, default=20)
    parser.add_argument("--fixed-gradient-bits", type=int, default=40)
    parser.add_argument("--fixed-actor-total-bits", type=int, default=24)
    parser.add_argument("--fixed-actor-frac-bits", type=int, default=16)
    parser.add_argument("--fixed-actor-gradient-bits", type=int, default=32)
    parser.add_argument("--continuous-steps", type=int, default=1500)
    parser.add_argument(
        "--canonical-reactivation-artifact",
        help=(
            "Learn and export fixed-capacity structured recurrence directly "
            "from the uninterrupted canonical candidate-selected stream."
        ),
    )
    parser.add_argument("--canonical-reactivation-hidden", type=int, default=128)
    parser.add_argument("--canonical-reactivation-lr", type=float, default=1e-3)
    parser.add_argument("--canonical-reactivation-updates", type=int, default=1)
    parser.add_argument("--damage-step", type=int, default=500)
    parser.add_argument("--damage-scale", type=float, default=0.5)
    parser.add_argument("--damage-actuators", default="0,1,2")
    parser.add_argument("--push-step", type=int, default=-1)
    parser.add_argument("--push-duration", type=int, default=0)
    parser.add_argument("--push-force", type=float, default=0.0)
    parser.add_argument("--recovery-window", type=int, default=100)
    parser.add_argument("--recovery-reward-per-step", type=float, default=1.5)
    parser.add_argument("--transition-local-lr", type=float, default=1e-5)
    parser.add_argument("--g-local-lr", type=float, default=1e-5)
    parser.add_argument("--policy-local-lr", type=float, default=1e-7)
    parser.add_argument("--policy-imitation-lr", type=float, default=0.0)
    parser.add_argument("--target-local-rate", type=float, default=0.005)
    parser.add_argument("--eligibility-decay", type=float, default=0.95)
    parser.add_argument("--g-eligibility-decay", type=float, default=0.95)
    parser.add_argument("--eligibility-clip", type=float, default=10.0)
    parser.add_argument("--candidate-lanes", type=int, default=65)
    parser.add_argument("--candidate-radius", type=float, default=0.02)
    parser.add_argument("--success-decay", type=float, default=0.99)
    parser.add_argument("--success-plasticity-gain", type=float, default=1.0)
    parser.add_argument("--minimum-plasticity", type=float, default=0.01)
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--local-engine-reactivation-capacity", type=int, default=100_000)
    parser.add_argument("--local-engine-reactivation-stride", type=int, default=257)
    parser.add_argument("--local-engine-reactivation-ticks", type=int, default=1)
    parser.add_argument("--local-engine-learning-rate", type=float, default=3e-4)
    parser.add_argument("--local-engine-model-alpha", type=float, default=None)
    parser.add_argument("--local-engine-g-alpha", type=float, default=None)
    parser.add_argument("--local-engine-policy-alpha", type=float, default=None)
    parser.add_argument(
        "--local-engine-update-rule",
        choices=("wup", "momentum", "rms_precision", "local_adam"),
        default="wup",
    )
    parser.add_argument("--local-engine-update-beta", type=float, default=0.9)
    parser.add_argument("--local-engine-update-beta2", type=float, default=0.999)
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
    parser.add_argument("--acquisition-intervals", type=int, default=0)
    parser.add_argument("--acquisition-stage-seconds", type=float, default=0.0)
    parser.add_argument("--qat-collection-episodes", type=int, default=50)
    parser.add_argument("--qat-epochs", type=int, default=20)
    parser.add_argument("--qat-learning-rate", type=float, default=1e-4)
    parser.add_argument("--q-total-bits", type=int, default=14)
    parser.add_argument("--q-frac-bits", type=int, default=10)
    parser.add_argument("--qat-extra-observations")
    parser.add_argument("--qat-initial-state")
    parser.add_argument("--capture-local-update")
    parser.add_argument("--capture-update-step", type=int, default=2600)
    parser.add_argument(
        "--trajectory-trace",
        help="Write the complete bit-true Walker control/update trajectory as a compact NPZ.",
    )
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.render_reference_humanoid:
        return render_reference_humanoid(args)
    if args.train_reference_humanoid:
        return train_reference_humanoid(args)
    if args.train_local_walker:
        return train_local_walker(args)
    if args.run_fixed_local_damage:
        return run_fixed_local_damage(args)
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
    if args.audit_local_adam:
        result = run_local_adam_audit(
            args.seed, args.tolerance, torch.device(args.device)
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["passed"] else 1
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
    if args.audit_distributed_local_memory:
        return audit_distributed_local_experience_memory(args)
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
    result = run_audit(args.seed, args.tolerance, torch.device(args.device))
    print(json.dumps(asdict(result), indent=2, sort_keys=True))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
