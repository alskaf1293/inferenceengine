"""Predictive-coding network and streaming inference-engine reference.

RTL-faithful arbitrary-depth predictive-coding reference used by the online
engine and artifact replay path. This module also owns the small streaming
operation wrapper that drives the same PCNetNLayer tick substrate.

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

from dataclasses import dataclass
import numpy as np
from typing import Optional, Sequence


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
