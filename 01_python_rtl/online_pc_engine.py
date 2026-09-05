#!/usr/bin/env python3
"""Hardware-shaped online predictive-coding engine reference.

This module is the software-first target described in ONLINE_ENGINE_HANDOFF.md.
It deliberately wraps PCNetNLayer instead of creating a second simulator:
query, inference, and learning are all the same tick substrate with different
rates and clamp conditions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from pc_network import PCNetNLayer


DEFAULT_K_LUT = (2, 3, 2)
DEFAULT_ACT_LUT = ("linear", "relu", "linear")


@dataclass(frozen=True)
class OnlinePCOp:
    """One streaming engine operation.

    The operation describes hardware-facing controls for one or more ticks:
    boundary clamps, optional boundary vectors, and local update rates. Keeping
    this small is intentional; higher-level RL loops should compile down to
    sequences of these operations rather than becoming part of the substrate.
    """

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
    """Streaming online PC engine backed by PCNetNLayer."""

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
