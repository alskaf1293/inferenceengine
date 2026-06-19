#!/usr/bin/env python3
"""Hardware-shaped online predictive-coding engine reference.

This module is the software-first target described in ONLINE_ENGINE_HANDOFF.md.
It deliberately wraps PCNetNLayer instead of creating a second simulator:
query, inference, and learning are all the same tick substrate with different
rates and clamp conditions.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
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


def deterministic_ops(suite: str) -> list[OnlinePCOp]:
    query = OnlinePCOp(
        name="query",
        ticks=5,
        alpha=0.0,
        gamma=0.1,
        top=(0.25, -0.5),
        clamp_top=True,
        clamp_bottom=False,
        reset_state=True,
    )
    learn = OnlinePCOp(
        name="learn",
        ticks=5,
        alpha=0.05,
        gamma=0.1,
        top=(0.25, -0.5),
        bottom=(0.4, -0.2),
        clamp_top=True,
        clamp_bottom=True,
        reset_state=True,
    )
    alternating = [
        OnlinePCOp("query_a", 3, 0.0, 0.1, top=(0.25, -0.5), clamp_top=True, reset_state=True),
        OnlinePCOp("learn_a", 3, 0.05, 0.1, top=(0.25, -0.5), bottom=(0.4, -0.2), clamp_top=True, clamp_bottom=True),
        OnlinePCOp("query_b", 3, 0.0, 0.1, top=(-0.1, 0.35), clamp_top=True),
        OnlinePCOp("learn_b", 3, 0.05, 0.1, top=(-0.1, 0.35), bottom=(-0.3, 0.15), clamp_top=True, clamp_bottom=True),
        OnlinePCOp("query_after_learn", 3, 0.0, 0.1, top=(0.25, -0.5), clamp_top=True),
    ]
    suites = {
        "query-only": [query],
        "clamped-learn": [learn],
        "alternating": alternating,
    }
    if suite not in suites:
        raise ValueError(f"unknown suite '{suite}'")
    return suites[suite]


def run_deterministic_trace(suite: str) -> list[dict[str, object]]:
    engine = OnlinePCEngine(gen_k_lut=DEFAULT_K_LUT)
    return engine.run_ops(deterministic_ops(suite))


def write_trace_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty trace")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic online PC engine traces.")
    parser.add_argument("--suite", choices=["query-only", "clamped-learn", "alternating", "all"], default="all")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/online_engine"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suites = ["query-only", "clamped-learn", "alternating"] if args.suite == "all" else [args.suite]
    for suite in suites:
        rows = run_deterministic_trace(suite)
        out_path = args.out_dir / f"{suite}.csv"
        write_trace_csv(out_path, rows)
        final = rows[-1]
        print(f"{suite}: rows={len(rows)} final_out={[final['out_0'], final['out_1']]} csv={out_path}")


if __name__ == "__main__":
    main()
