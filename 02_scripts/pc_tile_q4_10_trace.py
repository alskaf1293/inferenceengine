#!/usr/bin/env python3
"""Reference trace for the rewrapped Q4.10 PC tile schedule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
Q_BITS = 14
FRAC_BITS = 10
Q_MIN = -(1 << (Q_BITS - 1))
Q_MAX = (1 << (Q_BITS - 1)) - 1
Q_ONE = 1 << FRAC_BITS


def q_sat(value: int) -> int:
    return max(Q_MIN, min(Q_MAX, int(value)))


def q_add(a: int, b: int) -> int:
    return q_sat(a + b)


def q_sub(a: int, b: int) -> int:
    return q_sat(a - b)


def q_mul(a: int, b: int) -> int:
    product = int(a) * int(b)
    rounded = product + (1 << (FRAC_BITS - 1)) if product >= 0 else product - (1 << (FRAC_BITS - 1))
    return q_sat(rounded >> FRAC_BITS)


def q4_10_int(value: float) -> int:
    return q_sat(int(np.rint(float(value) * Q_ONE)))


def q_relu(value: int) -> int:
    return 0 if value < 0 else value


def q_relu_prime(value: int) -> int:
    return 0 if value <= 0 else Q_ONE


def act(value: int, act_kind: int) -> int:
    return q_relu(value) if act_kind == 1 else value


def act_prime(value: int, act_kind: int) -> int:
    return q_relu_prime(value) if act_kind == 1 else Q_ONE


def layer_shapes(kernel: str, hidden: int) -> list[tuple[int, int, int, int]]:
    if kernel in {"value", "policy"}:
        return [(2, hidden, 1, 1), (hidden, 4, 2, 0)]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [(4, hidden, 1, 1), (hidden, top_dim, 4, 0)]
    raise ValueError(f"unsupported kernel: {kernel}")


def tick_neuron(
    theta: list[int],
    bias: int,
    x_i: int,
    x_vec: list[int],
    back_in: list[int],
    alpha: int,
    gamma: int,
    act_kind: int,
) -> tuple[list[int], int, int, list[int]]:
    mu = 0
    for j, theta_j in enumerate(theta):
        mu = q_add(q_mul(theta_j, act(x_vec[j], act_kind)), mu)
    mu = q_add(q_mul(bias, Q_ONE), mu)

    eps = q_sub(x_i, mu)
    m_i = q_mul(alpha, eps)
    back_sum = 0
    for value in back_in:
        back_sum = q_add(back_sum, value)
    back_eff = q_mul(back_sum, act_prime(x_i, act_kind))

    back_vec = [q_mul(theta_j, eps) for theta_j in theta]
    new_theta = [q_add(theta_j, q_mul(m_i, act(x_vec[j], act_kind))) for j, theta_j in enumerate(theta)]
    new_bias = q_add(bias, q_mul(m_i, Q_ONE))
    new_x = q_add(q_mul(gamma, q_sub(back_eff, eps)), x_i)
    return new_theta, new_bias, new_x, back_vec


def simulate(
    weights_q: list[list[int]],
    bias_q: list[int],
    n: int,
    m: int,
    act_kind: int,
    sensory_q: list[int],
    back_q: list[int],
    alpha_q: int,
    gamma_q: int,
    ticks: int,
) -> list[dict[str, object]]:
    k = len(weights_q)
    theta = [row[:] for row in weights_q]
    bias = bias_q[:]
    x_state = [0 for _ in range(k)]
    x_mem = sensory_q[:]
    back_mem = back_q[:m]
    rows: list[dict[str, object]] = []

    for tick in range(1, ticks + 1):
        back_vec_mem = [0 for _ in range(n)]
        for idx in range(k):
            theta[idx], bias[idx], x_state[idx], back_vec = tick_neuron(
                theta[idx],
                bias[idx],
                x_state[idx],
                x_mem,
                back_mem,
                alpha_q,
                gamma_q,
                act_kind,
            )
            if idx < n:
                x_mem[idx] = x_state[idx]
            for j, value in enumerate(back_vec):
                back_vec_mem[j] = value if idx == 0 else q_add(back_vec_mem[j], value)
        rows.append(
            {
                "tick": tick,
                "action_q": x_state[k - 1],
                "x0_q": x_mem[0] if n else 0,
                "backvec0_q": back_vec_mem[0] if n else 0,
                "x_mem_q": x_mem[:],
                "back_vec_q": back_vec_mem[:],
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs/cartpole_online_ops/cartpole_online_ops.npz")
    parser.add_argument("--kernel", choices=["value", "policy", "transition", "encoder", "decoder"], default="value")
    parser.add_argument("--layer", type=int, choices=[0, 1], default=0)
    parser.add_argument("--ticks", type=int, default=5)
    parser.add_argument("--alpha-q", type=int, default=51)
    parser.add_argument("--gamma-q", type=int, default=102)
    parser.add_argument("--sensory-q", type=int, nargs="*", default=[256, 128, 384, 512, 64, 192, 320, 96])
    parser.add_argument("--back-q", type=int, nargs="*", default=[64])
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs/cartpole_tile_q4_10_trace/value_l0_trace.json")
    args = parser.parse_args()

    data = np.load(args.artifact, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    hidden = int(meta["hidden"])
    k, n, m, act_kind = layer_shapes(args.kernel, hidden)[args.layer]
    weights = np.asarray(data[f"{args.kernel}_W{args.layer}"], dtype=np.float64)
    bias = np.asarray(data[f"{args.kernel}_b{args.layer}"], dtype=np.float64)
    weights_q = [[q4_10_int(weights[row, col]) for col in range(n)] for row in range(k)]
    bias_q = [q4_10_int(value) for value in bias]
    sensory_q = (args.sensory_q + [0] * n)[:n]
    back_q = (args.back_q + [0] * m)[:m]

    rows = simulate(weights_q, bias_q, n, m, act_kind, sensory_q, back_q, args.alpha_q, args.gamma_q, args.ticks)
    summary = {
        "artifact": str(args.artifact),
        "kernel": args.kernel,
        "layer": args.layer,
        "shape": {"k": k, "n": n, "m": m, "act_kind": act_kind},
        "alpha_q": args.alpha_q,
        "gamma_q": args.gamma_q,
        "sensory_q": sensory_q,
        "back_q": back_q,
        "weights_q": weights_q,
        "bias_q": bias_q,
        "rows": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
