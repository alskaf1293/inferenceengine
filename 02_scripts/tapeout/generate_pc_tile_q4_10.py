#!/usr/bin/env python3
"""Generate a baked-weight Q4.10 pc_tile wrapper from a CartPole op artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
Q_BITS = 14
FRAC_BITS = 10
Q_MIN = -(1 << (Q_BITS - 1))
Q_MAX = (1 << (Q_BITS - 1)) - 1


def q4_10_int(value: float) -> int:
    return int(np.clip(np.rint(float(value) * (1 << FRAC_BITS)), Q_MIN, Q_MAX))


def sv_int(value: int) -> str:
    if value < 0:
        return f"-14'sd{abs(value)}"
    return f"14'sd{value}"


def sv_vector(values: list[int]) -> str:
    return "'{" + ", ".join(sv_int(v) for v in values) + "}"


def sv_matrix(rows: list[list[int]]) -> str:
    return "'{" + ", ".join(sv_vector(row) for row in rows) + "}"


def layer_shapes(kernel: str, hidden: int) -> list[tuple[int, int, int, int]]:
    if kernel in {"value", "policy"}:
        return [
            (2, hidden, 1, 1),
            (hidden, 4, 2, 0),
        ]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [
            (4, hidden, 1, 1),
            (hidden, top_dim, 4, 0),
        ]
    raise ValueError(f"unsupported kernel: {kernel}")


def emit_wrapper(
    module: str,
    k: int,
    n: int,
    m: int,
    act_kind: int,
    weights: np.ndarray,
    bias: np.ndarray,
    *,
    minimal_io: bool = False,
    core_variant: str = "original",
) -> str:
    if weights.shape != (k, n):
        raise ValueError(f"expected weight shape {(k, n)}, got {weights.shape}")
    if bias.shape != (k,):
        raise ValueError(f"expected bias shape {(k,)}, got {bias.shape}")

    w_q = [[q4_10_int(weights[row, col]) for col in range(n)] for row in range(k)]
    b_q = [q4_10_int(value) for value in bias]
    x_addr_w = max(1, int(np.ceil(np.log2(max(n, 2)))))
    b_addr_w = max(1, int(np.ceil(np.log2(max(m, 2)))))
    k_addr_w = max(1, int(np.ceil(np.log2(max(k, 2)))))

    if minimal_io:
        port_block = f"""    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     enable_i,
    input  logic                     state_reset_i,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     sensory_valid_i,
    input  logic [{x_addr_w - 1}:0]  sensory_addr_i,
    input  logic signed [13:0]       sensory_q_i,
    input  logic                     back_valid_i,
    input  logic [{b_addr_w - 1}:0]  back_addr_i,
    input  logic signed [13:0]       back_q_i,
    input  logic                     clamp_valid_i,
    input  logic [{k_addr_w - 1}:0]  clamp_addr_i,
    input  logic signed [13:0]       clamp_q_i,
    output logic signed [13:0]       action_q_o"""
        local_wires = f"""  logic tile_busy_unused;
  logic tile_tick_unused;
  logic [{k_addr_w - 1}:0] active_neuron_unused;
  logic action_valid_unused;
  logic signed [13:0] debug_x_unused;
  logic signed [13:0] debug_back_unused;
  logic signed [13:0] debug_backvec_unused;

"""
        tile_ports = f"""    .tile_busy_o(tile_busy_unused),
    .tile_tick_o(tile_tick_unused),
    .active_neuron_o(active_neuron_unused),
    .action_q_o(action_q_o),
    .action_valid_o(action_valid_unused),
    .debug_read_en_i(1'b0),
    .debug_x_addr_i({x_addr_w}'d0),
    .debug_back_addr_i({b_addr_w}'d0),
    .debug_backvec_addr_i({x_addr_w}'d0),
    .debug_x_q_o(debug_x_unused),
    .debug_back_q_o(debug_back_unused),
    .debug_backvec_q_o(debug_backvec_unused)"""
    else:
        port_block = f"""    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     enable_i,
    input  logic                     state_reset_i,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     sensory_valid_i,
    input  logic [{x_addr_w - 1}:0]  sensory_addr_i,
    input  logic signed [13:0]       sensory_q_i,
    input  logic                     back_valid_i,
    input  logic [{b_addr_w - 1}:0]  back_addr_i,
    input  logic signed [13:0]       back_q_i,
    input  logic                     clamp_valid_i,
    input  logic [{k_addr_w - 1}:0]  clamp_addr_i,
    input  logic signed [13:0]       clamp_q_i,
    output logic                     tile_busy_o,
    output logic                     tile_tick_o,
    output logic [{k_addr_w - 1}:0]  active_neuron_o,
    output logic signed [13:0]       action_q_o,
    output logic                     action_valid_o,
    input  logic                     debug_read_en_i,
    input  logic [{x_addr_w - 1}:0]  debug_x_addr_i,
    input  logic [{b_addr_w - 1}:0]  debug_back_addr_i,
    input  logic [{x_addr_w - 1}:0]  debug_backvec_addr_i,
    output logic signed [13:0]       debug_x_q_o,
    output logic signed [13:0]       debug_back_q_o,
    output logic signed [13:0]       debug_backvec_q_o"""
        local_wires = ""
        tile_ports = """    .tile_busy_o(tile_busy_o),
    .tile_tick_o(tile_tick_o),
    .active_neuron_o(active_neuron_o),
    .action_q_o(action_q_o),
    .action_valid_o(action_valid_o),
    .debug_read_en_i(debug_read_en_i),
    .debug_x_addr_i(debug_x_addr_i),
    .debug_back_addr_i(debug_back_addr_i),
    .debug_backvec_addr_i(debug_backvec_addr_i),
    .debug_x_q_o(debug_x_q_o),
    .debug_back_q_o(debug_back_q_o),
    .debug_backvec_q_o(debug_backvec_q_o)"""

    return f"""`timescale 1ns/1ps
`default_nettype none

module {module} (
{port_block}
);
  localparam logic signed [13:0] THETA_INIT [0:{k - 1}][0:{n - 1}] = {sv_matrix(w_q)};
  localparam logic signed [13:0] BIAS_INIT [0:{k - 1}] = {sv_vector(b_q)};

{local_wires}  pc_tile_q4_10 #(
    .K({k}),
    .N({n}),
    .M({m}),
    .ACT_KIND({act_kind}),
    .USE_LITE_CORE(1'b{1 if core_variant == "lite" else 0}),
    .THETA_INIT_Q(THETA_INIT),
    .BIAS_INIT_Q(BIAS_INIT)
  ) u_tile (
    .clk(clk),
    .rst_n(rst_n),
    .enable_i(enable_i),
    .state_reset_i(state_reset_i),
    .alpha_q(alpha_q),
    .gamma_q(gamma_q),
    .sensory_valid_i(sensory_valid_i),
    .sensory_addr_i(sensory_addr_i),
    .sensory_q_i(sensory_q_i),
    .back_valid_i(back_valid_i),
    .back_addr_i(back_addr_i),
    .back_q_i(back_q_i),
    .clamp_valid_i(clamp_valid_i),
    .clamp_addr_i(clamp_addr_i),
    .clamp_q_i(clamp_q_i),
{tile_ports}
  );
endmodule

`default_nettype wire
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs/cartpole_online_ops/cartpole_online_ops.npz")
    parser.add_argument("--kernel", choices=["value", "policy", "transition", "encoder", "decoder"], default="value")
    parser.add_argument("--layer", type=int, choices=[0, 1], default=0)
    parser.add_argument("--module", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--minimal-io", action="store_true")
    parser.add_argument("--core-variant", choices=["original", "lite"], default="original")
    args = parser.parse_args()

    data = np.load(args.artifact, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    hidden = int(meta["hidden"])
    k, n, m, act_kind = layer_shapes(args.kernel, hidden)[args.layer]
    weights = np.asarray(data[f"{args.kernel}_W{args.layer}"], dtype=np.float64)
    bias = np.asarray(data[f"{args.kernel}_b{args.layer}"], dtype=np.float64)
    module = args.module or f"cartpole_{args.kernel}_l{args.layer}_tile_q4_10"
    out = args.out or ROOT / "03_rtl/generated" / f"{module}.sv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        emit_wrapper(
            module,
            k,
            n,
            m,
            act_kind,
            weights,
            bias,
            minimal_io=args.minimal_io,
            core_variant=args.core_variant,
        ),
        encoding="ascii",
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
