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


def addr_width(size: int) -> int:
    return max(1, int(np.ceil(np.log2(max(size, 2)))))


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


def load_layer(artifact: Path, kernel: str, layer: int) -> tuple[int, int, int, int, np.ndarray, np.ndarray]:
    data = np.load(artifact, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    hidden = int(meta["hidden"])
    k, n, m, act_kind = layer_shapes(kernel, hidden)[layer]
    weights = np.asarray(data[f"{kernel}_W{layer}"], dtype=np.float64)
    bias = np.asarray(data[f"{kernel}_b{layer}"], dtype=np.float64)
    return k, n, m, act_kind, weights, bias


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


def emit_clustered_layer(
    module: str,
    k: int,
    n: int,
    m: int,
    act_kind: int,
    weights: np.ndarray,
    bias: np.ndarray,
    *,
    cluster_k: int,
) -> str:
    if weights.shape != (k, n):
        raise ValueError(f"expected weight shape {(k, n)}, got {weights.shape}")
    if bias.shape != (k,):
        raise ValueError(f"expected bias shape {(k,)}, got {bias.shape}")
    if k % cluster_k != 0:
        raise ValueError(f"k={k} must be divisible by cluster_k={cluster_k}")

    clusters = k // cluster_k
    n_addr_w = addr_width(n)
    m_addr_w = addr_width(m)
    k_addr_w = addr_width(k)
    cluster_addr_w = addr_width(clusters)
    local_k_addr_w = addr_width(cluster_k)

    params: list[str] = []
    wires: list[str] = []
    insts: list[str] = []
    out_cases: list[str] = []

    for ci in range(clusters):
        lo = ci * cluster_k
        hi = lo + cluster_k
        w_q = [[q4_10_int(weights[row, col]) for col in range(n)] for row in range(lo, hi)]
        b_q = [q4_10_int(value) for value in bias[lo:hi]]
        params.append(
            f"  localparam logic signed [13:0] THETA_INIT_{ci} [0:{cluster_k - 1}][0:{n - 1}] = {sv_matrix(w_q)};\n"
            f"  localparam logic signed [13:0] BIAS_INIT_{ci} [0:{cluster_k - 1}] = {sv_vector(b_q)};"
        )
        wires.append(
            f"""  logic cluster_{ci}_busy;
  logic cluster_{ci}_tick;
  logic [{local_k_addr_w - 1}:0] cluster_{ci}_active;
  logic signed [13:0] cluster_{ci}_action;
  logic cluster_{ci}_action_valid;
  logic signed [13:0] cluster_{ci}_debug_x;
  logic signed [13:0] cluster_{ci}_debug_back;
  logic signed [13:0] cluster_{ci}_debug_backvec;"""
        )
        if n_addr_w == local_k_addr_w:
            debug_x_addr = f"output_addr_i[{local_k_addr_w - 1}:0]"
        else:
            debug_x_addr = f"{{{{{n_addr_w - local_k_addr_w}{{1'b0}}}}, output_addr_i[{local_k_addr_w - 1}:0]}}"
        insts.append(
            f"""  pc_tile_q4_10 #(
    .K({cluster_k}),
    .N({n}),
    .M({m}),
    .ACT_KIND({act_kind}),
    .THETA_INIT_Q(THETA_INIT_{ci}),
    .BIAS_INIT_Q(BIAS_INIT_{ci})
  ) u_cluster_{ci} (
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
    .clamp_valid_i(clamp_valid_i && (clamp_addr_i[{k_addr_w - 1}:{local_k_addr_w}] == {cluster_addr_w}'d{ci})),
    .clamp_addr_i(clamp_addr_i[{local_k_addr_w - 1}:0]),
    .clamp_q_i(clamp_q_i),
    .tile_busy_o(cluster_{ci}_busy),
    .tile_tick_o(cluster_{ci}_tick),
    .active_neuron_o(cluster_{ci}_active),
    .action_q_o(cluster_{ci}_action),
    .action_valid_o(cluster_{ci}_action_valid),
    .debug_read_en_i(output_read_en_i),
    .debug_x_addr_i({debug_x_addr}),
    .debug_back_addr_i({m_addr_w}'d0),
    .debug_backvec_addr_i({n_addr_w}'d0),
    .debug_x_q_o(cluster_{ci}_debug_x),
    .debug_back_q_o(cluster_{ci}_debug_back),
    .debug_backvec_q_o(cluster_{ci}_debug_backvec)
  );"""
        )
        out_cases.append(f"      {cluster_addr_w}'d{ci}: output_q_o = cluster_{ci}_debug_x;")

    return f"""`timescale 1ns/1ps
`default_nettype none

module {module} (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     enable_i,
    input  logic                     state_reset_i,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     sensory_valid_i,
    input  logic [{n_addr_w - 1}:0]  sensory_addr_i,
    input  logic signed [13:0]       sensory_q_i,
    input  logic                     back_valid_i,
    input  logic [{m_addr_w - 1}:0]  back_addr_i,
    input  logic signed [13:0]       back_q_i,
    input  logic                     clamp_valid_i,
    input  logic [{k_addr_w - 1}:0]  clamp_addr_i,
    input  logic signed [13:0]       clamp_q_i,
    input  logic                     output_read_en_i,
    input  logic [{k_addr_w - 1}:0]  output_addr_i,
    output logic signed [13:0]       output_q_o,
    output logic                     layer_busy_o,
    output logic                     layer_tick_o
);
{chr(10).join(params)}

{chr(10).join(wires)}

  assign layer_busy_o = {" | ".join(f"cluster_{ci}_busy" for ci in range(clusters))};
  assign layer_tick_o = {" & ".join(f"cluster_{ci}_tick" for ci in range(clusters))};

  always_comb begin
    output_q_o = 14'sd0;
    unique case (output_addr_i[{k_addr_w - 1}:{local_k_addr_w}])
{chr(10).join(out_cases)}
      default: output_q_o = 14'sd0;
    endcase
  end

{chr(10).join(insts)}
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
    parser.add_argument("--cluster-k", type=int, default=None)
    parser.add_argument("--minimal-io", action="store_true")
    parser.add_argument("--core-variant", choices=["original", "lite"], default="original")
    args = parser.parse_args()

    k, n, m, act_kind, weights, bias = load_layer(args.artifact, args.kernel, args.layer)
    if args.cluster_k is None:
        module = args.module or f"cartpole_{args.kernel}_l{args.layer}_tile_q4_10"
        text = emit_wrapper(
            module,
            k,
            n,
            m,
            act_kind,
            weights,
            bias,
            minimal_io=args.minimal_io,
            core_variant=args.core_variant,
        )
    else:
        module = args.module or f"cartpole_{args.kernel}_l{args.layer}_clustered_k{args.cluster_k}_q4_10"
        text = emit_clustered_layer(module, k, n, m, act_kind, weights, bias, cluster_k=args.cluster_k)
    out = args.out or ROOT / "03_rtl/generated_cartpole" / f"{module}.sv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="ascii")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
