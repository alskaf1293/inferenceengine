#!/usr/bin/env python3
"""Generate fixed-shape Q4.10 PC tile RTL.

This intentionally emits scalar state and a fixed FSM for one layer shape
instead of wrapping the generic pc_tile_q4_10/neuron_core RTL.  The first target
is the CartPole value layer 1 shape: K=8, N=4, M=2, linear activation.

IMPORTANT: the current generated implementation shares one arithmetic datapath
across multiple logical PC neurons.  That makes it a diagnostic experiment only,
not a product/tapeout architecture for the PC efficiency path.
"""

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


def state_name(k: int, phase: str, idx: int | None = None) -> str:
    suffix = "" if idx is None else f"_{idx}"
    return f"S_K{k}_{phase}{suffix}"


def emit_reg_decls(prefix: str, count: int) -> str:
    return "\n".join(f"  q_t {prefix}{i};" for i in range(count))


def emit_case_write(addr: str, value: str, prefix: str, count: int) -> str:
    lines = [f"        unique case ({addr})"]
    for i in range(count):
        lines.append(f"          {max(1, (count - 1).bit_length())}'d{i}: {prefix}{i} <= {value};")
    lines.append("          default: begin end")
    lines.append("        endcase")
    return "\n".join(lines)


def emit_case_read(addr: str, prefix: str, count: int) -> str:
    lines = [f"    unique case ({addr})"]
    for i in range(count):
        lines.append(f"      {max(1, (count - 1).bit_length())}'d{i}: debug_{prefix}_q_o = {prefix}{i};")
    lines.append(f"      default: debug_{prefix}_q_o = Q_ZERO;")
    lines.append("    endcase")
    return "\n".join(lines)


def emit_fixed_layer(module: str, weights_q: list[list[int]], bias_q: list[int]) -> str:
    k_count = len(weights_q)
    n_count = len(weights_q[0])
    m_count = 2
    if (k_count, n_count, m_count) != (8, 4, 2):
        raise ValueError("fixed generator currently supports only K=8,N=4,M=2")

    states = ["S_IDLE"]
    for k in range(k_count):
        states.extend(state_name(k, "PRED", j) for j in range(n_count))
        states.append(state_name(k, "PRED_BIAS"))
        states.append(state_name(k, "ERR"))
        states.extend(state_name(k, "BACKSUM", r) for r in range(m_count))
        states.append(state_name(k, "BACKEFF"))
        states.extend(state_name(k, "BACKVEC", j) for j in range(n_count))
        states.extend(state_name(k, "WUP", j) for j in range(n_count))
        states.append(state_name(k, "WUP_BIAS"))
        states.append(state_name(k, "STATE"))

    state_params = ",\n".join(f"    {name}" for name in states)
    theta_decls = []
    reset_theta = []
    for k, row in enumerate(weights_q):
        for j, value in enumerate(row):
            theta_decls.append(f"  q_t theta{k}_{j};")
            reset_theta.append(f"      theta{k}_{j} <= {sv_int(value)};")
    bias_reset = [f"      bias{k} <= {sv_int(value)};" for k, value in enumerate(bias_q)]

    def theta(k: int, j: int) -> str:
        return f"theta{k}_{j}"

    def x_mem(j: int) -> str:
        return f"x_mem{j}"

    def x_state(k: int) -> str:
        return f"x_state{k}"

    def clamp(k: int) -> str:
        return f"clamp{k}"

    def clamp_en(k: int) -> str:
        return f"clamp_en{k}"

    def back_mem(r: int) -> str:
        return f"back_mem{r}"

    def backvec(j: int) -> str:
        return f"backvec{j}"

    case_lines: list[str] = []
    comb_lines: list[str] = []

    def add_state(name: str, body: list[str]) -> None:
        case_lines.append(f"        {name}: begin")
        case_lines.extend(f"          {line}" for line in body)
        case_lines.append("        end")
        case_lines.append("")

    def add_comb(name: str, body: list[str]) -> None:
        comb_lines.append(f"      {name}: begin")
        comb_lines.extend(f"        {line}" for line in body)
        comb_lines.append("      end")
        comb_lines.append("")

    add_state(
        "S_IDLE",
        [
            "if (enable_i) begin",
            "  active_neuron_o <= 3'd0;",
            "  mu_acc <= Q_ZERO;",
            "  back_sum <= Q_ZERO;",
            "  backvec0 <= Q_ZERO;",
            "  backvec1 <= Q_ZERO;",
            "  backvec2 <= Q_ZERO;",
            "  backvec3 <= Q_ZERO;",
            f"  st <= {state_name(0, 'PRED', 0)};",
            "end",
        ],
    )

    for k in range(k_count):
        for j in range(n_count):
            body = []
            comb_body = [f"mul_a = {theta(k, j)};", f"mul_b = {x_mem(j)};"]
            if k == 0 and j == 0:
                body.extend(
                    [
                        "backvec0 <= Q_ZERO;",
                        "backvec1 <= Q_ZERO;",
                        "backvec2 <= Q_ZERO;",
                        "backvec3 <= Q_ZERO;",
                    ]
                )
            if j == 0:
                body.append("mu_acc <= mul_y;")
            else:
                comb_body.extend(["add_a = mu_acc;", "add_b = mul_y;"])
                body.append("mu_acc <= add_y;")
            nxt = state_name(k, "PRED", j + 1) if j + 1 < n_count else state_name(k, "PRED_BIAS")
            body.append(f"st <= {nxt};")
            add_comb(state_name(k, "PRED", j), comb_body)
            add_state(state_name(k, "PRED", j), body)

        add_comb(
            state_name(k, "PRED_BIAS"),
            [
                f"mul_a = bias{k};",
                "mul_b = Q_ONE;",
                "add_a = mu_acc;",
                "add_b = mul_y;",
            ],
        )
        add_state(
            state_name(k, "PRED_BIAS"),
            [
                "mu_acc <= add_y;",
                f"st <= {state_name(k, 'ERR')};",
            ],
        )
        x_eff = f"({clamp_en(k)} ? {clamp(k)} : {x_state(k)})"
        add_comb(
            state_name(k, "ERR"),
            [
                f"sub_a = {x_eff};",
                "sub_b = mu_acc;",
                "mul_a = alpha_q;",
                "mul_b = sub_y;",
            ],
        )
        add_state(
            state_name(k, "ERR"),
            [
                "eps_i <= sub_y;",
                "m_i <= mul_y;",
                "back_sum <= Q_ZERO;",
                f"st <= {state_name(k, 'BACKSUM', 0)};",
            ],
        )
        for r in range(m_count):
            nxt = state_name(k, "BACKSUM", r + 1) if r + 1 < m_count else state_name(k, "BACKEFF")
            add_comb(state_name(k, "BACKSUM", r), ["add_a = back_sum;", f"add_b = {back_mem(r)};"])
            add_state(state_name(k, "BACKSUM", r), ["back_sum <= add_y;", f"st <= {nxt};"])
        add_comb(state_name(k, "BACKEFF"), ["mul_a = back_sum;", "mul_b = Q_ONE;"])
        add_state(
            state_name(k, "BACKEFF"),
            [
                "back_eff <= mul_y;",
                f"st <= {state_name(k, 'BACKVEC', 0)};",
            ],
        )
        for j in range(n_count):
            comb_body = [f"mul_a = {theta(k, j)};", "mul_b = eps_i;"]
            if k == 0:
                body = [f"{backvec(j)} <= mul_y;"]
            else:
                comb_body.extend([f"add_a = {backvec(j)};", "add_b = mul_y;"])
                body = [f"{backvec(j)} <= add_y;"]
            nxt = state_name(k, "BACKVEC", j + 1) if j + 1 < n_count else state_name(k, "WUP", 0)
            body.append(f"st <= {nxt};")
            add_comb(state_name(k, "BACKVEC", j), comb_body)
            add_state(state_name(k, "BACKVEC", j), body)
        for j in range(n_count):
            nxt = state_name(k, "WUP", j + 1) if j + 1 < n_count else state_name(k, "WUP_BIAS")
            add_comb(
                state_name(k, "WUP", j),
                [
                    "mul_a = m_i;",
                    f"mul_b = {x_mem(j)};",
                    f"add_a = {theta(k, j)};",
                    "add_b = mul_y;",
                ],
            )
            add_state(
                state_name(k, "WUP", j),
                [
                    f"{theta(k, j)} <= add_y;",
                    f"st <= {nxt};",
                ],
            )
        add_comb(
            state_name(k, "WUP_BIAS"),
            [
                "mul_a = m_i;",
                "mul_b = Q_ONE;",
                f"add_a = bias{k};",
                "add_b = mul_y;",
            ],
        )
        add_state(
            state_name(k, "WUP_BIAS"),
            [
                f"bias{k} <= add_y;",
                f"st <= {state_name(k, 'STATE')};",
            ],
        )
        next_x = f"({clamp_en(k)} ? {clamp(k)} : add_y)"
        add_comb(
            state_name(k, "STATE"),
            [
                "sub_a = back_eff;",
                "sub_b = eps_i;",
                "mul_a = gamma_q;",
                "mul_b = sub_y;",
                f"add_a = {x_state(k)};",
                "add_b = mul_y;",
            ],
        )
        body = [f"{x_state(k)} <= {next_x};"]
        if k < n_count:
            body.append(f"{x_mem(k)} <= {next_x};")
        if k == k_count - 1:
            body.extend(
                [
                    "tile_tick_o <= 1'b1;",
                    "action_valid_o <= 1'b1;",
                    f"action_q_o <= {next_x};",
                    "if (enable_i) begin",
                    "  active_neuron_o <= 3'd0;",
                    "  mu_acc <= Q_ZERO;",
                    "  back_sum <= Q_ZERO;",
                    f"  st <= {state_name(0, 'PRED', 0)};",
                    "end else begin",
                    "  st <= S_IDLE;",
                    "end",
                ]
            )
        else:
            body.extend(
                [
                    f"active_neuron_o <= 3'd{k + 1};",
                    "mu_acc <= Q_ZERO;",
                    "back_sum <= Q_ZERO;",
                    f"st <= {state_name(k + 1, 'PRED', 0)};",
                ]
            )
        add_state(state_name(k, "STATE"), body)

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
    input  logic [1:0]               sensory_addr_i,
    input  logic signed [13:0]       sensory_q_i,
    input  logic                     back_valid_i,
    input  logic [0:0]               back_addr_i,
    input  logic signed [13:0]       back_q_i,
    input  logic                     clamp_valid_i,
    input  logic [2:0]               clamp_addr_i,
    input  logic signed [13:0]       clamp_q_i,
    output logic                     tile_busy_o,
    output logic                     tile_tick_o,
    output logic [2:0]               active_neuron_o,
    output logic signed [13:0]       action_q_o,
    output logic                     action_valid_o,
    input  logic                     debug_read_en_i,
    input  logic [1:0]               debug_x_addr_i,
    input  logic [0:0]               debug_back_addr_i,
    input  logic [1:0]               debug_backvec_addr_i,
    output logic signed [13:0]       debug_x_q_o,
    output logic signed [13:0]       debug_back_q_o,
    output logic signed [13:0]       debug_backvec_q_o
);
  import q4_10_pkg::*;

  typedef enum logic [7:0] {{
{state_params}
  }} st_e;

  st_e st;
{emit_reg_decls("x_mem", n_count)}
{emit_reg_decls("back_mem", m_count)}
{emit_reg_decls("backvec", n_count)}
{emit_reg_decls("x_state", k_count)}
{emit_reg_decls("clamp", k_count)}
  logic clamp_en0;
  logic clamp_en1;
  logic clamp_en2;
  logic clamp_en3;
  logic clamp_en4;
  logic clamp_en5;
  logic clamp_en6;
  logic clamp_en7;
{chr(10).join(theta_decls)}
{emit_reg_decls("bias", k_count)}
  q_t mu_acc;
  q_t eps_i;
  q_t m_i;
  q_t back_sum;
  q_t back_eff;
  q_t mul_a;
  q_t mul_b;
  q_t mul_y;
  q_t add_a;
  q_t add_b;
  q_t add_y;
  q_t sub_a;
  q_t sub_b;
  q_t sub_y;

  assign tile_busy_o = (st != S_IDLE);
  assign mul_y = q_mul(mul_a, mul_b);
  assign add_y = q_add(add_a, add_b);
  assign sub_y = q_sub(sub_a, sub_b);

  always_comb begin
    mul_a = Q_ZERO;
    mul_b = Q_ZERO;
    add_a = Q_ZERO;
    add_b = Q_ZERO;
    sub_a = Q_ZERO;
    sub_b = Q_ZERO;
    unique case (st)
{chr(10).join(comb_lines)}
      default: begin end
    endcase
  end

  always_comb begin
    debug_x_q_o = Q_ZERO;
    debug_back_q_o = Q_ZERO;
    debug_backvec_q_o = Q_ZERO;
    if (debug_read_en_i) begin
{emit_case_read("debug_x_addr_i", "x_mem", n_count).replace("debug_x_mem_q_o", "debug_x_q_o")}
      unique case (debug_back_addr_i)
        1'd0: debug_back_q_o = back_mem0;
        1'd1: debug_back_q_o = back_mem1;
        default: debug_back_q_o = Q_ZERO;
      endcase
{emit_case_read("debug_backvec_addr_i", "backvec", n_count).replace("debug_backvec_q_o", "debug_backvec_q_o")}
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE;
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;
      action_q_o <= Q_ZERO;
      active_neuron_o <= 3'd0;
      x_mem0 <= Q_ZERO;
      x_mem1 <= Q_ZERO;
      x_mem2 <= Q_ZERO;
      x_mem3 <= Q_ZERO;
      back_mem0 <= Q_ZERO;
      back_mem1 <= Q_ZERO;
      backvec0 <= Q_ZERO;
      backvec1 <= Q_ZERO;
      backvec2 <= Q_ZERO;
      backvec3 <= Q_ZERO;
      x_state0 <= Q_ZERO;
      x_state1 <= Q_ZERO;
      x_state2 <= Q_ZERO;
      x_state3 <= Q_ZERO;
      x_state4 <= Q_ZERO;
      x_state5 <= Q_ZERO;
      x_state6 <= Q_ZERO;
      x_state7 <= Q_ZERO;
      clamp0 <= Q_ZERO;
      clamp1 <= Q_ZERO;
      clamp2 <= Q_ZERO;
      clamp3 <= Q_ZERO;
      clamp4 <= Q_ZERO;
      clamp5 <= Q_ZERO;
      clamp6 <= Q_ZERO;
      clamp7 <= Q_ZERO;
      clamp_en0 <= 1'b0;
      clamp_en1 <= 1'b0;
      clamp_en2 <= 1'b0;
      clamp_en3 <= 1'b0;
      clamp_en4 <= 1'b0;
      clamp_en5 <= 1'b0;
      clamp_en6 <= 1'b0;
      clamp_en7 <= 1'b0;
{chr(10).join(reset_theta)}
{chr(10).join(bias_reset)}
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
    end else if (state_reset_i) begin
      st <= S_IDLE;
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;
      action_q_o <= Q_ZERO;
      active_neuron_o <= 3'd0;
      x_mem0 <= Q_ZERO;
      x_mem1 <= Q_ZERO;
      x_mem2 <= Q_ZERO;
      x_mem3 <= Q_ZERO;
      back_mem0 <= Q_ZERO;
      back_mem1 <= Q_ZERO;
      backvec0 <= Q_ZERO;
      backvec1 <= Q_ZERO;
      backvec2 <= Q_ZERO;
      backvec3 <= Q_ZERO;
      x_state0 <= Q_ZERO;
      x_state1 <= Q_ZERO;
      x_state2 <= Q_ZERO;
      x_state3 <= Q_ZERO;
      x_state4 <= Q_ZERO;
      x_state5 <= Q_ZERO;
      x_state6 <= Q_ZERO;
      x_state7 <= Q_ZERO;
      clamp0 <= Q_ZERO;
      clamp1 <= Q_ZERO;
      clamp2 <= Q_ZERO;
      clamp3 <= Q_ZERO;
      clamp4 <= Q_ZERO;
      clamp5 <= Q_ZERO;
      clamp6 <= Q_ZERO;
      clamp7 <= Q_ZERO;
      clamp_en0 <= 1'b0;
      clamp_en1 <= 1'b0;
      clamp_en2 <= 1'b0;
      clamp_en3 <= 1'b0;
      clamp_en4 <= 1'b0;
      clamp_en5 <= 1'b0;
      clamp_en6 <= 1'b0;
      clamp_en7 <= 1'b0;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
    end else begin
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;

      if (sensory_valid_i) begin
{emit_case_write("sensory_addr_i", "sensory_q_i", "x_mem", n_count)}
      end
      if (back_valid_i) begin
        unique case (back_addr_i)
          1'd0: back_mem0 <= back_q_i;
          1'd1: back_mem1 <= back_q_i;
          default: begin end
        endcase
      end
      if (clamp_valid_i) begin
        unique case (clamp_addr_i)
          3'd0: begin clamp0 <= clamp_q_i; clamp_en0 <= 1'b1; end
          3'd1: begin clamp1 <= clamp_q_i; clamp_en1 <= 1'b1; end
          3'd2: begin clamp2 <= clamp_q_i; clamp_en2 <= 1'b1; end
          3'd3: begin clamp3 <= clamp_q_i; clamp_en3 <= 1'b1; end
          3'd4: begin clamp4 <= clamp_q_i; clamp_en4 <= 1'b1; end
          3'd5: begin clamp5 <= clamp_q_i; clamp_en5 <= 1'b1; end
          3'd6: begin clamp6 <= clamp_q_i; clamp_en6 <= 1'b1; end
          3'd7: begin clamp7 <= clamp_q_i; clamp_en7 <= 1'b1; end
          default: begin end
        endcase
      end

      unique case (st)
{chr(10).join(case_lines)}
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

`default_nettype wire
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs/cartpole_online_ops/cartpole_online_ops.npz")
    parser.add_argument("--kernel", choices=["value"], default="value")
    parser.add_argument("--layer", type=int, choices=[1], default=1)
    parser.add_argument("--module", default="cartpole_value_l1_fixed_tile_q4_10")
    parser.add_argument("--out", type=Path, default=ROOT / "03_rtl/generated/cartpole_value_l1_fixed_tile_q4_10.sv")
    args = parser.parse_args()

    data = np.load(args.artifact, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    hidden = int(meta["hidden"])
    k, n, m, act_kind = layer_shapes(args.kernel, hidden)[args.layer]
    if (k, n, m, act_kind) != (8, 4, 2, 0):
        raise ValueError(f"expected CartPole value layer1 K=8,N=4,M=2,ACT=0, got {(k, n, m, act_kind)}")

    weights = np.asarray(data[f"{args.kernel}_W{args.layer}"], dtype=np.float64)
    bias = np.asarray(data[f"{args.kernel}_b{args.layer}"], dtype=np.float64)
    weights_q = [[q4_10_int(weights[row, col]) for col in range(n)] for row in range(k)]
    bias_q = [q4_10_int(value) for value in bias]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(emit_fixed_layer(args.module, weights_q, bias_q), encoding="ascii")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
