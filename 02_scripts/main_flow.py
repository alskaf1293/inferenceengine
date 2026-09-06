#!/usr/bin/env python3
"""Run the main local-neighbor artifact-to-RTL verification flow."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from openlane_flow import (
    export_role_lefs,
    prepare_block_openlane,
    prepare_role_macro_parent_openlane,
    run_openlane_docker,
    run_orfs_direct_droute_parent,
    write_role_macro_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz"
ENGINE_KERNELS = ["encoder", "transition", "decoder", "policy", "value"]


def sv_ident(value: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_$]", "_", value)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def sv_q(value: int) -> str:
    return f"-14'sd{abs(int(value))}" if int(value) < 0 else f"14'sd{int(value)}"


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="ascii"))

def write_pkg(path: Path, *, module: str, manifest: dict[str, object]) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    max_edges = max(edge_counts) if edge_counts else 1
    layers = len(widths)
    max_width = max(widths)
    edge_addr_w = clog2_width(max_width)
    act_kinds = [int(v) for v in manifest.get("act_kinds", [1 for _ in range(layers)])]  # type: ignore[arg-type]
    if len(act_kinds) != layers:
        raise ValueError("act_kinds must match layer count")
    raw_bias = manifest.get("init_bias_q")
    if raw_bias is None:
        init_bias = [[0 for _ in range(max_width)] for _ in range(layers)]
    else:
        init_bias = [
            [int(v) for v in row] + [0] * (max_width - len(row))  # type: ignore[arg-type]
            for row in raw_bias  # type: ignore[union-attr]
        ]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"package {module}_pkg;",
        "  typedef logic signed [13:0] q_t;",
        "  typedef logic signed [27:0] qwide_t;",
        "  typedef struct packed {",
        f"    logic [{edge_addr_w - 1}:0] lower;",
        f"    logic [{edge_addr_w - 1}:0] upper;",
        "  } edge_t;",
        "",
        "  localparam int FRAC_BITS = 10;",
        "  localparam q_t Q_ZERO = 14'sd0;",
        "  localparam q_t Q_ONE = 14'sd1024;",
        "  localparam q_t Q_MAX = 14'sh1fff;",
        "  localparam q_t Q_MIN = 14'sh2000;",
        f"  localparam int LAYERS = {layers};",
        f"  localparam int NETWORKS = {int(manifest['networks'])};",
        f"  localparam int DEGREE = {int(manifest['degree'])};",
        f"  localparam int MAX_WIDTH = {max_width};",
        f"  localparam int MAX_EDGES = {max_edges};",
        "",
        f"  localparam int WIDTHS [0:{layers - 1}] = '{{{', '.join(str(v) for v in widths)}}};",
        f"  localparam int ACT_KINDS [0:{layers - 1}] = '{{{', '.join(str(v) for v in act_kinds)}}};",
        f"  localparam int EDGE_COUNTS [0:{layers - 2}] = '{{{', '.join(str(v) for v in edge_counts)}}};",
        "",
        f"  localparam edge_t EDGES [0:{layers - 2}][0:{max_edges - 1}] = '{{",
    ]
    for pair_idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        edge_items = []
        for edge in edges:
            assert isinstance(edge, dict)
            edge_items.append(f"'{{{edge_addr_w}'d{int(edge['lower'])}, {edge_addr_w}'d{int(edge['upper'])}}}")
        while len(edge_items) < max_edges:
            edge_items.append(f"'{{{edge_addr_w}'d0, {edge_addr_w}'d0}}")
        suffix = "," if pair_idx != len(pairs) - 1 else ""
        lines.append(f"    '{{{', '.join(edge_items)}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            f"  localparam q_t INIT_WEIGHT_Q [0:{layers - 2}][0:{max_edges - 1}] = '{{",
        ]
    )
    for pair_idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        weight_items = []
        for edge in edges:
            assert isinstance(edge, dict)
            weight_items.append(sv_q(int(edge.get("weight_q", 1024))))
        while len(weight_items) < max_edges:
            weight_items.append("14'sd0")
        suffix = "," if pair_idx != len(pairs) - 1 else ""
        lines.append(f"    '{{{', '.join(weight_items)}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            f"  localparam q_t INIT_BIAS_Q [0:{layers - 1}][0:{max_width - 1}] = '{{",
        ]
    )
    for layer_idx, row in enumerate(init_bias):
        items = [sv_q(value) for value in row[:max_width]]
        suffix = "," if layer_idx != layers - 1 else ""
        lines.append(f"    '{{{', '.join(items)}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            "  function automatic q_t q_sat(input qwide_t value);",
            "    begin",
            "      if (value > $signed({{14{Q_MAX[13]}}, Q_MAX})) q_sat = Q_MAX;",
            "      else if (value < $signed({{14{Q_MIN[13]}}, Q_MIN})) q_sat = Q_MIN;",
            "      else q_sat = value[13:0];",
            "    end",
            "  endfunction",
            "",
            "  function automatic q_t q_add(input q_t a, input q_t b);",
            "    q_add = q_sat(qwide_t'(a) + qwide_t'(b));",
            "  endfunction",
            "",
            "  function automatic q_t q_sub(input q_t a, input q_t b);",
            "    q_sub = q_sat(qwide_t'(a) - qwide_t'(b));",
            "  endfunction",
            "",
            "  function automatic q_t q_mul(input q_t a, input q_t b);",
            "    qwide_t product;",
            "    qwide_t rounded;",
            "    begin",
            "      product = $signed(a) * $signed(b);",
            "      if (product >= 0) rounded = product + 28'sd512;",
            "      else rounded = product - 28'sd512;",
            "      q_mul = q_sat(rounded >>> FRAC_BITS);",
            "    end",
            "  endfunction",
            "",
            "  function automatic q_t q_relu(input q_t value);",
            "    q_relu = value[13] ? Q_ZERO : value;",
            "  endfunction",
            "",
            "  function automatic q_t q_relu_prime(input q_t value);",
            "    q_relu_prime = (value[13] || value == Q_ZERO) ? Q_ZERO : Q_ONE;",
            "  endfunction",
            "",
            "  function automatic q_t q_phi(input q_t value, input int act_kind);",
            "    if (act_kind == 1) q_phi = q_relu(value);",
            "    else q_phi = value;",
            "  endfunction",
            "",
            "  function automatic q_t q_phi_prime(input q_t value, input int act_kind);",
            "    if (act_kind == 1) q_phi_prime = q_relu_prime(value);",
            "    else q_phi_prime = Q_ONE;",
            "  endfunction",
            "endpackage",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_reference_role_rtl(
    path: Path,
    *,
    module: str,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    pair_addr_w = clog2_width(max(layers - 1, 1))
    edge_addr_w = clog2_width(max_edges)
    can_learn_bias = "1'b1" if (not frozen_params and learn_mode in {"full", "bias-only"}) else "1'b0"
    can_learn_weight = "1'b1" if (not frozen_params and learn_mode == "full") else "1'b0"
    weight_ref = "INIT_WEIGHT_Q[pair_idx][edge_idx]" if frozen_params else "weight_q[net_idx][pair_idx][edge_idx]"
    bias_ref = "INIT_BIAS_Q[layer_idx][idx]" if frozen_params else "bias_q[net_idx][layer_idx][idx]"
    bias_reset = "            /* frozen params: bias uses INIT_BIAS_Q directly */" if frozen_params else "            bias_q[n][l][i] <= INIT_BIAS_Q[l][i];"
    weight_reset = "            /* frozen params: weight uses INIT_WEIGHT_Q directly */" if frozen_params else "            weight_q[n][lp][e] <= INIT_WEIGHT_Q[lp][e];"
    bias_update = "          /* frozen params: no bias update */" if frozen_params else "          bias_q[net_idx][layer_idx][idx] <= q_add(bias_q[net_idx][layer_idx][idx], mul_y);"
    weight_update = "          /* frozen params: no weight update */" if frozen_params else "          weight_q[net_idx][pair_idx][edge_idx] <= q_add(weight_q[net_idx][pair_idx][edge_idx], mul_y);"

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"`include \"{module}_pkg.sv\"",
        "",
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {module}_pkg::*;",
        "",
        "  typedef enum logic [3:0] {",
        "    S_IDLE,",
        "    S_INIT,",
        "    S_PRED,",
        "    S_EPS,",
        "    S_BACK,",
        "    S_STATE_DERIV,",
        "    S_STATE_APPLY,",
        "    S_BIAS,",
        "    S_WUP_ALPHA,",
        "    S_WUP_APPLY,",
        "    S_DONE",
        "  } st_e;",
        "",
        "  st_e st;",
        f"  logic [{net_addr_w - 1}:0] net_idx;",
        f"  logic [{layer_addr_w - 1}:0] layer_idx;",
        f"  logic [{idx_addr_w - 1}:0] idx;",
        f"  logic [{pair_addr_w - 1}:0] pair_idx;",
        f"  logic [{edge_addr_w - 1}:0] edge_idx;",
        "  int lower_idx;",
        "  int upper_idx;",
        "  int upper_layer_idx;",
        "  q_t state_drive_q;",
        "  q_t learn_delta_q;",
        "",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t x_tick_q  [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t back_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "",
        "  q_t mul_a;",
        "  q_t mul_b;",
        "  q_t mul_y;",
        "",
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  generate",
        "    for (genvar all_n = 0; all_n < NETWORKS; all_n++) begin : G_ALL_OUT_N",
        "      for (genvar all_l = 0; all_l < LAYERS; all_l++) begin : G_ALL_OUT_L",
        "        for (genvar all_i = 0; all_i < MAX_WIDTH; all_i++) begin : G_ALL_OUT_I",
        "          if (all_i < WIDTHS[all_l]) begin : G_ACTIVE_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = x_state_q[all_n][all_l][all_i];",
        "          end else begin : G_UNUSED_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end",
        "    for (genvar out_n = 0; out_n < NETWORKS; out_n++) begin : G_FINAL_OUT_N",
        "      for (genvar out_i = 0; out_i < MAX_WIDTH; out_i++) begin : G_FINAL_OUT_I",
        "        if (out_i < WIDTHS[LAYERS-1]) begin : G_ACTIVE_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = x_state_q[out_n][LAYERS-1][out_i];",
        "        end else begin : G_UNUSED_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = Q_ZERO;",
        "        end",
        "      end",
        "    end",
        "  endgenerate",
        "",
        "  always_comb begin",
        "    lower_idx = int'(EDGES[pair_idx][edge_idx].lower);",
        "    upper_idx = int'(EDGES[pair_idx][edge_idx].upper);",
        "    upper_layer_idx = int'(pair_idx) + 1;",
        "    mul_a = Q_ZERO;",
        "    mul_b = Q_ZERO;",
        "    unique case (st)",
        "      S_PRED: begin",
        f"        mul_a = {weight_ref};",
        "        mul_b = q_phi(x_tick_q[net_idx][pair_idx][lower_idx], ACT_KINDS[pair_idx]);",
        "      end",
        "      S_BACK: begin",
        f"        mul_a = {weight_ref};",
        "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      S_STATE_DERIV: begin",
        "        mul_a = q_phi_prime(x_tick_q[net_idx][layer_idx][idx], ACT_KINDS[layer_idx]);",
        "        mul_b = back_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_STATE_APPLY: begin",
        "        mul_a = gamma_q_i;",
        "        mul_b = state_drive_q;",
        "      end",
        "      S_BIAS: begin",
        "        mul_a = alpha_q_i;",
        "        mul_b = eps_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_WUP_ALPHA: begin",
        "        mul_a = alpha_q_i;",
        "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      S_WUP_APPLY: begin",
        "        mul_a = learn_delta_q;",
        "        mul_b = q_phi(x_tick_q[net_idx][pair_idx][lower_idx], ACT_KINDS[pair_idx]);",
        "      end",
        "      default: begin",
        "        mul_a = Q_ZERO;",
        "        mul_b = Q_ZERO;",
        "      end",
        "    endcase",
        "  end",
        "  assign mul_y = q_mul(mul_a, mul_b);",
        "",
        "  task automatic advance_neuron(input st_e next_state);",
        "    begin",
        "      if (int'(idx) + 1 < WIDTHS[layer_idx]) begin",
        "        idx <= idx + 1'b1;",
        "      end else begin",
        "        idx <= '0;",
        "        if (int'(layer_idx) + 1 < LAYERS) begin",
        "          layer_idx <= layer_idx + 1'b1;",
        "        end else begin",
        "          layer_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  task automatic advance_edge(input st_e next_state);",
        "    begin",
        "      if (int'(edge_idx) + 1 < EDGE_COUNTS[pair_idx]) begin",
        "        edge_idx <= edge_idx + 1'b1;",
        "      end else begin",
        "        edge_idx <= '0;",
        "        if (int'(pair_idx) + 1 < LAYERS - 1) begin",
        "          pair_idx <= pair_idx + 1'b1;",
        "        end else begin",
        "          pair_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      net_idx <= '0;",
        "      layer_idx <= '0;",
        "      idx <= '0;",
        "      pair_idx <= '0;",
        "      edge_idx <= '0;",
        "      state_drive_q <= Q_ZERO;",
        "      learn_delta_q <= Q_ZERO;",
        "      for (int n = 0; n < NETWORKS; n++) begin",
        "        for (int l = 0; l < LAYERS; l++) begin",
        "          for (int i = 0; i < MAX_WIDTH; i++) begin",
        "            x_state_q[n][l][i] <= Q_ZERO;",
        "            x_tick_q[n][l][i] <= Q_ZERO;",
        "            eps_q[n][l][i] <= Q_ZERO;",
        bias_reset,
        "            mu_q[n][l][i] <= Q_ZERO;",
        "            back_q[n][l][i] <= Q_ZERO;",
        "          end",
        "        end",
        "        for (int lp = 0; lp < LAYERS - 1; lp++) begin",
        "          for (int e = 0; e < MAX_EDGES; e++) begin",
        weight_reset,
        "          end",
        "        end",
        "      end",
        "    end else begin",
        "      tick_o <= 1'b0;",
        "      if (load_x_i && st == S_IDLE &&",
        "          (int'(load_network_i) < NETWORKS) &&",
        "          (int'(load_layer_i) < LAYERS) &&",
        "          (int'(load_index_i) < WIDTHS[load_layer_i])) begin",
        "        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;",
        "      end",
        "",
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        "            net_idx <= '0;",
        "            layer_idx <= '0;",
        "            idx <= '0;",
        "            pair_idx <= '0;",
        "            edge_idx <= '0;",
        "            st <= S_INIT;",
        "          end",
        "        end",
        "",
        "        S_INIT: begin",
        "          x_tick_q[net_idx][layer_idx][idx] <= x_state_q[net_idx][layer_idx][idx];",
        f"          mu_q[net_idx][layer_idx][idx] <= {bias_ref};",
        "          back_q[net_idx][layer_idx][idx] <= Q_ZERO;",
        "          advance_neuron(S_PRED);",
        "        end",
        "",
        "        S_PRED: begin",
        "          mu_q[net_idx][upper_layer_idx][upper_idx] <= q_add(mu_q[net_idx][upper_layer_idx][upper_idx], mul_y);",
        "          advance_edge(S_EPS);",
        "        end",
        "",
        "        S_EPS: begin",
        "          eps_q[net_idx][layer_idx][idx] <= q_sub(x_tick_q[net_idx][layer_idx][idx], mu_q[net_idx][layer_idx][idx]);",
        "          advance_neuron(S_BACK);",
        "        end",
        "",
        "        S_BACK: begin",
        "          back_q[net_idx][pair_idx][lower_idx] <= q_add(back_q[net_idx][pair_idx][lower_idx], mul_y);",
        "          advance_edge(S_STATE_DERIV);",
        "        end",
        "",
        "        S_STATE_DERIV: begin",
        "          state_drive_q <= q_sub(mul_y, eps_q[net_idx][layer_idx][idx]);",
        "          st <= S_STATE_APPLY;",
        "        end",
        "",
        "        S_STATE_APPLY: begin",
        "          x_state_q[net_idx][layer_idx][idx] <= q_add(x_tick_q[net_idx][layer_idx][idx], mul_y);",
        "          st <= S_STATE_DERIV;",
        f"          advance_neuron((learn_enable_i && {can_learn_bias}) ? S_BIAS : S_DONE);",
        "        end",
        "",
        "        S_BIAS: begin",
        bias_update,
        f"          advance_neuron({can_learn_weight} ? S_WUP_ALPHA : S_DONE);",
        "        end",
        "",
        "        S_WUP_ALPHA: begin",
        "          learn_delta_q <= mul_y;",
        "          st <= S_WUP_APPLY;",
        "        end",
        "",
        "        S_WUP_APPLY: begin",
        weight_update,
        "          st <= S_WUP_ALPHA;",
        "          advance_edge(S_DONE);",
        "        end",
        "",
        "        S_DONE: begin",
        "          tick_o <= 1'b1;",
        "          st <= S_IDLE;",
        "        end",
        "",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    if not frozen_params:
        insert_at = lines.index("  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];")
        lines[insert_at:insert_at] = [
            "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
            "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_local_core_role_rtl(
    path: Path,
    *,
    module: str,
    pkg_module: str,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    role_latency = 4 * total_neurons + 2 * active_edges + 1
    latency_w = clog2_width(role_latency + 1)
    core_module = sv_ident(f"{module}_neuron_core")

    wire_lines: list[str] = []
    inst_lines: list[str] = []
    output_lines: list[str] = []
    mu_init_lines: list[str] = []
    pred_lines: list[str] = []
    back_lines: list[str] = []
    param_lines: list[str] = []
    param_reset_lines: list[str] = []
    param_update_lines: list[str] = []
    debug_lines: list[str] = []
    can_learn_bias = (not frozen_params) and learn_mode in {"full", "bias-only"}
    can_learn_weight = (not frozen_params) and learn_mode == "full"
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(max_width):
                x_name = sv_ident(f"x_n{n}_l{l}_i{i}")
                eps_name = sv_ident(f"eps_n{n}_l{l}_i{i}")
                eps_state_name = sv_ident(f"eps_state_n{n}_l{l}_i{i}")
                mu_name = sv_ident(f"mu_n{n}_l{l}_i{i}")
                back_name = sv_ident(f"back_n{n}_l{l}_i{i}")
                wire_lines.extend([f"  q_t {x_name};", f"  q_t {eps_name};", f"  q_t {eps_state_name};", f"  q_t {mu_name};", f"  q_t {back_name};"])
                dst = (n * layers * max_width + l * max_width + i) * 14
                final_dst = (n * max_width + i) * 14
                if i < width:
                    inst_lines.extend(
                        [
                            f"  {core_module} #(.LAYER_IDX({l}), .NEURON_IDX({i}), .ACT_KIND_LOCAL(ACT_KINDS[{l}])) u_core_n{n}_l{l}_i{i} (",
                            "    .clk(clk),",
                            "    .rst_n(rst_n),",
                            "    .state_reset_i(state_reset_i),",
                            f"    .load_i(load_x_i && st == S_IDLE && load_network_i == {net_addr_w}'d{n} && load_layer_i == {layer_addr_w}'d{l} && load_index_i == {idx_addr_w}'d{i}),",
                            "    .load_value_q_i(load_value_q_i),",
                            "    .update_i(update_cores),",
                            "    .gamma_q_i(gamma_q_i),",
                            f"    .mu_q_i({mu_name}),",
                            f"    .back_q_i({back_name}),",
                            f"    .x_q_o({x_name}),",
                            f"    .eps_q_o({eps_name}),",
                            f"    .eps_state_q_o({eps_state_name})",
                            "  );",
                            "",
                        ]
                    )
                    output_lines.append(f"  assign all_x_flat_q_o[{dst} +: 14] = {x_name};")
                    if l == layers - 1:
                        output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = {x_name};")
                    elif l == 0:
                        pass
                else:
                    output_lines.append(f"  assign all_x_flat_q_o[{dst} +: 14] = Q_ZERO;")
                    if l == layers - 1:
                        output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;")
                if i < width and not frozen_params:
                    bias_name = sv_ident(f"bias_n{n}_l{l}_i{i}")
                    param_lines.append(f"  q_t {bias_name};")
                    param_reset_lines.append(f"      {bias_name} <= INIT_BIAS_Q[{l}][{i}];")
                    if can_learn_bias:
                        param_update_lines.append(f"      if (learn_enable_i && update_cores) {bias_name} <= q_add({bias_name}, q_mul(alpha_q_i, {eps_name}));")
                    mu_init_lines.append(f"    {mu_name} = {bias_name};")
                else:
                    mu_init_lines.append(f"    {mu_name} = {'INIT_BIAS_Q[%d][%d]' % (l, i) if i < width else 'Q_ZERO'};")
                mu_init_lines.append(f"    {back_name} = Q_ZERO;")
                debug_lines.append(f"  assign x_state_q[{n}][{l}][{i}] = {x_name if i < width else 'Q_ZERO'};")
                debug_lines.append(f"  assign eps_q[{n}][{l}][{i}] = {eps_state_name if i < width else 'Q_ZERO'};")
                if i < width and not frozen_params:
                    debug_lines.append(f"  assign bias_q[{n}][{l}][{i}] = {bias_name};")
                else:
                    debug_lines.append(f"  assign bias_q[{n}][{l}][{i}] = {'INIT_BIAS_Q[%d][%d]' % (l, i) if i < width else 'Q_ZERO'};")
    for n in range(networks):
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            for edge_idx, edge in enumerate(edges):
                assert isinstance(edge, dict)
                lower = int(edge["lower"])
                upper = int(edge["upper"])
                lower_x = sv_ident(f"x_n{n}_l{pair_idx}_i{lower}")
                upper_mu = sv_ident(f"mu_n{n}_l{pair_idx + 1}_i{upper}")
                upper_eps = sv_ident(f"eps_n{n}_l{pair_idx + 1}_i{upper}")
                lower_back = sv_ident(f"back_n{n}_l{pair_idx}_i{lower}")
                if frozen_params:
                    weight_ref = f"INIT_WEIGHT_Q[{pair_idx}][{edge_idx}]"
                else:
                    weight_ref = sv_ident(f"weight_n{n}_p{pair_idx}_e{edge_idx}")
                    param_lines.append(f"  q_t {weight_ref};")
                    param_reset_lines.append(f"      {weight_ref} <= INIT_WEIGHT_Q[{pair_idx}][{edge_idx}];")
                    if can_learn_weight:
                        param_update_lines.append(f"      if (learn_enable_i && update_cores) {weight_ref} <= q_add({weight_ref}, q_mul(q_mul(alpha_q_i, {upper_eps}), q_phi({lower_x}, ACT_KINDS[{pair_idx}])));")
                pred_lines.append(f"    {upper_mu} = q_add({upper_mu}, q_mul({weight_ref}, q_phi({lower_x}, ACT_KINDS[{pair_idx}])));")
                back_lines.append(f"    {lower_back} = q_add({lower_back}, q_mul({weight_ref}, {upper_eps}));")
                debug_lines.append(f"  assign weight_q[{n}][{pair_idx}][{edge_idx}] = {weight_ref};")
    for n in range(networks):
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            for edge_idx in range(int(pair["active_edges"]), max_edges):  # type: ignore[index]
                debug_lines.append(f"  assign weight_q[{n}][{pair_idx}][{edge_idx}] = Q_ZERO;")
    for n in range(networks):
        for i in range(widths[-1], max_width):
            final_dst = (n * max_width + i) * 14
            if f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;" not in output_lines:
                output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;")

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {core_module} #(",
        "    parameter int LAYER_IDX = 0,",
        "    parameter int NEURON_IDX = 0,",
        "    parameter int ACT_KIND_LOCAL = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic load_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    input  logic update_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic signed [13:0] mu_q_i,",
        "    input  logic signed [13:0] back_q_i,",
        "    output logic signed [13:0] x_q_o,",
        "    output logic signed [13:0] eps_q_o,",
        "    output logic signed [13:0] eps_state_q_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  q_t x_q;",
        "  q_t eps_q;",
        "  q_t eps_next_q;",
        "  q_t state_drive_q;",
        "  q_t x_next_q;",
        "  assign eps_next_q = q_sub(x_q, mu_q_i);",
        "  assign state_drive_q = q_sub(q_mul(q_phi_prime(x_q, ACT_KIND_LOCAL), back_q_i), eps_next_q);",
        "  assign x_next_q = q_add(x_q, q_mul(gamma_q_i, state_drive_q));",
        "  assign x_q_o = x_q;",
        "  assign eps_q_o = eps_next_q;",
        "  assign eps_state_q_o = eps_q;",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      x_q <= Q_ZERO;",
        "      eps_q <= Q_ZERO;",
        "    end else begin",
        "      if (load_i) x_q <= load_value_q_i;",
        "      else if (update_i) x_q <= x_next_q;",
        "      if (update_i) eps_q <= eps_next_q;",
        "    end",
        "  end",
        "endmodule",
        "",
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  typedef enum logic [1:0] {S_IDLE, S_BUSY} st_e;",
        "  st_e st;",
        f"  logic [{latency_w - 1}:0] wait_count;",
        "  logic update_cores;",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
        *param_lines,
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "  assign update_cores = (st == S_IDLE) && tick_i;",
        "  always_comb begin",
        *mu_init_lines,
        "",
        *pred_lines,
        "",
        *back_lines,
        "  end",
        "",
        *wire_lines,
        "",
        *debug_lines,
        "",
        *inst_lines,
        *output_lines,
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      wait_count <= '0;",
        *param_reset_lines,
        "    end else begin",
        "      tick_o <= 1'b0;",
        *param_update_lines,
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        f"            wait_count <= {latency_w}'d{role_latency};",
        "            st <= S_BUSY;",
        "          end",
        "        end",
        "        S_BUSY: begin",
        "          if (wait_count <= 1) begin",
        "            tick_o <= 1'b1;",
        "            wait_count <= '0;",
        "            st <= S_IDLE;",
        "          end else begin",
        "            wait_count <= wait_count - 1'b1;",
        "          end",
        "        end",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def artifact_keys(path: Path) -> set[str]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return set(data.files)


def artifact_meta(path: Path) -> dict[str, object]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return json.loads(str(data["meta_json"]))


def artifact_engine_kernels(meta: dict[str, object]) -> list[str]:
    roles = meta.get("roles")
    if isinstance(roles, dict):
        kernels = [kernel for kernel in ENGINE_KERNELS if kernel in roles]
        if kernels:
            missing = [kernel for kernel in ENGINE_KERNELS if kernel not in kernels]
            if missing:
                raise ValueError(f"artifact roles missing engine kernels: {', '.join(missing)}")
            return kernels
    return ENGINE_KERNELS


def physical_fixed_roles(meta: dict[str, object], setting: str) -> set[str]:
    normalized = setting.strip().lower()
    if normalized in {"", "none"}:
        return set()
    if normalized == "auto":
        online = meta.get("online_learning")
        if isinstance(online, dict) and online.get("fixed_g") is True:
            roles = {"value"}
            if online.get("policy_adaptation") == "frozen":
                roles.add("policy")
            return roles
        return set()
    return {role.strip() for role in normalized.split(",") if role.strip()}

"""
manifest is a hardware recipe for one PC network/role
.npz artifact
-> manifest.py
-> manifest JSON

tells RTL generation:
how many layers
how many neurons per layer
which actiation each layer uses
which local-neighbor edges exist
what each edge weight is
what each bias is
which roles are fixed/plastic
"""

def write_role_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    manifest: dict[str, object],
    ticks: int,
) -> None:
    from tb_gen import q_from_float, sv_q

    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(len(widths))
    idx_addr_w = clog2_width(max_width)
    final_bits = networks * max_width * 14
    all_bits = networks * len(widths) * max_width * 14
    active_edges = int(manifest["active_edges_per_network"])
    total_neurons = int(manifest["logical_neurons_total"])
    default_init = [
        q_from_float(1.0),
        q_from_float(-0.5),
        q_from_float(0.25),
        q_from_float(0.0),
        q_from_float(0.75),
        q_from_float(-1.0),
        q_from_float(0.125),
        q_from_float(0.5),
    ][: widths[0]]
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed [{final_bits - 1}:0] ref_final_x_flat_q_o;",
        f"  logic signed [{final_bits - 1}:0] dut_final_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] ref_all_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] dut_all_x_flat_q_o;",
        "  logic [31:0] ref_active_edges_per_network_o;",
        "  logic [31:0] dut_active_edges_per_network_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .load_x_i(load_x_i),",
                "    .load_network_i(load_network_i),",
                "    .load_layer_i(load_layer_i),",
                "    .load_index_i(load_index_i),",
                "    .load_value_q_i(load_value_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .final_x_flat_q_o({prefix}_final_x_flat_q_o),",
                f"    .all_x_flat_q_o({prefix}_all_x_flat_q_o),",
                f"    .active_edges_per_network_o({prefix}_active_edges_per_network_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
            "    begin",
            "      @(negedge clk);",
            "      load_network_i = '0;",
            "      load_layer_i = layer;",
            "      load_index_i = idx;",
            "      load_value_q_i = value;",
            "      load_x_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      load_x_i = 1'b0;",
            "    end",
            "  endtask",
            "",
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_final_x_flat_q_o !== dut_final_x_flat_q_o) $fatal(1, \"final output mismatch on tick %0d\", tick_no);",
            "          if (ref_all_x_flat_q_o !== dut_all_x_flat_q_o) $fatal(1, \"all-state output mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(default_init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def kernel_widths(kernel: str, hidden: int, meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        roles = meta.get("roles")
        if isinstance(roles, dict):
            spec = roles.get(kernel)
            if isinstance(spec, dict) and "widths" in spec:
                widths = [int(v) for v in spec["widths"]]  # type: ignore[index]
                if len(widths) < 2 or any(width <= 0 for width in widths):
                    raise ValueError(f"invalid artifact widths for {kernel}: {widths}")
                return widths
    if kernel in {"value", "policy"}:
        return [2, hidden, 4]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [4, hidden, top_dim]
    raise ValueError(f"unsupported engine kernel: {kernel}")


def q_bus_bits(width: int) -> int:
    return max(width, 1) * 14


def q_bus_decl(width: int) -> str:
    return f"[{q_bus_bits(width) - 1}:0]"

"""
Creates the five-role inference engine RTL wrapper
Writes a SystemVerilog file that instantiates:
encoder, transition, decoder, policy, and value networks
"""
def write_engine_top(path: Path, *, module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> None:
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    role_meta = {}
    for role, _block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        role_meta[role] = {
            "widths": widths,
            "layers": len(widths),
            "bottom": widths[0],
            "top": widths[-1],
            "max_width": max(widths),
        }
    required = {"encoder", "transition", "decoder", "policy", "value"}
    missing_roles = sorted(required - set(role_meta))
    if missing_roles:
        raise ValueError(f"engine requires roles: {', '.join(missing_roles)}")
    encoder = role_meta["encoder"]
    transition = role_meta["transition"]
    decoder = role_meta["decoder"]
    policy = role_meta["policy"]
    value = role_meta["value"]
    obs_load_count = max(int(encoder["bottom"]), int(transition["bottom"]))
    latent_load_count = int(encoder["top"])
    load_count = max(obs_load_count, latent_load_count)
    load_idx_w = clog2_width(load_count)
    obs_bits = q_bus_decl(obs_load_count)
    latent_bits = q_bus_decl(latent_load_count)
    action_bits = q_bus_decl(int(policy["top"]))
    value_bits = q_bus_decl(int(value["top"]))
    decoder_bits = q_bus_decl(int(decoder["top"]))
    transition_bits = q_bus_decl(int(transition["top"]))

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        f"    input  logic signed {obs_bits} observation_q_i,",
        f"    input  logic signed {obs_bits} transition_context_q_i,",
        "    output logic tick_o,",
        f"    output logic signed {action_bits} action_q_o,",
        f"    output logic signed {value_bits} value_q_o,",
        f"    output logic signed {latent_bits} latent_state_q_o,",
        f"    output logic signed {decoder_bits} decoder_recon_q_o,",
        f"    output logic signed {transition_bits} transition_prediction_q_o,",
        "    output logic [31:0] active_edges_per_engine_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        "",
        f"  assign active_edges_per_engine_o = 32'd{total_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  typedef enum logic [2:0] {",
        "    E_IDLE,",
        "    E_LOAD_OBS,",
        "    E_TICK_ENCODER,",
        "    E_LOAD_LATENT,",
        "    E_TICK_ROLES,",
        "    E_DONE",
        "  } engine_st_e;",
        "",
        "  engine_st_e engine_st_q;",
        f"  logic [{load_idx_w - 1}:0] load_idx_q;",
        f"  logic signed {obs_bits} observation_shift_q;",
        f"  logic signed {obs_bits} transition_context_shift_q;",
        f"  logic signed {latent_bits} latent_shift_q;",
        "",
    ]

    role_done_terms = []
    for role, block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        final_width = networks * max(widths) * 14
        net_addr_w = clog2_width(networks)
        layer_addr_w = clog2_width(len(widths))
        idx_addr_w = clog2_width(max(widths))
        load_layer_width = max(layer_addr_w, 1)
        tick_wire = f"{role}_tick_o"
        tick_in_wire = f"{role}_tick_i"
        done_wire = f"{role}_done_q"
        started_wire = f"{role}_started_q"
        load_wire = f"{role}_load_x"
        load_layer_wire = f"{role}_load_layer"
        load_value_wire = f"{role}_load_value_q"
        final_wire = f"{role}_final_x_flat_q"
        if role != "encoder":
            role_done_terms.append(f"{done_wire}")
        lines.extend(
            [
                f"  logic {tick_in_wire};",
                f"  logic {tick_wire};",
                f"  logic {done_wire};",
                f"  logic {started_wire};",
                f"  logic {load_wire};",
                f"  logic [{load_layer_width - 1}:0] {load_layer_wire};",
                f"  logic signed [13:0] {load_value_wire};",
                f"  logic signed [{final_width - 1}:0] {final_wire};",
                "",
                f"  {block_module} u_{role} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                f"    .tick_i({tick_in_wire}),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                f"    .load_x_i({load_wire}),",
                f"    .load_network_i({net_addr_w}'d0),",
                f"    .load_layer_i({layer_addr_w}'({load_layer_wire})),",
                f"    .load_index_i({idx_addr_w}'(load_idx_q)),",
                f"    .load_value_q_i({load_value_wire}),",
                f"    .tick_o({tick_wire}),",
                f"    .final_x_flat_q_o({final_wire})",
                "  );",
                "",
            ]
        )
    encoder_top_slice = "latent_shift_q[13:0]"
    all_roles_done = " & ".join(role_done_terms)
    lines.extend(
        [
            f"  assign latent_state_q_o = encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            f"  assign decoder_recon_q_o = decoder_final_x_flat_q[{q_bus_bits(int(decoder['top'])) - 1}:0];",
            f"  assign transition_prediction_q_o = transition_final_x_flat_q[{q_bus_bits(int(transition['top'])) - 1}:0];",
            f"  assign action_q_o = policy_final_x_flat_q[{q_bus_bits(int(policy['top'])) - 1}:0];",
            f"  assign value_q_o = value_final_x_flat_q[{q_bus_bits(int(value['top'])) - 1}:0];",
            "",
            "  always_comb begin",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.extend(
            [
                f"    {role}_tick_i = 1'b0;",
                f"    {role}_load_x = 1'b0;",
                f"    {role}_load_layer = '0;",
                f"    {role}_load_value_q = 14'sd0;",
            ]
        )
    lines.extend(
        [
            "    unique case (engine_st_q)",
            "      E_LOAD_OBS: begin",
            f"        encoder_load_x = (load_idx_q < {int(encoder['bottom'])});",
            "        encoder_load_layer = '0;",
            "        encoder_load_value_q = observation_shift_q[13:0];",
            f"        transition_load_x = (load_idx_q < {int(transition['bottom'])});",
            "        transition_load_layer = '0;",
            "        transition_load_value_q = transition_context_shift_q[13:0];",
            "      end",
            "      E_TICK_ENCODER: begin",
            "        encoder_tick_i = !encoder_done_q && !encoder_started_q;",
            "      end",
            "      E_LOAD_LATENT: begin",
            f"        policy_load_x = (load_idx_q < {int(policy['bottom'])});",
            "        policy_load_layer = '0;",
            f"        policy_load_value_q = {encoder_top_slice};",
            f"        value_load_x = (load_idx_q < {int(value['bottom'])});",
            "        value_load_layer = '0;",
            f"        value_load_value_q = {encoder_top_slice};",
            f"        decoder_load_x = (load_idx_q < {int(decoder['top'])});",
            f"        decoder_load_layer = {clog2_width(decoder['layers'])}'d{int(decoder['layers']) - 1};",
            f"        decoder_load_value_q = {encoder_top_slice};",
            "      end",
            "      E_TICK_ROLES: begin",
            "        transition_tick_i = !transition_done_q && !transition_started_q;",
            "        decoder_tick_i = !decoder_done_q && !decoder_started_q;",
            "        policy_tick_i = !policy_done_q && !policy_started_q;",
            "        value_tick_i = !value_done_q && !value_started_q;",
            "      end",
            "      default: begin",
            "      end",
            "    endcase",
            "  end",
            "",
            "  always_ff @(posedge clk) begin",
            "    if (!rst_n || state_reset_i) begin",
            "      engine_st_q <= E_IDLE;",
            "      load_idx_q <= '0;",
            "      observation_shift_q <= '0;",
            "      transition_context_shift_q <= '0;",
            "      latent_shift_q <= '0;",
            "      tick_o <= 1'b0;",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.append(f"      {role}_done_q <= 1'b0;")
        lines.append(f"      {role}_started_q <= 1'b0;")
    lines.extend(
        [
            "    end else begin",
            "      tick_o <= 1'b0;",
            "      if (encoder_tick_o) encoder_done_q <= 1'b1;",
            "      if (transition_tick_o) transition_done_q <= 1'b1;",
            "      if (decoder_tick_o) decoder_done_q <= 1'b1;",
            "      if (policy_tick_o) policy_done_q <= 1'b1;",
            "      if (value_tick_o) value_done_q <= 1'b1;",
            "      if (encoder_tick_i) encoder_started_q <= 1'b1;",
            "      if (transition_tick_i) transition_started_q <= 1'b1;",
            "      if (decoder_tick_i) decoder_started_q <= 1'b1;",
            "      if (policy_tick_i) policy_started_q <= 1'b1;",
            "      if (value_tick_i) value_started_q <= 1'b1;",
            "",
            "      unique case (engine_st_q)",
            "        E_IDLE: begin",
            "          if (tick_i) begin",
            "            load_idx_q <= '0;",
            "            observation_shift_q <= observation_q_i;",
            "            transition_context_shift_q <= transition_context_q_i;",
            "            encoder_done_q <= 1'b0;",
            "            encoder_started_q <= 1'b0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_LOAD_OBS;",
            "          end",
            "        end",
            "        E_LOAD_OBS: begin",
            "          observation_shift_q <= observation_shift_q >>> 14;",
            "          transition_context_shift_q <= transition_context_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{obs_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            engine_st_q <= E_TICK_ENCODER;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ENCODER: begin",
            "          if (encoder_tick_o) begin",
            "            load_idx_q <= '0;",
            f"            latent_shift_q <= encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            "            engine_st_q <= E_LOAD_LATENT;",
            "          end",
            "        end",
            "        E_LOAD_LATENT: begin",
            "          latent_shift_q <= latent_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{latent_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_TICK_ROLES;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ROLES: begin",
            f"          if ({all_roles_done}) begin",
            "            engine_st_q <= E_DONE;",
            "          end",
            "        end",
            "        E_DONE: begin",
            "          tick_o <= 1'b1;",
            "          engine_st_q <= E_IDLE;",
            "        end",
            "        default: engine_st_q <= E_IDLE;",
            "      endcase",
            "    end",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

"""
RTL version A vs RTL version B

In this repo, it is used for:
original engine RTL
vs
local-core engine RTL
"""
def write_engine_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> None:
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, _block_module, manifest in blocks
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    obs_values = [1024, -512, 256, 0, 768, -1024, 128, 512][:obs_count]
    transition_values = [-256, 640, -128, 384, 0, 1024, -768, 256][:obs_count]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed {q_bus_decl(action_count)} ref_action_q_o;",
        f"  logic signed {q_bus_decl(action_count)} dut_action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} ref_value_q_o;",
        f"  logic signed {q_bus_decl(value_count)} dut_value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} ref_latent_state_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} dut_latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} ref_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} dut_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} ref_transition_prediction_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} dut_transition_prediction_q_o;",
        "  logic [31:0] ref_active_edges_per_engine_o;",
        "  logic [31:0] dut_active_edges_per_engine_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .observation_q_i(observation_q_i),",
                "    .transition_context_q_i(transition_context_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .action_q_o({prefix}_action_q_o),",
                f"    .value_q_o({prefix}_value_q_o),",
                f"    .latent_state_q_o({prefix}_latent_state_q_o),",
                f"    .decoder_recon_q_o({prefix}_decoder_recon_q_o),",
                f"    .transition_prediction_q_o({prefix}_transition_prediction_q_o),",
                f"    .active_edges_per_engine_o({prefix}_active_edges_per_engine_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 200000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"engine tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_action_q_o !== dut_action_q_o) $fatal(1, \"action mismatch on tick %0d\", tick_no);",
            "          if (ref_value_q_o !== dut_value_q_o) $fatal(1, \"value mismatch on tick %0d\", tick_no);",
            "          if (ref_latent_state_q_o !== dut_latent_state_q_o) $fatal(1, \"latent mismatch on tick %0d\", tick_no);",
            "          if (ref_decoder_recon_q_o !== dut_decoder_recon_q_o) $fatal(1, \"decoder mismatch on tick %0d\", tick_no);",
            "          if (ref_transition_prediction_q_o !== dut_transition_prediction_q_o) $fatal(1, \"transition mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for engine tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(obs_values):
        lines.append(f"    observation_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for idx, value in enumerate(transition_values):
        lines.append(f"    transition_context_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

"""
Given the five role manifests,
compute expected engine outputs in Python,
then write a SystemVerilog testbench that checks the RTL engine matches them
"""
def write_engine_equiv_tb(
    path: Path,
    *,
    module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> str:
    from tb_gen import simulate, sv_q

    manifests = {role: manifest for role, _block_module, manifest in blocks}
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, manifest in manifests.items()
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    # Keep smoke-test stimuli inside signed 14-bit Q4.10 range even for wide
    # Humanoid-scale observation vectors.
    obs_q = [((idx % 64) - 32) * 16 for idx in range(obs_count)]
    transition_context_q = [((idx % 64) - 32) * 8 for idx in range(obs_count)]
    role_state: dict[str, list[list[int]] | None] = {role: None for role in role_widths}

    def initial_for(role: str, overrides: dict[int, list[int]]) -> dict[int, list[int]]:
        initial: dict[int, list[int]] = {}
        prior = role_state[role]
        if prior is not None:
            for layer_idx, width in enumerate(role_widths[role]):
                initial[layer_idx] = prior[layer_idx][:width]
        for layer_idx, values in overrides.items():
            initial[layer_idx] = values[: role_widths[role][layer_idx]]
        return initial

    expected_by_tick = []
    for _ in range(max(ticks, 1)):
        encoder_x, *_ = simulate(
            manifests["encoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("encoder", {0: obs_q[: role_widths["encoder"][0]]}),
        )
        role_state["encoder"] = encoder_x[0]
        latent_q = encoder_x[0][-1][:latent_count]

        transition_x, *_ = simulate(
            manifests["transition"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("transition", {0: transition_context_q[: role_widths["transition"][0]]}),
        )
        role_state["transition"] = transition_x[0]

        decoder_x, *_ = simulate(
            manifests["decoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("decoder", {len(role_widths["decoder"]) - 1: latent_q[: role_widths["decoder"][-1]]}),
        )
        role_state["decoder"] = decoder_x[0]

        policy_x, *_ = simulate(
            manifests["policy"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("policy", {0: latent_q[: role_widths["policy"][0]]}),
        )
        role_state["policy"] = policy_x[0]

        value_x, *_ = simulate(
            manifests["value"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("value", {0: latent_q[: role_widths["value"][0]]}),
        )
        role_state["value"] = value_x[0]

        expected_by_tick.append(
            {
                "latent_state_q_o": latent_q,
                "action_q_o": policy_x[0][-1][:action_count],
                "value_q_o": value_x[0][-1][:value_count],
                "decoder_recon_q_o": decoder_x[0][-1][:decoder_count],
                "transition_prediction_q_o": transition_x[0][-1][:transition_count],
            }
        )
    tb_module = f"tb_{module}_engine_equiv"
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic tick_o;",
        f"  logic signed {q_bus_decl(action_count)} action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} transition_prediction_q_o;",
        "  logic [31:0] active_edges_per_engine_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "  logic seen_tick;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .observation_q_i(observation_q_i),",
        "    .transition_context_q_i(transition_context_q_i),",
        "    .tick_o(tick_o),",
        "    .action_q_o(action_q_o),",
        "    .value_q_o(value_q_o),",
        "    .latent_state_q_o(latent_state_q_o),",
        "    .decoder_recon_q_o(decoder_recon_q_o),",
        "    .transition_prediction_q_o(transition_prediction_q_o),",
        "    .active_edges_per_engine_o(active_edges_per_engine_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        "  initial begin",
    ]
    for idx, value in enumerate(obs_q):
        lines.append(f"    observation_q_i[({idx}*14) +: 14] = {sv_q(value)};")
        lines.append(f"    transition_context_q_i[({idx}*14) +: 14] = {sv_q(transition_context_q[idx])};")
    lines.extend(
        [
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"engine edge count mismatch\");",
            f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"engine neuron count mismatch\");",
        ]
    )
    for tick_idx, expected in enumerate(expected_by_tick):
        lines.extend(
            [
                "    @(negedge clk);",
                "    tick_i = 1'b1;",
                "    @(posedge clk);",
                "    @(negedge clk);",
                "    tick_i = 1'b0;",
                "    seen_tick = 1'b0;",
                "    for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
                "      @(posedge clk);",
                "      if (tick_o) begin",
                "        seen_tick = 1'b1;",
                "        @(negedge clk);",
                "        #1;",
                "        break;",
                "      end",
                "    end",
                f"    if (!seen_tick) $fatal(1, \"engine tick_o did not rise on timestep {tick_idx + 1}\");",
            ]
        )
        for signal, values in expected.items():
            for idx, value in enumerate(values):
                lines.append(
                    f"    if ({signal}[({idx}*14) +: 14] !== {sv_q(value)}) "
                    f"$fatal(1, \"timestep {tick_idx + 1} {signal} idx {idx} mismatch: got %0d\", {signal}[({idx}*14) +: 14]);"
                )
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return tb_module

def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a local-neighbor manifest from a Python artifact, generate RTL, generate equivalence testbenches, and run Verilator.")
    legacy_help = argparse.SUPPRESS
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--engine", choices=["cartpole", "artifact"], default="artifact")
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--emit-local-core-role-rtl", action="store_true", help="Emit local neuron-core role RTL and compare it against reference RTL.")
    parser.add_argument("--module", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument("--physical-fixed-roles", default="auto", help="Comma-separated engine roles whose weights/biases synthesize as constants. Use 'auto' for fixed-G artifacts, or 'none' to disable.")
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--skip-learn", action="store_true")
    parser.add_argument("--skip-verilator", action="store_true")
    parser.add_argument("--run-openlane", action="store_true")
    parser.add_argument("--prepare-openlane", action="store_true")
    parser.add_argument("--openlane-roles", default="all")
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    parser.add_argument("--openlane-timeout-min", type=int, default=30)
    parser.add_argument("--openlane-heuristic-diodes", action="store_true", help=legacy_help)
    parser.add_argument("--openlane-diode-on-ports", choices=["none", "in", "out", "both"], default="none", help=legacy_help)
    parser.add_argument("--openlane-grt-ant-iters", type=int, default=8, help=legacy_help)
    parser.add_argument("--openlane-grt-ant-margin", type=int, default=10, help=legacy_help)
    parser.add_argument("--openlane-core-util", type=int, default=6)
    parser.add_argument("--openlane-density", type=float, default=None)
    parser.add_argument("--prepare-role-parent", action="store_true")
    parser.add_argument("--run-role-parent", action="store_true")
    parser.add_argument("--reuse-role-macros", action="store_true", help="Skip role hardening and reuse existing hardened role macro artifacts for parent composition.")
    parser.add_argument("--role-local-parent", action="store_true", help="Expose one external access port group per role instead of a shared serialized parent bus.")
    parser.add_argument("--orfs-direct-droute-parent", action="store_true", help="After parent global routing, finish detailed route with openroad/orfs:latest and stream out GDS.")
    parser.add_argument("--role-macro-work-dir", type=Path, default=None, help="OpenLane work dir containing hardened whole-role runs.")
    args = parser.parse_args()
    if args.prepare_openlane or args.run_openlane or args.prepare_role_parent or args.run_role_parent:
        args.emit_local_core_role_rtl = True
    artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")

    meta = artifact_meta(artifact)
    task_name = sv_ident(str(meta.get("task_name", args.engine or "cartpole")))
    module = sv_ident(args.module or f"{task_name}_engine_local_q4_10")
    out_dir = args.out_dir if args.out_dir is not None else Path("runs") / f"{module}_flow"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    rtl_dir = out_dir / "generated"
    tb_dir = out_dir / "tb"

    keys = artifact_keys(artifact)
    hidden = int(meta["hidden"])
    kernels = artifact_engine_kernels(meta)
    fixed_roles = physical_fixed_roles(meta, args.physical_fixed_roles)
    unknown_fixed = sorted(fixed_roles - set(kernels))
    if unknown_fixed:
        raise SystemExit(f"--physical-fixed-roles contains roles not in artifact: {', '.join(unknown_fixed)}")
    blocks: list[tuple[str, str, dict[str, object]]] = []
    local_core_blocks: list[tuple[str, str, dict[str, object]]] = []
    local_core_sources: list[Path] = []
    for kernel in kernels:
        block_module = sv_ident(f"{module}_{kernel}")
        topology_json = out_dir / f"{block_module}_topology.json"
        topology_md = out_dir / f"{block_module}_topology.md"
        cmd = [sys.executable, "02_scripts/manifest.py", "--degree", str(args.degree), "--networks", "1", "--out-json", str(topology_json), "--out-md", str(topology_md)]
        if f"{kernel}_W0" in keys:
            cmd.extend(["--artifact", str(artifact), "--kernel", kernel])
        else:
            widths = ",".join(str(width) for width in kernel_widths(kernel, hidden, meta))
            cmd.extend(["--widths", widths])
        run(cmd)
        role_is_fixed = kernel in fixed_roles
        role_learn_mode = "none" if role_is_fixed else args.learn_mode
        role_manifest = load_json(topology_json)
        rtl_dir.mkdir(parents=True, exist_ok=True)
        write_pkg(rtl_dir / f"{block_module}_pkg.sv", module=block_module, manifest=role_manifest)
        write_reference_role_rtl(rtl_dir / f"{block_module}.sv", module=block_module, manifest=role_manifest, learn_mode=role_learn_mode, frozen_params=role_is_fixed)

        tests = [(f"tb_{block_module}_equiv", False)]
        if not args.skip_learn and not role_is_fixed:
            tests.append((f"tb_{block_module}_learn_equiv", True))
        for tb_module, learn in tests:
            tb_sv = tb_dir / f"{tb_module}.sv"
            cmd = [sys.executable, "02_scripts/tb_gen.py", "--topology-json", str(topology_json), "--module", block_module, "--out-sv", str(tb_sv), "--ticks", str(args.ticks)]
            if learn:
                cmd.append("--learn")
            run(cmd)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                run(["./02_scripts/run_test.sh", rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(rtl_dir / f"{block_module}.sv")], env=env)
        blocks.append((kernel, block_module, load_json(topology_json)))
        if args.emit_local_core_role_rtl:
            local_core_module_role = sv_ident(f"{block_module}_local_core")
            local_core_module_role_sv = rtl_dir / f"{local_core_module_role}.sv"
            write_local_core_role_rtl(local_core_module_role_sv, module=local_core_module_role, pkg_module=block_module, manifest=blocks[-1][2], learn_mode=role_learn_mode, frozen_params=role_is_fixed)
            local_core_blocks.append((kernel, local_core_module_role, blocks[-1][2]))
            local_core_sources.append(local_core_module_role_sv)
            local_core_tests = [(f"tb_{local_core_module_role}_equiv", False)]
            if not args.skip_learn and not role_is_fixed:
                local_core_tests.append((f"tb_{local_core_module_role}_learn_equiv", True))
            for tb_module, learn in local_core_tests:
                tb_sv = tb_dir / f"{tb_module}.sv"
                cmd = [sys.executable, "02_scripts/tb_gen.py", "--topology-json", str(topology_json), "--module", local_core_module_role, "--out-sv", str(tb_sv), "--ticks", str(args.ticks)]
                if learn:
                    cmd.append("--learn")
                run(cmd)
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                    run(["./02_scripts/run_test.sh", rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(local_core_module_role_sv)], env=env)
            compare_tb = tb_dir / f"tb_{block_module}_vs_local_core_equiv.sv"
            compare_tb_module = f"tb_{block_module}_vs_local_core_equiv"
            write_role_compare_tb(compare_tb, ref_module=block_module, dut_module=local_core_module_role, tb_module=compare_tb_module, manifest=blocks[-1][2], ticks=args.ticks)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                run(["./02_scripts/run_test.sh", rel(compare_tb), compare_tb_module, "-I" + rel(rtl_dir), rel(rtl_dir / f"{block_module}.sv"), rel(local_core_module_role_sv)], env=env)
    engine_sv = rtl_dir / f"{module}.sv"
    write_engine_top(engine_sv, module=module, blocks=blocks)
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    tb_sv = tb_dir / f"tb_{module}_engine_equiv.sv"
    tb_module = write_engine_equiv_tb(tb_sv, module=module, blocks=blocks, total_edges=total_edges, total_neurons=total_neurons, ticks=args.ticks)
    if not args.skip_verilator:
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
        rtl_sources = [rel(rtl_dir / f"{block_module}.sv") for _, block_module, _ in blocks]
        run(["./02_scripts/run_test.sh", rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(engine_sv), *rtl_sources], env=env)

    if args.emit_local_core_role_rtl:
        if len(local_core_blocks) != len(blocks):
            raise SystemExit("local-core engine compare requires local-core RTL for every role")
        local_core_engine_module = sv_ident(f"{module}_local_core")
        local_core_engine_sv = rtl_dir / f"{local_core_engine_module}.sv"
        write_engine_top(local_core_engine_sv, module=local_core_engine_module, blocks=local_core_blocks)
        compare_tb = tb_dir / f"tb_{module}_vs_local_core_engine_equiv.sv"
        compare_tb_module = f"tb_{module}_vs_local_core_engine_equiv"
        write_engine_compare_tb(compare_tb, ref_module=module, dut_module=local_core_engine_module, tb_module=compare_tb_module, blocks=blocks, total_edges=total_edges, total_neurons=total_neurons, ticks=args.ticks)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
            rtl_sources = [rtl_dir / f"{block_module}.sv" for _, block_module, _ in blocks]
            run(["./02_scripts/run_test.sh", rel(compare_tb), compare_tb_module, "-I" + rel(rtl_dir), rel(engine_sv), rel(local_core_engine_sv), *[rel(path) for path in rtl_sources], *[rel(path) for path in local_core_sources]], env=env)

    openlane_work_dir = args.openlane_work_dir or Path("/tmp") / f"ol_{module}_flow"
    openlane_run_tag = args.openlane_run_tag or f"{module}_route"

    role_dirs: dict[str, str] = {}
    if args.prepare_openlane or args.run_openlane:
        selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
        unknown_roles = sorted(selected_roles - set(kernels))
        if unknown_roles:
            raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
        openlane_blocks = local_core_blocks
        if len(openlane_blocks) != len(blocks):
            raise SystemExit("OpenLane requires local-core RTL for every role")
        openlane_lookup = {role: (block_module, manifest) for role, block_module, manifest in openlane_blocks}
        for role in kernels:
            if role not in selected_roles:
                continue
            prep_module, manifest = openlane_lookup[role]
            base_module = prep_module.removesuffix("_local_core")
            block_sv = rtl_dir / f"{prep_module}.sv"
            support_sv = [rtl_dir / f"{base_module}_pkg.sv"]
            role_dir = openlane_work_dir / "roles" / prep_module
            prepare_block_openlane(work_dir=role_dir, module=prep_module, block_sv=block_sv, support_sv=support_sv, role_name=role, manifest=manifest, clock_period=100.0, heuristic_diodes=args.openlane_heuristic_diodes, diode_on_ports=args.openlane_diode_on_ports, grt_ant_iters=args.openlane_grt_ant_iters, grt_ant_margin=args.openlane_grt_ant_margin, core_util=args.openlane_core_util, placement_density=args.openlane_density, extra_config={"SYNTH_NO_FLAT": True})
            role_dirs[role] = str(role_dir)
        openlane_work_dir.mkdir(parents=True, exist_ok=True)
        (openlane_work_dir / "hierarchy_manifest.json").write_text(
            json.dumps(
                {
                    "design_name": module,
                    "kind": "hierarchical_role_macro_plan",
                    "front_end": "artifact -> role RTL -> role/full-wrapper Verilator",
                    "physical_strategy": "harden each role first, then route the five-role parent wrapper",
                    "role_dirs": role_dirs,
                    "parent_wrapper": str(engine_sv),
                    "status": "role_openlane_dirs_prepared",
                },
                indent=2,
            )
            + "\n",
            encoding="ascii",
        )
    openlane_command = ["python3", "02_scripts/main_flow.py", "--engine", args.engine, "--run-openlane", "--openlane-roles", args.openlane_roles, "--artifact", rel(artifact), "--openlane-work-dir", str(openlane_work_dir), "--openlane-run-tag", openlane_run_tag, "--openlane-timeout-min", str(args.openlane_timeout_min), "--openlane-diode-on-ports", args.openlane_diode_on_ports, "--openlane-grt-ant-iters", str(args.openlane_grt_ant_iters), "--openlane-grt-ant-margin", str(args.openlane_grt_ant_margin), "--openlane-core-util", str(args.openlane_core_util), "--physical-fixed-roles", args.physical_fixed_roles]
    if args.openlane_heuristic_diodes:
        openlane_command.append("--openlane-heuristic-diodes")
    if args.openlane_density is not None:
        openlane_command.extend(["--openlane-density", str(args.openlane_density)])
    print("OpenLane command:")
    print(" ".join(openlane_command))
    if args.run_openlane or args.prepare_role_parent or args.run_role_parent:
        for role, role_dir_text in role_dirs.items():
            role_dir = Path(role_dir_text)
            completed_gds = (
                role_dir
                / "runs"
                / f"{openlane_run_tag}_{role}"
                / "results"
                / "signoff"
                / f"{role_dir.name}.klayout.gds"
            )
            if completed_gds.exists():
                print(f"Skipping completed OpenLane role: {role}")
                continue
            if args.run_openlane:
                run_openlane_docker(work_dir=role_dir, run_tag=f"{openlane_run_tag}_{role}", cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        if args.prepare_role_parent or args.run_role_parent:
            role_macro_root = args.role_macro_work_dir or openlane_work_dir
            role_macro_root = role_macro_root if role_macro_root.is_absolute() else ROOT / role_macro_root
            macro_out_dir = out_dir / "role_macro_composition"
            target_parent_module = local_core_engine_module
            target_parent_engine_sv = local_core_engine_sv
            target_parent_blocks = local_core_blocks
            role_macro_manifest = write_role_macro_manifest(path=macro_out_dir / "role_macro_composition.json", module=target_parent_module, roles=kernels, role_root=role_macro_root, blocks=target_parent_blocks, engine_sv=target_parent_engine_sv)
            (macro_out_dir / "README.md").write_text(
                "\n".join(
                    [
                        "# Role Macro Composition",
                        "",
                        "This directory records the fast physical hierarchy:",
                        "",
                        "```text",
                        "whole role GDS/LEF -> five-role inference engine parent",
                        "```",
                        "",
                        f"Status: `{role_macro_manifest['status']}`",
                        "",
                    ]
                ),
                encoding="ascii",
            )
            print(f"Role macro composition manifest: {macro_out_dir / 'role_macro_composition.json'}")
            print(f"Role expected/found/hardened:    {role_macro_manifest['expected_roles']}/{role_macro_manifest['found_roles']}/{role_macro_manifest['hardened_roles']}")
            role_macro_manifest = export_role_lefs(role_manifest=role_macro_manifest, out_dir=macro_out_dir, cpus=args.openlane_cpus, memory=args.openlane_memory)
            (macro_out_dir / "role_macro_composition.json").write_text(
                json.dumps(role_macro_manifest, indent=2) + "\n",
                encoding="ascii",
            )
            print(f"Role LEF export status:          {role_macro_manifest['status']}")
            print(f"Role missing LEFs:               {len(role_macro_manifest['last_lef_export']['missing_lefs'])}")
            parent_dir = macro_out_dir / "engine_parent"
            prepare_role_macro_parent_openlane(work_dir=parent_dir, module=target_parent_module, rtl_dir=rtl_dir, engine_sv=target_parent_engine_sv, blocks=target_parent_blocks, role_manifest=role_macro_manifest, total_neurons=total_neurons, total_edges=total_edges, clock_period=100.0, rtl_style="sequential", heuristic_diodes=args.openlane_heuristic_diodes, diode_on_ports=args.openlane_diode_on_ports, grt_ant_iters=args.openlane_grt_ant_iters, grt_ant_margin=args.openlane_grt_ant_margin, core_util=args.openlane_core_util, placement_density=args.openlane_density, role_local_parent=args.role_local_parent)
            print(f"Role macro engine parent dir:    {parent_dir}")
            if args.run_role_parent:
                parent_run_tag = f"{openlane_run_tag}_role_macro_parent"
                parent_ok = run_openlane_docker(work_dir=parent_dir, run_tag=parent_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min, allow_failure=args.orfs_direct_droute_parent)
                if args.orfs_direct_droute_parent:
                    if parent_ok:
                        print("Parent OpenLane completed before ORFS direct-route fallback was needed.")
                    gds = run_orfs_direct_droute_parent(work_dir=parent_dir, run_tag=parent_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
                    print(f"ORFS direct-route parent GDS:     {gds}")

    print("Main local engine flow complete.")
    print(f"Engine RTL: {engine_sv}")
    print(f"Tests:      {tb_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
