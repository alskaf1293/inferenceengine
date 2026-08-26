#!/usr/bin/env python3
"""Generate RTL topology scaffolding for local-neighbor PC networks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def sv_ident(value: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_$]", "_", value)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def load_manifest(path: Path) -> dict[str, object]:
    manifest = json.loads(path.read_text(encoding="ascii"))
    if manifest.get("topology") != "local_neighbor_pc":
        raise SystemExit(f"not a local-neighbor manifest: {path}")
    if manifest.get("numeric") != "q4_10":
        raise SystemExit("only q4_10 manifests are supported")
    return manifest


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def sv_q(value: int) -> str:
    return f"-14'sd{abs(int(value))}" if int(value) < 0 else f"14'sd{int(value)}"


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


def write_flat_top(path: Path, *, module: str, manifest: dict[str, object]) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)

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
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
        "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "",
        "  q_t mu_next   [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_next  [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t back_next [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t x_next    [NETWORKS][LAYERS][MAX_WIDTH];",
        "  assign active_edges_per_network_o = 32'd"
        f"{int(manifest['active_edges_per_network'])};",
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
        "    for (int n = 0; n < NETWORKS; n++) begin",
        "      for (int l = 0; l < LAYERS; l++) begin",
        "        for (int i = 0; i < MAX_WIDTH; i++) begin",
        "          mu_next[n][l][i] = bias_q[n][l][i];",
        "          back_next[n][l][i] = Q_ZERO;",
        "          eps_next[n][l][i] = eps_q[n][l][i];",
        "          x_next[n][l][i] = x_state_q[n][l][i];",
        "        end",
        "      end",
        "",
        "      for (int lp = 0; lp < LAYERS - 1; lp++) begin",
        "        for (int e = 0; e < MAX_EDGES; e++) begin",
        "          if (e < EDGE_COUNTS[lp]) begin",
        "            mu_next[n][lp + 1][EDGES[lp][e].upper] = q_add(",
        "              mu_next[n][lp + 1][EDGES[lp][e].upper],",
        "              q_mul(",
        "                weight_q[n][lp][e],",
        "                q_phi(x_state_q[n][lp][EDGES[lp][e].lower], ACT_KINDS[lp])",
        "              )",
        "            );",
        "          end",
        "        end",
        "      end",
        "",
        "      for (int l = 0; l < LAYERS; l++) begin",
        "        for (int i = 0; i < MAX_WIDTH; i++) begin",
        "          if (i < WIDTHS[l]) eps_next[n][l][i] = q_sub(x_state_q[n][l][i], mu_next[n][l][i]);",
        "          else eps_next[n][l][i] = Q_ZERO;",
        "        end",
        "      end",
        "",
        "      for (int lp = 0; lp < LAYERS - 1; lp++) begin",
        "        for (int e = 0; e < MAX_EDGES; e++) begin",
        "          if (e < EDGE_COUNTS[lp]) begin",
        "            back_next[n][lp][EDGES[lp][e].lower] = q_add(",
        "              back_next[n][lp][EDGES[lp][e].lower],",
        "              q_mul(weight_q[n][lp][e], eps_next[n][lp + 1][EDGES[lp][e].upper])",
        "            );",
        "          end",
        "        end",
        "      end",
        "",
        "      for (int l = 0; l < LAYERS; l++) begin",
        "        for (int i = 0; i < MAX_WIDTH; i++) begin",
        "          if (i < WIDTHS[l]) begin",
        "            x_next[n][l][i] = q_add(",
        "              x_state_q[n][l][i],",
        "              q_mul(",
        "                gamma_q_i,",
        "                q_sub(",
        "                  q_mul(q_phi_prime(x_state_q[n][l][i], ACT_KINDS[l]), back_next[n][l][i]),",
        "                  eps_next[n][l][i]",
        "                )",
        "              )",
        "            );",
        "          end else begin",
        "            x_next[n][l][i] = Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  end",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      tick_o <= 1'b0;",
        "      for (int n = 0; n < NETWORKS; n++) begin",
        "        for (int l = 0; l < LAYERS; l++) begin",
        "          for (int i = 0; i < MAX_WIDTH; i++) begin",
        "            x_state_q[n][l][i] <= 14'sd0;",
        "            eps_q[n][l][i] <= 14'sd0;",
        "            bias_q[n][l][i] <= INIT_BIAS_Q[l][i];",
        "          end",
        "        end",
        "        for (int lp = 0; lp < LAYERS - 1; lp++) begin",
        "          for (int e = 0; e < MAX_EDGES; e++) begin",
        "            weight_q[n][lp][e] <= INIT_WEIGHT_Q[lp][e];",
        "          end",
        "        end",
        "      end",
        "    end else begin",
        "      tick_o <= tick_i;",
        "      if (load_x_i &&",
        "          (int'(load_network_i) < NETWORKS) &&",
        "          (int'(load_layer_i) < LAYERS) &&",
        "          (int'(load_index_i) < WIDTHS[load_layer_i])) begin",
        "        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;",
        "      end",
        "      if (tick_i) begin",
        "        for (int n = 0; n < NETWORKS; n++) begin",
        "          for (int l = 0; l < LAYERS; l++) begin",
        "            for (int i = 0; i < MAX_WIDTH; i++) begin",
        "              x_state_q[n][l][i] <= x_next[n][l][i];",
        "              eps_q[n][l][i] <= eps_next[n][l][i];",
        "              if (learn_enable_i && (i < WIDTHS[l])) begin",
        "                bias_q[n][l][i] <= q_add(bias_q[n][l][i], q_mul(alpha_q_i, eps_next[n][l][i]));",
        "              end",
        "            end",
        "          end",
        "          if (learn_enable_i) begin",
        "            for (int lp = 0; lp < LAYERS - 1; lp++) begin",
        "              for (int e = 0; e < MAX_EDGES; e++) begin",
        "                if (e < EDGE_COUNTS[lp]) begin",
        "                  weight_q[n][lp][e] <= q_add(",
        "                    weight_q[n][lp][e],",
        "                    q_mul(",
        "                      q_mul(alpha_q_i, eps_next[n][lp + 1][EDGES[lp][e].upper]),",
        "                      q_phi(x_state_q[n][lp][EDGES[lp][e].lower], ACT_KINDS[lp])",
        "                    )",
        "                  );",
        "                end",
        "              end",
        "            end",
        "          end",
        "        end",
        "      end",
        "    end",
        "  end",
        "",
        "  // Topology sanity: every emitted edge must stay inside its layer widths.",
        "  generate",
        f"    for (genvar lp = 0; lp < {layers - 1}; lp++) begin : G_EDGE_BOUNDS",
        "      for (genvar e = 0; e < MAX_EDGES; e++) begin : G_EDGE",
        "        if (e < EDGE_COUNTS[lp]) begin : G_ACTIVE_EDGE",
        "          initial begin",
        "            assert (int'(EDGES[lp][e].lower) < WIDTHS[lp]);",
        "            assert (int'(EDGES[lp][e].upper) < WIDTHS[lp + 1]);",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endgenerate",
        "",
        "  // Nonlinear Q4.10 PC update logic over the generated local-neighbor EDGES.",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_flat_readme(path: Path, *, module: str, manifest_path: Path, manifest: dict[str, object]) -> None:
    path.write_text(
        "\n".join(
            [
                f"# {module}",
                "",
                "Generated nonlinear local-neighbor Q4.10 PC tick RTL.",
                "",
                f"- manifest: `{manifest_path}`",
                f"- widths: `{manifest['widths']}`",
                f"- networks: `{manifest['networks']}`",
                f"- degree: `{manifest['degree']}`",
                f"- logical neurons total: `{manifest['logical_neurons_total']}`",
                f"- active edges per network: `{manifest['active_edges_per_network']}`",
                f"- possible edges per network: `{manifest['possible_edges_per_network']}`",
                "",
                "This module fixes the graph contract for the local-neighbor branch",
                "and implements one Q4.10 PC tick over that graph.",
                "It does not replace the current routed K8-chain baseline.",
                "",
                "Preserved contract:",
                "",
                "- Q4.10 numeric path",
                "- nonlinear local-neighbor PC tick logic over generated edges",
                "- mutable state/weight/bias update path",
                "- independent network state and edge weights",
                "- no shared arithmetic/MAC serialization",
                "- no exported debug/trace ports; testbenches use hierarchical reads",
                "- final-layer `x_state` exposed as `final_x_flat_q_o` for the physical boundary",
                "- all-layer `x_state` exposed as `all_x_flat_q_o` for engine composition",
            ]
        )
        + "\n",
        encoding="ascii",
    )


def write_sequential_top(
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


def write_sequential_readme(
    path: Path,
    *,
    module: str,
    manifest_path: Path,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    path.write_text(
        "\n".join(
            [
                f"# {module}",
                "",
                "Generated sequential local-neighbor Q4.10 PC RTL.",
                "",
                f"- manifest: `{manifest_path}`",
                f"- widths: `{manifest['widths']}`",
                f"- networks: `{manifest['networks']}`",
                f"- degree: `{manifest['degree']}`",
                f"- logical neurons total: `{manifest['logical_neurons_total']}`",
                f"- active edges per network: `{manifest['active_edges_per_network']}`",
                f"- learn mode: `{learn_mode}`",
                f"- frozen params: `{frozen_params}`",
                "",
                "This preserves the same local-neighbor graph, artifact weights, biases,",
                "activation kinds, mutable state, and testbench-visible arrays as the flat",
                "RTL. The difference is scheduling: one PC tick is executed over multiple",
                "cycles using a small shared Q4.10 datapath.",
            ]
        )
        + "\n",
        encoding="ascii",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology-json", type=Path, required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/generated_local_neighbor"))
    parser.add_argument("--rtl-style", choices=["flat", "sequential"], default="flat")
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument("--frozen-params", action="store_true", help="Use INIT_WEIGHT_Q/INIT_BIAS_Q directly instead of mutable weight/bias registers.")
    args = parser.parse_args()

    module = sv_ident(args.module)
    manifest = load_manifest(args.topology_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pkg = args.out_dir / f"{module}_pkg.sv"
    top = args.out_dir / f"{module}.sv"
    readme = args.out_dir / f"{module}.md"
    write_pkg(pkg, module=module, manifest=manifest)
    if args.rtl_style == "sequential":
        write_sequential_top(
            top,
            module=module,
            manifest=manifest,
            learn_mode=args.learn_mode,
            frozen_params=args.frozen_params,
        )
        write_sequential_readme(
            readme,
            module=module,
            manifest_path=args.topology_json,
            manifest=manifest,
            learn_mode=args.learn_mode,
            frozen_params=args.frozen_params,
        )
    else:
        write_flat_top(top, module=module, manifest=manifest)
        write_flat_readme(readme, module=module, manifest_path=args.topology_json, manifest=manifest)
    print(f"Wrote {pkg}")
    print(f"Wrote {top}")
    print(f"Wrote {readme}")


if __name__ == "__main__":
    main()
