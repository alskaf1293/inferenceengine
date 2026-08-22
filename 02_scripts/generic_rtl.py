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


def write_top(path: Path, *, module: str, manifest: dict[str, object]) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    final_flat_bits = networks * max_width * 14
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


def write_readme(path: Path, *, module: str, manifest_path: Path, manifest: dict[str, object]) -> None:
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
            ]
        )
        + "\n",
        encoding="ascii",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology-json", type=Path, required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("03_rtl/generated_local_neighbor"))
    args = parser.parse_args()

    module = sv_ident(args.module)
    manifest = load_manifest(args.topology_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pkg = args.out_dir / f"{module}_pkg.sv"
    top = args.out_dir / f"{module}.sv"
    readme = args.out_dir / f"{module}.md"
    write_pkg(pkg, module=module, manifest=manifest)
    write_top(top, module=module, manifest=manifest)
    write_readme(readme, module=module, manifest_path=args.topology_json, manifest=manifest)
    print(f"Wrote {pkg}")
    print(f"Wrote {top}")
    print(f"Wrote {readme}")


if __name__ == "__main__":
    main()
