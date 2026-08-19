#!/usr/bin/env python3
"""Generate phase-scheduled RTL for local-neighbor Q4.10 PC networks."""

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


def emit_q_helpers(lines: list[str]) -> None:
    lines.extend(
        [
            "  localparam int FRAC_BITS = 10;",
            "  localparam signed [13:0] Q_ZERO = 14'sd0;",
            "  localparam signed [13:0] Q_ONE = 14'sd1024;",
            "  localparam signed [13:0] Q_MAX = 14'sh1fff;",
            "  localparam signed [13:0] Q_MIN = 14'sh2000;",
            "",
            "  function automatic signed [13:0] q_sat(input signed [27:0] value);",
            "    begin",
            "      if (value > $signed({{14{Q_MAX[13]}}, Q_MAX})) q_sat = Q_MAX;",
            "      else if (value < $signed({{14{Q_MIN[13]}}, Q_MIN})) q_sat = Q_MIN;",
            "      else q_sat = value[13:0];",
            "    end",
            "  endfunction",
            "",
            "  function automatic signed [13:0] q_add(input signed [13:0] a, input signed [13:0] b);",
            "    q_add = q_sat($signed({{14{a[13]}}, a}) + $signed({{14{b[13]}}, b}));",
            "  endfunction",
            "",
            "  function automatic signed [13:0] q_sub(input signed [13:0] a, input signed [13:0] b);",
            "    q_sub = q_sat($signed({{14{a[13]}}, a}) - $signed({{14{b[13]}}, b}));",
            "  endfunction",
            "",
            "  function automatic signed [13:0] q_mul(input signed [13:0] a, input signed [13:0] b);",
            "    logic signed [27:0] product;",
            "    logic signed [27:0] rounded;",
            "    begin",
            "      product = $signed(a) * $signed(b);",
            "      if (product >= 0) rounded = product + 28'sd512;",
            "      else rounded = product - 28'sd512;",
            "      q_mul = q_sat(rounded >>> FRAC_BITS);",
            "    end",
            "  endfunction",
            "",
            "  function automatic signed [13:0] q_relu(input signed [13:0] value);",
            "    q_relu = value[13] ? Q_ZERO : value;",
            "  endfunction",
            "",
            "  function automatic signed [13:0] q_relu_prime(input signed [13:0] value);",
            "    q_relu_prime = (value[13] || value == Q_ZERO) ? Q_ZERO : Q_ONE;",
            "  endfunction",
            "",
        ]
    )


def edge_lists(manifest: dict[str, object]) -> list[list[tuple[int, int]]]:
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    out: list[list[tuple[int, int]]] = []
    for pair in pairs:
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        out.append([(int(edge["lower"]), int(edge["upper"])) for edge in edges])  # type: ignore[index]
    return out


def emit_lookup_functions(lines: list[str], widths: list[int], edges_by_pair: list[list[tuple[int, int]]]) -> None:
    lines.extend(
        [
            "  function automatic int layer_width(input int l);",
            "    begin",
            "      unique case (l)",
        ]
    )
    for l, width in enumerate(widths):
        lines.append(f"        {l}: layer_width = {width};")
    lines.extend(
        [
            "        default: layer_width = 0;",
            "      endcase",
            "    end",
            "  endfunction",
            "",
            "  function automatic int edge_count(input int lp);",
            "    begin",
            "      unique case (lp)",
        ]
    )
    for lp, edges in enumerate(edges_by_pair):
        lines.append(f"        {lp}: edge_count = {len(edges)};")
    lines.extend(
        [
            "        default: edge_count = 0;",
            "      endcase",
            "    end",
            "  endfunction",
            "",
            "  function automatic int edge_lower(input int lp, input int e);",
            "    begin",
            "      edge_lower = 0;",
            "      unique case (lp)",
        ]
    )
    for lp, edges in enumerate(edges_by_pair):
        lines.append(f"        {lp}: begin")
        lines.append("          unique case (e)")
        for e, (lower, _upper) in enumerate(edges):
            lines.append(f"            {e}: edge_lower = {lower};")
        lines.append("            default: edge_lower = 0;")
        lines.append("          endcase")
        lines.append("        end")
    lines.extend(
        [
            "        default: edge_lower = 0;",
            "      endcase",
            "    end",
            "  endfunction",
            "",
            "  function automatic int edge_upper(input int lp, input int e);",
            "    begin",
            "      edge_upper = 0;",
            "      unique case (lp)",
        ]
    )
    for lp, edges in enumerate(edges_by_pair):
        lines.append(f"        {lp}: begin")
        lines.append("          unique case (e)")
        for e, (_lower, upper) in enumerate(edges):
            lines.append(f"            {e}: edge_upper = {upper};")
        lines.append("            default: edge_upper = 0;")
        lines.append("          endcase")
        lines.append("        end")
    lines.extend(
        [
            "        default: edge_upper = 0;",
            "      endcase",
            "    end",
            "  endfunction",
            "",
        ]
    )


def write_top(path: Path, *, module: str, manifest: dict[str, object], learn_mode: str) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    edges_by_pair = edge_lists(manifest)
    max_edges = max((len(edges) for edges in edges_by_pair), default=1)
    final_flat_bits = networks * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    pair_addr_w = clog2_width(max(layers - 1, 1))
    edge_addr_w = clog2_width(max_edges)

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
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
        "  typedef logic signed [13:0] q_t;",
        f"  localparam int NETWORKS = {networks};",
        f"  localparam int LAYERS = {layers};",
        f"  localparam int MAX_WIDTH = {max_width};",
        f"  localparam int MAX_EDGES = {max_edges};",
        "",
    ]
    emit_q_helpers(lines)
    emit_lookup_functions(lines, widths, edges_by_pair)
    lines.extend(
        [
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
            "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
            "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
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
        ]
    )
    for n in range(networks):
        for i in range(max_width):
            src = f"x_state_q[{n}][{layers - 1}][{i}]" if i < widths[-1] else "Q_ZERO"
            lines.append(f"  assign final_x_flat_q_o[{(n * max_width + i) * 14} +: 14] = {src};")
    lines.extend(
        [
            "",
            "  always_comb begin",
            "    lower_idx = edge_lower(pair_idx, edge_idx);",
            "    upper_idx = edge_upper(pair_idx, edge_idx);",
            "    upper_layer_idx = pair_idx + 1;",
            "    mul_a = Q_ZERO;",
            "    mul_b = Q_ZERO;",
            "    unique case (st)",
            "      S_PRED: begin",
            "        mul_a = weight_q[net_idx][pair_idx][edge_idx];",
            "        mul_b = q_relu(x_tick_q[net_idx][pair_idx][lower_idx]);",
            "      end",
            "      S_BACK: begin",
            "        mul_a = weight_q[net_idx][pair_idx][edge_idx];",
            "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
            "      end",
            "      S_STATE_DERIV: begin",
            "        mul_a = q_relu_prime(x_tick_q[net_idx][layer_idx][idx]);",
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
            "        mul_b = q_relu(x_tick_q[net_idx][pair_idx][lower_idx]);",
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
            "      if (idx + 1'b1 < layer_width(layer_idx)) begin",
            "        idx <= idx + 1'b1;",
            "      end else begin",
            "        idx <= '0;",
            "        if (layer_idx + 1'b1 < LAYERS) begin",
            "          layer_idx <= layer_idx + 1'b1;",
            "        end else begin",
            "          layer_idx <= '0;",
            "          if (net_idx + 1'b1 < NETWORKS) begin",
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
            "      if (edge_idx + 1'b1 < edge_count(pair_idx)) begin",
            "        edge_idx <= edge_idx + 1'b1;",
            "      end else begin",
            "        edge_idx <= '0;",
            "        if (pair_idx + 1'b1 < LAYERS - 1) begin",
            "          pair_idx <= pair_idx + 1'b1;",
            "        end else begin",
            "          pair_idx <= '0;",
            "          if (net_idx + 1'b1 < NETWORKS) begin",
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
        ]
    )
    for n in range(networks):
        for l in range(layers):
            for i in range(max_width):
                lines.append(f"      x_state_q[{n}][{l}][{i}] <= Q_ZERO;")
                lines.append(f"      x_tick_q[{n}][{l}][{i}] <= Q_ZERO;")
                lines.append(f"      eps_q[{n}][{l}][{i}] <= Q_ZERO;")
                lines.append(f"      bias_q[{n}][{l}][{i}] <= Q_ZERO;")
                lines.append(f"      mu_q[{n}][{l}][{i}] <= Q_ZERO;")
                lines.append(f"      back_q[{n}][{l}][{i}] <= Q_ZERO;")
        for lp, edges in enumerate(edges_by_pair):
            for e in range(max_edges):
                value = "Q_ONE" if e < len(edges) else "Q_ZERO"
                lines.append(f"      weight_q[{n}][{lp}][{e}] <= {value};")
    lines.extend(
        [
            "    end else begin",
            "      tick_o <= 1'b0;",
            "      if (load_x_i && st == S_IDLE) begin",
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
            "          mu_q[net_idx][layer_idx][idx] <= bias_q[net_idx][layer_idx][idx];",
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
            "          eps_q[net_idx][layer_idx][idx] <= q_sub(x_state_q[net_idx][layer_idx][idx], mu_q[net_idx][layer_idx][idx]);",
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
            "          advance_neuron((learn_enable_i && (",
            f"            1'b{1 if learn_mode in ('full', 'bias-only') else 0}",
            "          )) ? S_BIAS : S_DONE);",
            "        end",
            "",
            "        S_BIAS: begin",
            "          bias_q[net_idx][layer_idx][idx] <= q_add(bias_q[net_idx][layer_idx][idx], mul_y);",
            "          advance_neuron(" + ("S_WUP_ALPHA" if learn_mode == "full" else "S_DONE") + ");",
            "        end",
            "",
            "        S_WUP_ALPHA: begin",
            "          learn_delta_q <= mul_y;",
            "          st <= S_WUP_APPLY;",
            "        end",
            "",
            "        S_WUP_APPLY: begin",
            "          weight_q[net_idx][pair_idx][edge_idx] <= q_add(weight_q[net_idx][pair_idx][edge_idx], mul_y);",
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
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_readme(path: Path, *, module: str, manifest_path: Path, manifest: dict[str, object], learn_mode: str) -> None:
    path.write_text(
        "\n".join(
            [
                f"# {module}",
                "",
                "Generated phase-scheduled local-neighbor Q4.10 PC RTL.",
                "",
                f"- manifest: `{manifest_path}`",
                f"- widths: `{manifest['widths']}`",
                f"- networks: `{manifest['networks']}`",
                f"- degree: `{manifest['degree']}`",
                f"- logical neurons total: `{manifest['logical_neurons_total']}`",
                f"- active edges per network: `{manifest['active_edges_per_network']}`",
                f"- learn mode: `{learn_mode}`",
                "",
                "This keeps the local-neighbor PC equations and mutable state/weights,",
                "but implements each tick as a sequence of prediction, error, back,",
                "state, bias, and weight-update phases. It intentionally follows the",
                "old Q4.10 core style where one bounded Q4.10 multiply datapath is",
                "selected by FSM state instead of emitting all edge updates in parallel.",
                "",
                "Tradeoff:",
                "",
                "- much lower arithmetic area pressure than the parallel structural RTL",
                "- more cycles per PC tick",
                "- same top-level physical interface",
                "- same simulation-visible `x_state_q`, `eps_q`, `weight_q`, `bias_q` arrays",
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
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    args = parser.parse_args()

    module = sv_ident(args.module)
    manifest = load_manifest(args.topology_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    top = args.out_dir / f"{module}.sv"
    readme = args.out_dir / f"{module}.md"
    write_top(top, module=module, manifest=manifest, learn_mode=args.learn_mode)
    write_readme(readme, module=module, manifest_path=args.topology_json, manifest=manifest, learn_mode=args.learn_mode)
    print(f"Wrote {top}")
    print(f"Wrote {readme}")


if __name__ == "__main__":
    main()
