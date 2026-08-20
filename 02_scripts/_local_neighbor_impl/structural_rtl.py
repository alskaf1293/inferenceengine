#!/usr/bin/env python3
"""Generate fixed-shape structural RTL for local-neighbor Q4.10 PC networks."""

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
    return f"-14'sd{abs(value)}" if value < 0 else f"14'sd{value}"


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


def write_top(path: Path, *, module: str, manifest: dict[str, object], learn_mode: str) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    final_flat_bits = networks * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    edges_by_pair = edge_lists(manifest)
    max_edges = max((len(edges) for edges in edges_by_pair), default=1)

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
    lines.extend(
        [
            "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
            "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
            "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
            "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
            "",
            "  q_t mu_next   [NETWORKS][LAYERS][MAX_WIDTH];",
            "  q_t eps_next  [NETWORKS][LAYERS][MAX_WIDTH];",
            "  q_t back_next [NETWORKS][LAYERS][MAX_WIDTH];",
            "  q_t x_next    [NETWORKS][LAYERS][MAX_WIDTH];",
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
    lines.extend(["", "  always_comb begin"])
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(max_width):
                if i < width:
                    lines.append(f"    mu_next[{n}][{l}][{i}] = bias_q[{n}][{l}][{i}];")
                    lines.append(f"    back_next[{n}][{l}][{i}] = Q_ZERO;")
                    lines.append(f"    eps_next[{n}][{l}][{i}] = eps_q[{n}][{l}][{i}];")
                    lines.append(f"    x_next[{n}][{l}][{i}] = x_state_q[{n}][{l}][{i}];")
                else:
                    lines.append(f"    mu_next[{n}][{l}][{i}] = Q_ZERO;")
                    lines.append(f"    back_next[{n}][{l}][{i}] = Q_ZERO;")
                    lines.append(f"    eps_next[{n}][{l}][{i}] = Q_ZERO;")
                    lines.append(f"    x_next[{n}][{l}][{i}] = Q_ZERO;")
    lines.append("")
    for n in range(networks):
        for lp, edges in enumerate(edges_by_pair):
            for e, (lower, upper) in enumerate(edges):
                lines.append(
                    f"    mu_next[{n}][{lp + 1}][{upper}] = q_add(mu_next[{n}][{lp + 1}][{upper}], "
                    f"q_mul(weight_q[{n}][{lp}][{e}], q_relu(x_state_q[{n}][{lp}][{lower}])));"
                )
    lines.append("")
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(width):
                lines.append(f"    eps_next[{n}][{l}][{i}] = q_sub(x_state_q[{n}][{l}][{i}], mu_next[{n}][{l}][{i}]);")
    lines.append("")
    for n in range(networks):
        for lp, edges in enumerate(edges_by_pair):
            for e, (lower, upper) in enumerate(edges):
                lines.append(
                    f"    back_next[{n}][{lp}][{lower}] = q_add(back_next[{n}][{lp}][{lower}], "
                    f"q_mul(weight_q[{n}][{lp}][{e}], eps_next[{n}][{lp + 1}][{upper}]));"
                )
    lines.append("")
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(width):
                lines.append(
                    f"    x_next[{n}][{l}][{i}] = q_add(x_state_q[{n}][{l}][{i}], "
                    f"q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[{n}][{l}][{i}]), "
                    f"back_next[{n}][{l}][{i}]), eps_next[{n}][{l}][{i}])));"
                )
    lines.extend(["  end", "", "  always_ff @(posedge clk) begin", "    if (!rst_n || state_reset_i) begin", "      tick_o <= 1'b0;"])
    for n in range(networks):
        for l in range(layers):
            for i in range(max_width):
                lines.append(f"      x_state_q[{n}][{l}][{i}] <= Q_ZERO;")
                lines.append(f"      eps_q[{n}][{l}][{i}] <= Q_ZERO;")
                lines.append(f"      bias_q[{n}][{l}][{i}] <= Q_ZERO;")
        for lp, edges in enumerate(edges_by_pair):
            for e in range(max_edges):
                value = "Q_ONE" if e < len(edges) else "Q_ZERO"
                lines.append(f"      weight_q[{n}][{lp}][{e}] <= {value};")
    lines.extend(["    end else begin", "      tick_o <= tick_i;"])
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(width):
                lines.append(
                    f"      if (load_x_i && load_network_i == {net_addr_w}'d{n} && "
                    f"load_layer_i == {layer_addr_w}'d{l} && load_index_i == {idx_addr_w}'d{i}) "
                    f"x_state_q[{n}][{l}][{i}] <= load_value_q_i;"
                )
    lines.append("      if (tick_i) begin")
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(width):
                lines.append(f"        x_state_q[{n}][{l}][{i}] <= x_next[{n}][{l}][{i}];")
                lines.append(f"        eps_q[{n}][{l}][{i}] <= eps_next[{n}][{l}][{i}];")
                if learn_mode in ("full", "bias-only"):
                    lines.append(
                        f"        if (learn_enable_i) bias_q[{n}][{l}][{i}] <= "
                        f"q_add(bias_q[{n}][{l}][{i}], q_mul(alpha_q_i, eps_next[{n}][{l}][{i}]));"
                    )
        if learn_mode == "full":
            for lp, edges in enumerate(edges_by_pair):
                for e, (lower, upper) in enumerate(edges):
                    lines.append(
                        f"        if (learn_enable_i) weight_q[{n}][{lp}][{e}] <= "
                        f"q_add(weight_q[{n}][{lp}][{e}], q_mul(q_mul(alpha_q_i, eps_next[{n}][{lp + 1}][{upper}]), "
                        f"q_relu(x_state_q[{n}][{lp}][{lower}])));"
                    )
        elif learn_mode == "none":
            lines.append("        if (learn_enable_i) begin end")
        elif learn_mode == "bias-only":
            lines.append("        if (learn_enable_i) begin end")
        else:
            raise ValueError(f"unsupported learn_mode: {learn_mode}")
    lines.extend(
        [
            "      end",
            "    end",
            "  end",
            "",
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
                "Generated fixed-shape structural local-neighbor Q4.10 PC RTL.",
                "",
                f"- manifest: `{manifest_path}`",
                f"- widths: `{manifest['widths']}`",
                f"- networks: `{manifest['networks']}`",
                f"- degree: `{manifest['degree']}`",
                f"- logical neurons total: `{manifest['logical_neurons_total']}`",
                f"- active edges per network: `{manifest['active_edges_per_network']}`",
                f"- learn mode: `{learn_mode}`",
                "",
                "This bakes the topology into constant-index assignments. It avoids",
                "runtime edge arrays, dynamic `EDGES[...]` selects, and generic",
                "`if (e < EDGE_COUNTS)` loops in the synthesized datapath.",
                "",
                "Preserved contract:",
                "",
                "- Q4.10 numeric path",
                "- ReLU nonlinearity",
                "- PC prediction/error/back/state update equations",
                "- mutable state/weight/bias update path" if learn_mode == "full" else f"- diagnostic learn mode `{learn_mode}`",
                "- no shared arithmetic/MAC serialization",
                "- final-layer `x_state` exposed as `final_x_flat_q_o`",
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
