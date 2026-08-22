#!/usr/bin/env python3
"""Generate a Python-reference RTL equivalence testbench for local-neighbor PC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


FRAC_BITS = 10
Q_ONE = 1 << FRAC_BITS
Q_MAX = (1 << 13) - 1
Q_MIN = -(1 << 13)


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


def q_phi(value: int, act_kind: int) -> int:
    if act_kind == 1:
        return 0 if value < 0 else value
    return value


def q_phi_prime(value: int, act_kind: int) -> int:
    if act_kind == 1:
        return Q_ONE if value > 0 else 0
    return Q_ONE


def q_from_float(value: float) -> int:
    return q_sat(round(value * Q_ONE))


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def simulate(
    manifest: dict[str, object],
    *,
    ticks: int,
    act_kind: int,
    gamma_q: int,
    alpha_q: int,
    learn: bool,
    initial_x_q: dict[int, list[int]] | None = None,
) -> tuple[
    list[list[list[int]]],
    list[list[list[int]]],
    list[list[list[int]]],
    list[list[list[int]]],
    list[int],
]:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    max_width = max(widths)
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_lists: list[list[tuple[int, int]]] = []
    for pair in pairs:
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        edge_lists.append([(int(edge["lower"]), int(edge["upper"])) for edge in edges])  # type: ignore[index]
    act_kinds = [int(v) for v in manifest.get("act_kinds", [act_kind for _ in range(layers)])]  # type: ignore[arg-type]
    if len(act_kinds) != layers:
        raise ValueError("act_kinds must match layer count")

    x = [[0 for _ in range(max_width)] for _ in range(layers)]
    eps = [[0 for _ in range(max_width)] for _ in range(layers)]
    raw_bias = manifest.get("init_bias_q")
    if raw_bias is None:
        bias = [[0 for _ in range(max_width)] for _ in range(layers)]
    else:
        bias = [
            [int(v) for v in row] + [0] * (max_width - len(row))  # type: ignore[arg-type]
            for row in raw_bias  # type: ignore[union-attr]
        ]
    weights = [
        [int(edge.get("weight_q", Q_ONE)) for edge in edges]  # type: ignore[union-attr]
        for edges in [pair["edges"] for pair in pairs]  # type: ignore[index]
    ]

    default_init = [
        q_from_float(1.0),
        q_from_float(-0.5),
        q_from_float(0.25),
        q_from_float(0.0),
        q_from_float(0.75),
        q_from_float(-1.0),
        q_from_float(0.125),
        q_from_float(0.5),
    ]
    init = default_init[: widths[0]]
    if initial_x_q is None:
        for idx, value in enumerate(init):
            x[0][idx] = value
    else:
        init = []
        for layer_idx, values in initial_x_q.items():
            if layer_idx < 0 or layer_idx >= layers:
                raise ValueError(f"initial layer {layer_idx} outside layer range")
            if len(values) > widths[layer_idx]:
                raise ValueError(f"too many initial values for layer {layer_idx}")
            for idx, value in enumerate(values):
                x[layer_idx][idx] = q_sat(value)

    x_trace: list[list[list[int]]] = []
    eps_trace: list[list[list[int]]] = []
    bias_trace: list[list[list[int]]] = []
    weight_trace: list[list[list[int]]] = []

    for _ in range(ticks):
        mu = [[bias[l][i] for i in range(max_width)] for l in range(layers)]
        back = [[0 for _ in range(max_width)] for _ in range(layers)]
        next_eps = [[0 for _ in range(max_width)] for _ in range(layers)]
        next_x = [[0 for _ in range(max_width)] for _ in range(layers)]

        for lp, edges in enumerate(edge_lists):
            for edge_idx, (lower, upper) in enumerate(edges):
                mu[lp + 1][upper] = q_add(
                    mu[lp + 1][upper],
                    q_mul(weights[lp][edge_idx], q_phi(x[lp][lower], act_kinds[lp])),
                )

        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                next_eps[layer_idx][idx] = q_sub(x[layer_idx][idx], mu[layer_idx][idx])

        for lp, edges in enumerate(edge_lists):
            for edge_idx, (lower, upper) in enumerate(edges):
                back[lp][lower] = q_add(back[lp][lower], q_mul(weights[lp][edge_idx], next_eps[lp + 1][upper]))

        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                next_x[layer_idx][idx] = q_add(
                    x[layer_idx][idx],
                    q_mul(
                        gamma_q,
                        q_sub(q_mul(q_phi_prime(x[layer_idx][idx], act_kinds[layer_idx]), back[layer_idx][idx]), next_eps[layer_idx][idx]),
                    ),
                )

        if learn:
            for layer_idx, width in enumerate(widths):
                for idx in range(width):
                    bias[layer_idx][idx] = q_add(bias[layer_idx][idx], q_mul(alpha_q, next_eps[layer_idx][idx]))
            for lp, edges in enumerate(edge_lists):
                for edge_idx, (lower, upper) in enumerate(edges):
                    weights[lp][edge_idx] = q_add(
                        weights[lp][edge_idx],
                        q_mul(q_mul(alpha_q, next_eps[lp + 1][upper]), q_phi(x[lp][lower], act_kinds[lp])),
                    )

        x = next_x
        eps = next_eps
        x_trace.append([row[:] for row in x])
        eps_trace.append([row[:] for row in eps])
        bias_trace.append([row[:] for row in bias])
        weight_trace.append([row[:] for row in weights])

    return x_trace, eps_trace, bias_trace, weight_trace, init[: widths[0]]


def sv_q(value: int) -> str:
    return f"-14'sd{abs(value)}" if value < 0 else f"14'sd{value}"


def write_tb(path: Path, *, module: str, manifest: dict[str, object], ticks: int, act_kind: int, gamma_q: int, alpha_q: int, learn: bool) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(len(widths))
    idx_addr_w = clog2_width(max_width)
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    active_edges_total = int(manifest["active_edges_per_network"])
    logical_neurons_total = int(manifest["logical_neurons_total"])
    x_trace, eps_trace, bias_trace, weight_trace, init = simulate(
        manifest,
        ticks=ticks,
        act_kind=act_kind,
        gamma_q=gamma_q,
        alpha_q=alpha_q,
        learn=learn,
    )
    tb_module = f"tb_{module}_learn_equiv" if learn else f"tb_{module}_equiv"

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        f"  logic learn_enable_i = 1'b{1 if learn else 0};",
        f"  logic signed [13:0] alpha_q_i = {sv_q(alpha_q)};",
        f"  logic signed [13:0] gamma_q_i = {sv_q(gamma_q)};",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic tick_o;",
        f"  logic signed [{networks * max_width * 14 - 1}:0] final_x_flat_q_o;",
        f"  logic signed [{networks * len(widths) * max_width * 14 - 1}:0] all_x_flat_q_o;",
        "  logic [31:0] active_edges_per_network_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} #(.ACT_KIND({act_kind})) dut (",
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
        "    .tick_o(tick_o),",
        "    .final_x_flat_q_o(final_x_flat_q_o),",
        "    .all_x_flat_q_o(all_x_flat_q_o),",
        "    .active_edges_per_network_o(active_edges_per_network_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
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
        "  task automatic do_tick;",
        "    begin",
        "      @(negedge clk);",
        "      tick_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      tick_i = 1'b0;",
        "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
        "        @(posedge clk);",
        "        if (tick_o) begin",
        "          @(negedge clk);",
        "          #1;",
        "          return;",
        "        end",
        "      end",
        "      $fatal(1, \"timeout waiting for tick_o\");",
        "      #1;",
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    repeat (2) @(posedge clk);",
        "    rst_n = 1'b1;",
        "    repeat (1) @(posedge clk);",
        "",
        f"    if (active_edges_per_network_o !== 32'd{active_edges_total}) $fatal(1, \"edge count mismatch\");",
        f"    if (logical_neurons_total_o !== 32'd{logical_neurons_total}) $fatal(1, \"neuron count mismatch\");",
    ]
    for idx, value in enumerate(init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    lines.append("")

    for tick_idx in range(ticks):
        lines.extend([f"    do_tick;  // Python reference tick {tick_idx + 1}"])
        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                x_expected = x_trace[tick_idx][layer_idx][idx]
                eps_expected = eps_trace[tick_idx][layer_idx][idx]
                lines.append(
                    f"    if (dut.x_state_q[0][{layer_idx}][{idx}] !== {sv_q(x_expected)}) "
                    f"$fatal(1, \"x mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.x_state_q[0][{layer_idx}][{idx}]);"
                )
                lines.append(
                    f"    if (dut.eps_q[0][{layer_idx}][{idx}] !== {sv_q(eps_expected)}) "
                    f"$fatal(1, \"eps mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.eps_q[0][{layer_idx}][{idx}]);"
                )
                if learn:
                    bias_expected = bias_trace[tick_idx][layer_idx][idx]
                    lines.append(
                        f"    if (dut.bias_q[0][{layer_idx}][{idx}] !== {sv_q(bias_expected)}) "
                        f"$fatal(1, \"bias mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.bias_q[0][{layer_idx}][{idx}]);"
                    )
        if learn:
            for pair_idx, edge_count in enumerate(edge_counts):
                for edge_idx in range(edge_count):
                    weight_expected = weight_trace[tick_idx][pair_idx][edge_idx]
                    lines.append(
                        f"    if (dut.weight_q[0][{pair_idx}][{edge_idx}] !== {sv_q(weight_expected)}) "
                        f"$fatal(1, \"weight mismatch tick {tick_idx + 1} pair{pair_idx} e{edge_idx}: got %0d\", dut.weight_q[0][{pair_idx}][{edge_idx}]);"
                    )
        lines.append("")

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology-json", type=Path, required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--out-sv", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--act-kind", type=int, default=1)
    parser.add_argument("--alpha-q", type=int, default=102)
    parser.add_argument("--gamma-q", type=int, default=102)
    parser.add_argument("--learn", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.topology_json.read_text(encoding="ascii"))
    args.out_sv.parent.mkdir(parents=True, exist_ok=True)
    write_tb(
        args.out_sv,
        module=args.module,
        manifest=manifest,
        ticks=args.ticks,
        act_kind=args.act_kind,
        gamma_q=args.gamma_q,
        alpha_q=args.alpha_q,
        learn=args.learn,
    )
    print(f"Wrote {args.out_sv}")


if __name__ == "__main__":
    main()
