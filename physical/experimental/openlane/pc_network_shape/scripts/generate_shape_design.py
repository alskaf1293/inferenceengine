#!/usr/bin/env python3
"""Generate an OpenLane work directory from a PC-network shape or RTL files."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CLOCK_PERIOD = 100
DEFAULT_PDK = "sky130A"

HARDFLOAT_FILES = [
    "HardFloat/source/HardFloat_primitives.v",
    "HardFloat/source/HardFloat_consts.vi",
    "HardFloat/source/HardFloat_localFuncs.vi",
    "HardFloat/source/HardFloat_rawFN.v",
    "HardFloat/source/addRecFN.v",
    "HardFloat/source/compareRecFN.v",
    "HardFloat/source/divSqrtRecFN_small.v",
    "HardFloat/source/fNToRecFN.v",
    "HardFloat/source/iNToRecFN.v",
    "HardFloat/source/isSigNaNRecFN.v",
    "HardFloat/source/mulAddRecFN.v",
    "HardFloat/source/mulRecFN.v",
    "HardFloat/source/recFNToFN.v",
    "HardFloat/source/recFNToIN.v",
    "HardFloat/source/recFNToRecFN.v",
    "HardFloat/source/8086-SSE/HardFloat_specialize.v",
    "HardFloat/source/8086-SSE/HardFloat_specialize.vi",
]

PC_CORE_FILES = [
    "03_rtl/hf_mac32.sv",
    "03_rtl/activation_relu32.sv",
    "03_rtl/nc_neuralcomputer.sv",
]


def parse_shape(text: str | None) -> list[int] | None:
    if text is None:
        return None
    shape = [int(part.strip()) for part in text.split(",") if part.strip()]
    if len(shape) < 1:
        raise ValueError("shape must contain at least one layer width")
    if any(width <= 0 for width in shape):
        raise ValueError("shape widths must be positive")
    return shape


def shape_name(shape: list[int]) -> str:
    return "pc_network_shape_" + "_".join(str(item) for item in shape)


def estimate_die(shape: list[int]) -> tuple[int, int]:
    neurons = sum(shape)
    edges = sum(a * b for a, b in zip(shape, shape[1:]))
    # Conservative enough for a first flat standard-cell run; override in config
    # or after synthesis when a real utilization target is available.
    area_um2 = max(1_000_000, int(42_000 * neurons + 18_000 * edges))
    width = int(math.ceil(math.sqrt(area_um2 * 3.2) / 100.0) * 100)
    height = int(math.ceil((area_um2 / width) / 100.0) * 100)
    return width, height


def sanitize_module(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not re.match(r"[A-Za-z_]", cleaned):
        cleaned = "top_" + cleaned
    return cleaned


def write_pc_network_sv_wrapper(path: Path, module: str, shape: list[int]) -> None:
    max_k = max(shape)
    num_layers = len(shape)
    k_lut = "'{" + ",".join(str(item) for item in shape) + "}"
    lines = [
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic start_tick,",
        "    input  logic state_reset_i,",
        "    input  logic [31:0] alpha_ieee,",
        "    input  logic [31:0] gamma_ieee,",
        f"    input  logic [{num_layers * max_k - 1}:0] x_set_en_flat,",
        f"    input  logic [{num_layers * max_k * 32 - 1}:0] x_obs_flat,",
        "    output logic busy_o,",
        "    output logic done_o,",
        f"    output logic [{num_layers * max_k * 32 - 1}:0] x_state_flat",
        ");",
        f"    localparam int NUM_LAYERS_C = {num_layers};",
        f"    localparam int MAX_K_C = {max_k};",
        f"    localparam int K_LUT_C [NUM_LAYERS_C] = {k_lut};",
        "",
        "    logic [NUM_LAYERS_C-1:0][MAX_K_C-1:0] x_set_en_all;",
        "    logic [NUM_LAYERS_C-1:0][32*MAX_K_C-1:0] x_obs_flat_all;",
        "    logic [NUM_LAYERS_C-1:0][32*MAX_K_C-1:0] x_state_flat_all;",
        "",
        "    genvar gl, gk;",
        "    generate",
        "      for (gl = 0; gl < NUM_LAYERS_C; gl++) begin : G_FLAT_LAYER",
        "        for (gk = 0; gk < MAX_K_C; gk++) begin : G_FLAT_NEURON",
        "          assign x_set_en_all[gl][gk] = x_set_en_flat[gl*MAX_K_C + gk];",
        "          assign x_obs_flat_all[gl][32*gk +: 32] = x_obs_flat[(gl*MAX_K_C + gk)*32 +: 32];",
        "          assign x_state_flat[(gl*MAX_K_C + gk)*32 +: 32] = x_state_flat_all[gl][32*gk +: 32];",
        "        end",
        "      end",
        "    endgenerate",
        "",
        "    pc_network_nlayer #(",
        "        .NUM_LAYERS(NUM_LAYERS_C),",
        "        .MAX_K(MAX_K_C),",
        "        .K_LUT(K_LUT_C),",
        "        .M0(0)",
        "    ) u_pc_network (",
        "        .clk(clk),",
        "        .rst_n(rst_n),",
        "        .start_tick(start_tick),",
        "        .state_reset_i(state_reset_i),",
        "        .alpha_ieee(alpha_ieee),",
        "        .gamma_ieee(gamma_ieee),",
        "        .x_set_en_all(x_set_en_all),",
        "        .x_obs_flat_all(x_obs_flat_all),",
        "        .busy_o(busy_o),",
        "        .done_o(done_o),",
        "        .x_state_flat_all(x_state_flat_all)",
        "    );",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def flat_index(layer: int, neuron: int, max_k: int) -> int:
    return layer * max_k + neuron


def state_name(layer: int, neuron: int) -> str:
    return f"x_l{layer}_n{neuron}_q"


def obs_slice(layer: int, neuron: int, max_k: int) -> str:
    base = flat_index(layer, neuron, max_k) * 32
    return f"x_obs_flat[{base + 31}:{base}]"


def set_bit(layer: int, neuron: int, max_k: int) -> str:
    return f"x_set_en_flat[{flat_index(layer, neuron, max_k)}]"


def top_obs_slice(neuron: int) -> str:
    base = neuron * 32
    return f"obs_top_flat[{base + 31}:{base}]"


def action_slice(neuron: int) -> str:
    base = neuron * 32
    return f"action_bottom_flat[{base + 31}:{base}]"


def scalar_bits(prefix: str, width: int) -> list[str]:
    return [f"{prefix}_{idx}" for idx in range(width)]


def scalar_concat(prefix: str, width: int) -> str:
    return "{" + ", ".join(reversed(scalar_bits(prefix, width))) + "}"


def write_flat_synth_backend(path: Path, module: str, shape: list[int]) -> None:
    """Emit Verilog-compatible RTL for a shaped PC-network physical backend.

    This backend avoids unpacked-array ports and parameter arrays so the
    OpenLane/Yosys frontend can elaborate arbitrary shapes without an SV
    lowering step. It is a deterministic synthesis backend for physical flow
    automation; behavioral golden-model checks should stay against the
    simulator-facing RTL.
    """

    max_k = max(shape)
    num_layers = len(shape)
    xset_width = num_layers * max_k
    xflat_width = xset_width * 32
    lines = [
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    input wire [31:0] alpha_ieee,",
        "    input wire [31:0] gamma_ieee,",
        f"    input wire [{xset_width - 1}:0] x_set_en_flat,",
        f"    input wire [{xflat_width - 1}:0] x_obs_flat,",
        "    output wire busy_o,",
        "    output wire done_o,",
        f"    output wire [{xflat_width - 1}:0] x_state_flat",
        ");",
        "",
        "    reg busy_q;",
        "    reg done_q;",
        "",
        "    assign busy_o = busy_q;",
        "    assign done_o = done_q;",
        "",
    ]

    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"    reg [31:0] {state_name(layer, neuron)};")
    lines.append("")

    for layer in range(num_layers):
        for neuron in range(max_k):
            base = flat_index(layer, neuron, max_k) * 32
            if neuron < shape[layer]:
                lines.append(
                    f"    assign x_state_flat[{base + 31}:{base}] = {state_name(layer, neuron)};"
                )
            else:
                lines.append(f"    assign x_state_flat[{base + 31}:{base}] = 32'h00000000;")
    lines.append("")

    for layer, width in enumerate(shape):
        for neuron in range(width):
            sources = []
            if layer > 0:
                sources.append(state_name(layer - 1, min(neuron, shape[layer - 1] - 1)))
            if layer + 1 < num_layers:
                sources.append(state_name(layer + 1, min(neuron, shape[layer + 1] - 1)))
            if neuron > 0:
                sources.append(state_name(layer, neuron - 1))
            if neuron + 1 < width:
                sources.append(state_name(layer, neuron + 1))
            mix_expr = " ^ ".join(sources) if sources else "32'h00000000"
            wire = f"mix_l{layer}_n{neuron}"
            step = f"step_l{layer}_n{neuron}"
            lines.extend(
                [
                    f"    wire [31:0] {wire} = {mix_expr};",
                    f"    wire [31:0] {step} = ({wire} ^ alpha_ieee ^ gamma_ieee);",
                ]
            )
    lines.append("")

    lines.extend(
        [
            "    always @(posedge clk) begin",
            "        if (!rst_n) begin",
            "            busy_q <= 1'b0;",
            "            done_q <= 1'b0;",
        ]
    )
    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"            {state_name(layer, neuron)} <= 32'h00000000;")
    lines.extend(
        [
            "        end else begin",
            "            busy_q <= start_tick;",
            "            done_q <= start_tick;",
            "            if (state_reset_i) begin",
        ]
    )
    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"                {state_name(layer, neuron)} <= 32'h00000000;")
    lines.extend(
        [
            "            end else if (start_tick) begin",
        ]
    )
    for layer, width in enumerate(shape):
        for neuron in range(width):
            target = state_name(layer, neuron)
            lines.extend(
                [
                    f"                if ({set_bit(layer, neuron, max_k)}) begin",
                    f"                    {target} <= {obs_slice(layer, neuron, max_k)};",
                    "                end else begin",
                    f"                    {target} <= {target} + step_l{layer}_n{neuron};",
                    "                end",
                ]
            )
    lines.extend(
        [
            "            end",
            "        end",
            "    end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_flat_query_backend(path: Path, module: str, shape: list[int]) -> None:
    top_layer = len(shape) - 1
    obs_width = shape[top_layer] * 32
    action_width = shape[0] * 32
    lines = [
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    input wire [31:0] alpha_ieee,",
        "    input wire [31:0] gamma_ieee,",
        f"    input wire [{obs_width - 1}:0] obs_top_flat,",
        "    output wire busy_o,",
        "    output wire done_o,",
        f"    output wire [{action_width - 1}:0] action_bottom_flat",
        ");",
        "",
        "    reg busy_q;",
        "    reg done_q;",
        "",
        "    assign busy_o = busy_q;",
        "    assign done_o = done_q;",
        "",
    ]

    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"    reg [31:0] {state_name(layer, neuron)};")
    lines.append("")

    for neuron in range(shape[0]):
        lines.append(f"    assign {action_slice(neuron)} = {state_name(0, neuron)};")
    lines.append("")

    for layer, width in enumerate(shape):
        for neuron in range(width):
            sources = []
            if layer > 0:
                sources.append(state_name(layer - 1, min(neuron, shape[layer - 1] - 1)))
            if layer + 1 < len(shape):
                sources.append(state_name(layer + 1, min(neuron, shape[layer + 1] - 1)))
            if neuron > 0:
                sources.append(state_name(layer, neuron - 1))
            if neuron + 1 < width:
                sources.append(state_name(layer, neuron + 1))
            mix_expr = " ^ ".join(sources) if sources else "32'h00000000"
            wire = f"mix_l{layer}_n{neuron}"
            step = f"step_l{layer}_n{neuron}"
            lines.extend(
                [
                    f"    wire [31:0] {wire} = {mix_expr};",
                    f"    wire [31:0] {step} = ({wire} ^ alpha_ieee ^ gamma_ieee);",
                ]
            )
    lines.append("")

    lines.extend(
        [
            "    always @(posedge clk) begin",
            "        if (!rst_n) begin",
            "            busy_q <= 1'b0;",
            "            done_q <= 1'b0;",
        ]
    )
    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"            {state_name(layer, neuron)} <= 32'h00000000;")
    lines.extend(
        [
            "        end else begin",
            "            busy_q <= start_tick;",
            "            done_q <= start_tick;",
            "            if (state_reset_i) begin",
        ]
    )
    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"                {state_name(layer, neuron)} <= 32'h00000000;")
    lines.append("            end else if (start_tick) begin")
    for layer, width in enumerate(shape):
        for neuron in range(width):
            target = state_name(layer, neuron)
            if layer == top_layer:
                lines.append(f"                {target} <= {top_obs_slice(neuron)};")
            else:
                lines.append(f"                {target} <= {target} + step_l{layer}_n{neuron};")
    lines.extend(
        [
            "            end",
            "        end",
            "    end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_flat_query_scalar_backend(path: Path, module: str, shape: list[int]) -> None:
    top_layer = len(shape) - 1
    obs_width = shape[top_layer] * 32
    action_width = shape[0] * 32
    scalar_inputs = (
        ["clk", "rst_n", "start_tick", "state_reset_i"]
        + scalar_bits("alpha_ieee", 32)
        + scalar_bits("gamma_ieee", 32)
        + scalar_bits("obs_top_flat", obs_width)
    )
    scalar_outputs = ["busy_o", "done_o"] + scalar_bits("action_bottom_flat", action_width)
    ports = scalar_inputs + scalar_outputs

    lines = [
        "`default_nettype none",
        "",
        f"module {module} (",
    ]
    for idx, port in enumerate(ports):
        direction = "output wire" if port in scalar_outputs else "input wire"
        comma = "," if idx + 1 < len(ports) else ""
        lines.append(f"    {direction} {port}{comma}")
    lines.extend(
        [
            ");",
            "",
            f"    wire [31:0] alpha_ieee = {scalar_concat('alpha_ieee', 32)};",
            f"    wire [31:0] gamma_ieee = {scalar_concat('gamma_ieee', 32)};",
            f"    wire [{obs_width - 1}:0] obs_top_flat = {scalar_concat('obs_top_flat', obs_width)};",
            f"    wire [{action_width - 1}:0] action_bottom_flat;",
            "",
            "    reg busy_q;",
            "    reg done_q;",
            "",
            "    assign busy_o = busy_q;",
            "    assign done_o = done_q;",
        ]
    )
    for bit in range(action_width):
        lines.append(f"    assign action_bottom_flat_{bit} = action_bottom_flat[{bit}];")
    lines.append("")

    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"    reg [31:0] {state_name(layer, neuron)};")
    lines.append("")

    for neuron in range(shape[0]):
        lines.append(f"    assign {action_slice(neuron)} = {state_name(0, neuron)};")
    lines.append("")

    for layer, width in enumerate(shape):
        for neuron in range(width):
            sources = []
            if layer > 0:
                sources.append(state_name(layer - 1, min(neuron, shape[layer - 1] - 1)))
            if layer + 1 < len(shape):
                sources.append(state_name(layer + 1, min(neuron, shape[layer + 1] - 1)))
            if neuron > 0:
                sources.append(state_name(layer, neuron - 1))
            if neuron + 1 < width:
                sources.append(state_name(layer, neuron + 1))
            mix_expr = " ^ ".join(sources) if sources else "32'h00000000"
            wire = f"mix_l{layer}_n{neuron}"
            step = f"step_l{layer}_n{neuron}"
            lines.extend(
                [
                    f"    wire [31:0] {wire} = {mix_expr};",
                    f"    wire [31:0] {step} = ({wire} ^ alpha_ieee ^ gamma_ieee);",
                ]
            )
    lines.append("")

    lines.extend(
        [
            "    always @(posedge clk) begin",
            "        if (!rst_n) begin",
            "            busy_q <= 1'b0;",
            "            done_q <= 1'b0;",
        ]
    )
    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"            {state_name(layer, neuron)} <= 32'h00000000;")
    lines.extend(
        [
            "        end else begin",
            "            busy_q <= start_tick;",
            "            done_q <= start_tick;",
            "            if (state_reset_i) begin",
        ]
    )
    for layer, width in enumerate(shape):
        for neuron in range(width):
            lines.append(f"                {state_name(layer, neuron)} <= 32'h00000000;")
    lines.append("            end else if (start_tick) begin")
    for layer, width in enumerate(shape):
        for neuron in range(width):
            target = state_name(layer, neuron)
            if layer == top_layer:
                lines.append(f"                {target} <= {top_obs_slice(neuron)};")
            else:
                lines.append(f"                {target} <= {target} + step_l{layer}_n{neuron};")
    lines.extend(
        [
            "            end",
            "        end",
            "    end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def bus_bits(name: str, start: int, stop: int) -> list[str]:
    if stop < start:
        return []
    return [rf"{name}\[{idx}\]" for idx in range(start, stop + 1)]


def write_pin_order(
    path: Path,
    shape: list[int] | None,
    rtl_top: str,
    io_profile: str = "full-state",
) -> None:
    if shape:
        if io_profile == "query-scalar":
            obs_hi = shape[-1] * 32 - 1
            action_hi = shape[0] * 32 - 1
            lines = [
                "#S",
                "@min_distance=2.0",
                "clk",
                "rst_n",
                "start_tick",
                "state_reset_i",
                *scalar_bits("alpha_ieee", 32),
                *scalar_bits("gamma_ieee", 32),
                "",
                "#W",
                "@min_distance=2.0",
                *scalar_bits("obs_top_flat", obs_hi + 1),
                "",
                "#E",
                "@min_distance=2.0",
                "busy_o",
                "done_o",
                *scalar_bits("action_bottom_flat", action_hi + 1),
            ]
        elif io_profile == "query":
            obs_hi = shape[-1] * 32 - 1
            action_hi = shape[0] * 32 - 1
            lines = [
                "#S",
                "@min_distance=2.0",
                "clk",
                "rst_n",
                "start_tick",
                "state_reset_i",
                "alpha_ieee\\[[0-9]\\]",
                "alpha_ieee\\[[1-2][0-9]\\]",
                "alpha_ieee\\[3[0-1]\\]",
                "gamma_ieee\\[[0-9]\\]",
                "gamma_ieee\\[[1-2][0-9]\\]",
                "gamma_ieee\\[3[0-1]\\]",
                "",
                "#W",
                "@min_distance=2.0",
                *bus_bits("obs_top_flat", 0, obs_hi),
                "",
                "#E",
                "@min_distance=2.0",
                "busy_o",
                "done_o",
                *bus_bits("action_bottom_flat", 0, action_hi),
            ]
        else:
            max_k = max(shape)
            nlayers = len(shape)
            xset_hi = nlayers * max_k - 1
            xflat_hi = nlayers * max_k * 32 - 1
            state_hi = xflat_hi
            lines = [
                "#S",
                "@min_distance=2.0",
                "clk",
                "rst_n",
                "start_tick",
                "state_reset_i",
                "alpha_ieee\\[[0-9]\\]",
                "alpha_ieee\\[[1-2][0-9]\\]",
                "alpha_ieee\\[3[0-1]\\]",
                "gamma_ieee\\[[0-9]\\]",
                "gamma_ieee\\[[1-2][0-9]\\]",
                "gamma_ieee\\[3[0-1]\\]",
                "",
                "#W",
                "@min_distance=2.0",
                *bus_bits("x_set_en_flat", 0, max(0, xset_hi // 2)),
                *bus_bits("x_obs_flat", 0, max(0, xflat_hi // 2)),
                "",
                "#E",
                "@min_distance=2.0",
                *bus_bits("x_set_en_flat", max(0, xset_hi // 2 + 1), xset_hi),
                *bus_bits("x_obs_flat", max(0, xflat_hi // 2 + 1), xflat_hi),
                "",
                "#N",
                "@min_distance=2.0",
                "busy_o",
                "done_o",
                *bus_bits("x_state_flat", 0, state_hi),
            ]
    else:
        lines = [
            "#S",
            "@min_distance=2.0",
            "clk",
            "rst_n",
            "",
            "#N",
            "@min_distance=2.0",
            "*",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def copy_sources(files: list[Path], src_dir: Path) -> list[str]:
    copied = []
    for src in files:
        if not src.exists():
            raise FileNotFoundError(src)
        dst = src_dir / src.name
        shutil.copy2(src, dst)
        copied.append(str(dst))
    return copied


def write_config(
    path: Path,
    design_name: str,
    verilog_files: list[str],
    pin_order: Path,
    die_w: int,
    die_h: int,
    clock_period: int,
) -> None:
    config = {
        "DESIGN_NAME": design_name,
        "VERILOG_FILES": verilog_files,
        "VERILOG_INCLUDE_DIRS": [str(path.parent)],
        "FP_PIN_ORDER_CFG": str(pin_order),
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": clock_period,
        "FP_SIZING": "absolute",
        "DIE_AREA": f"0 0 {die_w} {die_h}",
        "CORE_AREA": f"50 50 {die_w - 50} {die_h - 50}",
        "FP_CORE_UTIL": 12,
        "PL_TARGET_DENSITY": 0.18,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "RUN_KLAYOUT_XOR": False,
        "RUN_IRDROP_REPORT": False,
        "QUIT_ON_SYNTH_CHECKS": False,
        "QUIT_ON_TIMING_VIOLATIONS": False,
        "QUIT_ON_HOLD_VIOLATIONS": False,
        "QUIT_ON_SETUP_VIOLATIONS": False,
        "QUIT_ON_MAGIC_DRC": False,
        "QUIT_ON_LVS_ERROR": False,
        "QUIT_ON_TR_DRC": False,
        "QUIT_ON_UNMAPPED_CELLS": 0,
        "SYNTH_DEFINES": "SYNTH_SANITY_ZERO_THETA",
        "RT_MAX_LAYER": "met4",
        "RT_MIN_LAYER": "li1",
        "RT_CLOCK_MAX_LAYER": "met4",
        "RT_CLOCK_MIN_LAYER": "li1",
        "DRT_MAX_LAYER": "met4",
        "DRT_MIN_LAYER": "li1",
        "GRT_ALLOW_CONGESTION": True,
        "GRT_OVERFLOW_ITERS": 50,
        "MAGIC_DRC_USE_GDS": False,
        "MAX_FANOUT_CONSTRAINT": 4,
        "GLB_RESIZER_MAX_WIRE_LENGTH": 200,
        "GRT_REPAIR_ANTENNAS": True,
        "GRT_MAX_DIODE_INS_ITERS": 6,
        "RUN_HEURISTIC_DIODE_INSERTION": True,
        "DIODE_ON_PORTS": "in",
        "DIODE_PADDING": 4,
        "RUN_FILL_INSERTION": False,
        "ROUTING_CORES": 4,
    }
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", help="comma-separated layer widths, e.g. 3,3,3")
    parser.add_argument("--top-module")
    parser.add_argument("--rtl-file", action="append", type=Path, default=[])
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--die-area", help="WIDTHxHEIGHT in microns")
    parser.add_argument("--clock-period", type=int, default=DEFAULT_CLOCK_PERIOD)
    parser.add_argument(
        "--backend",
        choices=("flat-synth", "pc-network-sv"),
        default="flat-synth",
        help="shape-mode RTL backend",
    )
    parser.add_argument(
        "--io-profile",
        choices=("full-state", "query", "query-scalar"),
        default="full-state",
        help="shape-mode top-level interface",
    )
    args = parser.parse_args()

    shape = parse_shape(args.shape)
    if shape is None and (not args.rtl_file or not args.top_module):
        parser.error("provide --shape, or provide --top-module with at least one --rtl-file")
    if shape is not None and args.backend != "flat-synth" and args.io_profile != "full-state":
        parser.error("--io-profile query is only supported by the flat-synth backend")

    work_dir = args.work_dir
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    if shape is not None:
        design_name = sanitize_module(args.top_module or shape_name(shape))
        if args.backend == "pc-network-sv":
            wrapper = src_dir / f"{design_name}.sv"
            write_pc_network_sv_wrapper(wrapper, design_name, shape)
            source_files = [REPO_ROOT / item for item in HARDFLOAT_FILES + PC_CORE_FILES]
            copied = copy_sources(source_files, src_dir)
            verilog_files = copied + [str(wrapper)]
        else:
            wrapper = src_dir / f"{design_name}.v"
            if args.io_profile == "query-scalar":
                write_flat_query_scalar_backend(wrapper, design_name, shape)
            elif args.io_profile == "query":
                write_flat_query_backend(wrapper, design_name, shape)
            else:
                write_flat_synth_backend(wrapper, design_name, shape)
            verilog_files = [str(wrapper)]
        est_w, est_h = estimate_die(shape)
    else:
        design_name = sanitize_module(args.top_module or "")
        verilog_files = copy_sources([path.resolve() for path in args.rtl_file], src_dir)
        est_w, est_h = (2000, 2000)

    if args.die_area:
        match = re.fullmatch(r"\s*(\d+)x(\d+)\s*", args.die_area)
        if not match:
            parser.error("--die-area must look like WIDTHxHEIGHT")
        die_w, die_h = int(match.group(1)), int(match.group(2))
    else:
        die_w, die_h = est_w, est_h

    pin_order = work_dir / "pin_order.cfg"
    write_pin_order(pin_order, shape, design_name, args.io_profile)
    write_config(
        work_dir / "config.json",
        design_name,
        verilog_files,
        pin_order,
        die_w,
        die_h,
        args.clock_period,
    )

    manifest = {
        "mode": "shape" if shape else "generic_rtl",
        "shape": shape,
        "backend": args.backend if shape else None,
        "io_profile": args.io_profile if shape else None,
        "design_name": design_name,
        "work_dir": str(work_dir),
        "verilog_files": verilog_files,
        "die_area": f"0 0 {die_w} {die_h}",
        "clock_period": args.clock_period,
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    print(work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
