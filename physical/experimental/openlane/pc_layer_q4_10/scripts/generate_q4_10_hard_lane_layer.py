#!/usr/bin/env python3
"""Generate a Q4.10 PC layer from hardened neuron-lane macros."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
Q_BITS = 14


def must_exist(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"missing {label}: {path}")
    return path


def bits(width: int) -> str:
    return f"[{width - 1}:0]"


def sl(name: str, index: int) -> str:
    return f"{name}[{Q_BITS * index + Q_BITS - 1}:{Q_BITS * index}]"


def read_lef_size(path: Path, macro: str) -> tuple[float, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(
        rf"MACRO\s+{re.escape(macro)}.*?SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;",
        text,
        flags=re.S,
    )
    if not match:
        raise SystemExit(f"could not read SIZE for {macro} from {path}")
    return float(match.group(1)), float(match.group(2))


def derive_floorplan(
    k: int,
    macro_w: float,
    macro_h: float,
    placement_style: str,
    *,
    margin_x: float,
    margin_y: float,
    spacing_x: float,
    spacing_y: float,
    placement_cols: int | None,
    stagger_x: float,
    stagger_phase: int,
) -> tuple[str, str, list[str]]:
    if placement_style == "column":
        cols = 1
    elif placement_style == "grid":
        cols = min(placement_cols or 4, k)
    else:
        raise ValueError(f"unsupported placement style: {placement_style}")
    rows = int(math.ceil(k / cols))
    placements: list[str] = []
    for i in range(k):
        col = i % cols
        row = i // cols
        x = margin_x + col * (macro_w + spacing_x)
        if placement_style == "column" and stagger_x and (row % 2) == stagger_phase:
            x += stagger_x
        y = margin_y + row * (macro_h + spacing_y)
        placements.append(f"u_core{i} {x:.3f} {y:.3f} N")

    used_w = margin_x * 2.0 + cols * macro_w + max(cols - 1, 0) * spacing_x
    if placement_style == "column":
        used_w += abs(stagger_x)
    used_h = margin_y * 2.0 + rows * macro_h + max(rows - 1, 0) * spacing_y
    die_w = int(math.ceil(used_w / 100.0) * 100)
    die_h = int(math.ceil(used_h / 100.0) * 100)
    core_margin = 90
    return (
        f"0 0 {die_w} {die_h}",
        f"{core_margin} {core_margin} {die_w - core_margin} {die_h - core_margin}",
        placements,
    )


def emit_blackbox(macro: str, n: int, m: int) -> str:
    return f"""\
/// sta-blackbox
module {macro} (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    output wire busy_o,
    output wire done_o,
    input wire signed [13:0] alpha_q,
    input wire signed [13:0] gamma_q,
    input wire x_set_en,
    input wire signed [13:0] x_obs_q,
    input wire {bits(Q_BITS * n)} x_vec_q_flat,
    input wire {bits(Q_BITS * m)} back_in_q_flat,
    output wire signed [13:0] x_i_q,
    output wire back_vec_valid_o,
    output wire {bits(Q_BITS * n)} back_vec_q_flat
);
endmodule
"""


def rewrite_power_pins_as_signal(lef_path: Path) -> None:
    text = lef_path.read_text(encoding="ascii", errors="ignore")
    for pin in ("VPWR", "VGND"):
        pattern = re.compile(rf"(  PIN {pin}\n)(.*?)(  END {pin}\n)", flags=re.S)

        def repl(match: re.Match[str]) -> str:
            body = match.group(2)
            body = re.sub(r"    DIRECTION\s+\S+\s+;", "    DIRECTION INPUT ;", body)
            body = re.sub(r"    USE\s+\S+\s+;", "    USE SIGNAL ;", body)
            return match.group(1) + body + match.group(3)

        text, count = pattern.subn(repl, text, count=1)
        if count != 1:
            raise SystemExit(f"could not rewrite {pin} pin in {lef_path}")
    lef_path.write_text(text, encoding="ascii")


def emit_parent(
    design: str,
    macro: str,
    k: int,
    n: int,
    m: int,
    *,
    compact_boundary: bool,
    compact_back_sum: bool,
    compact_back_input: bool,
    hardcode_params: bool,
    alpha_q: int,
    gamma_q: int,
) -> str:
    x_obs_w = Q_BITS * k
    x_up_w = Q_BITS * n
    back_down_w = Q_BITS * (k if compact_back_input else m * k)
    x_state_w = Q_BITS * k
    matrix_w = Q_BITS * k * n
    back_input_name = "back_sum_down_q_flat" if compact_back_input else "back_from_down_q_flat"
    output_ports = [
        "    output wire busy_o,",
        "    output wire done_o,",
        "    output wire back_up_valid_o,",
        f"    output wire {bits(x_state_w)} x_state_q_flat,",
    ]
    if not compact_boundary:
        output_ports.append(f"    output wire {bits(matrix_w)} back_matrix_kn_q_flat,")
    if compact_back_sum:
        output_ports.append(f"    output wire {bits(x_up_w)} back_sum_up_q_flat")
    else:
        output_ports.append(f"    output wire {bits(matrix_w)} back_matrix_nk_q_flat")

    lines: list[str] = [
        "`default_nettype none",
        f"module {design} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
    ]
    if not hardcode_params:
        lines.extend(
            [
                "    input wire signed [13:0] alpha_q,",
                "    input wire signed [13:0] gamma_q,",
            ]
        )
    lines.extend(
        [
        f"    input wire {bits(k)} x_set_en_vec,",
        f"    input wire {bits(x_obs_w)} x_obs_q_flat,",
        f"    input wire {bits(x_up_w)} x_up_q_flat,",
        f"    input wire {bits(back_down_w)} {back_input_name},",
        *output_ports,
        ");",
        "",
        ]
    )
    if hardcode_params:
        lines.extend(
            [
                f"    localparam signed [13:0] ALPHA_Q_CONST = 14'sd{alpha_q};",
                f"    localparam signed [13:0] GAMMA_Q_CONST = 14'sd{gamma_q};",
                "    wire signed [13:0] alpha_q = ALPHA_Q_CONST;",
                "    wire signed [13:0] gamma_q = GAMMA_Q_CONST;",
                "",
            ]
        )
    lines.extend(
        [
        f"    wire {bits(k)} busy_vec;",
        f"    wire {bits(k)} done_vec;",
        f"    wire {bits(k)} back_valid_vec;",
        ]
    )
    for i in range(k):
        lines.append(f"    wire {bits(x_up_w)} back_vec_{i};")
        lines.append(f"    wire {bits(Q_BITS * m)} back_in_core_{i};")
        if compact_back_input:
            lines.append(f"    assign {sl(f'back_in_core_{i}', 0)} = {sl('back_sum_down_q_flat', i)};")
            for slot in range(1, m):
                lines.append(f"    assign {sl(f'back_in_core_{i}', slot)} = 14'sd0;")
        else:
            lines.append(
                f"    assign back_in_core_{i} = back_from_down_q_flat[{Q_BITS * m * i + Q_BITS * m - 1}:{Q_BITS * m * i}];"
            )
    lines.append("")

    lines.extend(
        [
            "",
            "    reg start_q;",
            "    wire start_edge = start_tick & ~start_q;",
            "",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) start_q <= 1'b0;",
            "        else start_q <= start_tick;",
            "    end",
            "",
            f"    reg {bits(k)} done_latched;",
            f"    reg {bits(k)} back_valid_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            f"            done_latched <= {k}'b0;",
            f"            back_valid_latched <= {k}'b0;",
            "        end else if (start_edge) begin",
            f"            done_latched <= {k}'b0;",
            f"            back_valid_latched <= {k}'b0;",
            "        end else begin",
            "            done_latched <= done_latched | done_vec;",
            "            back_valid_latched <= back_valid_latched | back_valid_vec;",
            "        end",
            "    end",
            "",
            "    reg done_all_q;",
            "    wire done_all_now = &done_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) done_all_q <= 1'b0;",
            "        else done_all_q <= done_all_now;",
            "    end",
            "",
            "    assign busy_o = |busy_vec;",
            "    assign done_o = done_all_now & ~done_all_q;",
            "    assign back_up_valid_o = &back_valid_latched;",
            "",
        ]
    )

    for i in range(k):
        lines.extend(
            [
                f"    {macro} u_core{i} (",
                "        .VPWR(VPWR),",
                "        .VGND(VGND),",
                "        .clk(clk),",
                "        .rst_n(rst_n),",
                "        .start_tick(start_tick),",
                "        .state_reset_i(state_reset_i),",
                f"        .busy_o(busy_vec[{i}]),",
                f"        .done_o(done_vec[{i}]),",
                "        .alpha_q(alpha_q),",
                "        .gamma_q(gamma_q),",
                f"        .x_set_en(x_set_en_vec[{i}]),",
                f"        .x_obs_q({sl('x_obs_q_flat', i)}),",
                "        .x_vec_q_flat(x_up_q_flat),",
                f"        .back_in_q_flat(back_in_core_{i}),",
                f"        .x_i_q({sl('x_state_q_flat', i)}),",
                f"        .back_vec_valid_o(back_valid_vec[{i}]),",
                f"        .back_vec_q_flat(back_vec_{i})",
                "    );",
                "",
            ]
        )

    if not compact_boundary:
        for k_idx in range(k):
            lines.append(
                f"    assign back_matrix_kn_q_flat[{Q_BITS * n * k_idx + Q_BITS * n - 1}:{Q_BITS * n * k_idx}] = back_vec_{k_idx};"
            )
        lines.append("")
    if compact_back_sum:
        lines.extend(
            [
                "",
                "    function automatic signed [13:0] l_sat(input signed [31:0] x);",
                "        if (x > 32'sd8191) l_sat = 14'sd8191;",
                "        else if (x < -32'sd8192) l_sat = -14'sd8192;",
                "        else l_sat = x[13:0];",
                "    endfunction",
                "",
                "    function automatic signed [13:0] l_add(input signed [13:0] a, input signed [13:0] b);",
                "        l_add = l_sat($signed({{18{a[13]}}, a}) + $signed({{18{b[13]}}, b}));",
                "    endfunction",
                "",
            ]
        )
        for n_idx in range(n):
            acc = "14'sd0"
            for k_idx in range(k):
                src = f"back_vec_{k_idx}[{Q_BITS * n_idx + Q_BITS - 1}:{Q_BITS * n_idx}]"
                acc = f"l_add({acc}, {src})"
            lines.append(f"    assign {sl('back_sum_up_q_flat', n_idx)} = {acc};")
    else:
        for n_idx in range(n):
            for k_idx in range(k):
                src = f"back_vec_{k_idx}[{Q_BITS * n_idx + Q_BITS - 1}:{Q_BITS * n_idx}]"
                dst_index = n_idx * k + k_idx
                lines.append(f"    assign {sl('back_matrix_nk_q_flat', dst_index)} = {src};")

    lines.extend(["endmodule", "`default_nettype wire", ""])
    return "\n".join(lines)


def emit_packet_parent(
    design: str,
    macro: str,
    k: int,
    n: int,
    m: int,
    *,
    hardcode_params: bool,
    alpha_q: int,
    gamma_q: int,
    packet_data_bits: int,
) -> str:
    if k != 8 or n != 8 or m != 8:
        raise SystemExit("--packet-io currently expects k=8,n=8,m=8")
    if packet_data_bits < 4:
        raise SystemExit("--packet-data-bits must be at least 4")
    x_obs_w = Q_BITS * k
    x_up_w = Q_BITS * n
    x_state_w = Q_BITS * k
    lines: list[str] = [
        "`default_nettype none",
        f"module {design} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire rx_valid_i,",
        "    output wire rx_ready_o,",
        f"    input wire {bits(packet_data_bits)} rx_data_i,",
        "    input wire [3:0] rx_kind_i,",
        "    input wire [7:0] rx_index_i,",
        "    output wire tx_valid_o,",
        "    input wire tx_ready_i,",
        f"    output wire {bits(packet_data_bits)} tx_data_o,",
        "    output wire [3:0] tx_kind_o,",
        "    output wire [7:0] tx_index_o,",
        "    output wire busy_o,",
        "    output wire done_o,",
        "    output wire back_up_valid_o",
        ");",
        "",
        "    localparam [3:0] PKT_NOP                = 4'd0;",
        "    localparam [3:0] PKT_LOAD_X_OBS         = 4'd1;",
        "    localparam [3:0] PKT_LOAD_X_UP          = 4'd2;",
        "    localparam [3:0] PKT_LOAD_BACK_SUM_DOWN = 4'd3;",
        "    localparam [3:0] PKT_LOAD_X_SET         = 4'd4;",
        "    localparam [3:0] PKT_START              = 4'd5;",
        "    localparam [3:0] PKT_STATE_RESET        = 4'd6;",
        "    localparam [3:0] PKT_READ_X_STATE       = 4'd8;",
        "    localparam [3:0] PKT_READ_BACK_SUM_UP   = 4'd9;",
        "",
    ]
    if hardcode_params:
        lines.extend(
            [
                f"    localparam signed [13:0] ALPHA_Q_CONST = 14'sd{alpha_q};",
                f"    localparam signed [13:0] GAMMA_Q_CONST = 14'sd{gamma_q};",
                "    wire signed [13:0] alpha_q = ALPHA_Q_CONST;",
                "    wire signed [13:0] gamma_q = GAMMA_Q_CONST;",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "    wire signed [13:0] alpha_q = 14'sd51;",
                "    wire signed [13:0] gamma_q = 14'sd102;",
                "",
            ]
        )

    lines.extend(
        [
            "    reg start_tick_q;",
            "    reg state_reset_q;",
            f"    reg {bits(k)} x_set_en_vec_q;",
            f"    reg {bits(x_obs_w)} x_obs_q_flat_q;",
            f"    reg {bits(x_up_w)} x_up_q_flat_q;",
            f"    reg {bits(x_state_w)} back_sum_down_q_flat_q;",
            "",
            f"    wire {bits(k)} busy_vec;",
            f"    wire {bits(k)} done_vec;",
            f"    wire {bits(k)} back_valid_vec;",
            f"    wire {bits(x_state_w)} x_state_q_flat;",
        ]
    )
    for i in range(k):
        lines.append(f"    wire {bits(x_up_w)} back_vec_{i};")
        lines.append(f"    wire {bits(Q_BITS * m)} back_in_core_{i};")
        lines.append(f"    assign {sl(f'back_in_core_{i}', 0)} = {sl('back_sum_down_q_flat_q', i)};")
        for slot in range(1, m):
            lines.append(f"    assign {sl(f'back_in_core_{i}', slot)} = 14'sd0;")
    lines.extend(
        [
            "",
            "    reg tx_valid_q;",
            f"    reg {bits(packet_data_bits)} tx_data_q;",
            "    reg [3:0] tx_kind_q;",
            "    reg [7:0] tx_index_q;",
            "",
            "    wire accept_rx = rx_valid_i && rx_ready_o;",
            "    assign rx_ready_o = !tx_valid_q || tx_ready_i;",
            "    assign tx_valid_o = tx_valid_q;",
            "    assign tx_data_o = tx_data_q;",
            "    assign tx_kind_o = tx_kind_q;",
            "    assign tx_index_o = tx_index_q;",
            "    assign busy_o = |busy_vec;",
            "",
            f"    reg {bits(k)} done_latched;",
            f"    reg {bits(k)} back_valid_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            f"            done_latched <= {k}'b0;",
            f"            back_valid_latched <= {k}'b0;",
            "        end else if (start_tick_q) begin",
            f"            done_latched <= {k}'b0;",
            f"            back_valid_latched <= {k}'b0;",
            "        end else begin",
            "            done_latched <= done_latched | done_vec;",
            "            back_valid_latched <= back_valid_latched | back_valid_vec;",
            "        end",
            "    end",
            "    assign done_o = &done_latched;",
            "    assign back_up_valid_o = &back_valid_latched;",
            "",
            f"    function automatic {bits(packet_data_bits)} read_word112(input [111:0] value, input [7:0] index);",
            "        case (index)",
        ]
    )
    packet_words = math.ceil(112 / packet_data_bits)
    for pkt_idx in range(packet_words):
        lo = pkt_idx * packet_data_bits
        hi = min(112, (pkt_idx + 1) * packet_data_bits) - 1
        width = hi - lo + 1
        rhs = f"value[{hi}:{lo}]" if width == packet_data_bits else f"{{{packet_data_bits - width}'d0, value[{hi}:{lo}]}}"
        lines.append(f"            8'd{pkt_idx}: read_word112 = {rhs};")
    lines.extend(
        [
            f"            default: read_word112 = {packet_data_bits}'d0;",
            "        endcase",
            "    endfunction",
            "",
            "    task automatic write_word112(",
            "        inout [111:0] target,",
            "        input [7:0] index,",
            f"        input {bits(packet_data_bits)} value",
            "    );",
            "        case (index)",
        ]
    )
    for pkt_idx in range(packet_words):
        lo = pkt_idx * packet_data_bits
        hi = min(112, (pkt_idx + 1) * packet_data_bits) - 1
        width = hi - lo + 1
        rhs = "value" if width == packet_data_bits else f"value[{width - 1}:0]"
        lines.append(f"            8'd{pkt_idx}: target[{hi}:{lo}] = {rhs};")
    lines.extend(
        [
            "            default: target = target;",
            "        endcase",
            "    endtask",
            "",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            "            start_tick_q <= 1'b0;",
            "            state_reset_q <= 1'b0;",
            f"            x_set_en_vec_q <= {k}'d0;",
            f"            x_obs_q_flat_q <= {x_obs_w}'d0;",
            f"            x_up_q_flat_q <= {x_up_w}'d0;",
            f"            back_sum_down_q_flat_q <= {x_state_w}'d0;",
            "            tx_valid_q <= 1'b0;",
            f"            tx_data_q <= {packet_data_bits}'d0;",
            "            tx_kind_q <= PKT_NOP;",
            "            tx_index_q <= 8'd0;",
            "        end else begin",
            "            start_tick_q <= 1'b0;",
            "            state_reset_q <= 1'b0;",
            "            if (tx_valid_q && tx_ready_i) tx_valid_q <= 1'b0;",
            "            if (accept_rx) begin",
            "                case (rx_kind_i)",
            "                    PKT_LOAD_X_OBS: write_word112(x_obs_q_flat_q, rx_index_i, rx_data_i);",
            "                    PKT_LOAD_X_UP: write_word112(x_up_q_flat_q, rx_index_i, rx_data_i);",
            "                    PKT_LOAD_BACK_SUM_DOWN: write_word112(back_sum_down_q_flat_q, rx_index_i, rx_data_i);",
            "                    PKT_LOAD_X_SET: x_set_en_vec_q <= rx_data_i[7:0];",
            "                    PKT_START: start_tick_q <= 1'b1;",
            "                    PKT_STATE_RESET: state_reset_q <= 1'b1;",
            "                    PKT_READ_X_STATE: begin",
            "                        tx_valid_q <= 1'b1;",
            "                        tx_data_q <= read_word112(x_state_q_flat, rx_index_i);",
            "                        tx_kind_q <= rx_kind_i;",
            "                        tx_index_q <= rx_index_i;",
            "                    end",
            "                    PKT_READ_BACK_SUM_UP: begin",
            "                        tx_valid_q <= 1'b1;",
            "                        tx_data_q <= read_word112(back_sum_up_q_flat, rx_index_i);",
            "                        tx_kind_q <= rx_kind_i;",
            "                        tx_index_q <= rx_index_i;",
            "                    end",
            "                    default: begin end",
            "                endcase",
            "            end",
            "        end",
            "    end",
            "",
        ]
    )
    for i in range(k):
        lines.extend(
            [
                f"    {macro} u_core{i} (",
                "        .VPWR(VPWR),",
                "        .VGND(VGND),",
                "        .clk(clk),",
                "        .rst_n(rst_n),",
                "        .start_tick(start_tick_q),",
                "        .state_reset_i(state_reset_q),",
                f"        .busy_o(busy_vec[{i}]),",
                f"        .done_o(done_vec[{i}]),",
                "        .alpha_q(alpha_q),",
                "        .gamma_q(gamma_q),",
                f"        .x_set_en(x_set_en_vec_q[{i}]),",
                f"        .x_obs_q({sl('x_obs_q_flat_q', i)}),",
                "        .x_vec_q_flat(x_up_q_flat_q),",
                f"        .back_in_q_flat(back_in_core_{i}),",
                f"        .x_i_q({sl('x_state_q_flat', i)}),",
                f"        .back_vec_valid_o(back_valid_vec[{i}]),",
                f"        .back_vec_q_flat(back_vec_{i})",
                "    );",
                "",
            ]
        )
    lines.extend(
        [
            "    function automatic signed [13:0] l_sat(input signed [31:0] x);",
            "        if (x > 32'sd8191) l_sat = 14'sd8191;",
            "        else if (x < -32'sd8192) l_sat = -14'sd8192;",
            "        else l_sat = x[13:0];",
            "    endfunction",
            "",
            "    function automatic signed [13:0] l_add(input signed [13:0] a, input signed [13:0] b);",
            "        l_add = l_sat($signed({{18{a[13]}}, a}) + $signed({{18{b[13]}}, b}));",
            "    endfunction",
            "",
            f"    wire {bits(x_up_w)} back_sum_up_q_flat;",
        ]
    )
    for n_idx in range(n):
        acc = "14'sd0"
        for k_idx in range(k):
            src = f"back_vec_{k_idx}[{Q_BITS * n_idx + Q_BITS - 1}:{Q_BITS * n_idx}]"
            acc = f"l_add({acc}, {src})"
        lines.append(f"    assign {sl('back_sum_up_q_flat', n_idx)} = {acc};")
    lines.extend(["endmodule", "`default_nettype wire", ""])
    return "\n".join(lines)


def write_pin_order(
    path: Path,
    placement_style: str,
    *,
    k: int,
    n: int,
    compact_boundary: bool,
    compact_back_sum: bool,
    compact_back_input: bool,
    control_side: str,
    param_side: str,
    gamma1_side: str,
    hardcode_params: bool,
) -> None:
    control_pins = ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i"]
    gamma_pins = ["gamma_q.*"] if gamma1_side == param_side else [
        *[f"gamma_q\\[{bit}\\]" for bit in range(Q_BITS) if bit != 1]
    ]
    param_pins = ["alpha_q.*", *gamma_pins]
    gamma1_pin = "gamma_q\\[1\\]"
    if placement_style == "column":
        matrix_bits = Q_BITS * k * n
        split = matrix_bits // 2
        back_input_pin = "back_sum_down_q_flat.*" if compact_back_input else "back_from_down_q_flat.*"
        east_pins = [
            back_input_pin,
            "x_state_q_flat.*",
        ]
        if not compact_boundary:
            east_pins.append("back_matrix_kn_q_flat.*")
        if compact_back_sum:
            east_pins.append("back_sum_up_q_flat.*")
        else:
            east_pins.extend(f"back_matrix_nk_q_flat\\[{bit}\\]" for bit in range(split, matrix_bits))
        south_pins = ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i"]
        if not hardcode_params:
            south_pins.extend(["alpha_q.*", "gamma_q.*"])
        groups = [
            ("#S", south_pins),
            (
                "#W",
                [
                    "x_set_en_vec.*",
                    "x_obs_q_flat.*",
                    "x_up_q_flat.*",
                    *([] if compact_back_sum else [f"back_matrix_nk_q_flat\\[{bit}\\]" for bit in range(split)]),
                ],
            ),
            ("#E", east_pins),
            ("#N", ["busy_o", "done_o", "back_up_valid_o"]),
        ]
    else:
        north_pins = ["busy_o", "done_o", "back_up_valid_o", "x_state_q_flat.*"]
        north_pins.append("back_sum_up_q_flat.*" if compact_back_sum else "back_matrix_nk_q_flat.*")
        if not compact_boundary:
            north_pins.append("back_matrix_kn_q_flat.*")
        south_pins = ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i"]
        if not hardcode_params:
            south_pins.extend(["alpha_q.*", "gamma_q.*"])
        groups = [
            ("#S", south_pins),
            ("#W", ["x_set_en_vec.*", "x_obs_q_flat.*", "x_up_q_flat.*"]),
            ("#E", ["back_sum_down_q_flat.*" if compact_back_input else "back_from_down_q_flat.*"]),
            ("#N", north_pins),
        ]
    if control_side != "south":
        for _, pins in groups:
            for pin in control_pins:
                if pin in pins:
                    pins.remove(pin)
        for side, pins in groups:
            if side == f"#{control_side[0].upper()}":
                pins[:0] = control_pins
                break
    if not hardcode_params and param_side != "south":
        for _, pins in groups:
            for pin in param_pins:
                if pin in pins:
                    pins.remove(pin)
        for side, pins in groups:
            if side == f"#{param_side[0].upper()}":
                pins[:0] = param_pins
                break
    if not hardcode_params and gamma1_side != param_side:
        for _, pins in groups:
            if "gamma_q.*" in pins:
                pins.remove("gamma_q.*")
                pins.extend(gamma_pins)
            if gamma1_pin in pins:
                pins.remove(gamma1_pin)
        for side, pins in groups:
            if side == f"#{gamma1_side[0].upper()}":
                pins.insert(0, gamma1_pin)
                break
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def write_packet_pin_order(path: Path) -> None:
    lines = [
        "#S",
        "@min_distance=1.0",
        "VPWR",
        "VGND",
        "clk",
        "rst_n",
        "",
        "#W",
        "@min_distance=1.0",
        "rx_valid_i",
        "rx_ready_o",
        "rx_kind_i.*",
        "rx_index_i.*",
        "rx_data_i.*",
        "",
        "#E",
        "@min_distance=1.0",
        "tx_valid_o",
        "tx_ready_i",
        "tx_kind_o.*",
        "tx_index_o.*",
        "tx_data_o.*",
        "",
        "#N",
        "@min_distance=1.0",
        "busy_o",
        "done_o",
        "back_up_valid_o",
        "",
    ]
    path.write_text("\n".join(lines), encoding="ascii")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--act-kind", type=int, default=0)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--macro-name", default="neuron_core_single_back_q4_10_n4_m2_linear_lite")
    parser.add_argument("--macro-lef", type=Path, default=Path("/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.lef"))
    parser.add_argument("--macro-gds", type=Path, default=Path("/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.klayout.gds"))
    parser.add_argument("--macro-lib", type=Path, required=True)
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float, default=0.08)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    parser.add_argument(
        "--hardcode-params",
        action="store_true",
        help="Remove alpha_q/gamma_q top-level pins and drive lane macros from local Q4.10 constants.",
    )
    parser.add_argument("--alpha-q", type=int, default=51, help="Hardcoded alpha_q value when --hardcode-params is set.")
    parser.add_argument("--gamma-q", type=int, default=102, help="Hardcoded gamma_q value when --hardcode-params is set.")
    parser.add_argument(
        "--grt-obs",
        default="",
        help="Optional global-route obstructions, format: 'layer llx lly urx ury, ...' in microns.",
    )
    parser.add_argument("--grt-repair-antennas", type=int, choices=[0, 1], default=1)
    parser.add_argument("--grt-overflow-iters", type=int, default=50)
    parser.add_argument("--glb-resizer-design", type=int, choices=[0, 1], default=1)
    parser.add_argument("--glb-resizer-timing", type=int, choices=[0, 1], default=1)
    parser.add_argument("--synth-buffer-direct-wires", type=int, choices=[0, 1], default=1)
    parser.add_argument("--pl-buffer-ports", type=int, choices=[0, 1], default=1)
    parser.add_argument("--pl-resizer-design", type=int, choices=[0, 1], default=1)
    parser.add_argument("--pl-resizer-timing", type=int, choices=[0, 1], default=1)
    parser.add_argument("--pl-basic-placement", type=int, choices=[0, 1], default=0)
    parser.add_argument("--run-fill-insertion", type=int, choices=[0, 1], default=1)
    parser.add_argument("--run-tap-decap-insertion", type=int, choices=[0, 1], default=1)
    parser.add_argument(
        "--route-only-pdn-off",
        action="store_true",
        help="Disable parent/core PDN complexity for routing-shape probes.",
    )
    parser.add_argument(
        "--synthetic-child-abstract",
        action="store_true",
        help="Rewrite the child macro LEF into a simple parent-routing abstract with edge signal pins and collapsed OBS.",
    )
    parser.add_argument("--placement-style", choices=["column", "grid"], default="column")
    parser.add_argument(
        "--control-side",
        choices=["south", "west", "east", "north"],
        default="south",
        help="Pin side for clock/reset/start control pins.",
    )
    parser.add_argument(
        "--param-side",
        choices=["south", "west", "east", "north"],
        default="south",
        help="Pin side for alpha/gamma scalar parameter pins.",
    )
    parser.add_argument(
        "--gamma1-side",
        choices=["south", "west", "east", "north"],
        default="south",
        help="Optional side override for gamma_q[1], used for localized DRT repair probes.",
    )
    parser.add_argument("--margin-x", type=float, default=180.0)
    parser.add_argument("--margin-y", type=float, default=180.0)
    parser.add_argument("--spacing-x", type=float, default=180.0)
    parser.add_argument("--spacing-y", type=float, default=200.0)
    parser.add_argument(
        "--placement-cols",
        type=int,
        default=None,
        help="Number of physical columns for grid/banded placement. Ignored for placement-style=column.",
    )
    parser.add_argument(
        "--stagger-x",
        type=float,
        default=0.0,
        help="Optional x offset in microns for odd rows in column placement.",
    )
    parser.add_argument(
        "--stagger-phase",
        type=int,
        choices=[0, 1],
        default=1,
        help="Which row parity receives --stagger-x in column placement.",
    )
    parser.add_argument(
        "--boundary",
        choices=["full", "compact"],
        default="full",
        help="full exports both back-matrix orientations; compact exports only the layer-to-layer nk orientation.",
    )
    parser.add_argument(
        "--compact-back-sum",
        action="store_true",
        help="Export one saturated summed backward value per upstream input instead of the full KxN back matrix.",
    )
    parser.add_argument(
        "--compact-back-input",
        action="store_true",
        help="Accept one summed backward value per local lane instead of an M-slot backward input bus per lane.",
    )
    parser.add_argument(
        "--packet-io",
        action="store_true",
        help="Generate the K8 layer itself with packet RX/TX top-level IO instead of wide compact layer pins.",
    )
    parser.add_argument(
        "--packet-data-bits",
        type=int,
        choices=[4, 16, 32, 64],
        default=64,
        help="Physical packet data width for --packet-io. Narrower widths reduce pins and add packet beats.",
    )
    args = parser.parse_args()

    if args.k <= 0 or args.n <= 0 or args.m <= 0:
        raise SystemExit("expected k,n,m > 0")
    if args.placement_cols is not None and args.placement_cols <= 0:
        raise SystemExit("expected placement-cols > 0")
    for value, label in [(args.alpha_q, "alpha-q"), (args.gamma_q, "gamma-q")]:
        if value < -(1 << (Q_BITS - 1)) or value >= (1 << (Q_BITS - 1)):
            raise SystemExit(f"{label} does not fit signed Q4.10/Q_BITS={Q_BITS}: {value}")

    act_name = "relu" if args.act_kind == 1 else "linear"
    design = f"pc_layer_q4_10_hardlane_k{args.k}_n{args.n}_m{args.m}_{act_name}"
    if args.packet_io:
        design += "_packetio"
    elif args.compact_back_sum and args.compact_back_input:
        design += "_compactio"
    elif args.compact_back_sum:
        design += "_backsum"
    elif args.compact_back_input:
        design += "_backsumin"
    macro_lef = must_exist(args.macro_lef, "macro LEF")
    macro_gds = must_exist(args.macro_gds, "macro GDS")
    macro_lib = must_exist(args.macro_lib, "macro LIB")

    macro_w, macro_h = read_lef_size(macro_lef, args.macro_name)
    die_area, core_area, placements = derive_floorplan(
        args.k,
        macro_w,
        macro_h,
        args.placement_style,
        margin_x=args.margin_x,
        margin_y=args.margin_y,
        spacing_x=args.spacing_x,
        spacing_y=args.spacing_y,
        placement_cols=args.placement_cols,
        stagger_x=args.stagger_x,
        stagger_phase=args.stagger_phase,
    )
    die_area = args.die_area or die_area
    core_area = args.core_area or core_area

    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    if args.packet_io:
        parent_rtl = emit_packet_parent(
            design,
            args.macro_name,
            args.k,
            args.n,
            args.m,
            hardcode_params=args.hardcode_params,
            alpha_q=args.alpha_q,
            gamma_q=args.gamma_q,
            packet_data_bits=args.packet_data_bits,
        )
    else:
        parent_rtl = emit_parent(
            design,
            args.macro_name,
            args.k,
            args.n,
            args.m,
            compact_boundary=args.boundary == "compact",
            compact_back_sum=args.compact_back_sum,
            compact_back_input=args.compact_back_input,
            hardcode_params=args.hardcode_params,
            alpha_q=args.alpha_q,
            gamma_q=args.gamma_q,
        )
    (src_dir / f"{design}.v").write_text(parent_rtl, encoding="ascii")
    (src_dir / f"{args.macro_name}_blackbox.v").write_text(
        emit_blackbox(args.macro_name, args.n, args.m),
        encoding="ascii",
    )
    if args.packet_io:
        write_packet_pin_order(args.work_dir / "pin_order.cfg")
    else:
        write_pin_order(
            args.work_dir / "pin_order.cfg",
            args.placement_style,
            k=args.k,
            n=args.n,
            compact_boundary=args.boundary == "compact",
            compact_back_sum=args.compact_back_sum,
            compact_back_input=args.compact_back_input,
            control_side=args.control_side,
            param_side=args.param_side,
            gamma1_side=args.gamma1_side,
            hardcode_params=args.hardcode_params,
        )
    (args.work_dir / "macro_placement.cfg").write_text("\n".join(placements) + "\n", encoding="ascii")

    met4_lef = args.work_dir / f"{args.macro_name}_pdn_met4only.lef"
    lef_env = os.environ.copy()
    if args.synthetic_child_abstract:
        lef_env.update(
            {
                "SYNTHESIZE_BOUNDARY_SIGNAL_PINS": "true",
                "COLLAPSE_OBS_FOR_PARENT": "true",
                "OBS_COLLAPSE_LAYERS": "li1,mcon,met1,via,met2,via2,met3,via3",
                "OBS_PRESERVE_LAYERS": "",
                "OBS_COLLAPSE_INSET": "8.000",
                "BOUNDARY_PIN_LAYOUT": "banded",
                "BOUNDARY_PIN_LAYER": "met5",
                "BOUNDARY_PIN_WIDTH": "2.000",
                "BOUNDARY_PIN_DEPTH": "2.000",
                "BOUNDARY_PIN_MARGIN": "20.000",
                "BOUNDARY_PIN_GROUP_SIDE_OVERRIDES": (
                    "x_vec_q_flat:W,back_in_q_flat:W,alpha_q:S,gamma_q:S,"
                    "clk:S,rst_n:S,start_tick:S,state_reset_i:S,x_set_en:S,"
                    "x_obs_q:S,x_i_q:E,back_vec_valid_o:E,back_vec_q_flat:E,"
                    "busy_o:N,done_o:N"
                ),
            }
        )
    subprocess.run(
        [
            "python3",
            str(ROOT / "physical/experimental/openlane/pc_layer_grid_k3/scripts/make_met4_only_lef.py"),
            str(macro_lef),
            str(met4_lef),
        ],
        env=lef_env,
        check=True,
    )
    if args.route_only_pdn_off:
        rewrite_power_pins_as_signal(met4_lef)

    hooks = ", ".join(f"u_core{i} VPWR VGND VPWR VGND" for i in range(args.k))
    config = {
        "DESIGN_NAME": design,
        "VERILOG_FILES": [str(src_dir / f"{design}.v")],
        "VERILOG_FILES_BLACKBOX": [str(src_dir / f"{args.macro_name}_blackbox.v")],
        "EXTRA_LEFS": [str(met4_lef)],
        "EXTRA_GDS_FILES": [str(macro_gds)],
        "EXTRA_LIBS": [str(macro_lib)],
        "MACRO_PLACEMENT_CFG": str(args.work_dir / "macro_placement.cfg"),
        "FP_PIN_ORDER_CFG": str(args.work_dir / "pin_order.cfg"),
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_SIZING": "absolute",
        "DIE_AREA": die_area,
        "CORE_AREA": core_area,
        "FP_CORE_UTIL": 8,
        "PL_TARGET_DENSITY": args.pl_target_density,
        "PL_RESIZER_BUFFER_INPUT_PORTS": args.pl_buffer_ports,
        "PL_RESIZER_BUFFER_OUTPUT_PORTS": args.pl_buffer_ports,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS": args.pl_resizer_design,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": args.pl_resizer_timing,
        "PL_BASIC_PLACEMENT": args.pl_basic_placement,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "RUN_FILL_INSERTION": bool(args.run_fill_insertion),
        "RUN_TAP_DECAP_INSERTION": bool(args.run_tap_decap_insertion),
        "SYNTH_READ_BLACKBOX_LIB": True,
        "SYNTH_BUFFER_DIRECT_WIRES": args.synth_buffer_direct_wires,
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
        "VDD_NETS": ["VPWR"],
        "GND_NETS": ["VGND"],
        "RT_MAX_LAYER": "met5",
        "RT_CLOCK_MAX_LAYER": "met5",
        "DRT_MAX_LAYER": "met5",
        "FP_PDN_VDD_NET": "VPWR",
        "FP_PDN_GND_NET": "VGND",
        "FP_PDN_ENABLE_GLOBAL_CONNECTIONS": 0 if args.route_only_pdn_off else 1,
        "FP_PDN_CORE_RING": 0 if args.route_only_pdn_off else 1,
        "FP_PDN_ENABLE_MACROS_GRID": 0 if args.route_only_pdn_off else 1,
        "FP_PDN_CHECK_NODES": 0 if args.route_only_pdn_off else 1,
        "FP_PDN_SKIPTRIM": 0,
        "GRT_MACRO_EXTENSION": 2,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_OVERFLOW_ITERS": args.grt_overflow_iters,
        "GRT_REPAIR_ANTENNAS": bool(args.grt_repair_antennas),
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": args.glb_resizer_design,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": args.glb_resizer_timing,
        "DRT_OPT_ITERS": args.drt_opt_iters,
    }
    if not args.route_only_pdn_off:
        config["FP_PDN_MACRO_HOOKS"] = hooks
    if args.grt_obs:
        config["GRT_OBS"] = args.grt_obs
    (args.work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (args.work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": design,
                "k": args.k,
                "n": args.n,
                "m": args.m,
                "numeric": "q4.10",
                "macro_name": args.macro_name,
                "macro_lef": str(macro_lef),
                "macro_gds": str(macro_gds),
                "macro_lib": str(macro_lib),
                "macro_size_um": [macro_w, macro_h],
                "placement_style": args.placement_style,
                "margin_x": args.margin_x,
                "margin_y": args.margin_y,
                "spacing_x": args.spacing_x,
                "spacing_y": args.spacing_y,
                "placement_cols": args.placement_cols,
                "stagger_x": args.stagger_x,
                "stagger_phase": args.stagger_phase,
                "boundary": args.boundary,
                "compact_back_sum": args.compact_back_sum,
                "compact_back_input": args.compact_back_input,
                "control_side": args.control_side,
                "param_side": args.param_side,
                "gamma1_side": args.gamma1_side,
                "hardcode_params": args.hardcode_params,
                "packet_io": args.packet_io,
                "packet_data_bits": args.packet_data_bits,
                "alpha_q": args.alpha_q if args.hardcode_params else None,
                "gamma_q": args.gamma_q if args.hardcode_params else None,
                "grt_repair_antennas": bool(args.grt_repair_antennas),
                "glb_resizer_design": bool(args.glb_resizer_design),
                "glb_resizer_timing": bool(args.glb_resizer_timing),
                "grt_obs": args.grt_obs,
                "lane_logical_fan_in_values": args.n + args.m,
                "lane_logical_fan_out_values": args.n + 1,
                "lane_input_data_pins": Q_BITS * (args.n + args.m),
                "lane_output_data_pins": Q_BITS * (args.n + 1),
                "layer_back_matrix_bits": 0 if args.compact_back_sum else Q_BITS * args.k * args.n,
                "layer_back_sum_bits": Q_BITS * args.n if args.compact_back_sum else 0,
                "layer_back_input_bits": Q_BITS * args.k if args.compact_back_input else Q_BITS * args.m * args.k,
                "die_area": die_area,
                "core_area": core_area,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )
    print(args.work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
