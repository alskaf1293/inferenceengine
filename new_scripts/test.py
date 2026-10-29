
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
Q_BITS = 14

def emit_slice(name, index):
    return f"{name}[{Q_BITS * index + Q_BITS - 1}:{Q_BITS * index}]"

def emit_wrapper(module, n, m, act, clamp_hard, core_variant):
    if core_variant not in {'original', 'lite'}:
        raise ValueError('Choose original or lite')
    if core_variant == 'original':
        inst_header = [
            '    neuron_core_single_back_q4_10 #(',
            f"        .CLAMP_HARD(1'b{int(clamp_hard)}),",
            f'        .ACT_KIND({act}),', f'        .N({n}),',
            f'        .M({m})', '    ) u_core (',
        ]
    else:
        inst_header = [
            '    neuron_core_single_back_q4_10_lite #(',
            f"        .CLAMP_HARD(1'b{int(clamp_hard)}),",
            f'        .ACT_KIND({act}),', f'        .N({n}),',
            f'        .M({m}),', "        .SATURATING(1'b1)", '    ) u_core (',
        ]

    lines: list[str] = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "import q4_10_pkg::*;",
        "",
        f"module {module} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    output wire busy_o,",
        "    output wire done_o,",
        "    input wire signed [13:0] alpha_q,",
        "    input wire signed [13:0] gamma_q,",
        "    input wire x_set_en,",
        "    input wire signed [13:0] x_obs_q,",
        f"    input wire [{Q_BITS * n - 1}:0] x_vec_q_flat,",
        f"    input wire [{Q_BITS * max(m, 1) - 1}:0] back_in_q_flat,",
        "    output wire signed [13:0] x_i_q,",
        "    output wire back_vec_valid_o,",
        f"    output wire [{Q_BITS * n - 1}:0] back_vec_q_flat",
        ");",
        "",
        f"    wire signed [13:0] theta_preset_q [{n}];",
        f"    wire signed [13:0] x_vec_q [{n}];",
        f"    wire signed [13:0] back_in_q [{max(m, 1)}];",
        f"    wire signed [13:0] back_vec_q [{n}];",
        "",
    ]
    for i in range(n):
        lines.append(f"    assign theta_preset_q[{i}] = 14'sd0;")
        lines.append(f"    assign x_vec_q[{i}] = {emit_slice('x_vec_q_flat', i)};")
        lines.append(f"    assign {emit_slice('back_vec_q_flat', i)} = back_vec_q[{i}];")
    for i in range(max(m, 1)):
        lines.append(f"    assign back_in_q[{i}] = {emit_slice('back_in_q_flat', i)};")

    lines.extend(
        [
            "",
            *inst_header,
            "        .clk(clk),",
            "        .rst_n(rst_n),",
            "        .theta_preset_q(theta_preset_q),",
            "        .start_tick(start_tick),",
            "        .state_reset_i(state_reset_i),",
            "        .busy_o(busy_o),",
            "        .done_o(done_o),",
            "        .alpha_q(alpha_q),",
            "        .gamma_q(gamma_q),",
            "        .x_set_en(x_set_en),",
            "        .x_obs_q(x_obs_q),",
            "        .x_vec_q(x_vec_q),",
            "        .back_in_q(back_in_q),",
            "        .x_i_q(x_i_q),",
            "        .back_vec_valid_o(back_vec_valid_o),",
            "        .back_vec_q(back_vec_q)",
            "    );",
            "",
            "    wire _unused = &{1'b0, VPWR, VGND};",
            "endmodule",
            "",
            "`default_nettype wire",
            "",
        ]
    )
    return "\n".join(lines)

text = emit_wrapper(
    module="my_neuron",
    n=4,
    m=2,
    act=0,
    clamp_hard=True,
    core_variant="lite",
)
print(text)