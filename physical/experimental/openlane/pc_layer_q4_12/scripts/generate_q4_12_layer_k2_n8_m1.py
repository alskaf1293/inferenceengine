#!/usr/bin/env python3
"""Generate a Q4.12 K=2,N=8,M=1 hard-macro layer OpenLane work directory."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
NEURON_MACRO = "neuron_core_single_back_q4_12_n8_m1_relu"
DESIGN_NAME = "pc_layer_q4_12_k2_n8_m1_relu"
Q_BITS = 16
K = 2
N = 8
M = 1


def must_exist(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"missing {label}: {path}")
    return path


def bits(width: int) -> str:
    return f"[{width - 1}:0]"


def sl(name: str, index: int) -> str:
    return f"{name}[{Q_BITS * index + Q_BITS - 1}:{Q_BITS * index}]"


def emit_blackbox() -> str:
    return f"""\
/// sta-blackbox
module {NEURON_MACRO} (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    output wire busy_o,
    output wire done_o,
    input wire signed [15:0] alpha_q,
    input wire signed [15:0] gamma_q,
    input wire x_set_en,
    input wire signed [15:0] x_obs_q,
    input wire {bits(Q_BITS * N)} x_vec_q_flat,
    input wire {bits(Q_BITS * M)} back_in_q_flat,
    output wire signed [15:0] x_i_q,
    output wire back_vec_valid_o,
    output wire {bits(Q_BITS * N)} back_vec_q_flat
);
endmodule
"""


def emit_parent() -> str:
    lines: list[str] = [
        "`default_nettype none",
        f"module {DESIGN_NAME} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    input wire signed [15:0] alpha_q,",
        "    input wire signed [15:0] gamma_q,",
        "    input wire [1:0] x_set_en_vec,",
        "    input wire [31:0] x_obs_q_flat,",
        "    input wire [127:0] x_up_q_flat,",
        "    input wire [31:0] back_from_down_q_flat,",
        "    output wire busy_o,",
        "    output wire done_o,",
        "    output wire back_up_valid_o,",
        "    output wire [31:0] x_state_q_flat,",
        "    output wire [255:0] back_matrix_kn_q_flat,",
        "    output wire [255:0] back_matrix_nk_q_flat",
        ");",
        "",
        "    wire [1:0] busy_vec;",
        "    wire [1:0] done_vec;",
        "    wire [1:0] back_valid_vec;",
        "    wire [127:0] back_vec_0;",
        "    wire [127:0] back_vec_1;",
        "",
        "    reg start_q;",
        "    wire start_edge = start_tick & ~start_q;",
        "",
        "    always @(posedge clk or negedge rst_n) begin",
        "        if (!rst_n) begin",
        "            start_q <= 1'b0;",
        "        end else begin",
        "            start_q <= start_tick;",
        "        end",
        "    end",
        "",
        "    reg [1:0] done_latched;",
        "    always @(posedge clk or negedge rst_n) begin",
        "        if (!rst_n) begin",
        "            done_latched <= 2'b00;",
        "        end else if (start_edge) begin",
        "            done_latched <= 2'b00;",
        "        end else begin",
        "            done_latched <= done_latched | done_vec;",
        "        end",
        "    end",
        "",
        "    reg done_all_q;",
        "    wire done_all_now = &done_latched;",
        "    always @(posedge clk or negedge rst_n) begin",
        "        if (!rst_n) begin",
        "            done_all_q <= 1'b0;",
        "        end else begin",
        "            done_all_q <= done_all_now;",
        "        end",
        "    end",
        "",
        "    reg [1:0] back_valid_latched;",
        "    always @(posedge clk or negedge rst_n) begin",
        "        if (!rst_n) begin",
        "            back_valid_latched <= 2'b00;",
        "        end else if (start_edge) begin",
        "            back_valid_latched <= 2'b00;",
        "        end else begin",
        "            back_valid_latched <= back_valid_latched | back_valid_vec;",
        "        end",
        "    end",
        "",
        "    assign busy_o = |busy_vec;",
        "    assign done_o = done_all_now & ~done_all_q;",
        "    assign back_up_valid_o = &back_valid_latched;",
        "",
    ]

    for i in range(K):
        lines.extend(
            [
                f"    {NEURON_MACRO} u_core{i} (",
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
                f"        .back_in_q_flat({sl('back_from_down_q_flat', i)}),",
                f"        .x_i_q({sl('x_state_q_flat', i)}),",
                f"        .back_vec_valid_o(back_valid_vec[{i}]),",
                f"        .back_vec_q_flat(back_vec_{i})",
                "    );",
                "",
            ]
        )

    lines.extend(
        [
            "    assign back_matrix_kn_q_flat[127:0] = back_vec_0;",
            "    assign back_matrix_kn_q_flat[255:128] = back_vec_1;",
            "",
        ]
    )
    for n_idx in range(N):
        for k_idx in range(K):
            src = f"back_vec_{k_idx}[{Q_BITS * n_idx + Q_BITS - 1}:{Q_BITS * n_idx}]"
            dst_index = n_idx * K + k_idx
            lines.append(f"    assign {sl('back_matrix_nk_q_flat', dst_index)} = {src};")

    lines.extend(["endmodule", "`default_nettype wire", ""])
    return "\n".join(lines)


def write_pin_order(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=1.0",
                "VPWR",
                "VGND",
                "clk",
                "rst_n",
                "start_tick",
                "state_reset_i",
                "alpha_q.*",
                "gamma_q.*",
                "",
                "#W",
                "@min_distance=1.0",
                "x_set_en_vec.*",
                "x_obs_q_flat.*",
                "x_up_q_flat.*",
                "",
                "#E",
                "@min_distance=1.0",
                "back_from_down_q_flat.*",
                "",
                "#N",
                "@min_distance=1.0",
                "busy_o",
                "done_o",
                "back_up_valid_o",
                "x_state_q_flat.*",
                "back_matrix_kn_q_flat.*",
                "back_matrix_nk_q_flat.*",
                "",
            ]
        ),
        encoding="ascii",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--neuron-run-dir", type=Path, required=True)
    parser.add_argument("--die-area", default="0 0 1800 900")
    parser.add_argument("--core-area", default="80 80 1720 820")
    parser.add_argument("--pl-target-density", type=float, default=0.10)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    args = parser.parse_args()

    final = args.neuron_run_dir / "results" / "final"
    neuron_lef = must_exist(final / "lef" / f"{NEURON_MACRO}.lef", "neuron LEF")
    neuron_gds = must_exist(final / "gds" / f"{NEURON_MACRO}.gds", "neuron GDS")
    neuron_lib = must_exist(final / "lib" / f"{NEURON_MACRO}.lib", "neuron LIB")

    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / f"{DESIGN_NAME}.v").write_text(emit_parent(), encoding="ascii")
    (src_dir / f"{NEURON_MACRO}_blackbox.v").write_text(emit_blackbox(), encoding="ascii")
    write_pin_order(args.work_dir / "pin_order.cfg")
    (args.work_dir / "macro_placement.cfg").write_text(
        "\n".join(["u_core0 120 170 N", "u_core1 960 170 N", ""]),
        encoding="ascii",
    )

    met4_lef = args.work_dir / f"{NEURON_MACRO}_pdn_met4only.lef"
    subprocess.run(
        [
            "python3",
            str(ROOT / "physical/experimental/openlane/pc_layer_grid_k3/scripts/make_met4_only_lef.py"),
            str(neuron_lef),
            str(met4_lef),
        ],
        check=True,
    )

    config = {
        "DESIGN_NAME": DESIGN_NAME,
        "VERILOG_FILES": [str(src_dir / f"{DESIGN_NAME}.v")],
        "VERILOG_FILES_BLACKBOX": [str(src_dir / f"{NEURON_MACRO}_blackbox.v")],
        "EXTRA_LEFS": [str(met4_lef)],
        "EXTRA_GDS_FILES": [str(neuron_gds)],
        "EXTRA_LIBS": [str(neuron_lib)],
        "MACRO_PLACEMENT_CFG": str(args.work_dir / "macro_placement.cfg"),
        "FP_PIN_ORDER_CFG": str(args.work_dir / "pin_order.cfg"),
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_SIZING": "absolute",
        "DIE_AREA": args.die_area,
        "CORE_AREA": args.core_area,
        "FP_CORE_UTIL": 10,
        "PL_TARGET_DENSITY": args.pl_target_density,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "SYNTH_READ_BLACKBOX_LIB": True,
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
        "FP_PDN_ENABLE_GLOBAL_CONNECTIONS": 1,
        "FP_PDN_CORE_RING": 1,
        "FP_PDN_ENABLE_MACROS_GRID": 1,
        "FP_PDN_CHECK_NODES": 1,
        "FP_PDN_SKIPTRIM": 0,
        "FP_PDN_MACRO_HOOKS": "u_core0 VPWR VGND VPWR VGND, u_core1 VPWR VGND VPWR VGND",
        "GRT_MACRO_EXTENSION": 2,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_REPAIR_ANTENNAS": False,
        "DRT_OPT_ITERS": args.drt_opt_iters,
    }
    (args.work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (args.work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": DESIGN_NAME,
                "k": K,
                "n": N,
                "m": M,
                "numeric": "q4.12",
                "neuron_macro": NEURON_MACRO,
                "neuron_run_dir": str(args.neuron_run_dir),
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
