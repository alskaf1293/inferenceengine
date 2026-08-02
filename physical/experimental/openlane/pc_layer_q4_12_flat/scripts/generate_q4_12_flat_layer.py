#!/usr/bin/env python3
"""Generate a flat Q4.12 PC layer OpenLane work directory."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_SV2V = ROOT / "tools" / "sv2v-v0.0.13" / "sv2v-Linux" / "sv2v"
Q_BITS = 16
sys.path.insert(0, str(ROOT / "02_scripts"))

from tapeout.sv2v_yosys import rewrite  # noqa: E402


def bits(width: int) -> str:
    return f"[{width - 1}:0]"


def sl(name: str, index: int) -> str:
    return f"{name}[{Q_BITS * index + Q_BITS - 1}:{Q_BITS * index}]"


def run_sv2v(sv2v: Path, top: str, srcs: list[Path], out: Path) -> None:
    cmd = [str(sv2v), f"--top={top}"]
    cmd.extend(str(src) for src in srcs)
    with out.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def estimate_floorplan(k: int, n: int, m: int) -> tuple[str, str, float]:
    if (k, n, m) == (4, 8, 8):
        return "0 0 6000 2600", "80 80 5920 2520", 0.22
    if (k, n, m) == (8, 4, 2):
        return "0 0 3200 1800", "80 80 3120 1720", 0.24
    if (k, n, m) == (2, 8, 1):
        return "0 0 1800 1000", "80 80 1720 920", 0.22

    scale = max(1.0, k * (n + m) / 64.0)
    width = int(math.ceil(6000 * math.sqrt(scale) / 100.0) * 100)
    height = int(math.ceil(2600 * math.sqrt(scale) / 100.0) * 100)
    return f"0 0 {width} {height}", f"80 80 {width - 80} {height - 80}", 0.20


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


def emit_layer(module: str, k: int, n: int, m: int, act: int, clamp_hard: bool) -> str:
    x_obs_w = Q_BITS * k
    x_up_w = Q_BITS * n
    back_down_w = Q_BITS * m * k
    x_state_w = Q_BITS * k
    matrix_w = Q_BITS * k * n
    lines: list[str] = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "import q4_12_pkg::*;",
        "",
        f"module {module} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    input wire signed [15:0] alpha_q,",
        "    input wire signed [15:0] gamma_q,",
        f"    input wire {bits(k)} x_set_en_vec,",
        f"    input wire {bits(x_obs_w)} x_obs_q_flat,",
        f"    input wire {bits(x_up_w)} x_up_q_flat,",
        f"    input wire {bits(back_down_w)} back_from_down_q_flat,",
        "    output wire busy_o,",
        "    output wire done_o,",
        "    output wire back_up_valid_o,",
        f"    output wire {bits(x_state_w)} x_state_q_flat,",
        f"    output wire {bits(matrix_w)} back_matrix_kn_q_flat,",
        f"    output wire {bits(matrix_w)} back_matrix_nk_q_flat",
        ");",
        "",
        f"    wire {bits(k)} busy_vec;",
        f"    wire {bits(k)} done_vec;",
        f"    wire {bits(k)} back_valid_vec;",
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
        "    always @(posedge clk or negedge rst_n) begin",
        f"        if (!rst_n) done_latched <= {k}'b0;",
        f"        else if (start_edge) done_latched <= {k}'b0;",
        "        else done_latched <= done_latched | done_vec;",
        "    end",
        "",
        "    reg done_all_q;",
        "    wire done_all_now = &done_latched;",
        "    always @(posedge clk or negedge rst_n) begin",
        "        if (!rst_n) done_all_q <= 1'b0;",
        "        else done_all_q <= done_all_now;",
        "    end",
        "",
        f"    reg {bits(k)} back_valid_latched;",
        "    always @(posedge clk or negedge rst_n) begin",
        f"        if (!rst_n) back_valid_latched <= {k}'b0;",
        f"        else if (start_edge) back_valid_latched <= {k}'b0;",
        "        else back_valid_latched <= back_valid_latched | back_valid_vec;",
        "    end",
        "",
        "    assign busy_o = |busy_vec;",
        "    assign done_o = done_all_now & ~done_all_q;",
        "    assign back_up_valid_o = &back_valid_latched;",
        "",
    ]

    for i in range(k):
        lines.append(f"    wire signed [15:0] theta_{i} [{n}];")
        lines.append(f"    wire signed [15:0] x_vec_{i} [{n}];")
        lines.append(f"    wire signed [15:0] back_in_{i} [{m}];")
        lines.append(f"    wire signed [15:0] back_vec_{i} [{n}];")
        for j in range(n):
            lines.append(f"    assign theta_{i}[{j}] = 16'sd0;")
            lines.append(f"    assign x_vec_{i}[{j}] = {sl('x_up_q_flat', j)};")
            lines.append(f"    assign {sl('back_matrix_kn_q_flat', i * n + j)} = back_vec_{i}[{j}];")
        for r in range(m):
            src_idx = i * m + r
            lines.append(f"    assign back_in_{i}[{r}] = {sl('back_from_down_q_flat', src_idx)};")
        lines.append("")

    for n_idx in range(n):
        for k_idx in range(k):
            dst_index = n_idx * k + k_idx
            lines.append(f"    assign {sl('back_matrix_nk_q_flat', dst_index)} = back_vec_{k_idx}[{n_idx}];")
    lines.append("")

    for i in range(k):
        lines.extend(
            [
                "    neuron_core_single_back_q4_12 #(",
                f"        .CLAMP_HARD(1'b{1 if clamp_hard else 0}),",
                f"        .ACT_KIND({act}),",
                f"        .N({n}),",
                f"        .M({m})",
                f"    ) u_core{i} (",
                "        .clk(clk),",
                "        .rst_n(rst_n),",
                f"        .theta_preset_q(theta_{i}),",
                "        .start_tick(start_tick),",
                "        .state_reset_i(state_reset_i),",
                f"        .busy_o(busy_vec[{i}]),",
                f"        .done_o(done_vec[{i}]),",
                "        .alpha_q(alpha_q),",
                "        .gamma_q(gamma_q),",
                f"        .x_set_en(x_set_en_vec[{i}]),",
                f"        .x_obs_q({sl('x_obs_q_flat', i)}),",
                f"        .x_vec_q(x_vec_{i}),",
                f"        .back_in_q(back_in_{i}),",
                f"        .x_i_q({sl('x_state_q_flat', i)}),",
                f"        .back_vec_valid_o(back_valid_vec[{i}]),",
                f"        .back_vec_q(back_vec_{i})",
                "    );",
                "",
            ]
        )

    lines.extend(
        [
            "    wire _unused = &{1'b0, VPWR, VGND};",
            "endmodule",
            "",
            "`default_nettype wire",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--act-kind", type=int, default=1)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sv2v-bin", type=Path, default=DEFAULT_SV2V)
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--grt-adjustment", type=float, default=0.30)
    parser.add_argument("--drt-opt-iters", type=int, default=32)
    parser.add_argument("--no-clamp-hard", action="store_true")
    args = parser.parse_args()

    if args.k <= 0 or args.n <= 0 or args.m <= 0:
        raise SystemExit("expected k,n,m > 0")

    act_name = "relu" if args.act_kind == 1 else "linear"
    module = f"pc_layer_q4_12_flat_k{args.k}_n{args.n}_m{args.m}_{act_name}"
    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    wrapper_sv = src_dir / f"{module}.sv"
    wrapper_sv.write_text(
        emit_layer(module, args.k, args.n, args.m, args.act_kind, not args.no_clamp_hard),
        encoding="ascii",
    )

    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    run_sv2v(
        args.sv2v_bin,
        module,
        [ROOT / "03_rtl/nc_neuralcomputer_q4_12.sv", wrapper_sv],
        raw_v,
    )
    lowered, rewrites = rewrite(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    pin_order = args.work_dir / "pin_order.cfg"
    write_pin_order(pin_order)
    die_area, core_area, density = estimate_floorplan(args.k, args.n, args.m)

    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [str(lowered_v)],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_PIN_ORDER_CFG": str(pin_order),
        "FP_SIZING": "absolute",
        "DIE_AREA": args.die_area or die_area,
        "CORE_AREA": args.core_area or core_area,
        "FP_CORE_UTIL": 10,
        "PL_TARGET_DENSITY": args.pl_target_density if args.pl_target_density is not None else density,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "SYNTH_SHARE_RESOURCES": False,
        "SYNTH_STRATEGY": "AREA 3",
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
        "RT_MAX_LAYER": "met5",
        "RT_MIN_LAYER": "li1",
        "DRT_MAX_LAYER": "met5",
        "DRT_MIN_LAYER": "li1",
        "DRT_OPT_ITERS": args.drt_opt_iters,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_ADJUSTMENT": args.grt_adjustment,
        "RUN_HEURISTIC_DIODE_INSERTION": False,
        "DIODE_ON_PORTS": "none",
        "ROUTING_CORES": 1,
    }
    (args.work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (args.work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "k": args.k,
                "n": args.n,
                "m": args.m,
                "act_kind": args.act_kind,
                "numeric": "q4.12",
                "implementation": "flat_whole_layer",
                "wrapper_sv": str(wrapper_sv),
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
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
