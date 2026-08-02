#!/usr/bin/env python3
"""Generate a fixed-shape Q4.12 PC neuron tile OpenLane work directory."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_SV2V = ROOT / "tools" / "sv2v-v0.0.13" / "sv2v-Linux" / "sv2v"
sys.path.insert(0, str(ROOT / "02_scripts"))

from tapeout.sv2v_yosys import rewrite  # noqa: E402


Q_BITS = 16


def emit_slice(name: str, index: int) -> str:
    return f"{name}[{Q_BITS * index + Q_BITS - 1}:{Q_BITS * index}]"


def emit_wrapper(module: str, n: int, m: int, act: int, clamp_hard: bool) -> str:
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
        "    output wire busy_o,",
        "    output wire done_o,",
        "    input wire signed [15:0] alpha_q,",
        "    input wire signed [15:0] gamma_q,",
        "    input wire x_set_en,",
        "    input wire signed [15:0] x_obs_q,",
        f"    input wire [{Q_BITS * n - 1}:0] x_vec_q_flat,",
        f"    input wire [{Q_BITS * max(m, 1) - 1}:0] back_in_q_flat,",
        "    output wire signed [15:0] x_i_q,",
        "    output wire back_vec_valid_o,",
        f"    output wire [{Q_BITS * n - 1}:0] back_vec_q_flat",
        ");",
        "",
        f"    wire signed [15:0] theta_preset_q [{n}];",
        f"    wire signed [15:0] x_vec_q [{n}];",
        f"    wire signed [15:0] back_in_q [{max(m, 1)}];",
        f"    wire signed [15:0] back_vec_q [{n}];",
        "",
    ]
    for i in range(n):
        lines.append(f"    assign theta_preset_q[{i}] = 16'sd0;")
        lines.append(f"    assign x_vec_q[{i}] = {emit_slice('x_vec_q_flat', i)};")
        lines.append(f"    assign {emit_slice('back_vec_q_flat', i)} = back_vec_q[{i}];")
    for i in range(max(m, 1)):
        lines.append(f"    assign back_in_q[{i}] = {emit_slice('back_in_q_flat', i)};")

    lines.extend(
        [
            "",
            "    neuron_core_single_back_q4_12 #(",
            f"        .CLAMP_HARD(1'b{1 if clamp_hard else 0}),",
            f"        .ACT_KIND({act}),",
            f"        .N({n}),",
            f"        .M({max(m, 1)})",
            "    ) u_core (",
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


def write_pin_order(path: Path) -> None:
    groups = [
        ("#S", ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
        ("#W", ["x_set_en", "x_obs_q.*", "x_vec_q_flat.*"]),
        ("#E", ["back_in_q_flat.*"]),
        ("#N", ["busy_o", "done_o", "x_i_q.*", "back_vec_valid_o", "back_vec_q_flat.*"]),
    ]
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def estimate_floorplan(n: int, m: int) -> tuple[str, str, float]:
    if (n, m) in {(8, 1), (4, 2)}:
        return "0 0 700 550", "45 45 655 505", 0.32

    scale = max(1.0, (n + max(m, 1)) / 9.0)
    width = int(math.ceil(1800 * math.sqrt(scale) / 100.0) * 100)
    height = int(math.ceil(1000 * math.sqrt(scale) / 100.0) * 100)
    return f"0 0 {width} {height}", f"60 60 {width - 60} {height - 60}", 0.18


def run_sv2v(sv2v: Path, top: str, srcs: list[Path], out: Path) -> None:
    cmd = [str(sv2v), f"--top={top}"]
    cmd.extend(str(src) for src in srcs)
    with out.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--act-kind", type=int, default=1)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sv2v-bin", type=Path, default=DEFAULT_SV2V)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float)
    parser.add_argument("--grt-adjustment", type=float, default=0.30)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    parser.add_argument("--no-clamp-hard", action="store_true")
    args = parser.parse_args()

    if args.n <= 0 or args.m <= 0:
        raise SystemExit("expected n>0 and m>0")

    act_name = "relu" if args.act_kind == 1 else "linear"
    module = f"neuron_core_single_back_q4_12_n{args.n}_m{args.m}_{act_name}"
    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    wrapper_sv = src_dir / f"{module}.sv"
    wrapper_sv.write_text(
        emit_wrapper(module, args.n, args.m, args.act_kind, not args.no_clamp_hard),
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
    die_area, core_area, density = estimate_floorplan(args.n, args.m)

    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [str(lowered_v)],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_PIN_ORDER_CFG": str(pin_order),
        "FP_SIZING": "absolute",
        "DIE_AREA": args.die_area or die_area,
        "CORE_AREA": args.core_area or core_area,
        "FP_CORE_UTIL": 12,
        "PL_TARGET_DENSITY": args.pl_target_density if args.pl_target_density is not None else density,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "SYNTH_SHARE_RESOURCES": False,
        "SYNTH_STRATEGY": "AREA 3",
        "RUN_KLAYOUT_XOR": False,
        "RUN_IRDROP_REPORT": False,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": False,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": False,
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
        "RUN_FILL_INSERTION": False,
        "ROUTING_CORES": 1,
    }
    (args.work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (args.work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "n": args.n,
                "m": args.m,
                "act_kind": args.act_kind,
                "clamp_hard": not args.no_clamp_hard,
                "numeric": "q4.12",
                "fixed_theta": True,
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
