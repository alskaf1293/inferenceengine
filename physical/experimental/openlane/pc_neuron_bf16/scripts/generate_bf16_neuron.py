#!/usr/bin/env python3
"""Generate a fixed-shape BF16 PC neuron tile OpenLane work directory."""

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


def emit_slice(name: str, index: int) -> str:
    return f"{name}[{32 * index + 31}:{32 * index}]"


def emit_wrapper(module: str, n: int, m: int, act: int, clamp_hard: bool) -> str:
    lines: list[str] = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "import bf16_pkg::*;",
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
        "    input wire [31:0] alpha_ieee,",
        "    input wire [31:0] gamma_ieee,",
        "    input wire x_set_en,",
        "    input wire [31:0] x_obs_ieee,",
        f"    input wire [{32 * n - 1}:0] x_vec_ieee_flat,",
        f"    input wire [{32 * max(m, 1) - 1}:0] back_in_ieee_flat,",
        "    output wire [31:0] x_i_ieee,",
        "    output wire back_vec_valid_o,",
        f"    output wire [{32 * n - 1}:0] back_vec_ieee_flat",
        ");",
        "",
        f"    wire [31:0] theta_preset_ieee [{n}];",
        f"    wire [31:0] x_vec_ieee [{n}];",
        f"    wire [31:0] back_in_ieee [{max(m, 1)}];",
        f"    wire [31:0] back_vec_ieee [{n}];",
        "",
    ]
    for i in range(n):
        lines.append(f"    assign theta_preset_ieee[{i}] = 32'h00000000;")
        lines.append(f"    assign x_vec_ieee[{i}] = {emit_slice('x_vec_ieee_flat', i)};")
        lines.append(f"    assign {emit_slice('back_vec_ieee_flat', i)} = back_vec_ieee[{i}];")
    for i in range(max(m, 1)):
        lines.append(f"    assign back_in_ieee[{i}] = {emit_slice('back_in_ieee_flat', i)};")

    lines.extend(
        [
            "",
            "    neuron_core_single_back_bf16 #(",
            f"        .CLAMP_HARD(1'b{1 if clamp_hard else 0}),",
            f"        .ACT_KIND({act}),",
            f"        .N({n}),",
            f"        .M({max(m, 1)})",
            "    ) u_core (",
            "        .clk(clk),",
            "        .rst_n(rst_n),",
            "        .theta_preset_ieee(theta_preset_ieee),",
            "        .start_tick(start_tick),",
            "        .state_reset_i(state_reset_i),",
            "        .busy_o(busy_o),",
            "        .done_o(done_o),",
            "        .alpha_ieee(alpha_ieee),",
            "        .gamma_ieee(gamma_ieee),",
            "        .x_set_en(x_set_en),",
            "        .x_obs_ieee(x_obs_ieee),",
            "        .x_vec_ieee(x_vec_ieee),",
            "        .back_in_ieee(back_in_ieee),",
            "        .x_i_ieee(x_i_ieee),",
            "        .back_vec_valid_o(back_vec_valid_o),",
            "        .back_vec_ieee(back_vec_ieee)",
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
        ("#S", ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_ieee.*", "gamma_ieee.*"]),
        ("#W", ["x_set_en", "x_obs_ieee.*", "x_vec_ieee_flat.*"]),
        ("#E", ["back_in_ieee_flat.*"]),
        ("#N", ["busy_o", "done_o", "x_i_ieee.*", "back_vec_valid_o", "back_vec_ieee_flat.*"]),
    ]
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def estimate_floorplan(n: int, m: int) -> tuple[str, str, float]:
    scale = max(1.0, (n + max(m, 1)) / 9.0)
    width = int(math.ceil(5200 * math.sqrt(scale) / 100.0) * 100)
    height = int(math.ceil(2600 * math.sqrt(scale) / 100.0) * 100)
    return f"0 0 {width} {height}", f"80 80 {width - 80} {height - 80}", 0.08


def run_sv2v(sv2v: Path, top: str, srcs: list[Path], out: Path, defines: list[str]) -> None:
    cmd = [str(sv2v), f"--top={top}"]
    for define in defines:
        cmd.append(f"-D{define}")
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
    parser.add_argument("--grt-adjustment", type=float, default=0.20)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    parser.add_argument("--no-clamp-hard", action="store_true")
    parser.add_argument(
        "--bf16-sync-reset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compile BF16 flops with synchronous reset for OpenLane mapping.",
    )
    args = parser.parse_args()

    if args.n <= 0 or args.m <= 0:
        raise SystemExit("expected n>0 and m>0")

    act_name = "relu" if args.act_kind == 1 else "linear"
    module = f"neuron_core_single_back_bf16_n{args.n}_m{args.m}_{act_name}"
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
        [ROOT / "03_rtl/bf16_arith.sv", ROOT / "03_rtl/nc_neuralcomputer_bf16.sv", wrapper_sv],
        raw_v,
        ["BF16_SYNC_RESET"] if args.bf16_sync_reset else [],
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
        "FP_CORE_UTIL": 6,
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
        "SYNTH_DEFINES": ["BF16_SYNC_RESET"] if args.bf16_sync_reset else [],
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
                "fixed_theta": True,
                "wrapper_sv": str(wrapper_sv),
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "bf16_sync_reset": args.bf16_sync_reset,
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
