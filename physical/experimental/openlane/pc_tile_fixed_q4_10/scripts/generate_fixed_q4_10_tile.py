#!/usr/bin/env python3
"""Generate an OpenLane work directory for the fixed-shape Q4.10 PC tile."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_SV2V = ROOT / "tools" / "sv2v-v0.0.13" / "sv2v-Linux" / "sv2v"
sys.path.insert(0, str(ROOT / "02_scripts"))

from tapeout.sv2v_yosys import rewrite  # noqa: E402


def write_pin_order(path: Path, *, minimal_io: bool = False) -> None:
    if minimal_io:
        groups = [
            ("#S", ["clk", "rst_n", "enable_i", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
            ("#W", ["sensory_valid_i", "sensory_addr_i.*", "sensory_q_i.*", "clamp_valid_i", "clamp_addr_i.*", "clamp_q_i.*"]),
            ("#E", ["back_valid_i", "back_addr_i.*", "back_q_i.*", "action_q_o.*"]),
        ]
    else:
        groups = [
            ("#S", ["clk", "rst_n", "enable_i", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
            ("#W", ["sensory_valid_i", "sensory_addr_i.*", "sensory_q_i.*", "clamp_valid_i", "clamp_addr_i.*", "clamp_q_i.*"]),
            ("#E", ["back_valid_i", "back_addr_i.*", "back_q_i.*", "action_q_o.*", "action_valid_o"]),
            ("#N", ["tile_busy_o", "tile_tick_o", "active_neuron_o.*", "debug_.*"]),
        ]
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def run_sv2v(sv2v: Path, top: str, srcs: list[Path], out: Path) -> None:
    cmd = [str(sv2v), f"--top={top}"]
    cmd.extend(str(src) for src in srcs)
    with out.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def emit_minimal_top(module: str, full_module: str) -> str:
    return f"""`timescale 1ns/1ps
`default_nettype none

module {module} (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     enable_i,
    input  logic                     state_reset_i,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     sensory_valid_i,
    input  logic [1:0]               sensory_addr_i,
    input  logic signed [13:0]       sensory_q_i,
    input  logic                     back_valid_i,
    input  logic [0:0]               back_addr_i,
    input  logic signed [13:0]       back_q_i,
    input  logic                     clamp_valid_i,
    input  logic [2:0]               clamp_addr_i,
    input  logic signed [13:0]       clamp_q_i,
    output logic signed [13:0]       action_q_o
);
  logic tile_busy_unused;
  logic tile_tick_unused;
  logic [2:0] active_neuron_unused;
  logic action_valid_unused;
  logic signed [13:0] debug_x_unused;
  logic signed [13:0] debug_back_unused;
  logic signed [13:0] debug_backvec_unused;

  {full_module} u_fixed (
    .clk(clk),
    .rst_n(rst_n),
    .enable_i(enable_i),
    .state_reset_i(state_reset_i),
    .alpha_q(alpha_q),
    .gamma_q(gamma_q),
    .sensory_valid_i(sensory_valid_i),
    .sensory_addr_i(sensory_addr_i),
    .sensory_q_i(sensory_q_i),
    .back_valid_i(back_valid_i),
    .back_addr_i(back_addr_i),
    .back_q_i(back_q_i),
    .clamp_valid_i(clamp_valid_i),
    .clamp_addr_i(clamp_addr_i),
    .clamp_q_i(clamp_q_i),
    .tile_busy_o(tile_busy_unused),
    .tile_tick_o(tile_tick_unused),
    .active_neuron_o(active_neuron_unused),
    .action_q_o(action_q_o),
    .action_valid_o(action_valid_unused),
    .debug_read_en_i(1'b0),
    .debug_x_addr_i(2'd0),
    .debug_back_addr_i(1'd0),
    .debug_backvec_addr_i(2'd0),
    .debug_x_q_o(debug_x_unused),
    .debug_back_q_o(debug_back_unused),
    .debug_backvec_q_o(debug_backvec_unused)
  );
endmodule

`default_nettype wire
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs/cartpole_online_ops/cartpole_online_ops.npz")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sv2v-bin", type=Path, default=DEFAULT_SV2V)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--die-area", default="0 0 2400 1300")
    parser.add_argument("--core-area", default="90 90 2310 1210")
    parser.add_argument("--pl-target-density", type=float, default=0.18)
    parser.add_argument("--grt-adjustment", type=float, default=0.25)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    parser.add_argument("--grt-repair-antennas", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grt-max-diode-ins-iters", type=int, default=6)
    parser.add_argument("--heuristic-diodes", action="store_true")
    parser.add_argument("--diode-on-ports", default="none")
    parser.add_argument("--diode-padding", type=int, default=None)
    parser.add_argument("--enable-resizers", action="store_true")
    parser.add_argument("--minimal-io", action="store_true")
    args = parser.parse_args()

    module = "cartpole_value_l1_fixed_tile_q4_10"
    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    wrapper_sv = src_dir / f"{module}.sv"
    full_module = f"{module}_full" if args.minimal_io else module
    full_sv = src_dir / f"{full_module}.sv"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "02_scripts/tapeout/generate_pc_tile_fixed_q4_10.py"),
            "--artifact",
            str(args.artifact),
            "--module",
            full_module,
            "--out",
            str(full_sv),
        ],
        check=True,
    )
    if args.minimal_io:
        wrapper_sv.write_text(emit_minimal_top(module, full_module), encoding="ascii")
        design_srcs = [ROOT / "03_rtl/nc_neuralcomputer_q4_10.sv", full_sv, wrapper_sv]
    else:
        wrapper_sv = full_sv
        design_srcs = [ROOT / "03_rtl/nc_neuralcomputer_q4_10.sv", wrapper_sv]

    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    run_sv2v(
        args.sv2v_bin,
        module,
        design_srcs,
        raw_v,
    )
    lowered, rewrites = rewrite(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    pin_order = args.work_dir / "pin_order.cfg"
    write_pin_order(pin_order, minimal_io=args.minimal_io)

    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [str(lowered_v)],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_PIN_ORDER_CFG": str(pin_order),
        "FP_SIZING": "absolute",
        "DIE_AREA": args.die_area,
        "CORE_AREA": args.core_area,
        "FP_CORE_UTIL": 12,
        "PL_TARGET_DENSITY": args.pl_target_density,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "SYNTH_SHARE_RESOURCES": False,
        "SYNTH_STRATEGY": "AREA 3",
        "RUN_KLAYOUT_XOR": False,
        "RUN_IRDROP_REPORT": False,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": args.enable_resizers,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS": args.enable_resizers,
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": args.enable_resizers,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": args.enable_resizers,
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
        "GRT_REPAIR_ANTENNAS": args.grt_repair_antennas,
        "GRT_MAX_DIODE_INS_ITERS": args.grt_max_diode_ins_iters,
        "RUN_HEURISTIC_DIODE_INSERTION": args.heuristic_diodes,
        "DIODE_ON_PORTS": args.diode_on_ports,
        "RUN_FILL_INSERTION": False,
        "ROUTING_CORES": 1,
    }
    if args.diode_padding is not None:
        config["DIODE_PADDING"] = args.diode_padding

    (args.work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (args.work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "kernel": "value",
                "layer": 1,
                "k": 8,
                "n": 4,
                "m": 2,
                "numeric": "q4.10",
                "artifact": str(args.artifact),
                "wrapper_sv": str(wrapper_sv),
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
                "implementation": "fixed_shape_scalar_fsm",
                "minimal_io": args.minimal_io,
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
