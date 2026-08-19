#!/usr/bin/env python3
"""Generate an OpenLane work directory for a clustered Q4.10 PC layer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SV2V = ROOT / "tools" / "sv2v-v0.0.13" / "sv2v-Linux" / "sv2v"
sys.path.insert(0, str(ROOT / "02_scripts"))

from tapeout.sv2v_yosys import rewrite  # noqa: E402


def write_pin_order(path: Path) -> None:
    groups = [
        ("#S", ["clk", "rst_n", "enable_i", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
        ("#W", ["sensory_valid_i", "sensory_addr_i.*", "sensory_q_i.*", "clamp_valid_i", "clamp_addr_i.*", "clamp_q_i.*"]),
        ("#E", ["back_valid_i", "back_addr_i.*", "back_q_i.*", "output_read_en_i", "output_addr_i.*", "output_q_o.*"]),
        ("#N", ["layer_busy_o", "layer_tick_o"]),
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", choices=["value", "policy"], default="value")
    parser.add_argument("--layer", type=int, choices=[1], default=1)
    parser.add_argument("--cluster-k", type=int, default=2)
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs/cartpole_online_ops/cartpole_online_ops.npz")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sv2v-bin", type=Path, default=DEFAULT_SV2V)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--die-area", default="0 0 3600 1800")
    parser.add_argument("--core-area", default="180 180 3420 1620")
    parser.add_argument("--pl-target-density", type=float, default=0.12)
    parser.add_argument("--grt-adjustment", type=float, default=0.20)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    parser.add_argument("--grt-max-diode-ins-iters", type=int, default=6)
    parser.add_argument("--heuristic-diodes", action="store_true")
    parser.add_argument("--diode-on-ports", default="in")
    parser.add_argument("--diode-padding", type=int, default=4)
    parser.add_argument("--enable-resizers", action="store_true")
    args = parser.parse_args()

    module = f"cartpole_{args.kernel}_l{args.layer}_clustered_k{args.cluster_k}_q4_10"
    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    wrapper_sv = src_dir / f"{module}.sv"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "02_scripts/tapeout/generate_pc_layer_clustered_q4_10.py"),
            "--artifact",
            str(args.artifact),
            "--kernel",
            args.kernel,
            "--layer",
            str(args.layer),
            "--cluster-k",
            str(args.cluster_k),
            "--module",
            module,
            "--out",
            str(wrapper_sv),
        ],
        check=True,
    )

    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    run_sv2v(
        args.sv2v_bin,
        module,
        [
            ROOT / "03_rtl/core/nc_neuralcomputer_q4_10.sv",
            ROOT / "03_rtl/core/pc_tile_q4_10.sv",
            wrapper_sv,
        ],
        raw_v,
    )
    lowered, rewrites = rewrite(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    pin_order = args.work_dir / "pin_order.cfg"
    write_pin_order(pin_order)
    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [str(lowered_v)],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_PIN_ORDER_CFG": str(pin_order),
        "FP_SIZING": "absolute",
        "DIE_AREA": args.die_area,
        "CORE_AREA": args.core_area,
        "FP_CORE_UTIL": 10,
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
        "GRT_REPAIR_ANTENNAS": True,
        "GRT_MAX_DIODE_INS_ITERS": args.grt_max_diode_ins_iters,
        "RUN_HEURISTIC_DIODE_INSERTION": args.heuristic_diodes,
        "DIODE_ON_PORTS": args.diode_on_ports,
        "DIODE_PADDING": args.diode_padding,
        "RUN_FILL_INSERTION": False,
        "ROUTING_CORES": 1,
    }
    (args.work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (args.work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "kernel": args.kernel,
                "layer": args.layer,
                "cluster_k": args.cluster_k,
                "numeric": "q4.10",
                "artifact": str(args.artifact),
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
