#!/usr/bin/env python3
"""Generate an OpenLane work directory for a baked Q4.10 PC tile."""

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


def layer_shapes(kernel: str, hidden: int) -> list[tuple[int, int, int]]:
    if kernel in {"value", "policy"}:
        return [(2, hidden, 1), (hidden, 4, 2)]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [(4, hidden, 1), (hidden, top_dim, 4)]
    raise ValueError(f"unsupported kernel: {kernel}")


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


def estimate_floorplan(k: int, n: int, m: int) -> tuple[str, str, float]:
    if (k, n, m) == (2, 8, 1):
        return "0 0 1800 900", "80 80 1720 820", 0.28
    if (k, n, m) == (8, 4, 2):
        return "0 0 3600 1600", "100 100 3500 1500", 0.24
    scale = max(1.0, k * (n + m) / 18.0)
    width = int(math.ceil(1800 * math.sqrt(scale) / 100.0) * 100)
    height = int(math.ceil(900 * math.sqrt(scale) / 100.0) * 100)
    return f"0 0 {width} {height}", f"100 100 {width - 100} {height - 100}", 0.22


def run_sv2v(sv2v: Path, top: str, srcs: list[Path], out: Path) -> None:
    cmd = [str(sv2v), f"--top={top}"]
    cmd.extend(str(src) for src in srcs)
    with out.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", choices=["value", "policy", "transition", "encoder", "decoder"], default="value")
    parser.add_argument("--layer", type=int, choices=[0, 1], default=0)
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs/cartpole_online_ops/cartpole_online_ops.npz")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sv2v-bin", type=Path, default=DEFAULT_SV2V)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float)
    parser.add_argument("--grt-adjustment", type=float, default=0.30)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    parser.add_argument("--grt-repair-antennas", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grt-max-diode-ins-iters", type=int, default=3)
    parser.add_argument("--heuristic-diodes", action="store_true")
    parser.add_argument("--diode-on-ports", default="none")
    parser.add_argument("--diode-padding", type=int, default=None)
    parser.add_argument("--enable-resizers", action="store_true")
    parser.add_argument("--minimal-io", action="store_true")
    parser.add_argument("--core-variant", choices=["original", "lite"], default="original")
    args = parser.parse_args()

    import numpy as np

    data = np.load(args.artifact, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    hidden = int(meta["hidden"])
    k, n, m = layer_shapes(args.kernel, hidden)[args.layer]
    module = f"cartpole_{args.kernel}_l{args.layer}_tile_q4_10"
    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    wrapper_sv = src_dir / f"{module}.sv"

    gen_cmd = [
        sys.executable,
        str(ROOT / "02_scripts/tapeout/generate_pc_tile_q4_10.py"),
        "--artifact",
        str(args.artifact),
        "--kernel",
        args.kernel,
        "--layer",
        str(args.layer),
        "--module",
        module,
        "--out",
        str(wrapper_sv),
    ]
    if args.minimal_io:
        gen_cmd.append("--minimal-io")
    gen_cmd.extend(["--core-variant", args.core_variant])
    subprocess.run(gen_cmd, check=True)

    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    run_sv2v(
        args.sv2v_bin,
        module,
        [
            ROOT / "03_rtl/core/nc_neuralcomputer_q4_10.sv",
            ROOT / "03_rtl/core/nc_neuralcomputer_q4_10_lite.sv",
            ROOT / "03_rtl/core/pc_tile_q4_10.sv",
            wrapper_sv,
        ],
        raw_v,
    )
    lowered, rewrites = rewrite(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    pin_order = args.work_dir / "pin_order.cfg"
    write_pin_order(pin_order, minimal_io=args.minimal_io)
    die_area, core_area, density = estimate_floorplan(k, n, m)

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
                "kernel": args.kernel,
                "layer": args.layer,
                "k": k,
                "n": n,
                "m": m,
                "numeric": "q4.10",
                "artifact": str(args.artifact),
                "wrapper_sv": str(wrapper_sv),
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
                "minimal_io": args.minimal_io,
                "core_variant": args.core_variant,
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
