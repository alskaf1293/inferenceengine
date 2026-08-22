#!/usr/bin/env python3
"""Generate an OpenLane work directory for local-neighbor Q4.10 PC RTL."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SV2V = ROOT / "tools" / "sv2v-v0.0.13" / "sv2v-Linux" / "sv2v"
sys.path.insert(0, str(ROOT / "02_scripts"))

from sv2v_yosys import rewrite  # noqa: E402


def parse_widths(value: str) -> list[int]:
    widths = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(widths) < 2:
        raise argparse.ArgumentTypeError("expected at least two layer widths")
    if any(width <= 0 for width in widths):
        raise argparse.ArgumentTypeError("layer widths must be positive")
    return widths


def module_name(widths: list[int], degree: int, networks: int, rtl_style: str, learn_mode: str) -> str:
    shape = "x".join(str(width) for width in widths)
    if rtl_style == "sequential":
        suffix = "seq_q4_10"
    elif rtl_style == "structural":
        suffix = "struct_q4_10"
    else:
        suffix = "q4_10"
    if learn_mode != "full":
        suffix = f"{learn_mode.replace('-', '_')}_{suffix}"
    return f"local_neighbor_{shape}_degree{degree}_n{networks}_{suffix}"


def write_pin_order(path: Path, *, networks: int, layers: int, max_width: int) -> None:
    groups = [
        (
            "#S",
            [
                "clk",
                "rst_n",
                "state_reset_i",
                "tick_i",
                "learn_enable_i",
                "alpha_q_i.*",
                "gamma_q_i.*",
            ],
        ),
        (
            "#W",
            [
                "load_x_i",
                "load_network_i.*",
                "load_layer_i.*",
                "load_index_i.*",
                "load_value_q_i.*",
            ],
        ),
        (
            "#E",
            [
                "tick_o",
                "final_x_flat_q_o.*",
                "active_edges_per_network_o.*",
                "logical_neurons_total_o.*",
            ],
        ),
    ]
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=2.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def estimate_floorplan(logical_neurons: int, active_edges: int) -> tuple[str, str, float]:
    # Route-first and intentionally roomy. The current generated RTL keeps
    # independent arithmetic visible, so do not start with an aggressive die.
    if logical_neurons <= 32 and active_edges <= 128:
        return "0 0 10000 8000", "150 150 9850 7850", 0.08
    return "0 0 16000 12000", "200 200 15800 11800", 0.06


def run_sv2v(sv2v: Path, top: str, include_dir: Path, src: Path, out: Path) -> None:
    cmd = [
        str(sv2v),
        f"-I{include_dir}",
        f"--top={top}",
        str(src),
    ]
    with out.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--widths", type=parse_widths)
    parser.add_argument("--degree", type=int)
    parser.add_argument("--networks", type=int, default=1)
    parser.add_argument("--topology-json", type=Path)
    parser.add_argument("--module")
    parser.add_argument("--act-kind", type=int, default=1)
    parser.add_argument("--rtl-style", choices=["generic", "structural", "sequential"], default="generic")
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument("--sv2v-bin", type=Path, default=DEFAULT_SV2V)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float)
    parser.add_argument("--drt-opt-iters", type=int, default=8)
    parser.add_argument("--routing-cores", type=int, default=4)
    parser.add_argument("--run-magic", action="store_true")
    parser.add_argument("--run-magic-drc", action="store_true")
    parser.add_argument("--run-lvs", action="store_true")
    args = parser.parse_args()

    if args.topology_json is None and (args.widths is None or args.degree is None):
        raise SystemExit("provide either --topology-json or --widths/--degree")
    if args.topology_json is None and args.degree is not None and args.degree <= 0:
        raise SystemExit("--degree must be positive")
    if args.networks <= 0:
        raise SystemExit("--networks must be positive")

    work = args.work_dir
    src_dir = work / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    if args.topology_json is not None:
        source_manifest = json.loads(args.topology_json.read_text(encoding="ascii"))
        widths = [int(v) for v in source_manifest["widths"]]  # type: ignore[index]
        degree = int(source_manifest["degree"])
        networks = int(source_manifest["networks"])
        module = args.module or args.topology_json.stem.replace("_topology", "")
        topology_json = work / f"{module}_topology.json"
        topology_json.write_text(json.dumps(source_manifest, indent=2) + "\n", encoding="ascii")
    else:
        assert args.widths is not None
        assert args.degree is not None
        widths = args.widths
        degree = args.degree
        networks = args.networks
        module = args.module or module_name(widths, degree, networks, args.rtl_style, args.learn_mode)
        topology_json = work / f"{module}_topology.json"
        topology_md = work / f"{module}_topology.md"
        gen_topology = ROOT / "02_scripts/local_neighbor_rtl.py"
        subprocess.run(
            [
                str(gen_topology),
                "topology",
                "--widths",
                ",".join(str(width) for width in widths),
                "--degree",
                str(degree),
                "--networks",
                str(networks),
                "--out-json",
                str(topology_json),
                "--out-md",
                str(topology_md),
            ],
            check=True,
        )

    gen_rtl = ROOT / "02_scripts/local_neighbor_rtl.py"
    subprocess.run(
        [
            str(gen_rtl),
            args.rtl_style,
            "--topology-json",
            str(topology_json),
            "--module",
            module,
            "--out-dir",
            str(src_dir),
        ]
        + (["--learn-mode", args.learn_mode] if args.rtl_style in ("structural", "sequential") else []),
        check=True,
    )

    rtl_sv = src_dir / f"{module}.sv"
    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    run_sv2v(args.sv2v_bin, module, src_dir, rtl_sv, raw_v)
    lowered, rewrites = rewrite(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    manifest = json.loads(topology_json.read_text(encoding="ascii"))
    logical_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    die_area, core_area, density = estimate_floorplan(logical_neurons, active_edges)
    pin_order = work / "pin_order.cfg"
    write_pin_order(pin_order, networks=networks, layers=len(widths), max_width=max(widths))

    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [str(lowered_v)],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_PIN_ORDER_CFG": str(pin_order),
        "FP_IO_HLAYER": "met5",
        "FP_IO_VLAYER": "met4",
        "FP_SIZING": "absolute",
        "DIE_AREA": args.die_area or die_area,
        "CORE_AREA": args.core_area or core_area,
        "FP_CORE_UTIL": 8,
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
        "DRT_MAX_LAYER": "met5",
        "DRT_OPT_ITERS": args.drt_opt_iters,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_ADJUSTMENT": 0.30,
        "GRT_REPAIR_ANTENNAS": False,
        "RUN_HEURISTIC_DIODE_INSERTION": False,
        "DIODE_ON_PORTS": "none",
        "RUN_FILL_INSERTION": False,
        "ROUTING_CORES": args.routing_cores,
        "RUN_MAGIC": bool(args.run_magic),
        "RUN_MAGIC_DRC": bool(args.run_magic_drc),
        "RUN_LVS": bool(args.run_lvs),
        "RUN_SPEF_EXTRACTION": False,
    }
    (work / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (work / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "widths": widths,
                "degree": degree,
                "networks": networks,
                "source_topology_json": str(args.topology_json) if args.topology_json is not None else None,
                "act_kind": args.act_kind,
                "rtl_style": args.rtl_style,
                "learn_mode": args.learn_mode,
                "logical_neurons_total": logical_neurons,
                "active_edges_per_network": active_edges,
                "topology_json": str(topology_json),
                "rtl_sv": str(rtl_sv),
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )
    print(work)
    print(f"Prepared {module}: {logical_neurons} logical neurons, {active_edges} active edges/network")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
