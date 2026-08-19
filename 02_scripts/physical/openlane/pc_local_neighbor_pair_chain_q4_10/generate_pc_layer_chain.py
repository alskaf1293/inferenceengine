#!/usr/bin/env python3
"""User-facing generator for the local-neighbor PC layer-chain shell.

This wraps the lower-level frozen-pair generator.  The public knob is the
number of repeated K8 local-neighbor layer stages; the implementation still
uses the current frozen pair-block primitive underneath.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10"


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def read_metrics(run_tag: str) -> dict[str, str] | None:
    metrics_path = ROOT / "runs" / run_tag / "reports" / "metrics.csv"
    if not metrics_path.exists():
        return None
    with metrics_path.open() as f:
        return next(csv.DictReader(f))


def route_def_stats(run_tag: str) -> tuple[int, int] | None:
    route_def = ROOT / "runs" / run_tag / "tmp" / "routing" / "11-global.def"
    if not route_def.exists():
        return None
    data = route_def.read_bytes()
    return len(data), data.count(b"\n")


def bundle_dir(layers: int, width: int) -> Path:
    return ROOT / "generated" / f"local_neighbor_l{layers}_w{width}"


def default_run_tag(layers: int, width: int, mode: str) -> str:
    suffix = "_pdnlight" if mode == "route" else ""
    return f"pc_local_neighbor_l{layers}_w{width}_{mode}{suffix}"


def write_bundle(
    layers: int,
    width: int,
    mode: str,
    design_name: str,
    run_tag: str | None = None,
    metrics: dict[str, str] | None = None,
) -> Path:
    out = bundle_dir(layers, width)
    src_out = out / "src"
    src_out.mkdir(parents=True, exist_ok=True)

    shutil.copy2(ROOT / "config.json", out / "config.json")
    shutil.copy2(ROOT / "pin_order.cfg", out / "pin_order.cfg")
    shutil.copy2(ROOT / "macro_placement.cfg", out / "macro_placement.cfg")
    shutil.copy2(ROOT / "src" / f"{design_name}.v", src_out / "top.v")
    shutil.copy2(ROOT / "src" / f"{design_name}.v", src_out / f"{design_name}.v")

    summary = {
        "layers": layers,
        "width": width,
        "k8_width_groups": width // 8,
        "internal_frozen_pair_stages": layers * (width // 8),
        "mode": mode,
        "top_module": design_name,
        "run_tag": run_tag,
        "metrics": metrics or {},
        "source_files": {
            "top": "src/top.v",
            "named_top": f"src/{design_name}.v",
            "config": "config.json",
            "pin_order": "pin_order.cfg",
            "macro_placement": "macro_placement.cfg",
        },
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the repeated local-neighbor PC layer-chain physical shell. "
            "This is the user-facing wrapper around the frozen pair-block flow."
        )
    )
    parser.add_argument(
        "--layers",
        type=int,
        required=True,
        help=(
            "Number of repeated local-neighbor K8 layer stages to emit. "
            "Internally this maps 1:1 onto the current frozen pair-block primitive."
        ),
    )
    parser.add_argument(
        "--width",
        type=int,
        default=8,
        help=(
            "Logical layer width. Must be a multiple of 8 in this K8-primitive "
            "route-smoke generator."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["route", "lvs-iso", "fullsignoff"],
        default="route",
        help="Generation mode. route is the proven PDN-light route-smoke path.",
    )
    parser.add_argument(
        "--run-openlane",
        action="store_true",
        help="After generation, launch the OpenLane run for the generated shell.",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="OpenLane RUN_TAG to use with --run-openlane.",
    )
    args = parser.parse_args()

    if args.layers < 1:
        raise SystemExit("--layers must be >= 1")
    if args.width < 8 or args.width % 8 != 0:
        raise SystemExit("--width must be a multiple of 8 and >= 8")

    width_groups = args.width // 8
    design_name = f"pc_local_neighbor_l{args.layers}_w{args.width}_smoke"

    run(["python3", str(SCRIPT_DIR / "generate_pair_abstract_lef.py")])
    run(
        [
            str(SCRIPT_DIR / "generate_pair_chain.py"),
            "--rows",
            str(args.layers),
            "--cols",
            str(width_groups),
            "--design-name",
            design_name,
            "--mode",
            args.mode,
        ]
    )

    print()
    print("generated PC local-neighbor layer chain")
    print(f"  requested layer stages: {args.layers}")
    print(f"  requested logical width: {args.width}")
    print(f"  K8 width groups per layer: {width_groups}")
    print(f"  internal frozen pair stages: {args.layers * width_groups}")
    print(f"  mode: {args.mode}")
    print(f"  top module: {design_name}")
    print(f"  config: {ROOT / 'config.json'}")
    print(f"  source: {ROOT / 'src' / (design_name + '.v')}")
    print(f"  macro placement: {ROOT / 'macro_placement.cfg'}")
    print(f"  pin order: {ROOT / 'pin_order.cfg'}")
    existing_run_tag = default_run_tag(args.layers, args.width, args.mode)
    existing_metrics = read_metrics(existing_run_tag)
    if existing_metrics is not None:
        existing_metrics = dict(existing_metrics)
        stats = route_def_stats(existing_run_tag)
        if stats is not None:
            existing_metrics["route_def_bytes"] = str(stats[0])
            existing_metrics["route_def_lines"] = str(stats[1])
        out = write_bundle(
            args.layers,
            args.width,
            args.mode,
            design_name,
            existing_run_tag,
            existing_metrics,
        )
    else:
        out = write_bundle(args.layers, args.width, args.mode, design_name)
    print(f"  bundle: {out}")

    if not args.run_openlane:
        return

    run_tag = args.run_tag or default_run_tag(args.layers, args.width, args.mode)
    env = dict(os.environ, RUN_TAG=run_tag)
    run([str(SCRIPT_DIR / "run_openlane.sh")], env=env)

    metrics = read_metrics(run_tag)
    if metrics is None:
        print(f"no metrics found for run tag {run_tag}")
        return

    print()
    print("OpenLane result")
    print(f"  run tag: {run_tag}")
    print(f"  flow status: {metrics.get('flow_status', '')}")
    print(f"  DRT violations: {metrics.get('tritonRoute_violations', '')}")
    print(
        "  antenna: "
        f"{metrics.get('pin_antenna_violations', '')} pin / "
        f"{metrics.get('net_antenna_violations', '')} net"
    )
    print(f"  die area: {metrics.get('DIEAREA_mm^2', '')} mm^2")
    print(f"  wire length: {metrics.get('wire_length', '')}")
    print(f"  vias: {metrics.get('vias', '')}")
    stats = route_def_stats(run_tag)
    if stats is not None:
        print(f"  route DEF: {stats[0]} bytes / {stats[1]} lines")
        metrics = dict(metrics)
        metrics["route_def_bytes"] = str(stats[0])
        metrics["route_def_lines"] = str(stats[1])
    out = write_bundle(args.layers, args.width, args.mode, design_name, run_tag, metrics)
    print(f"  updated bundle: {out}")


if __name__ == "__main__":
    main()
