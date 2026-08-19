#!/usr/bin/env python3
"""Run route-smoke regression through the user-facing layer-chain generator."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10"


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def read_metrics(run_tag: str) -> dict[str, str]:
    path = ROOT / "runs" / run_tag / "reports" / "metrics.csv"
    with path.open() as f:
        return next(csv.DictReader(f))


def def_stats(run_tag: str) -> tuple[int, int]:
    path = ROOT / "runs" / run_tag / "tmp" / "routing" / "11-global.def"
    data = path.read_bytes()
    return len(data), data.count(b"\n")


def run_case(layers: int, width: int, mode: str) -> dict[str, str]:
    run_tag = f"pc_local_neighbor_l{layers}_w{width}_{mode}_pdnlight"
    env = dict(os.environ, RUN_TAG=run_tag)
    run(
        [
            str(SCRIPT_DIR / "generate_pc_layer_chain.py"),
            "--layers",
            str(layers),
            "--width",
            str(width),
            "--mode",
            mode,
            "--run-openlane",
            "--run-tag",
            run_tag,
        ],
        env=env,
    )
    metrics = read_metrics(run_tag)
    def_bytes, def_lines = def_stats(run_tag)
    metrics["run_tag"] = run_tag
    metrics["layers"] = str(layers)
    metrics["width"] = str(width)
    metrics["def_bytes"] = str(def_bytes)
    metrics["def_lines"] = str(def_lines)
    return metrics


def parse_case(text: str) -> tuple[int, int]:
    try:
        lhs, rhs = text.lower().split("x", 1)
        layers = int(lhs)
        width = int(rhs)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"case must look like LxW, for example 4x16: {text}"
        ) from exc
    if layers < 1:
        raise argparse.ArgumentTypeError("case layer count must be >= 1")
    if width < 8 or width % 8 != 0:
        raise argparse.ArgumentTypeError("case width must be a multiple of 8 and >= 8")
    return layers, width


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument(
        "--case",
        action="append",
        type=parse_case,
        help="Mixed layer/width case in LxW form, e.g. --case 4x8 --case 2x16.",
    )
    parser.add_argument("--mode", choices=["route"], default="route")
    args = parser.parse_args()

    cases = args.case or []
    if args.layers:
        cases.extend((layers, args.width) for layers in args.layers)
    if not cases:
        raise SystemExit("provide --layers ... [--width W] or one/more --case LxW")

    keys = [
        "run_tag",
        "layers",
        "width",
        "flow_status",
        "tritonRoute_violations",
        "pin_antenna_violations",
        "net_antenna_violations",
        "DIEAREA_mm^2",
        "wire_length",
        "vias",
        "def_bytes",
        "def_lines",
    ]
    results = [run_case(layers, width, args.mode) for layers, width in cases]
    print("\nsummary:")
    print(",".join(keys))
    for row in results:
        print(",".join(row.get(key, "") for key in keys))


if __name__ == "__main__":
    main()
