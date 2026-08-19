#!/usr/bin/env python3
"""Run route-smoke regression for generated frozen-pair chains."""

from __future__ import annotations

import argparse
import csv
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


def run_blocks(blocks: int, mode: str) -> dict[str, str]:
    run_tag = f"pc_local_neighbor_pair_chain{blocks}_{mode}_pdnlight"
    run(["python3", str(SCRIPT_DIR / "generate_pair_abstract_lef.py")])
    run(
        [
            str(SCRIPT_DIR / "generate_pair_chain.py"),
            "--blocks",
            str(blocks),
            "--mode",
            mode,
        ]
    )
    env = dict(**__import__("os").environ, RUN_TAG=run_tag)
    run([str(SCRIPT_DIR / "run_openlane.sh")], env=env)
    metrics = read_metrics(run_tag)
    def_bytes, def_lines = def_stats(run_tag)
    metrics["run_tag"] = run_tag
    metrics["def_bytes"] = str(def_bytes)
    metrics["def_lines"] = str(def_lines)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, nargs="+", required=True)
    parser.add_argument("--mode", choices=["route"], default="route")
    args = parser.parse_args()

    keys = [
        "run_tag",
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
    results = [run_blocks(blocks, args.mode) for blocks in args.blocks]
    print("\nsummary:")
    print(",".join(keys))
    for row in results:
        print(",".join(row.get(key, "") for key in keys))


if __name__ == "__main__":
    main()
