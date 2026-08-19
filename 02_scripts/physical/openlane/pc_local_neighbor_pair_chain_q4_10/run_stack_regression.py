#!/usr/bin/env python3
"""Regression wrapper for the local-neighbor layer -> network -> IE flow."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10"
HARDENER = SCRIPT_DIR / "harden_pc_stack.py"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def artifact_dir(target: str, networks: int, layers: int, width: int, mode: str) -> Path:
    if target == "layer":
        return REPO / "artifacts" / "layers" / f"local_neighbor_w{width}_{mode}"
    if target == "network":
        return REPO / "artifacts" / "networks" / f"local_neighbor_l{layers}_w{width}_{mode}"
    if target == "inference-engine":
        return (
            REPO
            / "artifacts"
            / "inference_engines"
            / f"local_neighbor_n{networks}_l{layers}_w{width}_{mode}"
        )
    raise ValueError(target)


def load_manifest(path: Path) -> dict:
    manifest = path / "artifact_manifest.json"
    if not manifest.exists():
        raise SystemExit(f"missing manifest: {manifest}")
    return json.loads(manifest.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks", type=int, default=5)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--mode", choices=["route"], default="route")
    parser.add_argument(
        "--run-openlane",
        action="store_true",
        help="Run OpenLane stages. Default only regenerates/packages existing artifacts.",
    )
    parser.add_argument(
        "--stream-gds",
        action="store_true",
        help="Stream IE hierarchical GDS after IE routing.",
    )
    parser.add_argument(
        "--source-run-tag",
        help="Existing IE run tag to use when packaging known routed IE results.",
    )
    args = parser.parse_args()

    cmd = [
        str(HARDENER),
        "--target",
        "stack",
        "--networks",
        str(args.networks),
        "--layers",
        str(args.layers),
        "--width",
        str(args.width),
        "--mode",
        args.mode,
    ]
    if not args.run_openlane:
        cmd.append("--skip-openlane")
    if args.stream_gds:
        cmd.append("--stream-gds")
    if args.source_run_tag:
        cmd.extend(["--source-run-tag", args.source_run_tag])
    run(cmd)

    targets = ["layer", "network", "inference-engine"]
    print()
    print("stack regression manifests")
    for target in targets:
        path = artifact_dir(target, args.networks, args.layers, args.width, args.mode)
        data = load_manifest(path)
        status = data.get("status", {})
        print(f"  {target}: {path.relative_to(REPO)}")
        print(f"    route_smoke_clean: {status.get('route_smoke_clean')}")
        print(f"    drt: {status.get('drt_violations')}")
        print(
            "    antenna: "
            f"{status.get('pin_antenna_violations')} pin / "
            f"{status.get('net_antenna_violations')} net"
        )


if __name__ == "__main__":
    main()
