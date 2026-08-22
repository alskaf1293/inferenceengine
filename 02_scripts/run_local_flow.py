#!/usr/bin/env python3
"""Run the main local-neighbor artifact-to-RTL verification flow."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz"


def sv_ident(value: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_$]", "_", value)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a local-neighbor manifest from a Python artifact, generate RTL, "
            "generate equivalence testbenches, and run Verilator."
        )
    )
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--kernel", default="policy")
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--networks", type=int, default=1)
    parser.add_argument("--module", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--skip-learn", action="store_true")
    parser.add_argument("--skip-verilator", action="store_true")
    args = parser.parse_args()

    artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")

    module = sv_ident(args.module or f"cartpole_{args.kernel}_local_q4_10")
    out_dir = args.out_dir if args.out_dir is not None else Path("runs") / f"{module}_flow"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    rtl_dir = out_dir / "generated"
    tb_dir = out_dir / "tb"
    topology_json = out_dir / f"{module}_topology.json"
    topology_md = out_dir / f"{module}_topology.md"
    rtl_sv = rtl_dir / f"{module}.sv"

    run(
        [
            sys.executable,
            "02_scripts/local_neighbor_rtl.py",
            "topology",
            "--artifact",
            str(artifact),
            "--kernel",
            args.kernel,
            "--degree",
            str(args.degree),
            "--networks",
            str(args.networks),
            "--out-json",
            str(topology_json),
            "--out-md",
            str(topology_md),
        ]
    )
    run(
        [
            sys.executable,
            "02_scripts/local_neighbor_rtl.py",
            "generic",
            "--topology-json",
            str(topology_json),
            "--module",
            module,
            "--out-dir",
            str(rtl_dir),
        ]
    )

    tests = [(f"tb_{module}_equiv", False)]
    if not args.skip_learn:
        tests.append((f"tb_{module}_learn_equiv", True))

    for tb_module, learn in tests:
        tb_sv = tb_dir / f"{tb_module}.sv"
        cmd = [
            sys.executable,
            "02_scripts/local_neighbor_verify.py",
            "equiv-tb",
            "--topology-json",
            str(topology_json),
            "--module",
            module,
            "--out-sv",
            str(tb_sv),
            "--ticks",
            str(args.ticks),
        ]
        if learn:
            cmd.append("--learn")
        run(cmd)

        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
            run(
                [
                    "./02_scripts/run_test.sh",
                    rel(tb_sv),
                    tb_module,
                    "-I" + rel(rtl_dir),
                    rel(rtl_sv),
                ],
                env=env,
            )

    print()
    print("Main local flow complete.")
    print(f"Topology: {topology_json}")
    print(f"RTL:      {rtl_sv}")
    print(f"Tests:    {tb_dir}")
    print()
    print("OpenLane command:")
    print(
        "TOPOLOGY_JSON="
        + str(topology_json)
        + " 02_scripts/physical/openlane/pc_local_neighbor_q4_10/run_openlane.sh"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
