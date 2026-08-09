#!/usr/bin/env python3
"""Run parent-level signal-contract LVS for the K8 layer-chain parent.

This check is for the modular parent shell when child macro supply pins are
intentionally blackboxed out of the parent contract.  It strips only the
top-level parent supply ports from copied SPICE/Verilog netlists, then runs
netgen on the copies.  Macro internals and all packet/control connectivity are
left intact.
"""

import argparse
import re
import subprocess
from pathlib import Path
from typing import List, Set


DEFAULT_SETUP = Path("/home/gregoryv/.ciel/sky130A/libs.tech/netgen/sky130A_setup.tcl")


def wrap_spice_subckt(name: str, pins: List[str]) -> List[str]:
    lines = []  # type: List[str]
    current = f".subckt {name}"
    for pin in pins:
        addition = f" {pin}"
        if len(current) + len(addition) > 100:
            lines.append(current)
            current = f"+ {pin}"
        else:
            current += addition
    lines.append(current)
    return lines


def strip_spice_top_ports(text: str, design: str, supply_ports: Set[str]) -> str:
    lines = text.splitlines()
    out = []  # type: List[str]
    idx = 0
    changed = False
    while idx < len(lines):
        line = lines[idx]
        if re.match(rf"\.subckt\s+{re.escape(design)}(\s|$)", line, re.I):
            block = [line]
            idx += 1
            while idx < len(lines) and lines[idx].lstrip().startswith("+"):
                block.append(lines[idx])
                idx += 1
            tokens = []  # type: List[str]
            for block_idx, block_line in enumerate(block):
                parts = block_line.split()
                if block_idx == 0:
                    tokens.extend(parts[2:])
                else:
                    tokens.extend(parts[1:])
            pins = [token for token in tokens if token not in supply_ports]
            out.extend(wrap_spice_subckt(design, pins))
            changed = True
            continue
        out.append(line)
        idx += 1
    if not changed:
        raise SystemExit(f"did not find top .subckt {design} in SPICE")
    return "\n".join(out) + "\n"


def strip_verilog_top_ports(text: str, design: str, supply_ports: Set[str]) -> str:
    pattern = re.compile(rf"module\s+{re.escape(design)}\s*\((.*?)\);", re.S)
    match = pattern.search(text)
    if not match:
        raise SystemExit(f"did not find module header for {design} in Verilog")
    ports = [
        token.strip().strip(",")
        for token in re.split(r",|\n", match.group(1))
        if token.strip().strip(",")
    ]
    ports = [port for port in ports if port not in supply_ports]
    header = "module {} ({});\n".format(design, ",\n    ".join(ports))
    text = text[: match.start()] + header + text[match.end() :]
    for supply in sorted(supply_ports, key=len, reverse=True):
        text = re.sub(rf"^\s*input\s+{re.escape(supply)}\s*;\s*$\n?", "", text, flags=re.M)
        text = re.sub(rf"^\s*wire\s+{re.escape(supply)}\s*;\s*$\n?", "", text, flags=re.M)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--design", required=True)
    parser.add_argument("--setup", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--supply-port", action="append", default=["VPWR", "VGND"])
    parser.add_argument("--netgen", default="netgen")
    args = parser.parse_args()

    spice = args.run_dir / "results" / "signoff" / f"{args.design}.spice"
    verilog = args.run_dir / "results" / "routing" / f"{args.design}.pnl.v"
    for path in (spice, verilog, args.setup):
        if not path.is_file():
            raise SystemExit(f"missing required file: {path}")

    out_dir = args.run_dir / "parent_signal_lvs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stripped_spice = out_dir / f"{args.design}.parent_signal.spice"
    stripped_verilog = out_dir / f"{args.design}.parent_signal.pnl.v"
    lvs_tcl = out_dir / "parent_signal_lvs.tcl"
    log = out_dir / f"{args.design}.parent_signal.lvs.log"

    supplies = set(args.supply_port)
    stripped_spice.write_text(
        strip_spice_top_ports(spice.read_text(encoding="utf-8", errors="ignore"), args.design, supplies),
        encoding="ascii",
    )
    stripped_verilog.write_text(
        strip_verilog_top_ports(verilog.read_text(encoding="utf-8", errors="ignore"), args.design, supplies),
        encoding="ascii",
    )
    lvs_tcl.write_text(
        "lvs {{{} {}}} {{{} {}}} {} {} -json\n".format(
            stripped_spice,
            args.design,
            stripped_verilog,
            args.design,
            args.setup,
            log,
        ),
        encoding="ascii",
    )

    result = subprocess.run(
        [args.netgen, "-batch", "source", str(lvs_tcl)],
        check=False,
        universal_newlines=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (out_dir / "netgen.stdout.log").write_text(result.stdout, encoding="utf-8", errors="ignore")
    print(result.stdout)
    if not re.search(r"Final result:\s*Circuits match uniquely\.", result.stdout):
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    main()
