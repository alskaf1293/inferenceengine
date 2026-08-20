#!/usr/bin/env python3
"""Local-neighbor RTL generation entry point."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


COMMANDS = {
    "topology": "topology.py",
    "generic": "generic_rtl.py",
    "structural": "structural_rtl.py",
    "sequential": "sequential_rtl.py",
}


def usage() -> str:
    names = ", ".join(COMMANDS)
    return f"usage: {Path(sys.argv[0]).name} {{{names}}} [args...]"


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print(usage())
        print()
        print("Commands:")
        print("  topology    Generate the local-neighbor topology manifest.")
        print("  generic     Generate generic local-neighbor RTL.")
        print("  structural  Generate structural local-neighbor RTL.")
        print("  sequential  Generate sequential local-neighbor RTL.")
        return 0

    command = sys.argv[1]
    script = COMMANDS.get(command)
    if script is None:
        raise SystemExit(f"unknown command: {command}\n{usage()}")

    target = Path(__file__).resolve().parent / "_local_neighbor_impl" / script
    sys.argv = [str(target), *sys.argv[2:]]
    runpy.run_path(str(target), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
