#!/usr/bin/env python3
"""One entry point for CartPole fixed-point artifact checks."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


COMMANDS = {
    "replay": "cartpole_artifact_replay.py",
    "sweep": "cartpole_fixed_point_sweep.py",
    "audit": "cartpole_fixed_point_dynamics_audit.py",
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("usage: cartpole_fixed_point_check.py {replay,sweep,audit} [args...]")
        return 0
    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"unknown command: {command}", file=sys.stderr)
        print("usage: cartpole_fixed_point_check.py {replay,sweep,audit} [args...]", file=sys.stderr)
        return 2

    script = Path(__file__).resolve().parent / COMMANDS[command]
    old_argv = sys.argv
    try:
        sys.argv = [str(script), *sys.argv[2:]]
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        return int(exc.code or 0)
    finally:
        sys.argv = old_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
