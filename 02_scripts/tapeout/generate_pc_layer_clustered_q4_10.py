#!/usr/bin/env python3
"""Compatibility wrapper for clustered Q4.10 tile generation."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from generate_pc_tile_q4_10 import main
else:
    from .generate_pc_tile_q4_10 import main


if __name__ == "__main__":
    if "--cluster-k" not in sys.argv:
        sys.argv.extend(["--cluster-k", "2"])
    if "--layer" not in sys.argv:
        sys.argv.extend(["--layer", "1"])
    raise SystemExit(main())
