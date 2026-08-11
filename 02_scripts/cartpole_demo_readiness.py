#!/usr/bin/env python3
"""Compatibility wrapper for the CartPole demo-readiness RTL sweep."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_scripts"))

from rtl_sweep import cartpole_demo_readiness_main


if __name__ == "__main__":
    cartpole_demo_readiness_main()
