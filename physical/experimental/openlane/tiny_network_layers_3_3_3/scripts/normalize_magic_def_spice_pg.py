#!/usr/bin/env python3
"""Normalize Magic DEF/LEF abstract-cell PG tokens for parent-level LVS."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


GROUND_SUFFIXES = ("/VGND", "/VNB")
POWER_SUFFIXES = ("/VPWR", "/VPB")


def normalize_token(token: str) -> str:
    if token == "SUB":
        return "VGND"
    if any(token.endswith(suffix) for suffix in GROUND_SUFFIXES):
        return "VGND"
    if any(token.endswith(suffix) for suffix in POWER_SUFFIXES):
        return "VPWR"
    return token


def normalize_line(line: str) -> str:
    if line.startswith("*") or line.startswith(".subckt") or line.startswith(".ends"):
        return line
    return re.sub(r"[^ \t\n]+", lambda match: normalize_token(match.group(0)), line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    args.output.write_text(
        "".join(normalize_line(line) for line in args.input.read_text().splitlines(True))
    )


if __name__ == "__main__":
    main()
