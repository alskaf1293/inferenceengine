#!/usr/bin/env python3
"""Patch sv2v output that still contains packed labeled assignment patterns."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


PATTERN = re.compile(
    r"(localparam\s+\[[^\n]+?\]\s+\w+\s*=\s*)'\{\n(.*?)\n\s*\};",
    re.S,
)


def rewrite(text: str) -> tuple[str, int]:
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        values = re.findall(r"\d+:\s*([^,\n]+)", match.group(2))
        if not values:
            return match.group(0)
        count += 1
        return match.group(1) + "{" + ", ".join(reversed(values)) + "};"

    return PATTERN.sub(repl, text), count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output, count = rewrite(args.input.read_text(encoding="utf-8"))
    args.output.write_text(output, encoding="utf-8")
    print(f"rewrote_patterns={count}")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
