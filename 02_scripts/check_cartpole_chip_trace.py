#!/usr/bin/env python3
"""Compare CartPole chip-wrapper trace output against an expected CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_rows(path: Path) -> dict[int, tuple[float, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            rows[int(row["op_index"])] = (float(row["out_0"]), float(row["out_1"]))
        return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual", type=Path, default=Path("runs/cartpole_online_ops/value_ops_chip.csv"))
    parser.add_argument("--expected", type=Path, default=Path("runs/cartpole_online_ops/value_ops_rtl.csv"))
    parser.add_argument("--json-out", type=Path, default=Path("runs/cartpole_online_ops/value_ops_chip_compare.json"))
    parser.add_argument("--md-out", type=Path, default=Path("runs/cartpole_online_ops/value_ops_chip_compare.md"))
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    actual = read_rows(args.actual)
    expected = read_rows(args.expected)
    mismatches = []
    max_abs_error = 0.0
    for op_index in sorted(set(actual) | set(expected)):
        if op_index not in actual or op_index not in expected:
            mismatches.append({"op_index": op_index, "reason": "missing row"})
            continue
        for lane, (a_val, e_val) in enumerate(zip(actual[op_index], expected[op_index])):
            err = abs(a_val - e_val)
            max_abs_error = max(max_abs_error, err)
            if err > args.tolerance:
                mismatches.append({
                    "op_index": op_index,
                    "lane": lane,
                    "actual": a_val,
                    "expected": e_val,
                    "abs_error": err,
                })

    report = {
        "actual": str(args.actual),
        "expected": str(args.expected),
        "rows_actual": len(actual),
        "rows_expected": len(expected),
        "tolerance": args.tolerance,
        "max_abs_error": max_abs_error,
        "mismatch_count": len(mismatches),
        "status": "pass" if not mismatches else "fail",
        "mismatches": mismatches[:20],
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# CartPole Chip Wrapper Trace Compare",
        "",
        f"- Actual: `{args.actual}`",
        f"- Expected: `{args.expected}`",
        f"- Rows actual/expected: `{len(actual)} / {len(expected)}`",
        f"- Max absolute error: `{max_abs_error:.9g}`",
        f"- Tolerance: `{args.tolerance:.9g}`",
        f"- Status: `{report['status']}`",
    ]
    if mismatches:
        lines.extend(["", "First mismatches:", ""])
        for item in mismatches[:10]:
            lines.append(f"- `{item}`")
    args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.md_out)
    print(args.json_out)
    print(f"status {report['status']} max_abs_error {max_abs_error:.9g}")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
