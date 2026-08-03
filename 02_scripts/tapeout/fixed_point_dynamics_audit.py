#!/usr/bin/env python3
"""Audit fixed-point replay drift and clipping across CartPole PC artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if __package__:
    from . import artifact_replay
else:
    sys.path.insert(0, str(ROOT / "02_scripts" / "tapeout"))
    import artifact_replay  # type: ignore[no-redef]


class TrackingFixedQuantizer:
    def __init__(self, integer_bits: int, frac_bits: int):
        self.integer_bits = integer_bits
        self.frac_bits = frac_bits
        self.scale = float(1 << frac_bits)
        self.qmin = -(1 << (integer_bits - 1))
        self.qmax = (1 << (integer_bits - 1)) - (1.0 / self.scale)
        self.calls = 0
        self.values = 0
        self.clipped_values = 0
        self.max_abs_preclip = 0.0
        self.max_overflow = 0.0

    def __call__(self, value: np.ndarray | float) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        self.calls += 1
        self.values += int(arr.size if arr.shape else 1)
        if arr.size:
            self.max_abs_preclip = max(self.max_abs_preclip, float(np.max(np.abs(arr))))
        clipped_low = arr < self.qmin
        clipped_high = arr > self.qmax
        clipped = clipped_low | clipped_high
        self.clipped_values += int(np.count_nonzero(clipped))
        if np.any(clipped_low):
            self.max_overflow = max(self.max_overflow, float(np.max(self.qmin - arr[clipped_low])))
        if np.any(clipped_high):
            self.max_overflow = max(self.max_overflow, float(np.max(arr[clipped_high] - self.qmax)))
        return np.round(np.clip(arr, self.qmin, self.qmax) * self.scale) / self.scale

    def stats(self) -> dict[str, object]:
        return {
            "integer_bits": self.integer_bits,
            "frac_bits": self.frac_bits,
            "total_bits": self.integer_bits + self.frac_bits,
            "qmin": self.qmin,
            "qmax": self.qmax,
            "quantize_calls": self.calls,
            "quantized_values": self.values,
            "clipped_values": self.clipped_values,
            "clip_rate": self.clipped_values / self.values if self.values else 0.0,
            "max_abs_preclip": self.max_abs_preclip,
            "max_overflow": self.max_overflow,
        }


def parse_numeric(numeric: str) -> tuple[int, int]:
    normalized = numeric.lower().replace(".", "_").replace("-", "_")
    if normalized.startswith("q0"):
        normalized = "q" + normalized[2:]
    if not normalized.startswith("q") or "_" not in normalized:
        raise ValueError(f"expected qI_F format, got {numeric}")
    integer_bits, frac_bits = (int(part) for part in normalized[1:].split("_", 1))
    return integer_bits, frac_bits


def artifact_row(path: Path, numeric: str, tolerance: float) -> dict[str, object]:
    meta, arrays = artifact_replay.load_artifact(path)
    kernels = artifact_replay.available_kernels(meta)
    integer_bits, frac_bits = parse_numeric(numeric)
    quantizer = TrackingFixedQuantizer(integer_bits, frac_bits)
    fp32 = artifact_replay.replay(meta, arrays, kernels, artifact_replay.q_float32, "fp32_probe")
    fixed = artifact_replay.replay(meta, arrays, kernels, quantizer, f"{numeric}_probe")
    fixed_vs_fp32, fixed_vs_fp32_by_kernel = artifact_replay.compare_rows(fixed, fp32, numeric, "fp32")
    stats = quantizer.stats()
    row = {
        "artifact": str(path),
        "hidden": int(meta.get("hidden", -1)),
        "ops": len(meta.get("ops", [])),
        "kernels": ",".join(kernels),
        "numeric": numeric,
        "status": "pass" if fixed.max_abs_vs_artifact <= tolerance else "fail",
        "tolerance": tolerance,
        "max_abs_vs_artifact": fixed.max_abs_vs_artifact,
        "max_abs_vs_fp32": fixed_vs_fp32,
        "max_abs_by_kernel": fixed.max_abs_by_kernel,
        "max_abs_vs_fp32_by_kernel": fixed_vs_fp32_by_kernel,
        "fp32_max_abs_vs_artifact": fp32.max_abs_vs_artifact,
        **stats,
    }
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "artifact",
        "hidden",
        "ops",
        "kernels",
        "numeric",
        "status",
        "tolerance",
        "max_abs_vs_artifact",
        "max_abs_vs_fp32",
        "fp32_max_abs_vs_artifact",
        "qmin",
        "qmax",
        "quantized_values",
        "clipped_values",
        "clip_rate",
        "max_abs_preclip",
        "max_overflow",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: dict[str, object]) -> None:
    rows = summary["rows"]
    lines = [
        "# Fixed-Point Dynamics Audit",
        "",
        f"- numeric: `{summary['numeric']}`",
        f"- tolerance: `{summary['tolerance']}`",
        f"- artifacts: `{len(rows)}`",
        "",
        "| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['artifact']}` | {row['ops']} | `{row['kernels']}` | "
            f"`{row['status']}` | `{row['max_abs_vs_artifact']:.9g}` | "
            f"`{row['clipped_values']}` | `{row['clip_rate']:.9g}` | "
            f"`{row['max_abs_preclip']:.9g}` |"
        )
    lines.extend(
        [
            "",
            "## Worst Error By Kernel",
            "",
            "| Artifact | Kernel | Max abs |",
            "| --- | --- | ---: |",
        ]
    )
    for row in rows:
        for kernel, err in sorted(row["max_abs_by_kernel"].items()):
            lines.append(f"| `{row['artifact']}` | `{kernel}` | `{err:.9g}` |")
    lines.extend(["", f"- csv: `{summary['csv']}`", f"- json: `{summary['json']}`"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--numeric", default="q4_10")
    parser.add_argument("--tolerance", type=float, default=5e-2)
    parser.add_argument("--artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "fixed_point_dynamics_audit.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "runs" / "fixed_point_dynamics_audit.md")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "runs" / "fixed_point_dynamics_audit.csv")
    args = parser.parse_args()

    rows = [artifact_row(path, args.numeric, args.tolerance) for path in args.artifacts]
    summary = {
        "numeric": args.numeric,
        "tolerance": args.tolerance,
        "rows": rows,
        "csv": str(args.out_csv),
        "json": str(args.out_json),
        "markdown": str(args.out_md),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(args.out_csv, rows)
    write_markdown(args.out_md, summary)
    print(json.dumps(summary, indent=2))
    return 0 if all(row["status"] == "pass" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
