#!/usr/bin/env python3
"""Sweep fixed-point formats against the CartPole online-PC artifact."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if __package__:
    from . import artifact_replay
else:
    sys.path.insert(0, str(ROOT / "02_scripts" / "tapeout"))
    import artifact_replay  # type: ignore[no-redef]


DEFAULT_FORMATS = (
    "q4_10",
    "q4_12",
    "q3_10",
    "q3_9",
    "q3_8",
    "q2_8",
    "q2_6",
    "q1_7",
    "q1_6",
)


def normalize_numeric(name: str) -> str:
    normalized = name.lower().replace(".", "_").replace("-", "_")
    if normalized.startswith("q0"):
        normalized = "q" + normalized[2:]
    return normalized


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "numeric",
        "status",
        "total_bits",
        "integer_bits",
        "frac_bits",
        "max_abs_vs_artifact",
        "max_abs_vs_fp32",
        "value_max_abs_vs_artifact",
        "policy_max_abs_vs_artifact",
        "value_weight_checksum",
        "policy_weight_checksum",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: dict[str, object]) -> None:
    lines = [
        "# CartPole Fixed-Point Numeric Sweep",
        "",
        f"- artifact: `{summary['artifact']}`",
        f"- kernels: `{', '.join(summary['kernels'])}`",
        f"- tolerance: `{summary['tolerance']}`",
        f"- fp32 max abs vs artifact: `{summary['fp32_max_abs_vs_artifact']}`",
        "",
        "| Numeric | Bits | Status | Max abs vs artifact | Max abs vs fp32 | Value err | Policy err |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["rows"]:
        lines.append(
            "| {numeric} | {total_bits} | `{status}` | `{max_abs_vs_artifact}` | "
            "`{max_abs_vs_fp32}` | `{value_max_abs_vs_artifact}` | "
            "`{policy_max_abs_vs_artifact}` |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            f"- csv: `{summary['csv']}`",
            f"- json: `{summary['json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz",
    )
    parser.add_argument("--kernels", nargs="+", default=["value", "policy"])
    parser.add_argument("--formats", nargs="+", default=list(DEFAULT_FORMATS))
    parser.add_argument("--tolerance", type=float, default=5e-2)
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "cartpole_fixed_point_sweep.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "runs" / "cartpole_fixed_point_sweep.md")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "runs" / "cartpole_fixed_point_sweep.csv")
    args = parser.parse_args()

    meta, arrays = artifact_replay.load_artifact(args.artifact)
    kernels = artifact_replay.available_kernels(meta) if args.kernels == ["all"] else list(args.kernels)
    unknown = sorted(set(kernels) - set(artifact_replay.available_kernels(meta)))
    if unknown:
        raise SystemExit(f"artifact does not contain kernels: {', '.join(unknown)}")

    fp32 = artifact_replay.replay(meta, arrays, kernels, artifact_replay.q_float32, "fp32_probe")
    rows: list[dict[str, object]] = []
    for raw_numeric in args.formats:
        numeric = normalize_numeric(raw_numeric)
        if not numeric.startswith("q") or "_" not in numeric:
            raise SystemExit(f"unsupported sweep numeric format: {raw_numeric}")
        integer_bits, frac_bits = (int(part) for part in numeric[1:].split("_", 1))
        quantized = artifact_replay.replay(
            meta,
            arrays,
            kernels,
            artifact_replay.quantizer_by_name(numeric),
            f"{numeric}_probe",
        )
        max_abs_vs_fp32, _ = artifact_replay.compare_rows(quantized, fp32, numeric, "fp32")
        status = "pass" if quantized.max_abs_vs_artifact <= args.tolerance else "fail"
        rows.append(
            {
                "numeric": numeric,
                "status": status,
                "total_bits": integer_bits + frac_bits,
                "integer_bits": integer_bits,
                "frac_bits": frac_bits,
                "max_abs_vs_artifact": quantized.max_abs_vs_artifact,
                "max_abs_vs_fp32": max_abs_vs_fp32,
                "value_max_abs_vs_artifact": quantized.max_abs_by_kernel.get("value", 0.0),
                "policy_max_abs_vs_artifact": quantized.max_abs_by_kernel.get("policy", 0.0),
                "value_weight_checksum": quantized.final_weight_checksums.get("value", 0.0),
                "policy_weight_checksum": quantized.final_weight_checksums.get("policy", 0.0),
            }
        )

    summary: dict[str, object] = {
        "artifact": str(args.artifact),
        "kernels": kernels,
        "tolerance": args.tolerance,
        "fp32_max_abs_vs_artifact": fp32.max_abs_vs_artifact,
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
    return 0 if any(row["status"] == "pass" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
