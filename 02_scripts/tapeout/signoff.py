#!/usr/bin/env python3
"""Check signoff status for an OpenLane run directory."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


STRICT_ZERO_KEYS = {
    "tritonRoute_violations": "TritonRoute DRC",
    "pin_antenna_violations": "antenna pins",
    "net_antenna_violations": "antenna nets",
    "lvs_total_errors": "LVS total errors",
    "Magic_violations": "Magic DRC",
}


def metric_int(row: dict[str, str], key: str) -> int | None:
    value = row.get(key)
    if value in (None, "", "None", "-1"):
        return None
    return int(float(value))


def read_metrics(run_dir: Path) -> dict[str, str]:
    metrics = run_dir / "reports" / "metrics.csv"
    with metrics.open(newline="", encoding="utf-8") as handle:
        return next(csv.DictReader(handle))


def check(run_dir: Path, allow_magic_noise: bool) -> dict[str, object]:
    run_dir = run_dir.resolve()
    row = read_metrics(run_dir)
    final_dir = run_dir / "results" / "final"
    gds_files = sorted((final_dir / "gds").glob("*.gds"))
    def_files = sorted((final_dir / "def").glob("*.def"))

    failures: list[str] = []
    if not gds_files:
        failures.append("missing final GDS")
    if not def_files:
        failures.append("missing final DEF")

    for key, label in STRICT_ZERO_KEYS.items():
        if allow_magic_noise and key == "Magic_violations":
            continue
        value = metric_int(row, key)
        if value is None:
            failures.append(f"{label} metric missing")
        elif value != 0:
            failures.append(f"{label} = {value}")

    setup = row.get("timing__setup__ws")
    hold = row.get("timing__hold__ws")
    routed_clean = metric_int(row, "tritonRoute_violations") == 0 and bool(gds_files) and bool(def_files)
    antenna_clean = (
        metric_int(row, "pin_antenna_violations") == 0
        and metric_int(row, "net_antenna_violations") == 0
    )
    physical_signoff_clean = routed_clean and antenna_clean

    return {
        "run_dir": str(run_dir),
        "status": "pass" if not failures else "fail",
        "routed_clean": routed_clean,
        "antenna_clean": antenna_clean,
        "physical_signoff_clean": physical_signoff_clean,
        "full_signoff_clean": not failures,
        "allow_magic_noise": allow_magic_noise,
        "failures": failures,
        "metrics": {
            "tritonRoute_violations": metric_int(row, "tritonRoute_violations"),
            "pin_antenna_violations": metric_int(row, "pin_antenna_violations"),
            "net_antenna_violations": metric_int(row, "net_antenna_violations"),
            "lvs_total_errors": metric_int(row, "lvs_total_errors"),
            "Magic_violations": metric_int(row, "Magic_violations"),
            "XOR": metric_int(row, "XOR"),
            "setup_ws": setup,
            "hold_ws": hold,
        },
        "artifacts": {
            "gds": [str(path) for path in gds_files],
            "def": [str(path) for path in def_files],
        },
    }


def write_markdown(path: Path, result: dict[str, object]) -> None:
    metrics = result["metrics"]
    artifacts = result["artifacts"]
    lines = [
        f"# Serial PC Signoff: {result['status']}",
        "",
        f"- run_dir: `{result['run_dir']}`",
        f"- routed_clean: `{result['routed_clean']}`",
        f"- antenna_clean: `{result['antenna_clean']}`",
        f"- physical_signoff_clean: `{result['physical_signoff_clean']}`",
        f"- full_signoff_clean: `{result['full_signoff_clean']}`",
        "",
        "## Metrics",
    ]
    for key, value in metrics.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Failures"])
    failures = result["failures"]
    if failures:
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("- none")
    lines.extend(["", "## Artifacts"])
    for kind, paths in artifacts.items():
        for item in paths:
            lines.append(f"- {kind}: `{item}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--allow-magic-noise", action="store_true")
    args = parser.parse_args()

    result = check(args.run_dir, args.allow_magic_noise)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(args.out_md, result)
    print(json.dumps(result, indent=2))
    return 0 if result["full_signoff_clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
