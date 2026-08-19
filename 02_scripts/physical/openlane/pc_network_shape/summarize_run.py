#!/usr/bin/env python3
"""Summarize an OpenLane run produced by the PC shape flow."""

from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def read_metrics(run_dir: Path) -> dict[str, str]:
    metrics_path = run_dir / "reports" / "metrics.csv"
    if not metrics_path.exists():
        return {}
    with metrics_path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def read_manufacturability(run_dir: Path) -> dict[str, str]:
    report_path = run_dir / "reports" / "manufacturability.rpt"
    fields: dict[str, str] = {}
    if not report_path.exists():
        return fields
    text = report_path.read_text(encoding="utf-8", errors="replace")
    for key, pattern in {
        "magic_drc": r"Total Magic DRC violations is\s+(\d+)",
        "antenna_pins": r"Pin violations:\s+(\d+)",
        "antenna_nets": r"Net violations:\s+(\d+)",
    }.items():
        match = re.search(pattern, text)
        if match:
            fields[key] = match.group(1)
    return fields


def read_lvs_status(run_dir: Path) -> dict[str, str]:
    report_dir = run_dir / "reports" / "signoff"
    if not report_dir.exists():
        return {}
    reports = sorted(report_dir.glob("*lvs.rpt"))
    if not reports:
        return {}
    text = reports[-1].read_text(encoding="utf-8", errors="replace")
    fields: dict[str, str] = {"lvs_report": str(reports[-1])}
    match = re.search(r"Total errors\s*=\s*(\d+)", text)
    if match:
        fields["lvs_errors"] = match.group(1)
        fields["lvs_clean"] = "yes" if int(match.group(1)) == 0 else "no"
    elif "Netlists match uniquely." in text or "Netlists match." in text:
        fields["lvs_clean"] = "yes"
    elif "Netlists do not match." in text:
        fields["lvs_clean"] = "no"
    return fields


def klayout_item_count(path: Path) -> int | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    items = root.find("items")
    if items is None:
        return None
    return len(items.findall("item"))


def file_has_text(path: Path) -> bool:
    return path.exists() and path.read_text(encoding="utf-8", errors="replace").strip() != ""


def final_artifacts(run_dir: Path) -> dict[str, Path]:
    final = run_dir / "results" / "final"
    design = read_metrics(run_dir).get("design_name", "")
    suffixes = {
        "gds": final / "gds" / f"{design}.gds",
        "def": final / "def" / f"{design}.def",
        "lef": final / "lef" / f"{design}.lef",
        "spef": final / "spef" / f"{design}.spef",
        "sdf": final / "sdf" / f"{design}.sdf",
    }
    return {name: path for name, path in suffixes.items() if path.exists()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--strict",
        choices=("artifact", "routing", "signoff"),
        help="fail unless the selected quality level is met",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    metrics = read_metrics(run_dir)
    manuf = read_manufacturability(run_dir)
    lvs = read_lvs_status(run_dir)
    artifacts = final_artifacts(run_dir)
    router_drc_items = klayout_item_count(run_dir / "reports" / "routing" / "drt.klayout.xml")
    full_gds_drc_items = klayout_item_count(run_dir / "reports" / "signoff" / "drc.klayout.xml")

    print(f"run_dir: {run_dir}")
    print(f"design: {metrics.get('design_name', 'unknown')}")
    print(f"flow_status: {metrics.get('flow_status', 'unknown')}")
    print(f"runtime: {metrics.get('total_runtime', 'unknown')}")
    print(f"gds: {artifacts.get('gds', 'missing')}")
    print(f"def: {artifacts.get('def', 'missing')}")
    print(f"lvs_clean: {lvs.get('lvs_clean', 'unknown')}")
    print(f"lvs_errors: {lvs.get('lvs_errors', 'unknown')}")
    print(f"router_drc_items: {router_drc_items if router_drc_items is not None else 'unknown'}")
    print(f"full_gds_drc_items: {full_gds_drc_items if full_gds_drc_items is not None else 'unknown'}")
    print(f"magic_drc: {manuf.get('magic_drc', metrics.get('Magic_violations', 'unknown'))}")
    print(f"antenna_pins: {manuf.get('antenna_pins', metrics.get('pin_antenna_violations', 'unknown'))}")
    print(f"antenna_nets: {manuf.get('antenna_nets', metrics.get('net_antenna_violations', 'unknown'))}")
    print(f"setup_wns: {metrics.get('spef_wns', metrics.get('wns', 'unknown'))}")
    print(f"suggested_clock_period: {metrics.get('suggested_clock_period', 'unknown')}")

    if not args.strict:
        return 0

    artifact_clean = metrics.get("flow_status") == "flow completed" and "gds" in artifacts
    routing_clean = artifact_clean and router_drc_items == 0 and not file_has_text(
        run_dir / "reports" / "routing" / "drt.drc"
    )
    signoff_clean = (
        routing_clean
        and lvs.get("lvs_clean") == "yes"
        and int(manuf.get("magic_drc", metrics.get("Magic_violations", "1")) or 1) == 0
        and int(manuf.get("antenna_pins", metrics.get("pin_antenna_violations", "1")) or 1) == 0
        and int(manuf.get("antenna_nets", metrics.get("net_antenna_violations", "1")) or 1) == 0
    )
    bad = {
        "artifact": not artifact_clean,
        "routing": not routing_clean,
        "signoff": not signoff_clean,
    }[args.strict]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
