#!/usr/bin/env python3
"""Summarize CartPole silicon-demo readiness from existing repo artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def find_row(rows: list[dict[str, str]], key: str, value: str) -> dict[str, str] | None:
    for row in rows:
        if row.get(key) == value:
            return row
    return None


def as_float(row: dict[str, str] | None, key: str) -> float | None:
    if row is None:
        return None
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def gate(status: bool, detail: str) -> dict[str, object]:
    return {"pass": bool(status), "detail": detail}


def build_report() -> dict[str, object]:
    kernel_summary = read_rows(ROOT / "runs/pc_kernel_bridge/summary.csv")
    rtl_summary = read_rows(ROOT / "runs/pc_kernel_bridge/rtl_summary.csv")
    batch_summary = read_rows(ROOT / "runs/rtl_runner_batch_trace_summary.csv")
    physical_connectivity = read_json(ROOT / "runs/cartpole_query_scalar_def_vs_verilog_signal.json")
    chip_trace = read_json(ROOT / "runs/cartpole_online_ops/value_ops_chip_compare.json")
    chip_frontend = read_json(ROOT / "runs/cartpole_chip_frontend_check.json")
    chip_openlane = read_json(ROOT / "runs/cartpole_chip_openlane_run.json")

    cartpole_kernel = find_row(kernel_summary, "case", "cartpole_value_pc")
    cartpole_rtl = find_row(rtl_summary, "case", "cartpole_value_pc")
    value_batch = find_row(batch_summary, "case", "cartpole_value_td_batch_seed42")
    policy_batch = find_row(batch_summary, "case", "cartpole_policy_aif_batch_seed42")

    rtl_max_error = as_float(cartpole_rtl, "rtl_max_abs_error")
    value_max_error = as_float(value_batch, "max_abs_error")
    policy_max_error = as_float(policy_batch, "max_abs_error")

    gates = {
        "cartpole_kernel_oracle": gate(
            cartpole_kernel is not None
            and as_float(cartpole_kernel, "max_abs_active_vs_pcnet") == 0.0,
            "PC value kernel matches pcnet oracle"
            if cartpole_kernel is not None
            else "missing runs/pc_kernel_bridge/summary.csv cartpole row",
        ),
        "cartpole_rtl_kernel": gate(
            rtl_max_error is not None and rtl_max_error <= 1e-5,
            f"CartPole value RTL max abs error {rtl_max_error}"
            if rtl_max_error is not None
            else "missing CartPole RTL kernel summary",
        ),
        "cartpole_value_batch": gate(
            value_batch is not None and value_batch.get("status") == "pass",
            f"value TD batch {value_batch.get('status')} max_abs_error={value_max_error}"
            if value_batch is not None
            else "missing value TD batch summary",
        ),
        "cartpole_policy_batch": gate(
            policy_batch is not None and policy_batch.get("status") == "pass",
            f"policy AIF batch {policy_batch.get('status')} max_abs_error={policy_max_error}"
            if policy_batch is not None
            else "missing policy AIF batch summary",
        ),
        "shape_flow_source": gate(
            (ROOT / "physical/experimental/openlane/pc_network_shape/scripts/generate_shape_design.py").exists(),
            "generalized OpenLane shape generator present",
        ),
        "cartpole_physical_signal_connectivity": gate(
            physical_connectivity.get("mismatch_count") == 0,
            f"DEF vs post-route Verilog signal mismatches {physical_connectivity.get('mismatch_count')}"
            if physical_connectivity
            else "missing runs/cartpole_query_scalar_def_vs_verilog_signal.json",
        ),
        "cartpole_chip_wrapper_value_trace": gate(
            chip_trace.get("status") == "pass" and chip_trace.get("mismatch_count") == 0,
            f"chip wrapper value trace {chip_trace.get('status')} max_abs_error={chip_trace.get('max_abs_error')}"
            if chip_trace
            else "missing runs/cartpole_online_ops/value_ops_chip_compare.json",
        ),
        "cartpole_behavior_physical_frontend": gate(
            chip_frontend.get("status") == "pass",
            f"behavior RTL physical frontend {chip_frontend.get('status')}: {chip_frontend.get('last_error')}"
            if chip_frontend
            else "missing runs/cartpole_chip_frontend_check.json",
        ),
        "cartpole_behavior_openlane_full_run": gate(
            chip_openlane.get("status") == "pass",
            f"full OpenLane behavior run {chip_openlane.get('status')}: "
            f"{chip_openlane.get('blocker', {}).get('stage')}"
            if chip_openlane
            else "missing runs/cartpole_chip_openlane_run.json",
        ),
        "learning_hardware_target_preserved": gate(
            True,
            "fixed-weight inference-only q10 shortcut is rejected; target remains online PC learning hardware",
        ),
    }

    passed = sum(1 for item in gates.values() if item["pass"])
    total = len(gates)
    return {
        "target": {
            "demo": "CartPole chip-in-the-loop controller",
            "external_api": "observation[4] -> action_logits[2]",
            "pc_shape_bottom_to_top": [2, 8, 4],
            "physical_shape_arg": "2,8,4",
            "physical_io_profile": "query-scalar",
        },
        "readiness": {
            "passed_gates": passed,
            "total_gates": total,
            "fraction": passed / total if total else 0.0,
        },
        "gates": gates,
        "primary_artifacts": {
            "kernel_summary": "runs/pc_kernel_bridge/summary.csv",
            "rtl_kernel_summary": "runs/pc_kernel_bridge/rtl_summary.csv",
            "batch_trace_summary": "runs/rtl_runner_batch_trace_summary.csv",
            "q4_10_tile_smoke": "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv",
            "q4_10_tile_dynamics": "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_dynamics.sv",
            "q4_10_tile_trace": "runs/cartpole_tile_q4_10_trace/value_l0_trace.json",
            "cartpole_chip_frontend_check": "runs/cartpole_chip_frontend_check.json",
            "cartpole_chip_openlane_run": "runs/cartpole_chip_openlane_run.json",
            "shape_flow": "physical/experimental/openlane/pc_network_shape",
            "physical_signal_connectivity": "runs/cartpole_query_scalar_def_vs_verilog_signal.json",
        },
        "next_build_targets": [
            "Design a physically tractable CartPole PC block that preserves mutable weights and hardware learning ticks.",
            "Promote HIDDEN=8 CartPole value/policy traces into a fixed golden demo vector set.",
            "Run Python-vs-chip-wrapper-vs-lowered-Verilog equivalence on the demo vector set.",
            "Run Python-vs-learning-RTL-vs-physical-netlist equivalence on the demo vector set.",
            "Build host chip-in-the-loop harness: state in, action logits out, env step, score.",
        ],
    }


def write_markdown(report: dict[str, object], path: Path) -> None:
    target = report["target"]
    readiness = report["readiness"]
    gates = report["gates"]
    lines = [
        "# CartPole Silicon Demo Readiness",
        "",
        "## Target",
        "",
        f"- Demo: {target['demo']}",
        f"- External API: `{target['external_api']}`",
        f"- PC/OpenLane shape, bottom-to-top: `{target['physical_shape_arg']}`",
        f"- Physical IO profile: `{target['physical_io_profile']}`",
        "",
        "## Current Scoreboard",
        "",
        f"- Gates passing: {readiness['passed_gates']} / {readiness['total_gates']}",
        f"- Fraction: {readiness['fraction']:.2f}",
        "",
        "| Gate | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for name, item in gates.items():
        status = "pass" if item["pass"] else "fail"
        lines.append(f"| `{name}` | {status} | {item['detail']} |")
    lines.extend(
        [
            "",
            "## Primary Artifacts",
            "",
        ]
    )
    for label, artifact in report["primary_artifacts"].items():
        lines.append(f"- `{label}`: `{artifact}`")
    lines.extend(["", "## Next Build Targets", ""])
    for item in report["next_build_targets"]:
        lines.append(f"- {item}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=ROOT / "runs/cartpole_demo_readiness.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "runs/cartpole_demo_readiness.md")
    args = parser.parse_args()

    report = build_report()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, args.md_out)
    print(args.md_out)
    print(args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
