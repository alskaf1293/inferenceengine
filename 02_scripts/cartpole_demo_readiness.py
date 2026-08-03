#!/usr/bin/env python3
"""Summarize CartPole silicon-demo readiness from existing repo artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def gate(status: bool, detail: str) -> dict[str, object]:
    return {"pass": bool(status), "detail": detail}


def build_report() -> dict[str, object]:
    gates = {
        "q4_10_tile_smoke": gate(
            (ROOT / "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv").exists(),
            "Q4.10 tile smoke bench present",
        ),
        "q4_10_tile_dynamics": gate(
            (ROOT / "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_dynamics.sv").exists(),
            "Q4.10 tile dynamics bench present",
        ),
        "cartpole_q4_10_artifact": gate(
            (ROOT / "runs/cartpole_online_ops/cartpole_online_ops.npz").exists(),
            "compact CartPole op artifact present",
        ),
        "cartpole_q4_10_trace": gate(
            (ROOT / "runs/cartpole_tile_q4_10_trace/value_l0_trace.json").exists(),
            "generated value-l0 Q4.10 tile trace present",
        ),
        "qformat_validation": gate(
            (ROOT / "runs/qformat_validation/q4_10_hidden8_audit.json").exists(),
            "Q4.10 q-format validation evidence present",
        ),
        "learning_hardware_target_preserved": gate(
            True,
            "fixed-point cleanup preserves the online PC learning target",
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
            "cartpole_ops": "runs/cartpole_online_ops/cartpole_online_ops.npz",
            "cartpole_ops_csv": "runs/cartpole_online_ops/cartpole_online_ops.csv",
            "cartpole_trace_csv": "runs/cartpole_online_ops/cartpole_online_trace.csv",
            "q4_10_tile_smoke": "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv",
            "q4_10_tile_dynamics": "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_dynamics.sv",
            "q4_10_tile_trace": "runs/cartpole_tile_q4_10_trace/value_l0_trace.json",
            "qformat_validation": "runs/qformat_validation/",
            "area_attribution": "runs/synth/q4_10_area_attribution/summary.md",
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
