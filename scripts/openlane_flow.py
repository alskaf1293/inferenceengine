#!/usr/bin/env python3
"""Physical-flow helpers and stdlib-only experiment launcher for main_flow.py."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import os
import shutil
import sys

import math
import re
import csv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SV2V = ROOT / "tools" / "sv2v"
SV2V_ASSIGN_PATTERN = re.compile(
    r"(localparam\s+\[[^\n]+?\]\s+\w+\s*=\s*)'\{\n(.*?)\n\s*\};",
    re.S,
)


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def rewrite_sv2v_for_yosys(text: str) -> tuple[str, int]:
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        values = re.findall(r"\d+:\s*([^,\n]+)", match.group(2))
        if not values:
            return match.group(0)
        count += 1
        return match.group(1) + "{" + ", ".join(reversed(values)) + "};"

    return SV2V_ASSIGN_PATTERN.sub(repl, text), count


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def q_bus_bits(count: int) -> int:
    return max(1, count * 14)


def one_existing(path: Path) -> str | None:
    return str(path) if path.exists() else None

def role_artifact_from_run(role_dir: Path, role: str, run_dir: Path) -> dict[str, object]:
    module = role_dir.name
    gds = one_existing(run_dir / "results" / "signoff" / f"{module}.klayout.gds")
    final_def = one_existing(run_dir / "results" / "final" / "def" / f"{module}.def")
    gate_netlist = one_existing(run_dir / "results" / "final" / "verilog" / "gl" / f"{module}.v")
    nl_netlist = one_existing(run_dir / "results" / "final" / "verilog" / "gl" / f"{module}.nl.v")
    metrics = one_existing(run_dir / "reports" / "metrics.csv")
    lef_candidates = sorted(str(path) for path in (run_dir / "results").glob(f"**/{module}*.lef"))
    return {
        "module": module,
        "role": role,
        "role_dir": str(role_dir),
        "run_dir": str(run_dir),
        "gds": gds,
        "def": final_def,
        "gate_netlist": gate_netlist,
        "nl_netlist": nl_netlist,
        "metrics": metrics,
        "lef": lef_candidates[0] if lef_candidates else None,
        "status": "hardened" if gds and final_def and (gate_netlist or nl_netlist) else "incomplete",
    }

def role_from_dir_name(module: str, roles: list[str]) -> str | None:
    for role in roles:
        if module.endswith(f"_{role}") or module.endswith(f"_{role}_statebank") or f"_{role}_statebank" in module:
            return role
        if module.endswith(f"_{role}_local_core") or f"_{role}_local_core" in module:
            return role
    return None

def hardened_role_artifact(role_dir: Path, roles: list[str]) -> dict[str, object] | None:
    module = role_dir.name
    role = role_from_dir_name(module, roles)
    if role is None:
        return None
    runs_dir = role_dir / "runs"
    if not runs_dir.exists():
        return {
            "module": module,
            "role": role,
            "role_dir": str(role_dir),
            "status": "missing_run_dir",
        }
    run_dirs = sorted((path for path in runs_dir.iterdir() if path.is_dir()), key=lambda path: path.stat().st_mtime, reverse=True)
    if not run_dirs:
        return {
            "module": module,
            "role": role,
            "role_dir": str(role_dir),
            "status": "missing_run_dir",
        }
    artifacts = [role_artifact_from_run(role_dir, role, run_dir) for run_dir in run_dirs]
    for artifact in artifacts:
        if artifact["status"] == "hardened":
            return artifact
    return artifacts[0]

def write_role_macro_manifest(
    *,
    path: Path,
    module: str,
    roles: list[str],
    role_root: Path,
    blocks: list[tuple[str, str, dict[str, object]]],
    engine_sv: Path,
) -> dict[str, object]:
    def role_artifact_score(artifact: dict[str, object]) -> tuple[int, int, float]:
        role_dir = Path(str(artifact.get("role_dir", "")))
        run_dir = Path(str(artifact.get("run_dir", role_dir)))
        hardened = 1 if artifact.get("status") == "hardened" else 0
        physical = 1 if "_phys" in str(artifact.get("module", "")) else 0
        try:
            mtime = run_dir.stat().st_mtime
        except OSError:
            mtime = 0.0
        return hardened, physical, mtime

    found: dict[str, dict[str, object]] = {}
    role_dirs: list[Path] = []
    for subdir in ("roles",):
        base = role_root / subdir
        if base.exists():
            role_dirs.extend(path for path in base.glob("*") if path.is_dir())
    for role_dir in sorted(set(role_dirs)):
        if not role_dir.is_dir():
            continue
        artifact = hardened_role_artifact(role_dir, roles)
        if artifact is not None:
            role = str(artifact["role"])
            previous = found.get(role)
            if previous is None or role_artifact_score(artifact) > role_artifact_score(previous):
                found[role] = artifact

    missing_roles = []
    incomplete_roles = []
    missing_lef_roles = []
    role_plan: dict[str, object] = {}
    for role, block_module, manifest in blocks:
        artifact = found.get(role)
        if artifact is None:
            missing_roles.append(role)
        else:
            if artifact["status"] != "hardened":
                incomplete_roles.append(role)
            if artifact.get("lef") is None:
                missing_lef_roles.append(role)
        role_plan[role] = {
            "module": block_module,
            "widths": [int(v) for v in manifest["widths"]],  # type: ignore[index]
            "logical_neurons_total": int(manifest["logical_neurons_total"]),
            "active_edges_per_network": int(manifest["active_edges_per_network"]),
            "artifact": artifact,
        }

    status = "role_macro_inputs_staged"
    if missing_roles or incomplete_roles:
        status = "role_macro_inputs_incomplete"
    elif missing_lef_roles:
        status = "role_macro_inputs_staged_needs_lef_export"
    out = {
        "kind": "role_macro_composition_manifest",
        "design_name": module,
        "role_root": str(role_root),
        "expected_roles": len(blocks),
        "found_roles": len(found),
        "hardened_roles": sum(1 for artifact in found.values() if artifact.get("status") == "hardened"),
        "roles": role_plan,
        "engine_wrapper": str(engine_sv),
        "missing_roles": missing_roles,
        "incomplete_roles": incomplete_roles,
        "missing_lef_roles": missing_lef_roles,
        "status": status,
        "next_physical_step": "export role macro LEFs, then route five-role engine parent",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    return out

def run_openroad_tcl(tcl_path: Path, *, cpus: int, memory: str) -> None:
    tcl_path = tcl_path.resolve()
    pdk_root = os.environ.get("PDK_ROOT", "/home/gregoryv/.ciel")
    image = os.environ.get("OPENLANE_IMAGE", "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64")
    run(["docker", "run", "--rm", "--memory", memory, "--cpus", str(cpus), "-u", f"{os.getuid()}:{os.getgid()}", "-v", "/tmp:/tmp", "-v", f"{ROOT}:{ROOT}", "-v", f"{pdk_root}:{pdk_root}", image, "openroad", "-no_init", str(tcl_path)])

def simplify_macro_lef_for_parent(lef: Path) -> int:
    """Replace detailed macro OBS geometry with a small parent-routing abstract."""
    lines = lef.read_text(encoding="ascii").splitlines()
    width = height = None
    for line in lines:
        match = re.match(r"\s*SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s+;", line)
        if match:
            width = float(match.group(1))
            height = float(match.group(2))
            break
    if width is None or height is None:
        return 0

    out: list[str] = []
    idx = 0
    replaced = 0
    in_pin_port = False
    pin_rect_widened = 0

    def widen_boundary_rect(match: re.Match[str]) -> str:
        nonlocal pin_rect_widened
        prefix = match.group(1)
        x1 = float(match.group(2))
        y1 = float(match.group(3))
        x2 = float(match.group(4))
        y2 = float(match.group(5))
        eps = 1e-3
        min_span = 8.0
        changed = False
        if y1 <= eps:
            y2 = max(y2, min_span)
            changed = True
        if y2 >= height - eps:
            y1 = min(y1, height - min_span)
            changed = True
        if x1 <= eps:
            x2 = max(x2, min_span)
            changed = True
        if x2 >= width - eps:
            x1 = min(x1, width - min_span)
            changed = True
        if changed:
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            x1 = min(max(0.0, min(x1, cx - min_span * 0.5)), width)
            x2 = max(min(width, max(x2, cx + min_span * 0.5)), 0.0)
            y1 = min(max(0.0, min(y1, cy - min_span * 0.5)), height)
            y2 = max(min(height, max(y2, cy + min_span * 0.5)), 0.0)
            pin_rect_widened += 1
            return f"{prefix}RECT  {x1:g} {y1:g} {x2:g} {y2:g} ;"
        return match.group(0)

    while idx < len(lines):
        line = lines[idx]
        if line == "  OBS":
            out.append("  OBS")
            for layer in ("li1", "met1", "met2", "met3"):
                out.append(f"    LAYER {layer} ;")
                out.append(f"      RECT 0 0 {width:g} {height:g} ;")
            out.append("  END")
            replaced += 1
            idx += 1
            while idx < len(lines) and lines[idx] != "  END":
                idx += 1
            if idx < len(lines):
                idx += 1
            continue
        if line.strip() == "PORT":
            in_pin_port = True
        elif in_pin_port and line.strip() == "END":
            in_pin_port = False
        elif in_pin_port:
            rect_match = re.match(r"(\s*)RECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+;", line)
            if rect_match:
                line = widen_boundary_rect(rect_match)
        out.append(line)
        idx += 1
    if replaced:
        lef.write_text("\n".join(out) + "\n", encoding="ascii")
    return replaced + pin_rect_widened

def prune_role_macro_lef_pins_for_parent(lef: Path, role: str, final_bits: int | None) -> int:
    """Remove unused role macro pins from the parent-routing LEF abstract."""
    allowed_bases = {
        "clk",
        "rst_n",
        "state_reset_i",
        "tick_i",
        "learn_enable_i",
        "alpha_q_i",
        "gamma_q_i",
        "load_x_i",
        "load_network_i",
        "load_layer_i",
        "load_index_i",
        "load_value_q_i",
        "tick_o",
    }
    if role in {"encoder", "decoder", "transition", "policy"}:
        allowed_bases.update({"read_index_i", "read_value_q_o"})
    if role == "value":
        allowed_bases.add("final_x_flat_q_o")

    def allowed(pin_name: str) -> bool:
        match = re.fullmatch(r"final_x_flat_q_o\[([0-9]+)\]", pin_name)
        if match:
            return final_bits is not None and int(match.group(1)) < final_bits
        return any(pin_name == base or pin_name.startswith(f"{base}[") for base in allowed_bases)

    lines = lef.read_text(encoding="ascii").splitlines()
    out: list[str] = []
    idx = 0
    removed = 0
    while idx < len(lines):
        line = lines[idx]
        match = re.match(r"\s*PIN\s+(.+)", line)
        if match and not allowed(match.group(1).strip()):
            removed += 1
            pin_name = match.group(1).strip()
            idx += 1
            while idx < len(lines) and lines[idx].strip() != f"END {pin_name}":
                idx += 1
            if idx < len(lines):
                idx += 1
            continue
        out.append(line)
        idx += 1
    if removed:
        lef.write_text("\n".join(out) + "\n", encoding="ascii")
    return removed

def export_role_lefs(
    *,
    role_manifest: dict[str, object],
    out_dir: Path,
    cpus: int,
    memory: str,
) -> dict[str, object]:
    lefs_dir = out_dir / "lefs"
    lefs_dir.mkdir(parents=True, exist_ok=True)
    exported = 0
    roles = role_manifest["roles"]
    assert isinstance(roles, dict)
    missing = []
    for role, spec in roles.items():
        assert isinstance(spec, dict)
        artifact = spec.get("artifact")
        if not isinstance(artifact, dict):
            missing.append(str(role))
            continue
        module = str(artifact["module"])
        odb = Path(str(artifact["run_dir"])) / "results" / "routing" / f"{module}.odb"
        if not odb.exists():
            missing.append(str(role))
            continue
        lef = lefs_dir / f"{module}.lef"
        artifact["lef"] = str(lef)
        tcl_path = out_dir / f"export_{module}.tcl"
        tcl_path.write_text(
            "\n".join([f"read_db {odb}", f"write_abstract_lef {lef}", "exit", ""]),
            encoding="ascii",
        )
        run_openroad_tcl(tcl_path, cpus=cpus, memory=memory)
        simplify_macro_lef_for_parent(lef)
        widths = [int(v) for v in spec["widths"]]  # type: ignore[index]
        networks = int(artifact.get("networks", 1))
        final_bits = q_bus_bits(widths[-1] * networks) if str(role) == "value" else None
        prune_role_macro_lef_pins_for_parent(lef, str(role), final_bits)
        exported += 1
    role_manifest["missing_lef_roles"] = missing
    role_manifest["status"] = "role_macro_inputs_staged" if not missing else "role_macro_inputs_staged_needs_lef_export"
    role_manifest["last_lef_export"] = {
        "exported_or_existing": exported,
        "missing_lefs": missing,
    }
    return role_manifest

def write_role_blackboxes(
    *,
    rtl_dir: Path,
    blocks: list[tuple[str, str, dict[str, object]]],
    role_manifest: dict[str, object] | None = None,
    out_path: Path,
) -> Path:
    chunks = ["/// sta-blackbox", "`timescale 1ns/1ps", "`default_nettype none", ""]
    for role, block_module, manifest in blocks:
        macro_module = block_module
        if role_manifest is not None:
            roles = role_manifest.get("roles", {})
            if isinstance(roles, dict):
                spec = roles.get(role)
                if isinstance(spec, dict):
                    artifact = spec.get("artifact")
                    if isinstance(artifact, dict):
                        macro_module = str(artifact.get("module", block_module))
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        max_width = max(widths)
        net_addr_w = clog2_width(networks)
        layer_addr_w = clog2_width(len(widths))
        idx_addr_w = clog2_width(max_width)
        final_bits = q_bus_bits(widths[-1] * networks)
        ports = [
            "    input  logic clk",
            "    input  logic rst_n",
            "    input  logic state_reset_i",
            "    input  logic tick_i",
            "    input  logic learn_enable_i",
            "    input  logic signed [13:0] alpha_q_i",
            "    input  logic signed [13:0] gamma_q_i",
            "    input  logic load_x_i",
            f"    input  logic [{net_addr_w - 1}:0] load_network_i",
            f"    input  logic [{layer_addr_w - 1}:0] load_layer_i",
            f"    input  logic [{idx_addr_w - 1}:0] load_index_i",
            "    input  logic signed [13:0] load_value_q_i",
            "    output logic tick_o",
        ]
        if role in {"encoder", "decoder", "transition", "policy"}:
            ports.extend(
                [
                    f"    input  logic [{idx_addr_w - 1}:0] read_index_i",
                    "    output logic signed [13:0] read_value_q_o",
                ]
            )
        elif role == "value":
            ports.append(f"    output logic signed [{final_bits - 1}:0] final_x_flat_q_o")
        chunks.extend(
            [
                "(* blackbox *)",
                f"module {macro_module} #(",
                "    parameter int ACT_KIND = 1",
                ") (",
                ",\n".join(ports),
                ");",
                "endmodule",
                "",
            ]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(chunks), encoding="ascii")
    return out_path

def write_serial_role_access_parent(
    *,
    module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    out_path: Path,
) -> None:
    """Write a narrow physical parent that serially accesses one role at a time."""
    role_sel_w = clog2_width(max(len(blocks), 1))
    max_idx_w = 1
    role_dims: dict[str, dict[str, int]] = {}
    for role, _block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        role_dims[role] = {
            "networks": networks,
            "layers": len(widths),
            "max_width": max(widths),
            "final_width": widths[-1],
        }
        max_idx_w = max(max_idx_w, clog2_width(max(widths)))

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        f"    input  logic [{role_sel_w - 1}:0] role_sel_i,",
        "    input  logic role_tick_i,",
        "    input  logic role_load_x_i,",
        "    input  logic role_load_network_i,",
        "    input  logic [1:0] role_load_layer_i,",
        f"    input  logic [{max_idx_w - 1}:0] role_load_index_i,",
        "    input  logic signed [13:0] role_load_value_q_i,",
        f"    input  logic [{max_idx_w - 1}:0] role_read_index_i,",
        "    output logic role_tick_o,",
        "    output logic signed [13:0] role_read_value_q_o",
        ");",
        "",
    ]

    for idx, (role, block_module, manifest) in enumerate(blocks):
        dims = role_dims[role]
        net_w = clog2_width(dims["networks"])
        layer_w = clog2_width(dims["layers"])
        idx_w = clog2_width(dims["max_width"])
        lines.extend(
            [
                f"  localparam logic [{role_sel_w - 1}:0] ROLE_{role.upper()} = {role_sel_w}'d{idx};",
                f"  logic {role}_selected;",
                f"  logic {role}_tick_o;",
                f"  assign {role}_selected = (role_sel_i == ROLE_{role.upper()});",
            ]
        )
        if role in {"encoder", "decoder", "transition", "policy"}:
            lines.append(f"  logic signed [13:0] {role}_read_value_q;")
        if role == "value":
            final_bits = q_bus_bits(dims["final_width"] * dims["networks"])
            lines.append(f"  logic signed [{final_bits - 1}:0] {role}_final_x_flat_q;")
        lines.extend(
            [
                "",
                f"  {block_module} u_{role} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                f"    .tick_i(role_tick_i && {role}_selected),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                f"    .load_x_i(role_load_x_i && {role}_selected),",
                f"    .load_network_i({net_w}'(role_load_network_i)),",
                f"    .load_layer_i({layer_w}'(role_load_layer_i)),",
                f"    .load_index_i({idx_w}'(role_load_index_i)),",
                "    .load_value_q_i(role_load_value_q_i),",
                f"    .tick_o({role}_tick_o)" + ("," if role in {"encoder", "decoder", "transition", "policy", "value"} else ""),
            ]
        )
        if role in {"encoder", "decoder", "transition", "policy"}:
            lines.extend(
                [
                    f"    .read_index_i({idx_w}'(role_read_index_i)),",
                    f"    .read_value_q_o({role}_read_value_q)",
                ]
            )
        elif role == "value":
            lines.append(f"    .final_x_flat_q_o({role}_final_x_flat_q)")
        lines.extend(["  );", ""])

    lines.extend(
        [
            "  always_comb begin",
            "    role_tick_o = 1'b0;",
            "    role_read_value_q_o = 14'sd0;",
            "    unique case (role_sel_i)",
        ]
    )
    for idx, (role, _block_module, _manifest) in enumerate(blocks):
        lines.append(f"      {role_sel_w}'d{idx}: begin")
        lines.append(f"        role_tick_o = {role}_tick_o;")
        if role in {"encoder", "decoder", "transition", "policy"}:
            lines.append(f"        role_read_value_q_o = {role}_read_value_q;")
        elif role == "value":
            lines.append(f"        role_read_value_q_o = {role}_final_x_flat_q[13:0];")
        lines.append("      end")
    lines.extend(
        [
            "      default: begin",
            "      end",
            "    endcase",
            "  end",
            "",
            "endmodule",
            "`default_nettype wire",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="ascii")

def role_port_widths(manifest: dict[str, object]) -> tuple[int, int, int]:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    return clog2_width(networks), clog2_width(len(widths)), clog2_width(max(widths))

def write_role_local_access_parent(
    *,
    module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    out_path: Path,
) -> None:
    """Write a physical parent with one external access port group per role."""
    ports = [
        "    input  logic clk",
        "    input  logic rst_n",
    ]
    role_dims: dict[str, tuple[int, int, int, int]] = {}
    for role, _block_module, manifest in blocks:
        net_w, layer_w, idx_w = role_port_widths(manifest)
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        final_bits = q_bus_bits(widths[-1] * int(manifest["networks"]))
        role_dims[role] = (net_w, layer_w, idx_w, final_bits)
        ports.extend(
            [
                f"    input  logic {role}_state_reset_i",
                f"    input  logic {role}_tick_i",
                f"    input  logic {role}_learn_enable_i",
                f"    input  logic signed [13:0] {role}_alpha_q_i",
                f"    input  logic signed [13:0] {role}_gamma_q_i",
                f"    input  logic {role}_load_x_i",
                f"    input  logic [{net_w - 1}:0] {role}_load_network_i",
                f"    input  logic [{layer_w - 1}:0] {role}_load_layer_i",
                f"    input  logic [{idx_w - 1}:0] {role}_load_index_i",
                f"    input  logic signed [13:0] {role}_load_value_q_i",
                f"    output logic {role}_tick_o",
            ]
        )
        if role in {"encoder", "decoder", "transition", "policy"}:
            ports.extend(
                [
                    f"    input  logic [{idx_w - 1}:0] {role}_read_index_i",
                    f"    output logic signed [13:0] {role}_read_value_q_o",
                ]
            )
        elif role == "value":
            ports.append(f"    output logic signed [{final_bits - 1}:0] {role}_final_x_flat_q_o")

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        ",\n".join(ports),
        ");",
        "",
    ]
    for role, block_module, _manifest in blocks:
        _net_w, _layer_w, _idx_w, _final_bits = role_dims[role]
        lines.extend(
            [
                f"  {block_module} u_{role} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                f"    .state_reset_i({role}_state_reset_i),",
                f"    .tick_i({role}_tick_i),",
                f"    .learn_enable_i({role}_learn_enable_i),",
                f"    .alpha_q_i({role}_alpha_q_i),",
                f"    .gamma_q_i({role}_gamma_q_i),",
                f"    .load_x_i({role}_load_x_i),",
                f"    .load_network_i({role}_load_network_i),",
                f"    .load_layer_i({role}_load_layer_i),",
                f"    .load_index_i({role}_load_index_i),",
                f"    .load_value_q_i({role}_load_value_q_i),",
                f"    .tick_o({role}_tick_o)" + ("," if role in {"encoder", "decoder", "transition", "policy", "value"} else ""),
            ]
        )
        if role in {"encoder", "decoder", "transition", "policy"}:
            lines.extend(
                [
                    f"    .read_index_i({role}_read_index_i),",
                    f"    .read_value_q_o({role}_read_value_q_o)",
                ]
            )
        elif role == "value":
            lines.append(f"    .final_x_flat_q_o({role}_final_x_flat_q_o)")
        lines.extend(["  );", ""])
    lines.extend(["endmodule", "`default_nettype wire", ""])
    out_path.write_text("\n".join(lines), encoding="ascii")

def write_serial_role_access_parent_pin_order(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=2.0",
                "clk",
                "rst_n",
                "state_reset_i",
                "learn_enable_i",
                "alpha_q_i.*",
                "gamma_q_i.*",
                "role_sel_i.*",
                "role_tick_i",
                "role_load_x_i",
                "role_load_network_i",
                "role_load_layer_i.*",
                "role_load_index_i.*",
                "role_load_value_q_i.*",
                "role_read_index_i.*",
                "",
                "#E",
                "@min_distance=2.0",
                "role_tick_o",
                "role_read_value_q_o.*",
                "",
            ]
        ),
        encoding="ascii",
    )

def write_role_local_access_parent_pin_order(path: Path, blocks: list[tuple[str, str, dict[str, object]]]) -> None:
    groups: dict[str, list[str]] = {"#S": ["clk", "rst_n"], "#N": [], "#W": [], "#E": []}
    side_by_role = {
        "transition": "#S",
        "encoder": "#S",
        "decoder": "#N",
        "policy": "#N",
        "value": "#E",
    }
    for role, _block_module, _manifest in blocks:
        pins = [
            f"{role}_state_reset_i",
            f"{role}_tick_i",
            f"{role}_learn_enable_i",
            f"{role}_alpha_q_i.*",
            f"{role}_gamma_q_i.*",
            f"{role}_load_x_i",
            f"{role}_load_network_i.*",
            f"{role}_load_layer_i.*",
            f"{role}_load_index_i.*",
            f"{role}_load_value_q_i.*",
            f"{role}_tick_o",
        ]
        if role in {"encoder", "decoder", "transition", "policy"}:
            pins.extend([f"{role}_read_index_i.*", f"{role}_read_value_q_o.*"])
        elif role == "value":
            pins.append(f"{role}_final_x_flat_q_o.*")
        groups[side_by_role.get(role, "#S")].extend(pins)

    lines: list[str] = []
    for side in ("#S", "#N", "#W", "#E"):
        if not groups[side]:
            continue
        lines.extend([side, "@min_distance=2.0", *groups[side], ""])
    path.write_text("\n".join(lines), encoding="ascii")

def write_role_macro_placement_cfg(
    *,
    path: Path,
    role_manifest: dict[str, object],
    blocks: list[tuple[str, str, dict[str, object]]],
    channel: int = 3000,
    margin: int = 1000,
    outer_io: bool = False,
) -> tuple[str, str]:
    def role_macro_size(role: str) -> tuple[float, float]:
        roles = role_manifest.get("roles", {})
        if isinstance(roles, dict):
            spec = roles.get(role)
            if isinstance(spec, dict):
                artifact = spec.get("artifact")
                if isinstance(artifact, dict):
                    lef = artifact.get("lef")
                    if lef is not None:
                        text = Path(str(lef)).read_text(encoding="ascii", errors="ignore")
                        match = re.search(r"\bSIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", text)
                        if match:
                            return float(match.group(1)), float(match.group(2))
        return 1000.0, 1000.0

    lines = []
    positions = {
        "transition": (0, 0),
        "encoder": (1, 0),
        "decoder": (0, 1),
        "policy": (1, 1),
        "value": (2, 1),
    }
    max_col = 0
    max_row = 0
    role_sizes: dict[str, tuple[float, float]] = {}
    for idx, (role, _block_module, _manifest) in enumerate(blocks):
        col, row = positions.get(role, (idx % 3, idx // 3))
        max_col = max(max_col, col)
        max_row = max(max_row, row)
        role_sizes[role] = role_macro_size(role)

    col_widths = [0.0 for _ in range(max_col + 1)]
    row_heights = [0.0 for _ in range(max_row + 1)]
    for idx, (role, _block_module, _manifest) in enumerate(blocks):
        col, row = positions.get(role, (idx % 3, idx // 3))
        width, height = role_sizes[role]
        col_widths[col] = max(col_widths[col], width)
        row_heights[row] = max(row_heights[row], height)

    x_offsets = [float(margin)]
    for width in col_widths[:-1]:
        x_offsets.append(x_offsets[-1] + width + channel)
    y_offsets = [float(margin)]
    for height in row_heights[:-1]:
        y_offsets.append(y_offsets[-1] + height + channel)

    for idx, (role, _block_module, _manifest) in enumerate(blocks):
        col, row = positions.get(role, (idx % 3, idx // 3))
        x = int(math.ceil(x_offsets[col]))
        y = int(math.ceil(y_offsets[row]))
        orient = ("N" if row == 0 else "FS") if outer_io else ("FS" if row == 0 else "N")
        lines.append(f"u_{role} {x} {y} {orient}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    die_w = int(math.ceil(margin * 2 + sum(col_widths) + channel * max_col))
    die_h = int(math.ceil(margin * 2 + sum(row_heights) + channel * max_row))
    core_margin = max(100, margin // 2)
    return f"0 0 {die_w} {die_h}", f"{core_margin} {core_margin} {die_w - core_margin} {die_h - core_margin}"

def prepare_role_macro_parent_openlane(
    *,
    work_dir: Path,
    module: str,
    rtl_dir: Path,
    engine_sv: Path,
    blocks: list[tuple[str, str, dict[str, object]]],
    role_manifest: dict[str, object],
    total_neurons: int,
    total_edges: int,
    clock_period: float,
    rtl_style: str,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    core_util: int,
    placement_density: float | None,
    role_local_parent: bool = False,
) -> None:
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    copied_engine = src_dir / engine_sv.name
    roles = role_manifest["roles"]
    assert isinstance(roles, dict)
    parent_blocks: list[tuple[str, str, dict[str, object]]] = []
    for role, block_module, _manifest in blocks:
        spec = roles[role]
        assert isinstance(spec, dict)
        artifact = spec["artifact"]
        assert isinstance(artifact, dict)
        macro_module = str(artifact["module"])
        parent_blocks.append((role, macro_module, _manifest))
    if role_local_parent:
        write_role_local_access_parent(module=module, blocks=parent_blocks, out_path=copied_engine)
    else:
        write_serial_role_access_parent(module=module, blocks=parent_blocks, out_path=copied_engine)
    blackboxes = write_role_blackboxes(rtl_dir=rtl_dir, blocks=blocks, role_manifest=role_manifest, out_path=src_dir / f"{module}_role_blackboxes.sv")
    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    cmd = [str(DEFAULT_SV2V), f"-I{src_dir}", f"--top={module}", str(copied_engine)]
    with raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)
    lowered, rewrites = rewrite_sv2v_for_yosys(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    bb_raw_v = src_dir / f"{module}_role_blackboxes.sv2v.raw.v"
    bb_lowered_v = src_dir / f"{module}_role_blackboxes.sv2v.yosys.v"
    with bb_raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run([str(DEFAULT_SV2V), str(blackboxes)], check=True, stdout=handle)
    bb_lowered_v.write_text("/// sta-blackbox\n" + bb_raw_v.read_text(encoding="utf-8"), encoding="utf-8")

    lefs = []
    gds_files = []
    for role, _block_module, _manifest in blocks:
        spec = roles[role]
        assert isinstance(spec, dict)
        artifact = spec["artifact"]
        assert isinstance(artifact, dict)
        lef = Path(str(artifact["lef"]))
        gds = Path(str(artifact["gds"]))
        if not lef.exists():
            raise ValueError(f"missing role LEF for {role}: {lef}")
        if not gds.exists():
            raise ValueError(f"missing role GDS for {role}: {gds}")
        lefs.append(lef)
        gds_files.append(gds)

    macro_placement = work_dir / "macro_placement.cfg"
    die_area, core_area = write_role_macro_placement_cfg(path=macro_placement, role_manifest=role_manifest, blocks=blocks, outer_io=role_local_parent)
    pin_order = work_dir / "pin_order.cfg"
    if role_local_parent:
        write_role_local_access_parent_pin_order(pin_order, blocks)
    else:
        write_serial_role_access_parent_pin_order(pin_order)
    write_openlane_config(work_dir=work_dir, module=module, verilog_files=[lowered_v], pin_order=pin_order, die_area=die_area, core_area=core_area, density=0.25, clock_period=clock_period, core_util=core_util, heuristic_diodes=heuristic_diodes, diode_on_ports=diode_on_ports, grt_ant_iters=grt_ant_iters, grt_ant_margin=grt_ant_margin, placement_density=placement_density, extra_lefs=lefs, extra_gds_files=gds_files, verilog_blackboxes=[bb_lowered_v], macro_placement_cfg=macro_placement, extra_config={
            "PL_TARGET_DENSITY": placement_density if placement_density is not None else 0.25,
            "PL_BASIC_PLACEMENT": 1,
            "PL_ROUTABILITY_DRIVEN": 0,
            "GRT_ADJUSTMENT": 0.0,
            "GRT_OVERFLOW_ITERS": 20,
            "DRT_OPT_ITERS": 96,
            "FP_PDN_ENABLE_MACROS_GRID": 0,
            "FP_PDN_CHECK_NODES": 0,
            "PL_MACRO_HALO": "0 0",
            "MAX_FANOUT_CONSTRAINT": 16,
            "RUN_TAP_DECAP_INSERTION": 0,
            "GRT_REPAIR_ANTENNAS": grt_ant_iters > 0,
            "RUN_CTS": not role_local_parent,
            "RT_MIN_LAYER": "met4" if role_local_parent else "met1",
            "DRT_MIN_LAYER": "met4" if role_local_parent else "met1",
        })
    (work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "kind": "role_macro_engine_parent",
                "rtl_style": rtl_style,
                "role_modules": [block_module for _role, block_module, _manifest in blocks],
                "logical_neurons_total": total_neurons,
                "active_edges_total": total_edges,
                "engine_sv": str(engine_sv),
                "lowered_verilog": str(lowered_v),
                "blackbox_verilog": str(bb_lowered_v),
                "extra_lefs": [str(path) for path in lefs],
                "extra_gds_files": [str(path) for path in gds_files],
                "macro_placement_cfg": str(macro_placement),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
                "role_local_parent": role_local_parent,
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )

def engine_floorplan(total_neurons: int, total_edges: int) -> tuple[str, str, float]:
    if total_neurons <= 100 and total_edges <= 400:
        return "0 0 7000 5500", "150 150 6850 5350", 0.08
    return "0 0 10000 8000", "200 200 9800 7800", 0.06

def block_floorplan(total_neurons: int, total_edges: int) -> tuple[str, str, float]:
    if total_neurons <= 16 and total_edges <= 64:
        return "0 0 7000 5500", "150 150 6850 5350", 0.12
    if total_neurons <= 32 and total_edges <= 128:
        return "0 0 900 700", "40 40 860 660", 0.16
    return engine_floorplan(total_neurons, total_edges)

def write_openlane_config(
    *,
    work_dir: Path,
    module: str,
    verilog_files: list[Path],
    pin_order: Path,
    die_area: str,
    core_area: str,
    density: float,
    clock_period: float,
    core_util: int,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    placement_density: float | None,
    extra_lefs: list[Path] | None = None,
    extra_gds_files: list[Path] | None = None,
    verilog_blackboxes: list[Path] | None = None,
    macro_placement_cfg: Path | None = None,
    extra_config: dict[str, object] | None = None,
    run_signoff: bool = False,
) -> None:
    if placement_density is not None:
        density = placement_density

    def abs_text(path: Path) -> str:
        return str(path if path.is_absolute() else ROOT / path)

    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [abs_text(path) for path in verilog_files],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": clock_period,
        "FP_PIN_ORDER_CFG": abs_text(pin_order),
        "FP_IO_HLAYER": "met5",
        "FP_IO_VLAYER": "met4",
        "FP_SIZING": "absolute",
        "DIE_AREA": die_area,
        "CORE_AREA": core_area,
        "FP_CORE_UTIL": core_util,
        "PL_TARGET_DENSITY": density,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "SYNTH_SHARE_RESOURCES": False,
        "SYNTH_STRATEGY": "AREA 3",
        "RUN_KLAYOUT_XOR": run_signoff,
        "RUN_KLAYOUT_DRC": run_signoff,
        "RUN_IRDROP_REPORT": False,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": run_signoff,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS": run_signoff,
        "PL_RESIZER_MAX_SLEW_MARGIN": 35 if run_signoff else 20,
        "PL_RESIZER_MAX_CAP_MARGIN": 20,
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": run_signoff,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": run_signoff,
        "GLB_RESIZER_MAX_SLEW_MARGIN": 20 if run_signoff else 10,
        "GLB_RESIZER_MAX_CAP_MARGIN": 10,
        "QUIT_ON_SYNTH_CHECKS": False,
        "QUIT_ON_TIMING_VIOLATIONS": False,
        "QUIT_ON_HOLD_VIOLATIONS": False,
        "QUIT_ON_SETUP_VIOLATIONS": False,
        "QUIT_ON_MAGIC_DRC": run_signoff,
        "QUIT_ON_LVS_ERROR": run_signoff,
        "QUIT_ON_TR_DRC": run_signoff,
        "QUIT_ON_KLAYOUT_DRC": run_signoff,
        "QUIT_ON_UNMAPPED_CELLS": 0,
        "STA_REPORT_POWER": run_signoff,
        "STA_WRITE_LIB": False,
        "CTS_REPORT_TIMING": run_signoff,
        "RT_MAX_LAYER": "met5",
        "DRT_MAX_LAYER": "met5",
        "DRT_OPT_ITERS": 32 if run_signoff else 8,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_ADJUSTMENT": 0.20 if run_signoff else 0.30,
        "GRT_REPAIR_ANTENNAS": grt_ant_iters > 0,
        "GRT_ANT_ITERS": grt_ant_iters,
        "GRT_ANT_MARGIN": grt_ant_margin,
        "GRT_MAX_DIODE_INS_ITERS": grt_ant_iters,
        "RUN_HEURISTIC_DIODE_INSERTION": heuristic_diodes,
        "HEURISTIC_ANTENNA_THRESHOLD": 90,
        "HEURISTIC_ANTENNA_INSERTION_MODE": "balanced",
        "DIODE_ON_PORTS": diode_on_ports,
        # Fanout is a design constraint, not a foundry signoff rule.  The
        # serial local update lane has deliberate control fanouts up to 64;
        # keep them bounded without forcing unnecessary buffer trees.
        "MAX_FANOUT_CONSTRAINT": 64 if run_signoff else 10,
        "RUN_FILL_INSERTION": run_signoff,
        "ROUTING_CORES": 4,
        "RUN_MAGIC": run_signoff,
        "RUN_MAGIC_DRC": run_signoff,
        "RUN_LVS": run_signoff,
        "RUN_SPEF_EXTRACTION": run_signoff,
        "MAGIC_EXT_USE_GDS": run_signoff,
        "LVS_CONNECT_BY_LABEL": 1 if run_signoff else 0,
    }
    if extra_lefs:
        config["EXTRA_LEFS"] = [abs_text(path) for path in extra_lefs]
    if extra_gds_files:
        config["EXTRA_GDS_FILES"] = [abs_text(path) for path in extra_gds_files]
    if verilog_blackboxes:
        config["VERILOG_FILES_BLACKBOX"] = [abs_text(path) for path in verilog_blackboxes]
    if macro_placement_cfg is not None:
        config["MACRO_PLACEMENT_CFG"] = abs_text(macro_placement_cfg)
    if extra_config:
        config.update(extra_config)
    (work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")

def write_role_parent_pin_order(path: Path, *, role: str, emit_final: bool) -> None:
    east_pins = ["tick_o"]
    west_extra = []
    if role in {"encoder", "decoder", "transition", "policy"}:
        west_extra.append("read_index_i.*")
        east_pins.append("read_value_q_o.*")
    if emit_final:
        east_pins.append("final_x_flat_q_o.*")
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=2.0",
                "clk",
                "rst_n",
                "state_reset_i",
                "tick_i",
                "learn_enable_i",
                "alpha_q_i.*",
                "gamma_q_i.*",
                "load_x_i",
                "load_network_i.*",
                "load_layer_i.*",
                "load_index_i.*",
                "load_value_q_i.*",
                *west_extra,
                "",
                "#E",
                "@min_distance=2.0",
                *east_pins,
                "",
            ]
        ),
        encoding="ascii",
    )

def write_slim_role_wrapper(
    path: Path,
    *,
    module: str,
    core_module: str,
    role: str,
    manifest: dict[str, object],
    serial_final_readout: bool = False,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(len(widths))
    idx_addr_w = clog2_width(max_width)
    final_bits = q_bus_bits(networks * widths[-1])
    emit_final = role in {"policy", "value"} and not (serial_final_readout and role == "policy")
    emit_readout = serial_final_readout
    core_final_bits = final_bits if emit_final else 1
    core_final_conn = "core_final_x_flat_q" if emit_final else "core_final_dummy_q"
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    output logic tick_o" + ("," if emit_final or emit_readout else ""),
    ]
    if emit_readout:
        lines.extend(
            [
                f"    input  logic [{idx_addr_w - 1}:0] read_index_i,",
                "    output logic signed [13:0] read_value_q_o",
            ]
        )
    if emit_final:
        lines.append(f"    output logic signed [{final_bits - 1}:0] final_x_flat_q_o")
    lines.extend(
        [
            ");",
            "",
            f"  logic signed [{core_final_bits - 1}:0] core_final_x_flat_q;",
            "  logic signed [13:0] core_final_dummy_q;",
            "",
            f"  {core_module} #(.ACT_KIND(ACT_KIND)) u_core (",
            "    .clk(clk),",
            "    .rst_n(rst_n),",
            "    .state_reset_i(state_reset_i),",
            "    .tick_i(tick_i),",
            "    .learn_enable_i(learn_enable_i),",
            "    .alpha_q_i(alpha_q_i),",
            "    .gamma_q_i(gamma_q_i),",
            "    .load_x_i(load_x_i),",
            "    .load_network_i(load_network_i),",
            "    .load_layer_i(load_layer_i),",
            "    .load_index_i(load_index_i),",
            "    .load_value_q_i(load_value_q_i),",
            "    .tick_o(tick_o),",
            f"    .final_x_flat_q_o({core_final_conn})" + ("," if emit_readout else ""),
            *(
                [
                    "    .final_read_index_i(read_index_i),",
                    "    .final_read_value_q_o(read_value_q_o)",
                ]
                if emit_readout
                else []
            ),
            "  );",
        ]
    )
    if emit_final:
        lines.append(f"  assign final_x_flat_q_o = core_final_x_flat_q[{final_bits - 1}:0];")
    lines.extend(["endmodule", "", "`default_nettype wire"])
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

def prepare_block_openlane(
    *,
    work_dir: Path,
    module: str,
    block_sv: Path,
    support_sv: list[Path] | None = None,
    role_name: str,
    manifest: dict[str, object],
    clock_period: float,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    core_util: int,
    placement_density: float | None,
    extra_config: dict[str, object] | None = None,
) -> None:
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    copied_sources = []
    if support_sv is not None:
        for src in support_sv:
            dst = src_dir / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied_sources.append(dst)
    copied = src_dir / block_sv.name
    if block_sv.resolve() != copied.resolve():
        shutil.copy2(block_sv, copied)
    copied_sources.append(copied)
    pkg = block_sv.with_name(block_sv.stem + "_pkg.sv")
    if pkg.exists():
        dst = src_dir / pkg.name
        shutil.copy2(pkg, dst)
        copied_sources.insert(0, dst)
    core_module = f"{module}_core"
    original_text = copied.read_text(encoding="ascii")
    original_text = re.sub(rf"\bmodule\s+{re.escape(module)}\b", f"module {core_module}", original_text, count=1)
    core_path = src_dir / f"{core_module}.sv"
    core_path.write_text(original_text, encoding="ascii")
    copied.unlink()
    wrapper_path = src_dir / f"{module}.sv"
    write_slim_role_wrapper(wrapper_path, module=module, core_module=core_module, role=role_name, manifest=manifest)
    copied_sources = [src for src in copied_sources if src != copied]
    copied_sources.append(core_path)
    copied_sources.append(wrapper_path)

    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    cmd = [str(DEFAULT_SV2V), f"-I{src_dir}", f"--top={module}", *[str(src) for src in copied_sources]]
    with raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)
    lowered, rewrites = rewrite_sv2v_for_yosys(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    pin_order = work_dir / "pin_order.cfg"
    write_role_parent_pin_order(pin_order, role=role_name, emit_final=role_name in {"policy", "value"})
    total_neurons = int(manifest["logical_neurons_total"])
    total_edges = int(manifest["active_edges_per_network"]) * int(manifest["networks"])
    die_area, core_area, density = block_floorplan(total_neurons, total_edges)
    write_openlane_config(work_dir=work_dir, module=module, verilog_files=[lowered_v], pin_order=pin_order, die_area=die_area, core_area=core_area, density=density, clock_period=clock_period, core_util=core_util, heuristic_diodes=heuristic_diodes, diode_on_ports=diode_on_ports, grt_ant_iters=grt_ant_iters, grt_ant_margin=grt_ant_margin, placement_density=placement_density, extra_config=extra_config)
    (work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "kind": "role_macro_local_q4_10",
                "logical_neurons_total": total_neurons,
                "active_edges_total": total_edges,
                "source_sv": str(block_sv),
                "support_sv": [str(path) for path in support_sv or []],
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )


def prepare_plain_openlane(
    *,
    work_dir: Path,
    module: str,
    sources: list[Path],
    pin_order_lines: list[str],
    clock_period: float = 100.0,
    die_area: str = "0 0 600 600",
    core_area: str = "20 20 580 580",
    density: float = 0.35,
    core_util: int = 30,
    heuristic_diodes: bool = False,
    diode_on_ports: str = "none",
    run_signoff: bool = False,
    extra_lefs: list[Path] | None = None,
    extra_gds_files: list[Path] | None = None,
    verilog_blackboxes: list[Path] | None = None,
    macro_placement_cfg: Path | None = None,
    extra_config: dict[str, object] | None = None,
) -> None:
    """Prepare an ordinary synthesizable RTL block for the repository OpenLane flow."""
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    copied_sources: list[Path] = []
    for source in sources:
        destination = src_dir / source.name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        copied_sources.append(destination)
    lowered = src_dir / f"{module}.sv2v.yosys.v"
    command = [str(DEFAULT_SV2V), f"-I{src_dir}", f"--top={module}", *[str(path) for path in copied_sources]]
    with lowered.open("w", encoding="utf-8") as handle:
        subprocess.run(command, check=True, stdout=handle)
    pin_order = work_dir / "pin_order.cfg"
    pin_order.write_text("\n".join(pin_order_lines) + "\n", encoding="ascii")
    write_openlane_config(
        work_dir=work_dir,
        module=module,
        verilog_files=[lowered],
        pin_order=pin_order,
        die_area=die_area,
        core_area=core_area,
        density=density,
        clock_period=clock_period,
        core_util=core_util,
        heuristic_diodes=heuristic_diodes,
        diode_on_ports=diode_on_ports,
        grt_ant_iters=32 if run_signoff else 8,
        # OpenROAD requires a margin strictly below 100 percent.
        grt_ant_margin=20 if run_signoff else 10,
        placement_density=None,
        extra_lefs=extra_lefs,
        extra_gds_files=extra_gds_files,
        verilog_blackboxes=verilog_blackboxes,
        macro_placement_cfg=macro_placement_cfg,
        extra_config=extra_config,
        run_signoff=run_signoff,
    )
    (work_dir / "manifest.json").write_text(
        json.dumps({
            "design_name": module,
            "kind": "canonical_local_physical_cell",
            "sources": [str(path) for path in sources],
            "lowered_verilog": str(lowered),
            "status": "prepared",
        }, indent=2) + "\n",
        encoding="ascii",
    )



def run_openlane_docker(
    *,
    work_dir: Path,
    run_tag: str,
    cpus: int,
    memory: str,
    timeout_min: int | None,
    allow_failure: bool = False,
) -> bool:
    work_dir = work_dir if work_dir.is_absolute() else ROOT / work_dir
    openlane_root = os.environ.get("OPENLANE_ROOT", "/home/gregoryv/Documents/mortalcomputer/OpenLane")
    pdk_root = os.environ.get("PDK_ROOT", "/home/gregoryv/.ciel")
    pdk = os.environ.get("PDK", "sky130A")
    image = os.environ.get("OPENLANE_IMAGE", "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64")
    container = f"ol_{run_tag}_{os.getpid()}"
    cmd = ["docker", "run", "--rm", "--name", container, "--memory", memory, "--cpus", str(cpus), "-v", "/tmp:/tmp", "-v", f"{ROOT}:{ROOT}", "-v", f"{pdk_root}:{pdk_root}", "-v", f"{openlane_root}:/openlane", "-e", f"PWD={ROOT}", "-e", f"PDK_ROOT={pdk_root}", "-e", f"PDK={pdk}", image, "/openlane/flow.tcl", "-design", str(work_dir), "-tag", run_tag, "-overwrite"]
    print("+ " + " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd=ROOT, check=True, timeout=None if timeout_min is None else timeout_min * 60)
        config_path = work_dir / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("RUN_MAGIC_DRC") and config.get("RUN_LVS"):
                run_dir = work_dir / "runs" / run_tag
                signoff = audit_openlane_signoff(run_dir)
                audit_path = run_dir / "signoff_audit.json"
                try:
                    audit_path.write_text(
                        json.dumps(signoff, indent=2) + "\n", encoding="ascii"
                    )
                except PermissionError:
                    audit_path = work_dir / f"{run_tag}.signoff_audit.json"
                    audit_path.write_text(
                        json.dumps(signoff, indent=2) + "\n", encoding="ascii"
                    )
                signoff["audit_path"] = str(audit_path)
                print(json.dumps(signoff, indent=2), flush=True)
        return True
    except subprocess.CalledProcessError:
        if allow_failure:
            return False
        raise
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "rm", "-f", container], cwd=ROOT, check=False)
        raise SystemExit(f"OpenLane timed out after {timeout_min} minutes: {work_dir}") from exc


def audit_openlane_signoff(run_dir: Path) -> dict[str, object]:
    """Return conservative, machine-checkable physical signoff evidence."""
    metrics_path = run_dir / "reports" / "metrics.csv"
    if not metrics_path.exists():
        return {"status": "missing_metrics", "run_dir": str(run_dir)}
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        metrics = next(csv.DictReader(handle))

    def metric_int(name: str, missing: int = -1) -> int:
        value = metrics.get(name)
        if value in (None, ""):
            return missing
        return int(float(value))

    checks = sorted((run_dir / "reports" / "signoff").glob("*-rcx_sta.checks.rpt"))
    max_slew = max_cap = max_fanout = unconstrained_endpoints = -1
    if checks:
        text = checks[-1].read_text(encoding="utf-8", errors="replace")
        slew_match = re.search(r"max slew violation count\s+(\d+)", text)
        cap_match = re.search(r"max cap violation count\s+(\d+)", text)
        fanout_match = re.search(r"max fanout violation count\s+(\d+)", text)
        unconstrained_match = re.search(r"There are\s+(\d+)\s+unconstrained endpoints", text)
        max_slew = int(slew_match.group(1)) if slew_match else -1
        max_cap = int(cap_match.group(1)) if cap_match else -1
        max_fanout = int(fanout_match.group(1)) if fanout_match else -1
        unconstrained_endpoints = int(unconstrained_match.group(1)) if unconstrained_match else 0

    magic_drc = audit_hard_macro_drc(run_dir)

    gates = {
        "route_drc": metric_int("tritonRoute_violations"),
        "magic_drc_unwaived": int(magic_drc["unwaived_markers"]),
        "lvs": metric_int("lvs_total_errors"),
        "pin_antenna": metric_int("pin_antenna_violations"),
        "net_antenna": metric_int("net_antenna_violations"),
        "max_slew": max_slew,
        "max_cap": max_cap,
        "max_fanout": max_fanout,
        "unconstrained_endpoints": unconstrained_endpoints,
    }
    xor_reports = sorted((run_dir / "reports" / "signoff").glob("*-xor.rpt"))
    xor_differences = -1
    if xor_reports:
        match = re.search(
            r"Total XOR differences\s*=\s*(\d+)",
            xor_reports[-1].read_text(encoding="utf-8", errors="replace"),
        )
        xor_differences = int(match.group(1)) if match else -1
    gates["gds_xor"] = xor_differences
    nonzero = {name: count for name, count in gates.items() if count != 0}
    timing = {
        "wns_ns": float(metrics.get("spef_wns", "nan")),
        "tns_ns": float(metrics.get("spef_tns", "nan")),
        "critical_path_ns": float(metrics.get("critical_path_ns", "nan")),
        "clock_period_ns": float(metrics.get("CLOCK_PERIOD", "nan")),
    }
    clean_timing = timing["wns_ns"] >= 0.0 and timing["tns_ns"] >= 0.0
    return {
        "status": "signed_off" if not nonzero and clean_timing else "violations",
        "run_dir": str(run_dir),
        "gates": gates,
        "klayout_drc_metric": metric_int("klayout_violations"),
        "hard_macro_drc": magic_drc,
        "timing": timing,
        "nonzero_or_missing_gates": nonzero,
    }


def audit_hard_macro_drc(run_dir: Path) -> dict[str, object]:
    """Bound known SRAM-abstract markers without waiving top-level geometry."""
    report = run_dir / "reports" / "signoff" / "drc.rpt"
    work_dir = run_dir.parent.parent
    placement = work_dir / "macro_placement.cfg"
    config_path = work_dir / "config.json"
    if not report.exists() or not placement.exists() or not config_path.exists():
        return {
            "status": "missing_inputs",
            "total_markers": -1,
            "waived_hard_macro_markers": 0,
            "unwaived_markers": -1,
        }

    config = json.loads(config_path.read_text(encoding="utf-8"))
    lef_paths = [Path(path) for path in config.get("EXTRA_LEFS", [])]
    macro_sizes: dict[str, tuple[float, float]] = {}
    for lef_path in lef_paths:
        if not lef_path.exists():
            continue
        lef_text = lef_path.read_text(encoding="utf-8", errors="replace")
        macro_match = re.search(r"^MACRO\s+(\S+)", lef_text, re.M)
        size_match = re.search(r"^\s*SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", lef_text, re.M)
        if macro_match and size_match:
            macro_sizes[macro_match.group(1)] = (float(size_match.group(1)), float(size_match.group(2)))

    # This tile intentionally instantiates one hardened SRAM macro type.
    if len(macro_sizes) != 1:
        return {
            "status": "unsupported_macro_set",
            "total_markers": -1,
            "waived_hard_macro_markers": 0,
            "unwaived_markers": -1,
        }
    width, height = next(iter(macro_sizes.values()))
    rectangles = []
    for line in placement.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if len(fields) >= 3:
            x, y = float(fields[1]), float(fields[2])
            rectangles.append((fields[0], x, y, x + width, y + height))

    drc_text = report.read_text(encoding="utf-8", errors="replace")
    rule_sections = re.split(r"^-{8,}\s*$", drc_text, flags=re.M)
    current_rule = ""
    markers: list[tuple[str, float, float, float, float]] = []
    for section in rule_sections:
        section = section.strip()
        if not section or section.startswith("walker_") or section.startswith("[INFO]"):
            continue
        coords = re.findall(
            r"([0-9.]+)um\s+([0-9.]+)um\s+([0-9.]+)um\s+([0-9.]+)um",
            section,
        )
        if coords:
            markers.extend((current_rule, *(float(value) for value in coord)) for coord in coords)
        else:
            current_rule = section

    waived = []
    unwaived = []
    tolerance_um = 0.5
    for rule, x1, y1, x2, y2 in markers:
        owner = next(
            (
                name
                for name, mx1, my1, mx2, my2 in rectangles
                if x1 >= mx1 - tolerance_um
                and y1 >= my1 - tolerance_um
                and x2 <= mx2 + tolerance_um
                and y2 <= my2 + tolerance_um
            ),
            None,
        )
        marker = {"rule": rule, "bbox_um": [x1, y1, x2, y2], "macro": owner}
        if "met3.3d" in rule and owner is not None:
            waived.append(marker)
        else:
            unwaived.append(marker)

    return {
        "status": "bounded_hard_macro_markers" if markers and not unwaived else "clean" if not markers else "violations",
        "total_markers": len(markers),
        "waived_hard_macro_markers": len(waived),
        "unwaived_markers": len(unwaived),
        "waived_by_macro": dict(sorted((name, sum(item["macro"] == name for item in waived)) for name, *_ in rectangles)),
        "unwaived": unwaived,
    }

def parse_openlane_config_tcl(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("set ::env(") or '"' not in line:
            continue
        key = line.split("set ::env(", 1)[1].split(")", 1)[0]
        out[key] = line.split('"', 1)[1].rsplit('"', 1)[0]
    return out

def run_orfs_direct_droute_parent(
    *,
    work_dir: Path,
    run_tag: str,
    cpus: int,
    memory: str,
    timeout_min: int | None,
) -> Path:
    """Finish a clean parent global route with newer ORFS detailed routing."""
    work_dir = work_dir if work_dir.is_absolute() else ROOT / work_dir
    run_dir = work_dir / "runs" / run_tag
    config_tcl = run_dir / "config.tcl"
    route_dir = run_dir / "tmp" / "routing"
    merged_lef = run_dir / "tmp" / "merged.nom.lef"
    global_defs = sorted(route_dir.glob("*-global.def"))
    global_def = global_defs[-1] if global_defs else route_dir / "11-global.def"
    global_guide = global_def.with_suffix(".guide")
    for path in (config_tcl, merged_lef, global_def, global_guide):
        if not path.exists():
            raise SystemExit(f"missing ORFS direct-route input: {path}")

    routed_def = route_dir / "direct_orfs.def"
    routed_odb = route_dir / "direct_orfs.odb"
    routed_drc = route_dir / "direct_orfs.drc"
    direct_tcl = work_dir / "direct_orfs_droute.tcl"
    direct_tcl.write_text(
        "\n".join(
            [
                f'set run_dir "{run_dir}"',
                'read_lef "$run_dir/tmp/merged.nom.lef"',
                f'read_def "{global_def}"',
                f'read_guides "{global_guide}"',
                f"set_thread_count {cpus}",
                "set_routing_layers -signal met1-met5 -clock met1-met5",
                "detailed_route \\",
                '  -output_drc "$run_dir/tmp/routing/direct_orfs.drc" \\',
                "  -droute_end_iter 64 \\",
                "  -or_seed 42",
                'write_db "$run_dir/tmp/routing/direct_orfs.odb"',
                'write_def "$run_dir/tmp/routing/direct_orfs.def"',
                "",
            ]
        ),
        encoding="ascii",
    )
    pdk_root = os.environ.get("PDK_ROOT", "/home/gregoryv/.ciel")
    cmd = ["docker", "run", "--rm", "--memory", memory, "--cpus", str(cpus), "-v", "/tmp:/tmp", "-v", f"{ROOT}:{ROOT}", "-v", f"{pdk_root}:{pdk_root}", "--entrypoint", "/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad", os.environ.get("ORFS_IMAGE", "openroad/orfs:latest"), "-no_init", str(direct_tcl)]
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=None if timeout_min is None else timeout_min * 60)
    if not routed_def.exists() or not routed_odb.exists() or not routed_drc.exists():
        raise SystemExit("ORFS detailed route did not produce expected direct_orfs outputs")
    if routed_drc.read_text(encoding="utf-8").strip():
        raise SystemExit(f"ORFS detailed route produced DRC output: {routed_drc}")

    config = parse_openlane_config_tcl(config_tcl)
    signoff = run_dir / "results" / "signoff"
    signoff.mkdir(parents=True, exist_ok=True)
    gds = signoff / f"{config['DESIGN_NAME']}.direct_orfs.klayout.gds"
    openlane_root = os.environ.get("OPENLANE_ROOT", "/home/gregoryv/Documents/mortalcomputer/OpenLane")
    image = os.environ.get("OPENLANE_IMAGE", "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64")
    stream_cmd = ["docker", "run", "--rm", "-v", "/tmp:/tmp", "-v", f"{ROOT}:{ROOT}", "-v", f"{pdk_root}:{pdk_root}", "-v", f"{openlane_root}:/openlane", image, "python3", "/openlane/scripts/klayout/stream_out.py", "--output", str(gds), "--lyt", config["KLAYOUT_TECH"], "--lym", config["KLAYOUT_DEF_LAYER_MAP"], "--lyp", config["KLAYOUT_PROPERTIES"], "--top", config["DESIGN_NAME"], "--with-gds-file", config["GDS_FILES"]]
    for macro_gds in config.get("EXTRA_GDS_FILES", "").split():
        stream_cmd.extend(["--with-gds-file", macro_gds])
    stream_cmd.extend(["--input-lef", str(merged_lef), str(routed_def)])
    print("+ " + " ".join(stream_cmd), flush=True)
    subprocess.run(stream_cmd, cwd=ROOT, check=True, timeout=None if timeout_min is None else timeout_min * 60)
    if not gds.exists():
        raise SystemExit(f"ORFS stream-out did not produce GDS: {gds}")
    return gds


# Consolidated AVG tools.
avg_physical_flow_IMAGE = 'ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-arm64v8'

def avg_physical_signed_arrays(text):
    """Restore signed q_t array-element widening after sv2v packs array ports."""
    pattern=r'sv2v_cast_128_signed\(((?:gradients_o|weights_o)\[[^\]]+\])\)'
    fixed,count=re.subn(pattern,lambda match:'sv2v_cast_128_signed($signed('+match.group(1)+'))',text)
    if count not in (0,3):raise ValueError(f'Unexpected sv2v signed-array cast pattern count: {count}')
    return fixed,count


def avg_physical_neuron_prepare(output,clock_period_ns=400.,proof_root=None):
    from main_flow import emit_avg_rtl,avg_tile_bridge_Fixed
    generated=emit_avg_rtl();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'preparation.json').exists():raise FileExistsError('Preserve completed preparation')
    proof_root=Path(proof_root or ROOT/'runs/avg_serial_verification').resolve()
    proofs=[proof_root/'tile/tile_audit.json',proof_root/'converted_tile/tile_audit.json']
    for path in proofs:
        proof=json.loads(path.read_text())
        if not proof['passed'] or proof['fanin']!=8:raise ValueError('Expected verified eight-input serialized tile')
        for name in ('avg_fixed_pkg.sv','avg_neuron_tile.sv'):
            if proof['source_sha256'][name]!=hashlib.sha256((generated/name).read_bytes()).hexdigest():raise ValueError('Tile differs from verification')
    sources=output/'sources';sources.mkdir()
    for source in [generated/'avg_fixed_pkg.sv',generated/'avg_neuron_tile.sv',Path(__file__).resolve(),ROOT/'scripts/main_flow.py']:
        shutil.copyfile(source,sources/source.name)
    top='avg_serial_neuron';q=avg_tile_bridge_Fixed(40)
    wrapper=output/(top+'.sv')
    wrapper.write_text('''module avg_serial_neuron(
  input logic clk,rst_n,cfg_we,pre_we,forward_i,backward_i,error_i,learn_i,
  input logic[3:0]cfg_index,read_field,
  input avg_fixed_pkg::q_t cfg_value,error_target_i,slope_i,beta2_i,lr_i,epsilon_i,
  output logic done_o,output avg_fixed_pkg::wide_t read_data
);
  import avg_fixed_pkg::*;
  q_t pre[8],w[9],m[9],g[9],z,h,eh,ez,bp;wide_t v[9],back[8];
  always_ff @(posedge clk)begin
    if(!rst_n)begin for(integer i=0;i<8;i=i+1)pre[i]<=0;end
    else if(pre_we && cfg_index<8)pre[cfg_index]<=cfg_value;
  end
  avg_neuron_tile #(.FANIN(8)) neuron(.clk,.rst_n,.cfg_we,.cfg_index(integer'(cfg_index)),.cfg_value,
    .forward_i,.backward_i,.error_i,.learn_i,.pre_i(pre),.error_target_i,.slope_i,.beta2_i,.lr_i,.epsilon_i,
    .done_o,.z_o(z),.h_o(h),.eh_o(eh),.ez_o(ez),.back_o(back),.weights_o(w),.first_o(m),
    .second_o(v),.gradients_o(g),.beta_power_o(bp));
  always_comb begin
    read_data=0;
    case(read_field)
      0:if(cfg_index<9)read_data=wide_t'($signed(w[cfg_index]));
      1:if(cfg_index<9)read_data=wide_t'($signed(m[cfg_index]));
      2:if(cfg_index<9)read_data=v[cfg_index];
      3:if(cfg_index<9)read_data=wide_t'($signed(g[cfg_index]));
      4:if(cfg_index<8)read_data=back[cfg_index];
      5:read_data=wide_t'(z);6:read_data=wide_t'(h);
      7:read_data=wide_t'(eh);8:read_data=wide_t'(ez);9:read_data=wide_t'(bp);
      default:begin end
    endcase
  end
endmodule
''')
    converted=output/(top+'.v')
    command=['sv2v','--define=SYNTHESIS','--define=AVG_FRAC=40','--top='+top,str(sources/'avg_fixed_pkg.sv'),str(sources/'avg_neuron_tile.sv'),str(wrapper)]
    converted_run=subprocess.run(command,capture_output=True,text=True,timeout=60)
    (output/'sv2v.log').write_text(converted_run.stderr)
    if converted_run.returncode:raise RuntimeError('Tile sv2v conversion failed')
    converted.write_text(converted_run.stdout)
    manifest={'schema':'avg-serialized-neuron-preparation-v1','top':top,'topology':'neuron','neuron_instances':1,'parameters':9,
        'fanin':8,'fraction_bits':40,'clock_period_ns':clock_period_ns,'clock_note':'Input target; no measured timing closure',
        'converted_sha256':hashlib.sha256(converted.read_bytes()).hexdigest(),
        'source_sha256':{str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [wrapper,*sources.iterdir()]},
        'tile_verification_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in proofs},
        'wrapper_note':'Serial input loading and multiplexed state readout; area includes wrapper registers/muxes; runtime learning controls'}
    (output/'preparation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    config={'DESIGN_NAME':top,'VERILOG_FILES':[str(converted)],'CLOCK_PORT':'clk','CLOCK_PERIOD':clock_period_ns,
        'FP_CORE_UTIL':20,'PL_TARGET_DENSITY':.25,'SYNTH_STRATEGY':'AREA 3','SYNTH_SHARE_RESOURCES':False,
        'RUN_CVC':False,'RUN_LINTER':False,'RUN_IRDROP_REPORT':False,'QUIT_ON_TIMING_VIOLATIONS':True,
        'QUIT_ON_SETUP_VIOLATIONS':True,'QUIT_ON_HOLD_VIOLATIONS':True,'QUIT_ON_TR_DRC':True,'QUIT_ON_MAGIC_DRC':True,'QUIT_ON_LVS_ERROR':True}
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n');return output


def avg_physical_flow_prepare(output, *, topology='pendulum', clock_period_ns=10000.,tile_verification=None):
    if topology=='neuron':return avg_physical_neuron_prepare(output,clock_period_ns,tile_verification)
    from main_flow import emit_avg_rtl, avg_transition_bridge_SOURCES, avg_tile_bridge_Fixed
    emit_avg_rtl()
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'preparation.json').exists():raise FileExistsError('Choose a fresh physical output directory')
    if topology=='pendulum':
        candidates=[(ROOT/'runs/avg_serial_normalized_h8_rtl_confirmation',ROOT/'runs/avg_serial_gated_h8_rtl_build'),
                    (ROOT/'runs/avg_normalized_h8_live_rtl_confirmation',ROOT/'runs/avg_normalized_h8_rtl_build')]
        evidence=build=None
        for candidate,simulator in candidates:
            audit_path=candidate/'audit.json'
            if not audit_path.exists():continue
            audit=json.loads(audit_path.read_text())
            if audit.get('passed') and audit.get('backend')=='rtl' and all(source.read_bytes()==(simulator/'sources'/source.name).read_bytes() for source in avg_transition_bridge_SOURCES):
                evidence,build=candidate,simulator;break
        if evidence is None:raise ValueError('No passed complete learning evidence matches the current RTL sources')
        audit=json.loads((evidence/'audit.json').read_text());protocol=json.loads((evidence/'protocol.json').read_text())
        if not audit['passed'] or audit['backend']!='rtl':raise ValueError('Expected the passed normalized RTL learning evidence')
        config=protocol['config'];obs=config['obs_dim'];actions=config['action_dim'];hidden=config['hidden_units']
        if (obs,actions,hidden)!=(3,1,8):raise ValueError('Expected the verified 35-tile topology')
        top='avg_pendulum_learner'
        for source in avg_transition_bridge_SOURCES:
            if source.read_bytes()!=(build/'sources'/source.name).read_bytes():raise ValueError('RTL differs from verified simulator sources')
    elif topology=='minimal':
        config={'obs_dim':1,'action_dim':1,'hidden_units':1,'alpha':.3,'gamma':.99,'beta2':.999,'actor_lr':1.1e-5,'critic_lr':7.7e-5}
        obs=actions=hidden=1;top='avg_transition_minimal';evidence=None
    else:raise ValueError('Unknown physical topology')
    if clock_period_ns<=0:raise ValueError('Clock period must be positive')
    q=avg_tile_bridge_Fixed(40);neuron_bits=max(1,(max(hidden,2*actions)-1).bit_length());index_bits=max(1,max(hidden,obs+actions).bit_length())
    ports=['input logic clk,rst_n,cfg_we,cfg_role,act_i,update_i,terminated_i',
        'input logic [1:0] cfg_layer',f'input logic [{neuron_bits-1}:0] cfg_neuron',f'input logic [{index_bits-1}:0] cfg_index',
        'input avg_fixed_pkg::q_t cfg_value,noise,next_noise,reward']
    ports += ['input avg_fixed_pkg::q_t '+','.join(f'{prefix}_{i}' for i in range(obs)) for prefix in ('observation','next_observation')]
    ports += ['output logic busy_o,done_o','output avg_fixed_pkg::q_t action_o,log_prob_o,td_error_o,sigma_o,policy_loss_o','output avg_fixed_pkg::wide_t critic_loss_o']
    lines=['`timescale 1ns/1ps',f'module {top}(\n '+',\n '.join(ports)+'\n);','import avg_fixed_pkg::*;',
        f'q_t obs[{obs}],xi[1],nobs[{obs}],nxi[1],action[1];',
        'assign xi[0]=noise;assign nxi[0]=next_noise;assign action_o=action[0];']
    for i in range(obs):lines += [f'assign obs[{i}]=observation_{i};assign nobs[{i}]=next_observation_{i};']
    lines += [f'avg_transition #(.OBS({obs}),.ACTIONS({actions}),.HIDDEN({hidden})) engine(',
        '.clk,.rst_n,.cfg_we,.cfg_role,.cfg_layer(integer\'(cfg_layer)),.cfg_neuron(integer\'(cfg_neuron)),.cfg_index(integer\'(cfg_index)),.cfg_value,',
        '.act_i,.update_i,.terminated_i,.observation_i(obs),.noise_i(xi),.next_observation_i(nobs),.next_noise_i(nxi),.reward_i(reward),']
    constants={'alpha':config['alpha'],'gamma':config['gamma'],'slope':.01,'floor':1e-8,'beta2':config['beta2'],
        'actor_lr':config['actor_lr'],'critic_lr':config['critic_lr'],'epsilon':1e-8}
    lines += [','.join(f'.{key}_i(64\'sd{q.encode(value)})' for key,value in constants.items())+',',
        '.busy_o,.done_o,.action_o(action),.log_prob_o,.td_error_o,.sigma_o,.policy_loss_o,.critic_loss_o);','endmodule']
    wrapper=output/(top+'.sv');wrapper.write_text('\n'.join(lines)+'\n')
    sources=output/'sources';sources.mkdir()
    for source in [*avg_transition_bridge_SOURCES,Path(__file__).resolve(),ROOT/'scripts/main_flow.py',ROOT/'scripts/avg_replication.py']:
        shutil.copyfile(source,sources/source.name)
    converted=output/(top+'.v')
    command=['sv2v','--define=SYNTHESIS','--define=AVG_FRAC=40','--top='+top,*[str(sources/p.name) for p in avg_transition_bridge_SOURCES],str(wrapper)]
    start=time.monotonic()
    with converted.open('w') as dest,(output/'sv2v.log').open('w') as log:
        subprocess.run(command,stdout=dest,stderr=log,check=True,timeout=120)
    raw=converted.read_text();fixed,signed_fixes=avg_physical_signed_arrays(raw)
    (output/(top+'.raw.v')).write_text(raw);converted.write_text(fixed)
    conversion={'raw_sha256':hashlib.sha256(raw.encode()).hexdigest(),'fixed_sha256':hashlib.sha256(fixed.encode()).hexdigest(),
        'signed_array_widening_fixes':signed_fixes,'reason':'Preserve signed 64-bit bias/gradient array elements when widening after port packing'}
    (output/'conversion.json').write_text(json.dumps(conversion,indent=2)+'\n')
    flow_config={'DESIGN_NAME':top,'VERILOG_FILES':[str(converted)],'CLOCK_PORT':'clk','CLOCK_PERIOD':clock_period_ns,
        'FP_CORE_UTIL':20,'PL_TARGET_DENSITY':.25,'SYNTH_STRATEGY':'AREA 3','SYNTH_SHARE_RESOURCES':False,
        'RUN_CVC':False,'RUN_LINTER':False,'RUN_IRDROP_REPORT':False,'QUIT_ON_TIMING_VIOLATIONS':True,
        'QUIT_ON_SETUP_VIOLATIONS':True,'QUIT_ON_HOLD_VIOLATIONS':True,'QUIT_ON_TR_DRC':True,
        'QUIT_ON_MAGIC_DRC':True,'QUIT_ON_LVS_ERROR':True}
    (output/'config.json').write_text(json.dumps(flow_config,indent=2)+'\n')
    parameters=hidden*(obs+1)+hidden*(hidden+1)+2*actions*(hidden+1)+hidden*(obs+actions+1)+hidden*(hidden+1)+(hidden+1)
    manifest={'schema':'avg-physical-preparation-v2','top':top,'topology':topology,'config':config,
        'neuron_instances':4*hidden+2*actions+1,'parameters':parameters,'fraction_bits':40,
        'cfg_neuron_bits':neuron_bits,'cfg_index_bits':index_bits,'clock_period_ns':clock_period_ns,
        'clock_note':'Profiling constraint, not measured frequency or timing closure',
        'learning_evidence':str(evidence) if evidence else None,
        'learning_audit_sha256':hashlib.sha256((evidence/'audit.json').read_bytes()).hexdigest() if evidence else None,
        'converted_sha256':hashlib.sha256(converted.read_bytes()).hexdigest(),'conversion_seconds':time.monotonic()-start,
        'conversion_command':command,'source_sha256':{str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [wrapper,*sources.iterdir()]}}
    (output/'preparation.json').write_text(json.dumps(manifest,indent=2)+'\n');return output


def avg_physical_coarse_audit(output, timeout=120):
    output=Path(output).resolve();manifest=json.loads((output/'preparation.json').read_text());top=manifest['top']
    script=output/'coarse.ys';script.write_text('\n'.join([
        f'read_verilog "{output/(top+".v")}"',f'hierarchy -check -top {top}','proc','opt_expr','opt_clean','check -assert',
        f'tee -o "{output/"coarse_stats.json"}" stat -json -width',f'write_json "{output/"coarse_netlist.json"}"',
        f'write_rtlil "{output/"coarse.il"}"'])+'\n')
    start=time.monotonic();result={'stage':'coarse','command':['yosys','-Q','-T','-s',str(script)]}
    try:
        with (output/'coarse.log').open('w') as log:
            process=subprocess.run(result['command'],stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        result['returncode']=process.returncode
        if process.returncode==0:
            netlist=json.loads((output/'coarse_netlist.json').read_text());modules=netlist['modules'];counts={};widths={};tiles=[]
            def walk(module,path):
                for name,cell in modules[module].get('cells',{}).items():
                    kind=cell['type'];where=path+'.'+name
                    if kind in modules:
                        if 'avg_neuron_tile' in kind:
                            parameters=modules[kind]['parameter_default_values'];fanin=int(parameters['FANIN'],2)
                            tiles.append({'path':where,'fanin':fanin,'weights_and_bias':fanin+1})
                        walk(kind,where)
                    else:
                        counts[kind]=counts.get(kind,0)+1
                        if kind in ('$mul','$div','$mod'):
                            key=kind+':'+','.join(k+'='+str(int(v,2)) for k,v in sorted(cell.get('parameters',{}).items()) if k.endswith('_WIDTH'))
                            widths[key]=widths.get(key,0)+1
            walk(top,top)
            result.update({'neuron_instances':len(tiles),'logical_parameters':sum(t['weights_and_bias'] for t in tiles),
                'operators':counts,'arithmetic_widths':widths,'tiles':tiles,
                'topology_matches':len(tiles)==manifest['neuron_instances'] and sum(t['weights_and_bias'] for t in tiles)==manifest['parameters']})
    except subprocess.TimeoutExpired:result['timeout']=timeout
    result['elapsed_seconds']=time.monotonic()-start;result['scope']='Pre-mapping operators only; no standard-cell area or timing claim'
    (output/'coarse_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result



def avg_physical_wrapper_check(output, timeout=60):
    from main_flow import TinyAVG,AVGConfig,avg_tile_bridge_Fixed,avg_transition_bridge_Learner,avg_rtl_session_set_controls,avg_rtl_session_bindings
    import torch
    output=Path(output).resolve();manifest=json.loads((output/'preparation.json').read_text());config=manifest['config']
    if manifest['topology']!='pendulum':raise ValueError('Wrapper regression targets the verified Pendulum dimensions')
    torch.set_num_threads(1);torch.manual_seed(307);initial=TinyAVG(AVGConfig(**config));q=avg_tile_bridge_Fixed(40)
    model=avg_transition_bridge_Learner(initial.actor.state_dict(),initial.critic.state_dict(),q);avg_rtl_session_set_controls(model,config)
    ports=['clk','rst_n','cfg_we','cfg_role','act_i','update_i','terminated_i','cfg_layer','cfg_neuron','cfg_index','cfg_value','noise','next_noise','reward',
        'observation_0','observation_1','observation_2','next_observation_0','next_observation_1','next_observation_2',
        'busy_o','done_o','action_o','log_prob_o','td_error_o','sigma_o','policy_loss_o','critic_loss_o']
    lines=['module tb;reg clk=0;always #5 clk=~clk;',
        'reg rst_n=0,cfg_we=0,cfg_role=0,act_i=0,update_i=0,terminated_i=0;',
        'reg[1:0]cfg_layer=0;reg[2:0]cfg_neuron=0;reg[3:0]cfg_index=0;',
        'reg signed[63:0]cfg_value=0,noise=0,next_noise=0,reward=0,observation_0=0,observation_1=0,observation_2=0,next_observation_0=0,next_observation_1=0,next_observation_2=0;',
        'wire busy_o,done_o;wire signed[63:0]action_o,log_prob_o,td_error_o,sigma_o,policy_loss_o;wire signed[127:0]critic_loss_o;',
        manifest['top']+' dut('+','.join('.'+name+'('+name+')' for name in ports)+');',
        'initial begin #1000000;$fatal(1,"timeout");end','initial begin repeat(3)@(negedge clk);rst_n=1;']
    literal=lambda value,width=64:f"{width}'h{value&((1<<width)-1):0{width//4}x}"
    state_checks=0
    def check_state():
        nonlocal state_checks
        for path,value in avg_rtl_session_bindings(model):
            if path=='sigma':expression='sigma_o';width=64
            else:
                expression=path.replace('dut.','dut.engine.',1);width=128
                match=re.fullmatch(r'dut\.(actor|critic)\.features\.([wmvg])([01])\[(\d+)\]\[(\d+)\]',path)
                head=re.fullmatch(r'dut\.(actor|critic)\.h([wmvg])\[(\d+)\]\[(\d+)\]',path)
                if match:
                    role,bank,layer,n,i=match.groups();width=128 if bank=='v' else 64
                    fan=(3 if role=='actor' else 4) if layer=='0' else 8
                    expression=f'dut.engine.{role}.features.{bank}{layer}[{n}][{(fan-int(i))*width}+:{width}]'
                elif head:
                    role,bank,n,i=head.groups();width=128 if bank=='v' else 64
                    expression=f'dut.engine.{role}.h{bank}[{n}][{(8-int(i))*width}+:{width}]'
                elif '.bp' in path or '.hbp' in path:width=64
                elif '.count[' in path:width=32
            lines.append(f'if({expression}!=={literal(value,width)})$fatal(1,"state mismatch {path}");')
            state_checks+=1
    for role_id,role in enumerate(('actor','critic')):
        net=getattr(model,role)
        for layer,rows in [*enumerate(net.features.w),(2,net.w)]:
            for n,row in enumerate(rows):
                for i,value in enumerate(row):lines.append(f'@(negedge clk);cfg_we=1;cfg_role={role_id};cfg_layer={layer};cfg_neuron={n};cfg_index={i};cfg_value={literal(value)};@(negedge clk);cfg_we=0;')
    check_state()
    for step in range(3):
        obs=[.95,.1,.02*step];nobs=[.96,.11,.03*step];noise=.7;next_noise=-.3;reward=.9;term=step==1
        action,lp=model.act(obs,[noise])
        for i,value in enumerate(obs):lines.append(f'observation_{i}={literal(q.encode(value))};')
        lines += [f'noise={literal(q.encode(noise))};@(negedge clk);act_i=1;@(negedge clk);act_i=0;while(!done_o)@(negedge clk);',
            f'if(action_o!=={literal(action[0])} || log_prob_o!=={literal(lp)})$fatal(1,"action mismatch step {step}");']
        model.update(nobs,[next_noise],reward,term)
        for i,value in enumerate(nobs):lines.append(f'next_observation_{i}={literal(q.encode(value))};')
        lines += [f'next_noise={literal(q.encode(next_noise))};reward={literal(q.encode(reward))};terminated_i={int(term)};',
            '@(negedge clk);update_i=1;@(negedge clk);update_i=0;while(!done_o)@(negedge clk);']
        for name,value,width in [('td_error_o',model.td_error,64),('sigma_o',model.scaler.sigma,64),('policy_loss_o',model.policy_loss,64),('critic_loss_o',model.critic_loss,128)]:
            lines.append(f'if({name}!=={literal(value,width)})$fatal(1,"{name} mismatch step {step}");')
        check_state()
    lines += [f'$display("PASS physical wrapper 243 weights 3 complete updates {state_checks+18} exact checks");$finish;end endmodule']
    bench=output/'wrapper_tb.sv';bench.write_text('\n'.join(lines)+'\n');exe=output/'wrapper_sim'
    command=['iverilog','-g2012','-s','tb','-o',str(exe),str(output/(manifest['top']+'.v')),str(bench)]
    start=time.monotonic();result={'compile_command':command}
    try:
        built=subprocess.run(command,capture_output=True,text=True,timeout=timeout)
        (output/'wrapper_compile.log').write_text(built.stdout+built.stderr);result['compile_returncode']=built.returncode
        if not built.returncode:
            sim=subprocess.run(['vvp',str(exe)],capture_output=True,text=True,timeout=timeout)
            (output/'wrapper_simulation.log').write_text(sim.stdout+sim.stderr)
            result.update({'simulation_returncode':sim.returncode,'passed':sim.returncode==0 and 'PASS physical wrapper' in sim.stdout,'output':sim.stdout})
    except subprocess.TimeoutExpired:result['timeout']=timeout
    result['elapsed_seconds']=time.monotonic()-start
    (output/'wrapper_check.json').write_text(json.dumps(result,indent=2)+'\n');return result



def avg_physical_native_map(output, liberty, timeout=360, memory_gb=2, resume_optimized=False,buffered=False):
    """Profile a flattened mapping of the checked coarse design with native Yosys."""
    import psutil
    import signal
    import fnmatch
    output=Path(output).resolve();liberty=Path(liberty).resolve();manifest=json.loads((output/'preparation.json').read_text());top=manifest['top']
    if (output/'native_attempt.json').exists():raise FileExistsError('Preserve completed native mapping attempt')
    # Match the local OpenLane PDK's synthesis and DRC exclusions. Loading the
    # full Liberty alone would permit cells rejected by the downstream flow.
    pdk=liberty.parents[3];excluded=set();exclusion_hashes={}
    for name in ('no_synth.cells','drc_exclude.cells'):
        path=pdk/'libs.tech/openlane/sky130_fd_sc_hd'/name
        if path.exists():
            exclusion_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            excluded.update(line.split('#',1)[0].strip() for line in path.read_text().splitlines() if line.split('#',1)[0].strip())
    if any(not re.fullmatch(r'[A-Za-z0-9_*?]+',name) for name in excluded):raise ValueError('Unexpected PDK cell exclusion syntax')
    exclusions=' '.join('-dont_use '+name for name in sorted(excluded))
    constraint=output/'native_abc.constr';constraint.write_text('set_driving_cell sky130_fd_sc_hd__buf_1\nset_load 10\n')
    abc=f'abc -fast -liberty "{liberty}" {exclusions}'
    if buffered:
        abc_script=output/'native_abc.script';delay=manifest['clock_period_ns']*1000
        abc_script.write_text(f'strash\ndretime\nmap -D {delay:g}\ncleanup -i -o\nbuffer -N 16\nupsize -D {delay:g}\ndnsize -D {delay:g}\nstime -p\n')
        abc=f'abc -liberty "{liberty}" {exclusions} -constr "{constraint}" -script "{abc_script}"'
    checkpoint=output/('optimized.il' if resume_optimized else 'coarse.il')
    prefix=[f'read_rtlil "{checkpoint}"',f'hierarchy -check -top {top}']
    if not resume_optimized:prefix += [
        # opt_hier in the installed version rejects a packed, partially unused
        # array output. Flatten explicitly so constant propagation needs no
        # hierarchy port rewriting. The structural audit retains tile ownership.
        'setattr -mod -unset keep_hierarchy','flatten','opt','wreduce','opt',
        f'tee -o "{output/"optimized_stats.json"}" stat -json -width',
        f'write_rtlil "{output/"optimized.il"}"']
    script=output/'native_map.ys';script.write_text('\n'.join(prefix+[
        # Procedures and word-level optimization are already complete above.
        # Start at fine lowering instead of repeating the coarse pipeline.
        'memory_collect',f'synth -top {top} -noshare -noabc -run fine:check',
        f'read_liberty -lib -ignore_miss_dir -setattr blackbox "{liberty}"',
        f'dfflibmap -liberty "{liberty}" {exclusions}',
        # The local ABC buffer pass aborts on a dangling node with -constr.
        # Use unconstrained area mapping; timing is measured separately by STA.
        abc,
        'setundef -zero','hilomap -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO',
        # Modern flatten emits scope metadata as $scopeinfo cells. These carry
        # names, not hardware; remove them before the strict mapped-cell check.
        'clean','delete t:$scopeinfo','check -mapped -assert',f'tee -o "{output/"mapped_stats.json"}" stat -json -liberty "{liberty}" -top {top}',
        f'write_verilog -noattr -noexpr "{output/"mapped.v"}"'])+'\n')
    yosys=['yosys','-Q','-T','-s',str(script)]
    # macOS does not support the intended ulimit -v. Monitor the whole tool tree
    # instead, and stop if monitoring becomes unavailable.
    psutil.Process().children(recursive=True)
    command=yosys
    result={'command':command,'timeout_seconds':timeout,'resident_memory_limit_gb':memory_gb,'peak_resident_bytes':0,'liberty':str(liberty),
        'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
        'coarse_rtlil_sha256':hashlib.sha256((output/'coarse.il').read_bytes()).hexdigest(),
        'input_checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'resumed_optimized':resume_optimized,
        'converted_sha256':manifest['converted_sha256'],
        'excluded_cell_patterns':sorted(excluded),'exclusion_file_sha256':exclusion_hashes,
        'liberty_sha256':hashlib.sha256(liberty.read_bytes()).hexdigest(),'clock_period_ns':manifest['clock_period_ns'],
        'mapping_constraints':'Constrained mapping, dangling-node cleanup, fanout buffering and sizing' if buffered else 'Unconstrained area mapping; no ABC buffer pass or frequency claim',
        'buffered':buffered}
    start=time.monotonic()
    with (output/'native_map.log').open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while process.poll() is None:
                resident=0
                for child in [psutil.Process(process.pid)]+psutil.Process(process.pid).children(recursive=True):
                    try:resident+=child.memory_info().rss
                    except psutil.NoSuchProcess:pass
                result['peak_resident_bytes']=max(resident,result['peak_resident_bytes'])
                if resident>memory_gb*1024**3:
                    result['memory_limit_exceeded']=True
                    break
                if time.monotonic()-start>timeout:
                    result['timed_out']=True
                    break
                time.sleep(.25)
        except psutil.NoSuchProcess:pass
        except Exception as error:result['monitor_error']=str(error)
        finally:
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            result['returncode']=process.wait()
    result['elapsed_seconds']=time.monotonic()-start
    result['mapped']=result['returncode']==0 and (output/'mapped.v').exists() and (output/'mapped_stats.json').exists()
    if result['mapped']:
        statistics=json.loads((output/'mapped_stats.json').read_text())
        kinds={kind for module in statistics['modules'].values() for kind in module.get('num_cells_by_type',{})}
        violations=sorted(kind for kind in kinds if any(fnmatch.fnmatchcase(kind,pattern) for pattern in excluded))
        result['excluded_cell_violations']=violations;result['mapped']=not violations
    result['scope']='Technology-mapped synthesis profiling; no placement/routing or physical timing signoff'
    (output/'native_attempt.json').write_text(json.dumps(result,indent=2)+'\n');return result


def avg_physical_sta(output,pdk_root,image,timeout=120,period_ns=None):
    """Ideal-wire, single-corner setup estimate; deliberately not physical signoff."""
    output=Path(output).resolve();pdk_root=Path(pdk_root).resolve()
    manifest=json.loads((output/'preparation.json').read_text());attempt=json.loads((output/'native_attempt.json').read_text())
    if not attempt['mapped']:raise ValueError('STA requires a complete mapped netlist')
    period=manifest['clock_period_ns'] if period_ns is None else period_ns
    if period<=0:raise ValueError('STA period must be positive')
    report_dir=output if period_ns is None else output/f'timing_{period:g}ns'
    report_dir.mkdir(exist_ok=True)
    if (report_dir/'timing_audit.json').exists():raise FileExistsError('Preserve completed timing evidence')
    if manifest['topology']!='neuron':raise ValueError('This constraint set targets the neuron wrapper')
    script=report_dir/'timing.tcl'
    script.write_text('\n'.join([
        f'read_liberty {{{attempt["liberty"]}}}',f'read_verilog {{{output/"mapped.v"}}}',f'link_design {manifest["top"]}',
        f'create_clock -name core_clk -period {period} [get_ports clk]',
        'set data_inputs [get_ports {rst_n cfg_we pre_we forward_i backward_i error_i learn_i cfg_index* read_field* cfg_value* error_target_i* slope_i* beta2_i* lr_i* epsilon_i*}]',
        'set_input_delay -clock core_clk 0 $data_inputs','set_output_delay -clock core_clk 0 [all_outputs]',
        'set_driving_cell -lib_cell sky130_fd_sc_hd__buf_1 $data_inputs',
        'set_load 0.01 [all_outputs]',
        'report_checks -path_delay max -group_count 5 -digits 4 -fields {slew cap fanout}',
        'report_worst_slack -max -digits 4','report_tns -digits 4','exit'])+'\n')
    container='avg-sta-'+hashlib.sha256(str(report_dir).encode()).hexdigest()[:12]
    command=['docker','run','--rm','--name',container,'--cpus','2','--memory','2g','-v',f'{ROOT}:{ROOT}:ro','-v',f'{pdk_root}:{pdk_root}:ro',
        '--entrypoint','sta',image,'-exit',str(script)]
    start=time.monotonic();result={'command':command,'scope':'Pre-layout ideal-wire setup estimate at TT 25 C 1.8 V; no hold or physical signoff',
        'clock_period_ns':period,'output_load_pf':.01,'io_delay_ns':0,'driving_cell':'sky130_fd_sc_hd__buf_1',
        'mapped_sha256':hashlib.sha256((output/'mapped.v').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()}
    try:
        run=subprocess.run(command,capture_output=True,text=True,timeout=timeout)
        log=run.stdout+run.stderr;(report_dir/'timing.log').write_text(log)
        match=re.search(r'worst slack\s+(-?[0-9.]+)',log,re.I)
        result.update({'returncode':run.returncode,'completed':run.returncode==0 and 'Error:' not in log and match is not None,
            'worst_setup_slack_ns':float(match.group(1)) if match else None})
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','stop','-t','5',container],capture_output=True)
        result.update({'timed_out':True,'completed':False})
    result['elapsed_seconds']=time.monotonic()-start
    (report_dir/'timing_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result


def avg_physical_neuron_gls(output,pdk_root,timeout=180,tag='gate_simulation'):
    """Exercise the mapped cells through the public serial wrapper interface."""
    from main_flow import avg_serial_tile_verify
    if Path(tag).name!=tag:raise ValueError('Gate simulation tag must be a directory name')
    output=Path(output).resolve();proof=output/tag;proof.mkdir(exist_ok=True)
    if (proof/'audit.json').exists():raise FileExistsError('Preserve completed gate simulation')
    reference=avg_serial_tile_verify(proof/'reference',updates=3,converted=True)
    if not reference['passed']:raise ValueError('Reference tile regression failed')
    lines=(proof/'reference/tile_tb.sv').read_text().splitlines();fixed=[];skip=0
    for line in lines:
        if line.startswith('avg_neuron_tile #'):
            skip=2
            fixed += ['reg pre_we=0;reg[3:0]read_field=0;wire[127:0]read_data;',
                'avg_serial_neuron dut(.clk,.rst_n,.cfg_we,.pre_we,.cfg_index(cfg_index[3:0]),.read_field,.cfg_value,',
                '.forward_i,.backward_i,.error_i,.learn_i,.error_target_i,',
                ".slope_i(64'sd10995116278),.beta2_i(64'sd1098412116148),.lr_i(64'sd329853488),.epsilon_i(64'sd10995),.done_o,.read_data);"]
            continue
        if skip:skip-=1;continue
        if line.startswith('@(negedge clk);forward_i=1;'):
            for i in range(8):fixed.append(f'@(negedge clk);pre_we=1;cfg_index={i};cfg_value=pre_i[{i}];@(negedge clk);pre_we=0;')
        match=re.match(r"if\((\w+)(?:\[(\d+)\])?!==(\d+)'h([0-9a-f]+)\)",line)
        if match:
            name,index,width,value=match.groups();width=int(width);value=int(value,16)
            fields={'weights_o':0,'first_o':1,'second_o':2,'gradients_o':3,'back_o':4,'z_o':5,'h_o':6,'eh_o':7,'ez_o':8,'beta_power_o':9}
            if width==64 and value&(1<<63):value|=((1<<64)-1)<<64
            fixed += [f'@(negedge clk);read_field={fields[name]};cfg_index={index or 0};#1;',
                f'if(read_data!==128\'h{value:032x})$fatal(1,"mapped {name}[{index}] mismatch");']
        else:fixed.append(line)
    tb=proof/'tb.sv';tb.write_text('\n'.join(fixed)+'\n')
    library=Path(pdk_root).resolve()/'sky130A/libs.ref/sky130_fd_sc_hd/verilog'
    command=['iverilog','-g2012','-DFUNCTIONAL','-DUNIT_DELAY=','-s','tb','-o',str(proof/'sim'),str(proof/'reference/avg_fixed_pkg.sv'),
        str(library/'primitives.v'),str(library/'sky130_fd_sc_hd.v'),str(output/'mapped.v'),str(tb)]
    start=time.monotonic();result={'scope':'Zero-delay mapped-cell functional simulation; no extracted delays',
        'mapped_sha256':hashlib.sha256((output/'mapped.v').read_bytes()).hexdigest(),'command':command,'updates':3,'exact_checks':reference['exact_checks']}
    try:
        compiled=subprocess.run(command,capture_output=True,text=True,timeout=timeout)
        (proof/'compile.log').write_text(compiled.stdout+compiled.stderr);result['compile_returncode']=compiled.returncode
        if not compiled.returncode:
            with (proof/'simulation.log').open('w') as log:
                run=subprocess.run(['vvp',str(proof/'sim')],stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
            result.update({'simulation_returncode':run.returncode,'passed':run.returncode==0 and 'PASS serialized tile' in (proof/'simulation.log').read_text()})
    except subprocess.TimeoutExpired:result.update({'timed_out':True,'passed':False})
    result['elapsed_seconds']=time.monotonic()-start
    (proof/'audit.json').write_text(json.dumps(result,indent=2)+'\n');return result


def avg_physical_flow_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/avg_full_openlane')
    p.add_argument('--pdk-root', type=Path, default=Path('/Users/timoh/.ciel'))
    p.add_argument('--image', default=avg_physical_flow_IMAGE)
    p.add_argument('--run', action='store_true')
    p.add_argument('--topology',choices=['pendulum','minimal','neuron'],default='pendulum')
    p.add_argument('--tile-verification',type=Path,help='Directory from main_flow.py --avg serial --tile')
    p.add_argument('--clock-period-ns',type=float,default=10000.)
    p.add_argument('--coarse-audit',action='store_true')
    p.add_argument('--prepared',action='store_true',help='Reuse and hash-check an existing preparation')
    p.add_argument('--check-wrapper',action='store_true')
    p.add_argument('--native-map',action='store_true')
    p.add_argument('--buffer-map',action='store_true',help='Use constrained native mapping with cleanup, fanout buffering and sizing')
    p.add_argument('--import-mapped',type=Path,help='Use a matching successful native mapping as the OpenLane synthesis input')
    p.add_argument('--from-mapped',action='store_true',help='Start physical stages directly from --import-mapped using OpenLane set_netlist')
    p.add_argument('--sta',action='store_true',help='Estimate mapped neuron setup timing using ideal wires and explicit IO assumptions')
    p.add_argument('--sta-period-ns',type=float,help='Run a separate timing estimate at this period, preserving previous reports')
    p.add_argument('--gate-sim',action='store_true',help='Verify three neuron updates through mapped Sky130 cells')
    p.add_argument('--gate-sim-tag',default='gate_simulation',help='Fresh report directory for a gate simulation attempt')
    p.add_argument('--resume-optimized',action='store_true',help='Start native mapping from the saved optimized.il checkpoint')
    p.add_argument('--liberty',type=Path,default=Path('/Users/timoh/.ciel/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib'))
    p.add_argument('--to', default='synthesis')
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('--skip-sat-sharing', action='store_true', help="Skip the cached flow's unconditional SAT sharing pass; preserve all checks")
    a = p.parse_args()
    if a.timeout <= 0:
        p.error('--timeout must be positive')
    if (a.output.resolve() / 'attempt.json').exists() and not a.native_map:
        raise FileExistsError('Use a fresh output directory; completed physical evidence is preserved')
    if a.prepared:
        output=a.output.resolve();manifest=json.loads((output/'preparation.json').read_text())
        if manifest['topology']!=a.topology:raise ValueError('Prepared topology differs')
        if hashlib.sha256((output/(manifest['top']+'.v')).read_bytes()).hexdigest()!=manifest['converted_sha256']:
            raise ValueError('Prepared Verilog hash differs')
        for name,digest in manifest['source_sha256'].items():
            if hashlib.sha256((output/name).read_bytes()).hexdigest()!=digest:raise ValueError('Prepared source hash differs')
    else:
        output = avg_physical_flow_prepare(a.output,topology=a.topology,clock_period_ns=a.clock_period_ns,tile_verification=a.tile_verification)
    if a.coarse_audit:
        coarse=avg_physical_coarse_audit(output,min(a.timeout,180))
        print(json.dumps({k:v for k,v in coarse.items() if k not in ('tiles','operators','arithmetic_widths')},indent=2),flush=True)
        if coarse.get('returncode')!=0 or not coarse.get('topology_matches'):return 1
    if a.check_wrapper or ((a.run or a.native_map) and a.topology=='pendulum'):
        checked=avg_physical_wrapper_check(output)
        print(json.dumps(checked,indent=2),flush=True)
        if not checked.get('passed'):return 1
    if a.native_map:
        native=avg_physical_native_map(output,a.liberty,a.timeout,resume_optimized=a.resume_optimized,buffered=a.buffer_map)
        print(json.dumps({k:v for k,v in native.items() if k!='excluded_cell_patterns'},indent=2),flush=True)
        if native['mapped'] and a.sta:
            timing=avg_physical_sta(output,a.pdk_root,a.image,min(a.timeout,120),a.sta_period_ns)
            print(json.dumps(timing,indent=2),flush=True)
            if not timing['completed']:return 1
        return 0 if native['mapped'] else 1
    if a.gate_sim:
        checked=avg_physical_neuron_gls(output,a.pdk_root,a.timeout,a.gate_sim_tag)
        print(json.dumps(checked,indent=2),flush=True);return 0 if checked.get('passed') else 1
    if a.sta:
        timing=avg_physical_sta(output,a.pdk_root,a.image,min(a.timeout,120),a.sta_period_ns)
        print(json.dumps(timing,indent=2),flush=True);return 0 if timing['completed'] else 1
    if a.run:
        if a.import_mapped:
            import fnmatch
            mapped_dir=a.import_mapped.resolve()
            mapped_manifest=json.loads((mapped_dir/'preparation.json').read_text())
            mapped_attempt=json.loads((mapped_dir/'native_attempt.json').read_text())
            manifest=json.loads((output/'preparation.json').read_text())
            if not mapped_attempt['mapped'] or mapped_manifest['top']!=manifest['top'] or mapped_manifest['converted_sha256']!=manifest['converted_sha256']:
                raise ValueError('Imported mapping must match the verified converted RTL')
            statistics=json.loads((mapped_dir/'mapped_stats.json').read_text())
            kinds={kind for module in statistics['modules'].values() for kind in module.get('num_cells_by_type',{})}
            for name in ('no_synth.cells','drc_exclude.cells'):
                cell_list=a.pdk_root/'sky130A/libs.tech/openlane/sky130_fd_sc_hd'/name
                patterns=[line.split('#',1)[0].strip() for line in cell_list.read_text().splitlines() if line.split('#',1)[0].strip()]
                if any(fnmatch.fnmatchcase(kind,pattern) for kind in kinds for pattern in patterns):
                    raise ValueError('Imported mapping contains cells excluded by the downstream PDK')
            imported=output/'imported_mapped.v';shutil.copyfile(mapped_dir/'mapped.v',imported)
            config=json.loads((output/'config.json').read_text())
            config.update({'VERILOG_FILES':[str(imported)],'SYNTH_READ_BLACKBOX_LIB':True})
            (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
            (output/'mapped_import.json').write_text(json.dumps({'source':str(mapped_dir),'mapped_sha256':hashlib.sha256(imported.read_bytes()).hexdigest(),
                'converted_sha256':manifest['converted_sha256'],'native_attempt_sha256':hashlib.sha256((mapped_dir/'native_attempt.json').read_bytes()).hexdigest(),
                'scope':'OpenLane starts from technology-mapped gates; source RTL, native mapping and downstream checks remain bound'},indent=2)+'\n')
        if a.skip_sat_sharing:
            original = subprocess.run(['docker', 'run', '--rm', '--entrypoint', 'cat', a.image, '/openlane/scripts/yosys/synth.tcl'], capture_output=True, text=True, check=True).stdout
            if original.count('\nshare\n') != 1:
                raise ValueError('Unexpected cached synthesis script; refusing to patch')
            script = output / 'synth_no_sat_share.tcl'
            script.write_text(original.replace('\nshare\n', '\n# Bounded feasibility: skip unconditional SAT resource sharing.\n'))
            config = json.loads((output / 'config.json').read_text())
            config['SYNTH_SCRIPT'] = str(script)
            (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
            (output / 'synthesis_override.json').write_text(json.dumps({'original_sha256': hashlib.sha256(original.encode()).hexdigest(), 'modified_sha256': hashlib.sha256(script.read_bytes()).hexdigest(), 'change': 'Skip unconditional SAT share pass only; retain downstream mapping and signoff checks'}, indent=2) + '\n')
        phases = ['synthesis', 'floorplan', 'placement', 'cts', 'routing']
        if a.to not in phases:
            raise ValueError('Supported stopping stages: ' + ', '.join(phases))
        flow = output / 'run.tcl'
        commands = ['package require openlane', f'prep -design {{{output}}} -tag avg_full -overwrite']
        first=0
        if a.from_mapped:
            if not a.import_mapped or a.to=='synthesis':raise ValueError('--from-mapped needs --import-mapped and a physical stopping stage')
            commands += [f'set_netlist {{{output/"imported_mapped.v"}}}','set_sdc $::env(BASE_SDC_FILE)']
            first=1
        commands += ['run_' + name for name in phases[first:phases.index(a.to) + 1]]
        flow.write_text('\n'.join(commands) + '\n')
        command = ['docker', 'run', '--rm', '--name', 'avg-full-physical', '--cpus', '4', '--memory', '8g', '-v', f'{ROOT}:{ROOT}', '-v', f'{a.pdk_root}:{a.pdk_root}:ro', '--workdir', str(ROOT), '-e', f'PWD={ROOT}', '-e', f'PDK_ROOT={a.pdk_root}', '-e', 'PDK=sky130A', a.image, '/openlane/flow.tcl', '-interactive', '-file', str(flow)]
        start = time.monotonic()
        result = {'command': command, 'phase': a.to}
        try:
            with (output / 'flow.log').open('w') as log:
                run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout)
            result['returncode'] = run.returncode
        except subprocess.TimeoutExpired:
            subprocess.run(['docker', 'stop', '-t', '5', 'avg-full-physical'], capture_output=True)
            result['timeout'] = a.timeout
        result['elapsed_seconds'] = time.monotonic() - start
        result['scope'] = 'Physical feasibility attempt; inspect reports for actual stage and signoff status'
        (output / 'attempt.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
        return 0 if result.get('returncode') == 0 else 1
    else:
        print(output)
    return 0

def avg_demo_batch_gate_summary(results, expected_seed_count, final_checkpoints, failures=()):
    means = [sum((r['history'][i]['mean'] for r in results)) / len(results) for i in range(len(results[0]['history']))] if results else []
    retained = means[-final_checkpoints:] if final_checkpoints else []
    final_mean = sum((r['final_mean'] for r in results)) / len(results) if results else None
    improvement = sum((r['final_mean'] - r['initial_mean'] for r in results)) / len(results) if results else None
    fraction = sum((r['final_mean'] - r['initial_mean'] >= 50 for r in results)) / len(results) if results else 0.0
    passed = not failures and len(results) == expected_seed_count and (len(results) >= 3) and (fraction >= 2 / 3) and (improvement >= 75) and (final_mean >= 150) and (len(retained) == final_checkpoints) and all((v >= 150 for v in retained))
    return {'passed': passed, 'mean_final_return': final_mean, 'mean_paired_improvement': improvement, 'fraction_improved': fraction, 'last_checkpoint_means': retained}

def avg_demo_batch_run(output, *, backend='integer', seeds=(61, 73, 89), steps=60000, eval_every=10000, final_checkpoints=3, actor_lr=0.0001, critic_lr=0.0007, alpha=0.001, eval_seed_start=30000, build_dir=None):
    if 'torch' in sys.modules:
        raise RuntimeError('Launch openlane_flow.py in a fresh Python process; the batch parent must not initialize PyTorch/OpenMP')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'protocol.json').exists():
        raise FileExistsError('Choose a fresh output directory')
    if backend == 'rtl' and build_dir is None:
        raise ValueError('RTL needs --build-dir')
    if backend == 'rtl':
        actual = json.loads((Path(build_dir) / 'manifest.json').read_text())['config']
        for (key, value) in [('actor_lr', actor_lr), ('critic_lr', critic_lr), ('alpha', alpha)]:
            if actual[key] != value:
                raise ValueError(f'RTL build {key} differs from declared protocol')
    protocol = {'schema': 'avg-demo-concurrent-gate-v1', 'backend': backend, 'training_seeds': list(seeds), 'steps_per_seed': steps, 'evaluation_every': eval_every, 'evaluation_seeds': list(range(eval_seed_start, eval_seed_start + 10)), 'task': 'balance', 'actor_lr': actor_lr, 'critic_lr': critic_lr, 'alpha': alpha, 'gate': {'minimum_seed_count': 3, 'fraction_improved_by_50': 2 / 3, 'mean_improvement': 75.0, 'mean_final_return': 150.0, 'last_checkpoints_each_mean_at_least_150': final_checkpoints}, 'workers': 'Independent processes, separate RNGs, environments and learner states; no cross-seed training batches', 'scope': backend + ' behavioral evidence; explicit upright-balancing variant, not standard swing-up'}
    sources = output / 'sources'
    sources.mkdir()
    for name in ('openlane_flow.py', 'main_flow.py', 'avg_replication.py', 'main_flow.py', 'main_flow.py'):
        shutil.copyfile(ROOT / 'scripts' / name, sources / name)
    protocol['source_sha256'] = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    jobs = []
    start = time.monotonic()
    try:
        for seed in seeds:
            worker = output / f'worker_{seed}'
            script = {'integer': 'main_flow.py', 'software': 'avg_replication.py', 'rtl': 'main_flow.py'}[backend]
            cmd = [sys.executable, str(ROOT / 'scripts' / script), '--output', str(worker), '--seeds', str(seed), '--steps', str(steps), '--eval-every', str(eval_every)]
            if backend in ('integer', 'rtl'):
                cmd += ['--avg', backend]
            if backend == 'rtl':
                cmd += ['--build-dir', str(Path(build_dir).resolve()), '--eval-seed-start', str(eval_seed_start)]
            else:
                cmd += ['--actor-lr', str(actor_lr), '--critic-lr', str(critic_lr), '--alpha', str(alpha), '--eval-seed-start', str(eval_seed_start)]
            if backend == 'software':
                cmd += ['--pendulum-legacy', '--task', 'balance']
            log = (output / f'worker_{seed}.log').open('w')
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'LC_ALL': 'C', 'LANG': 'C'})
            jobs.append({'seed': seed, 'process': proc, 'log': log, 'path': worker, 'command': cmd, 'done': False})
        (output / 'jobs.json').write_text(json.dumps([{'seed': j['seed'], 'pid': j['process'].pid, 'command': j['command']} for j in jobs], indent=2) + '\n')
        while not all((j['done'] for j in jobs)):
            for job in jobs:
                if not job['done'] and job['process'].poll() is not None:
                    job['done'] = True
                    job['log'].close()
                    print(json.dumps({'seed': job['seed'], 'worker_finished': True, 'returncode': job['process'].returncode, 'elapsed_seconds': round(time.monotonic() - start, 1)}), flush=True)
            time.sleep(0.25)
    finally:
        for job in jobs:
            if job['process'].poll() is None:
                job['process'].terminate()
        for job in jobs:
            try:
                job['process'].wait(timeout=10)
            except subprocess.TimeoutExpired:
                job['process'].kill()
                job['process'].wait(timeout=5)
            if not job['log'].closed:
                job['log'].close()
    results = []
    failures = []
    child_hashes = {}
    for job in jobs:
        path = job['path'] / 'audit.json'
        if not path.exists():
            failures.append({'seed': job['seed'], 'error': 'Missing worker audit', 'returncode': job['process'].returncode})
            continue
        child = json.loads(path.read_text())
        child_hashes[str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
        if child.get('failure'):
            failures.append({'seed': job['seed'], 'failure': child['failure']})
        if len(child['seeds']) != 1 or child['seeds'][0]['history'][-1]['step'] != steps:
            failures.append({'seed': job['seed'], 'error': 'Worker did not complete its declared training budget'})
        for row in child['seeds']:
            if 'initial' in row:
                row = {**row, 'initial_mean': row['initial']['mean'], 'final_mean': row['final']['mean']}
            row['history'] = [{**h, 'mean': h['evaluation']['mean'] if 'evaluation' in h else h['mean']} for h in row['history']]
            results.append(row)
        target = job['path'] / f"seed_{job['seed']}"
        if target.exists():
            (output / f"seed_{job['seed']}").symlink_to(target.relative_to(output), target_is_directory=True)
    report = {'schema': 'avg-demo-concurrent-result-v1', **avg_demo_batch_gate_summary(results, len(seeds), final_checkpoints, failures), 'integration_passed': not failures, 'failure': failures or None, 'backend': backend, 'seeds': results, 'elapsed_seconds': time.monotonic() - start, 'scope': protocol['scope'], 'child_audit_sha256': child_hashes, 'protocol_sha256': hashlib.sha256((output / 'protocol.json').read_bytes()).hexdigest()}
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def avg_demo_batch_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--backend', choices=['software', 'integer', 'rtl'], default='integer')
    p.add_argument('--build-dir', type=Path)
    p.add_argument('--seeds', type=int, nargs='+', default=[61, 73, 89])
    p.add_argument('--steps', type=int, default=60000)
    p.add_argument('--eval-every', type=int, default=10000)
    p.add_argument('--final-checkpoints', type=int, default=3)
    p.add_argument('--actor-lr', type=float, default=0.0001)
    p.add_argument('--critic-lr', type=float, default=0.0007)
    p.add_argument('--alpha', type=float, default=0.001)
    p.add_argument('--eval-seed-start', type=int, default=30000)
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error('Seeds must be unique')
    if min(a.steps, a.eval_every, a.final_checkpoints) < 1:
        p.error('Steps and intervals must be positive')
    r = avg_demo_batch_run(a.output, backend=a.backend, seeds=a.seeds, steps=a.steps, eval_every=a.eval_every, final_checkpoints=a.final_checkpoints, actor_lr=a.actor_lr, critic_lr=a.critic_lr, alpha=a.alpha, eval_seed_start=a.eval_seed_start, build_dir=a.build_dir)
    print(json.dumps({k: v for (k, v) in r.items() if k not in ('seeds', 'child_audit_sha256')}, indent=2))
    raise SystemExit(0 if r['passed'] else 1)



def normalized_pendulum_batch(output, *, backend='integer', build_dir=None, reference_protocol=None, max_steps=None):
    """Independent seed workers; parent never imports NumPy or PyTorch."""
    if 'torch' in sys.modules: raise RuntimeError('Batch requires a fresh stdlib-only parent')
    reference_protocol=Path(reference_protocol or ROOT/'runs/avg_balance_normalized_h8_deployment_confirmed/protocol.json').resolve()
    reference=json.loads(reference_protocol.read_text()); seeds=reference['training_seeds']
    if backend=='rtl' and build_dir is None: raise ValueError('RTL requires --build-dir')
    output=Path(output).resolve(); output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists(): raise FileExistsError('Choose a fresh output directory')
    protocol={**reference,'schema':'avg-normalized-pendulum-concurrent-v1','backend':backend,
        'reference_protocol':str(reference_protocol),'reference_protocol_sha256':hashlib.sha256(reference_protocol.read_bytes()).hexdigest(),
        'workers':'Separate learner, environment and RNG per seed; all seeds must pass',
        'max_steps_override':max_steps,'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    protocol['reference_source_sha256']=protocol.pop('source_sha256',{})
    protocol['scope']='Independent autonomous integer learning' if backend=='integer' else 'Clocked RTL owns actions and updates; host physics, normalization and noise'
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    jobs=[]; start=time.monotonic()
    try:
        for seed in seeds:
            worker=output/f'worker_{seed}'
            command=[sys.executable,str(ROOT/'scripts/main_flow.py'),'--avg','pendulum','--backend',backend,
                '--reference-protocol',str(reference_protocol),'--seeds',str(seed),'--output',str(worker)]
            if build_dir is not None: command+=['--build-dir',str(Path(build_dir).resolve())]
            if max_steps is not None: command+=['--max-steps',str(max_steps)]
            log=(output/f'worker_{seed}.log').open('w')
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'LC_ALL':'C','LANG':'C'})
            jobs.append({'seed':seed,'process':process,'log':log,'worker':worker,'command':command,'done':False})
        (output/'jobs.json').write_text(json.dumps([{'seed':j['seed'],'pid':j['process'].pid,'command':j['command']} for j in jobs],indent=2)+'\n')
        while not all(j['done'] for j in jobs):
            for job in jobs:
                if not job['done'] and job['process'].poll() is not None:
                    job['done']=True;job['log'].close()
                    print(json.dumps({'seed':job['seed'],'finished':True,'returncode':job['process'].returncode,
                        'elapsed_seconds':round(time.monotonic()-start,1)}),flush=True)
            time.sleep(.25)
    finally:
        for job in jobs:
            if job['process'].poll() is None: job['process'].terminate()
        for job in jobs:
            try: job['process'].wait(timeout=10)
            except subprocess.TimeoutExpired: job['process'].kill();job['process'].wait(timeout=5)
            if not job['log'].closed: job['log'].close()
    results=[];failures=[];hashes={}
    for job in jobs:
        path=job['worker']/'audit.json'
        if not path.exists(): failures.append({'seed':job['seed'],'reason':'Missing worker audit'});continue
        child=json.loads(path.read_text());hashes[str(path.relative_to(output))]=hashlib.sha256(path.read_bytes()).hexdigest()
        if not child['integration_passed'] or [r['seed'] for r in child['seeds']]!=[job['seed']] or child['backend']!=backend:
            failures.append({'seed':job['seed'],'failure':child.get('failure')})
        results.extend(child['seeds'])
        target=job['worker']/f"seed_{job['seed']}"
        if target.exists(): (output/target.name).symlink_to(target.relative_to(output),target_is_directory=True)
    report={'schema':'avg-normalized-pendulum-concurrent-result-v1','backend':backend,
        'passed':not failures and len(results)==len(seeds) and len(seeds)>=5 and all(r['passed'] for r in results),
        'integration_passed':not failures,'failure':failures or None,'seeds':results,
        'elapsed_seconds':time.monotonic()-start,'exact_checks':sum(r['exact_checks'] for r in results),
        'mean_fresh_return':sum(r['fresh_final']['mean'] for r in results)/len(results) if results else None,
        'child_audit_sha256':hashes,'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()}
    (output/'audit.json').write_text(json.dumps(report,indent=2)+'\n');return report


def normalized_pendulum_batch_cli():
    parser=argparse.ArgumentParser(description='Run the confirmed normalized Pendulum protocol across five independent workers')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--backend',choices=['integer','rtl'],default='integer')
    parser.add_argument('--reference-protocol',type=Path);parser.add_argument('--build-dir',type=Path);parser.add_argument('--max-steps',type=int)
    args=parser.parse_args();report=normalized_pendulum_batch(**vars(args))
    print(json.dumps({k:v for k,v in report.items() if k!='seeds'},indent=2));return 0 if report['passed'] else 1


def avg_serial_learning_compare(output,baseline,build_dir):
    """Require complete behavior, stream/state parity and exact RTL provenance."""
    output=Path(output).resolve();baseline=Path(baseline).resolve();build_dir=Path(build_dir).resolve()
    destination=output/'serialization_equivalence.json'
    if destination.exists():raise FileExistsError('Preserve completed serialization comparison')
    current=json.loads((output/'audit.json').read_text());reference=json.loads((baseline/'audit.json').read_text())
    manifest=json.loads((build_dir/'manifest.json').read_text());checks=[];hashes={}
    def same(left,right):
        a=hashlib.sha256(left.read_bytes()).hexdigest();b=hashlib.sha256(right.read_bytes()).hexdigest()
        hashes[str(left)]=a;hashes[str(right)]=b;checks.append({'current':str(left),'baseline':str(right),'equal':a==b})
    for name,digest in manifest['hashes'].items():
        path=build_dir/name;checks.append({'source':str(path),'equal':hashlib.sha256(path.read_bytes()).hexdigest()==digest})
        if path.suffix=='.sv' and path.parent.name=='sources':
            same(path,ROOT/'runs/avg_rtl_sources'/path.name)
    old={r['seed']:r for r in reference['seeds']};new={r['seed']:r for r in current['seeds']}
    seeds=[307,311,313,317,331]
    for seed in seeds:
        rel=Path(f'worker_{seed}/seed_{seed}')
        a=baseline/rel;b=output/rel
        for name in ['initial_state.json','deployed_state.json','evaluations.json','fresh_final.json','transitions.jsonl']:
            same(b/name,a/name)
        for path in sorted(a.glob('state_*.json')):same(b/path.name,path)
        checks.append({'seed':seed,'equal':new[seed]['passed'] and old[seed]['passed'] and new[seed]['steps']==old[seed]['steps']})
    passed=current['passed'] and reference['passed'] and sorted(new)==sorted(old)==sorted(seeds) and all(r['equal'] for r in checks)
    report={'schema':'avg-serialized-learning-equivalence-v1','passed':passed,'training_updates':sum(r['steps'] for r in new.values()),
        'exact_checks':current['exact_checks'],'fresh_episodes':sum(len(r['fresh_final']['returns']) for r in new.values()),
        'baseline':str(baseline),'build_dir':str(build_dir),'checks':checks,'evidence_sha256':hashes,
        'scope':'Complete independent serialized RTL learning; all action/reward streams, saved adaptive states, validation histories and fresh episodes match the prior learner'}
    destination.write_text(json.dumps(report,indent=2)+'\n');return report


def avg_flow_main():
    if '--avg-serial-compare' in sys.argv:
        sys.argv.remove('--avg-serial-compare')
        parser=argparse.ArgumentParser(description='Compare complete serialized RTL learning against the original confirmed learner')
        parser.add_argument('--output',type=Path,required=True)
        parser.add_argument('--baseline',type=Path,default=ROOT/'runs/avg_normalized_h8_live_rtl_confirmation')
        parser.add_argument('--build-dir',type=Path,default=ROOT/'runs/avg_serial_gated_h8_rtl_build')
        result=avg_serial_learning_compare(**vars(parser.parse_args()))
        print(json.dumps({k:v for k,v in result.items() if k not in ('checks','evidence_sha256')},indent=2));return 0 if result['passed'] else 1
    if '--avg-pendulum-batch' in sys.argv:
        sys.argv.remove('--avg-pendulum-batch')
        return normalized_pendulum_batch_cli()
    if '--avg-batch' in sys.argv:
        sys.argv.remove('--avg-batch')
        return avg_demo_batch_cli()
    if '--avg-physical' in sys.argv:
        sys.argv.remove('--avg-physical')
        return avg_physical_flow_main()
    raise SystemExit('Use --avg-pendulum-batch, --avg-physical or --avg-batch; this file also supplies physical-flow helpers.')

if __name__ == '__main__':
    raise SystemExit(avg_flow_main())
