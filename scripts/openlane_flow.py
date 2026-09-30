#!/usr/bin/env python3
"""OpenLane/signoff helpers for main_flow.py."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import csv
from pathlib import Path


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
