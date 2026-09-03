#!/usr/bin/env python3
"""Run the main local-neighbor artifact-to-RTL verification flow."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz"
DEFAULT_SV2V = ROOT / "tools" / "sv2v"
ENGINE_KERNELS = ["encoder", "transition", "decoder", "policy", "value"]
SV2V_ASSIGN_PATTERN = re.compile(
    r"(localparam\s+\[[^\n]+?\]\s+\w+\s*=\s*)'\{\n(.*?)\n\s*\};",
    re.S,
)


def sv_ident(value: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_$]", "_", value)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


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


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def sv_q(value: int) -> str:
    return f"-14'sd{abs(int(value))}" if int(value) < 0 else f"14'sd{int(value)}"


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="ascii"))


def artifact_keys(path: Path) -> set[str]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return set(data.files)


def artifact_hidden(path: Path) -> int:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    return int(meta["hidden"])


def artifact_meta(path: Path) -> dict[str, object]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return json.loads(str(data["meta_json"]))


def artifact_engine_kernels(meta: dict[str, object]) -> list[str]:
    roles = meta.get("roles")
    if isinstance(roles, dict):
        kernels = [kernel for kernel in ENGINE_KERNELS if kernel in roles]
        if kernels:
            missing = [kernel for kernel in ENGINE_KERNELS if kernel not in kernels]
            if missing:
                raise ValueError(f"artifact roles missing engine kernels: {', '.join(missing)}")
            return kernels
    return ENGINE_KERNELS


def physical_fixed_roles(meta: dict[str, object], setting: str) -> set[str]:
    normalized = setting.strip().lower()
    if normalized in {"", "none"}:
        return set()
    if normalized == "auto":
        online = meta.get("online_learning")
        if isinstance(online, dict) and online.get("fixed_g") is True:
            roles = {"value"}
            if online.get("policy_adaptation") == "frozen":
                roles.add("policy")
            return roles
        return set()
    return {role.strip() for role in normalized.split(",") if role.strip()}


def role_tile_plan(manifest: dict[str, object], *, tile_width: int) -> dict[str, object]:
    if tile_width <= 0:
        raise ValueError("tile_width must be positive")
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    pair_plans = []
    total_edges = 0
    total_tiles = 0
    for pair_idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        lower_width = int(pair["lower_width"])
        upper_width = int(pair["upper_width"])
        lower_tiles = (lower_width + tile_width - 1) // tile_width
        upper_tiles = (upper_width + tile_width - 1) // tile_width
        tile_edges: dict[tuple[int, int], list[dict[str, int]]] = {}
        edges = pair["edges"]
        assert isinstance(edges, list)
        for edge_idx, edge in enumerate(edges):
            assert isinstance(edge, dict)
            lower = int(edge["lower"])
            upper = int(edge["upper"])
            lower_tile = lower // tile_width
            upper_tile = upper // tile_width
            key = (lower_tile, upper_tile)
            tile_edges.setdefault(key, []).append(
                {
                    "edge_index": edge_idx,
                    "lower": lower,
                    "upper": upper,
                    "local_lower": lower % tile_width,
                    "local_upper": upper % tile_width,
                    "weight_q": int(edge.get("weight_q", 1024)),
                }
            )
        tiles = []
        for lower_tile in range(lower_tiles):
            for upper_tile in range(upper_tiles):
                edges_here = tile_edges.get((lower_tile, upper_tile), [])
                if not edges_here:
                    continue
                tiles.append(
                    {
                        "lower_tile": lower_tile,
                        "upper_tile": upper_tile,
                        "lower_range": [
                            lower_tile * tile_width,
                            min((lower_tile + 1) * tile_width, lower_width),
                        ],
                        "upper_range": [
                            upper_tile * tile_width,
                            min((upper_tile + 1) * tile_width, upper_width),
                        ],
                        "edge_count": len(edges_here),
                        "edges": edges_here,
                    }
                )
        covered = sum(int(tile["edge_count"]) for tile in tiles)
        expected = int(pair["active_edges"])
        if covered != expected:
            raise ValueError(f"tile plan coverage mismatch for pair {pair_idx}: {covered} != {expected}")
        total_edges += covered
        total_tiles += len(tiles)
        pair_plans.append(
            {
                "pair": pair_idx,
                "from_layer": int(pair["from_layer"]),
                "to_layer": int(pair["to_layer"]),
                "lower_width": lower_width,
                "upper_width": upper_width,
                "lower_tiles": lower_tiles,
                "upper_tiles": upper_tiles,
                "active_tiles": len(tiles),
                "active_edges": covered,
                "tiles": tiles,
            }
        )
    return {
        "kind": "local_neighbor_k_tile_plan",
        "tile_width": tile_width,
        "widths": widths,
        "layers": len(widths),
        "active_edges": total_edges,
        "active_tiles": total_tiles,
        "source_active_edges": int(manifest["active_edges_per_network"]),
        "coverage_ok": total_edges == int(manifest["active_edges_per_network"]),
        "layer_pairs": pair_plans,
    }


def write_role_tile_plan(path: Path, manifest: dict[str, object], *, tile_width: int) -> None:
    plan = role_tile_plan(manifest, tile_width=tile_width)
    if plan["coverage_ok"] is not True:
        raise ValueError(f"tile plan does not cover source graph: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="ascii")


def tile_openlane_manifest(tile: dict[str, object]) -> dict[str, object]:
    lower_range = [int(v) for v in tile["lower_range"]]  # type: ignore[index]
    upper_range = [int(v) for v in tile["upper_range"]]  # type: ignore[index]
    return {
        "networks": 1,
        "logical_neurons_total": (lower_range[1] - lower_range[0]) + (upper_range[1] - upper_range[0]),
        "active_edges_per_network": int(tile["edge_count"]),
    }


def write_tile_manifests(
    *,
    out_dir: Path,
    role: str,
    block_module: str,
    manifest: dict[str, object],
    tile_width: int,
) -> list[tuple[str, Path]]:
    plan = role_tile_plan(manifest, tile_width=tile_width)
    act_kinds = [int(v) for v in manifest.get("act_kinds", [1, 1])]  # type: ignore[arg-type]
    tile_dir = out_dir / "tile_manifests" / block_module
    tile_dir.mkdir(parents=True, exist_ok=True)
    emitted: list[tuple[str, Path]] = []
    for pair in plan["layer_pairs"]:  # type: ignore[index]
        assert isinstance(pair, dict)
        pair_idx = int(pair["pair"])
        pair_act = [act_kinds[pair_idx], act_kinds[pair_idx + 1]]
        for tile in pair["tiles"]:  # type: ignore[index]
            assert isinstance(tile, dict)
            lower_range = [int(v) for v in tile["lower_range"]]  # type: ignore[index]
            upper_range = [int(v) for v in tile["upper_range"]]  # type: ignore[index]
            lower_width = lower_range[1] - lower_range[0]
            upper_width = upper_range[1] - upper_range[0]
            tile_edges = []
            for edge in tile["edges"]:  # type: ignore[index]
                assert isinstance(edge, dict)
                tile_edges.append(
                    {
                        "lower": int(edge["local_lower"]),
                        "upper": int(edge["local_upper"]),
                        "weight_q": int(edge["weight_q"]),
                    }
                )
            tile_module = sv_ident(
                f"{block_module}_p{pair_idx}_lt{int(tile['lower_tile'])}_ut{int(tile['upper_tile'])}"
            )
            tile_manifest = {
                "topology": "local_neighbor_pc",
                "numeric": "q4_10",
                "source_role": role,
                "source_block_module": block_module,
                "source_pair": pair_idx,
                "source_lower_tile": int(tile["lower_tile"]),
                "source_upper_tile": int(tile["upper_tile"]),
                "tile_width": tile_width,
                "widths": [lower_width, upper_width],
                "layers": 2,
                "networks": 1,
                "degree": int(manifest["degree"]),
                "logical_neurons_per_network": lower_width + upper_width,
                "logical_neurons_total": lower_width + upper_width,
                "active_edges_per_network": len(tile_edges),
                "possible_edges_per_network": lower_width * upper_width,
                "edge_density": len(tile_edges) / (lower_width * upper_width) if lower_width and upper_width else 0.0,
                "act_kinds": pair_act,
                "init_bias_q": [
                    [0 for _ in range(lower_width)],
                    [0 for _ in range(upper_width)],
                ],
                "layer_pairs": [
                    {
                        "from_layer": 0,
                        "to_layer": 1,
                        "lower_width": lower_width,
                        "upper_width": upper_width,
                        "degree": int(manifest["degree"]),
                        "active_edges": len(tile_edges),
                        "possible_edges": lower_width * upper_width,
                        "density": len(tile_edges) / (lower_width * upper_width) if lower_width and upper_width else 0.0,
                        "edges": tile_edges,
                    }
                ],
            }
            tile_path = tile_dir / f"{tile_module}.json"
            tile_path.write_text(json.dumps(tile_manifest, indent=2) + "\n", encoding="ascii")
            emitted.append((tile_module, tile_path))
    return emitted


def tile_module_role_from_name(module: str, roles: list[str]) -> tuple[str, str] | None:
    for role in roles:
        marker = f"_{role}_tilemod_"
        if marker in module:
            return role, module.split(marker, 1)[1]
    return None


def one_existing(path: Path) -> str | None:
    return str(path) if path.exists() else None


def newest_run_dir(tile_dir: Path) -> Path | None:
    runs_dir = tile_dir / "runs"
    if not runs_dir.exists():
        return None
    run_dirs = [path for path in runs_dir.iterdir() if path.is_dir()]
    if not run_dirs:
        return None
    return max(run_dirs, key=lambda path: path.stat().st_mtime)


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


def hardened_tile_artifact(tile_dir: Path, roles: list[str]) -> dict[str, object] | None:
    module = tile_dir.name
    parsed = tile_module_role_from_name(module, roles)
    if parsed is None:
        return None
    role, tile_key = parsed
    run_dir = newest_run_dir(tile_dir)
    if run_dir is None:
        return {
            "module": module,
            "role": role,
            "tile_key": tile_key,
            "tile_dir": str(tile_dir),
            "status": "missing_run_dir",
        }

    gds = one_existing(run_dir / "results" / "signoff" / f"{module}.klayout.gds")
    final_def = one_existing(run_dir / "results" / "final" / "def" / f"{module}.def")
    gate_netlist = one_existing(run_dir / "results" / "final" / "verilog" / "gl" / f"{module}.v")
    nl_netlist = one_existing(run_dir / "results" / "final" / "verilog" / "gl" / f"{module}.nl.v")
    metrics = one_existing(run_dir / "reports" / "metrics.csv")
    lef_candidates = sorted(str(path) for path in (run_dir / "results").glob(f"**/{module}*.lef"))
    return {
        "module": module,
        "role": role,
        "tile_key": tile_key,
        "tile_dir": str(tile_dir),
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
    for subdir in ("roles", "hybrid_macro_roles", "statebank_slice_macro_roles"):
        base = role_root / subdir
        if base.exists():
            role_dirs.extend(path for path in base.glob("*") if path.is_dir())
    role_dirs.extend(path for path in role_root.glob("*/hybrid_macro_roles/*") if path.is_dir())
    role_dirs.extend(path for path in role_root.glob("*/statebank_slice_macro_roles/*") if path.is_dir())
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


def write_macro_composition_manifest(
    *,
    path: Path,
    module: str,
    roles: list[str],
    tile_roots: list[Path],
    tilemod_blocks: list[tuple[str, str, dict[str, object]]],
    tile_width: int,
    tilemod_engine_sv: Path,
) -> dict[str, object]:
    found: dict[str, dict[str, object]] = {}
    for root in tile_roots:
        for tile_dir in sorted((root / "tiles").glob("*")):
            if not tile_dir.is_dir():
                continue
            artifact = hardened_tile_artifact(tile_dir, roles)
            if artifact is None:
                continue
            found[str(artifact["module"])] = artifact

    role_plans: dict[str, object] = {}
    missing_tiles: list[str] = []
    incomplete_tiles: list[str] = []
    missing_lef_tiles: list[str] = []
    expected_total = 0
    for role, block_module, manifest in tilemod_blocks:
        plan = role_tile_plan(manifest, tile_width=tile_width)
        role_tiles = []
        for pair in plan["layer_pairs"]:  # type: ignore[index]
            assert isinstance(pair, dict)
            pair_idx = int(pair["pair"])
            for tile in pair["tiles"]:  # type: ignore[index]
                assert isinstance(tile, dict)
                tile_module = sv_ident(
                    f"{block_module}_p{pair_idx}_lt{int(tile['lower_tile'])}_ut{int(tile['upper_tile'])}"
                )
                artifact = found.get(tile_module)
                if artifact is None:
                    missing_tiles.append(tile_module)
                else:
                    if artifact["status"] != "hardened":
                        incomplete_tiles.append(tile_module)
                    if artifact.get("lef") is None:
                        missing_lef_tiles.append(tile_module)
                role_tiles.append(
                    {
                        "module": tile_module,
                        "pair": pair_idx,
                        "lower_tile": int(tile["lower_tile"]),
                        "upper_tile": int(tile["upper_tile"]),
                        "artifact": artifact,
                    }
                )
        expected_total += len(role_tiles)
        role_plans[role] = {
            "role_module": block_module,
            "tile_count": len(role_tiles),
            "tiles": role_tiles,
        }

    status = "macro_inputs_staged"
    if missing_tiles or incomplete_tiles:
        status = "macro_inputs_incomplete"
    elif missing_lef_tiles:
        status = "macro_inputs_staged_needs_lef_export"

    manifest = {
        "kind": "k8_macro_composition_manifest",
        "design_name": module,
        "tile_width": tile_width,
        "tile_roots": [str(path) for path in tile_roots],
        "expected_tiles": expected_total,
        "found_tiles": len(found),
        "hardened_tiles": sum(1 for artifact in found.values() if artifact.get("status") == "hardened"),
        "roles": role_plans,
        "engine_wrapper": str(tilemod_engine_sv),
        "missing_tiles": missing_tiles,
        "incomplete_tiles": incomplete_tiles,
        "missing_lef_tiles": missing_lef_tiles,
        "status": status,
        "next_physical_step": "export per-tile macro LEF, then route role wrappers with hardened K8 tile macros",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    return manifest


def run_openroad_tcl(tcl_path: Path, *, cpus: int, memory: str) -> None:
    tcl_path = tcl_path.resolve()
    pdk_root = os.environ.get("PDK_ROOT", "/home/gregoryv/.ciel")
    image = os.environ.get(
        "OPENLANE_IMAGE",
        "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64",
    )
    run(
        [
            "docker",
            "run",
            "--rm",
            "--memory",
            memory,
            "--cpus",
            str(cpus),
            "-u",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            "/tmp:/tmp",
            "-v",
            f"{ROOT}:{ROOT}",
            "-v",
            f"{pdk_root}:{pdk_root}",
            image,
            "openroad",
            "-no_init",
            str(tcl_path),
        ]
    )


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


def export_macro_lefs(
    *,
    macro_manifest: dict[str, object],
    out_dir: Path,
    cpus: int,
    memory: str,
    selected_roles: set[str] | None = None,
) -> dict[str, object]:
    lefs_dir = out_dir / "lefs"
    lefs_dir.mkdir(parents=True, exist_ok=True)
    exported = 0
    roles = macro_manifest["roles"]
    assert isinstance(roles, dict)
    for role, role_plan in roles.items():
        if selected_roles is not None and role not in selected_roles:
            continue
        assert isinstance(role_plan, dict)
        for tile in role_plan["tiles"]:  # type: ignore[index]
            assert isinstance(tile, dict)
            artifact = tile.get("artifact")
            if not isinstance(artifact, dict):
                continue
            module = str(artifact["module"])
            odb = Path(str(artifact["run_dir"])) / "results" / "routing" / f"{module}.odb"
            if not odb.exists():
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
            exported += 1
    missing_lef_tiles = []
    for role, role_plan in roles.items():
        if selected_roles is not None and role not in selected_roles:
            continue
        assert isinstance(role_plan, dict)
        for tile in role_plan["tiles"]:  # type: ignore[index]
            assert isinstance(tile, dict)
            artifact = tile.get("artifact")
            if isinstance(artifact, dict) and not Path(str(artifact.get("lef", ""))).exists():
                missing_lef_tiles.append(str(artifact["module"]))
    if selected_roles is None:
        macro_manifest["missing_lef_tiles"] = missing_lef_tiles
        macro_manifest["status"] = "macro_inputs_staged" if not missing_lef_tiles else "macro_inputs_staged_needs_lef_export"
    macro_manifest["last_lef_export"] = {
        "selected_roles": sorted(selected_roles) if selected_roles is not None else "all",
        "exported_or_existing": exported,
        "missing_lefs": missing_lef_tiles,
    }
    return macro_manifest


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


def prune_engine_parent_rtl_for_physical(text: str, blocks: list[tuple[str, str, dict[str, object]]]) -> str:
    """Drop unused wide observability buses from the physical macro parent."""
    role_meta: dict[str, dict[str, int]] = {}
    for role, _block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        role_meta[role] = {"top": widths[-1], "max_width": max(widths)}

    policy_idx_bits = clog2_width(role_meta["policy"]["max_width"]) if "policy" in role_meta else 1
    text = re.sub(
        r"input\s+logic\s+signed\s+\[[0-9]+:0\]\s+observation_q_i,",
        "input  logic signed [13:0] observation_value_q_i,",
        text,
    )
    text = re.sub(
        r"input\s+logic\s+signed\s+\[[0-9]+:0\]\s+transition_context_q_i,",
        "input  logic signed [13:0] transition_context_value_q_i,",
        text,
    )
    for signal in ("observation_shift_q", "transition_context_shift_q"):
        text = re.sub(rf"\n\s*logic\s+signed\s+\[[0-9]+:0\]\s+{signal};", "", text)
        text = re.sub(rf"\n\s*{signal}\s*<=\s*'0;", "", text)
        text = re.sub(rf"\n\s*{signal}\s*<=\s*[a-zA-Z0-9_]+;", "", text)
        text = re.sub(rf"\n\s*{signal}\s*<=\s*{signal}\s*>>>\s*14;", "", text)
    text = text.replace("encoder_load_value_q = observation_shift_q[13:0];", "encoder_load_value_q = observation_value_q_i;")
    text = text.replace(
        "transition_load_value_q = transition_context_shift_q[13:0];",
        "transition_load_value_q = transition_context_value_q_i;",
    )

    for port in (
        "latent_state_q_o",
        "decoder_recon_q_o",
        "transition_prediction_q_o",
        "active_edges_per_engine_o",
        "logical_neurons_total_o",
    ):
        text = re.sub(rf"\n\s*output\s+logic\s+signed\s+\[[0-9]+:0\]\s+{port},?", "", text)
        text = re.sub(rf"\n\s*output\s+logic\s+\[[0-9]+:0\]\s+{port},?", "", text)
        text = re.sub(rf"\n\s*assign\s+{port}\s*=.*?;", "", text)
    text = re.sub(
        r"output\s+logic\s+signed\s+\[[0-9]+:0\]\s+action_q_o,",
        f"input  logic [{policy_idx_bits - 1}:0] action_read_index_i,\n    output logic signed [13:0] action_value_q_o,",
        text,
    )
    text = re.sub(r"\n\s*assign\s+action_q_o\s*=.*?;", "\n  assign action_value_q_o = policy_read_value_q;", text)
    text = re.sub(r"\n\s*logic\s+signed\s+\[[0-9]+:0\]\s+latent_shift_q;", "", text)
    text = re.sub(r"\n\s*latent_shift_q\s*<=\s*'0;", "", text)
    text = re.sub(r"\n\s*latent_shift_q\s*<=\s*latent_shift_q\s*>>>\s*14;", "", text)
    text = re.sub(r",(\s*\);)", r"\1", text, count=1)

    for role, _block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        final_bits = q_bus_bits(widths[-1] * networks)
        if role == "encoder":
            idx_bits = clog2_width(widths[-1])
            text = re.sub(
                rf"logic signed \[[0-9]+:0\] {role}_final_x_flat_q;",
                f"logic [{idx_bits - 1}:0] {role}_read_index;\n  logic signed [13:0] {role}_read_value_q;",
                text,
            )
            text = text.replace(
                f"    .final_x_flat_q_o({role}_final_x_flat_q)",
                f"    .read_index_i({role}_read_index),\n    .read_value_q_o({role}_read_value_q)",
            )
            text = text.replace(
                f"    {role}_load_value_q = 14'sd0;",
                f"    {role}_load_value_q = 14'sd0;\n    {role}_read_index = load_idx_q[{idx_bits - 1}:0];",
            )
            text = text.replace("policy_load_value_q = latent_shift_q[13:0];", "policy_load_value_q = encoder_read_value_q;")
            text = text.replace("value_load_value_q = latent_shift_q[13:0];", "value_load_value_q = encoder_read_value_q;")
            text = text.replace("decoder_load_value_q = latent_shift_q[13:0];", "decoder_load_value_q = encoder_read_value_q;")
            text = re.sub(r"\n\s*latent_shift_q <= encoder_final_x_flat_q\[[0-9]+:0\];", "", text)
            continue
        if role in {"decoder", "transition"}:
            text = re.sub(rf"\n\s*logic\s+signed\s+\[[0-9]+:0\]\s+{role}_final_x_flat_q;", "", text)
            text = re.sub(rf",\n\s*\.final_x_flat_q_o\({role}_final_x_flat_q\)", "", text)
        elif role == "policy":
            idx_bits = clog2_width(widths[-1])
            text = re.sub(
                rf"logic signed \[[0-9]+:0\] {role}_final_x_flat_q;",
                f"logic [{idx_bits - 1}:0] {role}_read_index;\n  logic signed [13:0] {role}_read_value_q;",
                text,
            )
            text = text.replace(
                f"    .final_x_flat_q_o({role}_final_x_flat_q)",
                f"    .read_index_i({role}_read_index),\n    .read_value_q_o({role}_read_value_q)",
            )
            text = text.replace(
                f"    {role}_load_value_q = 14'sd0;",
                f"    {role}_load_value_q = 14'sd0;\n    {role}_read_index = action_read_index_i;",
            )
        elif role == "value":
            text = re.sub(
                rf"logic signed \[[0-9]+:0\] {role}_final_x_flat_q;",
                f"logic signed [{final_bits - 1}:0] {role}_final_x_flat_q;",
                text,
            )
    return text


def prune_engine_parent_pin_order_for_physical(path: Path) -> None:
    """Keep the OpenLane pin order aligned with the pruned physical parent."""
    text = path.read_text(encoding="ascii")
    text = text.replace("observation_q_i.*", "observation_value_q_i.*")
    text = text.replace("transition_context_q_i.*", "transition_context_value_q_i.*")
    text = text.replace("transition_context_value_q_i.*\n", "transition_context_value_q_i.*\naction_read_index_i.*\n")
    text = text.replace("action_q_o.*", "action_value_q_o.*")
    for port in (
        "latent_state_q_o.*",
        "decoder_recon_q_o.*",
        "transition_prediction_q_o.*",
        "active_edges_per_engine_o.*",
        "logical_neurons_total_o.*",
    ):
        text = text.replace(f"{port}\n", "")
    path.write_text(text, encoding="ascii")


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


def macro_lef_size(lef: Path) -> tuple[float, float]:
    text = lef.read_text(encoding="ascii", errors="ignore")
    match = re.search(r"\bSIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", text)
    if match is None:
        return 100.0, 100.0
    return float(match.group(1)), float(match.group(2))


def write_repeated_macro_placement_cfg(
    *,
    path: Path,
    instance_names: list[str],
    macro_lef: Path,
    channel: int,
    margin: int,
) -> tuple[str, str]:
    macro_w, macro_h = macro_lef_size(macro_lef)
    cols = max(1, int(math.ceil(math.sqrt(len(instance_names)))))
    rows = max(1, int(math.ceil(len(instance_names) / cols)))
    pitch_x = int(math.ceil(macro_w + channel))
    pitch_y = int(math.ceil(macro_h + channel))
    lines = []
    for idx, name in enumerate(instance_names):
        col = idx % cols
        row = idx // cols
        x = margin + col * pitch_x
        y = margin + row * pitch_y
        lines.append(f"{name} {x} {y} N")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    die_w = margin * 2 + cols * pitch_x
    die_h = margin * 2 + rows * pitch_y
    core_margin = max(100, margin // 2)
    return f"0 0 {die_w} {die_h}", f"{core_margin} {core_margin} {die_w - core_margin} {die_h - core_margin}"


def write_hybrid_macro_placement_cfg(
    *,
    path: Path,
    pair_modules: list[str],
    pair_lefs: list[Path],
    state_instance_names: list[str],
    state_lef: Path,
    channel: int = 500,
    margin: int = 800,
) -> tuple[str, str]:
    lines: list[str] = []
    x = margin
    max_pair_h = 0.0
    for idx, module in enumerate(pair_modules):
        macro_w, macro_h = macro_lef_size(pair_lefs[idx])
        lines.append(f"u_core.u_pair{idx} {int(x)} {margin} N")
        x += macro_w + channel
        max_pair_h = max(max_pair_h, macro_h)

    state_w, state_h = macro_lef_size(state_lef)
    pitch_x = int(math.ceil(state_w + channel))
    pitch_y = int(math.ceil(state_h + channel))
    cols = max(1, int(math.ceil(math.sqrt(len(state_instance_names)))))
    rows = max(1, int(math.ceil(len(state_instance_names) / cols)))
    state_y0 = int(margin + max_pair_h + channel)
    for idx, name in enumerate(state_instance_names):
        col = idx % cols
        row = idx // cols
        lines.append(f"{name} {margin + col * pitch_x} {state_y0 + row * pitch_y} N")

    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    die_w = max(int(x + margin), margin * 2 + cols * pitch_x)
    die_h = state_y0 + rows * pitch_y + margin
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
    blackboxes = write_role_blackboxes(
        rtl_dir=rtl_dir,
        blocks=blocks,
        role_manifest=role_manifest,
        out_path=src_dir / f"{module}_role_blackboxes.sv",
    )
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
    die_area, core_area = write_role_macro_placement_cfg(
        path=macro_placement,
        role_manifest=role_manifest,
        blocks=blocks,
        outer_io=role_local_parent,
    )
    pin_order = work_dir / "pin_order.cfg"
    if role_local_parent:
        write_role_local_access_parent_pin_order(pin_order, blocks)
    else:
        write_serial_role_access_parent_pin_order(pin_order)
    write_openlane_config(
        work_dir=work_dir,
        module=module,
        verilog_files=[lowered_v],
        pin_order=pin_order,
        die_area=die_area,
        core_area=core_area,
        density=0.25,
        clock_period=clock_period,
        core_util=core_util,
        heuristic_diodes=heuristic_diodes,
        diode_on_ports=diode_on_ports,
        grt_ant_iters=grt_ant_iters,
        grt_ant_margin=grt_ant_margin,
        placement_density=placement_density,
        extra_lefs=lefs,
        extra_gds_files=gds_files,
        verilog_blackboxes=[bb_lowered_v],
        macro_placement_cfg=macro_placement,
        extra_config={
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
        },
    )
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


def split_tilemod_role_for_macros(
    *,
    source_sv: Path,
    top_module: str,
    out_dir: Path,
) -> tuple[Path, Path, list[str]]:
    text = source_sv.read_text(encoding="ascii")
    module_re = re.compile(r"^module\s+([a-zA-Z_][a-zA-Z0-9_$]*)\b", re.M)
    matches = list(module_re.finditer(text))
    module_ranges: list[tuple[str, int, int]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end_match = re.search(r"^endmodule\b", text[start:], re.M)
        if end_match is None:
            raise ValueError(f"missing endmodule after {match.group(1)}")
        end = start + end_match.end()
        module_ranges.append((match.group(1), start, end))

    tile_modules: list[str] = []
    blackbox_chunks: list[str] = ["/// sta-blackbox", "`timescale 1ns/1ps", "`default_nettype none", ""]
    role_body = None
    for name, start, end in module_ranges:
        block = text[start:end]
        if name == top_module:
            role_body = block
            continue
        tile_modules.append(name)
        header_end = block.find(");")
        if header_end < 0:
            raise ValueError(f"cannot find port header for {name}")
        header = block[: header_end + 2]
        blackbox_chunks.extend(["(* blackbox *)", header, "endmodule", ""])
    if role_body is None:
        raise ValueError(f"top module not found in {source_sv}: {top_module}")

    out_dir.mkdir(parents=True, exist_ok=True)
    blackbox_sv = out_dir / f"{top_module}_tile_blackboxes.sv"
    macro_sv = out_dir / f"{top_module}_macro_wrapper.sv"
    blackbox_sv.write_text("\n".join(blackbox_chunks), encoding="ascii")
    macro_sv.write_text(
        "\n".join(["`timescale 1ns/1ps", "`default_nettype none", "", role_body, ""]),
        encoding="ascii",
    )
    return macro_sv, blackbox_sv, tile_modules


def remove_sv_module(text: str, module: str) -> str:
    module_re = re.compile(rf"^module\s+{re.escape(module)}\b", re.M)
    match = module_re.search(text)
    if match is None:
        return text
    end_match = re.search(r"^endmodule\b", text[match.start() :], re.M)
    if end_match is None:
        raise ValueError(f"missing endmodule after {module}")
    return text[: match.start()] + text[match.start() + end_match.end() :]


def statebank_slice_blackbox_sv(path: Path, *, module: str, slice_width: int, emit_flat_output: bool) -> Path:
    idx_addr_w = clog2_width(slice_width)
    ports = [
        "    input  logic clk",
        "    input  logic rst_n",
        "    input  logic state_reset_i",
        "    input  logic [0:0] network_i",
        f"    input  logic [{idx_addr_w - 1}:0] read_index_i",
        "    input  logic load_x_i",
        "    input  logic [0:0] load_network_i",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i",
        "    input  logic signed [13:0] load_value_q_i",
        "    input  logic init_i",
        f"    input  logic [{idx_addr_w - 1}:0] init_index_i",
        "    input  logic signed [13:0] init_bias_q_i",
        "    input  logic pred_accum_i",
        f"    input  logic [{idx_addr_w - 1}:0] pred_index_i",
        "    input  logic signed [13:0] pred_value_q_i",
        "    input  logic eps_i",
        f"    input  logic [{idx_addr_w - 1}:0] eps_index_i",
        "    input  logic back_accum_i",
        f"    input  logic [{idx_addr_w - 1}:0] back_index_i",
        "    input  logic signed [13:0] back_value_q_i",
        "    input  logic state_apply_i",
        f"    input  logic [{idx_addr_w - 1}:0] state_index_i",
        "    input  logic signed [13:0] state_delta_q_i",
        "    output logic signed [13:0] x_state_read_q_o",
        "    output logic signed [13:0] x_tick_read_q_o",
        "    output logic signed [13:0] eps_read_q_o",
        "    output logic signed [13:0] mu_read_q_o",
        "    output logic signed [13:0] back_read_q_o",
    ]
    if emit_flat_output:
        ports.append(f"    output logic signed [{slice_width * 14 - 1}:0] x_state_flat_q_o")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "/// sta-blackbox",
                "`timescale 1ns/1ps",
                "`default_nettype none",
                "",
                "(* blackbox *)",
                f"module {module} (",
                ",\n".join(ports),
                ");",
                "endmodule",
                "",
                "`default_nettype wire",
                "",
            ]
        ),
        encoding="ascii",
    )
    return path


def split_pairmod_role_for_macros(
    *,
    source_sv: Path,
    top_module: str,
    out_dir: Path,
) -> tuple[Path, Path, list[str]]:
    text = source_sv.read_text(encoding="ascii")
    module_re = re.compile(r"^module\s+([a-zA-Z_][a-zA-Z0-9_$]*)\b", re.M)
    matches = list(module_re.finditer(text))
    module_ranges: list[tuple[str, int, int]] = []
    for match in matches:
        start = match.start()
        end_match = re.search(r"^endmodule\b", text[start:], re.M)
        if end_match is None:
            raise ValueError(f"missing endmodule after {match.group(1)}")
        module_ranges.append((match.group(1), start, start + end_match.end()))

    pair_modules: list[str] = []
    role_body = None
    blackbox_chunks = ["/// sta-blackbox", "`timescale 1ns/1ps", "`default_nettype none", ""]
    for name, start, end in module_ranges:
        block = text[start:end]
        if name == top_module:
            role_body = block
            continue
        if name.startswith(f"{top_module}_p"):
            pair_modules.append(name)
            header_end = block.find(");")
            if header_end < 0:
                raise ValueError(f"cannot find port header for {name}")
            blackbox_chunks.extend(["(* blackbox *)", block[: header_end + 2], "endmodule", ""])
    if role_body is None:
        raise ValueError(f"top module not found in {source_sv}: {top_module}")
    if not pair_modules:
        raise ValueError(f"no pair macro modules found in {source_sv}")

    out_dir.mkdir(parents=True, exist_ok=True)
    macro_sv = out_dir / f"{top_module}_pair_macro_wrapper.sv"
    blackbox_sv = out_dir / f"{top_module}_pair_blackboxes.sv"
    macro_sv.write_text(
        "\n".join(["`timescale 1ns/1ps", "`default_nettype none", "", role_body, ""]),
        encoding="ascii",
    )
    blackbox_sv.write_text("\n".join(blackbox_chunks), encoding="ascii")
    return macro_sv, blackbox_sv, pair_modules


def pair_blackboxes_from_role(
    path: Path,
    *,
    source_top_module: str,
    replacement_modules: list[str],
) -> Path:
    text = path.read_text(encoding="ascii")
    chunks = ["/// sta-blackbox", "`timescale 1ns/1ps", "`default_nettype none", ""]
    for idx, replacement_module in enumerate(replacement_modules):
        source_module = sv_ident(f"{source_top_module}_p{idx}")
        module_re = re.compile(rf"^module\s+{re.escape(source_module)}\b", re.M)
        match = module_re.search(text)
        if match is None:
            raise ValueError(f"missing pair module {source_module} in {path}")
        end_match = re.search(r"^endmodule\b", text[match.start() :], re.M)
        if end_match is None:
            raise ValueError(f"missing endmodule after {source_module}")
        block = text[match.start() : match.start() + end_match.end()]
        header_end = block.find(");")
        if header_end < 0:
            raise ValueError(f"cannot find port header for {source_module}")
        header = block[: header_end + 2].replace(source_module, replacement_module, 1)
        chunks.extend(["(* blackbox *)", header, "endmodule", ""])
    out = path.with_name(f"{source_top_module}_pair_blackboxes.sv")
    out.write_text("\n".join(chunks), encoding="ascii")
    return out


def export_pair_macro_lefs(
    *,
    pair_dirs: dict[str, str],
    out_dir: Path,
    openlane_run_tag: str,
    cpus: int,
    memory: str,
) -> dict[str, dict[str, str]]:
    lefs_dir = out_dir / "pair_lefs"
    lefs_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, str]] = {}
    for pair_key, pair_dir_text in pair_dirs.items():
        pair_dir = Path(pair_dir_text)
        module = pair_dir.name
        run_dir = pair_dir / "runs" / f"{openlane_run_tag}_{pair_key}"
        odb = run_dir / "results" / "routing" / f"{module}.odb"
        gds = run_dir / "results" / "signoff" / f"{module}.klayout.gds"
        if not odb.exists():
            raise ValueError(f"missing pair ODB for {pair_key}: {odb}")
        if not gds.exists():
            raise ValueError(f"missing pair GDS for {pair_key}: {gds}")
        lef = lefs_dir / f"{module}.lef"
        if not lef.exists():
            tcl_path = out_dir / f"export_{module}.tcl"
            tcl_path.write_text(
                "\n".join([f"read_db {odb.resolve()}", f"write_abstract_lef {lef.resolve()}", "exit", ""]),
                encoding="ascii",
            )
            run_openroad_tcl(tcl_path, cpus=cpus, memory=memory)
            simplify_macro_lef_for_parent(lef)
        artifacts[pair_key] = {"module": module, "odb": str(odb), "gds": str(gds), "lef": str(lef)}
    return artifacts


def write_pair_macro_placement_cfg(
    *,
    path: Path,
    pair_modules: list[str],
    pitch_x: int = 2500,
    margin: int = 500,
) -> tuple[str, str]:
    lines = []
    for idx, _module in enumerate(pair_modules):
        x = margin + idx * pitch_x
        y = margin
        lines.append(f"u_core.u_pair{idx} {x} {y} N")
    die_w = margin * 2 + max(1, len(pair_modules)) * pitch_x
    die_h = 6000
    core_margin = 200
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return f"0 0 {die_w} {die_h}", f"{core_margin} {core_margin} {die_w - core_margin} {die_h - core_margin}"


def prepare_pair_macro_role_openlane(
    *,
    work_dir: Path,
    role: str,
    role_module: str,
    role_sv: Path,
    role_manifest: dict[str, object],
    rtl_dir: Path,
    pair_artifacts: dict[str, dict[str, str]],
    clock_period: float,
    rtl_style: str,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    core_util: int,
    placement_density: float | None,
) -> None:
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    macro_sv, blackbox_sv, pair_modules = split_pairmod_role_for_macros(
        source_sv=role_sv,
        top_module=role_module,
        out_dir=src_dir,
    )
    base_module = role_module.removesuffix("_pairmod")
    support_sv = [rtl_dir / f"{base_module}_pkg.sv"]

    bb_raw_v = src_dir / f"{role_module}_pair_blackboxes.sv2v.raw.v"
    bb_lowered_v = src_dir / f"{role_module}_pair_blackboxes.sv2v.yosys.v"
    with bb_raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run([str(DEFAULT_SV2V), str(blackbox_sv)], check=True, stdout=handle)
    bb_lowered_v.write_text("/// sta-blackbox\n" + bb_raw_v.read_text(encoding="utf-8"), encoding="utf-8")

    lefs: list[Path] = []
    gds_files: list[Path] = []
    for idx, module_name in enumerate(pair_modules):
        pair_key = f"{role}_p{idx}"
        artifact = pair_artifacts.get(pair_key)
        if artifact is None:
            raise ValueError(f"missing hardened pair macro for {pair_key}")
        if artifact["module"] != module_name:
            raise ValueError(f"pair module mismatch for {pair_key}: {artifact['module']} != {module_name}")
        lefs.append(Path(artifact["lef"]))
        gds_files.append(Path(artifact["gds"]))

    macro_placement = work_dir / "macro_placement.cfg"
    die_area, core_area = write_pair_macro_placement_cfg(path=macro_placement, pair_modules=pair_modules)
    prepare_block_openlane(
        work_dir=work_dir,
        module=role_module,
        block_sv=macro_sv,
        support_sv=support_sv,
        role_name=role,
        manifest=role_manifest,
        clock_period=clock_period,
        rtl_style=rtl_style,
        heuristic_diodes=heuristic_diodes,
        diode_on_ports=diode_on_ports,
        grt_ant_iters=grt_ant_iters,
        grt_ant_margin=grt_ant_margin,
        core_util=core_util,
        placement_density=placement_density,
        extra_lefs=lefs,
        extra_gds_files=gds_files,
        verilog_blackboxes=[bb_lowered_v],
        macro_placement_cfg=macro_placement,
        die_area_override=die_area,
        core_area_override=core_area,
        extra_config={
            "PL_TARGET_DENSITY": placement_density if placement_density is not None else 0.18,
            "FP_PDN_ENABLE_MACROS_GRID": 0,
            "FP_PDN_CHECK_NODES": 0,
            "RUN_TAP_DECAP_INSERTION": 0,
            "GRT_ADJUSTMENT": 0.30,
            "GRT_REPAIR_ANTENNAS": False,
            "DRT_OPT_ITERS": 16,
        },
    )
    manifest_path = work_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="ascii"))
    manifest.update(
        {
            "kind": "scalar_pair_macro_role_parent",
            "role": role,
            "pair_modules": pair_modules,
            "pair_artifacts": pair_artifacts,
            "blackbox_verilog": str(bb_lowered_v),
            "extra_lefs": [str(path) for path in lefs],
            "extra_gds_files": [str(path) for path in gds_files],
            "macro_placement_cfg": str(macro_placement),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")


def write_macro_placement_cfg(
    *,
    path: Path,
    role_plan: dict[str, object],
    pitch_x: int = 9500,
    pitch_y: int = 9500,
    margin: int = 1500,
) -> tuple[str, str]:
    tiles = role_plan["tiles"]
    assert isinstance(tiles, list)
    cols = max(1, int(len(tiles) ** 0.5 + 0.999))
    rows = (len(tiles) + cols - 1) // cols
    lines = []
    for idx, tile in enumerate(tiles):
        assert isinstance(tile, dict)
        tile_key = str(tile["module"]).split("_tilemod_", 1)[1]
        x = margin + (idx % cols) * pitch_x
        y = margin + (idx // cols) * pitch_y
        lines.append(f"u_{tile_key} {x} {y} N")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    die_w = margin * 2 + cols * pitch_x
    die_h = margin * 2 + rows * pitch_y
    core_margin = max(100, margin // 2)
    return f"0 0 {die_w} {die_h}", f"{core_margin} {core_margin} {die_w - core_margin} {die_h - core_margin}"


def prepare_role_macro_openlane(
    *,
    work_dir: Path,
    role: str,
    role_module: str,
    role_sv: Path,
    role_manifest: dict[str, object],
    macro_manifest: dict[str, object],
    rtl_dir: Path,
    clock_period: float,
    rtl_style: str,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    core_util: int,
    placement_density: float | None,
) -> None:
    role_plans = macro_manifest["roles"]
    assert isinstance(role_plans, dict)
    role_plan = role_plans[role]
    assert isinstance(role_plan, dict)
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    macro_sv, blackbox_sv, tile_modules = split_tilemod_role_for_macros(
        source_sv=role_sv,
        top_module=role_module,
        out_dir=src_dir,
    )
    pkg = rtl_dir / f"{role_module.removesuffix('_tilemod')}_pkg.sv"
    copied_sources = []
    if pkg.exists():
        dst = src_dir / pkg.name
        shutil.copy2(pkg, dst)
        copied_sources.append(dst)
    copied_sources.append(macro_sv)

    raw_v = src_dir / f"{role_module}.sv2v.raw.v"
    lowered_v = src_dir / f"{role_module}.sv2v.yosys.v"
    cmd = [str(DEFAULT_SV2V), f"-I{src_dir}", f"--top={role_module}", *[str(src) for src in copied_sources]]
    with raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)
    lowered, rewrites = rewrite_sv2v_for_yosys(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    bb_raw_v = src_dir / f"{role_module}_blackboxes.sv2v.raw.v"
    bb_lowered_v = src_dir / f"{role_module}_blackboxes.sv2v.yosys.v"
    with bb_raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run([str(DEFAULT_SV2V), str(blackbox_sv)], check=True, stdout=handle)
    bb_lowered_v.write_text("/// sta-blackbox\n" + bb_raw_v.read_text(encoding="utf-8"), encoding="utf-8")

    lefs: list[Path] = []
    gds_files: list[Path] = []
    for tile in role_plan["tiles"]:  # type: ignore[index]
        assert isinstance(tile, dict)
        artifact = tile["artifact"]
        assert isinstance(artifact, dict)
        lefs.append(Path(str(artifact["lef"])))
        gds_files.append(Path(str(artifact["gds"])))

    macro_placement = work_dir / "macro_placement.cfg"
    die_area, core_area = write_macro_placement_cfg(path=macro_placement, role_plan=role_plan)
    pin_order = work_dir / "pin_order.cfg"
    write_block_pin_order(pin_order)
    write_openlane_config(
        work_dir=work_dir,
        module=role_module,
        verilog_files=[lowered_v],
        pin_order=pin_order,
        die_area=die_area,
        core_area=core_area,
        density=0.55,
        clock_period=clock_period,
        core_util=core_util,
        heuristic_diodes=heuristic_diodes,
        diode_on_ports=diode_on_ports,
        grt_ant_iters=grt_ant_iters,
        grt_ant_margin=grt_ant_margin,
        placement_density=placement_density,
        extra_lefs=lefs,
        # Keep child GDS out of the parent place/route database. The parent
        # needs LEF abstracts for macro pins/obstructions; full GDS is merged
        # at signoff, otherwise OpenROAD sees the child standard cells too.
        extra_gds_files=[],
        verilog_blackboxes=[bb_lowered_v],
        macro_placement_cfg=macro_placement,
        extra_config={
            "PL_TARGET_DENSITY": 0.55,
            "FP_PDN_ENABLE_MACROS_GRID": 0,
            "FP_PDN_CHECK_NODES": 0,
            "RUN_TAP_DECAP_INSERTION": 0,
        },
    )
    (work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": role_module,
                "kind": "k8_tile_macro_role_wrapper",
                "role": role,
                "rtl_style": rtl_style,
                "tile_modules": tile_modules,
                "tile_count": len(tile_modules),
                "source_sv": str(role_sv),
                "macro_wrapper_sv": str(macro_sv),
                "blackbox_sv": str(blackbox_sv),
                "lowered_verilog": str(lowered_v),
                "blackbox_verilog": str(bb_lowered_v),
                "extra_lefs": [str(path) for path in lefs],
                "extra_gds_files": [str(path) for path in gds_files],
                "macro_placement_cfg": str(macro_placement),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )


def prepare_statebank_slice_macro_role_openlane(
    *,
    work_dir: Path,
    role: str,
    role_module: str,
    role_sv: Path,
    role_manifest: dict[str, object],
    rtl_dir: Path,
    slice_macro_module: str,
    slice_macro_lef: Path,
    slice_macro_gds: Path,
    slice_width: int,
    clock_period: float,
    rtl_style: str,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    core_util: int,
    placement_density: float | None,
) -> None:
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    private_slice = sv_ident(f"{role_module}_state_bank_slice{slice_width}")
    role_text = role_sv.read_text(encoding="ascii")
    role_text = remove_sv_module(role_text, private_slice)
    role_text = role_text.replace(private_slice, slice_macro_module)
    core_module = f"{role_module}_core"
    role_text = re.sub(rf"\bmodule\s+{re.escape(role_module)}\b", f"module {core_module}", role_text, count=1)
    macro_sv = src_dir / f"{core_module}.sv"
    macro_sv.write_text(role_text, encoding="ascii")
    wrapper_sv = src_dir / f"{role_module}.sv"
    write_slim_role_wrapper(
        wrapper_sv,
        module=role_module,
        core_module=core_module,
        role=role,
        manifest=role_manifest,
        serial_final_readout=role in {"encoder", "decoder", "transition", "policy"},
    )

    base_role_module = role_module
    phys_suffix = f"_statebank_slice{slice_width}_phys"
    slice_suffix = f"_statebank_slice{slice_width}"
    if base_role_module.endswith(phys_suffix):
        base_role_module = base_role_module[: -len(phys_suffix)]
    elif base_role_module.endswith(slice_suffix):
        base_role_module = base_role_module[: -len(slice_suffix)]
    pkg = rtl_dir / f"{base_role_module}_pkg.sv"
    copied_sources = []
    if pkg.exists():
        dst = src_dir / pkg.name
        shutil.copy2(pkg, dst)
        copied_sources.append(dst)
    copied_sources.append(macro_sv)
    copied_sources.append(wrapper_sv)

    raw_v = src_dir / f"{role_module}.sv2v.raw.v"
    lowered_v = src_dir / f"{role_module}.sv2v.yosys.v"
    cmd = [str(DEFAULT_SV2V), f"-I{src_dir}", f"--top={role_module}", *[str(src) for src in copied_sources]]
    with raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)
    lowered, rewrites = rewrite_sv2v_for_yosys(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    blackbox_sv = statebank_slice_blackbox_sv(
        src_dir / f"{slice_macro_module}_blackbox.sv",
        module=slice_macro_module,
        slice_width=slice_width,
        emit_flat_output=False,
    )
    bb_raw_v = src_dir / f"{slice_macro_module}_blackbox.sv2v.raw.v"
    bb_lowered_v = src_dir / f"{slice_macro_module}_blackbox.sv2v.yosys.v"
    with bb_raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run([str(DEFAULT_SV2V), str(blackbox_sv)], check=True, stdout=handle)
    bb_lowered_v.write_text("/// sta-blackbox\n" + bb_raw_v.read_text(encoding="utf-8"), encoding="utf-8")

    widths = [int(v) for v in role_manifest["widths"]]  # type: ignore[index]
    slice_count = sum((width + slice_width - 1) // slice_width for width in widths)
    macro_placement = work_dir / "macro_placement.cfg"
    die_area, core_area = write_repeated_macro_placement_cfg(
        path=macro_placement,
        instance_names=[
            f"u_core.u_state_l{layer_idx}_s{slice_idx}"
            for layer_idx, width in enumerate(widths)
            for slice_idx in range((width + slice_width - 1) // slice_width)
        ],
        macro_lef=slice_macro_lef,
        channel=650,
        margin=500,
    )
    pin_order = work_dir / "pin_order.cfg"
    write_role_parent_pin_order(pin_order, role=role, emit_final=role == "value")
    write_openlane_config(
        work_dir=work_dir,
        module=role_module,
        verilog_files=[lowered_v],
        pin_order=pin_order,
        die_area=die_area,
        core_area=core_area,
        density=0.28,
        clock_period=clock_period,
        core_util=core_util,
        heuristic_diodes=heuristic_diodes,
        diode_on_ports=diode_on_ports,
        grt_ant_iters=grt_ant_iters,
        grt_ant_margin=grt_ant_margin,
        placement_density=placement_density,
        extra_lefs=[slice_macro_lef],
        extra_gds_files=[slice_macro_gds],
        verilog_blackboxes=[bb_lowered_v],
        macro_placement_cfg=macro_placement,
        extra_config={
            "PL_TARGET_DENSITY": placement_density if placement_density is not None else 0.28,
            "GRT_ADJUSTMENT": 0.35,
            "DRT_OPT_ITERS": 32,
            "FP_PDN_ENABLE_MACROS_GRID": 0,
            "FP_PDN_CHECK_NODES": 0,
            "RUN_TAP_DECAP_INSERTION": 0,
        },
    )
    (work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": role_module,
                "kind": "statebank_slice_macro_role_wrapper",
                "role": role,
                "rtl_style": rtl_style,
                "slice_macro_module": slice_macro_module,
                "slice_width": slice_width,
                "slice_count": slice_count,
                "source_sv": str(role_sv),
                "core_sv": str(macro_sv),
                "macro_wrapper_sv": str(wrapper_sv),
                "lowered_verilog": str(lowered_v),
                "blackbox_verilog": str(bb_lowered_v),
                "extra_lefs": [str(slice_macro_lef)],
                "extra_gds_files": [str(slice_macro_gds)],
                "macro_placement_cfg": str(macro_placement),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )


def prepare_hybrid_macro_role_openlane(
    *,
    work_dir: Path,
    role: str,
    role_module: str,
    role_sv: Path,
    role_manifest: dict[str, object],
    rtl_dir: Path,
    slice_macro_module: str,
    slice_macro_lef: Path,
    slice_macro_gds: Path,
    slice_width: int,
    pair_artifacts: dict[str, dict[str, str]],
    clock_period: float,
    rtl_style: str,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    core_util: int,
    placement_density: float | None,
) -> None:
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    private_slice = sv_ident(f"{role_module}_state_bank_slice{slice_width}")
    role_text = role_sv.read_text(encoding="ascii")
    role_text = remove_sv_module(role_text, private_slice)
    role_text = role_text.replace(private_slice, slice_macro_module)

    pair_list = role_manifest["layer_pairs"]
    assert isinstance(pair_list, list)
    pair_modules: list[str] = []
    pair_lefs: list[Path] = []
    pair_gds: list[Path] = []
    for pair in pair_list:
        assert isinstance(pair, dict)
        pair_idx = int(pair["from_layer"])
        pair_key = f"{role}_p{pair_idx}"
        artifact = pair_artifacts.get(pair_key)
        if artifact is None:
            raise ValueError(f"missing hardened pair macro for {pair_key}")
        old_pair_module = sv_ident(f"{role_module}_p{pair_idx}")
        new_pair_module = str(artifact["module"])
        role_text = remove_sv_module(role_text, old_pair_module)
        role_text = role_text.replace(old_pair_module, new_pair_module)
        pair_modules.append(new_pair_module)
        pair_lefs.append(Path(artifact["lef"]))
        pair_gds.append(Path(artifact["gds"]))

    core_module = f"{role_module}_core"
    role_text = re.sub(rf"\bmodule\s+{re.escape(role_module)}\b", f"module {core_module}", role_text, count=1)
    core_sv = src_dir / f"{core_module}.sv"
    core_sv.write_text(role_text, encoding="ascii")
    wrapper_sv = src_dir / f"{role_module}.sv"
    write_slim_role_wrapper(
        wrapper_sv,
        module=role_module,
        core_module=core_module,
        role=role,
        manifest=role_manifest,
        serial_final_readout=role in {"encoder", "decoder", "transition", "policy"},
    )

    base_role_module = role_module.removesuffix(f"_statebank_slice{slice_width}_phys")
    pkg = rtl_dir / f"{base_role_module}_pkg.sv"
    sources = []
    if pkg.exists():
        dst = src_dir / pkg.name
        shutil.copy2(pkg, dst)
        sources.append(dst)
    sources.extend([core_sv, wrapper_sv])

    raw_v = src_dir / f"{role_module}.sv2v.raw.v"
    lowered_v = src_dir / f"{role_module}.sv2v.yosys.v"
    with raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run([str(DEFAULT_SV2V), f"-I{src_dir}", f"--top={role_module}", *[str(src) for src in sources]], check=True, stdout=handle)
    lowered, rewrites = rewrite_sv2v_for_yosys(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    blackboxes: list[Path] = []
    slice_bb = statebank_slice_blackbox_sv(
        src_dir / f"{slice_macro_module}_blackbox.sv",
        module=slice_macro_module,
        slice_width=slice_width,
        emit_flat_output=False,
    )
    pair_bb_src = pair_blackboxes_from_role(role_sv, source_top_module=role_module, replacement_modules=pair_modules)
    pair_bb = src_dir / pair_bb_src.name
    if pair_bb_src != pair_bb:
        shutil.copy2(pair_bb_src, pair_bb)
    for bb_sv in (slice_bb, pair_bb):
        bb_raw_v = src_dir / f"{bb_sv.stem}.sv2v.raw.v"
        bb_lowered_v = src_dir / f"{bb_sv.stem}.sv2v.yosys.v"
        with bb_raw_v.open("w", encoding="utf-8") as handle:
            subprocess.run([str(DEFAULT_SV2V), str(bb_sv)], check=True, stdout=handle)
        bb_lowered_v.write_text("/// sta-blackbox\n" + bb_raw_v.read_text(encoding="utf-8"), encoding="utf-8")
        blackboxes.append(bb_lowered_v)

    widths = [int(v) for v in role_manifest["widths"]]  # type: ignore[index]
    state_instances = [
        f"u_core.u_state_l{layer_idx}_s{slice_idx}"
        for layer_idx, width in enumerate(widths)
        for slice_idx in range((width + slice_width - 1) // slice_width)
    ]
    macro_placement = work_dir / "macro_placement.cfg"
    die_area, core_area = write_hybrid_macro_placement_cfg(
        path=macro_placement,
        pair_modules=pair_modules,
        pair_lefs=pair_lefs,
        state_instance_names=state_instances,
        state_lef=slice_macro_lef,
    )
    pin_order = work_dir / "pin_order.cfg"
    write_role_parent_pin_order(pin_order, role=role, emit_final=role == "value")
    write_openlane_config(
        work_dir=work_dir,
        module=role_module,
        verilog_files=[lowered_v],
        pin_order=pin_order,
        die_area=die_area,
        core_area=core_area,
        density=0.16,
        clock_period=clock_period,
        core_util=core_util,
        heuristic_diodes=heuristic_diodes,
        diode_on_ports=diode_on_ports,
        grt_ant_iters=grt_ant_iters,
        grt_ant_margin=grt_ant_margin,
        placement_density=placement_density,
        extra_lefs=[*pair_lefs, slice_macro_lef],
        extra_gds_files=[*pair_gds, slice_macro_gds],
        verilog_blackboxes=blackboxes,
        macro_placement_cfg=macro_placement,
        extra_config={
            "PL_TARGET_DENSITY": placement_density if placement_density is not None else 0.16,
            "CELL_PAD": 4,
            "GPL_CELL_PADDING": 4,
            "DPL_CELL_PADDING": 4,
            "GRT_ADJUSTMENT": 0.25,
            "GRT_REPAIR_ANTENNAS": False,
            "GRT_ANT_ITERS": 0,
            "GRT_MAX_DIODE_INS_ITERS": 0,
            "DRT_OPT_ITERS": 64,
            "FP_PDN_ENABLE_MACROS_GRID": 0,
            "FP_PDN_CHECK_NODES": 0,
            "RUN_TAP_DECAP_INSERTION": 0,
        },
    )
    (work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": role_module,
                "kind": "hybrid_pair_statebank_macro_role",
                "role": role,
                "pair_macros": pair_modules,
                "statebank_slice_macro": slice_macro_module,
                "statebank_slice_instances": len(state_instances),
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )


def tiled_role_manifest(manifest: dict[str, object], *, tile_width: int) -> dict[str, object]:
    rebuilt = json.loads(json.dumps(manifest))
    plan = role_tile_plan(manifest, tile_width=tile_width)
    rebuilt_pairs = []
    for original_pair, pair_plan in zip(manifest["layer_pairs"], plan["layer_pairs"]):  # type: ignore[index]
        assert isinstance(original_pair, dict)
        assert isinstance(pair_plan, dict)
        edges_by_index: dict[int, dict[str, int]] = {}
        for tile in pair_plan["tiles"]:  # type: ignore[index]
            assert isinstance(tile, dict)
            for edge in tile["edges"]:  # type: ignore[index]
                assert isinstance(edge, dict)
                edges_by_index[int(edge["edge_index"])] = {
                    "lower": int(edge["lower"]),
                    "upper": int(edge["upper"]),
                    "weight_q": int(edge["weight_q"]),
                }
        rebuilt_pair = dict(original_pair)
        rebuilt_pair["edges"] = [edges_by_index[idx] for idx in sorted(edges_by_index)]
        rebuilt_pair["active_edges"] = len(rebuilt_pair["edges"])
        rebuilt_pairs.append(rebuilt_pair)
    rebuilt["layer_pairs"] = rebuilt_pairs
    rebuilt["physical_tiling"] = {
        "kind": "k_tile_rebuilt_role",
        "tile_width": tile_width,
        "source_active_edges": int(manifest["active_edges_per_network"]),
        "rebuilt_active_edges": sum(int(pair["active_edges"]) for pair in rebuilt_pairs),
    }
    if rebuilt["physical_tiling"]["source_active_edges"] != rebuilt["physical_tiling"]["rebuilt_active_edges"]:  # type: ignore[index]
        raise ValueError("rebuilt tiled role edge count mismatch")
    return rebuilt


def write_tile_module_role_rtl(
    path: Path,
    *,
    module: str,
    pkg_module: str,
    manifest: dict[str, object],
    tile_width: int,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    pair_addr_w = clog2_width(max(layers - 1, 1))
    edge_addr_w = clog2_width(max_edges)
    plan = role_tile_plan(manifest, tile_width=tile_width)

    tile_defs: list[str] = []
    tile_insts: list[str] = []
    tile_selects: list[str] = []
    for pair in plan["layer_pairs"]:  # type: ignore[index]
        assert isinstance(pair, dict)
        pair_idx = int(pair["pair"])
        for tile_num, tile in enumerate(pair["tiles"]):  # type: ignore[index]
            assert isinstance(tile, dict)
            suffix = f"p{pair_idx}_lt{int(tile['lower_tile'])}_ut{int(tile['upper_tile'])}"
            tile_module = sv_ident(f"{module}_{suffix}")
            inst = sv_ident(f"u_{suffix}")
            lower_range = [int(v) for v in tile["lower_range"]]  # type: ignore[index]
            upper_range = [int(v) for v in tile["upper_range"]]  # type: ignore[index]
            lower_count = lower_range[1] - lower_range[0]
            upper_count = upper_range[1] - upper_range[0]
            edges = tile["edges"]
            assert isinstance(edges, list)

            lower_bits = q_bus_bits(lower_count)
            upper_bits = q_bus_bits(upper_count)
            tile_defs.extend(
                [
                    f"module {tile_module} (",
                    "    input  logic clk,",
                    f"    input  logic [{pair_addr_w - 1}:0] pair_idx_i,",
                    f"    input  logic [{edge_addr_w - 1}:0] edge_idx_i,",
                    f"    input  logic signed [{lower_bits - 1}:0] lower_x_flat_q_i,",
                    f"    input  logic signed [{upper_bits - 1}:0] upper_eps_flat_q_i,",
                    "    output logic valid_o,",
                    f"    output logic [{idx_addr_w - 1}:0] lower_idx_o,",
                    f"    output logic [{idx_addr_w - 1}:0] upper_idx_o,",
                    "    output logic signed [13:0] pred_y_o,",
                    "    output logic signed [13:0] back_y_o",
                    ");",
                    f"  import {pkg_module}_pkg::*;",
                    "  q_t weight_q;",
                    "  q_t lower_x_q;",
                    "  q_t upper_eps_q;",
                    "  always_comb begin",
                    "    valid_o = 1'b0;",
                    "    lower_idx_o = '0;",
                    "    upper_idx_o = '0;",
                    "    weight_q = Q_ZERO;",
                    "    lower_x_q = Q_ZERO;",
                    "    upper_eps_q = Q_ZERO;",
                    "    unique case (1'b1)",
                ]
            )
            for edge in edges:
                assert isinstance(edge, dict)
                global_edge = int(edge["edge_index"])
                global_lower = int(edge["lower"])
                global_upper = int(edge["upper"])
                local_lower = int(edge["local_lower"])
                local_upper = int(edge["local_upper"])
                weight_q = int(edge["weight_q"])
                tile_defs.extend(
                    [
                        f"      ((pair_idx_i == {pair_addr_w}'d{pair_idx}) && (edge_idx_i == {edge_addr_w}'d{global_edge})): begin",
                        "        valid_o = 1'b1;",
                        f"        lower_idx_o = {idx_addr_w}'d{global_lower};",
                        f"        upper_idx_o = {idx_addr_w}'d{global_upper};",
                        f"        weight_q = {sv_q(weight_q)};",
                        f"        lower_x_q = lower_x_flat_q_i[({local_lower}*14) +: 14];",
                        f"        upper_eps_q = upper_eps_flat_q_i[({local_upper}*14) +: 14];",
                        "      end",
                    ]
                )
            tile_defs.extend(
                [
                    "      default: begin end",
                    "    endcase",
                    f"    pred_y_o = q_mul(weight_q, q_phi(lower_x_q, ACT_KINDS[{pair_idx}]));",
                    "    back_y_o = q_mul(weight_q, upper_eps_q);",
                    "  end",
                    "endmodule",
                    "",
                ]
            )

            lower_wire = sv_ident(f"{suffix}_lower_x_flat_q")
            upper_wire = sv_ident(f"{suffix}_upper_eps_flat_q")
            valid_wire = sv_ident(f"{suffix}_valid")
            lower_idx_wire = sv_ident(f"{suffix}_lower_idx")
            upper_idx_wire = sv_ident(f"{suffix}_upper_idx")
            pred_wire = sv_ident(f"{suffix}_pred_y")
            back_wire = sv_ident(f"{suffix}_back_y")
            tile_insts.extend(
                [
                    f"  logic signed [{lower_bits - 1}:0] {lower_wire};",
                    f"  logic signed [{upper_bits - 1}:0] {upper_wire};",
                    f"  logic {valid_wire};",
                    f"  logic [{idx_addr_w - 1}:0] {lower_idx_wire};",
                    f"  logic [{idx_addr_w - 1}:0] {upper_idx_wire};",
                    f"  q_t {pred_wire};",
                    f"  q_t {back_wire};",
                ]
            )
            tile_insts.append(f"  always_comb begin")
            tile_insts.append(f"    {lower_wire} = '0;")
            for local_idx in range(lower_count):
                global_idx = lower_range[0] + local_idx
                tile_insts.append(
                    f"    {lower_wire}[({local_idx}*14) +: 14] = x_tick_q[net_idx][{pair_idx}][{global_idx}];"
                )
            tile_insts.append("  end")
            tile_insts.append(f"  always_comb begin")
            tile_insts.append(f"    {upper_wire} = '0;")
            for local_idx in range(upper_count):
                global_idx = upper_range[0] + local_idx
                tile_insts.append(
                    f"    {upper_wire}[({local_idx}*14) +: 14] = eps_q[net_idx][{pair_idx + 1}][{global_idx}];"
                )
            tile_insts.append("  end")
            tile_insts.extend(
                [
                    f"  {tile_module} {inst} (",
                    "    .clk(clk),",
                    "    .pair_idx_i(pair_idx),",
                    "    .edge_idx_i(edge_idx),",
                    f"    .lower_x_flat_q_i({lower_wire}),",
                    f"    .upper_eps_flat_q_i({upper_wire}),",
                    f"    .valid_o({valid_wire}),",
                    f"    .lower_idx_o({lower_idx_wire}),",
                    f"    .upper_idx_o({upper_idx_wire}),",
                    f"    .pred_y_o({pred_wire}),",
                    f"    .back_y_o({back_wire})",
                    "  );",
                    "",
                ]
            )
            tile_selects.extend(
                [
                    f"    if ({valid_wire}) begin",
                    f"      lower_idx = int'({lower_idx_wire});",
                    f"      upper_idx = int'({upper_idx_wire});",
                    f"      tile_pred_y = {pred_wire};",
                    f"      tile_back_y = {back_wire};",
                    "    end",
                ]
            )

    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    act_kinds = [int(v) for v in manifest.get("act_kinds", [1 for _ in range(layers)])]  # type: ignore[arg-type]
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        *tile_defs,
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
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "",
        "  typedef enum logic [3:0] {",
        "    S_IDLE, S_INIT, S_PRED, S_EPS, S_BACK, S_STATE_DERIV,",
        "    S_STATE_APPLY, S_BIAS, S_WUP_ALPHA, S_WUP_APPLY,",
        "    S_DONE",
        "  } st_e;",
        "",
        f"  localparam int EDGE_COUNTS [0:{layers - 2}] = '{{{', '.join(str(v) for v in edge_counts)}}};",
        f"  localparam int WIDTHS_LOCAL [0:{layers - 1}] = '{{{', '.join(str(v) for v in widths)}}};",
        f"  localparam int ACT_KINDS_LOCAL [0:{layers - 1}] = '{{{', '.join(str(v) for v in act_kinds)}}};",
        "",
        "  st_e st;",
        f"  logic [{net_addr_w - 1}:0] net_idx;",
        f"  logic [{layer_addr_w - 1}:0] layer_idx;",
        f"  logic [{idx_addr_w - 1}:0] idx;",
        f"  logic [{pair_addr_w - 1}:0] pair_idx;",
        f"  logic [{edge_addr_w - 1}:0] edge_idx;",
        "  int lower_idx;",
        "  int upper_idx;",
        "  int upper_layer_idx;",
        "  q_t state_drive_q;",
        "  q_t learn_delta_q;",
        "  q_t tile_pred_y;",
        "  q_t tile_back_y;",
        "  q_t state_mul_y;",
        "  q_t state_mul_a;",
        "  q_t state_mul_b;",
        "",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t x_tick_q  [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t back_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "",
        *tile_insts,
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  generate",
        "    for (genvar all_n = 0; all_n < NETWORKS; all_n++) begin : G_ALL_OUT_N",
        "      for (genvar all_l = 0; all_l < LAYERS; all_l++) begin : G_ALL_OUT_L",
        "        for (genvar all_i = 0; all_i < MAX_WIDTH; all_i++) begin : G_ALL_OUT_I",
        "          if (all_i < WIDTHS[all_l]) begin : G_ACTIVE_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = x_state_q[all_n][all_l][all_i];",
        "          end else begin : G_UNUSED_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end",
        "    for (genvar out_n = 0; out_n < NETWORKS; out_n++) begin : G_FINAL_OUT_N",
        "      for (genvar out_i = 0; out_i < MAX_WIDTH; out_i++) begin : G_FINAL_OUT_I",
        "        if (out_i < WIDTHS[LAYERS-1]) begin : G_ACTIVE_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = x_state_q[out_n][LAYERS-1][out_i];",
        "        end else begin : G_UNUSED_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = Q_ZERO;",
        "        end",
        "      end",
        "    end",
        "  endgenerate",
        "",
        "  always_comb begin",
        "    lower_idx = 0;",
        "    upper_idx = 0;",
        "    upper_layer_idx = int'(pair_idx) + 1;",
        "    tile_pred_y = Q_ZERO;",
        "    tile_back_y = Q_ZERO;",
        *tile_selects,
        "  end",
        "",
        "  always_comb begin",
        "    state_mul_a = Q_ZERO;",
        "    state_mul_b = Q_ZERO;",
        "    unique case (st)",
        "      S_STATE_DERIV: begin",
        "        state_mul_a = q_phi_prime(x_tick_q[net_idx][layer_idx][idx], ACT_KINDS_LOCAL[layer_idx]);",
        "        state_mul_b = back_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_STATE_APPLY: begin",
        "        state_mul_a = gamma_q_i;",
        "        state_mul_b = state_drive_q;",
        "      end",
        "      S_BIAS: begin",
        "        state_mul_a = alpha_q_i;",
        "        state_mul_b = eps_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_WUP_ALPHA: begin",
        "        state_mul_a = alpha_q_i;",
        "        state_mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      default: begin end",
        "    endcase",
        "  end",
        "  assign state_mul_y = q_mul(state_mul_a, state_mul_b);",
        "",
        "  task automatic advance_neuron(input st_e next_state);",
        "    begin",
        "      if (int'(idx) + 1 < WIDTHS_LOCAL[layer_idx]) begin",
        "        idx <= idx + 1'b1;",
        "      end else begin",
        "        idx <= '0;",
        "        if (int'(layer_idx) + 1 < LAYERS) begin",
        "          layer_idx <= layer_idx + 1'b1;",
        "        end else begin",
        "          layer_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  task automatic advance_edge(input st_e next_state);",
        "    begin",
        "      if (int'(edge_idx) + 1 < EDGE_COUNTS[pair_idx]) begin",
        "        edge_idx <= edge_idx + 1'b1;",
        "      end else begin",
        "        edge_idx <= '0;",
        "        if (int'(pair_idx) + 1 < LAYERS - 1) begin",
        "          pair_idx <= pair_idx + 1'b1;",
        "        end else begin",
        "          pair_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      net_idx <= '0;",
        "      layer_idx <= '0;",
        "      idx <= '0;",
        "      pair_idx <= '0;",
        "      edge_idx <= '0;",
        "      state_drive_q <= Q_ZERO;",
        "      learn_delta_q <= Q_ZERO;",
        "      for (int n = 0; n < NETWORKS; n++) begin",
        "        for (int l = 0; l < LAYERS; l++) begin",
        "          for (int i = 0; i < MAX_WIDTH; i++) begin",
        "            x_state_q[n][l][i] <= Q_ZERO;",
        "            x_tick_q[n][l][i] <= Q_ZERO;",
        "            eps_q[n][l][i] <= Q_ZERO;",
        "            mu_q[n][l][i] <= Q_ZERO;",
        "            back_q[n][l][i] <= Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end else begin",
        "      tick_o <= 1'b0;",
        "      if (load_x_i && st == S_IDLE &&",
        "          (int'(load_network_i) < NETWORKS) &&",
        "          (int'(load_layer_i) < LAYERS) &&",
        "          (int'(load_index_i) < WIDTHS_LOCAL[load_layer_i])) begin",
        "        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;",
        "      end",
        "",
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        "            net_idx <= '0;",
        "            layer_idx <= '0;",
        "            idx <= '0;",
        "            pair_idx <= '0;",
        "            edge_idx <= '0;",
        "            st <= S_INIT;",
        "          end",
        "        end",
        "        S_INIT: begin",
        "          x_tick_q[net_idx][layer_idx][idx] <= x_state_q[net_idx][layer_idx][idx];",
        "          mu_q[net_idx][layer_idx][idx] <= INIT_BIAS_Q[layer_idx][idx];",
        "          back_q[net_idx][layer_idx][idx] <= Q_ZERO;",
        "          advance_neuron(S_PRED);",
        "        end",
        "        S_PRED: begin",
        "          mu_q[net_idx][upper_layer_idx][upper_idx] <= q_add(mu_q[net_idx][upper_layer_idx][upper_idx], tile_pred_y);",
        "          advance_edge(S_EPS);",
        "        end",
        "        S_EPS: begin",
        "          eps_q[net_idx][layer_idx][idx] <= q_sub(x_tick_q[net_idx][layer_idx][idx], mu_q[net_idx][layer_idx][idx]);",
        "          advance_neuron(S_BACK);",
        "        end",
        "        S_BACK: begin",
        "          back_q[net_idx][pair_idx][lower_idx] <= q_add(back_q[net_idx][pair_idx][lower_idx], tile_back_y);",
        "          advance_edge(S_STATE_DERIV);",
        "        end",
        "        S_STATE_DERIV: begin",
        "          state_drive_q <= q_sub(state_mul_y, eps_q[net_idx][layer_idx][idx]);",
        "          st <= S_STATE_APPLY;",
        "        end",
        "        S_STATE_APPLY: begin",
        "          x_state_q[net_idx][layer_idx][idx] <= q_add(x_tick_q[net_idx][layer_idx][idx], state_mul_y);",
        "          st <= S_STATE_DERIV;",
        "          advance_neuron(S_DONE);",
        "        end",
        "        S_BIAS: begin",
        "          advance_neuron(S_DONE);",
        "        end",
        "        S_WUP_ALPHA: begin",
        "          learn_delta_q <= state_mul_y;",
        "          st <= S_WUP_APPLY;",
        "        end",
        "        S_WUP_APPLY: begin",
        "          st <= S_WUP_ALPHA;",
        "          advance_edge(S_DONE);",
        "        end",
        "        S_DONE: begin",
        "          tick_o <= 1'b1;",
        "          st <= S_IDLE;",
        "        end",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_scalar_pair_role_rtl(
    path: Path,
    *,
    module: str,
    pkg_module: str,
    manifest: dict[str, object],
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    pair_addr_w = clog2_width(max(layers - 1, 1))
    edge_addr_w = clog2_width(max_edges)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    act_kinds = [int(v) for v in manifest.get("act_kinds", [1 for _ in range(layers)])]  # type: ignore[arg-type]

    pair_defs: list[str] = []
    pair_wires: list[str] = []
    pair_cases: list[str] = []
    edge_lookup_cases: list[str] = []
    for pair_idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        pair_edges = pair["edges"]
        assert isinstance(pair_edges, list)
        pair_edge_count = max(int(pair["active_edges"]), 1)
        pair_module = sv_ident(f"{module}_p{pair_idx}")
        weight_cases = [
            f"      {edge_idx}: weight_q = {sv_q(int(edge['weight_q']))};"
            for edge_idx, edge in enumerate(pair_edges)
            if isinstance(edge, dict)
        ]
        pair_defs.extend(
            [
                f"module {pair_module} (",
                f"    input  logic [{edge_addr_w - 1}:0] edge_idx_i,",
                "    input  logic signed [13:0] lower_x_q_i,",
                "    input  logic signed [13:0] upper_eps_q_i,",
                "    output logic signed [13:0] pred_y_o,",
                "    output logic signed [13:0] back_y_o",
                ");",
                f"  import {pkg_module}_pkg::*;",
                f"  localparam int PAIR_EDGES = {pair_edge_count};",
                "  q_t weight_q;",
                "  always_comb begin",
                "    weight_q = Q_ZERO;",
                "    unique case (edge_idx_i)",
                *weight_cases,
                "      default: weight_q = Q_ZERO;",
                "    endcase",
                f"    pred_y_o = q_mul(weight_q, q_phi(lower_x_q_i, ACT_KINDS[{pair_idx}]));",
                "    back_y_o = q_mul(weight_q, upper_eps_q_i);",
                "  end",
                "endmodule",
                "",
            ]
        )
        pred_wire = sv_ident(f"pair{pair_idx}_pred_y")
        back_wire = sv_ident(f"pair{pair_idx}_back_y")
        pair_wires.extend(
            [
                f"  q_t {pred_wire};",
                f"  q_t {back_wire};",
                f"  {pair_module} u_pair{pair_idx} (",
                "    .edge_idx_i(edge_idx),",
                "    .lower_x_q_i(pair_lower_x_q),",
                "    .upper_eps_q_i(pair_upper_eps_q),",
                f"    .pred_y_o({pred_wire}),",
                f"    .back_y_o({back_wire})",
                "  );",
                "",
            ]
        )
        pair_cases.extend(
            [
                f"      {pair_addr_w}'d{pair_idx}: begin",
                f"        pair_pred_y = {pred_wire};",
                f"        pair_back_y = {back_wire};",
                "      end",
            ]
        )
        edge_lookup_cases.extend(
            [
                f"      {pair_addr_w}'d{pair_idx}: begin",
                "        unique case (edge_idx)",
                *[
                    (
                        f"          {edge_addr_w}'d{edge_idx}: begin "
                        f"lower_idx = {int(edge['lower'])}; upper_idx = {int(edge['upper'])}; end"
                    )
                    for edge_idx, edge in enumerate(pair_edges)
                    if isinstance(edge, dict)
                ],
                "          default: begin end",
                "        endcase",
                "      end",
            ]
        )

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        *pair_defs,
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
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "",
        "  typedef enum logic [3:0] {",
        "    S_IDLE, S_INIT, S_PRED, S_EPS, S_BACK, S_STATE_DERIV,",
        "    S_STATE_APPLY, S_BIAS, S_WUP_ALPHA, S_WUP_APPLY,",
        "    S_DONE",
        "  } st_e;",
        "",
        f"  localparam int EDGE_COUNTS [0:{layers - 2}] = '{{{', '.join(str(v) for v in edge_counts)}}};",
        f"  localparam int WIDTHS_LOCAL [0:{layers - 1}] = '{{{', '.join(str(v) for v in widths)}}};",
        f"  localparam int ACT_KINDS_LOCAL [0:{layers - 1}] = '{{{', '.join(str(v) for v in act_kinds)}}};",
        "",
        "  st_e st;",
        f"  logic [{net_addr_w - 1}:0] net_idx;",
        f"  logic [{layer_addr_w - 1}:0] layer_idx;",
        f"  logic [{idx_addr_w - 1}:0] idx;",
        f"  logic [{pair_addr_w - 1}:0] pair_idx;",
        f"  logic [{edge_addr_w - 1}:0] edge_idx;",
        "  int lower_idx;",
        "  int upper_idx;",
        "  int upper_layer_idx;",
        "  q_t state_drive_q;",
        "  q_t learn_delta_q;",
        "  q_t pair_lower_x_q;",
        "  q_t pair_upper_eps_q;",
        "  q_t pair_pred_y;",
        "  q_t pair_back_y;",
        "  q_t state_mul_y;",
        "  q_t state_mul_a;",
        "  q_t state_mul_b;",
        "",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t x_tick_q  [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t back_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "",
        *pair_wires,
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  generate",
        "    for (genvar all_n = 0; all_n < NETWORKS; all_n++) begin : G_ALL_OUT_N",
        "      for (genvar all_l = 0; all_l < LAYERS; all_l++) begin : G_ALL_OUT_L",
        "        for (genvar all_i = 0; all_i < MAX_WIDTH; all_i++) begin : G_ALL_OUT_I",
        "          if (all_i < WIDTHS[all_l]) begin : G_ACTIVE_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = x_state_q[all_n][all_l][all_i];",
        "          end else begin : G_UNUSED_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end",
        "    for (genvar out_n = 0; out_n < NETWORKS; out_n++) begin : G_FINAL_OUT_N",
        "      for (genvar out_i = 0; out_i < MAX_WIDTH; out_i++) begin : G_FINAL_OUT_I",
        "        if (out_i < WIDTHS[LAYERS-1]) begin : G_ACTIVE_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = x_state_q[out_n][LAYERS-1][out_i];",
        "        end else begin : G_UNUSED_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = Q_ZERO;",
        "        end",
        "      end",
        "    end",
        "  endgenerate",
        "",
        "  always_comb begin",
        "    lower_idx = 0;",
        "    upper_idx = 0;",
        "    unique case (pair_idx)",
        *edge_lookup_cases,
        "      default: begin end",
        "    endcase",
        "    upper_layer_idx = int'(pair_idx) + 1;",
        "    pair_lower_x_q = x_tick_q[net_idx][pair_idx][lower_idx];",
        "    pair_upper_eps_q = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "    pair_pred_y = Q_ZERO;",
        "    pair_back_y = Q_ZERO;",
        "    unique case (pair_idx)",
        *pair_cases,
        "      default: begin end",
        "    endcase",
        "  end",
        "",
        "  always_comb begin",
        "    state_mul_a = Q_ZERO;",
        "    state_mul_b = Q_ZERO;",
        "    unique case (st)",
        "      S_STATE_DERIV: begin",
        "        state_mul_a = q_phi_prime(x_tick_q[net_idx][layer_idx][idx], ACT_KINDS_LOCAL[layer_idx]);",
        "        state_mul_b = back_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_STATE_APPLY: begin",
        "        state_mul_a = gamma_q_i;",
        "        state_mul_b = state_drive_q;",
        "      end",
        "      S_BIAS: begin",
        "        state_mul_a = alpha_q_i;",
        "        state_mul_b = eps_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_WUP_ALPHA: begin",
        "        state_mul_a = alpha_q_i;",
        "        state_mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      default: begin end",
        "    endcase",
        "  end",
        "  assign state_mul_y = q_mul(state_mul_a, state_mul_b);",
        "",
        "  task automatic advance_neuron(input st_e next_state);",
        "    begin",
        "      if (int'(idx) + 1 < WIDTHS_LOCAL[layer_idx]) begin",
        "        idx <= idx + 1'b1;",
        "      end else begin",
        "        idx <= '0;",
        "        if (int'(layer_idx) + 1 < LAYERS) begin",
        "          layer_idx <= layer_idx + 1'b1;",
        "        end else begin",
        "          layer_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  task automatic advance_edge(input st_e next_state);",
        "    begin",
        "      if (int'(edge_idx) + 1 < EDGE_COUNTS[pair_idx]) begin",
        "        edge_idx <= edge_idx + 1'b1;",
        "      end else begin",
        "        edge_idx <= '0;",
        "        if (int'(pair_idx) + 1 < LAYERS - 1) begin",
        "          pair_idx <= pair_idx + 1'b1;",
        "        end else begin",
        "          pair_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      net_idx <= '0;",
        "      layer_idx <= '0;",
        "      idx <= '0;",
        "      pair_idx <= '0;",
        "      edge_idx <= '0;",
        "      state_drive_q <= Q_ZERO;",
        "      learn_delta_q <= Q_ZERO;",
        "      for (int n = 0; n < NETWORKS; n++) begin",
        "        for (int l = 0; l < LAYERS; l++) begin",
        "          for (int i = 0; i < MAX_WIDTH; i++) begin",
        "            x_state_q[n][l][i] <= Q_ZERO;",
        "            x_tick_q[n][l][i] <= Q_ZERO;",
        "            eps_q[n][l][i] <= Q_ZERO;",
        "            mu_q[n][l][i] <= Q_ZERO;",
        "            back_q[n][l][i] <= Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end else begin",
        "      tick_o <= 1'b0;",
        "      if (load_x_i && st == S_IDLE &&",
        "          (int'(load_network_i) < NETWORKS) &&",
        "          (int'(load_layer_i) < LAYERS) &&",
        "          (int'(load_index_i) < WIDTHS_LOCAL[load_layer_i])) begin",
        "        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;",
        "      end",
        "",
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        "            net_idx <= '0;",
        "            layer_idx <= '0;",
        "            idx <= '0;",
        "            pair_idx <= '0;",
        "            edge_idx <= '0;",
        "            st <= S_INIT;",
        "          end",
        "        end",
        "        S_INIT: begin",
        "          x_tick_q[net_idx][layer_idx][idx] <= x_state_q[net_idx][layer_idx][idx];",
        "          mu_q[net_idx][layer_idx][idx] <= INIT_BIAS_Q[layer_idx][idx];",
        "          back_q[net_idx][layer_idx][idx] <= Q_ZERO;",
        "          advance_neuron(S_PRED);",
        "        end",
        "        S_PRED: begin",
        "          mu_q[net_idx][upper_layer_idx][upper_idx] <= q_add(mu_q[net_idx][upper_layer_idx][upper_idx], pair_pred_y);",
        "          advance_edge(S_EPS);",
        "        end",
        "        S_EPS: begin",
        "          eps_q[net_idx][layer_idx][idx] <= q_sub(x_tick_q[net_idx][layer_idx][idx], mu_q[net_idx][layer_idx][idx]);",
        "          advance_neuron(S_BACK);",
        "        end",
        "        S_BACK: begin",
        "          back_q[net_idx][pair_idx][lower_idx] <= q_add(back_q[net_idx][pair_idx][lower_idx], pair_back_y);",
        "          advance_edge(S_STATE_DERIV);",
        "        end",
        "        S_STATE_DERIV: begin",
        "          state_drive_q <= q_sub(state_mul_y, eps_q[net_idx][layer_idx][idx]);",
        "          st <= S_STATE_APPLY;",
        "        end",
        "        S_STATE_APPLY: begin",
        "          x_state_q[net_idx][layer_idx][idx] <= q_add(x_tick_q[net_idx][layer_idx][idx], state_mul_y);",
        "          st <= S_STATE_DERIV;",
        "          advance_neuron(S_DONE);",
        "        end",
        "        S_BIAS: begin",
        "          advance_neuron(S_DONE);",
        "        end",
        "        S_WUP_ALPHA: begin",
        "          learn_delta_q <= state_mul_y;",
        "          st <= S_WUP_APPLY;",
        "        end",
        "        S_WUP_APPLY: begin",
        "          st <= S_WUP_ALPHA;",
        "          advance_edge(S_DONE);",
        "        end",
        "        S_DONE: begin",
        "          tick_o <= 1'b1;",
        "          st <= S_IDLE;",
        "        end",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_state_bank_role_rtl(
    path: Path,
    *,
    module: str,
    pkg_module: str,
    manifest: dict[str, object],
    state_bank_slice_width: int | None = None,
    state_bank_slice_flat_output: bool = True,
    final_readout_from_state_banks: bool = False,
    serial_final_readout: bool = False,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    pair_addr_w = clog2_width(max(layers - 1, 1))
    edge_addr_w = clog2_width(max_edges)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    act_kinds = [int(v) for v in manifest.get("act_kinds", [1 for _ in range(layers)])]  # type: ignore[arg-type]
    slice_width = int(state_bank_slice_width or 0)
    use_sliced_state_banks = slice_width > 0
    use_slice_flat_outputs = use_sliced_state_banks and state_bank_slice_flat_output
    use_flat_final_readout = use_sliced_state_banks and final_readout_from_state_banks and not serial_final_readout
    use_serial_final_readout = use_sliced_state_banks and final_readout_from_state_banks and serial_final_readout
    final_flat_width = widths[-1] if use_flat_final_readout else 1 if use_serial_final_readout else max_width
    final_flat_bits = networks * final_flat_width * 14
    all_flat_bits = 1 if (use_flat_final_readout or use_serial_final_readout) else networks * layers * max_width * 14
    if use_sliced_state_banks and networks != 1:
        raise ValueError("sliced state-bank RTL currently expects one network per role")
    slice_addr_w = clog2_width(slice_width) if use_sliced_state_banks else 1

    pair_defs: list[str] = []
    pair_wires: list[str] = []
    pair_cases: list[str] = []
    edge_lookup_cases: list[str] = []
    for pair_idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        pair_edges = pair["edges"]
        assert isinstance(pair_edges, list)
        pair_edge_count = max(int(pair["active_edges"]), 1)
        pair_module = sv_ident(f"{module}_p{pair_idx}")
        weight_cases = [
            f"      {edge_idx}: weight_q = {sv_q(int(edge['weight_q']))};"
            for edge_idx, edge in enumerate(pair_edges)
            if isinstance(edge, dict)
        ]
        pair_defs.extend(
            [
                f"module {pair_module} (",
                f"    input  logic [{edge_addr_w - 1}:0] edge_idx_i,",
                "    input  logic signed [13:0] lower_x_q_i,",
                "    input  logic signed [13:0] upper_eps_q_i,",
                "    output logic signed [13:0] pred_y_o,",
                "    output logic signed [13:0] back_y_o",
                ");",
                f"  import {pkg_module}_pkg::*;",
                f"  localparam int PAIR_EDGES = {pair_edge_count};",
                "  q_t weight_q;",
                "  always_comb begin",
                "    weight_q = Q_ZERO;",
                "    unique case (edge_idx_i)",
                *weight_cases,
                "      default: weight_q = Q_ZERO;",
                "    endcase",
                f"    pred_y_o = q_mul(weight_q, q_phi(lower_x_q_i, ACT_KINDS[{pair_idx}]));",
                "    back_y_o = q_mul(weight_q, upper_eps_q_i);",
                "  end",
                "endmodule",
                "",
            ]
        )
        pred_wire = sv_ident(f"pair{pair_idx}_pred_y")
        back_wire = sv_ident(f"pair{pair_idx}_back_y")
        pair_wires.extend(
            [
                f"  q_t {pred_wire};",
                f"  q_t {back_wire};",
                f"  {pair_module} u_pair{pair_idx} (",
                "    .edge_idx_i(edge_idx),",
                "    .lower_x_q_i(pair_lower_x_q),",
                "    .upper_eps_q_i(pair_upper_eps_q),",
                f"    .pred_y_o({pred_wire}),",
                f"    .back_y_o({back_wire})",
                "  );",
                "",
            ]
        )
        pair_cases.extend(
            [
                f"      {pair_addr_w}'d{pair_idx}: begin",
                f"        pair_pred_y = {pred_wire};",
                f"        pair_back_y = {back_wire};",
                "      end",
            ]
        )
        edge_lookup_cases.extend(
            [
                f"      {pair_addr_w}'d{pair_idx}: begin",
                "        unique case (edge_idx)",
                *[
                    (
                        f"          {edge_addr_w}'d{edge_idx}: begin "
                        f"lower_idx = {int(edge['lower'])}; upper_idx = {int(edge['upper'])}; end"
                    )
                    for edge_idx, edge in enumerate(pair_edges)
                    if isinstance(edge, dict)
                ],
                "          default: begin end",
                "        endcase",
                "      end",
            ]
        )

    bank_module = sv_ident(f"{module}_state_bank")
    bank_read_cases: list[str] = []
    for read_i in range(max_width):
        safe_read_i = f"(({read_i} < LAYER_WIDTH) ? {read_i} : 0)"
        bank_read_cases.append(f"      {idx_addr_w}'d{read_i}: begin")
        bank_read_cases.append(f"        if ({read_i} < LAYER_WIDTH) begin")
        if networks == 1:
            bank_read_cases.extend(
                [
                    f"          x_state_read_q_o = x_state_q[0][{safe_read_i}];",
                    f"          x_tick_read_q_o = x_tick_q[0][{safe_read_i}];",
                    f"          eps_read_q_o = eps_q[0][{safe_read_i}];",
                    f"          mu_read_q_o = mu_q[0][{safe_read_i}];",
                    f"          back_read_q_o = back_q[0][{safe_read_i}];",
                ]
            )
        else:
            bank_read_cases.append("          unique case (network_i)")
            for read_n in range(networks):
                bank_read_cases.extend(
                    [
                        f"            {net_addr_w}'d{read_n}: begin",
                        f"              x_state_read_q_o = x_state_q[{read_n}][{safe_read_i}];",
                        f"              x_tick_read_q_o = x_tick_q[{read_n}][{safe_read_i}];",
                        f"              eps_read_q_o = eps_q[{read_n}][{safe_read_i}];",
                        f"              mu_read_q_o = mu_q[{read_n}][{safe_read_i}];",
                        f"              back_read_q_o = back_q[{read_n}][{safe_read_i}];",
                        "            end",
                    ]
                )
            bank_read_cases.extend(
                [
                    "            default: begin end",
                    "          endcase",
                ]
            )
        bank_read_cases.extend(
            [
                "        end",
                "      end",
            ]
        )
    bank_defs = [
        f"module {bank_module} #(",
        "    parameter int LAYER_IDX = 0,",
        "    parameter int LAYER_WIDTH = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        f"    input  logic [{net_addr_w - 1}:0] network_i,",
        f"    input  logic [{idx_addr_w - 1}:0] read_index_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    input  logic init_i,",
        f"    input  logic [{idx_addr_w - 1}:0] init_index_i,",
        "    input  logic pred_accum_i,",
        f"    input  logic [{idx_addr_w - 1}:0] pred_index_i,",
        "    input  logic signed [13:0] pred_value_q_i,",
        "    input  logic eps_i,",
        f"    input  logic [{idx_addr_w - 1}:0] eps_index_i,",
        "    input  logic back_accum_i,",
        f"    input  logic [{idx_addr_w - 1}:0] back_index_i,",
        "    input  logic signed [13:0] back_value_q_i,",
        "    input  logic state_apply_i,",
        f"    input  logic [{idx_addr_w - 1}:0] state_index_i,",
        "    input  logic signed [13:0] state_delta_q_i,",
        "    output logic signed [13:0] x_state_read_q_o,",
        "    output logic signed [13:0] x_tick_read_q_o,",
        "    output logic signed [13:0] eps_read_q_o,",
        "    output logic signed [13:0] mu_read_q_o,",
        "    output logic signed [13:0] back_read_q_o,",
        f"    output logic signed [{networks * max_width * 14 - 1}:0] x_state_flat_q_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  q_t x_state_q [NETWORKS][LAYER_WIDTH];",
        "  q_t x_tick_q  [NETWORKS][LAYER_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYER_WIDTH];",
        "  q_t mu_q      [NETWORKS][LAYER_WIDTH];",
        "  q_t back_q    [NETWORKS][LAYER_WIDTH];",
        "",
        "  always_comb begin",
        "    x_state_read_q_o = Q_ZERO;",
        "    x_tick_read_q_o = Q_ZERO;",
        "    eps_read_q_o = Q_ZERO;",
        "    mu_read_q_o = Q_ZERO;",
        "    back_read_q_o = Q_ZERO;",
        "    unique case (read_index_i)",
        *bank_read_cases,
        "      default: begin end",
        "    endcase",
        "  end",
        "",
        "  generate",
        "    for (genvar flat_n = 0; flat_n < NETWORKS; flat_n++) begin : G_FLAT_N",
        "      for (genvar flat_i = 0; flat_i < MAX_WIDTH; flat_i++) begin : G_FLAT_I",
        "        if (flat_i < LAYER_WIDTH) begin : G_ACTIVE",
        "          assign x_state_flat_q_o[(flat_n*MAX_WIDTH + flat_i)*14 +: 14] = x_state_q[flat_n][flat_i];",
        "        end else begin : G_UNUSED",
        "          assign x_state_flat_q_o[(flat_n*MAX_WIDTH + flat_i)*14 +: 14] = Q_ZERO;",
        "        end",
        "      end",
        "    end",
        "  endgenerate",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      for (int n = 0; n < NETWORKS; n++) begin",
        "        for (int i = 0; i < LAYER_WIDTH; i++) begin",
        "          x_state_q[n][i] <= Q_ZERO;",
        "          x_tick_q[n][i] <= Q_ZERO;",
        "          eps_q[n][i] <= Q_ZERO;",
        "          mu_q[n][i] <= Q_ZERO;",
        "          back_q[n][i] <= Q_ZERO;",
        "        end",
        "      end",
        "    end else begin",
        "      if (load_x_i && (int'(load_network_i) < NETWORKS) && (int'(load_index_i) < LAYER_WIDTH)) begin",
        "        x_state_q[load_network_i][load_index_i] <= load_value_q_i;",
        "      end",
        "      if (init_i && (int'(init_index_i) < LAYER_WIDTH)) begin",
        "        x_tick_q[network_i][init_index_i] <= x_state_q[network_i][init_index_i];",
        "        mu_q[network_i][init_index_i] <= INIT_BIAS_Q[LAYER_IDX][init_index_i];",
        "        back_q[network_i][init_index_i] <= Q_ZERO;",
        "      end",
        "      if (pred_accum_i && (int'(pred_index_i) < LAYER_WIDTH)) begin",
        "        mu_q[network_i][pred_index_i] <= q_add(mu_q[network_i][pred_index_i], pred_value_q_i);",
        "      end",
        "      if (eps_i && (int'(eps_index_i) < LAYER_WIDTH)) begin",
        "        eps_q[network_i][eps_index_i] <= q_sub(x_tick_q[network_i][eps_index_i], mu_q[network_i][eps_index_i]);",
        "      end",
        "      if (back_accum_i && (int'(back_index_i) < LAYER_WIDTH)) begin",
        "        back_q[network_i][back_index_i] <= q_add(back_q[network_i][back_index_i], back_value_q_i);",
        "      end",
        "      if (state_apply_i && (int'(state_index_i) < LAYER_WIDTH)) begin",
        "        x_state_q[network_i][state_index_i] <= q_add(x_tick_q[network_i][state_index_i], state_delta_q_i);",
        "      end",
        "    end",
        "  end",
        "endmodule",
        "",
    ]

    def emit_exact_state_bank(layer_idx_value: int, layer_width: int, bank_module_value: str) -> list[str]:
        if networks != 1:
            raise ValueError("exact state-bank RTL currently expects one network per role")
        read_cases: list[str] = []
        for read_i in range(layer_width):
            read_cases.extend(
                [
                    f"      {idx_addr_w}'d{read_i}: begin",
                    f"        x_state_read_q_o = x_state_q[0][{read_i}];",
                    f"        x_tick_read_q_o = x_tick_q[0][{read_i}];",
                    f"        eps_read_q_o = eps_q[0][{read_i}];",
                    f"        mu_read_q_o = mu_q[0][{read_i}];",
                    f"        back_read_q_o = back_q[0][{read_i}];",
                    "      end",
                ]
            )
        flat_assigns: list[str] = []
        for flat_i in range(max_width):
            dst = flat_i * 14
            if flat_i < layer_width:
                flat_assigns.append(f"  assign x_state_flat_q_o[{dst} +: 14] = x_state_q[0][{flat_i}];")
            else:
                flat_assigns.append(f"  assign x_state_flat_q_o[{dst} +: 14] = Q_ZERO;")
        return [
            f"module {bank_module_value} (",
            "    input  logic clk,",
            "    input  logic rst_n,",
            "    input  logic state_reset_i,",
            f"    input  logic [{net_addr_w - 1}:0] network_i,",
            f"    input  logic [{idx_addr_w - 1}:0] read_index_i,",
            "    input  logic load_x_i,",
            f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
            f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
            "    input  logic signed [13:0] load_value_q_i,",
            "    input  logic init_i,",
            f"    input  logic [{idx_addr_w - 1}:0] init_index_i,",
            "    input  logic pred_accum_i,",
            f"    input  logic [{idx_addr_w - 1}:0] pred_index_i,",
            "    input  logic signed [13:0] pred_value_q_i,",
            "    input  logic eps_i,",
            f"    input  logic [{idx_addr_w - 1}:0] eps_index_i,",
            "    input  logic back_accum_i,",
            f"    input  logic [{idx_addr_w - 1}:0] back_index_i,",
            "    input  logic signed [13:0] back_value_q_i,",
            "    input  logic state_apply_i,",
            f"    input  logic [{idx_addr_w - 1}:0] state_index_i,",
            "    input  logic signed [13:0] state_delta_q_i,",
            "    output logic signed [13:0] x_state_read_q_o,",
            "    output logic signed [13:0] x_tick_read_q_o,",
            "    output logic signed [13:0] eps_read_q_o,",
            "    output logic signed [13:0] mu_read_q_o,",
            "    output logic signed [13:0] back_read_q_o,",
            f"    output logic signed [{networks * max_width * 14 - 1}:0] x_state_flat_q_o",
            ");",
            f"  import {pkg_module}_pkg::*;",
            f"  q_t x_state_q [1][{layer_width}];",
            f"  q_t x_tick_q  [1][{layer_width}];",
            f"  q_t eps_q     [1][{layer_width}];",
            f"  q_t mu_q      [1][{layer_width}];",
            f"  q_t back_q    [1][{layer_width}];",
            "",
            "  always_comb begin",
            "    x_state_read_q_o = Q_ZERO;",
            "    x_tick_read_q_o = Q_ZERO;",
            "    eps_read_q_o = Q_ZERO;",
            "    mu_read_q_o = Q_ZERO;",
            "    back_read_q_o = Q_ZERO;",
            "    unique case (read_index_i)",
            *read_cases,
            "      default: begin end",
            "    endcase",
            "  end",
            "",
            *flat_assigns,
            "",
            "  always_ff @(posedge clk) begin",
            "    if (!rst_n || state_reset_i) begin",
            f"      for (int i = 0; i < {layer_width}; i++) begin",
            "        x_state_q[0][i] <= Q_ZERO;",
            "        x_tick_q[0][i] <= Q_ZERO;",
            "        eps_q[0][i] <= Q_ZERO;",
            "        mu_q[0][i] <= Q_ZERO;",
            "        back_q[0][i] <= Q_ZERO;",
            "      end",
            "    end else begin",
            f"      if (load_x_i && (int'(load_network_i) == 0) && (int'(load_index_i) < {layer_width})) begin",
            "        x_state_q[0][load_index_i] <= load_value_q_i;",
            "      end",
            f"      if (init_i && (int'(init_index_i) < {layer_width})) begin",
            "        x_tick_q[0][init_index_i] <= x_state_q[0][init_index_i];",
            f"        mu_q[0][init_index_i] <= INIT_BIAS_Q[{layer_idx_value}][init_index_i];",
            "        back_q[0][init_index_i] <= Q_ZERO;",
            "      end",
            f"      if (pred_accum_i && (int'(pred_index_i) < {layer_width})) begin",
            "        mu_q[0][pred_index_i] <= q_add(mu_q[0][pred_index_i], pred_value_q_i);",
            "      end",
            f"      if (eps_i && (int'(eps_index_i) < {layer_width})) begin",
            "        eps_q[0][eps_index_i] <= q_sub(x_tick_q[0][eps_index_i], mu_q[0][eps_index_i]);",
            "      end",
            f"      if (back_accum_i && (int'(back_index_i) < {layer_width})) begin",
            "        back_q[0][back_index_i] <= q_add(back_q[0][back_index_i], back_value_q_i);",
            "      end",
            f"      if (state_apply_i && (int'(state_index_i) < {layer_width})) begin",
            "        x_state_q[0][state_index_i] <= q_add(x_tick_q[0][state_index_i], state_delta_q_i);",
            "      end",
            "    end",
            "  end",
            "endmodule",
            "",
        ]

    def emit_state_bank_slice(slice_module_value: str) -> list[str]:
        if not use_sliced_state_banks:
            return []
        return [
            f"module {slice_module_value} (",
            "    input  logic clk,",
            "    input  logic rst_n,",
            "    input  logic state_reset_i,",
            "    input  logic [0:0] network_i,",
            f"    input  logic [{slice_addr_w - 1}:0] read_index_i,",
            "    input  logic load_x_i,",
            "    input  logic [0:0] load_network_i,",
            f"    input  logic [{slice_addr_w - 1}:0] load_index_i,",
            "    input  logic signed [13:0] load_value_q_i,",
            "    input  logic init_i,",
            f"    input  logic [{slice_addr_w - 1}:0] init_index_i,",
            "    input  logic signed [13:0] init_bias_q_i,",
            "    input  logic pred_accum_i,",
            f"    input  logic [{slice_addr_w - 1}:0] pred_index_i,",
            "    input  logic signed [13:0] pred_value_q_i,",
            "    input  logic eps_i,",
            f"    input  logic [{slice_addr_w - 1}:0] eps_index_i,",
            "    input  logic back_accum_i,",
            f"    input  logic [{slice_addr_w - 1}:0] back_index_i,",
            "    input  logic signed [13:0] back_value_q_i,",
            "    input  logic state_apply_i,",
            f"    input  logic [{slice_addr_w - 1}:0] state_index_i,",
            "    input  logic signed [13:0] state_delta_q_i,",
            "    output logic signed [13:0] x_state_read_q_o,",
            "    output logic signed [13:0] x_tick_read_q_o,",
            "    output logic signed [13:0] eps_read_q_o,",
            "    output logic signed [13:0] mu_read_q_o,",
            "    output logic signed [13:0] back_read_q_o" + ("," if use_slice_flat_outputs else ""),
            *(
                [f"    output logic signed [{slice_width * 14 - 1}:0] x_state_flat_q_o"]
                if use_slice_flat_outputs
                else []
            ),
            ");",
            f"  import {pkg_module}_pkg::*;",
            f"  q_t x_state_q [{slice_width}];",
            f"  q_t x_tick_q  [{slice_width}];",
            f"  q_t eps_q     [{slice_width}];",
            f"  q_t mu_q      [{slice_width}];",
            f"  q_t back_q    [{slice_width}];",
            "",
            "  always_comb begin",
            "    x_state_read_q_o = x_state_q[read_index_i];",
            "    x_tick_read_q_o = x_tick_q[read_index_i];",
            "    eps_read_q_o = eps_q[read_index_i];",
            "    mu_read_q_o = mu_q[read_index_i];",
            "    back_read_q_o = back_q[read_index_i];",
            "  end",
            "",
            *(
                [
                    "  generate",
                    f"    for (genvar flat_i = 0; flat_i < {slice_width}; flat_i++) begin : G_SLICE_FLAT",
                    "      assign x_state_flat_q_o[flat_i*14 +: 14] = x_state_q[flat_i];",
                    "    end",
                    "  endgenerate",
                    "",
                ]
                if use_slice_flat_outputs
                else []
            ),
            "  always_ff @(posedge clk) begin",
            "    if (!rst_n || state_reset_i) begin",
            f"      for (int i = 0; i < {slice_width}; i++) begin",
            "        x_state_q[i] <= Q_ZERO;",
            "        x_tick_q[i] <= Q_ZERO;",
            "        eps_q[i] <= Q_ZERO;",
            "        mu_q[i] <= Q_ZERO;",
            "        back_q[i] <= Q_ZERO;",
            "      end",
            "    end else if (int'(network_i) == 0) begin",
            "      if (load_x_i && int'(load_network_i) == 0) x_state_q[load_index_i] <= load_value_q_i;",
            "      if (init_i) begin",
            "        x_tick_q[init_index_i] <= x_state_q[init_index_i];",
            "        mu_q[init_index_i] <= init_bias_q_i;",
            "        back_q[init_index_i] <= Q_ZERO;",
            "      end",
            "      if (pred_accum_i) mu_q[pred_index_i] <= q_add(mu_q[pred_index_i], pred_value_q_i);",
            "      if (eps_i) eps_q[eps_index_i] <= q_sub(x_tick_q[eps_index_i], mu_q[eps_index_i]);",
            "      if (back_accum_i) back_q[back_index_i] <= q_add(back_q[back_index_i], back_value_q_i);",
            "      if (state_apply_i) x_state_q[state_index_i] <= q_add(x_tick_q[state_index_i], state_delta_q_i);",
            "    end",
            "  end",
            "endmodule",
            "",
        ]

    bank_defs = []
    bank_wires: list[str] = []
    bank_insts: list[str] = []
    bank_select_cases: list[str] = []
    lower_cases: list[str] = []
    upper_cases: list[str] = []
    all_assigns: list[str] = []
    slice_module = sv_ident(f"{module}_state_bank_slice{slice_width}") if use_sliced_state_banks else ""
    if use_sliced_state_banks:
        bank_defs.extend(emit_state_bank_slice(slice_module))
    for layer_idx, width in enumerate(widths):
        bank_module = sv_ident(f"{module}_state_bank_l{layer_idx}")
        read_index = sv_ident(f"l{layer_idx}_read_index")
        flat_wire = sv_ident(f"l{layer_idx}_x_state_flat_q")
        x_state_read = sv_ident(f"l{layer_idx}_x_state_read_q")
        x_tick_read = sv_ident(f"l{layer_idx}_x_tick_read_q")
        eps_read = sv_ident(f"l{layer_idx}_eps_read_q")
        mu_read = sv_ident(f"l{layer_idx}_mu_read_q")
        back_read = sv_ident(f"l{layer_idx}_back_read_q")
        bank_wires.extend(
            [
                f"  logic [{idx_addr_w - 1}:0] {read_index};",
                f"  q_t {x_state_read};",
                f"  q_t {x_tick_read};",
                f"  q_t {eps_read};",
                f"  q_t {mu_read};",
                f"  q_t {back_read};",
            ]
        )
        if not use_sliced_state_banks or use_slice_flat_outputs:
            bank_wires.append(f"  logic signed [{networks * max_width * 14 - 1}:0] {flat_wire};")
        bank_insts.extend(
            [
                f"  always_comb begin",
                f"    {read_index} = idx;",
                *(
                    [
                        "    if ((st == S_IDLE) || (st == S_DONE)) begin",
                        f"      {read_index} = final_read_index_i;",
                        "    end",
                    ]
                    if use_serial_final_readout and layer_idx == layers - 1
                    else []
                ),
                "    if ((st == S_PRED) || (st == S_BACK) || (st == S_WUP_ALPHA)) begin",
                f"      if (int'(pair_idx) == {layer_idx}) {read_index} = lower_idx[{idx_addr_w - 1}:0];",
                f"      if (upper_layer_idx == {layer_idx}) {read_index} = upper_idx[{idx_addr_w - 1}:0];",
                "    end",
                "  end",
            ]
        )
        if use_sliced_state_banks:
            slice_count = (width + slice_width - 1) // slice_width
            slice_read_terms: dict[str, list[str]] = {
                "x": [],
                "tick": [],
                "eps": [],
                "mu": [],
                "back": [],
            }
            for slice_idx in range(slice_count):
                start = slice_idx * slice_width
                end = min(width, start + slice_width)
                inst = sv_ident(f"l{layer_idx}_s{slice_idx}")
                active = sv_ident(f"{inst}_active")
                local_read = sv_ident(f"{inst}_read_local")
                init_bias = sv_ident(f"{inst}_init_bias_q")
                sx = sv_ident(f"{inst}_x_state_read_q")
                stick = sv_ident(f"{inst}_x_tick_read_q")
                seps = sv_ident(f"{inst}_eps_read_q")
                smu = sv_ident(f"{inst}_mu_read_q")
                sback = sv_ident(f"{inst}_back_read_q")
                bank_wires.extend(
                    [
                        f"  logic {active};",
                        f"  logic [{slice_addr_w - 1}:0] {local_read};",
                        f"  q_t {init_bias};",
                        f"  q_t {sx};",
                        f"  q_t {stick};",
                        f"  q_t {seps};",
                        f"  q_t {smu};",
                        f"  q_t {sback};",
                    ]
                )
                if use_slice_flat_outputs:
                    slice_flat = sv_ident(f"{inst}_x_state_flat_q")
                    bank_wires.append(f"  logic signed [{slice_width * 14 - 1}:0] {slice_flat};")
                init_cases = [
                    f"      {idx_addr_w}'d{global_idx}: {init_bias} = INIT_BIAS_Q[{layer_idx}][{global_idx}];"
                    for global_idx in range(start, end)
                ]
                bank_insts.extend(
                    [
                        f"  assign {active} = (int'({read_index}) >= {start}) && (int'({read_index}) < {end});",
                        f"  assign {local_read} = {read_index}[{slice_addr_w - 1}:0];",
                        f"  always_comb begin",
                        f"    {init_bias} = Q_ZERO;",
                        "    unique case (idx)",
                        *init_cases,
                        "      default: begin end",
                        "    endcase",
                        "  end",
                        f"  {slice_module} u_state_l{layer_idx}_s{slice_idx} (",
                        "    .clk(clk),",
                        "    .rst_n(rst_n),",
                        "    .state_reset_i(state_reset_i),",
                        "    .network_i(net_idx),",
                        f"    .read_index_i({local_read}),",
                        f"    .load_x_i(load_x_i && st == S_IDLE && (int'(load_layer_i) == {layer_idx}) && (int'(load_index_i) >= {start}) && (int'(load_index_i) < {end})),",
                        "    .load_network_i(load_network_i),",
                        f"    .load_index_i(load_index_i[{slice_addr_w - 1}:0]),",
                        "    .load_value_q_i(load_value_q_i),",
                        f"    .init_i(st == S_INIT && int'(layer_idx) == {layer_idx} && (int'(idx) >= {start}) && (int'(idx) < {end})),",
                        f"    .init_index_i(idx[{slice_addr_w - 1}:0]),",
                        f"    .init_bias_q_i({init_bias}),",
                        f"    .pred_accum_i(st == S_PRED && upper_layer_idx == {layer_idx} && (upper_idx >= {start}) && (upper_idx < {end})),",
                        f"    .pred_index_i(upper_idx[{slice_addr_w - 1}:0]),",
                        "    .pred_value_q_i(pair_pred_y),",
                        f"    .eps_i(st == S_EPS && int'(layer_idx) == {layer_idx} && (int'(idx) >= {start}) && (int'(idx) < {end})),",
                        f"    .eps_index_i(idx[{slice_addr_w - 1}:0]),",
                        f"    .back_accum_i(st == S_BACK && int'(pair_idx) == {layer_idx} && (lower_idx >= {start}) && (lower_idx < {end})),",
                        f"    .back_index_i(lower_idx[{slice_addr_w - 1}:0]),",
                        "    .back_value_q_i(pair_back_y),",
                        f"    .state_apply_i(st == S_STATE_APPLY && int'(layer_idx) == {layer_idx} && (int'(idx) >= {start}) && (int'(idx) < {end})),",
                        f"    .state_index_i(idx[{slice_addr_w - 1}:0]),",
                        "    .state_delta_q_i(state_mul_y),",
                        f"    .x_state_read_q_o({sx}),",
                        f"    .x_tick_read_q_o({stick}),",
                        f"    .eps_read_q_o({seps}),",
                        f"    .mu_read_q_o({smu}),",
                        f"    .back_read_q_o({sback})" + ("," if use_slice_flat_outputs else ""),
                        *(
                            [f"    .x_state_flat_q_o({slice_flat})"]
                            if use_slice_flat_outputs
                            else []
                        ),
                        "  );",
                        "",
                    ]
                )
                slice_read_terms["x"].append(f"    if ({active}) {x_state_read} = {sx};")
                slice_read_terms["tick"].append(f"    if ({active}) {x_tick_read} = {stick};")
                slice_read_terms["eps"].append(f"    if ({active}) {eps_read} = {seps};")
                slice_read_terms["mu"].append(f"    if ({active}) {mu_read} = {smu};")
                slice_read_terms["back"].append(f"    if ({active}) {back_read} = {sback};")
                if use_slice_flat_outputs:
                    for global_idx in range(start, end):
                        local_idx = global_idx - start
                        bank_insts.append(
                            f"  assign {flat_wire}[{global_idx * 14} +: 14] = {slice_flat}[{local_idx * 14} +: 14];"
                        )
            if use_slice_flat_outputs:
                for unused_idx in range(width, max_width):
                    bank_insts.append(f"  assign {flat_wire}[{unused_idx * 14} +: 14] = Q_ZERO;")
            bank_insts.extend(
                [
                    f"  always_comb begin",
                    f"    {x_state_read} = Q_ZERO;",
                    f"    {x_tick_read} = Q_ZERO;",
                    f"    {eps_read} = Q_ZERO;",
                    f"    {mu_read} = Q_ZERO;",
                    f"    {back_read} = Q_ZERO;",
                    *slice_read_terms["x"],
                    *slice_read_terms["tick"],
                    *slice_read_terms["eps"],
                    *slice_read_terms["mu"],
                    *slice_read_terms["back"],
                    "  end",
                    "",
                ]
            )
        else:
            bank_defs.extend(emit_exact_state_bank(layer_idx, width, bank_module))
            bank_insts.extend(
                [
                    f"  {bank_module} u_state_l{layer_idx} (",
                    "    .clk(clk),",
                    "    .rst_n(rst_n),",
                    "    .state_reset_i(state_reset_i),",
                    "    .network_i(net_idx),",
                    f"    .read_index_i({read_index}),",
                    f"    .load_x_i(load_x_i && st == S_IDLE && (int'(load_layer_i) == {layer_idx})),",
                    "    .load_network_i(load_network_i),",
                    "    .load_index_i(load_index_i),",
                    "    .load_value_q_i(load_value_q_i),",
                    f"    .init_i(st == S_INIT && int'(layer_idx) == {layer_idx}),",
                    "    .init_index_i(idx),",
                    f"    .pred_accum_i(st == S_PRED && upper_layer_idx == {layer_idx}),",
                    "    .pred_index_i(upper_idx[" + str(idx_addr_w - 1) + ":0]),",
                    "    .pred_value_q_i(pair_pred_y),",
                    f"    .eps_i(st == S_EPS && int'(layer_idx) == {layer_idx}),",
                    "    .eps_index_i(idx),",
                    f"    .back_accum_i(st == S_BACK && int'(pair_idx) == {layer_idx}),",
                    "    .back_index_i(lower_idx[" + str(idx_addr_w - 1) + ":0]),",
                    "    .back_value_q_i(pair_back_y),",
                    f"    .state_apply_i(st == S_STATE_APPLY && int'(layer_idx) == {layer_idx}),",
                    "    .state_index_i(idx),",
                    "    .state_delta_q_i(state_mul_y),",
                    f"    .x_state_read_q_o({x_state_read}),",
                    f"    .x_tick_read_q_o({x_tick_read}),",
                    f"    .eps_read_q_o({eps_read}),",
                    f"    .mu_read_q_o({mu_read}),",
                    f"    .back_read_q_o({back_read}),",
                    f"    .x_state_flat_q_o({flat_wire})",
                    "  );",
                    "",
                ]
            )
        bank_select_cases.extend(
            [
                f"      {layer_addr_w}'d{layer_idx}: begin",
                f"        current_x_tick_q = {x_tick_read};",
                f"        current_eps_q = {eps_read};",
                f"        current_mu_q = {mu_read};",
                f"        current_back_q = {back_read};",
                "      end",
            ]
        )
        if layer_idx < layers - 1:
            lower_cases.extend(
                [
                    f"      {pair_addr_w}'d{layer_idx}: begin",
                    f"        pair_lower_x_q = {x_tick_read};",
                    "      end",
                ]
            )
        if layer_idx > 0:
            upper_cases.extend(
                [
                    f"      {pair_addr_w}'d{layer_idx - 1}: begin",
                    f"        pair_upper_eps_q = {eps_read};",
                    "      end",
                ]
            )
        for net_idx in range(networks):
            for local_idx in range(max_width):
                if not use_sliced_state_banks or use_slice_flat_outputs:
                    dst = (net_idx * layers * max_width + layer_idx * max_width + local_idx) * 14
                    src = (net_idx * max_width + local_idx) * 14
                    all_assigns.append(f"  assign all_x_flat_q_o[{dst} +: 14] = {flat_wire}[{src} +: 14];")

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        *pair_defs,
        *bank_defs,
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
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        *(
            [
                f"    input  logic [{idx_addr_w - 1}:0] final_read_index_i,",
                "    output logic signed [13:0] final_read_value_q_o,",
            ]
            if use_serial_final_readout
            else []
        ),
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "",
        "  typedef enum logic [3:0] {",
        "    S_IDLE, S_INIT, S_PRED, S_EPS, S_BACK, S_STATE_DERIV,",
        "    S_STATE_APPLY, S_BIAS, S_WUP_ALPHA, S_WUP_APPLY,",
        *(
            ["    S_FINAL_READ_SETUP, S_FINAL_READ, S_DONE"]
            if use_flat_final_readout
            else ["    S_DONE"]
        ),
        "  } st_e;",
        "",
        f"  localparam int EDGE_COUNTS [0:{layers - 2}] = '{{{', '.join(str(v) for v in edge_counts)}}};",
        f"  localparam int WIDTHS_LOCAL [0:{layers - 1}] = '{{{', '.join(str(v) for v in widths)}}};",
        f"  localparam int ACT_KINDS_LOCAL [0:{layers - 1}] = '{{{', '.join(str(v) for v in act_kinds)}}};",
        "",
        "  st_e st;",
        f"  logic [{net_addr_w - 1}:0] net_idx;",
        f"  logic [{layer_addr_w - 1}:0] layer_idx;",
        f"  logic [{idx_addr_w - 1}:0] idx;",
        f"  logic [{pair_addr_w - 1}:0] pair_idx;",
        f"  logic [{edge_addr_w - 1}:0] edge_idx;",
        "  int lower_idx;",
        "  int upper_idx;",
        "  int upper_layer_idx;",
        "  q_t state_drive_q;",
        "  q_t learn_delta_q;",
        "  q_t pair_lower_x_q;",
        "  q_t pair_upper_eps_q;",
        "  q_t pair_pred_y;",
        "  q_t pair_back_y;",
        "  q_t current_x_tick_q;",
        "  q_t current_eps_q;",
        "  q_t current_mu_q;",
        "  q_t current_back_q;",
        "  q_t state_mul_y;",
        "  q_t state_mul_a;",
        "  q_t state_mul_b;",
        "",
        *bank_wires,
        "",
        *pair_wires,
        *bank_insts,
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        *(["  assign all_x_flat_q_o = 1'b0;"] if (use_flat_final_readout or use_serial_final_readout) else all_assigns),
        *(["  assign final_x_flat_q_o = '0;"] if use_serial_final_readout else []),
        *(["  assign final_read_value_q_o = l" + str(layers - 1) + "_x_tick_read_q;"] if use_serial_final_readout else []),
        "",
        *(
            [
                "  generate",
                "    for (genvar out_n = 0; out_n < NETWORKS; out_n++) begin : G_FINAL_OUT_N",
                "      for (genvar out_i = 0; out_i < MAX_WIDTH; out_i++) begin : G_FINAL_OUT_I",
                "        assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = all_x_flat_q_o[((out_n*LAYERS*MAX_WIDTH + (LAYERS-1)*MAX_WIDTH + out_i)*14) +: 14];",
                "      end",
                "    end",
                "  endgenerate",
            ]
            if not use_flat_final_readout and not use_serial_final_readout
            else []
        ),
        "",
        "  always_comb begin",
        "    lower_idx = 0;",
        "    upper_idx = 0;",
        "    unique case (pair_idx)",
        *edge_lookup_cases,
        "      default: begin end",
        "    endcase",
        "    upper_layer_idx = int'(pair_idx) + 1;",
        "  end",
        "",
        "  always_comb begin",
        "    current_x_tick_q = Q_ZERO;",
        "    current_eps_q = Q_ZERO;",
        "    current_mu_q = Q_ZERO;",
        "    current_back_q = Q_ZERO;",
        "    unique case (layer_idx)",
        *bank_select_cases,
        "      default: begin end",
        "    endcase",
        "  end",
        "",
        "  always_comb begin",
        "    pair_lower_x_q = Q_ZERO;",
        "    unique case (pair_idx)",
        *lower_cases,
        "      default: begin end",
        "    endcase",
        "  end",
        "",
        "  always_comb begin",
        "    pair_upper_eps_q = Q_ZERO;",
        "    unique case (pair_idx)",
        *upper_cases,
        "      default: begin end",
        "    endcase",
        "  end",
        "",
        "  always_comb begin",
        "    pair_pred_y = Q_ZERO;",
        "    pair_back_y = Q_ZERO;",
        "    unique case (pair_idx)",
        *pair_cases,
        "      default: begin end",
        "    endcase",
        "  end",
        "",
        "  always_comb begin",
        "    state_mul_a = Q_ZERO;",
        "    state_mul_b = Q_ZERO;",
        "    unique case (st)",
        "      S_STATE_DERIV: begin",
        "        state_mul_a = q_phi_prime(current_x_tick_q, ACT_KINDS_LOCAL[layer_idx]);",
        "        state_mul_b = current_back_q;",
        "      end",
        "      S_STATE_APPLY: begin",
        "        state_mul_a = gamma_q_i;",
        "        state_mul_b = state_drive_q;",
        "      end",
        "      S_BIAS: begin",
        "        state_mul_a = alpha_q_i;",
        "        state_mul_b = current_eps_q;",
        "      end",
        "      S_WUP_ALPHA: begin",
        "        state_mul_a = alpha_q_i;",
        "        state_mul_b = pair_upper_eps_q;",
        "      end",
        "      default: begin end",
        "    endcase",
        "  end",
        "  assign state_mul_y = q_mul(state_mul_a, state_mul_b);",
        "",
        "  task automatic advance_neuron(input st_e next_state);",
        "    begin",
        "      if (int'(idx) + 1 < WIDTHS_LOCAL[layer_idx]) begin",
        "        idx <= idx + 1'b1;",
        "      end else begin",
        "        idx <= '0;",
        "        if (int'(layer_idx) + 1 < LAYERS) begin",
        "          layer_idx <= layer_idx + 1'b1;",
        "        end else begin",
        "          layer_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  task automatic advance_edge(input st_e next_state);",
        "    begin",
        "      if (int'(edge_idx) + 1 < EDGE_COUNTS[pair_idx]) begin",
        "        edge_idx <= edge_idx + 1'b1;",
        "      end else begin",
        "        edge_idx <= '0;",
        "        if (int'(pair_idx) + 1 < LAYERS - 1) begin",
        "          pair_idx <= pair_idx + 1'b1;",
        "        end else begin",
        "          pair_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      net_idx <= '0;",
        "      layer_idx <= '0;",
        "      idx <= '0;",
        "      pair_idx <= '0;",
        "      edge_idx <= '0;",
        "      state_drive_q <= Q_ZERO;",
        "      learn_delta_q <= Q_ZERO;",
        *(["      final_x_flat_q_o <= '0;"] if use_flat_final_readout else []),
        "    end else begin",
        "      tick_o <= 1'b0;",
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        "            net_idx <= '0;",
        "            layer_idx <= '0;",
        "            idx <= '0;",
        "            pair_idx <= '0;",
        "            edge_idx <= '0;",
        "            st <= S_INIT;",
        "          end",
        "        end",
        "        S_INIT: begin",
        "          advance_neuron(S_PRED);",
        "        end",
        "        S_PRED: begin",
        "          advance_edge(S_EPS);",
        "        end",
        "        S_EPS: begin",
        "          advance_neuron(S_BACK);",
        "        end",
        "        S_BACK: begin",
        "          advance_edge(S_STATE_DERIV);",
        "        end",
        "        S_STATE_DERIV: begin",
        "          state_drive_q <= q_sub(state_mul_y, current_eps_q);",
        "          st <= S_STATE_APPLY;",
        "        end",
        "        S_STATE_APPLY: begin",
        "          st <= S_STATE_DERIV;",
        f"          advance_neuron({'S_FINAL_READ_SETUP' if use_flat_final_readout else 'S_DONE'});",
        "        end",
        "        S_BIAS: begin",
        "          advance_neuron(S_DONE);",
        "        end",
        "        S_WUP_ALPHA: begin",
        "          learn_delta_q <= state_mul_y;",
        "          st <= S_WUP_APPLY;",
        "        end",
        "        S_WUP_APPLY: begin",
        "          st <= S_WUP_ALPHA;",
        "          advance_edge(S_DONE);",
        "        end",
        *(
            [
                "        S_FINAL_READ_SETUP: begin",
                "          layer_idx <= LAYERS - 1;",
                "          idx <= '0;",
                "          final_x_flat_q_o <= '0;",
                "          st <= S_FINAL_READ;",
                "        end",
                "        S_FINAL_READ: begin",
                "          final_x_flat_q_o[(idx * 14) +: 14] <= current_x_tick_q;",
                f"          if (int'(idx) + 1 < {widths[-1]}) begin",
                "            idx <= idx + 1'b1;",
                "          end else begin",
                "            idx <= '0;",
                "            layer_idx <= '0;",
                "            st <= S_DONE;",
                "          end",
                "        end",
            ]
            if use_flat_final_readout
            else []
        ),
        "        S_DONE: begin",
        "          tick_o <= 1'b1;",
        "          st <= S_IDLE;",
        "        end",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_role_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    manifest: dict[str, object],
    ticks: int,
) -> None:
    from tb_gen import q_from_float, sv_q

    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(len(widths))
    idx_addr_w = clog2_width(max_width)
    final_bits = networks * max_width * 14
    all_bits = networks * len(widths) * max_width * 14
    active_edges = int(manifest["active_edges_per_network"])
    total_neurons = int(manifest["logical_neurons_total"])
    default_init = [
        q_from_float(1.0),
        q_from_float(-0.5),
        q_from_float(0.25),
        q_from_float(0.0),
        q_from_float(0.75),
        q_from_float(-1.0),
        q_from_float(0.125),
        q_from_float(0.5),
    ][: widths[0]]
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed [{final_bits - 1}:0] ref_final_x_flat_q_o;",
        f"  logic signed [{final_bits - 1}:0] dut_final_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] ref_all_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] dut_all_x_flat_q_o;",
        "  logic [31:0] ref_active_edges_per_network_o;",
        "  logic [31:0] dut_active_edges_per_network_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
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
                f"    .tick_o({prefix}_tick_o),",
                f"    .final_x_flat_q_o({prefix}_final_x_flat_q_o),",
                f"    .all_x_flat_q_o({prefix}_all_x_flat_q_o),",
                f"    .active_edges_per_network_o({prefix}_active_edges_per_network_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
            "    begin",
            "      @(negedge clk);",
            "      load_network_i = '0;",
            "      load_layer_i = layer;",
            "      load_index_i = idx;",
            "      load_value_q_i = value;",
            "      load_x_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      load_x_i = 1'b0;",
            "    end",
            "  endtask",
            "",
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_final_x_flat_q_o !== dut_final_x_flat_q_o) $fatal(1, \"final output mismatch on tick %0d\", tick_no);",
            "          if (ref_all_x_flat_q_o !== dut_all_x_flat_q_o) $fatal(1, \"all-state output mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(default_init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def kernel_widths(kernel: str, hidden: int, meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        roles = meta.get("roles")
        if isinstance(roles, dict):
            spec = roles.get(kernel)
            if isinstance(spec, dict) and "widths" in spec:
                widths = [int(v) for v in spec["widths"]]  # type: ignore[index]
                if len(widths) < 2 or any(width <= 0 for width in widths):
                    raise ValueError(f"invalid artifact widths for {kernel}: {widths}")
                return widths
    if kernel in {"value", "policy"}:
        return [2, hidden, 4]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [4, hidden, top_dim]
    raise ValueError(f"unsupported engine kernel: {kernel}")


def q_bus_bits(width: int) -> int:
    return max(width, 1) * 14


def q_bus_decl(width: int) -> str:
    return f"[{q_bus_bits(width) - 1}:0]"


def q_slice(signal: str, idx: str = "load_idx_q") -> str:
    return f"{signal}[({idx}*14) +: 14]"


def write_engine_top(path: Path, *, module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> None:
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    role_meta = {}
    for role, _block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        role_meta[role] = {
            "widths": widths,
            "layers": len(widths),
            "bottom": widths[0],
            "top": widths[-1],
            "max_width": max(widths),
        }
    required = {"encoder", "transition", "decoder", "policy", "value"}
    missing_roles = sorted(required - set(role_meta))
    if missing_roles:
        raise ValueError(f"engine requires roles: {', '.join(missing_roles)}")
    encoder = role_meta["encoder"]
    transition = role_meta["transition"]
    decoder = role_meta["decoder"]
    policy = role_meta["policy"]
    value = role_meta["value"]
    obs_load_count = max(int(encoder["bottom"]), int(transition["bottom"]))
    latent_load_count = int(encoder["top"])
    load_count = max(obs_load_count, latent_load_count)
    load_idx_w = clog2_width(load_count)
    obs_bits = q_bus_decl(obs_load_count)
    latent_bits = q_bus_decl(latent_load_count)
    action_bits = q_bus_decl(int(policy["top"]))
    value_bits = q_bus_decl(int(value["top"]))
    decoder_bits = q_bus_decl(int(decoder["top"]))
    transition_bits = q_bus_decl(int(transition["top"]))

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        f"    input  logic signed {obs_bits} observation_q_i,",
        f"    input  logic signed {obs_bits} transition_context_q_i,",
        "    output logic tick_o,",
        f"    output logic signed {action_bits} action_q_o,",
        f"    output logic signed {value_bits} value_q_o,",
        f"    output logic signed {latent_bits} latent_state_q_o,",
        f"    output logic signed {decoder_bits} decoder_recon_q_o,",
        f"    output logic signed {transition_bits} transition_prediction_q_o,",
        "    output logic [31:0] active_edges_per_engine_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        "",
        f"  assign active_edges_per_engine_o = 32'd{total_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  typedef enum logic [2:0] {",
        "    E_IDLE,",
        "    E_LOAD_OBS,",
        "    E_TICK_ENCODER,",
        "    E_LOAD_LATENT,",
        "    E_TICK_ROLES,",
        "    E_DONE",
        "  } engine_st_e;",
        "",
        "  engine_st_e engine_st_q;",
        f"  logic [{load_idx_w - 1}:0] load_idx_q;",
        f"  logic signed {obs_bits} observation_shift_q;",
        f"  logic signed {obs_bits} transition_context_shift_q;",
        f"  logic signed {latent_bits} latent_shift_q;",
        "",
    ]

    role_done_terms = []
    for role, block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        final_width = networks * max(widths) * 14
        net_addr_w = clog2_width(networks)
        layer_addr_w = clog2_width(len(widths))
        idx_addr_w = clog2_width(max(widths))
        load_layer_width = max(layer_addr_w, 1)
        tick_wire = f"{role}_tick_o"
        tick_in_wire = f"{role}_tick_i"
        done_wire = f"{role}_done_q"
        started_wire = f"{role}_started_q"
        load_wire = f"{role}_load_x"
        load_layer_wire = f"{role}_load_layer"
        load_value_wire = f"{role}_load_value_q"
        final_wire = f"{role}_final_x_flat_q"
        if role != "encoder":
            role_done_terms.append(f"{done_wire}")
        lines.extend(
            [
                f"  logic {tick_in_wire};",
                f"  logic {tick_wire};",
                f"  logic {done_wire};",
                f"  logic {started_wire};",
                f"  logic {load_wire};",
                f"  logic [{load_layer_width - 1}:0] {load_layer_wire};",
                f"  logic signed [13:0] {load_value_wire};",
                f"  logic signed [{final_width - 1}:0] {final_wire};",
                "",
                f"  {block_module} u_{role} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                f"    .tick_i({tick_in_wire}),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                f"    .load_x_i({load_wire}),",
                f"    .load_network_i({net_addr_w}'d0),",
                f"    .load_layer_i({layer_addr_w}'({load_layer_wire})),",
                f"    .load_index_i({idx_addr_w}'(load_idx_q)),",
                f"    .load_value_q_i({load_value_wire}),",
                f"    .tick_o({tick_wire}),",
                f"    .final_x_flat_q_o({final_wire})",
                "  );",
                "",
            ]
        )
    encoder_top_slice = "latent_shift_q[13:0]"
    all_roles_done = " & ".join(role_done_terms)
    lines.extend(
        [
            f"  assign latent_state_q_o = encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            f"  assign decoder_recon_q_o = decoder_final_x_flat_q[{q_bus_bits(int(decoder['top'])) - 1}:0];",
            f"  assign transition_prediction_q_o = transition_final_x_flat_q[{q_bus_bits(int(transition['top'])) - 1}:0];",
            f"  assign action_q_o = policy_final_x_flat_q[{q_bus_bits(int(policy['top'])) - 1}:0];",
            f"  assign value_q_o = value_final_x_flat_q[{q_bus_bits(int(value['top'])) - 1}:0];",
            "",
            "  always_comb begin",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.extend(
            [
                f"    {role}_tick_i = 1'b0;",
                f"    {role}_load_x = 1'b0;",
                f"    {role}_load_layer = '0;",
                f"    {role}_load_value_q = 14'sd0;",
            ]
        )
    lines.extend(
        [
            "    unique case (engine_st_q)",
            "      E_LOAD_OBS: begin",
            f"        encoder_load_x = (load_idx_q < {int(encoder['bottom'])});",
            "        encoder_load_layer = '0;",
            "        encoder_load_value_q = observation_shift_q[13:0];",
            f"        transition_load_x = (load_idx_q < {int(transition['bottom'])});",
            "        transition_load_layer = '0;",
            "        transition_load_value_q = transition_context_shift_q[13:0];",
            "      end",
            "      E_TICK_ENCODER: begin",
            "        encoder_tick_i = !encoder_done_q && !encoder_started_q;",
            "      end",
            "      E_LOAD_LATENT: begin",
            f"        policy_load_x = (load_idx_q < {int(policy['bottom'])});",
            "        policy_load_layer = '0;",
            f"        policy_load_value_q = {encoder_top_slice};",
            f"        value_load_x = (load_idx_q < {int(value['bottom'])});",
            "        value_load_layer = '0;",
            f"        value_load_value_q = {encoder_top_slice};",
            f"        decoder_load_x = (load_idx_q < {int(decoder['top'])});",
            f"        decoder_load_layer = {clog2_width(decoder['layers'])}'d{int(decoder['layers']) - 1};",
            f"        decoder_load_value_q = {encoder_top_slice};",
            "      end",
            "      E_TICK_ROLES: begin",
            "        transition_tick_i = !transition_done_q && !transition_started_q;",
            "        decoder_tick_i = !decoder_done_q && !decoder_started_q;",
            "        policy_tick_i = !policy_done_q && !policy_started_q;",
            "        value_tick_i = !value_done_q && !value_started_q;",
            "      end",
            "      default: begin",
            "      end",
            "    endcase",
            "  end",
            "",
            "  always_ff @(posedge clk) begin",
            "    if (!rst_n || state_reset_i) begin",
            "      engine_st_q <= E_IDLE;",
            "      load_idx_q <= '0;",
            "      observation_shift_q <= '0;",
            "      transition_context_shift_q <= '0;",
            "      latent_shift_q <= '0;",
            "      tick_o <= 1'b0;",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.append(f"      {role}_done_q <= 1'b0;")
        lines.append(f"      {role}_started_q <= 1'b0;")
    lines.extend(
        [
            "    end else begin",
            "      tick_o <= 1'b0;",
            "      if (encoder_tick_o) encoder_done_q <= 1'b1;",
            "      if (transition_tick_o) transition_done_q <= 1'b1;",
            "      if (decoder_tick_o) decoder_done_q <= 1'b1;",
            "      if (policy_tick_o) policy_done_q <= 1'b1;",
            "      if (value_tick_o) value_done_q <= 1'b1;",
            "      if (encoder_tick_i) encoder_started_q <= 1'b1;",
            "      if (transition_tick_i) transition_started_q <= 1'b1;",
            "      if (decoder_tick_i) decoder_started_q <= 1'b1;",
            "      if (policy_tick_i) policy_started_q <= 1'b1;",
            "      if (value_tick_i) value_started_q <= 1'b1;",
            "",
            "      unique case (engine_st_q)",
            "        E_IDLE: begin",
            "          if (tick_i) begin",
            "            load_idx_q <= '0;",
            "            observation_shift_q <= observation_q_i;",
            "            transition_context_shift_q <= transition_context_q_i;",
            "            encoder_done_q <= 1'b0;",
            "            encoder_started_q <= 1'b0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_LOAD_OBS;",
            "          end",
            "        end",
            "        E_LOAD_OBS: begin",
            "          observation_shift_q <= observation_shift_q >>> 14;",
            "          transition_context_shift_q <= transition_context_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{obs_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            engine_st_q <= E_TICK_ENCODER;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ENCODER: begin",
            "          if (encoder_tick_o) begin",
            "            load_idx_q <= '0;",
            f"            latent_shift_q <= encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            "            engine_st_q <= E_LOAD_LATENT;",
            "          end",
            "        end",
            "        E_LOAD_LATENT: begin",
            "          latent_shift_q <= latent_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{latent_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_TICK_ROLES;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ROLES: begin",
            f"          if ({all_roles_done}) begin",
            "            engine_st_q <= E_DONE;",
            "          end",
            "        end",
            "        E_DONE: begin",
            "          tick_o <= 1'b1;",
            "          engine_st_q <= E_IDLE;",
            "        end",
            "        default: engine_st_q <= E_IDLE;",
            "      endcase",
            "    end",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_engine_smoke_tb(
    path: Path,
    *,
    module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
) -> str:
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, _block_module, manifest in blocks
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    tb_module = f"tb_{module}_smoke"
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic tick_o;",
        f"  logic signed {q_bus_decl(action_count)} action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} transition_prediction_q_o;",
        "  logic [31:0] active_edges_per_engine_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .observation_q_i(observation_q_i),",
        "    .transition_context_q_i(transition_context_q_i),",
        "    .tick_o(tick_o),",
        "    .action_q_o(action_q_o),",
        "    .value_q_o(value_q_o),",
        "    .latent_state_q_o(latent_state_q_o),",
        "    .decoder_recon_q_o(decoder_recon_q_o),",
        "    .transition_prediction_q_o(transition_prediction_q_o),",
        "    .active_edges_per_engine_o(active_edges_per_engine_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        "  initial begin",
        f"    for (int i = 0; i < {obs_count}; i++) begin",
        "      observation_q_i[(i*14) +: 14] = 14'sd128 + 14'sd64 * i;",
        "      transition_context_q_i[(i*14) +: 14] = 14'sd64 + 14'sd32 * i;",
        "    end",
        "    repeat (2) @(posedge clk);",
        "    rst_n = 1'b1;",
        "    repeat (1) @(posedge clk);",
        f"    if (active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"engine edge count mismatch\");",
        f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"engine neuron count mismatch\");",
        "    @(negedge clk);",
        "    tick_i = 1'b1;",
        "    @(posedge clk);",
        "    @(negedge clk);",
        "    tick_i = 1'b0;",
        "    for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
        "      @(posedge clk);",
        "      if (tick_o) break;",
        "    end",
        "    if (!tick_o) $fatal(1, \"engine tick_o did not rise\");",
        f"    $display(\"PASS {tb_module}\");",
        "    $finish;",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return tb_module


def write_engine_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> None:
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, _block_module, manifest in blocks
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    obs_values = [1024, -512, 256, 0, 768, -1024, 128, 512][:obs_count]
    transition_values = [-256, 640, -128, 384, 0, 1024, -768, 256][:obs_count]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed {q_bus_decl(action_count)} ref_action_q_o;",
        f"  logic signed {q_bus_decl(action_count)} dut_action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} ref_value_q_o;",
        f"  logic signed {q_bus_decl(value_count)} dut_value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} ref_latent_state_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} dut_latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} ref_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} dut_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} ref_transition_prediction_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} dut_transition_prediction_q_o;",
        "  logic [31:0] ref_active_edges_per_engine_o;",
        "  logic [31:0] dut_active_edges_per_engine_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .observation_q_i(observation_q_i),",
                "    .transition_context_q_i(transition_context_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .action_q_o({prefix}_action_q_o),",
                f"    .value_q_o({prefix}_value_q_o),",
                f"    .latent_state_q_o({prefix}_latent_state_q_o),",
                f"    .decoder_recon_q_o({prefix}_decoder_recon_q_o),",
                f"    .transition_prediction_q_o({prefix}_transition_prediction_q_o),",
                f"    .active_edges_per_engine_o({prefix}_active_edges_per_engine_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 200000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"engine tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_action_q_o !== dut_action_q_o) $fatal(1, \"action mismatch on tick %0d\", tick_no);",
            "          if (ref_value_q_o !== dut_value_q_o) $fatal(1, \"value mismatch on tick %0d\", tick_no);",
            "          if (ref_latent_state_q_o !== dut_latent_state_q_o) $fatal(1, \"latent mismatch on tick %0d\", tick_no);",
            "          if (ref_decoder_recon_q_o !== dut_decoder_recon_q_o) $fatal(1, \"decoder mismatch on tick %0d\", tick_no);",
            "          if (ref_transition_prediction_q_o !== dut_transition_prediction_q_o) $fatal(1, \"transition mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for engine tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(obs_values):
        lines.append(f"    observation_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for idx, value in enumerate(transition_values):
        lines.append(f"    transition_context_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_engine_equiv_tb(
    path: Path,
    *,
    module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> str:
    from tb_gen import simulate, sv_q

    manifests = {role: manifest for role, _block_module, manifest in blocks}
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, manifest in manifests.items()
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    # Keep smoke-test stimuli inside signed 14-bit Q4.10 range even for wide
    # Humanoid-scale observation vectors.
    obs_q = [((idx % 64) - 32) * 16 for idx in range(obs_count)]
    transition_context_q = [((idx % 64) - 32) * 8 for idx in range(obs_count)]
    role_state: dict[str, list[list[int]] | None] = {role: None for role in role_widths}

    def initial_for(role: str, overrides: dict[int, list[int]]) -> dict[int, list[int]]:
        initial: dict[int, list[int]] = {}
        prior = role_state[role]
        if prior is not None:
            for layer_idx, width in enumerate(role_widths[role]):
                initial[layer_idx] = prior[layer_idx][:width]
        for layer_idx, values in overrides.items():
            initial[layer_idx] = values[: role_widths[role][layer_idx]]
        return initial

    expected_by_tick = []
    for _ in range(max(ticks, 1)):
        encoder_x, *_ = simulate(
            manifests["encoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("encoder", {0: obs_q[: role_widths["encoder"][0]]}),
        )
        role_state["encoder"] = encoder_x[0]
        latent_q = encoder_x[0][-1][:latent_count]

        transition_x, *_ = simulate(
            manifests["transition"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("transition", {0: transition_context_q[: role_widths["transition"][0]]}),
        )
        role_state["transition"] = transition_x[0]

        decoder_x, *_ = simulate(
            manifests["decoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("decoder", {len(role_widths["decoder"]) - 1: latent_q[: role_widths["decoder"][-1]]}),
        )
        role_state["decoder"] = decoder_x[0]

        policy_x, *_ = simulate(
            manifests["policy"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("policy", {0: latent_q[: role_widths["policy"][0]]}),
        )
        role_state["policy"] = policy_x[0]

        value_x, *_ = simulate(
            manifests["value"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("value", {0: latent_q[: role_widths["value"][0]]}),
        )
        role_state["value"] = value_x[0]

        expected_by_tick.append(
            {
                "latent_state_q_o": latent_q,
                "action_q_o": policy_x[0][-1][:action_count],
                "value_q_o": value_x[0][-1][:value_count],
                "decoder_recon_q_o": decoder_x[0][-1][:decoder_count],
                "transition_prediction_q_o": transition_x[0][-1][:transition_count],
            }
        )
    tb_module = f"tb_{module}_engine_equiv"
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic tick_o;",
        f"  logic signed {q_bus_decl(action_count)} action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} transition_prediction_q_o;",
        "  logic [31:0] active_edges_per_engine_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "  logic seen_tick;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .observation_q_i(observation_q_i),",
        "    .transition_context_q_i(transition_context_q_i),",
        "    .tick_o(tick_o),",
        "    .action_q_o(action_q_o),",
        "    .value_q_o(value_q_o),",
        "    .latent_state_q_o(latent_state_q_o),",
        "    .decoder_recon_q_o(decoder_recon_q_o),",
        "    .transition_prediction_q_o(transition_prediction_q_o),",
        "    .active_edges_per_engine_o(active_edges_per_engine_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        "  initial begin",
    ]
    for idx, value in enumerate(obs_q):
        lines.append(f"    observation_q_i[({idx}*14) +: 14] = {sv_q(value)};")
        lines.append(f"    transition_context_q_i[({idx}*14) +: 14] = {sv_q(transition_context_q[idx])};")
    lines.extend(
        [
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"engine edge count mismatch\");",
            f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"engine neuron count mismatch\");",
        ]
    )
    for tick_idx, expected in enumerate(expected_by_tick):
        lines.extend(
            [
                "    @(negedge clk);",
                "    tick_i = 1'b1;",
                "    @(posedge clk);",
                "    @(negedge clk);",
                "    tick_i = 1'b0;",
                "    seen_tick = 1'b0;",
                "    for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
                "      @(posedge clk);",
                "      if (tick_o) begin",
                "        seen_tick = 1'b1;",
                "        @(negedge clk);",
                "        #1;",
                "        break;",
                "      end",
                "    end",
                f"    if (!seen_tick) $fatal(1, \"engine tick_o did not rise on timestep {tick_idx + 1}\");",
            ]
        )
        for signal, values in expected.items():
            for idx, value in enumerate(values):
                lines.append(
                    f"    if ({signal}[({idx}*14) +: 14] !== {sv_q(value)}) "
                    f"$fatal(1, \"timestep {tick_idx + 1} {signal} idx {idx} mismatch: got %0d\", {signal}[({idx}*14) +: 14]);"
                )
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return tb_module


def write_engine_pin_order(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=1.0",
                "clk",
                "rst_n",
                "state_reset_i",
                "tick_i",
                "learn_enable_i",
                "alpha_q_i.*",
                "gamma_q_i.*",
                "observation_q_i.*",
                "transition_context_q_i.*",
                "",
                "#E",
                "@min_distance=1.0",
                "tick_o",
                "action_q_o.*",
                "value_q_o.*",
                "latent_state_q_o.*",
                "decoder_recon_q_o.*",
                "transition_prediction_q_o.*",
                "active_edges_per_engine_o.*",
                "logical_neurons_total_o.*",
                "",
            ]
        ),
        encoding="ascii",
    )


def engine_floorplan(total_neurons: int, total_edges: int) -> tuple[str, str, float]:
    if total_neurons <= 100 and total_edges <= 400:
        return "0 0 7000 5500", "150 150 6850 5350", 0.08
    return "0 0 10000 8000", "200 200 9800 7800", 0.06


def block_floorplan(total_neurons: int, total_edges: int) -> tuple[str, str, float]:
    if total_neurons <= 16 and total_edges <= 64:
        return "0 0 1200 900", "50 50 1150 850", 0.14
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
        "RUN_KLAYOUT_XOR": False,
        "RUN_IRDROP_REPORT": False,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": False,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": False,
        "QUIT_ON_SYNTH_CHECKS": False,
        "QUIT_ON_TIMING_VIOLATIONS": False,
        "QUIT_ON_HOLD_VIOLATIONS": False,
        "QUIT_ON_SETUP_VIOLATIONS": False,
        "QUIT_ON_MAGIC_DRC": False,
        "QUIT_ON_LVS_ERROR": False,
        "QUIT_ON_TR_DRC": False,
        "QUIT_ON_UNMAPPED_CELLS": 0,
        "STA_REPORT_POWER": False,
        "STA_WRITE_LIB": False,
        "CTS_REPORT_TIMING": False,
        "RT_MAX_LAYER": "met5",
        "DRT_MAX_LAYER": "met5",
        "DRT_OPT_ITERS": 8,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_ADJUSTMENT": 0.30,
        "GRT_REPAIR_ANTENNAS": grt_ant_iters > 0,
        "GRT_ANT_ITERS": grt_ant_iters,
        "GRT_ANT_MARGIN": grt_ant_margin,
        "GRT_MAX_DIODE_INS_ITERS": grt_ant_iters,
        "RUN_HEURISTIC_DIODE_INSERTION": heuristic_diodes,
        "HEURISTIC_ANTENNA_THRESHOLD": 90,
        "HEURISTIC_ANTENNA_INSERTION_MODE": "balanced",
        "DIODE_ON_PORTS": diode_on_ports,
        "RUN_FILL_INSERTION": False,
        "ROUTING_CORES": 4,
        "RUN_MAGIC": False,
        "RUN_MAGIC_DRC": False,
        "RUN_LVS": False,
        "RUN_SPEF_EXTRACTION": False,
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


def write_block_pin_order(path: Path) -> None:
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
                "",
                "#E",
                "@min_distance=2.0",
                "tick_o",
                "final_x_flat_q_o.*",
                "active_edges_per_network_o.*",
                "logical_neurons_total_o.*",
                "",
                "#N",
                "@min_distance=1.0",
                "all_x_flat_q_o.*",
                "",
            ]
        ),
        encoding="ascii",
    )


def write_state_bank_pin_order(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=2.0",
                "clk",
                "rst_n",
                "state_reset_i",
                "network_i.*",
                "read_index_i.*",
                "load_x_i",
                "load_network_i.*",
                "load_index_i.*",
                "load_value_q_i.*",
                "init_i",
                "init_index_i.*",
                "init_bias_q_i.*",
                "pred_accum_i",
                "pred_index_i.*",
                "pred_value_q_i.*",
                "eps_i",
                "eps_index_i.*",
                "back_accum_i",
                "back_index_i.*",
                "back_value_q_i.*",
                "state_apply_i",
                "state_index_i.*",
                "state_delta_q_i.*",
                "",
                "#E",
                "@min_distance=2.0",
                "x_state_read_q_o.*",
                "x_tick_read_q_o.*",
                "eps_read_q_o.*",
                "mu_read_q_o.*",
                "back_read_q_o.*",
                "",
            ]
        ),
        encoding="ascii",
    )


def write_tile_pin_order(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=2.0",
                "clk",
                "pair_idx_i.*",
                "edge_idx_i.*",
                "",
                "#W",
                "@min_distance=2.0",
                "lower_x_flat_q_i.*",
                "",
                "#E",
                "@min_distance=2.0",
                "upper_eps_flat_q_i.*",
                "",
                "#N",
                "@min_distance=2.0",
                "valid_o",
                "lower_idx_o.*",
                "upper_idx_o.*",
                "pred_y_o.*",
                "back_y_o.*",
                "",
            ]
        ),
        encoding="ascii",
    )


def write_scalar_pair_pin_order(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=2.0",
                "edge_idx_i.*",
                "",
                "#W",
                "@min_distance=2.0",
                "lower_x_q_i.*",
                "",
                "#E",
                "@min_distance=2.0",
                "upper_eps_q_i.*",
                "",
                "#N",
                "@min_distance=2.0",
                "pred_y_o.*",
                "back_y_o.*",
                "",
            ]
        ),
        encoding="ascii",
    )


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
    pin_order_kind: str = "block",
    role_name: str | None = None,
    manifest: dict[str, object],
    clock_period: float,
    rtl_style: str,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    core_util: int,
    placement_density: float | None,
    extra_lefs: list[Path] | None = None,
    extra_gds_files: list[Path] | None = None,
    verilog_blackboxes: list[Path] | None = None,
    macro_placement_cfg: Path | None = None,
    die_area_override: str | None = None,
    core_area_override: str | None = None,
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
    if pin_order_kind == "state_bank":
        copied.write_text(narrow_state_bank_openlane_source(copied.read_text(encoding="ascii"), module), encoding="ascii")
    copied_sources.append(copied)
    pkg = block_sv.with_name(block_sv.stem + "_pkg.sv")
    if pkg.exists():
        dst = src_dir / pkg.name
        shutil.copy2(pkg, dst)
        copied_sources.insert(0, dst)
    if role_name is not None and pin_order_kind == "block":
        core_module = f"{module}_core"
        original_text = copied.read_text(encoding="ascii")
        original_text = re.sub(rf"\bmodule\s+{re.escape(module)}\b", f"module {core_module}", original_text, count=1)
        core_path = src_dir / f"{core_module}.sv"
        core_path.write_text(original_text, encoding="ascii")
        copied.unlink()
        wrapper_path = src_dir / f"{module}.sv"
        write_slim_role_wrapper(
            wrapper_path,
            module=module,
            core_module=core_module,
            role=role_name,
            manifest=manifest,
        )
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
    if pin_order_kind == "tile":
        write_tile_pin_order(pin_order)
    elif pin_order_kind == "scalar_pair":
        write_scalar_pair_pin_order(pin_order)
    elif pin_order_kind == "state_bank":
        write_state_bank_pin_order(pin_order)
    elif role_name is not None:
        write_role_parent_pin_order(pin_order, role=role_name, emit_final=role_name == "value")
    else:
        write_block_pin_order(pin_order)
    total_neurons = int(manifest["logical_neurons_total"])
    total_edges = int(manifest["active_edges_per_network"]) * int(manifest["networks"])
    if pin_order_kind == "scalar_pair":
        die_area, core_area, density = "0 0 1000 1000", "80 80 920 920", 0.20
    elif pin_order_kind == "tile":
        die_area, core_area, density = "0 0 8000 8000", "200 200 7800 7800", 0.05
    else:
        die_area, core_area, density = block_floorplan(total_neurons, total_edges)
    if die_area_override is not None:
        die_area = die_area_override
    if core_area_override is not None:
        core_area = core_area_override
    write_openlane_config(
        work_dir=work_dir,
        module=module,
        verilog_files=[lowered_v],
        pin_order=pin_order,
        die_area=die_area,
        core_area=core_area,
        density=density,
        clock_period=clock_period,
        core_util=core_util,
        heuristic_diodes=heuristic_diodes,
        diode_on_ports=diode_on_ports,
        grt_ant_iters=grt_ant_iters,
        grt_ant_margin=grt_ant_margin,
        placement_density=placement_density,
        extra_lefs=extra_lefs,
        extra_gds_files=extra_gds_files,
        verilog_blackboxes=verilog_blackboxes,
        macro_placement_cfg=macro_placement_cfg,
        extra_config=extra_config,
    )
    (work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "kind": "role_macro_local_q4_10",
                "rtl_style": rtl_style,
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


def prepare_engine_openlane(
    *,
    work_dir: Path,
    module: str,
    rtl_dir: Path,
    engine_sv: Path,
    block_modules: list[str],
    total_neurons: int,
    total_edges: int,
    clock_period: float,
    rtl_style: str,
    heuristic_diodes: bool,
    diode_on_ports: str,
    grt_ant_iters: int,
    grt_ant_margin: int,
    die_area_override: str | None,
    core_area_override: str | None,
    core_util: int,
    placement_density: float | None,
) -> None:
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    sv_sources = [engine_sv] + [rtl_dir / f"{block}.sv" for block in block_modules]
    copied_sources = []
    for src in sv_sources:
        dst = src_dir / src.name
        shutil.copy2(src, dst)
        copied_sources.append(dst)
        pkg = src.with_name(src.stem + "_pkg.sv")
        if pkg.exists():
            shutil.copy2(pkg, src_dir / pkg.name)

    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    cmd = [str(DEFAULT_SV2V), f"-I{src_dir}", f"--top={module}", *[str(src) for src in copied_sources]]
    with raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)
    lowered, rewrites = rewrite_sv2v_for_yosys(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    pin_order = work_dir / "pin_order.cfg"
    write_engine_pin_order(pin_order)
    die_area, core_area, density = engine_floorplan(total_neurons, total_edges)
    if die_area_override is not None:
        die_area = die_area_override
    if core_area_override is not None:
        core_area = core_area_override
    write_openlane_config(
        work_dir=work_dir,
        module=module,
        verilog_files=[lowered_v],
        pin_order=pin_order,
        die_area=die_area,
        core_area=core_area,
        density=density,
        clock_period=clock_period,
        core_util=core_util,
        heuristic_diodes=heuristic_diodes,
        diode_on_ports=diode_on_ports,
        grt_ant_iters=grt_ant_iters,
        grt_ant_margin=grt_ant_margin,
        placement_density=placement_density,
    )
    (work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "kind": "cartpole_engine_local_q4_10",
                "blocks": block_modules,
                "rtl_style": rtl_style,
                "logical_neurons_total": total_neurons,
                "active_edges_total": total_edges,
                "engine_sv": str(engine_sv),
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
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
    image = os.environ.get(
        "OPENLANE_IMAGE",
        "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64",
    )
    container = f"ol_{run_tag}_{os.getpid()}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container,
        "--memory",
        memory,
        "--cpus",
        str(cpus),
        "-v",
        "/tmp:/tmp",
        "-v",
        f"{ROOT}:{ROOT}",
        "-v",
        f"{pdk_root}:{pdk_root}",
        "-v",
        f"{openlane_root}:/openlane",
        "-e",
        f"PWD={ROOT}",
        "-e",
        f"PDK_ROOT={pdk_root}",
        "-e",
        f"PDK={pdk}",
        image,
        "/openlane/flow.tcl",
        "-design",
        str(work_dir),
        "-tag",
        run_tag,
        "-overwrite",
    ]
    print("+ " + " ".join(cmd), flush=True)
    try:
        subprocess.run(
            cmd,
            cwd=ROOT,
            check=True,
            timeout=None if timeout_min is None else timeout_min * 60,
        )
        return True
    except subprocess.CalledProcessError:
        if allow_failure:
            return False
        raise
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "rm", "-f", container], cwd=ROOT, check=False)
        raise SystemExit(f"OpenLane timed out after {timeout_min} minutes: {work_dir}") from exc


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
    global_def = route_dir / "11-global.def"
    global_guide = route_dir / "11-global.guide"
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
                'read_def "$run_dir/tmp/routing/11-global.def"',
                'read_guides "$run_dir/tmp/routing/11-global.guide"',
                f"set_thread_count {cpus}",
                "set_routing_layers -signal met3-met5 -clock met3-met5",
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
    cmd = [
        "docker",
        "run",
        "--rm",
        "--memory",
        memory,
        "--cpus",
        str(cpus),
        "-v",
        "/tmp:/tmp",
        "-v",
        f"{ROOT}:{ROOT}",
        "-v",
        f"{pdk_root}:{pdk_root}",
        "--entrypoint",
        "/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad",
        os.environ.get("ORFS_IMAGE", "openroad/orfs:latest"),
        "-no_init",
        str(direct_tcl),
    ]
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
    stream_cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        "/tmp:/tmp",
        "-v",
        f"{ROOT}:{ROOT}",
        "-v",
        f"{pdk_root}:{pdk_root}",
        "-v",
        f"{openlane_root}:/openlane",
        os.environ.get(
            "OPENLANE_IMAGE",
            "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64",
        ),
        "python3",
        "/openlane/scripts/klayout/stream_out.py",
        "--output",
        str(gds),
        "--lyt",
        config["KLAYOUT_TECH"],
        "--lym",
        config["KLAYOUT_DEF_LAYER_MAP"],
        "--lyp",
        config["KLAYOUT_PROPERTIES"],
        "--top",
        config["DESIGN_NAME"],
        "--with-gds-file",
        config["GDS_FILES"],
    ]
    for macro_gds in config.get("EXTRA_GDS_FILES", "").split():
        stream_cmd.extend(["--with-gds-file", macro_gds])
    stream_cmd.extend(["--input-lef", str(merged_lef), str(routed_def)])
    print("+ " + " ".join(stream_cmd), flush=True)
    subprocess.run(stream_cmd, cwd=ROOT, check=True, timeout=None if timeout_min is None else timeout_min * 60)
    if not gds.exists():
        raise SystemExit(f"ORFS stream-out did not produce GDS: {gds}")
    return gds


def extract_sv_module(source: str, module: str) -> str:
    match = re.search(rf"(?m)^module\s+{re.escape(module)}\b", source)
    if match is None:
        raise ValueError(f"module not found in generated RTL: {module}")
    end = source.find("\nendmodule", match.start())
    if end < 0:
        raise ValueError(f"endmodule not found for generated RTL module: {module}")
    end += len("\nendmodule")
    return source[match.start() : end] + "\n"


def narrow_state_bank_openlane_source(source: str, module: str) -> str:
    module_text = extract_sv_module(source, module)
    module_text = re.sub(
        r"(?m)^(\s*output\s+logic\s+signed\s+\[13:0\]\s+back_read_q_o),\n"
        r"\s*output\s+logic\s+signed\s+\[[^\n]+\]\s+x_state_flat_q_o\n",
        r"\1\n",
        module_text,
    )
    module_text = re.sub(r"(?m)^\s*assign\s+x_state_flat_q_o\[[^\n]+\n", "", module_text)
    if "x_state_flat_q_o" in module_text:
        raise ValueError(f"failed to narrow state-bank flat output for module: {module}")
    return "`timescale 1ns/1ps\n`default_nettype none\n\n" + module_text + "\n`default_nettype wire\n"


def write_state_bank_slice_openlane_source(
    path: Path,
    *,
    module: str,
    pkg_module: str,
    layer_idx: int,
    layer_width: int,
    slice_start: int,
    slice_width: int,
    idx_addr_w: int,
    net_addr_w: int,
) -> None:
    end = min(layer_width, slice_start + slice_width)
    count = max(0, end - slice_start)
    if count <= 0:
        raise ValueError(f"empty state-bank slice for {module}")

    read_cases: list[str] = []
    update_cases = {
        "load": [],
        "init": [],
        "pred": [],
        "eps": [],
        "back": [],
        "state": [],
    }
    for local_idx, global_idx in enumerate(range(slice_start, end)):
        read_cases.extend(
            [
                f"      {idx_addr_w}'d{global_idx}: begin",
                f"        x_state_read_q_o = x_state_q[{local_idx}];",
                f"        x_tick_read_q_o = x_tick_q[{local_idx}];",
                f"        eps_read_q_o = eps_q[{local_idx}];",
                f"        mu_read_q_o = mu_q[{local_idx}];",
                f"        back_read_q_o = back_q[{local_idx}];",
                "      end",
            ]
        )
        update_cases["load"].extend(
            [
                f"          {idx_addr_w}'d{global_idx}: begin",
                f"            x_state_q[{local_idx}] <= load_value_q_i;",
                "          end",
            ]
        )
        update_cases["init"].extend(
            [
                f"          {idx_addr_w}'d{global_idx}: begin",
                f"            x_tick_q[{local_idx}] <= x_state_q[{local_idx}];",
                f"            mu_q[{local_idx}] <= INIT_BIAS_Q[{layer_idx}][{global_idx}];",
                f"            back_q[{local_idx}] <= Q_ZERO;",
                "          end",
            ]
        )
        update_cases["pred"].extend(
            [
                f"          {idx_addr_w}'d{global_idx}: begin",
                f"            mu_q[{local_idx}] <= q_add(mu_q[{local_idx}], pred_value_q_i);",
                "          end",
            ]
        )
        update_cases["eps"].extend(
            [
                f"          {idx_addr_w}'d{global_idx}: begin",
                f"            eps_q[{local_idx}] <= q_sub(x_tick_q[{local_idx}], mu_q[{local_idx}]);",
                "          end",
            ]
        )
        update_cases["back"].extend(
            [
                f"          {idx_addr_w}'d{global_idx}: begin",
                f"            back_q[{local_idx}] <= q_add(back_q[{local_idx}], back_value_q_i);",
                "          end",
            ]
        )
        update_cases["state"].extend(
            [
                f"          {idx_addr_w}'d{global_idx}: begin",
                f"            x_state_q[{local_idx}] <= q_add(x_tick_q[{local_idx}], state_delta_q_i);",
                "          end",
            ]
        )

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        f"    input  logic [{net_addr_w - 1}:0] network_i,",
        f"    input  logic [{idx_addr_w - 1}:0] read_index_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    input  logic init_i,",
        f"    input  logic [{idx_addr_w - 1}:0] init_index_i,",
        "    input  logic pred_accum_i,",
        f"    input  logic [{idx_addr_w - 1}:0] pred_index_i,",
        "    input  logic signed [13:0] pred_value_q_i,",
        "    input  logic eps_i,",
        f"    input  logic [{idx_addr_w - 1}:0] eps_index_i,",
        "    input  logic back_accum_i,",
        f"    input  logic [{idx_addr_w - 1}:0] back_index_i,",
        "    input  logic signed [13:0] back_value_q_i,",
        "    input  logic state_apply_i,",
        f"    input  logic [{idx_addr_w - 1}:0] state_index_i,",
        "    input  logic signed [13:0] state_delta_q_i,",
        "    output logic signed [13:0] x_state_read_q_o,",
        "    output logic signed [13:0] x_tick_read_q_o,",
        "    output logic signed [13:0] eps_read_q_o,",
        "    output logic signed [13:0] mu_read_q_o,",
        "    output logic signed [13:0] back_read_q_o" + ("," if emit_flat_output else ""),
        *(
            [f"    output logic signed [{slice_width * 14 - 1}:0] x_state_flat_q_o"]
            if emit_flat_output
            else []
        ),
        ");",
        f"  import {pkg_module}_pkg::*;",
        f"  q_t x_state_q [{count}];",
        f"  q_t x_tick_q  [{count}];",
        f"  q_t eps_q     [{count}];",
        f"  q_t mu_q      [{count}];",
        f"  q_t back_q    [{count}];",
        "",
        "  always_comb begin",
        "    x_state_read_q_o = Q_ZERO;",
        "    x_tick_read_q_o = Q_ZERO;",
        "    eps_read_q_o = Q_ZERO;",
        "    mu_read_q_o = Q_ZERO;",
        "    back_read_q_o = Q_ZERO;",
        "    unique case (read_index_i)",
        *read_cases,
        "      default: begin end",
        "    endcase",
        "  end",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        f"      for (int i = 0; i < {count}; i++) begin",
        "        x_state_q[i] <= Q_ZERO;",
        "        x_tick_q[i] <= Q_ZERO;",
        "        eps_q[i] <= Q_ZERO;",
        "        mu_q[i] <= Q_ZERO;",
        "        back_q[i] <= Q_ZERO;",
        "      end",
        "    end else if (int'(network_i) == 0) begin",
        "      if (load_x_i && int'(load_network_i) == 0) begin",
        "        unique case (load_index_i)",
        *update_cases["load"],
        "          default: begin end",
        "        endcase",
        "      end",
        "      if (init_i) begin",
        "        unique case (init_index_i)",
        *update_cases["init"],
        "          default: begin end",
        "        endcase",
        "      end",
        "      if (pred_accum_i) begin",
        "        unique case (pred_index_i)",
        *update_cases["pred"],
        "          default: begin end",
        "        endcase",
        "      end",
        "      if (eps_i) begin",
        "        unique case (eps_index_i)",
        *update_cases["eps"],
        "          default: begin end",
        "        endcase",
        "      end",
        "      if (back_accum_i) begin",
        "        unique case (back_index_i)",
        *update_cases["back"],
        "          default: begin end",
        "        endcase",
        "      end",
        "      if (state_apply_i) begin",
        "        unique case (state_index_i)",
        *update_cases["state"],
        "          default: begin end",
        "        endcase",
        "      end",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
        "",
    ]
    path.write_text("\n".join(lines), encoding="ascii")


def write_generic_state_bank_slice_openlane_source(
    path: Path,
    *,
    module: str,
    slice_width: int,
    emit_flat_output: bool = False,
) -> None:
    idx_addr_w = clog2_width(slice_width)
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic [0:0] network_i,",
        f"    input  logic [{idx_addr_w - 1}:0] read_index_i,",
        "    input  logic load_x_i,",
        "    input  logic [0:0] load_network_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    input  logic init_i,",
        f"    input  logic [{idx_addr_w - 1}:0] init_index_i,",
        "    input  logic signed [13:0] init_bias_q_i,",
        "    input  logic pred_accum_i,",
        f"    input  logic [{idx_addr_w - 1}:0] pred_index_i,",
        "    input  logic signed [13:0] pred_value_q_i,",
        "    input  logic eps_i,",
        f"    input  logic [{idx_addr_w - 1}:0] eps_index_i,",
        "    input  logic back_accum_i,",
        f"    input  logic [{idx_addr_w - 1}:0] back_index_i,",
        "    input  logic signed [13:0] back_value_q_i,",
        "    input  logic state_apply_i,",
        f"    input  logic [{idx_addr_w - 1}:0] state_index_i,",
        "    input  logic signed [13:0] state_delta_q_i,",
        "    output logic signed [13:0] x_state_read_q_o,",
        "    output logic signed [13:0] x_tick_read_q_o,",
        "    output logic signed [13:0] eps_read_q_o,",
        "    output logic signed [13:0] mu_read_q_o,",
        "    output logic signed [13:0] back_read_q_o",
        ");",
        "  localparam logic signed [13:0] Q_ZERO = 14'sd0;",
        "  localparam logic signed [13:0] Q_MAX = 14'sd8191;",
        "  localparam logic signed [13:0] Q_MIN = -14'sd8192;",
        "",
        "  function automatic logic signed [13:0] q_sat(input logic signed [27:0] value);",
        "    if (value > {{14{Q_MAX[13]}}, Q_MAX}) q_sat = Q_MAX;",
        "    else if (value < {{14{Q_MIN[13]}}, Q_MIN}) q_sat = Q_MIN;",
        "    else q_sat = value[13:0];",
        "  endfunction",
        "",
        "  function automatic logic signed [13:0] q_add(input logic signed [13:0] a, input logic signed [13:0] b);",
        "    q_add = q_sat({{14{a[13]}}, a} + {{14{b[13]}}, b});",
        "  endfunction",
        "",
        "  function automatic logic signed [13:0] q_sub(input logic signed [13:0] a, input logic signed [13:0] b);",
        "    q_sub = q_sat({{14{a[13]}}, a} - {{14{b[13]}}, b});",
        "  endfunction",
        "",
        f"  logic signed [13:0] x_state_q [{slice_width}];",
        f"  logic signed [13:0] x_tick_q  [{slice_width}];",
        f"  logic signed [13:0] eps_q     [{slice_width}];",
        f"  logic signed [13:0] mu_q      [{slice_width}];",
        f"  logic signed [13:0] back_q    [{slice_width}];",
        "",
        "  always_comb begin",
        "    x_state_read_q_o = x_state_q[read_index_i];",
        "    x_tick_read_q_o = x_tick_q[read_index_i];",
        "    eps_read_q_o = eps_q[read_index_i];",
        "    mu_read_q_o = mu_q[read_index_i];",
        "    back_read_q_o = back_q[read_index_i];",
        "  end",
        "",
        *(
            [
                "  generate",
                f"    for (genvar flat_i = 0; flat_i < {slice_width}; flat_i++) begin : G_SLICE_FLAT",
                "      assign x_state_flat_q_o[flat_i*14 +: 14] = x_state_q[flat_i];",
                "    end",
                "  endgenerate",
                "",
            ]
            if emit_flat_output
            else []
        ),
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        f"      for (int i = 0; i < {slice_width}; i++) begin",
        "        x_state_q[i] <= Q_ZERO;",
        "        x_tick_q[i] <= Q_ZERO;",
        "        eps_q[i] <= Q_ZERO;",
        "        mu_q[i] <= Q_ZERO;",
        "        back_q[i] <= Q_ZERO;",
        "      end",
        "    end else if (int'(network_i) == 0) begin",
        "      if (load_x_i && int'(load_network_i) == 0) x_state_q[load_index_i] <= load_value_q_i;",
        "      if (init_i) begin",
        "        x_tick_q[init_index_i] <= x_state_q[init_index_i];",
        "        mu_q[init_index_i] <= init_bias_q_i;",
        "        back_q[init_index_i] <= Q_ZERO;",
        "      end",
        "      if (pred_accum_i) mu_q[pred_index_i] <= q_add(mu_q[pred_index_i], pred_value_q_i);",
        "      if (eps_i) eps_q[eps_index_i] <= q_sub(x_tick_q[eps_index_i], mu_q[eps_index_i]);",
        "      if (back_accum_i) back_q[back_index_i] <= q_add(back_q[back_index_i], back_value_q_i);",
        "      if (state_apply_i) x_state_q[state_index_i] <= q_add(x_tick_q[state_index_i], state_delta_q_i);",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
        "",
    ]
    path.write_text("\n".join(lines), encoding="ascii")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a local-neighbor manifest from a Python artifact, generate RTL, "
            "generate equivalence testbenches, and run Verilator."
        )
    )
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--kernel", default="policy")
    parser.add_argument("--engine", choices=["cartpole", "artifact"], default=None)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--tile-width", type=int, default=8)
    parser.add_argument("--emit-tile-rtl", action="store_true")
    parser.add_argument("--emit-tiled-role-rtl", action="store_true")
    parser.add_argument("--emit-tile-module-role-rtl", action="store_true")
    parser.add_argument("--emit-scalar-pair-role-rtl", action="store_true")
    parser.add_argument("--emit-state-bank-role-rtl", action="store_true")
    parser.add_argument("--emit-sliced-state-bank-role-rtl", action="store_true")
    parser.add_argument("--emit-physical-sliced-state-bank-role-rtl", action="store_true")
    parser.add_argument("--networks", type=int, default=1)
    parser.add_argument("--module", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--rtl-style", choices=["flat", "sequential"], default="flat")
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument(
        "--physical-fixed-roles",
        default="auto",
        help="Comma-separated engine roles whose weights/biases synthesize as constants. "
        "Use 'auto' for fixed-G artifacts, or 'none' to disable.",
    )
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--skip-learn", action="store_true")
    parser.add_argument("--skip-verilator", action="store_true")
    parser.add_argument("--run-openlane", action="store_true")
    parser.add_argument("--prepare-openlane", action="store_true")
    parser.add_argument(
        "--openlane-hierarchy",
        choices=[
            "flat",
            "roles",
            "statebanks",
            "statebank_slices",
            "statebank_slice_generic",
            "statebank_slice_macro_roles",
            "hybrid_macros",
            "tiles",
            "pairs",
        ],
        default="flat",
    )
    parser.add_argument("--openlane-target", choices=["original", "tilemod", "pairmod", "statebank"], default="original")
    parser.add_argument("--openlane-roles", default="all")
    parser.add_argument("--openlane-tiles", choices=["first", "all"], default="first")
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    parser.add_argument("--openlane-timeout-min", type=int, default=30)
    parser.add_argument("--openlane-heuristic-diodes", action="store_true")
    parser.add_argument("--openlane-diode-on-ports", choices=["none", "in", "out", "both"], default="none")
    parser.add_argument("--openlane-grt-ant-iters", type=int, default=8)
    parser.add_argument("--openlane-grt-ant-margin", type=int, default=10)
    parser.add_argument("--openlane-die-area", default=None)
    parser.add_argument("--openlane-core-area", default=None)
    parser.add_argument("--openlane-core-util", type=int, default=6)
    parser.add_argument("--openlane-density", type=float, default=None)
    parser.add_argument(
        "--openlane-flatten-statebank",
        action="store_true",
        help="Allow OpenLane/Yosys to flatten statebank role RTL instead of preserving statebank hierarchy.",
    )
    parser.add_argument(
        "--statebank-slice-flat-output",
        action="store_true",
        help="For the reusable statebank slice macro, expose the slice state as a flat debug/output bus.",
    )
    parser.add_argument(
        "--statebank-slice-macro-lef",
        type=Path,
        default=None,
        help="LEF for the reusable statebank slice macro used by --openlane-hierarchy statebank_slice_macro_roles.",
    )
    parser.add_argument(
        "--statebank-slice-macro-gds",
        type=Path,
        default=None,
        help="GDS for the reusable statebank slice macro used by --openlane-hierarchy statebank_slice_macro_roles.",
    )
    parser.add_argument("--compose-k8-macros", action="store_true")
    parser.add_argument("--export-k8-lefs", action="store_true")
    parser.add_argument("--prepare-macro-roles", action="store_true")
    parser.add_argument("--run-macro-roles", action="store_true")
    parser.add_argument("--macro-roles", default="policy")
    parser.add_argument(
        "--macro-tile-work-dirs",
        default=None,
        help="Comma-separated OpenLane tile work directories to collect for K8 macro composition.",
    )
    parser.add_argument("--macro-out-dir", type=Path, default=None)
    parser.add_argument("--compose-role-macros", action="store_true")
    parser.add_argument("--export-role-lefs", action="store_true")
    parser.add_argument("--prepare-role-parent", action="store_true")
    parser.add_argument("--run-role-parent", action="store_true")
    parser.add_argument(
        "--reuse-role-macros",
        action="store_true",
        help="Skip role hardening and reuse existing hardened role macro artifacts for parent composition.",
    )
    parser.add_argument(
        "--role-local-parent",
        action="store_true",
        help="Expose one external access port group per role instead of a shared serialized parent bus.",
    )
    parser.add_argument(
        "--orfs-direct-droute-parent",
        action="store_true",
        help="After parent global routing, finish detailed route with openroad/orfs:latest and stream out GDS.",
    )
    parser.add_argument("--prepare-pair-role-parent", action="store_true")
    parser.add_argument("--run-pair-role-parent", action="store_true")
    parser.add_argument(
        "--role-macro-work-dir",
        type=Path,
        default=None,
        help="OpenLane work dir containing hardened whole-role runs from --openlane-hierarchy roles.",
    )
    args = parser.parse_args()

    artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")

    meta = artifact_meta(artifact)
    task_name = sv_ident(str(meta.get("task_name", args.engine or "cartpole")))
    module = sv_ident(args.module or (f"{task_name}_engine_local_q4_10" if args.engine else f"cartpole_{args.kernel}_local_q4_10"))
    out_dir = args.out_dir if args.out_dir is not None else Path("runs") / f"{module}_flow"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    rtl_dir = out_dir / "generated"
    tb_dir = out_dir / "tb"

    if args.engine:
        keys = artifact_keys(artifact)
        hidden = int(meta["hidden"])
        kernels = artifact_engine_kernels(meta)
        fixed_roles = physical_fixed_roles(meta, args.physical_fixed_roles)
        unknown_fixed = sorted(fixed_roles - set(kernels))
        if unknown_fixed:
            raise SystemExit(f"--physical-fixed-roles contains roles not in artifact: {', '.join(unknown_fixed)}")
        blocks: list[tuple[str, str, dict[str, object]]] = []
        tilemod_blocks: list[tuple[str, str, dict[str, object]]] = []
        tilemod_sources: list[Path] = []
        pairmod_blocks: list[tuple[str, str, dict[str, object]]] = []
        pairmod_sources: list[Path] = []
        statebank_blocks: list[tuple[str, str, dict[str, object]]] = []
        statebank_sources: list[Path] = []
        sliced_statebank_blocks: list[tuple[str, str, dict[str, object]]] = []
        sliced_statebank_sources: list[Path] = []
        physical_sliced_statebank_blocks: list[tuple[str, str, dict[str, object]]] = []
        physical_sliced_statebank_sources: list[Path] = []
        for kernel in kernels:
            block_module = sv_ident(f"{module}_{kernel}")
            topology_json = out_dir / f"{block_module}_topology.json"
            topology_md = out_dir / f"{block_module}_topology.md"
            cmd = [
                sys.executable,
                "02_scripts/manifest.py",
                "--degree",
                str(args.degree),
                "--networks",
                "1",
                "--out-json",
                str(topology_json),
                "--out-md",
                str(topology_md),
            ]
            if f"{kernel}_W0" in keys:
                cmd.extend(["--artifact", str(artifact), "--kernel", kernel])
            else:
                widths = ",".join(str(width) for width in kernel_widths(kernel, hidden, meta))
                cmd.extend(["--widths", widths])
            run(cmd)
            role_is_fixed = kernel in fixed_roles
            role_learn_mode = "none" if role_is_fixed else args.learn_mode
            rtl_cmd = [
                sys.executable,
                "02_scripts/rtl_gen.py",
                "--topology-json",
                str(topology_json),
                "--module",
                block_module,
                "--out-dir",
                str(rtl_dir),
                "--rtl-style",
                args.rtl_style,
                "--learn-mode",
                role_learn_mode,
            ]
            if role_is_fixed:
                rtl_cmd.append("--frozen-params")
            run(
                rtl_cmd
            )

            tests = [(f"tb_{block_module}_equiv", False)]
            if not args.skip_learn and not role_is_fixed:
                tests.append((f"tb_{block_module}_learn_equiv", True))
            for tb_module, learn in tests:
                tb_sv = tb_dir / f"{tb_module}.sv"
                cmd = [
                    sys.executable,
                    "02_scripts/tb_gen.py",
                    "--topology-json",
                    str(topology_json),
                    "--module",
                    block_module,
                    "--out-sv",
                    str(tb_sv),
                    "--ticks",
                    str(args.ticks),
                ]
                if learn:
                    cmd.append("--learn")
                run(cmd)
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                    run(
                        [
                            "./02_scripts/run_test.sh",
                            rel(tb_sv),
                            tb_module,
                            "-I" + rel(rtl_dir),
                            rel(rtl_dir / f"{block_module}.sv"),
                        ],
                        env=env,
                    )
            blocks.append((kernel, block_module, load_json(topology_json)))
            write_role_tile_plan(
                out_dir / f"{block_module}_tile_plan.json",
                blocks[-1][2],
                tile_width=args.tile_width,
            )
            if args.emit_tile_rtl:
                tile_rtl_dir = out_dir / "tile_rtl"
                for tile_module, tile_manifest in write_tile_manifests(
                    out_dir=out_dir,
                    role=kernel,
                    block_module=block_module,
                    manifest=blocks[-1][2],
                    tile_width=args.tile_width,
                ):
                    run(
                        [
                            sys.executable,
                            "02_scripts/rtl_gen.py",
                            "--topology-json",
                            str(tile_manifest),
                            "--module",
                            tile_module,
                            "--out-dir",
                            str(tile_rtl_dir),
                            "--rtl-style",
                            "sequential",
                            "--learn-mode",
                            "none" if kernel in fixed_roles else args.learn_mode,
                        ]
                    )
            if args.emit_tiled_role_rtl:
                tiled_module = sv_ident(f"{block_module}_tiled")
                tiled_manifest_path = out_dir / f"{tiled_module}_topology.json"
                tiled_manifest = tiled_role_manifest(blocks[-1][2], tile_width=args.tile_width)
                tiled_manifest_path.write_text(json.dumps(tiled_manifest, indent=2) + "\n", encoding="ascii")
                run(
                    [
                        sys.executable,
                        "02_scripts/rtl_gen.py",
                        "--topology-json",
                        str(tiled_manifest_path),
                        "--module",
                        tiled_module,
                        "--out-dir",
                        str(rtl_dir),
                        "--rtl-style",
                        args.rtl_style,
                        "--learn-mode",
                        "none" if role_is_fixed else args.learn_mode,
                    ]
                    + (["--frozen-params"] if role_is_fixed else [])
                )
                compare_tb = tb_dir / f"tb_{block_module}_vs_tiled_equiv.sv"
                compare_tb_module = f"tb_{block_module}_vs_tiled_equiv"
                write_role_compare_tb(
                    compare_tb,
                    ref_module=block_module,
                    dut_module=tiled_module,
                    tb_module=compare_tb_module,
                    manifest=blocks[-1][2],
                    ticks=args.ticks,
                )
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                    run(
                        [
                            "./02_scripts/run_test.sh",
                            rel(compare_tb),
                            compare_tb_module,
                            "-I" + rel(rtl_dir),
                            rel(rtl_dir / f"{block_module}.sv"),
                            rel(rtl_dir / f"{tiled_module}.sv"),
                        ],
                        env=env,
                    )
            if args.emit_tile_module_role_rtl:
                tile_module_role = sv_ident(f"{block_module}_tilemod")
                tile_module_role_sv = rtl_dir / f"{tile_module_role}.sv"
                write_tile_module_role_rtl(
                    tile_module_role_sv,
                    module=tile_module_role,
                    pkg_module=block_module,
                    manifest=blocks[-1][2],
                    tile_width=args.tile_width,
                )
                tilemod_blocks.append((kernel, tile_module_role, blocks[-1][2]))
                tilemod_sources.append(tile_module_role_sv)
                compare_tb = tb_dir / f"tb_{block_module}_vs_tilemod_equiv.sv"
                compare_tb_module = f"tb_{block_module}_vs_tilemod_equiv"
                write_role_compare_tb(
                    compare_tb,
                    ref_module=block_module,
                    dut_module=tile_module_role,
                    tb_module=compare_tb_module,
                    manifest=blocks[-1][2],
                    ticks=args.ticks,
                )
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                    run(
                        [
                            "./02_scripts/run_test.sh",
                            rel(compare_tb),
                            compare_tb_module,
                            "-I" + rel(rtl_dir),
                            rel(rtl_dir / f"{block_module}.sv"),
                            rel(tile_module_role_sv),
                        ],
                        env=env,
                    )
            if args.emit_scalar_pair_role_rtl:
                pair_module_role = sv_ident(f"{block_module}_pairmod")
                pair_module_role_sv = rtl_dir / f"{pair_module_role}.sv"
                write_scalar_pair_role_rtl(
                    pair_module_role_sv,
                    module=pair_module_role,
                    pkg_module=block_module,
                    manifest=blocks[-1][2],
                )
                pairmod_blocks.append((kernel, pair_module_role, blocks[-1][2]))
                pairmod_sources.append(pair_module_role_sv)
                compare_tb = tb_dir / f"tb_{block_module}_vs_pairmod_equiv.sv"
                compare_tb_module = f"tb_{block_module}_vs_pairmod_equiv"
                write_role_compare_tb(
                    compare_tb,
                    ref_module=block_module,
                    dut_module=pair_module_role,
                    tb_module=compare_tb_module,
                    manifest=blocks[-1][2],
                    ticks=args.ticks,
                )
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                    run(
                        [
                            "./02_scripts/run_test.sh",
                            rel(compare_tb),
                            compare_tb_module,
                            "-I" + rel(rtl_dir),
                            rel(rtl_dir / f"{block_module}.sv"),
                            rel(pair_module_role_sv),
                        ],
                        env=env,
                    )
            if args.emit_state_bank_role_rtl:
                statebank_module_role = sv_ident(f"{block_module}_statebank")
                statebank_module_role_sv = rtl_dir / f"{statebank_module_role}.sv"
                write_state_bank_role_rtl(
                    statebank_module_role_sv,
                    module=statebank_module_role,
                    pkg_module=block_module,
                    manifest=blocks[-1][2],
                )
                statebank_blocks.append((kernel, statebank_module_role, blocks[-1][2]))
                statebank_sources.append(statebank_module_role_sv)
                compare_tb = tb_dir / f"tb_{block_module}_vs_statebank_equiv.sv"
                compare_tb_module = f"tb_{block_module}_vs_statebank_equiv"
                write_role_compare_tb(
                    compare_tb,
                    ref_module=block_module,
                    dut_module=statebank_module_role,
                    tb_module=compare_tb_module,
                    manifest=blocks[-1][2],
                    ticks=args.ticks,
                )
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                    run(
                        [
                            "./02_scripts/run_test.sh",
                            rel(compare_tb),
                            compare_tb_module,
                            "-I" + rel(rtl_dir),
                            rel(rtl_dir / f"{block_module}.sv"),
                            rel(statebank_module_role_sv),
                        ],
                        env=env,
                    )
            if args.emit_sliced_state_bank_role_rtl:
                sliced_module_role = sv_ident(f"{block_module}_statebank_slice{args.tile_width}")
                sliced_module_role_sv = rtl_dir / f"{sliced_module_role}.sv"
                write_state_bank_role_rtl(
                    sliced_module_role_sv,
                    module=sliced_module_role,
                    pkg_module=block_module,
                    manifest=blocks[-1][2],
                    state_bank_slice_width=args.tile_width,
                )
                sliced_statebank_blocks.append((kernel, sliced_module_role, blocks[-1][2]))
                sliced_statebank_sources.append(sliced_module_role_sv)
                compare_tb = tb_dir / f"tb_{block_module}_vs_statebank_slice{args.tile_width}_equiv.sv"
                compare_tb_module = f"tb_{block_module}_vs_statebank_slice{args.tile_width}_equiv"
                write_role_compare_tb(
                    compare_tb,
                    ref_module=block_module,
                    dut_module=sliced_module_role,
                    tb_module=compare_tb_module,
                    manifest=blocks[-1][2],
                    ticks=args.ticks,
                )
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                    run(
                        [
                            "./02_scripts/run_test.sh",
                            rel(compare_tb),
                            compare_tb_module,
                            "-I" + rel(rtl_dir),
                            rel(rtl_dir / f"{block_module}.sv"),
                            rel(sliced_module_role_sv),
                        ],
                        env=env,
                    )
            if args.emit_physical_sliced_state_bank_role_rtl:
                physical_module_role = sv_ident(f"{block_module}_statebank_slice{args.tile_width}_phys")
                physical_module_role_sv = rtl_dir / f"{physical_module_role}.sv"
                write_state_bank_role_rtl(
                    physical_module_role_sv,
                    module=physical_module_role,
                    pkg_module=block_module,
                    manifest=blocks[-1][2],
                    state_bank_slice_width=args.tile_width,
                    state_bank_slice_flat_output=False,
                    final_readout_from_state_banks=True,
                    serial_final_readout=kernel in {"encoder", "decoder", "transition", "policy"},
                )
                physical_sliced_statebank_blocks.append((kernel, physical_module_role, blocks[-1][2]))
                physical_sliced_statebank_sources.append(physical_module_role_sv)

        engine_sv = rtl_dir / f"{module}.sv"
        write_engine_top(engine_sv, module=module, blocks=blocks)
        total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
        total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
        tb_sv = tb_dir / f"tb_{module}_engine_equiv.sv"
        tb_module = write_engine_equiv_tb(
            tb_sv,
            module=module,
            blocks=blocks,
            total_edges=total_edges,
            total_neurons=total_neurons,
            ticks=args.ticks,
        )
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
            rtl_sources = [rel(rtl_dir / f"{block_module}.sv") for _, block_module, _ in blocks]
            run(
                [
                    "./02_scripts/run_test.sh",
                    rel(tb_sv),
                    tb_module,
                    "-I" + rel(rtl_dir),
                    rel(engine_sv),
                    *rtl_sources,
                ],
                env=env,
            )

        if args.emit_tile_module_role_rtl:
            if len(tilemod_blocks) != len(blocks):
                raise SystemExit("tile-module engine compare requires tile-module RTL for every role")
            tilemod_engine_module = sv_ident(f"{module}_tilemod")
            tilemod_engine_sv = rtl_dir / f"{tilemod_engine_module}.sv"
            write_engine_top(tilemod_engine_sv, module=tilemod_engine_module, blocks=tilemod_blocks)
            compare_tb = tb_dir / f"tb_{module}_vs_tilemod_engine_equiv.sv"
            compare_tb_module = f"tb_{module}_vs_tilemod_engine_equiv"
            write_engine_compare_tb(
                compare_tb,
                ref_module=module,
                dut_module=tilemod_engine_module,
                tb_module=compare_tb_module,
                blocks=blocks,
                total_edges=total_edges,
                total_neurons=total_neurons,
                ticks=args.ticks,
            )
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                rtl_sources = [rtl_dir / f"{block_module}.sv" for _, block_module, _ in blocks]
                run(
                    [
                        "./02_scripts/run_test.sh",
                        rel(compare_tb),
                        compare_tb_module,
                        "-I" + rel(rtl_dir),
                        rel(engine_sv),
                        rel(tilemod_engine_sv),
                        *[rel(path) for path in rtl_sources],
                        *[rel(path) for path in tilemod_sources],
                    ],
                    env=env,
                )

        if args.emit_scalar_pair_role_rtl:
            if len(pairmod_blocks) != len(blocks):
                raise SystemExit("scalar-pair engine compare requires scalar-pair RTL for every role")
            pairmod_engine_module = sv_ident(f"{module}_pairmod")
            pairmod_engine_sv = rtl_dir / f"{pairmod_engine_module}.sv"
            write_engine_top(pairmod_engine_sv, module=pairmod_engine_module, blocks=pairmod_blocks)
            compare_tb = tb_dir / f"tb_{module}_vs_pairmod_engine_equiv.sv"
            compare_tb_module = f"tb_{module}_vs_pairmod_engine_equiv"
            write_engine_compare_tb(
                compare_tb,
                ref_module=module,
                dut_module=pairmod_engine_module,
                tb_module=compare_tb_module,
                blocks=blocks,
                total_edges=total_edges,
                total_neurons=total_neurons,
                ticks=args.ticks,
            )
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                rtl_sources = [rtl_dir / f"{block_module}.sv" for _, block_module, _ in blocks]
                run(
                    [
                        "./02_scripts/run_test.sh",
                        rel(compare_tb),
                        compare_tb_module,
                        "-I" + rel(rtl_dir),
                        rel(engine_sv),
                        rel(pairmod_engine_sv),
                        *[rel(path) for path in rtl_sources],
                        *[rel(path) for path in pairmod_sources],
                    ],
                    env=env,
                )

        if args.emit_state_bank_role_rtl:
            if len(statebank_blocks) != len(blocks):
                raise SystemExit("state-bank engine compare requires state-bank RTL for every role")
            statebank_engine_module = sv_ident(f"{module}_statebank")
            statebank_engine_sv = rtl_dir / f"{statebank_engine_module}.sv"
            write_engine_top(statebank_engine_sv, module=statebank_engine_module, blocks=statebank_blocks)
            compare_tb = tb_dir / f"tb_{module}_vs_statebank_engine_equiv.sv"
            compare_tb_module = f"tb_{module}_vs_statebank_engine_equiv"
            write_engine_compare_tb(
                compare_tb,
                ref_module=module,
                dut_module=statebank_engine_module,
                tb_module=compare_tb_module,
                blocks=blocks,
                total_edges=total_edges,
                total_neurons=total_neurons,
                ticks=args.ticks,
            )
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                rtl_sources = [rtl_dir / f"{block_module}.sv" for _, block_module, _ in blocks]
                run(
                    [
                        "./02_scripts/run_test.sh",
                        rel(compare_tb),
                        compare_tb_module,
                        "-I" + rel(rtl_dir),
                        rel(engine_sv),
                        rel(statebank_engine_sv),
                        *[rel(path) for path in rtl_sources],
                        *[rel(path) for path in statebank_sources],
                    ],
                    env=env,
                )

        if args.emit_sliced_state_bank_role_rtl:
            if len(sliced_statebank_blocks) != len(blocks):
                raise SystemExit("sliced state-bank engine compare requires sliced state-bank RTL for every role")
            sliced_statebank_engine_module = sv_ident(f"{module}_statebank_slice{args.tile_width}")
            sliced_statebank_engine_sv = rtl_dir / f"{sliced_statebank_engine_module}.sv"
            write_engine_top(sliced_statebank_engine_sv, module=sliced_statebank_engine_module, blocks=sliced_statebank_blocks)
            compare_tb = tb_dir / f"tb_{module}_vs_statebank_slice{args.tile_width}_engine_equiv.sv"
            compare_tb_module = f"tb_{module}_vs_statebank_slice{args.tile_width}_engine_equiv"
            write_engine_compare_tb(
                compare_tb,
                ref_module=module,
                dut_module=sliced_statebank_engine_module,
                tb_module=compare_tb_module,
                blocks=blocks,
                total_edges=total_edges,
                total_neurons=total_neurons,
                ticks=args.ticks,
            )
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                rtl_sources = [rtl_dir / f"{block_module}.sv" for _, block_module, _ in blocks]
                run(
                    [
                        "./02_scripts/run_test.sh",
                        rel(compare_tb),
                        compare_tb_module,
                        "-I" + rel(rtl_dir),
                        rel(engine_sv),
                        rel(sliced_statebank_engine_sv),
                        *[rel(path) for path in rtl_sources],
                        *[rel(path) for path in sliced_statebank_sources],
                    ],
                    env=env,
                )

        openlane_work_dir = args.openlane_work_dir or Path("/tmp") / f"ol_{module}_flow"
        openlane_run_tag = args.openlane_run_tag or f"{module}_route"

        if args.compose_k8_macros or args.export_k8_lefs or args.prepare_macro_roles or args.run_macro_roles:
            if not args.emit_tile_module_role_rtl:
                raise SystemExit("K8 macro composition requires --emit-tile-module-role-rtl")
            if args.macro_tile_work_dirs is None:
                raise SystemExit("K8 macro composition requires --macro-tile-work-dirs")
            tile_roots = [
                Path(text).expanduser()
                for text in args.macro_tile_work_dirs.split(",")
                if text.strip()
            ]
            missing_roots = [str(path) for path in tile_roots if not (path / "tiles").exists()]
            if missing_roots:
                raise SystemExit("macro tile roots missing tiles/ dirs: " + ", ".join(missing_roots))
            macro_out_dir = args.macro_out_dir or (out_dir / "macro_composition")
            macro_out_dir = macro_out_dir if macro_out_dir.is_absolute() else ROOT / macro_out_dir
            macro_manifest = write_macro_composition_manifest(
                path=macro_out_dir / "k8_macro_composition.json",
                module=module,
                roles=kernels,
                tile_roots=tile_roots,
                tilemod_blocks=tilemod_blocks,
                tile_width=args.tile_width,
                tilemod_engine_sv=tilemod_engine_sv,
            )
            (macro_out_dir / "README.md").write_text(
                "\n".join(
                    [
                        "# K8 Macro Composition",
                        "",
                        "This directory records the next physical hierarchy:",
                        "",
                        "```text",
                        "hardened K8 tiles -> role wrappers -> five-role engine parent",
                        "```",
                        "",
                        f"Status: `{macro_manifest['status']}`",
                        "",
                        "The existing tile OpenLane runs provide GDS/DEF/gate netlists.",
                        "Parent role routing still needs per-tile macro LEF abstracts.",
                        "",
                    ]
                ),
                encoding="ascii",
            )
            print()
            print(f"K8 macro composition manifest: {macro_out_dir / 'k8_macro_composition.json'}")
            print(f"K8 macro composition status:   {macro_manifest['status']}")
            print(f"K8 expected/found/hardened:    {macro_manifest['expected_tiles']}/{macro_manifest['found_tiles']}/{macro_manifest['hardened_tiles']}")
            selected_macro_roles = set(
                kernels if args.macro_roles == "all" else [role.strip() for role in args.macro_roles.split(",") if role.strip()]
            )
            unknown_macro_roles = sorted(selected_macro_roles - set(kernels))
            if unknown_macro_roles:
                raise SystemExit(f"--macro-roles contains unknown roles: {', '.join(unknown_macro_roles)}")
            if args.export_k8_lefs or args.prepare_macro_roles or args.run_macro_roles:
                macro_manifest = export_macro_lefs(
                    macro_manifest=macro_manifest,
                    out_dir=macro_out_dir,
                    cpus=args.openlane_cpus,
                    memory=args.openlane_memory,
                    selected_roles=selected_macro_roles if args.macro_roles != "all" else None,
                )
                (macro_out_dir / "k8_macro_composition.json").write_text(
                    json.dumps(macro_manifest, indent=2) + "\n",
                    encoding="ascii",
                )
                print(f"K8 LEF export status:          {macro_manifest['status']}")
                print(f"K8 LEF export roles:           {macro_manifest['last_lef_export']['selected_roles']}")
                print(f"K8 missing LEFs:               {len(macro_manifest['last_lef_export']['missing_lefs'])}")
            if args.prepare_macro_roles or args.run_macro_roles:
                tilemod_lookup = {role: (block_module, manifest) for role, block_module, manifest in tilemod_blocks}
                macro_role_dirs: dict[str, str] = {}
                for role in kernels:
                    if role not in selected_macro_roles:
                        continue
                    role_module, role_manifest = tilemod_lookup[role]
                    role_dir = macro_out_dir / "roles" / role_module
                    prepare_role_macro_openlane(
                        work_dir=role_dir,
                        role=role,
                        role_module=role_module,
                        role_sv=rtl_dir / f"{role_module}.sv",
                        role_manifest=role_manifest,
                        macro_manifest=macro_manifest,
                        rtl_dir=rtl_dir,
                        clock_period=100.0,
                        rtl_style=args.rtl_style,
                        heuristic_diodes=args.openlane_heuristic_diodes,
                        diode_on_ports=args.openlane_diode_on_ports,
                        grt_ant_iters=args.openlane_grt_ant_iters,
                        grt_ant_margin=args.openlane_grt_ant_margin,
                        core_util=args.openlane_core_util,
                        placement_density=args.openlane_density,
                        extra_config=(
                            {"SYNTH_NO_FLAT": True}
                            if args.openlane_target == "statebank" and not args.openlane_flatten_statebank
                            else None
                        ),
                    )
                    macro_role_dirs[role] = str(role_dir)
                    if args.run_macro_roles:
                        run_openlane_docker(
                            work_dir=role_dir,
                            run_tag=f"{openlane_run_tag}_{role}_k8_macro",
                            cpus=args.openlane_cpus,
                            memory=args.openlane_memory,
                            timeout_min=args.openlane_timeout_min,
                        )
                macro_manifest["macro_role_dirs"] = macro_role_dirs
                (macro_out_dir / "k8_macro_composition.json").write_text(
                    json.dumps(macro_manifest, indent=2) + "\n",
                    encoding="ascii",
                )
                print(f"K8 macro role dirs:            {macro_role_dirs}")

        if (
            args.openlane_hierarchy in {"statebank_slice_macro_roles", "hybrid_macros"}
            and (args.prepare_openlane or args.run_openlane)
            and not args.reuse_role_macros
        ):
            if not args.emit_physical_sliced_state_bank_role_rtl:
                raise SystemExit(f"{args.openlane_hierarchy} requires --emit-physical-sliced-state-bank-role-rtl")
            if args.openlane_hierarchy == "hybrid_macros" and not args.emit_scalar_pair_role_rtl:
                raise SystemExit("hybrid_macros requires --emit-scalar-pair-role-rtl")
            if args.statebank_slice_macro_lef is None or args.statebank_slice_macro_gds is None:
                raise SystemExit(f"{args.openlane_hierarchy} requires --statebank-slice-macro-lef and --statebank-slice-macro-gds")
            slice_macro_lef = args.statebank_slice_macro_lef
            slice_macro_gds = args.statebank_slice_macro_gds
            if not slice_macro_lef.is_absolute():
                slice_macro_lef = ROOT / slice_macro_lef
            if not slice_macro_gds.is_absolute():
                slice_macro_gds = ROOT / slice_macro_gds
            if not slice_macro_lef.exists():
                raise SystemExit(f"missing reusable slice LEF: {slice_macro_lef}")
            if not slice_macro_gds.exists():
                raise SystemExit(f"missing reusable slice GDS: {slice_macro_gds}")
            selected_roles = set(
                kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()]
            )
            unknown_roles = sorted(selected_roles - set(kernels))
            if unknown_roles:
                raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
            slice_macro_module = slice_macro_lef.stem
            sliced_lookup = {role: (block_module, manifest) for role, block_module, manifest in physical_sliced_statebank_blocks}
            role_dirs = {}
            if args.openlane_hierarchy == "statebank_slice_macro_roles":
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    role_module, role_manifest = sliced_lookup[role]
                    role_dir = openlane_work_dir / "statebank_slice_macro_roles" / role_module
                    prepare_statebank_slice_macro_role_openlane(
                        work_dir=role_dir,
                        role=role,
                        role_module=role_module,
                        role_sv=rtl_dir / f"{role_module}.sv",
                        role_manifest=role_manifest,
                        rtl_dir=rtl_dir,
                        slice_macro_module=slice_macro_module,
                        slice_macro_lef=slice_macro_lef,
                        slice_macro_gds=slice_macro_gds,
                        slice_width=args.tile_width,
                        clock_period=100.0,
                        rtl_style=args.rtl_style,
                        heuristic_diodes=args.openlane_heuristic_diodes,
                        diode_on_ports=args.openlane_diode_on_ports,
                        grt_ant_iters=args.openlane_grt_ant_iters,
                        grt_ant_margin=args.openlane_grt_ant_margin,
                        core_util=args.openlane_core_util,
                        placement_density=args.openlane_density,
                    )
                    role_dirs[role] = str(role_dir)
                    print(f"Statebank slice macro role dir: {role_dir}")
                    if args.run_openlane:
                        run_openlane_docker(
                            work_dir=role_dir,
                            run_tag=f"{openlane_run_tag}_{role}_statebank_slice_macro_role",
                            cpus=args.openlane_cpus,
                            memory=args.openlane_memory,
                            timeout_min=args.openlane_timeout_min,
                        )
                manifest_name = "statebank_slice_macro_roles.json"
                manifest_kind = "statebank_slice_macro_roles"
            else:
                pair_dirs: dict[str, str] = {}
                block_lookup = {role: (block_module, manifest) for role, block_module, manifest in blocks}
                pairmod_lookup = {role: (block_module, manifest) for role, block_module, manifest in pairmod_blocks}
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    block_module, _ = block_lookup[role]
                    pair_role_module, manifest = pairmod_lookup[role]
                    pair_list = manifest["layer_pairs"]
                    assert isinstance(pair_list, list)
                    selected_pairs = pair_list if args.openlane_tiles == "all" else pair_list[:1]
                    for pair in selected_pairs:
                        assert isinstance(pair, dict)
                        pair_idx = int(pair["from_layer"])
                        pair_module = sv_ident(f"{pair_role_module}_p{pair_idx}")
                        pair_key = f"{role}_p{pair_idx}"
                        pair_dir = openlane_work_dir / "pairs" / pair_module
                        pair_manifest = {
                            "logical_neurons_total": int(pair["lower_width"]) + int(pair["upper_width"]),
                            "active_edges_per_network": int(pair["active_edges"]),
                            "networks": int(manifest["networks"]),
                        }
                        prepare_block_openlane(
                            work_dir=pair_dir,
                            module=pair_module,
                            block_sv=rtl_dir / f"{pair_role_module}.sv",
                            support_sv=[rtl_dir / f"{block_module}_pkg.sv"],
                            pin_order_kind="scalar_pair",
                            manifest=pair_manifest,
                            clock_period=100.0,
                            rtl_style=args.rtl_style,
                            heuristic_diodes=args.openlane_heuristic_diodes,
                            diode_on_ports=args.openlane_diode_on_ports,
                            grt_ant_iters=args.openlane_grt_ant_iters,
                            grt_ant_margin=args.openlane_grt_ant_margin,
                            core_util=args.openlane_core_util,
                            placement_density=args.openlane_density,
                            role_local_parent=args.role_local_parent,
                        )
                        pair_dirs[pair_key] = str(pair_dir)
                        if args.run_openlane:
                            completed_gds = (
                                pair_dir
                                / "runs"
                                / f"{openlane_run_tag}_{pair_key}"
                                / "results"
                                / "signoff"
                                / f"{pair_module}.klayout.gds"
                            )
                            if completed_gds.exists():
                                print(f"Skipping completed OpenLane pair: {pair_key}")
                            else:
                                run_openlane_docker(
                                    work_dir=pair_dir,
                                    run_tag=f"{openlane_run_tag}_{pair_key}",
                                    cpus=args.openlane_cpus,
                                    memory=args.openlane_memory,
                                    timeout_min=args.openlane_timeout_min,
                                )
                pair_artifacts = export_pair_macro_lefs(
                    pair_dirs=pair_dirs,
                    out_dir=openlane_work_dir,
                    openlane_run_tag=openlane_run_tag,
                    cpus=args.openlane_cpus,
                    memory=args.openlane_memory,
                )
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    role_module, role_manifest = sliced_lookup[role]
                    role_pair_artifacts = {key: value for key, value in pair_artifacts.items() if key.startswith(f"{role}_")}
                    role_dir = openlane_work_dir / "hybrid_macro_roles" / role_module
                    prepare_hybrid_macro_role_openlane(
                        work_dir=role_dir,
                        role=role,
                        role_module=role_module,
                        role_sv=rtl_dir / f"{role_module}.sv",
                        role_manifest=role_manifest,
                        rtl_dir=rtl_dir,
                        slice_macro_module=slice_macro_module,
                        slice_macro_lef=slice_macro_lef,
                        slice_macro_gds=slice_macro_gds,
                        slice_width=args.tile_width,
                        pair_artifacts=role_pair_artifacts,
                        clock_period=100.0,
                        rtl_style=args.rtl_style,
                        heuristic_diodes=args.openlane_heuristic_diodes,
                        diode_on_ports=args.openlane_diode_on_ports,
                        grt_ant_iters=args.openlane_grt_ant_iters,
                        grt_ant_margin=args.openlane_grt_ant_margin,
                        core_util=args.openlane_core_util,
                        placement_density=args.openlane_density,
                    )
                    role_dirs[role] = str(role_dir)
                    print(f"Hybrid macro role dir:          {role_dir}")
                    if args.run_openlane:
                        run_openlane_docker(
                            work_dir=role_dir,
                            run_tag=f"{openlane_run_tag}_{role}_hybrid_macro_role",
                            cpus=args.openlane_cpus,
                            memory=args.openlane_memory,
                            timeout_min=args.openlane_timeout_min,
                        )
                manifest_name = "hybrid_macro_roles.json"
                manifest_kind = "hybrid_macro_roles"
            openlane_work_dir.mkdir(parents=True, exist_ok=True)
            (openlane_work_dir / manifest_name).write_text(
                json.dumps(
                    {
                        "design_name": module,
                        "kind": manifest_kind,
                        "slice_macro_module": slice_macro_module,
                        "slice_macro_lef": str(slice_macro_lef),
                        "slice_macro_gds": str(slice_macro_gds),
                        "slice_width": args.tile_width,
                        "role_dirs": role_dirs,
                        "status": "prepared",
                    },
                    indent=2,
                )
                + "\n",
                encoding="ascii",
            )

        role_dirs: dict[str, str] = {}
        if args.prepare_openlane or args.run_openlane:
            if args.openlane_target == "tilemod" and not args.emit_tile_module_role_rtl:
                raise SystemExit("--openlane-target tilemod requires --emit-tile-module-role-rtl")
            if args.openlane_target == "pairmod" and not args.emit_scalar_pair_role_rtl:
                raise SystemExit("--openlane-target pairmod requires --emit-scalar-pair-role-rtl")
            if args.openlane_target == "statebank" and not args.emit_state_bank_role_rtl:
                raise SystemExit("--openlane-target statebank requires --emit-state-bank-role-rtl")
            if args.openlane_hierarchy == "flat":
                target_module = module
                target_engine_sv = engine_sv
                target_block_modules = [block_module for _, block_module, _ in blocks]
                if args.openlane_target == "tilemod":
                    target_module = tilemod_engine_module
                    target_engine_sv = tilemod_engine_sv
                    target_block_modules = [block_module for _, block_module, _ in tilemod_blocks]
                if args.openlane_target == "pairmod":
                    target_module = pairmod_engine_module
                    target_engine_sv = pairmod_engine_sv
                    target_block_modules = [block_module for _, block_module, _ in pairmod_blocks]
                if args.openlane_target == "statebank":
                    target_module = statebank_engine_module
                    target_engine_sv = statebank_engine_sv
                    target_block_modules = [block_module for _, block_module, _ in statebank_blocks]
                prepare_engine_openlane(
                    work_dir=openlane_work_dir,
                    module=target_module,
                    rtl_dir=rtl_dir,
                    engine_sv=target_engine_sv,
                    block_modules=target_block_modules,
                    total_neurons=total_neurons,
                    total_edges=total_edges,
                    clock_period=100.0,
                    rtl_style=args.rtl_style,
                    heuristic_diodes=args.openlane_heuristic_diodes,
                    diode_on_ports=args.openlane_diode_on_ports,
                    grt_ant_iters=args.openlane_grt_ant_iters,
                    grt_ant_margin=args.openlane_grt_ant_margin,
                    die_area_override=args.openlane_die_area,
                    core_area_override=args.openlane_core_area,
                    core_util=args.openlane_core_util,
                    placement_density=args.openlane_density,
                )
            elif args.openlane_hierarchy == "roles":
                tile_plans: dict[str, str] = {}
                selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
                unknown_roles = sorted(selected_roles - set(kernels))
                if unknown_roles:
                    raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
                block_lookup = {role: (block_module, manifest) for role, block_module, manifest in blocks}
                tilemod_lookup = {role: (block_module, manifest) for role, block_module, manifest in tilemod_blocks}
                pairmod_lookup = {role: (block_module, manifest) for role, block_module, manifest in pairmod_blocks}
                statebank_lookup = {role: (block_module, manifest) for role, block_module, manifest in statebank_blocks}
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    block_module, manifest = block_lookup[role]
                    block_sv = rtl_dir / f"{block_module}.sv"
                    support_sv: list[Path] | None = None
                    prep_module = block_module
                    if args.openlane_target == "tilemod":
                        prep_module, manifest = tilemod_lookup[role]
                        block_sv = rtl_dir / f"{prep_module}.sv"
                        support_sv = [rtl_dir / f"{block_module}_pkg.sv"]
                    if args.openlane_target == "pairmod":
                        prep_module, manifest = pairmod_lookup[role]
                        block_sv = rtl_dir / f"{prep_module}.sv"
                        support_sv = [rtl_dir / f"{block_module}_pkg.sv"]
                    if args.openlane_target == "statebank":
                        prep_module, manifest = statebank_lookup[role]
                        block_sv = rtl_dir / f"{prep_module}.sv"
                        support_sv = [rtl_dir / f"{block_module}_pkg.sv"]
                    role_dir = openlane_work_dir / "roles" / prep_module
                    prepare_block_openlane(
                        work_dir=role_dir,
                        module=prep_module,
                        block_sv=block_sv,
                        support_sv=support_sv,
                        role_name=role,
                        manifest=manifest,
                        clock_period=100.0,
                        rtl_style=args.rtl_style,
                        heuristic_diodes=args.openlane_heuristic_diodes,
                        diode_on_ports=args.openlane_diode_on_ports,
                        grt_ant_iters=args.openlane_grt_ant_iters,
                        grt_ant_margin=args.openlane_grt_ant_margin,
                        core_util=args.openlane_core_util,
                        placement_density=args.openlane_density,
                        extra_config=(
                            {"SYNTH_NO_FLAT": True}
                            if args.openlane_target == "statebank" and not args.openlane_flatten_statebank
                            else None
                        ),
                    )
                    role_dirs[role] = str(role_dir)
                    tile_plans[role] = str(out_dir / f"{block_module}_tile_plan.json")
                openlane_work_dir.mkdir(parents=True, exist_ok=True)
                (openlane_work_dir / "hierarchy_manifest.json").write_text(
                    json.dumps(
                        {
                            "design_name": module,
                            "kind": "hierarchical_role_macro_plan",
                            "front_end": "artifact -> role RTL -> role/full-wrapper Verilator",
                            "physical_strategy": "harden each role first, then route the five-role parent wrapper",
                            "tile_width": args.tile_width,
                            "tile_plans": tile_plans,
                            "role_dirs": role_dirs,
                            "parent_wrapper": str(engine_sv),
                            "status": "role_openlane_dirs_prepared",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="ascii",
                )
            elif args.openlane_hierarchy == "statebanks":
                statebank_dirs: dict[str, str] = {}
                selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
                unknown_roles = sorted(selected_roles - set(kernels))
                if unknown_roles:
                    raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
                statebank_lookup = {role: (block_module, manifest) for role, block_module, manifest in statebank_blocks}
                original_lookup = {role: block_module for role, block_module, _ in blocks}
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    statebank_module, manifest = statebank_lookup[role]
                    original_module = original_lookup[role]
                    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
                    selected_layers = range(len(widths)) if args.openlane_tiles == "all" else range(1)
                    for layer_idx in selected_layers:
                        layer_module = sv_ident(f"{statebank_module}_state_bank_l{layer_idx}")
                        layer_key = f"{role}_l{layer_idx}"
                        layer_dir = openlane_work_dir / "statebanks" / layer_module
                        layer_manifest = {
                            "logical_neurons_total": widths[layer_idx],
                            "active_edges_per_network": 0,
                            "networks": int(manifest["networks"]),
                        }
                        prepare_block_openlane(
                            work_dir=layer_dir,
                            module=layer_module,
                            block_sv=rtl_dir / f"{statebank_module}.sv",
                            support_sv=[rtl_dir / f"{original_module}_pkg.sv"],
                            pin_order_kind="state_bank",
                            manifest=layer_manifest,
                            clock_period=100.0,
                            rtl_style=args.rtl_style,
                            heuristic_diodes=args.openlane_heuristic_diodes,
                            diode_on_ports=args.openlane_diode_on_ports,
                            grt_ant_iters=args.openlane_grt_ant_iters,
                            grt_ant_margin=args.openlane_grt_ant_margin,
                            core_util=args.openlane_core_util,
                            placement_density=args.openlane_density,
                            role_local_parent=args.role_local_parent,
                        )
                        statebank_dirs[layer_key] = str(layer_dir)
                openlane_work_dir.mkdir(parents=True, exist_ok=True)
                (openlane_work_dir / "hierarchy_manifest.json").write_text(
                    json.dumps(
                        {
                            "design_name": module,
                            "kind": "hierarchical_state_bank_macro_plan",
                            "front_end": "artifact -> statebank role RTL -> per-layer state-bank macro OpenLane",
                            "physical_strategy": "harden one state bank/layer at a time before role composition",
                            "statebank_dirs": statebank_dirs,
                            "status": "statebank_openlane_dirs_prepared",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="ascii",
                )
            elif args.openlane_hierarchy == "statebank_slices":
                statebank_slice_dirs: dict[str, str] = {}
                selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
                unknown_roles = sorted(selected_roles - set(kernels))
                if unknown_roles:
                    raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
                statebank_lookup = {role: (block_module, manifest) for role, block_module, manifest in statebank_blocks}
                original_lookup = {role: block_module for role, block_module, _ in blocks}
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    statebank_module, manifest = statebank_lookup[role]
                    original_module = original_lookup[role]
                    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
                    max_width = max(widths)
                    idx_addr_w = clog2_width(max_width)
                    net_addr_w = clog2_width(int(manifest["networks"]))
                    if args.openlane_tiles == "first":
                        slice_specs = [(0, 0, min(args.tile_width, widths[0]))]
                    else:
                        slice_specs = []
                        for layer_idx, width in enumerate(widths):
                            for slice_start in range(0, width, args.tile_width):
                                slice_specs.append((layer_idx, slice_start, min(args.tile_width, width - slice_start)))
                    for layer_idx, slice_start, slice_width in slice_specs:
                        slice_module = sv_ident(
                            f"{statebank_module}_state_bank_l{layer_idx}_s{slice_start}_{slice_width}"
                        )
                        slice_key = f"{role}_l{layer_idx}_s{slice_start}"
                        slice_dir = openlane_work_dir / "statebank_slices" / slice_module
                        slice_src_dir = slice_dir / "generated_src"
                        slice_src_dir.mkdir(parents=True, exist_ok=True)
                        slice_sv = slice_src_dir / f"{slice_module}.sv"
                        write_state_bank_slice_openlane_source(
                            slice_sv,
                            module=slice_module,
                            pkg_module=original_module,
                            layer_idx=layer_idx,
                            layer_width=widths[layer_idx],
                            slice_start=slice_start,
                            slice_width=slice_width,
                            idx_addr_w=idx_addr_w,
                            net_addr_w=net_addr_w,
                        )
                        slice_manifest = {
                            "logical_neurons_total": slice_width,
                            "active_edges_per_network": 0,
                            "networks": int(manifest["networks"]),
                        }
                        prepare_block_openlane(
                            work_dir=slice_dir,
                            module=slice_module,
                            block_sv=slice_sv,
                            support_sv=[rtl_dir / f"{original_module}_pkg.sv"],
                            pin_order_kind="state_bank",
                            manifest=slice_manifest,
                            clock_period=100.0,
                            rtl_style=args.rtl_style,
                            heuristic_diodes=args.openlane_heuristic_diodes,
                            diode_on_ports=args.openlane_diode_on_ports,
                            grt_ant_iters=args.openlane_grt_ant_iters,
                            grt_ant_margin=args.openlane_grt_ant_margin,
                            core_util=args.openlane_core_util,
                            placement_density=args.openlane_density,
                            role_local_parent=args.role_local_parent,
                        )
                        statebank_slice_dirs[slice_key] = str(slice_dir)
                openlane_work_dir.mkdir(parents=True, exist_ok=True)
                (openlane_work_dir / "hierarchy_manifest.json").write_text(
                    json.dumps(
                        {
                            "design_name": module,
                            "kind": "hierarchical_state_bank_slice_macro_plan",
                            "front_end": "artifact -> statebank role RTL -> per-slice state-bank macro OpenLane",
                            "physical_strategy": "harden small state slices before rebuilding layer/role/engine macros",
                            "slice_width": args.tile_width,
                            "statebank_slice_dirs": statebank_slice_dirs,
                            "status": "statebank_slice_openlane_dirs_prepared",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="ascii",
                )
            elif args.openlane_hierarchy == "statebank_slice_generic":
                statebank_slice_generic_dirs: dict[str, str] = {}
                flat_suffix = "_flat" if args.statebank_slice_flat_output else ""
                slice_module = sv_ident(f"pc_state_bank_slice{args.tile_width}_q4_10{flat_suffix}")
                slice_dir = openlane_work_dir / "statebank_slices" / slice_module
                slice_src_dir = slice_dir / "generated_src"
                slice_src_dir.mkdir(parents=True, exist_ok=True)
                slice_sv = slice_src_dir / f"{slice_module}.sv"
                write_generic_state_bank_slice_openlane_source(
                    slice_sv,
                    module=slice_module,
                    slice_width=args.tile_width,
                    emit_flat_output=args.statebank_slice_flat_output,
                )
                prepare_block_openlane(
                    work_dir=slice_dir,
                    module=slice_module,
                    block_sv=slice_sv,
                    support_sv=[],
                    pin_order_kind="state_bank",
                    manifest={
                        "logical_neurons_total": args.tile_width,
                        "active_edges_per_network": 0,
                        "networks": 1,
                    },
                    clock_period=100.0,
                    rtl_style=args.rtl_style,
                    heuristic_diodes=args.openlane_heuristic_diodes,
                    diode_on_ports=args.openlane_diode_on_ports,
                    grt_ant_iters=args.openlane_grt_ant_iters,
                    grt_ant_margin=args.openlane_grt_ant_margin,
                    core_util=args.openlane_core_util,
                    placement_density=args.openlane_density,
                )
                statebank_slice_generic_dirs["generic"] = str(slice_dir)
                openlane_work_dir.mkdir(parents=True, exist_ok=True)
                (openlane_work_dir / "hierarchy_manifest.json").write_text(
                    json.dumps(
                        {
                            "design_name": module,
                            "kind": "generic_state_bank_slice_macro_plan",
                            "front_end": "reusable Q4.10 statebank slice macro",
                            "physical_strategy": "harden one slice macro and stamp it repeatedly in layer/role wrappers",
                            "slice_width": args.tile_width,
                            "statebank_slice_dirs": statebank_slice_generic_dirs,
                            "status": "generic_statebank_slice_openlane_dir_prepared",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="ascii",
                )
            elif args.openlane_hierarchy in {"statebank_slice_macro_roles", "hybrid_macros"}:
                pass
            elif args.openlane_hierarchy == "pairs":
                pair_dirs: dict[str, str] = {}
                selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
                unknown_roles = sorted(selected_roles - set(kernels))
                if unknown_roles:
                    raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
                block_lookup = {role: (block_module, manifest) for role, block_module, manifest in blocks}
                pairmod_lookup = {role: (block_module, manifest) for role, block_module, manifest in pairmod_blocks}
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    block_module, _ = block_lookup[role]
                    pair_role_module, manifest = pairmod_lookup[role]
                    pair_list = manifest["layer_pairs"]
                    assert isinstance(pair_list, list)
                    selected_pairs = pair_list if args.openlane_tiles == "all" else pair_list[:1]
                    for pair in selected_pairs:
                        assert isinstance(pair, dict)
                        pair_idx = int(pair["from_layer"])
                        pair_module = sv_ident(f"{pair_role_module}_p{pair_idx}")
                        pair_key = f"{role}_p{pair_idx}"
                        pair_dir = openlane_work_dir / "pairs" / pair_module
                        pair_manifest = {
                            "logical_neurons_total": int(pair["lower_width"]) + int(pair["upper_width"]),
                            "active_edges_per_network": int(pair["active_edges"]),
                            "networks": int(manifest["networks"]),
                        }
                        prepare_block_openlane(
                            work_dir=pair_dir,
                            module=pair_module,
                            block_sv=rtl_dir / f"{pair_role_module}.sv",
                            support_sv=[rtl_dir / f"{block_module}_pkg.sv"],
                            pin_order_kind="scalar_pair",
                            manifest=pair_manifest,
                            clock_period=100.0,
                            rtl_style=args.rtl_style,
                            heuristic_diodes=args.openlane_heuristic_diodes,
                            diode_on_ports=args.openlane_diode_on_ports,
                            grt_ant_iters=args.openlane_grt_ant_iters,
                            grt_ant_margin=args.openlane_grt_ant_margin,
                            core_util=args.openlane_core_util,
                            placement_density=args.openlane_density,
                            role_local_parent=args.role_local_parent,
                        )
                        pair_dirs[pair_key] = str(pair_dir)
                openlane_work_dir.mkdir(parents=True, exist_ok=True)
                (openlane_work_dir / "hierarchy_manifest.json").write_text(
                    json.dumps(
                        {
                            "design_name": module,
                            "kind": "hierarchical_scalar_pair_macro_plan",
                            "front_end": "artifact -> pairmod role RTL -> scalar pair macro OpenLane",
                            "physical_strategy": "harden one layer-pair compute macro at a time before role composition",
                            "pair_dirs": pair_dirs,
                            "status": "pair_openlane_dirs_prepared",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="ascii",
                )
            else:
                tile_dirs: dict[str, str] = {}
                selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
                unknown_roles = sorted(selected_roles - set(kernels))
                if unknown_roles:
                    raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
                tilemod_lookup = {role: (block_module, manifest) for role, block_module, manifest in tilemod_blocks}
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    block_module, manifest = tilemod_lookup[role]
                    plan = role_tile_plan(manifest, tile_width=args.tile_width)
                    selected_tiles: list[tuple[int, dict[str, object]]] = []
                    for pair in plan["layer_pairs"]:  # type: ignore[index]
                        assert isinstance(pair, dict)
                        pair_idx = int(pair["pair"])
                        for tile in pair["tiles"]:  # type: ignore[index]
                            assert isinstance(tile, dict)
                            selected_tiles.append((pair_idx, tile))
                            if args.openlane_tiles == "first":
                                break
                        if selected_tiles and args.openlane_tiles == "first":
                            break
                    for pair_idx, tile in selected_tiles:
                        lower_tile = int(tile["lower_tile"])
                        upper_tile = int(tile["upper_tile"])
                        tile_module = sv_ident(f"{block_module}_p{pair_idx}_lt{lower_tile}_ut{upper_tile}")
                        tile_key = f"{role}_p{pair_idx}_lt{lower_tile}_ut{upper_tile}"
                        tile_dir = openlane_work_dir / "tiles" / tile_module
                        prepare_block_openlane(
                            work_dir=tile_dir,
                            module=tile_module,
                            block_sv=rtl_dir / f"{block_module}.sv",
                            support_sv=[rtl_dir / f"{module}_{role}_pkg.sv"],
                            pin_order_kind="tile",
                            manifest=tile_openlane_manifest(tile),
                            clock_period=100.0,
                            rtl_style=args.rtl_style,
                            heuristic_diodes=args.openlane_heuristic_diodes,
                            diode_on_ports=args.openlane_diode_on_ports,
                            grt_ant_iters=args.openlane_grt_ant_iters,
                            grt_ant_margin=args.openlane_grt_ant_margin,
                            core_util=args.openlane_core_util,
                            placement_density=args.openlane_density,
                            role_local_parent=args.role_local_parent,
                        )
                        tile_dirs[tile_key] = str(tile_dir)
                openlane_work_dir.mkdir(parents=True, exist_ok=True)
                (openlane_work_dir / "hierarchy_manifest.json").write_text(
                    json.dumps(
                        {
                            "design_name": module,
                            "kind": "hierarchical_k8_tile_macro_plan",
                            "front_end": "artifact -> local role RTL -> K8 tile-module Verilator equivalence",
                            "physical_strategy": "harden repeated K8 edge-compute tiles before role/engine wrappers",
                            "tile_width": args.tile_width,
                            "tile_dirs": tile_dirs,
                            "status": "tile_openlane_dirs_prepared",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="ascii",
                )
            print(f"OpenLane work dir: {openlane_work_dir}")
        print()
        print("OpenLane command:")
        print(
            f"python3 02_scripts/main_flow.py --engine {args.engine} --run-openlane"
            + " --rtl-style "
            + args.rtl_style
            + " --openlane-hierarchy "
            + args.openlane_hierarchy
            + " --openlane-target "
            + args.openlane_target
            + " --openlane-roles "
            + args.openlane_roles
            + " --openlane-tiles "
            + args.openlane_tiles
            + " --artifact "
            + rel(artifact)
            + " --openlane-work-dir "
            + str(openlane_work_dir)
            + " --openlane-run-tag "
            + openlane_run_tag
            + " --openlane-timeout-min "
            + str(args.openlane_timeout_min)
            + (" --openlane-heuristic-diodes" if args.openlane_heuristic_diodes else "")
            + " --openlane-diode-on-ports "
            + args.openlane_diode_on_ports
            + " --openlane-grt-ant-iters "
            + str(args.openlane_grt_ant_iters)
            + " --openlane-grt-ant-margin "
            + str(args.openlane_grt_ant_margin)
            + ((" --openlane-die-area " + repr(args.openlane_die_area)) if args.openlane_die_area else "")
            + ((" --openlane-core-area " + repr(args.openlane_core_area)) if args.openlane_core_area else "")
            + " --openlane-core-util "
            + str(args.openlane_core_util)
            + " --physical-fixed-roles "
            + args.physical_fixed_roles
            + (" --emit-tile-module-role-rtl" if args.emit_tile_module_role_rtl else "")
            + (" --emit-scalar-pair-role-rtl" if args.emit_scalar_pair_role_rtl else "")
            + (" --emit-state-bank-role-rtl" if args.emit_state_bank_role_rtl else "")
            + ((" --openlane-density " + str(args.openlane_density)) if args.openlane_density is not None else "")
        )
        if args.run_openlane or (
            args.openlane_hierarchy in {"roles", "hybrid_macros"}
            and (args.compose_role_macros or args.export_role_lefs or args.prepare_role_parent or args.run_role_parent)
        ) or (args.openlane_hierarchy == "pairs" and (args.prepare_pair_role_parent or args.run_pair_role_parent)):
            if args.openlane_hierarchy == "flat":
                if not args.run_openlane:
                    return 0
                run_openlane_docker(
                    work_dir=openlane_work_dir,
                    run_tag=openlane_run_tag,
                    cpus=args.openlane_cpus,
                    memory=args.openlane_memory,
                    timeout_min=args.openlane_timeout_min,
                )
            elif args.openlane_hierarchy in {"roles", "hybrid_macros"}:
                for role, role_dir_text in role_dirs.items():
                    role_dir = Path(role_dir_text)
                    completed_gds = (
                        role_dir
                        / "runs"
                        / f"{openlane_run_tag}_{role}"
                        / "results"
                        / "signoff"
                        / f"{role_dir.name}.klayout.gds"
                    )
                    if completed_gds.exists():
                        print(f"Skipping completed OpenLane role: {role}")
                        continue
                    if not args.run_openlane:
                        continue
                    run_openlane_docker(
                        work_dir=role_dir,
                        run_tag=f"{openlane_run_tag}_{role}",
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
                        timeout_min=args.openlane_timeout_min,
                    )
                if args.compose_role_macros or args.export_role_lefs or args.prepare_role_parent or args.run_role_parent:
                    role_macro_root = args.role_macro_work_dir or openlane_work_dir
                    role_macro_root = role_macro_root if role_macro_root.is_absolute() else ROOT / role_macro_root
                    macro_out_dir = args.macro_out_dir or (out_dir / "role_macro_composition")
                    macro_out_dir = macro_out_dir if macro_out_dir.is_absolute() else ROOT / macro_out_dir
                    target_parent_module = module
                    target_parent_engine_sv = engine_sv
                    target_parent_blocks = blocks
                    if args.openlane_hierarchy == "hybrid_macros":
                        target_parent_blocks = physical_sliced_statebank_blocks
                    if args.openlane_target == "tilemod":
                        target_parent_module = tilemod_engine_module
                        target_parent_engine_sv = tilemod_engine_sv
                        target_parent_blocks = tilemod_blocks
                    if args.openlane_target == "pairmod":
                        target_parent_module = pairmod_engine_module
                        target_parent_engine_sv = pairmod_engine_sv
                        target_parent_blocks = pairmod_blocks
                    if args.openlane_target == "statebank":
                        target_parent_module = statebank_engine_module
                        target_parent_engine_sv = statebank_engine_sv
                        target_parent_blocks = statebank_blocks
                    role_macro_manifest = write_role_macro_manifest(
                        path=macro_out_dir / "role_macro_composition.json",
                        module=target_parent_module,
                        roles=kernels,
                        role_root=role_macro_root,
                        blocks=target_parent_blocks,
                        engine_sv=target_parent_engine_sv,
                    )
                    (macro_out_dir / "README.md").write_text(
                        "\n".join(
                            [
                                "# Role Macro Composition",
                                "",
                                "This directory records the fast physical hierarchy:",
                                "",
                                "```text",
                                "whole role GDS/LEF -> five-role inference engine parent",
                                "```",
                                "",
                                f"Status: `{role_macro_manifest['status']}`",
                                "",
                            ]
                        ),
                        encoding="ascii",
                    )
                    print(f"Role macro composition manifest: {macro_out_dir / 'role_macro_composition.json'}")
                    print(
                        "Role expected/found/hardened:    "
                        f"{role_macro_manifest['expected_roles']}/{role_macro_manifest['found_roles']}/{role_macro_manifest['hardened_roles']}"
                    )
                    if args.export_role_lefs or args.prepare_role_parent or args.run_role_parent:
                        role_macro_manifest = export_role_lefs(
                            role_manifest=role_macro_manifest,
                            out_dir=macro_out_dir,
                            cpus=args.openlane_cpus,
                            memory=args.openlane_memory,
                        )
                        (macro_out_dir / "role_macro_composition.json").write_text(
                            json.dumps(role_macro_manifest, indent=2) + "\n",
                            encoding="ascii",
                        )
                        print(f"Role LEF export status:          {role_macro_manifest['status']}")
                        print(f"Role missing LEFs:               {len(role_macro_manifest['last_lef_export']['missing_lefs'])}")
                    if args.prepare_role_parent or args.run_role_parent:
                        parent_dir = macro_out_dir / "engine_parent"
                        prepare_role_macro_parent_openlane(
                            work_dir=parent_dir,
                            module=target_parent_module,
                            rtl_dir=rtl_dir,
                            engine_sv=target_parent_engine_sv,
                            blocks=target_parent_blocks,
                            role_manifest=role_macro_manifest,
                            total_neurons=total_neurons,
                            total_edges=total_edges,
                            clock_period=100.0,
                            rtl_style=args.rtl_style,
                            heuristic_diodes=args.openlane_heuristic_diodes,
                            diode_on_ports=args.openlane_diode_on_ports,
                            grt_ant_iters=args.openlane_grt_ant_iters,
                            grt_ant_margin=args.openlane_grt_ant_margin,
                            core_util=args.openlane_core_util,
                            placement_density=args.openlane_density,
                            role_local_parent=args.role_local_parent,
                        )
                        print(f"Role macro engine parent dir:    {parent_dir}")
                        if args.run_role_parent:
                            parent_run_tag = f"{openlane_run_tag}_role_macro_parent"
                            parent_ok = run_openlane_docker(
                                work_dir=parent_dir,
                                run_tag=parent_run_tag,
                                cpus=args.openlane_cpus,
                                memory=args.openlane_memory,
                                timeout_min=args.openlane_timeout_min,
                                allow_failure=args.orfs_direct_droute_parent,
                            )
                            if args.orfs_direct_droute_parent:
                                if parent_ok:
                                    print("Parent OpenLane completed before ORFS direct-route fallback was needed.")
                                gds = run_orfs_direct_droute_parent(
                                    work_dir=parent_dir,
                                    run_tag=parent_run_tag,
                                    cpus=args.openlane_cpus,
                                    memory=args.openlane_memory,
                                    timeout_min=args.openlane_timeout_min,
                                )
                                print(f"ORFS direct-route parent GDS:     {gds}")
                else:
                    print("Hierarchical parent routing is staged after role macro hardening.")
            elif args.openlane_hierarchy == "statebanks":
                for statebank_key, statebank_dir_text in statebank_dirs.items():
                    statebank_dir = Path(statebank_dir_text)
                    statebank_module = statebank_dir.name
                    completed_gds = (
                        statebank_dir
                        / "runs"
                        / f"{openlane_run_tag}_{statebank_key}"
                        / "results"
                        / "signoff"
                        / f"{statebank_module}.klayout.gds"
                    )
                    if completed_gds.exists():
                        print(f"Skipping completed OpenLane statebank: {statebank_key}")
                        continue
                    run_openlane_docker(
                        work_dir=statebank_dir,
                        run_tag=f"{openlane_run_tag}_{statebank_key}",
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
                        timeout_min=args.openlane_timeout_min,
                    )
            elif args.openlane_hierarchy == "statebank_slices":
                for slice_key, slice_dir_text in statebank_slice_dirs.items():
                    slice_dir = Path(slice_dir_text)
                    slice_module = slice_dir.name
                    completed_gds = (
                        slice_dir
                        / "runs"
                        / f"{openlane_run_tag}_{slice_key}"
                        / "results"
                        / "signoff"
                        / f"{slice_module}.klayout.gds"
                    )
                    if completed_gds.exists():
                        print(f"Skipping completed OpenLane statebank slice: {slice_key}")
                        continue
                    run_openlane_docker(
                        work_dir=slice_dir,
                        run_tag=f"{openlane_run_tag}_{slice_key}",
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
                        timeout_min=args.openlane_timeout_min,
                    )
            elif args.openlane_hierarchy == "statebank_slice_generic":
                for slice_key, slice_dir_text in statebank_slice_generic_dirs.items():
                    slice_dir = Path(slice_dir_text)
                    slice_module = slice_dir.name
                    completed_gds = (
                        slice_dir
                        / "runs"
                        / f"{openlane_run_tag}_{slice_key}"
                        / "results"
                        / "signoff"
                        / f"{slice_module}.klayout.gds"
                    )
                    if completed_gds.exists():
                        print(f"Skipping completed OpenLane generic statebank slice: {slice_key}")
                        continue
                    run_openlane_docker(
                        work_dir=slice_dir,
                        run_tag=f"{openlane_run_tag}_{slice_key}",
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
                        timeout_min=args.openlane_timeout_min,
                    )
            elif args.openlane_hierarchy in {"statebank_slice_macro_roles", "hybrid_macros"}:
                pass
            elif args.openlane_hierarchy == "pairs":
                for pair_key, pair_dir_text in pair_dirs.items():
                    pair_dir = Path(pair_dir_text)
                    pair_module = pair_dir.name
                    completed_gds = (
                        pair_dir
                        / "runs"
                        / f"{openlane_run_tag}_{pair_key}"
                        / "results"
                        / "signoff"
                        / f"{pair_module}.klayout.gds"
                    )
                    if completed_gds.exists():
                        print(f"Skipping completed OpenLane pair: {pair_key}")
                        continue
                    run_openlane_docker(
                        work_dir=pair_dir,
                        run_tag=f"{openlane_run_tag}_{pair_key}",
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
                        timeout_min=args.openlane_timeout_min,
                    )
                if args.prepare_pair_role_parent or args.run_pair_role_parent:
                    selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
                    pair_artifacts = export_pair_macro_lefs(
                        pair_dirs=pair_dirs,
                        out_dir=openlane_work_dir,
                        openlane_run_tag=openlane_run_tag,
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
                    )
                    pairmod_lookup = {role: (block_module, manifest) for role, block_module, manifest in pairmod_blocks}
                    for role in kernels:
                        if role not in selected_roles:
                            continue
                        role_module, role_manifest = pairmod_lookup[role]
                        role_pair_artifacts = {
                            key: value for key, value in pair_artifacts.items() if key.startswith(f"{role}_")
                        }
                        role_dir = openlane_work_dir / "pair_roles" / role_module
                        prepare_pair_macro_role_openlane(
                            work_dir=role_dir,
                            role=role,
                            role_module=role_module,
                            role_sv=rtl_dir / f"{role_module}.sv",
                            role_manifest=role_manifest,
                            rtl_dir=rtl_dir,
                            pair_artifacts=role_pair_artifacts,
                            clock_period=100.0,
                            rtl_style=args.rtl_style,
                            heuristic_diodes=args.openlane_heuristic_diodes,
                            diode_on_ports=args.openlane_diode_on_ports,
                            grt_ant_iters=args.openlane_grt_ant_iters,
                            grt_ant_margin=args.openlane_grt_ant_margin,
                            core_util=args.openlane_core_util,
                            placement_density=args.openlane_density,
                        )
                        print(f"Scalar pair macro role dir:     {role_dir}")
                        if args.run_pair_role_parent:
                            run_openlane_docker(
                                work_dir=role_dir,
                                run_tag=f"{openlane_run_tag}_{role}_pair_macro_role",
                                cpus=args.openlane_cpus,
                                memory=args.openlane_memory,
                                timeout_min=args.openlane_timeout_min,
                            )
                else:
                    print("Role and parent routing are staged after scalar pair macro hardening.")
            else:
                for tile_key, tile_dir_text in tile_dirs.items():
                    tile_dir = Path(tile_dir_text)
                    tile_module = tile_dir.name
                    completed_gds = (
                        tile_dir
                        / "runs"
                        / f"{openlane_run_tag}_{tile_key}"
                        / "results"
                        / "signoff"
                        / f"{tile_module}.klayout.gds"
                    )
                    if completed_gds.exists():
                        print(f"Skipping completed OpenLane tile: {tile_key}")
                        continue
                    run_openlane_docker(
                        work_dir=tile_dir,
                        run_tag=f"{openlane_run_tag}_{tile_key}",
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
                        timeout_min=args.openlane_timeout_min,
                    )
                print("Role and parent routing are staged after K8 tile macro hardening.")

        print()
        print("Main local engine flow complete.")
        print(f"Engine RTL: {engine_sv}")
        print(f"Tests:      {tb_dir}")
        return 0

    topology_json = out_dir / f"{module}_topology.json"
    topology_md = out_dir / f"{module}_topology.md"
    rtl_sv = rtl_dir / f"{module}.sv"

    run(
        [
            sys.executable,
            "02_scripts/manifest.py",
            "--artifact",
            str(artifact),
            "--kernel",
            args.kernel,
            "--degree",
            str(args.degree),
            "--networks",
            str(args.networks),
            "--out-json",
            str(topology_json),
            "--out-md",
            str(topology_md),
        ]
    )
    run(
        [
            sys.executable,
            "02_scripts/rtl_gen.py",
            "--topology-json",
            str(topology_json),
            "--module",
            module,
            "--out-dir",
            str(rtl_dir),
            "--rtl-style",
            args.rtl_style,
            "--learn-mode",
            args.learn_mode,
        ]
    )

    tests = [(f"tb_{module}_equiv", False)]
    if not args.skip_learn:
        tests.append((f"tb_{module}_learn_equiv", True))

    for tb_module, learn in tests:
        tb_sv = tb_dir / f"{tb_module}.sv"
        cmd = [
            sys.executable,
            "02_scripts/tb_gen.py",
            "--topology-json",
            str(topology_json),
            "--module",
            module,
            "--out-sv",
            str(tb_sv),
            "--ticks",
            str(args.ticks),
        ]
        if learn:
            cmd.append("--learn")
        run(cmd)

        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
            run(
                [
                    "./02_scripts/run_test.sh",
                    rel(tb_sv),
                    tb_module,
                    "-I" + rel(rtl_dir),
                    rel(rtl_sv),
                ],
                env=env,
            )

    print()
    print("Main local flow complete.")
    print(f"Topology: {topology_json}")
    print(f"RTL:      {rtl_sv}")
    print(f"Tests:    {tb_dir}")
    if args.run_openlane:
        raise SystemExit("OpenLane/GDS is supported through --engine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
