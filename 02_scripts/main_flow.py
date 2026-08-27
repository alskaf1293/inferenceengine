#!/usr/bin/env python3
"""Run the main local-neighbor artifact-to-RTL verification flow."""

from __future__ import annotations

import argparse
import json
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
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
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

            tile_defs.extend(
                [
                    f"module {tile_module} (",
                    "    input  logic clk,",
                    f"    input  logic [{pair_addr_w - 1}:0] pair_idx_i,",
                    f"    input  logic [{edge_addr_w - 1}:0] edge_idx_i,",
                    f"    input  logic signed [{max(lower_count, 1) * 14 - 1}:0] lower_x_flat_q_i,",
                    f"    input  logic signed [{max(upper_count, 1) * 14 - 1}:0] upper_eps_flat_q_i,",
                    "    input  logic signed [13:0] learn_delta_q_i,",
                    "    output logic valid_o,",
                    f"    output logic [{idx_addr_w - 1}:0] lower_idx_o,",
                    f"    output logic [{idx_addr_w - 1}:0] upper_idx_o,",
                    "    output logic signed [13:0] pred_y_o,",
                    "    output logic signed [13:0] back_y_o,",
                    "    output logic signed [13:0] wup_y_o",
                    ");",
                    f"  import {pkg_module}_pkg::*;",
                    "  q_t lower_x_q;",
                    "  q_t upper_eps_q;",
                    "  q_t weight_q;",
                    "  always_comb begin",
                    "    valid_o = 1'b0;",
                    "    lower_idx_o = '0;",
                    "    upper_idx_o = '0;",
                    "    lower_x_q = Q_ZERO;",
                    "    upper_eps_q = Q_ZERO;",
                    "    weight_q = Q_ZERO;",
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
                        f"        lower_x_q = lower_x_flat_q_i[{local_lower * 14} +: 14];",
                        f"        upper_eps_q = upper_eps_flat_q_i[{local_upper * 14} +: 14];",
                        f"        weight_q = {sv_q(weight_q)};",
                        "      end",
                    ]
                )
            tile_defs.extend(
                [
                    "      default: begin end",
                    "    endcase",
                    f"    pred_y_o = q_mul(weight_q, q_phi(lower_x_q, ACT_KINDS[{pair_idx}]));",
                    "    back_y_o = q_mul(weight_q, upper_eps_q);",
                    f"    wup_y_o = q_mul(learn_delta_q_i, q_phi(lower_x_q, ACT_KINDS[{pair_idx}]));",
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
            wup_wire = sv_ident(f"{suffix}_wup_y")
            tile_insts.extend(
                [
                    f"  logic signed [{max(lower_count, 1) * 14 - 1}:0] {lower_wire};",
                    f"  logic signed [{max(upper_count, 1) * 14 - 1}:0] {upper_wire};",
                    f"  logic {valid_wire};",
                    f"  logic [{idx_addr_w - 1}:0] {lower_idx_wire};",
                    f"  logic [{idx_addr_w - 1}:0] {upper_idx_wire};",
                    f"  q_t {pred_wire};",
                    f"  q_t {back_wire};",
                    f"  q_t {wup_wire};",
                ]
            )
            for local_idx in range(max(lower_count, 1)):
                source_idx = lower_range[0] + local_idx
                rhs = f"x_tick_q[net_idx][{pair_idx}][{source_idx}]" if local_idx < lower_count else "Q_ZERO"
                tile_insts.append(f"  assign {lower_wire}[{local_idx * 14} +: 14] = {rhs};")
            for local_idx in range(max(upper_count, 1)):
                source_idx = upper_range[0] + local_idx
                rhs = f"eps_q[net_idx][{pair_idx + 1}][{source_idx}]" if local_idx < upper_count else "Q_ZERO"
                tile_insts.append(f"  assign {upper_wire}[{local_idx * 14} +: 14] = {rhs};")
            tile_insts.extend(
                [
                    f"  {tile_module} {inst} (",
                    "    .clk(clk),",
                    "    .pair_idx_i(pair_idx),",
                    "    .edge_idx_i(edge_idx),",
                    f"    .lower_x_flat_q_i({lower_wire}),",
                    f"    .upper_eps_flat_q_i({upper_wire}),",
                    "    .learn_delta_q_i(learn_delta_q),",
                    f"    .valid_o({valid_wire}),",
                    f"    .lower_idx_o({lower_idx_wire}),",
                    f"    .upper_idx_o({upper_idx_wire}),",
                    f"    .pred_y_o({pred_wire}),",
                    f"    .back_y_o({back_wire}),",
                    f"    .wup_y_o({wup_wire})",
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
                    f"      tile_wup_y = {wup_wire};",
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
        "    S_STATE_APPLY, S_BIAS, S_WUP_ALPHA, S_WUP_APPLY, S_DONE",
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
        "  q_t tile_wup_y;",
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
        "    tile_wup_y = Q_ZERO;",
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
        "",
    ]

    role_done_terms = []
    for role, block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        final_width = networks * max(widths) * 14
        all_width = networks * len(widths) * max(widths) * 14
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
        all_wire = f"{role}_all_x_flat_q"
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
                f"  logic signed [{all_width - 1}:0] {all_wire};",
                f"  logic [31:0] {role}_active_edges_per_network;",
                f"  logic [31:0] {role}_logical_neurons_total;",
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
                f"    .final_x_flat_q_o({final_wire}),",
                f"    .all_x_flat_q_o({all_wire}),",
                f"    .active_edges_per_network_o({role}_active_edges_per_network),",
                f"    .logical_neurons_total_o({role}_logical_neurons_total)",
                "  );",
                "",
            ]
        )
    encoder_top_slice = "encoder_final_x_flat_q[(load_idx_q*14) +: 14]"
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
            f"        encoder_load_value_q = {q_slice('observation_q_i')};",
            f"        transition_load_x = (load_idx_q < {int(transition['bottom'])});",
            "        transition_load_layer = '0;",
            f"        transition_load_value_q = {q_slice('transition_context_q_i')};",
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
            "            engine_st_q <= E_LOAD_LATENT;",
            "          end",
            "        end",
            "        E_LOAD_LATENT: begin",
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
    obs_q = [128 + 64 * idx for idx in range(obs_count)]
    transition_context_q = [64 + 32 * idx for idx in range(obs_count)]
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
                "@min_distance=2.0",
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
                "@min_distance=2.0",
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
        return "0 0 3000 2200", "100 100 2900 2100", 0.12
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
) -> None:
    if placement_density is not None:
        density = placement_density
    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [str(path) for path in verilog_files],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": clock_period,
        "FP_PIN_ORDER_CFG": str(pin_order),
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
        "RT_MAX_LAYER": "met5",
        "DRT_MAX_LAYER": "met5",
        "DRT_OPT_ITERS": 8,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_ADJUSTMENT": 0.30,
        "GRT_REPAIR_ANTENNAS": True,
        "GRT_ANT_ITERS": grt_ant_iters,
        "GRT_ANT_MARGIN": grt_ant_margin,
        "GRT_MAX_DIODE_INS_ITERS": 8,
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
                "@min_distance=2.0",
                "all_x_flat_q_o.*",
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
                "learn_delta_q_i.*",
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
                "wup_y_o.*",
                "",
            ]
        ),
        encoding="ascii",
    )


def prepare_block_openlane(
    *,
    work_dir: Path,
    module: str,
    block_sv: Path,
    support_sv: list[Path] | None = None,
    pin_order_kind: str = "block",
    manifest: dict[str, object],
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
    copied_sources = []
    if support_sv is not None:
        for src in support_sv:
            dst = src_dir / src.name
            shutil.copy2(src, dst)
            copied_sources.append(dst)
    copied = src_dir / block_sv.name
    shutil.copy2(block_sv, copied)
    copied_sources.append(copied)
    pkg = block_sv.with_name(block_sv.stem + "_pkg.sv")
    if pkg.exists():
        dst = src_dir / pkg.name
        shutil.copy2(pkg, dst)
        copied_sources.insert(0, dst)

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
    else:
        write_block_pin_order(pin_order)
    total_neurons = int(manifest["logical_neurons_total"])
    total_edges = int(manifest["active_edges_per_network"]) * int(manifest["networks"])
    die_area, core_area, density = block_floorplan(total_neurons, total_edges)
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


def run_openlane_docker(*, work_dir: Path, run_tag: str, cpus: int, memory: str) -> None:
    openlane_root = os.environ.get("OPENLANE_ROOT", "/home/gregoryv/Documents/mortalcomputer/OpenLane")
    pdk_root = os.environ.get("PDK_ROOT", "/home/gregoryv/.ciel")
    pdk = os.environ.get("PDK", "sky130A")
    image = os.environ.get(
        "OPENLANE_IMAGE",
        "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64",
    )
    run(
        [
            "docker",
            "run",
            "--rm",
            "--name",
            f"ol_{run_tag}_{os.getpid()}",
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
    )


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
    parser.add_argument("--openlane-hierarchy", choices=["flat", "roles", "tiles"], default="flat")
    parser.add_argument("--openlane-target", choices=["original", "tilemod"], default="original")
    parser.add_argument("--openlane-roles", default="all")
    parser.add_argument("--openlane-tiles", choices=["first", "all"], default="first")
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    parser.add_argument("--openlane-heuristic-diodes", action="store_true")
    parser.add_argument("--openlane-diode-on-ports", choices=["none", "in", "out", "both"], default="none")
    parser.add_argument("--openlane-grt-ant-iters", type=int, default=8)
    parser.add_argument("--openlane-grt-ant-margin", type=int, default=10)
    parser.add_argument("--openlane-die-area", default=None)
    parser.add_argument("--openlane-core-area", default=None)
    parser.add_argument("--openlane-core-util", type=int, default=6)
    parser.add_argument("--openlane-density", type=float, default=None)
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

        openlane_work_dir = args.openlane_work_dir or Path("/tmp") / f"ol_{module}_flow"
        openlane_run_tag = args.openlane_run_tag or f"{module}_route"
        if args.prepare_openlane or args.run_openlane:
            if args.openlane_target == "tilemod" and not args.emit_tile_module_role_rtl:
                raise SystemExit("--openlane-target tilemod requires --emit-tile-module-role-rtl")
            if args.openlane_hierarchy == "flat":
                target_module = module
                target_engine_sv = engine_sv
                target_block_modules = [block_module for _, block_module, _ in blocks]
                if args.openlane_target == "tilemod":
                    target_module = tilemod_engine_module
                    target_engine_sv = tilemod_engine_sv
                    target_block_modules = [block_module for _, block_module, _ in tilemod_blocks]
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
                role_dirs: dict[str, str] = {}
                tile_plans: dict[str, str] = {}
                selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
                unknown_roles = sorted(selected_roles - set(kernels))
                if unknown_roles:
                    raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
                block_lookup = {role: (block_module, manifest) for role, block_module, manifest in blocks}
                tilemod_lookup = {role: (block_module, manifest) for role, block_module, manifest in tilemod_blocks}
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
                    role_dir = openlane_work_dir / "roles" / block_module
                    prepare_block_openlane(
                        work_dir=role_dir,
                        module=prep_module,
                        block_sv=block_sv,
                        support_sv=support_sv,
                        manifest=manifest,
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
            + ((" --openlane-density " + str(args.openlane_density)) if args.openlane_density is not None else "")
        )
        if args.run_openlane:
            if args.openlane_hierarchy == "flat":
                run_openlane_docker(
                    work_dir=openlane_work_dir,
                    run_tag=openlane_run_tag,
                    cpus=args.openlane_cpus,
                    memory=args.openlane_memory,
                )
            elif args.openlane_hierarchy == "roles":
                for role, role_dir_text in role_dirs.items():
                    role_dir = Path(role_dir_text)
                    run_openlane_docker(
                        work_dir=role_dir,
                        run_tag=f"{openlane_run_tag}_{role}",
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
                    )
                print("Hierarchical parent routing is staged after role macro hardening.")
            else:
                for tile_key, tile_dir_text in tile_dirs.items():
                    tile_dir = Path(tile_dir_text)
                    run_openlane_docker(
                        work_dir=tile_dir,
                        run_tag=f"{openlane_run_tag}_{tile_key}",
                        cpus=args.openlane_cpus,
                        memory=args.openlane_memory,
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
