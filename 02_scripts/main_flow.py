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

from openlane_flow import (
    export_role_lefs,
    prepare_block_openlane,
    prepare_engine_openlane,
    prepare_role_macro_parent_openlane,
    run_openlane_docker,
    run_orfs_direct_droute_parent,
    write_role_macro_manifest,
)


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
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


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








































def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a local-neighbor manifest from a Python artifact, generate RTL, "
            "generate equivalence testbenches, and run Verilator."
        )
    )
    legacy_help = argparse.SUPPRESS
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--kernel", default="policy")
    parser.add_argument("--engine", choices=["cartpole", "artifact"], default=None)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--tile-width", type=int, default=8)
    parser.add_argument("--emit-state-bank-role-rtl", action="store_true", help="Emit the current role RTL used by the role-macro GDS flow.")
    parser.add_argument("--emit-sliced-state-bank-role-rtl", action="store_true", help=legacy_help)
    parser.add_argument("--emit-physical-sliced-state-bank-role-rtl", action="store_true", help=legacy_help)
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
        ],
        default="flat",
        metavar="{flat,roles,statebanks}",
        help="OpenLane mode for the current flow. Use roles + role parent for full inference-engine GDS.",
    )
    parser.add_argument("--openlane-target", choices=["original", "statebank"], default="original", help=legacy_help)
    parser.add_argument("--openlane-roles", default="all")
    parser.add_argument("--openlane-tiles", choices=["first", "all"], default="first", help=legacy_help)
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    parser.add_argument("--openlane-timeout-min", type=int, default=30)
    parser.add_argument("--openlane-heuristic-diodes", action="store_true", help=legacy_help)
    parser.add_argument("--openlane-diode-on-ports", choices=["none", "in", "out", "both"], default="none", help=legacy_help)
    parser.add_argument("--openlane-grt-ant-iters", type=int, default=8, help=legacy_help)
    parser.add_argument("--openlane-grt-ant-margin", type=int, default=10, help=legacy_help)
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
        help=legacy_help,
    )
    parser.add_argument(
        "--statebank-slice-macro-lef",
        type=Path,
        default=None,
        help=legacy_help,
    )
    parser.add_argument(
        "--statebank-slice-macro-gds",
        type=Path,
        default=None,
        help=legacy_help,
    )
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
    parser.add_argument("--prepare-pair-role-parent", action="store_true", help=legacy_help)
    parser.add_argument("--run-pair-role-parent", action="store_true", help=legacy_help)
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

        role_dirs: dict[str, str] = {}
        if args.prepare_openlane or args.run_openlane:
            if args.openlane_target == "statebank" and not args.emit_state_bank_role_rtl:
                raise SystemExit("--openlane-target statebank requires --emit-state-bank-role-rtl")
            if args.openlane_hierarchy == "flat":
                target_module = module
                target_engine_sv = engine_sv
                target_block_modules = [block_module for _, block_module, _ in blocks]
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
                selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
                unknown_roles = sorted(selected_roles - set(kernels))
                if unknown_roles:
                    raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
                block_lookup = {role: (block_module, manifest) for role, block_module, manifest in blocks}
                statebank_lookup = {role: (block_module, manifest) for role, block_module, manifest in statebank_blocks}
                for role in kernels:
                    if role not in selected_roles:
                        continue
                    block_module, manifest = block_lookup[role]
                    block_sv = rtl_dir / f"{block_module}.sv"
                    support_sv: list[Path] | None = None
                    prep_module = block_module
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
                openlane_work_dir.mkdir(parents=True, exist_ok=True)
                (openlane_work_dir / "hierarchy_manifest.json").write_text(
                    json.dumps(
                        {
                            "design_name": module,
                            "kind": "hierarchical_role_macro_plan",
                            "front_end": "artifact -> role RTL -> role/full-wrapper Verilator",
                            "physical_strategy": "harden each role first, then route the five-role parent wrapper",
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
            + (" --emit-state-bank-role-rtl" if args.emit_state_bank_role_rtl else "")
            + ((" --openlane-density " + str(args.openlane_density)) if args.openlane_density is not None else "")
        )
        if args.run_openlane or (
            args.openlane_hierarchy == "roles" and (args.prepare_role_parent or args.run_role_parent)
        ):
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
            elif args.openlane_hierarchy == "roles":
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
                if args.prepare_role_parent or args.run_role_parent:
                    role_macro_root = args.role_macro_work_dir or openlane_work_dir
                    role_macro_root = role_macro_root if role_macro_root.is_absolute() else ROOT / role_macro_root
                    macro_out_dir = out_dir / "role_macro_composition"
                    target_parent_module = module
                    target_parent_engine_sv = engine_sv
                    target_parent_blocks = blocks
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
                    if args.prepare_role_parent or args.run_role_parent:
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
