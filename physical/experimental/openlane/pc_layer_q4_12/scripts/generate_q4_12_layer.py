#!/usr/bin/env python3
"""Generate a Q4.12 hard-macro PC layer OpenLane work directory."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
Q_BITS = 16


def must_exist(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"missing {label}: {path}")
    return path


def bits(width: int) -> str:
    return f"[{width - 1}:0]"


def sl(name: str, index: int) -> str:
    return f"{name}[{Q_BITS * index + Q_BITS - 1}:{Q_BITS * index}]"


def read_lef_size(path: Path, macro: str) -> tuple[float, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(
        rf"MACRO\s+{re.escape(macro)}.*?SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;",
        text,
        flags=re.S,
    )
    if not match:
        raise SystemExit(f"could not read SIZE for {macro} from {path}")
    return float(match.group(1)), float(match.group(2))


def derive_floorplan(k: int, macro_w: float, macro_h: float) -> tuple[str, str, list[str]]:
    cols = min(4, k)
    rows = int(math.ceil(k / cols))
    margin_x = 160.0
    margin_y = 160.0
    spacing_x = 160.0
    spacing_y = 180.0
    placements: list[str] = []
    for i in range(k):
        col = i % cols
        row = i // cols
        x = margin_x + col * (macro_w + spacing_x)
        y = margin_y + row * (macro_h + spacing_y)
        placements.append(f"u_core{i} {x:.3f} {y:.3f} N")

    used_w = margin_x * 2.0 + cols * macro_w + max(cols - 1, 0) * spacing_x
    used_h = margin_y * 2.0 + rows * macro_h + max(rows - 1, 0) * spacing_y
    die_w = int(math.ceil(used_w / 100.0) * 100)
    die_h = int(math.ceil(used_h / 100.0) * 100)
    core_margin = 80
    return (
        f"0 0 {die_w} {die_h}",
        f"{core_margin} {core_margin} {die_w - core_margin} {die_h - core_margin}",
        placements,
    )


def emit_blackbox(macro: str, n: int, m: int) -> str:
    return f"""\
/// sta-blackbox
module {macro} (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    output wire busy_o,
    output wire done_o,
    input wire signed [15:0] alpha_q,
    input wire signed [15:0] gamma_q,
    input wire x_set_en,
    input wire signed [15:0] x_obs_q,
    input wire {bits(Q_BITS * n)} x_vec_q_flat,
    input wire {bits(Q_BITS * m)} back_in_q_flat,
    output wire signed [15:0] x_i_q,
    output wire back_vec_valid_o,
    output wire {bits(Q_BITS * n)} back_vec_q_flat
);
endmodule
"""


def emit_parent(design: str, macro: str, k: int, n: int, m: int) -> str:
    x_obs_w = Q_BITS * k
    x_up_w = Q_BITS * n
    back_down_w = Q_BITS * m * k
    x_state_w = Q_BITS * k
    matrix_w = Q_BITS * k * n
    lines: list[str] = [
        "`default_nettype none",
        f"module {design} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    input wire signed [15:0] alpha_q,",
        "    input wire signed [15:0] gamma_q,",
        f"    input wire {bits(k)} x_set_en_vec,",
        f"    input wire {bits(x_obs_w)} x_obs_q_flat,",
        f"    input wire {bits(x_up_w)} x_up_q_flat,",
        f"    input wire {bits(back_down_w)} back_from_down_q_flat,",
        "    output wire busy_o,",
        "    output wire done_o,",
        "    output wire back_up_valid_o,",
        f"    output wire {bits(x_state_w)} x_state_q_flat,",
        f"    output wire {bits(matrix_w)} back_matrix_kn_q_flat,",
        f"    output wire {bits(matrix_w)} back_matrix_nk_q_flat",
        ");",
        "",
        f"    wire {bits(k)} busy_vec;",
        f"    wire {bits(k)} done_vec;",
        f"    wire {bits(k)} back_valid_vec;",
    ]
    for i in range(k):
        lines.append(f"    wire {bits(x_up_w)} back_vec_{i};")

    lines.extend(
        [
            "",
            "    reg start_q;",
            "    wire start_edge = start_tick & ~start_q;",
            "",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            "            start_q <= 1'b0;",
            "        end else begin",
            "            start_q <= start_tick;",
            "        end",
            "    end",
            "",
            f"    reg {bits(k)} done_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            f"            done_latched <= {k}'b0;",
            "        end else if (start_edge) begin",
            f"            done_latched <= {k}'b0;",
            "        end else begin",
            "            done_latched <= done_latched | done_vec;",
            "        end",
            "    end",
            "",
            "    reg done_all_q;",
            "    wire done_all_now = &done_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            "            done_all_q <= 1'b0;",
            "        end else begin",
            "            done_all_q <= done_all_now;",
            "        end",
            "    end",
            "",
            f"    reg {bits(k)} back_valid_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            f"            back_valid_latched <= {k}'b0;",
            "        end else if (start_edge) begin",
            f"            back_valid_latched <= {k}'b0;",
            "        end else begin",
            "            back_valid_latched <= back_valid_latched | back_valid_vec;",
            "        end",
            "    end",
            "",
            "    assign busy_o = |busy_vec;",
            "    assign done_o = done_all_now & ~done_all_q;",
            "    assign back_up_valid_o = &back_valid_latched;",
            "",
        ]
    )

    for i in range(k):
        lines.extend(
            [
                f"    {macro} u_core{i} (",
                "        .VPWR(VPWR),",
                "        .VGND(VGND),",
                "        .clk(clk),",
                "        .rst_n(rst_n),",
                "        .start_tick(start_tick),",
                "        .state_reset_i(state_reset_i),",
                f"        .busy_o(busy_vec[{i}]),",
                f"        .done_o(done_vec[{i}]),",
                "        .alpha_q(alpha_q),",
                "        .gamma_q(gamma_q),",
                f"        .x_set_en(x_set_en_vec[{i}]),",
                f"        .x_obs_q({sl('x_obs_q_flat', i)}),",
                "        .x_vec_q_flat(x_up_q_flat),",
                f"        .back_in_q_flat(back_from_down_q_flat[{Q_BITS * m * i + Q_BITS * m - 1}:{Q_BITS * m * i}]),",
                f"        .x_i_q({sl('x_state_q_flat', i)}),",
                f"        .back_vec_valid_o(back_valid_vec[{i}]),",
                f"        .back_vec_q_flat(back_vec_{i})",
                "    );",
                "",
            ]
        )

    for k_idx in range(k):
        lines.append(
            f"    assign back_matrix_kn_q_flat[{Q_BITS * n * k_idx + Q_BITS * n - 1}:{Q_BITS * n * k_idx}] = back_vec_{k_idx};"
        )
    lines.append("")
    for n_idx in range(n):
        for k_idx in range(k):
            src = f"back_vec_{k_idx}[{Q_BITS * n_idx + Q_BITS - 1}:{Q_BITS * n_idx}]"
            dst_index = n_idx * k + k_idx
            lines.append(f"    assign {sl('back_matrix_nk_q_flat', dst_index)} = {src};")

    lines.extend(["endmodule", "`default_nettype wire", ""])
    return "\n".join(lines)


def write_pin_order(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=1.0",
                "VPWR",
                "VGND",
                "clk",
                "rst_n",
                "start_tick",
                "state_reset_i",
                "alpha_q.*",
                "gamma_q.*",
                "",
                "#W",
                "@min_distance=1.0",
                "x_set_en_vec.*",
                "x_obs_q_flat.*",
                "x_up_q_flat.*",
                "",
                "#E",
                "@min_distance=1.0",
                "back_from_down_q_flat.*",
                "",
                "#N",
                "@min_distance=1.0",
                "busy_o",
                "done_o",
                "back_up_valid_o",
                "x_state_q_flat.*",
                "back_matrix_kn_q_flat.*",
                "back_matrix_nk_q_flat.*",
                "",
            ]
        ),
        encoding="ascii",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--act-kind", type=int, default=1)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--neuron-run-dir", type=Path, required=True)
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float, default=0.10)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    args = parser.parse_args()

    if args.k <= 0 or args.n <= 0 or args.m <= 0:
        raise SystemExit("expected k,n,m > 0")

    act_name = "relu" if args.act_kind == 1 else "linear"
    neuron_macro = f"neuron_core_single_back_q4_12_n{args.n}_m{args.m}_{act_name}"
    design = f"pc_layer_q4_12_k{args.k}_n{args.n}_m{args.m}_{act_name}"
    final = args.neuron_run_dir / "results" / "final"
    neuron_lef = must_exist(final / "lef" / f"{neuron_macro}.lef", "neuron LEF")
    neuron_gds = must_exist(final / "gds" / f"{neuron_macro}.gds", "neuron GDS")
    neuron_lib = must_exist(final / "lib" / f"{neuron_macro}.lib", "neuron LIB")

    macro_w, macro_h = read_lef_size(neuron_lef, neuron_macro)
    die_area, core_area, placements = derive_floorplan(args.k, macro_w, macro_h)
    die_area = args.die_area or die_area
    core_area = args.core_area or core_area

    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / f"{design}.v").write_text(
        emit_parent(design, neuron_macro, args.k, args.n, args.m),
        encoding="ascii",
    )
    (src_dir / f"{neuron_macro}_blackbox.v").write_text(
        emit_blackbox(neuron_macro, args.n, args.m),
        encoding="ascii",
    )
    write_pin_order(args.work_dir / "pin_order.cfg")
    (args.work_dir / "macro_placement.cfg").write_text("\n".join(placements) + "\n", encoding="ascii")

    met4_lef = args.work_dir / f"{neuron_macro}_pdn_met4only.lef"
    subprocess.run(
        [
            "python3",
            str(ROOT / "physical/experimental/openlane/pc_layer_grid_k3/scripts/make_met4_only_lef.py"),
            str(neuron_lef),
            str(met4_lef),
        ],
        check=True,
    )

    hooks = ", ".join(f"u_core{i} VPWR VGND VPWR VGND" for i in range(args.k))
    config = {
        "DESIGN_NAME": design,
        "VERILOG_FILES": [str(src_dir / f"{design}.v")],
        "VERILOG_FILES_BLACKBOX": [str(src_dir / f"{neuron_macro}_blackbox.v")],
        "EXTRA_LEFS": [str(met4_lef)],
        "EXTRA_GDS_FILES": [str(neuron_gds)],
        "EXTRA_LIBS": [str(neuron_lib)],
        "MACRO_PLACEMENT_CFG": str(args.work_dir / "macro_placement.cfg"),
        "FP_PIN_ORDER_CFG": str(args.work_dir / "pin_order.cfg"),
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_SIZING": "absolute",
        "DIE_AREA": die_area,
        "CORE_AREA": core_area,
        "FP_CORE_UTIL": 10,
        "PL_TARGET_DENSITY": args.pl_target_density,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "SYNTH_READ_BLACKBOX_LIB": True,
        "RUN_KLAYOUT_XOR": False,
        "RUN_IRDROP_REPORT": False,
        "QUIT_ON_SYNTH_CHECKS": False,
        "QUIT_ON_TIMING_VIOLATIONS": False,
        "QUIT_ON_HOLD_VIOLATIONS": False,
        "QUIT_ON_SETUP_VIOLATIONS": False,
        "QUIT_ON_MAGIC_DRC": False,
        "QUIT_ON_LVS_ERROR": False,
        "QUIT_ON_TR_DRC": False,
        "QUIT_ON_UNMAPPED_CELLS": 0,
        "VDD_NETS": ["VPWR"],
        "GND_NETS": ["VGND"],
        "RT_MAX_LAYER": "met5",
        "RT_CLOCK_MAX_LAYER": "met5",
        "DRT_MAX_LAYER": "met5",
        "FP_PDN_VDD_NET": "VPWR",
        "FP_PDN_GND_NET": "VGND",
        "FP_PDN_ENABLE_GLOBAL_CONNECTIONS": 1,
        "FP_PDN_CORE_RING": 1,
        "FP_PDN_ENABLE_MACROS_GRID": 1,
        "FP_PDN_CHECK_NODES": 1,
        "FP_PDN_SKIPTRIM": 0,
        "FP_PDN_MACRO_HOOKS": hooks,
        "GRT_MACRO_EXTENSION": 2,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_REPAIR_ANTENNAS": False,
        "DRT_OPT_ITERS": args.drt_opt_iters,
    }
    (args.work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (args.work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": design,
                "k": args.k,
                "n": args.n,
                "m": args.m,
                "numeric": "q4.12",
                "neuron_macro": neuron_macro,
                "neuron_run_dir": str(args.neuron_run_dir),
                "macro_size_um": [macro_w, macro_h],
                "die_area": die_area,
                "core_area": core_area,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )
    print(args.work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
