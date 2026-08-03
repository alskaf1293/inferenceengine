#!/usr/bin/env python3
"""Generate a Q4.10 PC layer from hardened neuron-lane macros."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
Q_BITS = 14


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


def derive_floorplan(
    k: int,
    macro_w: float,
    macro_h: float,
    placement_style: str,
    *,
    margin_x: float,
    margin_y: float,
    spacing_x: float,
    spacing_y: float,
    placement_cols: int | None,
) -> tuple[str, str, list[str]]:
    if placement_style == "column":
        cols = 1
    elif placement_style == "grid":
        cols = min(placement_cols or 4, k)
    else:
        raise ValueError(f"unsupported placement style: {placement_style}")
    rows = int(math.ceil(k / cols))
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
    core_margin = 90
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
    input wire signed [13:0] alpha_q,
    input wire signed [13:0] gamma_q,
    input wire x_set_en,
    input wire signed [13:0] x_obs_q,
    input wire {bits(Q_BITS * n)} x_vec_q_flat,
    input wire {bits(Q_BITS * m)} back_in_q_flat,
    output wire signed [13:0] x_i_q,
    output wire back_vec_valid_o,
    output wire {bits(Q_BITS * n)} back_vec_q_flat
);
endmodule
"""


def emit_parent(design: str, macro: str, k: int, n: int, m: int, *, compact_boundary: bool) -> str:
    x_obs_w = Q_BITS * k
    x_up_w = Q_BITS * n
    back_down_w = Q_BITS * m * k
    x_state_w = Q_BITS * k
    matrix_w = Q_BITS * k * n
    output_ports = [
        "    output wire busy_o,",
        "    output wire done_o,",
        "    output wire back_up_valid_o,",
        f"    output wire {bits(x_state_w)} x_state_q_flat,",
    ]
    if not compact_boundary:
        output_ports.append(f"    output wire {bits(matrix_w)} back_matrix_kn_q_flat,")
    output_ports.append(f"    output wire {bits(matrix_w)} back_matrix_nk_q_flat")

    lines: list[str] = [
        "`default_nettype none",
        f"module {design} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    input wire signed [13:0] alpha_q,",
        "    input wire signed [13:0] gamma_q,",
        f"    input wire {bits(k)} x_set_en_vec,",
        f"    input wire {bits(x_obs_w)} x_obs_q_flat,",
        f"    input wire {bits(x_up_w)} x_up_q_flat,",
        f"    input wire {bits(back_down_w)} back_from_down_q_flat,",
        *output_ports,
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
            "        if (!rst_n) start_q <= 1'b0;",
            "        else start_q <= start_tick;",
            "    end",
            "",
            f"    reg {bits(k)} done_latched;",
            f"    reg {bits(k)} back_valid_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            f"            done_latched <= {k}'b0;",
            f"            back_valid_latched <= {k}'b0;",
            "        end else if (start_edge) begin",
            f"            done_latched <= {k}'b0;",
            f"            back_valid_latched <= {k}'b0;",
            "        end else begin",
            "            done_latched <= done_latched | done_vec;",
            "            back_valid_latched <= back_valid_latched | back_valid_vec;",
            "        end",
            "    end",
            "",
            "    reg done_all_q;",
            "    wire done_all_now = &done_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) done_all_q <= 1'b0;",
            "        else done_all_q <= done_all_now;",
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

    if not compact_boundary:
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


def write_pin_order(
    path: Path,
    placement_style: str,
    *,
    k: int,
    n: int,
    compact_boundary: bool,
    control_side: str,
) -> None:
    control_pins = ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_q.*", "gamma_q.*"]
    if placement_style == "column":
        matrix_bits = Q_BITS * k * n
        split = matrix_bits // 2
        east_pins = [
            "back_from_down_q_flat.*",
            "x_state_q_flat.*",
        ]
        if not compact_boundary:
            east_pins.append("back_matrix_kn_q_flat.*")
        east_pins.extend(f"back_matrix_nk_q_flat\\[{bit}\\]" for bit in range(split, matrix_bits))
        groups = [
            ("#S", ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
            (
                "#W",
                [
                    "x_set_en_vec.*",
                    "x_obs_q_flat.*",
                    "x_up_q_flat.*",
                    *[f"back_matrix_nk_q_flat\\[{bit}\\]" for bit in range(split)],
                ],
            ),
            ("#E", east_pins),
            ("#N", ["busy_o", "done_o", "back_up_valid_o"]),
        ]
    else:
        north_pins = ["busy_o", "done_o", "back_up_valid_o", "x_state_q_flat.*", "back_matrix_nk_q_flat.*"]
        if not compact_boundary:
            north_pins.append("back_matrix_kn_q_flat.*")
        groups = [
            ("#S", ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
            ("#W", ["x_set_en_vec.*", "x_obs_q_flat.*", "x_up_q_flat.*"]),
            ("#E", ["back_from_down_q_flat.*"]),
            ("#N", north_pins),
        ]
    if control_side != "south":
        for _, pins in groups:
            for pin in control_pins:
                if pin in pins:
                    pins.remove(pin)
        for side, pins in groups:
            if side == f"#{control_side[0].upper()}":
                pins[:0] = control_pins
                break
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--act-kind", type=int, default=0)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--macro-name", default="neuron_core_single_back_q4_10_n4_m2_linear_lite")
    parser.add_argument("--macro-lef", type=Path, default=Path("/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.lef"))
    parser.add_argument("--macro-gds", type=Path, default=Path("/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.klayout.gds"))
    parser.add_argument("--macro-lib", type=Path, required=True)
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float, default=0.08)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    parser.add_argument("--grt-repair-antennas", type=int, choices=[0, 1], default=1)
    parser.add_argument("--glb-resizer-design", type=int, choices=[0, 1], default=1)
    parser.add_argument("--glb-resizer-timing", type=int, choices=[0, 1], default=1)
    parser.add_argument("--placement-style", choices=["column", "grid"], default="column")
    parser.add_argument(
        "--control-side",
        choices=["south", "west", "east", "north"],
        default="south",
        help="Pin side for clock/reset/start/alpha/gamma control pins.",
    )
    parser.add_argument("--margin-x", type=float, default=180.0)
    parser.add_argument("--margin-y", type=float, default=180.0)
    parser.add_argument("--spacing-x", type=float, default=180.0)
    parser.add_argument("--spacing-y", type=float, default=200.0)
    parser.add_argument(
        "--placement-cols",
        type=int,
        default=None,
        help="Number of physical columns for grid/banded placement. Ignored for placement-style=column.",
    )
    parser.add_argument(
        "--boundary",
        choices=["full", "compact"],
        default="full",
        help="full exports both back-matrix orientations; compact exports only the layer-to-layer nk orientation.",
    )
    args = parser.parse_args()

    if args.k <= 0 or args.n <= 0 or args.m <= 0:
        raise SystemExit("expected k,n,m > 0")
    if args.placement_cols is not None and args.placement_cols <= 0:
        raise SystemExit("expected placement-cols > 0")

    act_name = "relu" if args.act_kind == 1 else "linear"
    design = f"pc_layer_q4_10_hardlane_k{args.k}_n{args.n}_m{args.m}_{act_name}"
    macro_lef = must_exist(args.macro_lef, "macro LEF")
    macro_gds = must_exist(args.macro_gds, "macro GDS")
    macro_lib = must_exist(args.macro_lib, "macro LIB")

    macro_w, macro_h = read_lef_size(macro_lef, args.macro_name)
    die_area, core_area, placements = derive_floorplan(
        args.k,
        macro_w,
        macro_h,
        args.placement_style,
        margin_x=args.margin_x,
        margin_y=args.margin_y,
        spacing_x=args.spacing_x,
        spacing_y=args.spacing_y,
        placement_cols=args.placement_cols,
    )
    die_area = args.die_area or die_area
    core_area = args.core_area or core_area

    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / f"{design}.v").write_text(
        emit_parent(design, args.macro_name, args.k, args.n, args.m, compact_boundary=args.boundary == "compact"),
        encoding="ascii",
    )
    (src_dir / f"{args.macro_name}_blackbox.v").write_text(
        emit_blackbox(args.macro_name, args.n, args.m),
        encoding="ascii",
    )
    write_pin_order(
        args.work_dir / "pin_order.cfg",
        args.placement_style,
        k=args.k,
        n=args.n,
        compact_boundary=args.boundary == "compact",
        control_side=args.control_side,
    )
    (args.work_dir / "macro_placement.cfg").write_text("\n".join(placements) + "\n", encoding="ascii")

    met4_lef = args.work_dir / f"{args.macro_name}_pdn_met4only.lef"
    subprocess.run(
        [
            "python3",
            str(ROOT / "physical/experimental/openlane/pc_layer_grid_k3/scripts/make_met4_only_lef.py"),
            str(macro_lef),
            str(met4_lef),
        ],
        check=True,
    )

    hooks = ", ".join(f"u_core{i} VPWR VGND VPWR VGND" for i in range(args.k))
    config = {
        "DESIGN_NAME": design,
        "VERILOG_FILES": [str(src_dir / f"{design}.v")],
        "VERILOG_FILES_BLACKBOX": [str(src_dir / f"{args.macro_name}_blackbox.v")],
        "EXTRA_LEFS": [str(met4_lef)],
        "EXTRA_GDS_FILES": [str(macro_gds)],
        "EXTRA_LIBS": [str(macro_lib)],
        "MACRO_PLACEMENT_CFG": str(args.work_dir / "macro_placement.cfg"),
        "FP_PIN_ORDER_CFG": str(args.work_dir / "pin_order.cfg"),
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_SIZING": "absolute",
        "DIE_AREA": die_area,
        "CORE_AREA": core_area,
        "FP_CORE_UTIL": 8,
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
        "GRT_REPAIR_ANTENNAS": bool(args.grt_repair_antennas),
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": args.glb_resizer_design,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": args.glb_resizer_timing,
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
                "numeric": "q4.10",
                "macro_name": args.macro_name,
                "macro_lef": str(macro_lef),
                "macro_gds": str(macro_gds),
                "macro_lib": str(macro_lib),
                "macro_size_um": [macro_w, macro_h],
                "placement_style": args.placement_style,
                "margin_x": args.margin_x,
                "margin_y": args.margin_y,
                "spacing_x": args.spacing_x,
                "spacing_y": args.spacing_y,
                "placement_cols": args.placement_cols,
                "boundary": args.boundary,
                "control_side": args.control_side,
                "grt_repair_antennas": bool(args.grt_repair_antennas),
                "glb_resizer_design": bool(args.glb_resizer_design),
                "glb_resizer_timing": bool(args.glb_resizer_timing),
                "lane_logical_fan_in_values": args.n + args.m,
                "lane_logical_fan_out_values": args.n + 1,
                "lane_input_data_pins": Q_BITS * (args.n + args.m),
                "lane_output_data_pins": Q_BITS * (args.n + 1),
                "layer_back_matrix_bits": Q_BITS * args.k * args.n,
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
