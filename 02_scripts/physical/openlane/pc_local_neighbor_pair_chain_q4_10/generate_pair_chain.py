#!/usr/bin/env python3
"""Generate parent wrappers for N frozen two-macro PC pair blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PAIR_MACRO = "pc_local_neighbor_2macro_smoke"
BITS_PER_PAIR_BLOCK = {
    "tick": 2,
    "final_x": 224,
    "active_edges": 64,
    "logical_neurons": 64,
}


def width_decl(bits: int) -> str:
    return "" if bits == 1 else f"[{bits - 1}:0] "


def bus_slice(name: str, block: int, bits: int) -> str:
    lo = block * bits
    hi = lo + bits - 1
    return f"{name}[{hi}:{lo}]"


def scalar_bus_connections(port: str, signal: str, width: int) -> list[str]:
    return [f"      .{port}_{idx}({signal}[{idx}])," for idx in range(width)]


def render_verilog(blocks: int, design_name: str, expose_debug: bool) -> str:
    load_ports = "\n".join(
        f"    input  wire          load_x_{idx}_i," for idx in range(blocks * 2)
    )
    body = [
        "`default_nettype none",
        "",
        f"module {design_name} (",
        "    input  wire          clk,",
        "    input  wire          rst_n,",
        "    input  wire          state_reset_i,",
        "    input  wire          tick_i,",
        "    input  wire          learn_enable_i,",
        "    input  wire [13:0]   alpha_q_i,",
        "    input  wire [13:0]   gamma_q_i,",
        load_ports,
        "    input  wire          load_network_i,",
        "    input  wire          load_layer_i,",
        "    input  wire [2:0]    load_index_i,",
        "    input  wire [13:0]   load_value_q_i,",
        f"    output wire {width_decl(blocks * BITS_PER_PAIR_BLOCK['tick'])}tick_o,",
    ]
    if expose_debug:
        body.extend(
            [
                f"    output wire {width_decl(blocks * BITS_PER_PAIR_BLOCK['final_x'])}final_x_flat_q_o,",
                f"    output wire {width_decl(blocks * BITS_PER_PAIR_BLOCK['active_edges'])}active_edges_per_network_o,",
                f"    output wire {width_decl(blocks * BITS_PER_PAIR_BLOCK['logical_neurons'])}logical_neurons_total_o,",
            ]
        )
    body.extend(
        [
        "    inout  wire          VPWR,",
        "    inout  wire          VGND",
        ");",
        ]
    )

    for block in range(blocks):
        load0 = block * 2
        load1 = load0 + 1
        body.extend(
            [
                f"  {PAIR_MACRO} u_pair_block{block} (",
                "      .clk(clk),",
                "      .rst_n(rst_n),",
                "      .state_reset_i(state_reset_i),",
                "      .tick_i(tick_i),",
                "      .learn_enable_i(learn_enable_i),",
            ]
        )
        if expose_debug:
            body.extend(
                [
                    "      .alpha_q_i(alpha_q_i),",
                    "      .gamma_q_i(gamma_q_i),",
                    f"      .load_x_0_i(load_x_{load0}_i),",
                    f"      .load_x_1_i(load_x_{load1}_i),",
                    "      .load_network_i(load_network_i),",
                    "      .load_layer_i(load_layer_i),",
                    "      .load_index_i(load_index_i),",
                    "      .load_value_q_i(load_value_q_i),",
                    f"      .tick_o({bus_slice('tick_o', block, BITS_PER_PAIR_BLOCK['tick'])}),",
                ]
            )
        else:
            body.extend(scalar_bus_connections("alpha_q_i", "alpha_q_i", 14))
            body.extend(scalar_bus_connections("gamma_q_i", "gamma_q_i", 14))
            body.extend(
                [
                    f"      .load_x_0_i(load_x_{load0}_i),",
                    f"      .load_x_1_i(load_x_{load1}_i),",
                    "      .load_network_i(load_network_i),",
                    "      .load_layer_i(load_layer_i),",
                ]
            )
            body.extend(scalar_bus_connections("load_index_i", "load_index_i", 3))
            body.extend(scalar_bus_connections("load_value_q_i", "load_value_q_i", 14))
            body.extend(
                [
                    f"      .tick_o_0(tick_o[{block * BITS_PER_PAIR_BLOCK['tick']}]),",
                    f"      .tick_o_1(tick_o[{block * BITS_PER_PAIR_BLOCK['tick'] + 1}]),",
                ]
            )
        if expose_debug:
            body.extend(
                [
                    f"      .final_x_flat_q_o({bus_slice('final_x_flat_q_o', block, BITS_PER_PAIR_BLOCK['final_x'])}),",
                    f"      .active_edges_per_network_o({bus_slice('active_edges_per_network_o', block, BITS_PER_PAIR_BLOCK['active_edges'])}),",
                    f"      .logical_neurons_total_o({bus_slice('logical_neurons_total_o', block, BITS_PER_PAIR_BLOCK['logical_neurons'])}),",
                ]
            )
        body.extend(
            [
                "      .VPWR(VPWR),",
                "      .VGND(VGND)",
                "  );",
                "",
            ]
        )

    body.extend(["endmodule", "", "`default_nettype wire", ""])
    return "\n".join(body)


def render_pin_order(blocks: int, expose_debug: bool) -> str:
    load_lines = "\n".join(f"load_x_{idx}_i" for idx in range(blocks * 2))
    east = "tick_o.*"
    south = ""
    if expose_debug:
        east += "\nfinal_x_flat_q_o.*"
        south = "active_edges_per_network_o.*\nlogical_neurons_total_o.*"
    return f"""#N
clk
rst_n
state_reset_i
tick_i
learn_enable_i
alpha_q_i.*
gamma_q_i.*
VPWR
VGND

#W
{load_lines}
load_network_i
load_layer_i
load_index_i.*
load_value_q_i.*

#E
{east}

#S
{south}
"""


def render_macro_placement(
    blocks: int,
    start_x: int,
    start_y: int,
    pitch_x: int,
    pitch_y: int,
    cols: int,
) -> str:
    return "\n".join(
        f"u_pair_block{idx} "
        f"{start_x + (idx % cols) * pitch_x} "
        f"{start_y + (idx // cols) * pitch_y} N"
        for idx in range(blocks)
    ) + "\n"


def config_for(
    blocks: int,
    design_name: str,
    mode: str,
    die_margin_x: int,
    rows: int,
    cols: int,
    pitch_x: int,
    pitch_y: int,
    start_x: int,
    start_y: int,
) -> dict:
    macro_w = 3700
    macro_h = 3200
    width = start_x + (cols - 1) * pitch_x + macro_w + die_margin_x
    height = start_y + (rows - 1) * pitch_y + macro_h + max(1000, die_margin_x)
    run_magic = mode in {"lvs-iso", "fullsignoff"}
    run_magic_drc = mode == "fullsignoff"
    run_lvs = mode in {"lvs-iso", "fullsignoff"}
    run_tap_decap = mode == "fullsignoff"
    lef = (
        "dir::pc_local_neighbor_2macro_smoke.parent_abstract.lef"
        if mode == "route"
        else "dir::../../../../artifacts/hardened/pc_local_neighbor_2macro_direct_q4_10/views/pc_local_neighbor_2macro_direct_q4_10.lef"
    )
    blackbox = (
        "dir::pc_local_neighbor_2macro_smoke.parent_abstract.v"
        if mode == "route"
        else "dir::../../../../artifacts/hardened/pc_local_neighbor_2macro_direct_q4_10/src/pc_local_neighbor_2macro_direct_q4_10_blackbox.v"
    )
    lib = (
        "dir::pc_local_neighbor_2macro_smoke.parent_abstract.lib"
        if mode == "route"
        else "dir::../../../../artifacts/hardened/pc_local_neighbor_2macro_direct_q4_10/views/pc_local_neighbor_2macro_direct_q4_10.lib"
    )
    config = {
        "DESIGN_NAME": design_name,
        "VERILOG_FILES": [f"dir::src/{design_name}.v"],
        "VERILOG_FILES_BLACKBOX": [blackbox],
        "EXTRA_LEFS": [lef],
        "EXTRA_LIBS": [lib],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": 100.0,
        "RUN_CTS": False,
        "FP_PIN_ORDER_CFG": "dir::pin_order.cfg",
        "MACRO_PLACEMENT_CFG": "dir::macro_placement.cfg",
        "FP_SIZING": "absolute",
        "DIE_AREA": f"0 0 {width} {height}",
        "CORE_AREA": f"50 50 {width - 50} {height - 50}",
        "FP_CORE_UTIL": 10,
        "PL_TARGET_DENSITY": 0.10,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": False,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": False,
        "FP_IO_HLAYER": "met5",
        "FP_IO_VLAYER": "met4",
        "RT_MAX_LAYER": "met5",
        "DRT_MAX_LAYER": "met5",
        "DRT_OPT_ITERS": 8,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_ADJUSTMENT": 0.30,
        "GRT_REPAIR_ANTENNAS": True,
        "GRT_ANT_MARGIN": 10,
        "GRT_ANT_ITERS": 15,
        "GRT_MAX_DIODE_INS_ITERS": 8,
        "RUN_HEURISTIC_DIODE_INSERTION": False,
        "DIODE_ON_PORTS": "none",
        "DIODE_PADDING": 2,
        "RUN_FILL_INSERTION": False,
        "RUN_TAP_DECAP_INSERTION": run_tap_decap,
        "FP_PDN_CHECK_NODES": False,
        "LVS_CONNECT_BY_LABEL": True,
        "RUN_KLAYOUT": mode != "route",
        "RUN_KLAYOUT_XOR": False,
        "RUN_IRDROP_REPORT": False,
        "RUN_CVC": False,
        "RUN_LINTER": False,
        "RUN_MAGIC": run_magic,
        "RUN_MAGIC_DRC": run_magic_drc,
        "RUN_LVS": run_lvs,
        "RUN_SPEF_EXTRACTION": False,
        "QUIT_ON_TR_DRC": False,
        "QUIT_ON_TIMING_VIOLATIONS": False,
        "QUIT_ON_SETUP_VIOLATIONS": False,
        "QUIT_ON_HOLD_VIOLATIONS": False,
        "QUIT_ON_MAGIC_DRC": False,
        "QUIT_ON_LVS_ERROR": False,
    }
    if mode in {"lvs-iso", "fullsignoff"}:
        config["EXTRA_GDS_FILES"] = [
            "dir::../../../../artifacts/hardened/pc_local_neighbor_2macro_direct_q4_10/views/pc_local_neighbor_2macro_direct_q4_10.gds"
        ]
    if mode == "route":
        config["FP_PDN_CFG"] = "dir::scripts/pdn_route_smoke_cfg.tcl"
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--cols", type=int)
    parser.add_argument("--design-name")
    parser.add_argument(
        "--mode", choices=["route", "lvs-iso", "fullsignoff"], default="route"
    )
    parser.add_argument("--start-x", type=int, default=100)
    parser.add_argument("--start-y", type=int, default=300)
    parser.add_argument("--pitch-x", type=int, default=4200)
    parser.add_argument("--pitch-y", type=int, default=4200)
    parser.add_argument("--die-margin-x", type=int, default=100)
    args = parser.parse_args()

    if args.rows is not None or args.cols is not None:
        if args.rows is None or args.cols is None:
            raise SystemExit("--rows and --cols must be provided together")
        if args.blocks is not None and args.blocks != args.rows * args.cols:
            raise SystemExit("--blocks must equal --rows * --cols when both are used")
        args.blocks = args.rows * args.cols
    else:
        if args.blocks is None:
            raise SystemExit("--blocks is required unless --rows/--cols are used")
        args.rows = 1
        args.cols = args.blocks

    if args.blocks < 1:
        raise SystemExit("--blocks must be >= 1")
    if args.rows < 1 or args.cols < 1:
        raise SystemExit("--rows/--cols must be >= 1")

    repo = Path(__file__).resolve().parents[4]
    root = repo / "physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10"
    design_name = args.design_name or f"pc_local_neighbor_pair_chain{args.blocks}_smoke"
    expose_debug = args.mode != "route"
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / f"{design_name}.v").write_text(
        render_verilog(args.blocks, design_name, expose_debug)
    )
    (root / "pin_order.cfg").write_text(render_pin_order(args.blocks, expose_debug))
    (root / "macro_placement.cfg").write_text(
        render_macro_placement(
            args.blocks,
            args.start_x,
            args.start_y,
            args.pitch_x,
            args.pitch_y,
            args.cols,
        )
    )
    (root / "config.json").write_text(
        json.dumps(
            config_for(
                args.blocks,
                design_name,
                args.mode,
                args.die_margin_x,
                args.rows,
                args.cols,
                args.pitch_x,
                args.pitch_y,
                args.start_x,
                args.start_y,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        f"generated {design_name} mode={args.mode} "
        f"blocks={args.blocks} rows={args.rows} cols={args.cols}"
    )


if __name__ == "__main__":
    main()
