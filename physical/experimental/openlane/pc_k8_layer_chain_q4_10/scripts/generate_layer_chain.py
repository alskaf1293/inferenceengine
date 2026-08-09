#!/usr/bin/env python3
"""Generate an arbitrary-depth K8 packet layer chain OpenLane design."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
MACRO = "pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio"
DEFAULT_MACRO_RUN = Path(
    "/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio16_grid4_realn8m8/"
    "runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio16_grid4_realn8m8_drt24"
)


def must_file(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"missing {label}: {path}")
    return path


def read_lef_size(path: Path) -> tuple[float, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(
        rf"MACRO\s+{re.escape(MACRO)}.*?SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;",
        text,
        flags=re.S,
    )
    if not match:
        raise SystemExit(f"could not read {MACRO} SIZE from {path}")
    return float(match.group(1)), float(match.group(2))


def write_blackbox(path: Path, *, omit_supply_ports: bool) -> None:
    supply_ports = ""
    if not omit_supply_ports:
        supply_ports = """    input  wire        VPWR,
    input  wire        VGND,
"""
    path.write_text(
        f"""`timescale 1ns/1ps

(* blackbox *)
module {MACRO} (
{supply_ports.rstrip()}
    input  wire        clk,
    input  wire        rst_n,
    input  wire        rx_valid_i,
    output wire        rx_ready_o,
    input  wire [15:0] rx_data_i,
    input  wire [3:0]  rx_kind_i,
    input  wire [7:0]  rx_index_i,
    output wire        tx_valid_o,
    input  wire        tx_ready_i,
    output wire [15:0] tx_data_o,
    output wire [3:0]  tx_kind_o,
    output wire [7:0]  tx_index_o,
    output wire        busy_o,
    output wire        done_o,
    output wire        back_up_valid_o
);
endmodule
""",
        encoding="ascii",
    )


def add_pin(lines: list[str], name: str, direction: str, use: str, layer: str, rect: tuple[float, float, float, float]) -> None:
    llx, lly, urx, ury = (round(value / 0.005) * 0.005 for value in rect)
    lines.extend(
        [
            f"  PIN {name}",
            f"    DIRECTION {direction} ;",
            f"    USE {use} ;",
            "    PORT",
            f"      LAYER {layer} ;",
            f"        RECT {llx:.3f} {lly:.3f} {urx:.3f} {ury:.3f} ;",
            "    END",
            f"  END {name}",
        ]
    )


def write_parent_lef(
    path: Path,
    *,
    width: float,
    height: float,
    pin_layer: str = "met5",
    power_as_signal: bool = True,
    omit_supply_ports: bool = False,
) -> None:
    scalars = [
        ("VPWR", "INOUT", "POWER"),
        ("VGND", "INOUT", "GROUND"),
        ("clk", "INPUT", "SIGNAL"),
        ("rst_n", "INPUT", "SIGNAL"),
        ("rx_valid_i", "INPUT", "SIGNAL"),
        ("rx_ready_o", "OUTPUT", "SIGNAL"),
        ("tx_valid_o", "OUTPUT", "SIGNAL"),
        ("tx_ready_i", "INPUT", "SIGNAL"),
        ("busy_o", "OUTPUT", "SIGNAL"),
        ("done_o", "OUTPUT", "SIGNAL"),
        ("back_up_valid_o", "OUTPUT", "SIGNAL"),
    ]
    buses: list[tuple[str, int, str]] = [
        ("rx_data_i", 16, "INPUT"),
        ("rx_kind_i", 4, "INPUT"),
        ("rx_index_i", 8, "INPUT"),
        ("tx_data_o", 16, "OUTPUT"),
        ("tx_kind_o", 4, "OUTPUT"),
        ("tx_index_o", 8, "OUTPUT"),
    ]
    west = [("rx_valid_i", "INPUT", "SIGNAL")]
    east = [("tx_valid_o", "OUTPUT", "SIGNAL"), ("tx_ready_i", "INPUT", "SIGNAL")]
    north = [("rx_ready_o", "OUTPUT", "SIGNAL"), ("busy_o", "OUTPUT", "SIGNAL"), ("done_o", "OUTPUT", "SIGNAL"), ("back_up_valid_o", "OUTPUT", "SIGNAL")]
    south = []
    if not omit_supply_ports:
        if power_as_signal:
            south = [("VPWR", "INPUT", "SIGNAL"), ("VGND", "INPUT", "SIGNAL")]
        else:
            south = [("VPWR", "INOUT", "POWER"), ("VGND", "INOUT", "GROUND")]
    south.extend([("clk", "INPUT", "SIGNAL"), ("rst_n", "INPUT", "SIGNAL")])
    for name, width_bits, direction in buses:
        target = west if name.startswith("rx_") else east
        for bit in range(width_bits):
            target.append((f"{name}[{bit}]", direction, "SIGNAL"))

    lines = [
        "VERSION 5.7 ;",
        "  NOWIREEXTENSIONATPIN ON ;",
        '  DIVIDERCHAR "/" ;',
        '  BUSBITCHARS "[]" ;',
        f"MACRO {MACRO}",
        "  CLASS BLOCK ;",
        f"  FOREIGN {MACRO} ;",
        "  ORIGIN 0.000 0.000 ;",
        f"  SIZE {width:.3f} BY {height:.3f} ;",
    ]
    pin = 2.0
    edge = 1.0
    for side_pins, side in [(west, "W"), (east, "E")]:
        step = height / (len(side_pins) + 1)
        for idx, (name, direction, use) in enumerate(side_pins, start=1):
            y = idx * step
            if side == "W":
                rect = (edge, y - pin / 2, edge + pin, y + pin / 2)
            else:
                rect = (width - edge - pin, y - pin / 2, width - edge, y + pin / 2)
            add_pin(lines, name, direction, use, pin_layer, rect)
    for side_pins, side in [(south, "S"), (north, "N")]:
        step = width / (len(side_pins) + 1)
        for idx, (name, direction, use) in enumerate(side_pins, start=1):
            x = idx * step
            if side == "S":
                rect = (x - pin / 2, edge, x + pin / 2, edge + pin)
            else:
                rect = (x - pin / 2, height - edge - pin, x + pin / 2, height - edge)
            add_pin(lines, name, direction, use, pin_layer, rect)
    inset = 5.0
    lines.append("  OBS")
    for layer in ("met1", "met2", "met3", "met4", "met5"):
        lines.extend(
            [
                f"      LAYER {layer} ;",
                f"        RECT {inset:.3f} {inset:.3f} {width - inset:.3f} {height - inset:.3f} ;",
            ]
        )
    lines.append("  END")
    lines.extend([f"END {MACRO}", "END LIBRARY", ""])
    path.write_text("\n".join(lines), encoding="ascii")


def write_top(
    path: Path,
    *,
    design: str,
    layers: int,
    networks: int,
    parent_vpwr_net: str,
    parent_vgnd_net: str,
    omit_supply_ports: bool,
) -> None:
    def port(name: str, net_idx: int) -> str:
        return name if networks == 1 else f"n{net_idx}_{name}"

    wires: list[str] = []
    for net_idx in range(networks):
        prefix = "" if networks == 1 else f"n{net_idx}_"
        for idx in range(layers - 1):
            wires.extend(
                [
                    f"  wire        {prefix}l{idx}_tx_valid;",
                    f"  wire        {prefix}l{idx + 1}_rx_ready;",
                    f"  wire [15:0] {prefix}l{idx}_tx_data;",
                    f"  wire [3:0]  {prefix}l{idx}_tx_kind;",
                    f"  wire [7:0]  {prefix}l{idx}_tx_index;",
                    "",
                ]
            )

    insts: list[str] = []
    for net_idx in range(networks):
        prefix = "" if networks == 1 else f"n{net_idx}_"
        for idx in range(layers):
            rx_valid = port("rx_valid_i", net_idx) if idx == 0 else f"{prefix}l{idx - 1}_tx_valid"
            rx_ready = port("rx_ready_o", net_idx) if idx == 0 else f"{prefix}l{idx}_rx_ready"
            rx_data = port("rx_data_i", net_idx) if idx == 0 else f"{prefix}l{idx - 1}_tx_data"
            rx_kind = port("rx_kind_i", net_idx) if idx == 0 else f"{prefix}l{idx - 1}_tx_kind"
            rx_index = port("rx_index_i", net_idx) if idx == 0 else f"{prefix}l{idx - 1}_tx_index"
            tx_valid = port("tx_valid_o", net_idx) if idx == layers - 1 else f"{prefix}l{idx}_tx_valid"
            tx_ready = port("tx_ready_i", net_idx) if idx == layers - 1 else f"{prefix}l{idx + 1}_rx_ready"
            tx_data = port("tx_data_o", net_idx) if idx == layers - 1 else f"{prefix}l{idx}_tx_data"
            tx_kind = port("tx_kind_o", net_idx) if idx == layers - 1 else f"{prefix}l{idx}_tx_kind"
            tx_index = port("tx_index_o", net_idx) if idx == layers - 1 else f"{prefix}l{idx}_tx_index"
            inst_name = f"u_l{idx}_t0" if networks == 1 else f"u_n{net_idx}_l{idx}_t0"
            supply_connections = ""
            if not omit_supply_ports:
                supply_connections = (
                    f"    .VPWR({parent_vpwr_net}),\n"
                    f"    .VGND({parent_vgnd_net}),\n"
                )
            insts.append(
                f"""  {MACRO} {inst_name} (
{supply_connections}    .clk(clk),
    .rst_n(rst_n),
    .rx_valid_i({rx_valid}),
    .rx_ready_o({rx_ready}),
    .rx_data_i({rx_data}),
    .rx_kind_i({rx_kind}),
    .rx_index_i({rx_index}),
    .tx_valid_o({tx_valid}),
    .tx_ready_i({tx_ready}),
    .tx_data_o({tx_data}),
    .tx_kind_o({tx_kind}),
    .tx_index_o({tx_index}),
    .busy_o(),
    .done_o(),
    .back_up_valid_o()
  );"""
            )

    body = "\n".join(wires + insts)
    supply_header = f"""    input  wire        {parent_vpwr_net},
    input  wire        {parent_vgnd_net},
"""
    if networks == 1:
        boundary_ports = """    input  wire        rx_valid_i,
    output wire        rx_ready_o,
    input  wire [15:0] rx_data_i,
    input  wire [3:0]  rx_kind_i,
    input  wire [7:0]  rx_index_i,
    output wire        tx_valid_o,
    input  wire        tx_ready_i,
    output wire [15:0] tx_data_o,
    output wire [3:0]  tx_kind_o,
    output wire [7:0]  tx_index_o"""
    else:
        boundary_lines: list[str] = []
        for net_idx in range(networks):
            boundary_lines.extend(
                [
                    f"    input  wire        n{net_idx}_rx_valid_i,",
                    f"    output wire        n{net_idx}_rx_ready_o,",
                    f"    input  wire [15:0] n{net_idx}_rx_data_i,",
                    f"    input  wire [3:0]  n{net_idx}_rx_kind_i,",
                    f"    input  wire [7:0]  n{net_idx}_rx_index_i,",
                    f"    output wire        n{net_idx}_tx_valid_o,",
                    f"    input  wire        n{net_idx}_tx_ready_i,",
                    f"    output wire [15:0] n{net_idx}_tx_data_o,",
                    f"    output wire [3:0]  n{net_idx}_tx_kind_o,",
                    f"    output wire [7:0]  n{net_idx}_tx_index_o,",
                ]
            )
        boundary_lines[-1] = boundary_lines[-1].rstrip(",")
        boundary_ports = "\n".join(boundary_lines)
    header = "\n".join(
        part
        for part in [
            supply_header.rstrip(),
            """    input  wire        clk,
    input  wire        rst_n,""",
            boundary_ports,
        ]
        if part
    )
    path.write_text(
        f"""`timescale 1ns/1ps

// Generated arbitrary-depth chain of packetized K8 Q4.10 PC layer macros.
module {design} (
{header}
);
{body}
endmodule
""",
        encoding="ascii",
    )


def write_macro_placement(
    path: Path,
    *,
    layers: int,
    networks: int,
    margin_x: float,
    margin_y: float,
    spacing_x: float,
    spacing_y: float,
    macro_w: float,
    macro_h: float,
) -> None:
    lines = []
    for net_idx in range(networks):
        y = margin_y + net_idx * (macro_h + spacing_y)
        x = margin_x
        for idx in range(layers):
            inst_name = f"u_l{idx}_t0" if networks == 1 else f"u_n{net_idx}_l{idx}_t0"
            lines.append(f"{inst_name} {x:.3f} {y:.3f} N")
            x += macro_w + spacing_x
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_pin_order(
    path: Path,
    *,
    networks: int,
    parent_vpwr_net: str,
    parent_vgnd_net: str,
    omit_supply_ports: bool,
) -> None:
    if networks == 1:
        rx_patterns = "rx_valid_i\nrx_data_i.*\nrx_kind_i.*\nrx_index_i.*"
        tx_patterns = "tx_valid_o\ntx_ready_i\ntx_data_o.*\ntx_kind_o.*\ntx_index_o.*"
        north_patterns = "rx_ready_o"
    else:
        rx_patterns = "\n".join(
            f"n{idx}_rx_valid_i\nn{idx}_rx_data_i.*\nn{idx}_rx_kind_i.*\nn{idx}_rx_index_i.*"
            for idx in range(networks)
        )
        tx_patterns = "\n".join(
            f"n{idx}_tx_valid_o\nn{idx}_tx_ready_i\nn{idx}_tx_data_o.*\nn{idx}_tx_kind_o.*\nn{idx}_tx_index_o.*"
            for idx in range(networks)
        )
        north_patterns = "\n".join(f"n{idx}_rx_ready_o" for idx in range(networks))
    supply_pins = f"{parent_vpwr_net}\n{parent_vgnd_net}\n"
    path.write_text(
        f"""#S
@min_distance=2.0
{supply_pins.rstrip()}
clk
rst_n

#W
@min_distance=2.0
{rx_patterns}

#E
@min_distance=2.0
{tx_patterns}

#N
@min_distance=2.0
{north_patterns}
""",
        encoding="ascii",
    )


def write_readme(
    path: Path,
    *,
    layers: int,
    networks: int,
    macro_lef: Path,
    macro_gds: Path,
    macro_lib: Path,
    parent_lef_mode: str,
    pin_layer: str,
    spacing_x: float,
    parent_vpwr_net: str,
    parent_vgnd_net: str,
    omit_supply_ports: bool,
) -> None:
    path.write_text(
        f"""# Generated K8 Layer Chain

This is a generated arbitrary-depth parent shell for the frozen packet16 K8 Q4.10
PC layer macro.

- Layers: {layers}
- Networks: {networks}
- Macro: `{MACRO}`
- LEF: `{macro_lef}`
- GDS: `{macro_gds}`
- LIB: `{macro_lib}`
- Parent LEF mode: `{parent_lef_mode}`
- Synthetic pin layer: `{pin_layer}`
- Horizontal macro channel: {spacing_x:.3f} um
- Parent supply nets: `{parent_vpwr_net}`, `{parent_vgnd_net}`
- Omit child macro supply ports for parent signal-contract LVS: `{omit_supply_ports}`

Contract:

- One frozen K8 layer macro is repeated in a regular network x layer grid.
- Adjacent layers inside each network connect by direct packet channel wires.
- Separate networks do not share arithmetic or state.
- Parent PDN rails/macros-grid are disabled by default so parent M1 followpin
  rails are not smeared through hard macro interiors.
- This directory is generated; change `generate_layer_chain.py`, not emitted
  config files, when adjusting the reusable contract.
""",
        encoding="ascii",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--networks", type=int, default=1)
    parser.add_argument("--design-name", default=None)
    parser.add_argument("--macro-run", type=Path, default=DEFAULT_MACRO_RUN)
    parser.add_argument("--macro-lef", type=Path, default=None)
    parser.add_argument("--macro-gds", type=Path, default=None)
    parser.add_argument("--macro-lib", type=Path, default=None)
    parser.add_argument("--margin-x", type=float, default=250.0)
    parser.add_argument("--margin-y", type=float, default=250.0)
    parser.add_argument("--spacing-x", type=float, default=500.0)
    parser.add_argument("--spacing-y", type=float, default=500.0)
    parser.add_argument("--top-margin", type=float, default=250.0)
    parser.add_argument("--right-margin", type=float, default=250.0)
    parser.add_argument("--core-margin", type=float, default=90.0)
    parser.add_argument("--include-macro-gds", action="store_true")
    parser.add_argument("--parent-lef-mode", choices=["synthetic", "source"], default="synthetic")
    parser.add_argument("--pin-layer", default="met5")
    parser.add_argument("--drt-opt-iters", type=int, default=12)
    parser.add_argument("--parent-vpwr-net", default="VPWR")
    parser.add_argument("--parent-vgnd-net", default="VGND")
    parser.add_argument(
        "--omit-supply-ports",
        action="store_true",
        help=(
            "Omit macro supply pins from the parent blackbox/abstract for LVS; "
            "top-level supply pins remain present for OpenLane."
        ),
    )
    parser.add_argument(
        "--parent-power-mode",
        choices=["special", "signal"],
        default="special",
        help=(
            "special keeps VPWR/VGND as OpenLane power nets; signal routes them "
            "as ordinary parent nets for Magic LVS extraction."
        ),
    )
    parser.add_argument("--run-lvs", action="store_true")
    parser.add_argument("--run-magic", action="store_true")
    parser.add_argument("--run-magic-drc", action="store_true")
    args = parser.parse_args()

    if args.layers < 2:
        raise SystemExit("--layers must be >= 2")
    if args.networks < 1:
        raise SystemExit("--networks must be >= 1")

    macro_dir = args.macro_run / "results" / "signoff"
    macro_lef = must_file(args.macro_lef or macro_dir / f"{MACRO}.lef", "macro LEF")
    macro_gds = must_file(args.macro_gds or macro_dir / f"{MACRO}.gds", "macro GDS")
    macro_lib = must_file(args.macro_lib or macro_dir / f"{MACRO}.lib", "macro LIB")
    macro_w, macro_h = read_lef_size(macro_lef)

    design = args.design_name or (
        f"pc_k8_layer_chain{args.layers}_q4_10"
        if args.networks == 1
        else f"pc_k8_network_array{args.networks}x{args.layers}_q4_10"
    )
    work = args.work_dir
    if work.exists():
        shutil.rmtree(work)
    (work / "src").mkdir(parents=True)

    top_sv = work / "src" / f"{design}.sv"
    blackbox_v = work / "src" / f"{MACRO}_packet16_blackbox.v"
    write_top(
        top_sv,
        design=design,
        layers=args.layers,
        networks=args.networks,
        parent_vpwr_net=args.parent_vpwr_net,
        parent_vgnd_net=args.parent_vgnd_net,
        omit_supply_ports=args.omit_supply_ports,
    )
    write_blackbox(blackbox_v, omit_supply_ports=args.omit_supply_ports)
    write_macro_placement(
        work / "macro_placement.cfg",
        layers=args.layers,
        networks=args.networks,
        margin_x=args.margin_x,
        margin_y=args.margin_y,
        spacing_x=args.spacing_x,
        spacing_y=args.spacing_y,
        macro_w=macro_w,
        macro_h=macro_h,
    )
    write_pin_order(
        work / "pin_order.cfg",
        networks=args.networks,
        parent_vpwr_net=args.parent_vpwr_net,
        parent_vgnd_net=args.parent_vgnd_net,
        omit_supply_ports=args.omit_supply_ports,
    )
    parent_lef = macro_lef
    if args.parent_lef_mode == "synthetic":
        parent_lef = work / f"{MACRO}.parent.lef"
        write_parent_lef(
            parent_lef,
            width=macro_w,
            height=macro_h,
            pin_layer=args.pin_layer,
            omit_supply_ports=args.omit_supply_ports,
        )

    write_readme(
        work / "README.generated.md",
        layers=args.layers,
        networks=args.networks,
        macro_lef=parent_lef,
        macro_gds=macro_gds,
        macro_lib=macro_lib,
        parent_lef_mode=args.parent_lef_mode,
        pin_layer=args.pin_layer,
        spacing_x=args.spacing_x,
        parent_vpwr_net=args.parent_vpwr_net,
        parent_vgnd_net=args.parent_vgnd_net,
        omit_supply_ports=args.omit_supply_ports,
    )

    die_w = args.margin_x + args.right_margin + args.layers * macro_w + (args.layers - 1) * args.spacing_x
    die_h = args.margin_y + args.top_margin + args.networks * macro_h + (args.networks - 1) * args.spacing_y
    core = (args.core_margin, args.core_margin, die_w - args.core_margin, die_h - args.core_margin)
    config = {
        "DESIGN_NAME": design,
        "VERILOG_FILES": [str(top_sv)],
        "VERILOG_FILES_BLACKBOX": [str(blackbox_v)],
        "EXTRA_LEFS": [str(parent_lef)],
        "EXTRA_LIBS": [str(macro_lib)],
        "EXTRA_GDS_FILES": [str(macro_gds)] if args.include_macro_gds else [],
        "MACRO_PLACEMENT_CFG": str(work / "macro_placement.cfg"),
        "FP_PIN_ORDER_CFG": str(work / "pin_order.cfg"),
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": 100.0,
        "FP_SIZING": "absolute",
        "DIE_AREA": f"0 0 {die_w:.3f} {die_h:.3f}",
        "CORE_AREA": f"{core[0]:.3f} {core[1]:.3f} {core[2]:.3f} {core[3]:.3f}",
        "FP_CORE_UTIL": 5,
        "PL_TARGET_DENSITY": 0.03,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS": 0,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": 0,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "RUN_CTS": False,
        "RUN_FILL_INSERTION": 0,
        "RUN_TAP_DECAP_INSERTION": 0,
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
        "RT_MAX_LAYER": "met5",
        "RT_CLOCK_MAX_LAYER": "met5",
        "DRT_MAX_LAYER": "met5",
        "RUN_PDN": False,
        "FP_PDN_ENABLE_RAILS": 0,
        "FP_PDN_ENABLE_GLOBAL_CONNECTIONS": 0,
        "FP_PDN_CORE_RING": 0,
        "FP_PDN_ENABLE_MACROS_GRID": 0,
        "FP_PDN_CHECK_NODES": 0,
        "GRT_MACRO_EXTENSION": 2,
        "PL_MACRO_HALO": "20 20",
        "PL_MACRO_CHANNEL": "60 60",
        "GRT_ALLOW_CONGESTION": True,
        "GRT_REPAIR_ANTENNAS": False,
        "DIODE_ON_PORTS": "none",
        "RUN_HEURISTIC_DIODE_INSERTION": 0,
        "LVS_CONNECT_BY_LABEL": 1,
        "LVS_INSERT_POWER_PINS": 0,
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": 0,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": 0,
        "DRT_OPT_ITERS": args.drt_opt_iters,
        "RUN_LVS": bool(args.run_lvs),
        "RUN_MAGIC": bool(args.run_magic),
        "RUN_MAGIC_DRC": bool(args.run_magic_drc),
        "RUN_SPEF_EXTRACTION": False,
    }
    if args.parent_power_mode == "special":
        hooks = "; ".join(
            f"{'u_l' + str(layer_idx) + '_t0' if args.networks == 1 else 'u_n' + str(net_idx) + '_l' + str(layer_idx) + '_t0'} "
            f"VPWR VGND {args.parent_vpwr_net} {args.parent_vgnd_net}"
            for net_idx in range(args.networks)
            for layer_idx in range(args.layers)
        )
        power_config = {
            "VDD_NETS": [args.parent_vpwr_net],
            "GND_NETS": [args.parent_vgnd_net],
        }
        power_config["FP_PDN_MACRO_HOOKS"] = hooks
        config.update(power_config)
    (work / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")

    print(f"Generated {design} with {args.networks} network(s) x {args.layers} layers in {work}")
    print(f"Macro size: {macro_w:.3f} x {macro_h:.3f} um")
    print(f"Die area: 0 0 {die_w:.3f} {die_h:.3f}")


if __name__ == "__main__":
    main()
