#!/usr/bin/env python3
"""Generate a five-network PC inference engine from frozen K8 chain macros."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


CHAIN = "pc_k8_layer_chain4_q4_10"
DEFAULT_CHAIN_RUN = Path(
    "/tmp/ol_pc_k8_layer_chain_q4_10_l4_fullsignoff_contract/"
    "runs/pc_k8_layer_chain_q4_10_l4_fullsignoff_contract"
)


def must_file(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"missing {label}: {path}")
    return path


def read_lef_size(path: Path) -> tuple[float, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(
        rf"MACRO\s+{re.escape(CHAIN)}.*?SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;",
        text,
        flags=re.S,
    )
    if not match:
        raise SystemExit(f"could not read {CHAIN} SIZE from {path}")
    return float(match.group(1)), float(match.group(2))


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


def write_chain_blackbox(path: Path, *, omit_supply_ports: bool) -> None:
    supplies = ""
    if not omit_supply_ports:
        supplies = """    input  wire        VPWR,
    input  wire        VGND,
"""
    path.write_text(
        f"""`timescale 1ns/1ps

(* blackbox *)
module {CHAIN} (
{supplies.rstrip()}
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
    output wire [7:0]  tx_index_o
);
endmodule
""",
        encoding="ascii",
    )


def write_chain_parent_lef(path: Path, *, width: float, height: float, pin_layer: str, omit_supply_ports: bool) -> None:
    west = [("rx_valid_i", "INPUT", "SIGNAL")]
    east = [("tx_valid_o", "OUTPUT", "SIGNAL"), ("tx_ready_i", "INPUT", "SIGNAL")]
    south = []
    if not omit_supply_ports:
        south.extend([("VPWR", "INPUT", "SIGNAL"), ("VGND", "INPUT", "SIGNAL")])
    south.extend([("clk", "INPUT", "SIGNAL"), ("rst_n", "INPUT", "SIGNAL")])
    north = [("rx_ready_o", "OUTPUT", "SIGNAL")]
    for name, bits, direction in (
        ("rx_data_i", 16, "INPUT"),
        ("rx_kind_i", 4, "INPUT"),
        ("rx_index_i", 8, "INPUT"),
        ("tx_data_o", 16, "OUTPUT"),
        ("tx_kind_o", 4, "OUTPUT"),
        ("tx_index_o", 8, "OUTPUT"),
    ):
        target = west if name.startswith("rx_") else east
        for bit in range(bits):
            target.append((f"{name}[{bit}]", direction, "SIGNAL"))

    lines = [
        "VERSION 5.7 ;",
        "  NOWIREEXTENSIONATPIN ON ;",
        '  DIVIDERCHAR "/" ;',
        '  BUSBITCHARS "[]" ;',
        f"MACRO {CHAIN}",
        "  CLASS BLOCK ;",
        f"  FOREIGN {CHAIN} ;",
        "  ORIGIN 0.000 0.000 ;",
        f"  SIZE {width:.3f} BY {height:.3f} ;",
    ]
    pin = 2.0
    edge = 1.0
    for pins, side in ((west, "W"), (east, "E")):
        step = height / (len(pins) + 1)
        for idx, (name, direction, use) in enumerate(pins, start=1):
            y = idx * step
            rect = (edge, y - pin / 2, edge + pin, y + pin / 2) if side == "W" else (width - edge - pin, y - pin / 2, width - edge, y + pin / 2)
            add_pin(lines, name, direction, use, pin_layer, rect)
    for pins, side in ((south, "S"), (north, "N")):
        step = width / (len(pins) + 1)
        for idx, (name, direction, use) in enumerate(pins, start=1):
            x = idx * step
            rect = (x - pin / 2, edge, x + pin / 2, edge + pin) if side == "S" else (x - pin / 2, height - edge - pin, x + pin / 2, height - edge)
            add_pin(lines, name, direction, use, pin_layer, rect)
    inset = 5.0
    lines.append("  OBS")
    for layer in ("met1", "met2", "met3", "met4", "met5"):
        lines.extend([f"      LAYER {layer} ;", f"        RECT {inset:.3f} {inset:.3f} {width - inset:.3f} {height - inset:.3f} ;"])
    lines.append("  END")
    lines.extend([f"END {CHAIN}", "END LIBRARY", ""])
    path.write_text("\n".join(lines), encoding="ascii")


def write_dummy_lib(path: Path, *, omit_supply_ports: bool) -> None:
    scalar_pins = []
    if not omit_supply_ports:
        scalar_pins.extend([("VPWR", "input"), ("VGND", "input")])
    scalar_pins.extend(
        [
            ("clk", "input"),
            ("rst_n", "input"),
            ("rx_valid_i", "input"),
            ("rx_ready_o", "output"),
            ("tx_valid_o", "output"),
            ("tx_ready_i", "input"),
        ]
    )
    buses = [
        ("rx_data_i", 16, 15, 0, "input"),
        ("rx_index_i", 8, 7, 0, "input"),
        ("rx_kind_i", 4, 3, 0, "input"),
        ("tx_data_o", 16, 15, 0, "output"),
        ("tx_index_o", 8, 7, 0, "output"),
        ("tx_kind_o", 4, 3, 0, "output"),
    ]
    output_timing = """      timing() {
        related_pin : "clk";
        timing_type : rising_edge;
        cell_rise(template_1) { values("0.001,0.001,0.001,0.001,0.001,0.001,0.001"); }
        rise_transition(template_1) { values("0.001,0.001,0.001,0.001,0.001,0.001,0.001"); }
        cell_fall(template_1) { values("0.001,0.001,0.001,0.001,0.001,0.001,0.001"); }
        fall_transition(template_1) { values("0.001,0.001,0.001,0.001,0.001,0.001,0.001"); }
      }"""

    def pin_block(name: str, direction: str, indent: str = "    ") -> str:
        timing = ""
        if direction == "output":
            timing = "\n" + "\n".join(f"{indent}{line}" for line in output_timing.splitlines())
        return f"""{indent}pin("{name}") {{
{indent}  direction : {direction};
{indent}  capacitance : 0.0000;{timing}
{indent}}}"""

    type_blocks = "\n".join(
        f"""  type ("{name}") {{
    base_type : array;
    data_type : bit;
    bit_width : {width};
    bit_from : {bit_from};
    bit_to : {bit_to};
  }}"""
        for name, width, bit_from, bit_to, _direction in buses
    )
    scalar_blocks = "\n".join(
        pin_block(name, direction)
        for name, direction in scalar_pins
    )
    bus_blocks = []
    for name, _width, bit_from, bit_to, direction in buses:
        step = -1 if bit_from >= bit_to else 1
        bit_blocks = "\n".join(
            pin_block(f"{name}[{bit}]", direction, indent="      ")
            for bit in range(bit_from, bit_to + step, step)
        )
        bus_blocks.append(
            f"""    bus("{name}") {{
      bus_type : {name};
      direction : {direction};
      capacitance : 0.0000;
{bit_blocks}
    }}"""
        )
    pin_blocks = "\n".join([scalar_blocks] + bus_blocks)
    template = """  lu_table_template(template_1) {
    variable_1 : total_output_net_capacitance;
    index_1 ("0.00050,  0.00159,  0.00506,  0.01608,  0.05115,  0.16265,  0.51728");
  }"""
    path.write_text(
        f"""library ({CHAIN}) {{
  comment : "";
  delay_model : table_lookup;
  simulation : false;
  capacitive_load_unit (1,pF);
  leakage_power_unit : 1pW;
  current_unit : "1A";
  pulling_resistance_unit : "1kohm";
  time_unit : "1ns";
  voltage_unit : "1v";
  library_features(report_delay_calculation);
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  slew_lower_threshold_pct_rise : 20;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_upper_threshold_pct_fall : 80;
  slew_derate_from_library : 1.0;
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.80;
{template}
{type_blocks}
  cell ("{CHAIN}") {{
{pin_blocks}
  }}
}}
""",
        encoding="ascii",
    )


def write_top(
    path: Path,
    *,
    design: str,
    networks: int,
    boundary_mode: str,
    parent_vpwr_net: str,
    parent_vgnd_net: str,
    omit_supply_ports: bool,
    omit_top_supply_ports: bool,
    split_control_ports: bool,
) -> None:
    boundary_lines: list[str] = []
    control_lines: list[str] = []
    if split_control_ports:
        for idx in range(networks):
            control_lines.extend(
                [
                    f"    input  wire        n{idx}_clk,",
                    f"    input  wire        n{idx}_rst_n,",
                ]
            )
        control_lines[-1] = control_lines[-1].rstrip(",")
    if boundary_mode == "external":
        if control_lines:
            control_lines[-1] = control_lines[-1] + ","
        for idx in range(networks):
            boundary_lines.extend(
                [
                    f"    input  wire        n{idx}_rx_valid_i,",
                    f"    output wire        n{idx}_rx_ready_o,",
                    f"    input  wire [15:0] n{idx}_rx_data_i,",
                    f"    input  wire [3:0]  n{idx}_rx_kind_i,",
                    f"    input  wire [7:0]  n{idx}_rx_index_i,",
                    f"    output wire        n{idx}_tx_valid_o,",
                    f"    input  wire        n{idx}_tx_ready_i,",
                    f"    output wire [15:0] n{idx}_tx_data_o,",
                    f"    output wire [3:0]  n{idx}_tx_kind_o,",
                    f"    output wire [7:0]  n{idx}_tx_index_o,",
                ]
            )
        boundary_lines[-1] = boundary_lines[-1].rstrip(",")

    instances: list[str] = []
    internal_wires: list[str] = []
    for idx in range(networks):
        supplies = ""
        if not omit_supply_ports:
            supplies = f"    .VPWR({parent_vpwr_net}),\n    .VGND({parent_vgnd_net}),\n"
        clk = f"n{idx}_clk" if split_control_ports else "clk"
        rst_n = f"n{idx}_rst_n" if split_control_ports else "rst_n"
        if boundary_mode == "external":
            rx_valid = f"n{idx}_rx_valid_i"
            rx_ready = f"n{idx}_rx_ready_o"
            rx_data = f"n{idx}_rx_data_i"
            rx_kind = f"n{idx}_rx_kind_i"
            rx_index = f"n{idx}_rx_index_i"
            tx_valid = f"n{idx}_tx_valid_o"
            tx_ready = f"n{idx}_tx_ready_i"
            tx_data = f"n{idx}_tx_data_o"
            tx_kind = f"n{idx}_tx_kind_o"
            tx_index = f"n{idx}_tx_index_o"
        else:
            rx_valid = ""
            rx_ready = ""
            rx_data = ""
            rx_kind = ""
            rx_index = ""
            tx_valid = ""
            tx_ready = ""
            tx_data = ""
            tx_kind = ""
            tx_index = ""
        instances.append(
            f"""  (* keep_hierarchy = "yes", keep = "true" *) {CHAIN} u_net{idx} (
{supplies}    .clk({clk}),
    .rst_n({rst_n}),
    .rx_valid_i({rx_valid}),
    .rx_ready_o({rx_ready}),
    .rx_data_i({rx_data}),
    .rx_kind_i({rx_kind}),
    .rx_index_i({rx_index}),
    .tx_valid_o({tx_valid}),
    .tx_ready_i({tx_ready}),
    .tx_data_o({tx_data}),
    .tx_kind_o({tx_kind}),
    .tx_index_o({tx_index})
  );"""
        )

    top_ports: list[str] = []
    if not omit_top_supply_ports:
        top_ports.extend(
            [
                f"    input  wire        {parent_vpwr_net}",
                f"    input  wire        {parent_vgnd_net}",
            ]
        )
    if not split_control_ports:
        top_ports.extend(
            [
                "    input  wire        clk",
                "    input  wire        rst_n",
            ]
        )
    top_ports.extend(line.rstrip(",") for line in control_lines + boundary_lines)
    path.write_text(
        f"""`timescale 1ns/1ps

// Generated inference engine shell: independent four-layer K8 PC networks.
module {design} (
{("," + chr(10)).join(top_ports)}
);
{chr(10).join(internal_wires)}
{chr(10).join(instances)}
endmodule
""",
        encoding="ascii",
    )


def write_macro_placement(path: Path, *, networks: int, margin_x: float, margin_y: float, spacing_y: float, chain_h: float) -> None:
    lines = []
    for idx in range(networks):
        y = margin_y + idx * (chain_h + spacing_y)
        lines.append(f"u_net{idx} {margin_x:.3f} {y:.3f} N")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_pin_order(
    path: Path,
    *,
    networks: int,
    boundary_mode: str,
    parent_vpwr_net: str,
    parent_vgnd_net: str,
    omit_top_supply_ports: bool,
    split_control_ports: bool,
) -> None:
    if boundary_mode == "core":
        supplies = ""
        if not omit_top_supply_ports:
            supplies = f"{parent_vpwr_net}\n{parent_vgnd_net}\n"
        controls = "clk\nrst_n\n"
        if split_control_ports:
            controls = "".join(f"n{idx}_clk\nn{idx}_rst_n\n" for idx in range(networks))
        path.write_text(
            f"""#W
@min_distance=2.0
{supplies}{controls}
""",
            encoding="ascii",
        )
        return
    west = "\n".join(f"n{idx}_rx_valid_i\nn{idx}_rx_data_i.*\nn{idx}_rx_kind_i.*\nn{idx}_rx_index_i.*" for idx in range(networks))
    east = "\n".join(f"n{idx}_tx_valid_o\nn{idx}_tx_ready_i\nn{idx}_tx_data_o.*\nn{idx}_tx_kind_o.*\nn{idx}_tx_index_o.*" for idx in range(networks))
    north = "\n".join(f"n{idx}_rx_ready_o" for idx in range(networks))
    path.write_text(
        f"""#S
@min_distance=2.0
{parent_vpwr_net}
{parent_vgnd_net}
clk
rst_n

#W
@min_distance=2.0
{west}

#E
@min_distance=2.0
{east}

#N
@min_distance=2.0
{north}
""",
        encoding="ascii",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--networks", type=int, default=5)
    parser.add_argument("--boundary-mode", choices=["external", "core"], default="external")
    parser.add_argument("--design-name", default=None)
    parser.add_argument("--chain-run", type=Path, default=DEFAULT_CHAIN_RUN)
    parser.add_argument("--chain-lef", type=Path, default=None)
    parser.add_argument("--chain-gds", type=Path, default=None)
    parser.add_argument("--margin-x", type=float, default=250.0)
    parser.add_argument("--margin-y", type=float, default=250.0)
    parser.add_argument("--spacing-y", type=float, default=500.0)
    parser.add_argument("--right-margin", type=float, default=250.0)
    parser.add_argument("--top-margin", type=float, default=250.0)
    parser.add_argument("--core-margin", type=float, default=90.0)
    parser.add_argument("--pin-layer", default="met5")
    parser.add_argument("--drt-opt-iters", type=int, default=24)
    parser.add_argument("--include-chain-gds", action="store_true")
    parser.add_argument("--omit-supply-ports", action="store_true")
    parser.add_argument("--omit-top-supply-ports", action="store_true")
    parser.add_argument("--split-control-ports", action="store_true")
    parser.add_argument("--parent-vpwr-net", default="VPWR")
    parser.add_argument("--parent-vgnd-net", default="VGND")
    parser.add_argument("--run-lvs", action="store_true")
    parser.add_argument("--run-magic", action="store_true")
    parser.add_argument("--run-magic-drc", action="store_true")
    args = parser.parse_args()

    if args.networks < 1:
        raise SystemExit("--networks must be >= 1")

    chain_lef = must_file(args.chain_lef or args.chain_run / "results" / "signoff" / f"{CHAIN}.lef", "chain LEF")
    chain_gds = must_file(args.chain_gds or args.chain_run / "results" / "signoff" / f"{CHAIN}.gds", "chain GDS")
    chain_w, chain_h = read_lef_size(chain_lef)
    design = args.design_name or f"pc_k8_inference_engine{args.networks}x4_q4_10"

    work = args.work_dir
    if work.exists():
        shutil.rmtree(work)
    (work / "src").mkdir(parents=True)

    top_sv = work / "src" / f"{design}.sv"
    blackbox_v = work / "src" / f"{CHAIN}_blackbox.v"
    parent_lef = work / f"{CHAIN}.parent.lef"
    dummy_lib = work / f"{CHAIN}.parent.lib"
    write_top(
        top_sv,
        design=design,
        networks=args.networks,
        boundary_mode=args.boundary_mode,
        parent_vpwr_net=args.parent_vpwr_net,
        parent_vgnd_net=args.parent_vgnd_net,
        omit_supply_ports=args.omit_supply_ports,
        omit_top_supply_ports=args.omit_top_supply_ports,
        split_control_ports=args.split_control_ports,
    )
    write_chain_blackbox(blackbox_v, omit_supply_ports=args.omit_supply_ports)
    write_chain_parent_lef(parent_lef, width=chain_w, height=chain_h, pin_layer=args.pin_layer, omit_supply_ports=args.omit_supply_ports)
    write_dummy_lib(dummy_lib, omit_supply_ports=args.omit_supply_ports)
    write_macro_placement(work / "macro_placement.cfg", networks=args.networks, margin_x=args.margin_x, margin_y=args.margin_y, spacing_y=args.spacing_y, chain_h=chain_h)
    write_pin_order(
        work / "pin_order.cfg",
        networks=args.networks,
        boundary_mode=args.boundary_mode,
        parent_vpwr_net=args.parent_vpwr_net,
        parent_vgnd_net=args.parent_vgnd_net,
        omit_top_supply_ports=args.omit_top_supply_ports,
        split_control_ports=args.split_control_ports,
    )

    die_w = args.margin_x + chain_w + args.right_margin
    die_h = args.margin_y + args.networks * chain_h + (args.networks - 1) * args.spacing_y + args.top_margin
    core = (args.core_margin, args.core_margin, die_w - args.core_margin, die_h - args.core_margin)
    config = {
        "DESIGN_NAME": design,
        "VERILOG_FILES": [str(top_sv)],
        "VERILOG_FILES_BLACKBOX": [str(blackbox_v)],
        "EXTRA_LEFS": [str(parent_lef)],
        "EXTRA_LIBS": [str(dummy_lib)],
        "EXTRA_GDS_FILES": [str(chain_gds)] if args.include_chain_gds else [],
        "MACRO_PLACEMENT_CFG": str(work / "macro_placement.cfg"),
        "FP_PIN_ORDER_CFG": str(work / "pin_order.cfg"),
        "DESIGN_IS_CORE": False,
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": 100.0,
        "FP_IO_HLAYER": "met5",
        "FP_IO_VLAYER": "met4",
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
        "RT_MIN_LAYER": "met3",
        "RT_CLOCK_MAX_LAYER": "met5",
        "RT_CLOCK_MIN_LAYER": "met3",
        "DRT_MIN_LAYER": "met3",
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
        "VDD_NETS": [args.parent_vpwr_net],
        "GND_NETS": [args.parent_vgnd_net],
    }
    if not args.omit_supply_ports:
        config["FP_PDN_MACRO_HOOKS"] = "; ".join(
            f"u_net{idx} VPWR VGND {args.parent_vpwr_net} {args.parent_vgnd_net}"
            for idx in range(args.networks)
        )
    (work / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (work / "README.generated.md").write_text(
        f"""# Generated K8 Inference Engine

- Networks: {args.networks}
- Boundary mode: `{args.boundary_mode}`
- Network primitive: `{CHAIN}` four-layer K8 PC chain
- Chain LEF: `{parent_lef}`
- Chain GDS: `{chain_gds}`
- Separate networks do not share arithmetic, state, or PC update logic.
- This is a stitching parent. Neuron/layer optimizations should happen inside
  the `{CHAIN}` primitive and then be reused here.
""",
        encoding="ascii",
    )

    print(f"Generated {design} with {args.networks} four-layer networks in {work}")
    print(f"Chain macro size: {chain_w:.3f} x {chain_h:.3f} um")
    print(f"Die area: 0 0 {die_w:.3f} {die_h:.3f}")


if __name__ == "__main__":
    main()
