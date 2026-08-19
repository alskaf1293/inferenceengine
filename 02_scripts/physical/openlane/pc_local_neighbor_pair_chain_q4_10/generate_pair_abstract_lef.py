#!/usr/bin/env python3
"""Generate a parent-routing abstract LEF for the frozen two-macro pair."""

from __future__ import annotations

import argparse
from pathlib import Path


MACRO = "pc_local_neighbor_2macro_smoke"
WIDTH = 3700.0
HEIGHT = 3200.0
PIN_DEPTH = 10.0
PIN_HALF = 8.0
OBS_INSET = 20.0
GRID = 0.005


def expand_bus(name: str, width: int) -> list[str]:
    return [f"{name}[{idx}]" for idx in range(width)]


NORTH = (
    ["clk", "rst_n", "state_reset_i", "tick_i", "learn_enable_i"]
    + expand_bus("alpha_q_i", 14)
    + expand_bus("gamma_q_i", 14)
    + ["VPWR", "VGND"]
)
WEST = (
    ["load_x_0_i", "load_x_1_i", "load_network_i", "load_layer_i"]
    + expand_bus("load_index_i", 3)
    + expand_bus("load_value_q_i", 14)
)
EAST = expand_bus("tick_o", 2) + expand_bus("final_x_flat_q_o", 224)
SOUTH = expand_bus("active_edges_per_network_o", 64) + expand_bus(
    "logical_neurons_total_o", 64
)
ROUTE_EAST = expand_bus("tick_o", 2)
ROUTE_SOUTH: list[str] = []


def scalarize(name: str) -> str:
    return name.replace("[", "_").replace("]", "")


def pin_use(name: str) -> tuple[str, str]:
    if name == "VPWR":
        return "INOUT", "POWER"
    if name == "VGND":
        return "INOUT", "GROUND"
    if name in EAST or name in SOUTH or name.startswith("tick_o_"):
        return "OUTPUT", "SIGNAL"
    return "INPUT", "SIGNAL"


def snap(value: float) -> float:
    return round(value / GRID) * GRID


def snapped_rect(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
    return snap(x0), snap(y0), snap(x1), snap(y1)


def rect_for(side: str, index: int, count: int) -> tuple[str, tuple[float, float, float, float]]:
    if side in {"W", "E"}:
        pitch = HEIGHT / (count + 1)
        y = pitch * (index + 1)
        if side == "W":
            return "met4", snapped_rect(0.0, y - PIN_HALF, PIN_DEPTH, y + PIN_HALF)
        return "met4", snapped_rect(WIDTH - PIN_DEPTH, y - PIN_HALF, WIDTH, y + PIN_HALF)
    pitch = WIDTH / (count + 1)
    x = pitch * (index + 1)
    if side == "S":
        return "met5", snapped_rect(x - PIN_HALF, 0.0, x + PIN_HALF, PIN_DEPTH)
    return "met5", snapped_rect(x - PIN_HALF, HEIGHT - PIN_DEPTH, x + PIN_HALF, HEIGHT)


def emit_pin(lines: list[str], name: str, side: str, index: int, count: int) -> None:
    direction, use = pin_use(name)
    layer, (x0, y0, x1, y1) = rect_for(side, index, count)
    lines.extend(
        [
            f"  PIN {name}",
            f"    DIRECTION {direction} ;",
            f"    USE {use} ;",
            "    PORT",
            f"      LAYER {layer} ;",
            f"        RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;",
            "    END",
            f"  END {name}",
        ]
    )


def real_pin_blocks(root: Path) -> dict[str, list[str]]:
    src = (
        root.parents[3]
        / "artifacts/hardened/pc_local_neighbor_2macro_direct_q4_10/views/pc_local_neighbor_2macro_direct_q4_10.lef"
    )
    source_lines = src.read_text().splitlines()
    blocks: dict[str, list[str]] = {}
    idx = 0
    while idx < len(source_lines):
        line = source_lines[idx]
        if line.startswith("  PIN "):
            name = line.split()[1]
            block = [line]
            idx += 1
            while idx < len(source_lines):
                block.append(source_lines[idx])
                if source_lines[idx] == f"  END {name}":
                    break
                idx += 1
            blocks[name] = block
        idx += 1
    return blocks


def emit_real_geometry_route_pins(lines: list[str], root: Path, logical_pins: list[str]) -> None:
    blocks = real_pin_blocks(root)
    missing = [name for name in logical_pins if name not in blocks]
    if missing:
        raise SystemExit(f"real LEF missing route pins: {', '.join(missing)}")
    for logical in logical_pins:
        scalar = scalarize(logical)
        for line in blocks[logical]:
            if line == f"  PIN {logical}":
                lines.append(f"  PIN {scalar}")
            elif line == f"  END {logical}":
                lines.append(f"  END {scalar}")
            else:
                lines.append(line)


def liberty_pin(name: str) -> str:
    direction, _use = pin_use(name)
    lib_direction = {
        "INPUT": "input",
        "OUTPUT": "output",
        "INOUT": "inout",
    }[direction]
    return f'    pin ("{name}") {{ direction : {lib_direction}; capacitance : 0.001; }}'


def emit_route_blackbox(root: Path, pins: list[str]) -> None:
    lines = [
        "`default_nettype none",
        "",
        f"module {MACRO} (",
    ]
    for name in pins:
        direction, _use = pin_use(name)
        if direction == "OUTPUT":
            lines.append(f"    output wire          {name},")
        elif direction == "INOUT":
            lines.append(f"    inout  wire          {name},")
        else:
            lines.append(f"    input  wire          {name},")
    lines[-1] = lines[-1].rstrip(",")
    lines.extend([");", "endmodule", "", "`default_nettype wire", ""])
    (root / "pc_local_neighbor_2macro_smoke.parent_abstract.v").write_text(
        "\n".join(lines)
    )


def emit_route_liberty(root: Path, pins: list[str]) -> None:
    lines = [
        "library (pc_local_neighbor_2macro_smoke_parent_abstract) {",
        "  delay_model : table_lookup;",
        '  time_unit : "1ns";',
        '  voltage_unit : "1V";',
        '  current_unit : "1mA";',
        '  leakage_power_unit : "1nW";',
        '  pulling_resistance_unit : "1kohm";',
        "  capacitive_load_unit (1, pf);",
        "  input_threshold_pct_rise : 50.0;",
        "  input_threshold_pct_fall : 50.0;",
        "  output_threshold_pct_rise : 50.0;",
        "  output_threshold_pct_fall : 50.0;",
        "  slew_lower_threshold_pct_rise : 50.0;",
        "  slew_lower_threshold_pct_fall : 50.0;",
        "  slew_upper_threshold_pct_rise : 90.0;",
        "  slew_upper_threshold_pct_fall : 90.0;",
        "  nom_voltage : 1.8;",
        "  nom_temperature : 25.0;",
        "  nom_process : 1.0;",
        f'  cell ("{MACRO}") {{',
        "    area : 11840000.000;",
        "    cell_leakage_power : 0.0;",
    ]
    lines.extend(liberty_pin(name) for name in sorted(pins))
    lines.extend(["  }", "}", ""])
    (root / "pc_local_neighbor_2macro_smoke.parent_abstract.lib").write_text(
        "\n".join(lines)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--with-obs",
        action="store_true",
        help="Include a simple interior blockage. Default omits OBS for fast parent route smoke.",
    )
    parser.add_argument(
        "--full-pins",
        action="store_true",
        help="Emit all blackbox pins. Default emits only connected route-smoke pins.",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[4]
    root = repo / "physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10"
    out = root / "pc_local_neighbor_2macro_smoke.parent_abstract.lef"
    lines = [
        "VERSION 5.7 ;",
        "  NOWIREEXTENSIONATPIN ON ;",
        '  DIVIDERCHAR "/" ;',
        '  BUSBITCHARS "[]" ;',
        f"MACRO {MACRO}",
        "  CLASS BLOCK ;",
        f"  FOREIGN {MACRO} ;",
        "  ORIGIN 0.000 0.000 ;",
        f"  SIZE {WIDTH:.3f} BY {HEIGHT:.3f} ;",
    ]
    if args.full_pins:
        side_pins = (("N", NORTH), ("W", WEST), ("E", EAST), ("S", SOUTH))
        for side, pins in side_pins:
            for index, name in enumerate(pins):
                emit_pin(lines, name, side, index, len(pins))
    else:
        logical_route_pins = NORTH + WEST + ROUTE_EAST
        emit_real_geometry_route_pins(lines, root, logical_route_pins)
        side_pins = (("ROUTE", [scalarize(name) for name in logical_route_pins]),)
    if args.with_obs:
        lines.extend(
            [
                "  OBS",
                "    LAYER met1 ;",
                f"      RECT {OBS_INSET:.3f} {OBS_INSET:.3f} {WIDTH - OBS_INSET:.3f} {HEIGHT - OBS_INSET:.3f} ;",
                "    LAYER met2 ;",
                f"      RECT {OBS_INSET:.3f} {OBS_INSET:.3f} {WIDTH - OBS_INSET:.3f} {HEIGHT - OBS_INSET:.3f} ;",
                "    LAYER met3 ;",
                f"      RECT {OBS_INSET:.3f} {OBS_INSET:.3f} {WIDTH - OBS_INSET:.3f} {HEIGHT - OBS_INSET:.3f} ;",
                "    LAYER met4 ;",
                f"      RECT {OBS_INSET:.3f} {OBS_INSET:.3f} {WIDTH - OBS_INSET:.3f} {HEIGHT - OBS_INSET:.3f} ;",
                "    LAYER met5 ;",
                f"      RECT {OBS_INSET:.3f} {OBS_INSET:.3f} {WIDTH - OBS_INSET:.3f} {HEIGHT - OBS_INSET:.3f} ;",
                "  END",
            ]
        )
    lines.extend([f"END {MACRO}", "END LIBRARY", ""])
    out.write_text("\n".join(lines))
    if not args.full_pins:
        route_pins = [name for _side, pins in side_pins for name in pins]
        emit_route_blackbox(root, route_pins)
        emit_route_liberty(root, route_pins)
    print(out)


if __name__ == "__main__":
    main()
