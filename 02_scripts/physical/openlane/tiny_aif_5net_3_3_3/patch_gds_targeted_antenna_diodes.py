#!/usr/bin/env python3
"""Patch the final GDS with targeted antenna diode instances and LI1 stubs."""

from __future__ import annotations

import argparse

import pya


TARGETS = (
    # net, sink_inst, diode_x, diode_y, orient, existing_li1_x, existing_li1_y, count
    ("net10", "wire9", 43715180, 7202560, "S", 43714950, 7204090, 1),
    ("net22", "wire21", 6284060, 995520, "S", 6283830, 997390, 6),
    ("net32", "wire31", 29072460, 15436000, "N", 29063490, 15436850, 1),
    ("net37", "wire36", 23180780, 14802240, "FS", 23171810, 14803770, 6),
    ("net43", "wire42", 54284140, 995520, "S", 54283910, 997390, 6),
    ("net48", "wire47", 50948680, 7202560, "FS", 50939710, 7204090, 1),
    ("net50", "wire49", 47100320, 6261440, "FS", 47091350, 6265200, 3),
)

DIODE_CELL = "sky130_fd_sc_hd__diode_2"
DIODE_WIDTH_DBU = 920
DIODE_HEIGHT_DBU = 2720
DIODE_PIN_LEFT_DBU = 85
DIODE_PIN_RIGHT_DBU = 835
DIODE_PIN_BOTTOM_DBU = 255
DIODE_PIN_TOP_DBU = 2465
DIODE_PIN_CENTER_X_DBU = (DIODE_PIN_LEFT_DBU + DIODE_PIN_RIGHT_DBU) // 2
DIODE_PIN_CENTER_Y_DBU = (DIODE_PIN_BOTTOM_DBU + DIODE_PIN_TOP_DBU) // 2
LI1_ROUTE_WIDTH_DBU = 180


def expanded_targets() -> list[tuple[str, str, int, int, str, int, int, int]]:
    out = []
    for net, sink, x, y, orient, stub_x, stub_y, count in TARGETS:
        for idx in range(count):
            out.append((net, sink, x + idx * DIODE_WIDTH_DBU, y, orient, stub_x, stub_y, idx))
    return out


def trans_for_def_orient(orient: str, x: int, y: int) -> pya.Trans:
    if orient == "N":
        return pya.Trans(pya.Trans.R0, x, y)
    if orient == "S":
        return pya.Trans(pya.Trans.R180, x + DIODE_WIDTH_DBU, y + DIODE_HEIGHT_DBU)
    if orient == "FN":
        return pya.Trans(pya.Trans.M90, x + DIODE_WIDTH_DBU, y)
    if orient == "FS":
        return pya.Trans(pya.Trans.M0, x, y + DIODE_HEIGHT_DBU)
    raise SystemExit(f"Unsupported DEF orientation for diode patch: {orient}")


def add_li1_l_stub(region: pya.Region, route_x: int, route_y: int, diode_x: int, diode_y: int) -> None:
    half = LI1_ROUTE_WIDTH_DBU // 2
    pin_x = diode_x + DIODE_PIN_CENTER_X_DBU
    pin_y = diode_y + DIODE_PIN_CENTER_Y_DBU
    left, right = sorted((route_x, pin_x))
    bottom, top = sorted((route_y, pin_y))
    region.insert(pya.Box(left, route_y - half, right, route_y + half))
    region.insert(pya.Box(pin_x - half, bottom, pin_x + half, top))


def reachable_cell_indices(cell: pya.Cell) -> set[int]:
    seen: set[int] = set()

    def visit(current: pya.Cell) -> None:
        idx = current.cell_index()
        if idx in seen:
            return
        seen.add(idx)
        for child_idx in current.each_child_cell():
            visit(current.layout().cell(child_idx))

    visit(cell)
    return seen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-gds", required=True)
    parser.add_argument("--stdcell-gds", required=True)
    parser.add_argument("--output-gds", required=True)
    parser.add_argument("--top-cell", default="tiny_aif_5net_3_3_3_macro_array")
    parser.add_argument("--skip-li1-stubs", action="store_true")
    args = parser.parse_args()

    layout = pya.Layout()
    layout.read(args.input_gds)
    layout.read(args.stdcell_gds)

    top = layout.cell(args.top_cell)
    if top is None:
        raise SystemExit(f"Missing top cell {args.top_cell}")
    diode = layout.cell(DIODE_CELL)
    if diode is None:
        raise SystemExit(f"Missing diode cell {DIODE_CELL}")

    li1 = layout.find_layer(pya.LayerInfo(67, 20))
    if li1 < 0:
        li1 = layout.insert_layer(pya.LayerInfo(67, 20))

    inserted = 0
    li1_stubs = pya.Region()
    for _net, _sink, x, y, orient, stub_x, stub_y, _idx in expanded_targets():
        top.insert(pya.CellInstArray(diode.cell_index(), trans_for_def_orient(orient, x, y)))
        if not args.skip_li1_stubs:
            add_li1_l_stub(li1_stubs, stub_x, stub_y, x, y)
        inserted += 1
    if not args.skip_li1_stubs:
        top.shapes(li1).insert(li1_stubs.merged())

    keep = reachable_cell_indices(top)
    for cell in list(layout.each_cell()):
        if cell.cell_index() not in keep:
            layout.delete_cell(cell.cell_index())

    layout.write(args.output_gds)
    print(args.output_gds)
    print(f"inserted_diodes {inserted}")
    print(f"li1_stub_width_dbu {LI1_ROUTE_WIDTH_DBU}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
