#!/usr/bin/env python3
"""Drop parent macro layer 68/4 and 69/4 block-style shapes."""

from __future__ import annotations

import argparse

import pya


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-gds", required=True)
    parser.add_argument("--output-gds", required=True)
    parser.add_argument(
        "--parent-cell",
        default="tiny_network_layers_3_3_3_mortality_serial32_parent_clean",
    )
    args = parser.parse_args()

    layout = pya.Layout()
    layout.read(args.input_gds)
    cell = layout.cell(args.parent_cell)
    if cell is None:
        raise SystemExit(f"Missing parent cell {args.parent_cell}")

    cleared = []
    for li in layout.layer_indices():
        info = layout.get_info(li)
        if info.layer in (68, 69) and info.datatype == 4:
            n = cell.shapes(li).size()
            if n:
                cell.shapes(li).clear()
                cleared.append((info.layer, info.datatype, n))

    layout.write(args.output_gds)
    print(args.output_gds)
    for item in cleared:
        print(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
