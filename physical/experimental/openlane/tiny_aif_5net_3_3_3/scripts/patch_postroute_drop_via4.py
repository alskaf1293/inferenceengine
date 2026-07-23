#!/usr/bin/env python3
"""Drop orphaned via4 cuts from generated via5/6 cells in a patched GDS.

This is a post-route DRC cleanup helper for the five-network {3,3,3} AIF
candidate. It intentionally edits only GDS layer 71 datatype 44 inside
generated VIA_via5_6* cells.
"""

import argparse

import pya


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-gds", required=True)
    parser.add_argument("--output-gds", required=True)
    parser.add_argument("--cell-prefix", default="VIA_via5_6")
    args = parser.parse_args()

    layout = pya.Layout()
    layout.read(args.input_gds)

    via4_li = None
    for li in layout.layer_indices():
        info = layout.get_info(li)
        if info.layer == 71 and info.datatype == 44:
            via4_li = li
            break

    if via4_li is None:
        raise SystemExit("No via4 layer 71/44 found in input GDS")

    cleared = []
    for cell in layout.each_cell():
        if not cell.name.startswith(args.cell_prefix):
            continue
        count = cell.shapes(via4_li).size()
        if count:
            cell.shapes(via4_li).clear()
            cleared.append((cell.name, count))

    layout.write(args.output_gds)
    print(args.output_gds)
    for name, count in cleared:
        print(f"cleared {count} via4 shapes from {name}")
    print(f"cleared_cells {len(cleared)}")


if __name__ == "__main__":
    main()
