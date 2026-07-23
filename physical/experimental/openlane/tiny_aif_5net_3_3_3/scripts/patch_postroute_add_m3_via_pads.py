#!/usr/bin/env python3
"""Add local met3 pads at bridge M2/M3 vias instead of deleting the vias."""

from __future__ import annotations

import argparse

import pya


DEFAULT_COORDS = (
    (67199330, 16218340),
    (95982450, 10456020),
    (95983830, 2857020),
    (6157330, 21469980),
    (9644130, 17757180),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-gds", required=True)
    parser.add_argument("--output-gds", required=True)
    parser.add_argument("--top-cell", default="tiny_aif_5net_3_3_3_macro_array")
    parser.add_argument("--half-size-dbu", type=int, default=400)
    args = parser.parse_args()

    layout = pya.Layout()
    layout.read(args.input_gds)
    top = layout.cell(args.top_cell)
    if top is None:
        raise SystemExit(f"Missing top cell {args.top_cell}")

    met3_li = layout.find_layer(pya.LayerInfo(70, 20))
    if met3_li < 0:
        met3_li = layout.insert_layer(pya.LayerInfo(70, 20))

    for x, y in DEFAULT_COORDS:
        top.shapes(met3_li).insert(
            pya.Box(
                x - args.half_size_dbu,
                y - args.half_size_dbu,
                x + args.half_size_dbu,
                y + args.half_size_dbu,
            )
        )

    layout.write(args.output_gds)
    print(args.output_gds)
    print(f"added_pads {len(DEFAULT_COORDS)}")
    print(f"half_size_dbu {args.half_size_dbu}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
