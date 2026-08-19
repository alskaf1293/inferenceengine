#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import klayout.db as db


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gds", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    ly = db.Layout()
    ly.read(str(args.gds))
    top = ly.top_cell()
    dbu = ly.dbu

    lines = []
    lines.append(f"top {top.name}")
    lines.append(f"dbu {dbu}")
    lines.append(f"bbox_um {top.bbox().width() * dbu:.3f} {top.bbox().height() * dbu:.3f}")
    lines.append(f"cells {ly.cells()}")
    lines.append("")
    lines.append("cells:")
    for cell in ly.each_cell():
        shape_count = sum(cell.shapes(li).size() for li in ly.layer_indexes())
        inst_count = sum(1 for _ in cell.each_inst())
        lines.append(f"  {cell.name} shapes={shape_count} insts={inst_count} bbox_um={cell.bbox().width()*dbu:.3f}x{cell.bbox().height()*dbu:.3f}")
    lines.append("")
    lines.append("layers:")
    for li in sorted(ly.layer_indexes(), key=lambda idx: (ly.get_info(idx).layer, ly.get_info(idx).datatype)):
        info = ly.get_info(li)
        count = 0
        big = 0
        sample_boxes = []
        for item in top.begin_shapes_rec(li):
            shape = item.shape() if hasattr(item, "shape") else item
            count += 1
            box = shape.bbox()
            w = box.width() * dbu
            h = box.height() * dbu
            if w > 1000 or h > 1000:
                big += 1
                if len(sample_boxes) < 5:
                    sample_boxes.append(f"{w:.1f}x{h:.1f}")
        if count:
            samples = ", ".join(sample_boxes)
            lines.append(f"  {info.layer}/{info.datatype}: count={count} big={big} samples={samples}")

    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
