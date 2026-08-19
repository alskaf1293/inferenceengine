#!/usr/bin/env python3
"""Export a browser-viewable SVG from selected layers of a GDS file."""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import klayout.db as db


LAYER_STYLES = [
    (64, 20, "#ef4444", "implant"),
    (65, 20, "#8b5cf6", "diff"),
    (66, 20, "#2dd4bf", "poly"),
    (66, 44, "#14b8a6", "poly contacts"),
    (67, 20, "#d4d4d8", "locali"),
    (67, 44, "#a1a1aa", "locali cuts"),
    (68, 20, "#f97316", "metal1"),
    (68, 44, "#fb923c", "via1"),
    (69, 20, "#22c55e", "metal2"),
    (69, 44, "#86efac", "via2"),
    (70, 20, "#38bdf8", "metal3"),
    (71, 20, "#facc15", "metal4"),
    (72, 20, "#e879f9", "metal5"),
]


def transform_point(point: db.Point, bbox: db.Box, ox: float, oy: float, chip_h: float, scale: float) -> str:
    x = ox + (point.x - bbox.left) * scale
    y = oy + chip_h - (point.y - bbox.bottom) * scale
    return f"{x:.2f},{y:.2f}"


def shape_polygon(shape: db.Shape):
    if shape.is_box():
        return db.Polygon(shape.box)
    if shape.is_path():
        return shape.path.polygon()
    if shape.is_polygon():
        return shape.polygon
    return None


def iterator_shape(item):
    return item.shape() if hasattr(item, "shape") else item


def iterator_transform(item):
    if hasattr(item, "itrans"):
        return item.itrans()
    if hasattr(item, "trans"):
        return item.trans()
    return db.ICplxTrans()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gds", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-shapes", type=int, default=350_000)
    parser.add_argument("--width", type=int, default=2200)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--window-um", help="x0,y0,x1,y1 crop in microns")
    parser.add_argument("--max-big-dim-um", type=float, default=100000.0)
    args = parser.parse_args()

    layout = db.Layout()
    layout.read(str(args.gds))
    top = layout.top_cell()
    if top is None:
        raise SystemExit("GDS has no top cell")

    bbox = top.bbox()
    title_extra = "full chip"
    if args.window_um:
        wx0, wy0, wx1, wy1 = [float(v.strip()) for v in args.window_um.split(",")]
        bbox = db.Box(
            int(round(wx0 / layout.dbu)),
            int(round(wy0 / layout.dbu)),
            int(round(wx1 / layout.dbu)),
            int(round(wy1 / layout.dbu)),
        )
        title_extra = f"window {wx0:g},{wy0:g} to {wx1:g},{wy1:g} um"
    width = float(args.width)
    height = float(args.height)
    margin = 44.0
    scale = min((width - 2 * margin) / bbox.width(), (height - 2 * margin - 52) / bbox.height())
    chip_w = bbox.width() * scale
    chip_h = bbox.height() * scale
    ox = (width - chip_w) / 2
    oy = 72.0

    layer_indexes = {}
    for li in layout.layer_indexes():
        info = layout.get_info(li)
        layer_indexes.setdefault(info.layer, []).append((li, info.datatype))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    counts = []

    with args.out.open("w") as f:
        f.write(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{args.width}" height="{args.height}" '
            f'viewBox="0 0 {args.width} {args.height}">\n'
        )
        f.write('<rect width="100%" height="100%" fill="#030712"/>\n')
        f.write(
            f'<text x="{ox:.2f}" y="30" fill="#f9fafb" font-family="Arial" '
            f'font-size="22" font-weight="700">Final GDS detail: {html.escape(top.name)}</text>\n'
        )
        f.write(
            f'<text x="{ox:.2f}" y="52" fill="#9ca3af" font-family="Arial" font-size="13">'
            f'{bbox.width() * layout.dbu:.3f} x {bbox.height() * layout.dbu:.3f} um, '
            f'flattened recursive polygon view, {html.escape(title_extra)}</text>\n'
        )
        f.write(
            f'<rect x="{ox:.2f}" y="{oy:.2f}" width="{chip_w:.2f}" height="{chip_h:.2f}" '
            'fill="#111827" stroke="#e5e7eb" stroke-width="1"/>\n'
        )

        for layer_num, datatype, color, name in LAYER_STYLES:
            if total >= args.max_shapes:
                break
            count = 0
            candidates = layer_indexes.get(layer_num, [])
            if datatype is not None:
                candidates = [candidate for candidate in candidates if candidate[1] == datatype]
            if not candidates:
                continue
            f.write(f'<g id="{html.escape(name)}" fill="{color}" opacity="0.58">\n')
            for layer_index, _dt in candidates:
                iterator = top.begin_shapes_rec(layer_index)
                for item in iterator:
                    if total >= args.max_shapes:
                        break
                    shape = iterator_shape(item)
                    poly = shape_polygon(shape)
                    if poly is None:
                        continue
                    trans = iterator_transform(item)
                    poly = poly.transformed(trans)
                    poly_box = poly.bbox()
                    if not poly_box.overlaps(bbox):
                        continue
                    max_dim_um = max(poly_box.width(), poly_box.height()) * layout.dbu
                    if max_dim_um > args.max_big_dim_um:
                        continue
                    pts = [transform_point(p, bbox, ox, oy, chip_h, scale) for p in poly.each_point_hull()]
                    if len(pts) < 3:
                        continue
                    f.write(f'<polygon points="{" ".join(pts)}"/>\n')
                    total += 1
                    count += 1
                if total >= args.max_shapes:
                    break
            f.write("</g>\n")
            counts.append((name, color, count))

        lx = ox
        ly = oy + chip_h + 26
        for name, color, count in counts:
            f.write(f'<rect x="{lx:.2f}" y="{ly - 11:.2f}" width="18" height="10" fill="{color}"/>\n')
            f.write(
                f'<text x="{lx + 24:.2f}" y="{ly:.2f}" fill="#d1d5db" '
                f'font-family="Arial" font-size="12">{html.escape(name)} {count}</text>\n'
            )
            lx += 172
            if lx > width - 180:
                lx = ox
                ly += 19

        f.write(
            f'<text x="{width - ox:.2f}" y="{height - 18}" fill="#9ca3af" '
            f'font-family="Arial" font-size="12" text-anchor="end">rendered polygons: {total}</text>\n'
        )
        f.write("</svg>\n")

    print(f"wrote {args.out} polygons={total}")


if __name__ == "__main__":
    main()
