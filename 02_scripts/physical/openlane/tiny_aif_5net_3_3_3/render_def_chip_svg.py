#!/usr/bin/env python3
"""Render a compact SVG overview from a DEF plus merged LEF."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path


SIZE_RE = re.compile(r"^\s*SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;")
MACRO_RE = re.compile(r"^\s*MACRO\s+(\S+)")
COMP_RE = re.compile(
    r"^\s*-\s+(\S+)\s+(\S+).*?\+\s+(?:FIXED|PLACED)\s+\(\s+(-?\d+)\s+(-?\d+)\s+\)\s+(\S+)"
)
DIE_RE = re.compile(r"DIEAREA\s+\(\s+(-?\d+)\s+(-?\d+)\s+\)\s+\(\s+(-?\d+)\s+(-?\d+)\s+\)")
UNITS_RE = re.compile(r"UNITS\s+DISTANCE\s+MICRONS\s+(\d+)")
NET_RE = re.compile(r"^\s*-\s+(\S+)\s")
POINT_RE = re.compile(r"\(\s+(-?\d+|\*)\s+(-?\d+|\*)\s+\)")


def parse_lef_sizes(path: Path) -> dict[str, tuple[float, float]]:
    sizes: dict[str, tuple[float, float]] = {}
    current = None
    for line in path.read_text(errors="replace").splitlines():
        macro = MACRO_RE.match(line)
        if macro:
            current = macro.group(1)
            continue
        if current:
            size = SIZE_RE.match(line)
            if size:
                sizes[current] = (float(size.group(1)), float(size.group(2)))
                current = None
    return sizes


def parse_def(path: Path):
    units = 1000
    die = None
    components = []
    routes = []
    in_components = False
    in_nets = False
    current_net = None
    last_point = None
    highlight_nets = {"net21", "net25", "net31", "net42", "net44", "rst_n"}

    for line in path.read_text(errors="replace").splitlines():
        units_match = UNITS_RE.search(line)
        if units_match:
            units = int(units_match.group(1))
        die_match = DIE_RE.search(line)
        if die_match:
            die = tuple(int(v) for v in die_match.groups())

        if line.startswith("COMPONENTS "):
            in_components = True
            continue
        if line.startswith("END COMPONENTS"):
            in_components = False
            continue
        if line.startswith("NETS "):
            in_nets = True
            continue
        if line.startswith("END NETS"):
            in_nets = False
            continue

        if in_components:
            comp = COMP_RE.match(line)
            if comp:
                name, master, x, y, orient = comp.groups()
                components.append(
                    {
                        "name": name,
                        "master": master,
                        "x": int(x),
                        "y": int(y),
                        "orient": orient,
                    }
                )

        if in_nets:
            net = NET_RE.match(line)
            if net:
                current_net = net.group(1)
                last_point = None
            if current_net in highlight_nets or current_net.startswith("start_tick_i"):
                for raw_x, raw_y in POINT_RE.findall(line):
                    if raw_x == "*" or raw_y == "*":
                        continue
                    point = (int(raw_x), int(raw_y))
                    if last_point and point != last_point:
                        routes.append((current_net, last_point, point))
                    last_point = point
            if ";" in line:
                current_net = None
                last_point = None

    if die is None:
        raise ValueError(f"No DIEAREA found in {path}")
    return units, die, components, routes


def svg_rect(x, y, w, h, fill, stroke="none", opacity=1.0, rx=0):
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" opacity="{opacity:.3f}"/>'
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--def-file", required=True, type=Path)
    parser.add_argument("--lef-file", required=True, type=Path)
    parser.add_argument("--output-svg", required=True, type=Path)
    parser.add_argument("--output-png", type=Path)
    args = parser.parse_args()

    sizes = parse_lef_sizes(args.lef_file)
    units, die, components, routes = parse_def(args.def_file)
    x0, y0, x1, y1 = die
    die_w = x1 - x0
    die_h = y1 - y0

    width = 1800
    height = 560
    margin = 70
    scale = min((width - 2 * margin) / die_w, (height - 2 * margin) / die_h)
    chip_w = die_w * scale
    chip_h = die_h * scale
    ox = (width - chip_w) / 2
    oy = (height - chip_h) / 2

    def tx(x):
        return ox + (x - x0) * scale

    def ty(y):
        return oy + chip_h - (y - y0) * scale

    parent_count = 0
    diode_count = 0
    cell_count = 0
    route_count = 0
    body = []
    body.append(svg_rect(ox, oy, chip_w, chip_h, "#15181c", "#4d5560", 1.0, 0))

    route_colors = {
        "rst_n": "#f2c14e",
        "net21": "#6bd5ff",
        "net25": "#6bd5ff",
        "net31": "#6bd5ff",
        "net42": "#6bd5ff",
        "net44": "#6bd5ff",
    }
    for net_name, p0, p1 in routes[:900]:
        color = route_colors.get(net_name, "#90ee90")
        body.append(
            f'<line x1="{tx(p0[0]):.2f}" y1="{ty(p0[1]):.2f}" '
            f'x2="{tx(p1[0]):.2f}" y2="{ty(p1[1]):.2f}" '
            f'stroke="{color}" stroke-width="1.1" opacity="0.42"/>'
        )
        route_count += 1

    for comp in components:
        master = comp["master"]
        size = sizes.get(master, (2.0, 2.72))
        w = max(size[0] * units * scale, 1.3)
        h = max(size[1] * units * scale, 1.3)
        x = tx(comp["x"])
        y = ty(comp["y"] + int(size[1] * units))
        name = comp["name"]
        if name.startswith("u_net"):
            parent_count += 1
            fill = "#27496d"
            stroke = "#89c2ff"
            body.append(svg_rect(x, y, w, h, fill, stroke, 0.92, 2))
            body.append(
                f'<text x="{x + w / 2:.2f}" y="{y + h / 2 - 6:.2f}" '
                f'fill="#f7fbff" font-size="23" font-family="Inter,Arial" '
                f'text-anchor="middle" font-weight="700">{html.escape(name)}</text>'
            )
            body.append(
                f'<text x="{x + w / 2:.2f}" y="{y + h / 2 + 22:.2f}" '
                f'fill="#cfe6ff" font-size="14" font-family="Inter,Arial" '
                f'text-anchor="middle">3,3,3 inference network</text>'
            )
        elif "diode" in master:
            diode_count += 1
            body.append(svg_rect(x, y, max(w, 3.5), max(h, 3.5), "#ff8c42", "#ffd2ad", 0.95, 1))
        elif "clkbuf" in master or name.startswith("wire"):
            cell_count += 1
            body.append(svg_rect(x, y, max(w, 2.2), max(h, 2.2), "#39c6b6", "none", 0.7, 0))
        else:
            cell_count += 1
            body.append(svg_rect(x, y, max(w, 1.7), max(h, 1.7), "#d7dde7", "none", 0.38, 0))

    title = "Five-network {3,3,3} inference engine - final physical overview"
    subtitle = (
        f"{die_w / units:.0f} x {die_h / units:.0f} um die, "
        f"{parent_count} network macros, {diode_count} antenna diodes, "
        f"{len(components)} placed components"
    )
    legend = [
        ("#27496d", "network macros"),
        ("#39c6b6", "clock/buffer cells"),
        ("#ff8c42", "antenna diodes"),
        ("#6bd5ff", "clock routes"),
        ("#f2c14e", "reset route"),
    ]
    legend_parts = []
    lx = ox
    ly = oy + chip_h + 34
    for color, label in legend:
        legend_parts.append(svg_rect(lx, ly - 12, 20, 12, color, "none", 1.0, 1))
        legend_parts.append(
            f'<text x="{lx + 28:.2f}" y="{ly:.2f}" fill="#20252b" '
            f'font-size="15" font-family="Inter,Arial">{html.escape(label)}</text>'
        )
        lx += 185

    svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#f6f8fb"/>',
            f'<text x="{ox:.2f}" y="34" fill="#171b20" font-size="26" font-family="Inter,Arial" font-weight="700">{html.escape(title)}</text>',
            f'<text x="{ox:.2f}" y="58" fill="#5d6875" font-size="15" font-family="Inter,Arial">{html.escape(subtitle)}</text>',
            *body,
            *legend_parts,
            f'<text x="{ox + chip_w:.2f}" y="{oy + chip_h + 34:.2f}" fill="#5d6875" font-size="14" font-family="Inter,Arial" text-anchor="end">route sample segments: {route_count}</text>',
            "</svg>",
        ]
    )
    args.output_svg.parent.mkdir(parents=True, exist_ok=True)
    args.output_svg.write_text(svg)

    if args.output_png:
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError as exc:
            raise SystemExit("PNG output requires Pillow") from exc

        image = Image.new("RGB", (width, height), "#f6f8fb")
        draw = ImageDraw.Draw(image, "RGBA")
        try:
            font_title = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
            font_sub = ImageFont.truetype("DejaVuSans.ttf", 15)
            font_label = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
            font_small = ImageFont.truetype("DejaVuSans.ttf", 14)
        except OSError:
            font_title = font_sub = font_label = font_small = ImageFont.load_default()

        draw.text((ox, 12), title, fill="#171b20", font=font_title)
        draw.text((ox, 42), subtitle, fill="#5d6875", font=font_sub)
        draw.rectangle((ox, oy, ox + chip_w, oy + chip_h), fill="#15181c", outline="#4d5560")

        for net_name, p0, p1 in routes[:900]:
            color = route_colors.get(net_name, "#90ee90")
            rgba = color + "70"
            draw.line((tx(p0[0]), ty(p0[1]), tx(p1[0]), ty(p1[1])), fill=rgba, width=1)

        for comp in components:
            master = comp["master"]
            size = sizes.get(master, (2.0, 2.72))
            w = max(size[0] * units * scale, 1.3)
            h = max(size[1] * units * scale, 1.3)
            x = tx(comp["x"])
            y = ty(comp["y"] + int(size[1] * units))
            name = comp["name"]
            if name.startswith("u_net"):
                draw.rounded_rectangle((x, y, x + w, y + h), radius=2, fill="#27496dea", outline="#89c2ff")
                label_w = draw.textlength(name, font=font_label)
                draw.text((x + w / 2 - label_w / 2, y + h / 2 - 22), name, fill="#f7fbff", font=font_label)
                sub = "3,3,3 inference network"
                sub_w = draw.textlength(sub, font=font_small)
                draw.text((x + w / 2 - sub_w / 2, y + h / 2 + 8), sub, fill="#cfe6ff", font=font_small)
            elif "diode" in master:
                draw.rounded_rectangle(
                    (x, y, x + max(w, 3.5), y + max(h, 3.5)),
                    radius=1,
                    fill="#ff8c42f2",
                    outline="#ffd2ad",
                )
            elif "clkbuf" in master or name.startswith("wire"):
                draw.rectangle((x, y, x + max(w, 2.2), y + max(h, 2.2)), fill="#39c6b6b0")
            else:
                draw.rectangle((x, y, x + max(w, 1.7), y + max(h, 1.7)), fill="#d7dde761")

        lx = ox
        ly = oy + chip_h + 22
        for color, label in legend:
            draw.rectangle((lx, ly, lx + 20, ly + 12), fill=color)
            draw.text((lx + 28, ly - 4), label, fill="#20252b", font=font_sub)
            lx += 185
        draw.text((ox + chip_w - 170, ly - 4), f"route sample segments: {route_count}", fill="#5d6875", font=font_small)
        args.output_png.parent.mkdir(parents=True, exist_ok=True)
        image.save(args.output_png)


if __name__ == "__main__":
    main()
