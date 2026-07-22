#!/usr/bin/env python3
import argparse
import re
from pathlib import Path


SIZE_RE = re.compile(r"^\s*SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;")
RECT_RE = re.compile(r"\bRECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*;")


def strip_obs(lines: list[str]) -> tuple[list[str], float, float]:
    out: list[str] = []
    in_obs = False
    size = (0.0, 0.0)

    for line in lines:
        m = SIZE_RE.match(line)
        if m:
            size = (float(m.group(1)), float(m.group(2)))

        if line.startswith("  OBS"):
            in_obs = True
            continue
        if in_obs:
            if line.startswith("  END"):
                in_obs = False
            continue
        out.append(line)

    return out, size[0], size[1]


def macro_name(lines: list[str]) -> str:
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] == "MACRO":
            return parts[1]
    raise ValueError("could not find macro name")


def simplify_power_pins(lines: list[str], width: float, height: float) -> list[str]:
    out: list[str] = []
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped in {"PIN VPWR", "PIN VGND"}:
            pin = stripped.split()[1]
            y0, y1 = (height - 75.0, height - 50.0) if pin == "VPWR" else (50.0, 75.0)
            out.extend(
                [
                    f"  PIN {pin}\n",
                    "    DIRECTION INPUT ;\n",
                    "    USE SIGNAL ;\n",
                    "    PORT\n",
                    "      LAYER met5 ;\n",
                    f"        RECT 50.000 {y0:.3f} {width - 50.0:.3f} {y1:.3f} ;\n",
                    "    END\n",
                    f"  END {pin}\n",
                ]
            )
            idx += 1
            while idx < len(lines) and lines[idx].strip() != f"END {pin}":
                idx += 1
            if idx < len(lines):
                idx += 1
            continue
        out.append(lines[idx])
        idx += 1
    return out


def promoted_pin_rect(pin_lines: list[str], width: float, height: float, edge_depth: float, pin_width: float) -> str:
    for line in pin_lines:
        match = RECT_RE.search(line)
        if not match:
            continue
        x0, y0, x1, y1 = (float(value) for value in match.groups())
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        half = pin_width / 2.0
        if x0 <= 0.100:
            return f"        RECT 0.000 {cy - half:.3f} {edge_depth:.3f} {cy + half:.3f} ;\n"
        if x1 >= width - 0.100:
            return f"        RECT {width - edge_depth:.3f} {cy - half:.3f} {width:.3f} {cy + half:.3f} ;\n"
        if y0 <= 0.100:
            return f"        RECT {cx - half:.3f} 0.000 {cx + half:.3f} {edge_depth:.3f} ;\n"
        if y1 >= height - 0.100:
            return f"        RECT {cx - half:.3f} {height - edge_depth:.3f} {cx + half:.3f} {height:.3f} ;\n"
        return f"        RECT {cx - half:.3f} {cy - half:.3f} {cx + half:.3f} {cy + half:.3f} ;\n"
    raise ValueError("cannot promote signal pin without a RECT")


def promote_signal_pins(lines: list[str], width: float, height: float, layer: str) -> list[str]:
    out: list[str] = []
    idx = 0
    edge_depth = 6.0
    pin_width = 1.840
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped.startswith("PIN "):
            pin = stripped.split(maxsplit=1)[1]
            block = [lines[idx]]
            idx += 1
            while idx < len(lines):
                block.append(lines[idx])
                if lines[idx].strip() == f"END {pin}":
                    idx += 1
                    break
                idx += 1
            if pin not in {"VPWR", "VGND"}:
                promoted: list[str] = []
                in_port = False
                skipping_port_body = False
                inserted_port = False
                rect = promoted_pin_rect(block, width, height, edge_depth, pin_width)
                for line in block:
                    if line.strip() == "PORT":
                        promoted.append(line)
                        promoted.append(f"      LAYER {layer} ;\n")
                        promoted.append(rect)
                        in_port = True
                        skipping_port_body = True
                        inserted_port = True
                        continue
                    if in_port and skipping_port_body:
                        if line.strip() == "END":
                            promoted.append(line)
                            in_port = False
                            skipping_port_body = False
                        continue
                    promoted.append(line)
                if not inserted_port:
                    raise ValueError(f"cannot promote signal pin without a PORT: {pin}")
                out.extend(promoted)
            else:
                out.extend(block)
            continue
        out.append(lines[idx])
        idx += 1
    return out


def insert_coarse_obs(lines: list[str], width: float, height: float, inset: float, layers: list[str]) -> list[str]:
    if not layers:
        return lines

    x0 = inset
    y0 = inset
    x1 = max(width - inset, x0)
    y1 = max(height - inset, y0)
    obs = ["  OBS\n"]
    for layer in layers:
        obs.append(f"      LAYER {layer} ;\n")
        obs.append(f"        RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;\n")
    obs.append("  END\n")

    macro = macro_name(lines)
    for idx, line in enumerate(lines):
        if line.strip() == f"END {macro}":
            return lines[:idx] + obs + lines[idx:]
    raise ValueError("could not find macro END line")


def main() -> int:
    parser = argparse.ArgumentParser(description="Make a route-facing LEF by preserving pins and simplifying OBS.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inset", type=float, default=250.0)
    parser.add_argument(
        "--obs-layers",
        default="li1,met1,met2,met3",
        help="comma-separated coarse OBS layers; use empty string for no OBS",
    )
    parser.add_argument(
        "--simplify-power-pins",
        action="store_true",
        help="replace VPWR/VGND detailed stripe pin shapes with one met5 stripe each",
    )
    parser.add_argument(
        "--promote-signal-pins",
        choices=["met3", "met4", "met5"],
        default="",
        help="replace signal pin access shapes with larger edge-facing rectangles on this layer",
    )
    args = parser.parse_args()

    lines = args.input.read_text(encoding="utf-8").splitlines(keepends=True)
    stripped, width, height = strip_obs(lines)
    if args.simplify_power_pins:
        stripped = simplify_power_pins(stripped, width, height)
    if args.promote_signal_pins:
        stripped = promote_signal_pins(stripped, width, height, args.promote_signal_pins)
    layers = [layer.strip() for layer in args.obs_layers.split(",") if layer.strip()]
    rewritten = insert_coarse_obs(stripped, width, height, args.inset, layers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(rewritten), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
