#!/usr/bin/env python3
import argparse
import re
from pathlib import Path


SIZE_RE = re.compile(r"^\s*SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;")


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

    for idx, line in enumerate(lines):
        if line.startswith("END ") and "LIBRARY" not in line:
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
    args = parser.parse_args()

    lines = args.input.read_text(encoding="utf-8").splitlines(keepends=True)
    stripped, width, height = strip_obs(lines)
    layers = [layer.strip() for layer in args.obs_layers.split(",") if layer.strip()]
    rewritten = insert_coarse_obs(stripped, width, height, args.inset, layers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(rewritten), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
