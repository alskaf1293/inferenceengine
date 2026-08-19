#!/usr/bin/env python3
"""Patch the routed DEF with targeted antenna diode components and LI1 stubs."""

from __future__ import annotations

import argparse
from pathlib import Path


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

DIODE_MASTER = "sky130_fd_sc_hd__diode_2"
DIODE_WIDTH_DBU = 920
DIODE_PIN_Y_OFFSET_DBU = 1530


def expanded_targets() -> list[tuple[str, str, int, int, str, int, int, int]]:
    out = []
    for net, sink, x, y, orient, stub_x, stub_y, count in TARGETS:
        for idx in range(count):
            out.append((net, sink, x + idx * DIODE_WIDTH_DBU, y, orient, stub_x, stub_y, idx))
    return out


def diode_name(net: str, sink_inst: str, idx: int) -> str:
    suffix = "" if idx == 0 else f"_{idx}"
    return f"ANTENNA_TARGET_{net}_{sink_inst}{suffix}"


def patch_components(text: str) -> str:
    marker = "END COMPONENTS"
    comp_count_marker = "COMPONENTS "
    if marker not in text:
        raise SystemExit("Missing END COMPONENTS")
    start = text.find(comp_count_marker)
    end = text.find(" ;", start)
    count = int(text[start + len(comp_count_marker):end])
    targets = expanded_targets()
    text = (
        text[: start + len(comp_count_marker)]
        + str(count + len(targets))
        + text[end:]
    )
    lines = []
    for net, sink, x, y, orient, _stub_x, _stub_y, idx in targets:
        lines.append(
            f"    - {diode_name(net, sink, idx)} {DIODE_MASTER} + SOURCE DIST "
            f"+ PLACED ( {x} {y} ) {orient} ;"
        )
    return text.replace(marker, "\n".join(lines) + "\n" + marker, 1)


def patch_net_block(block: str, target_group: list[tuple[str, str, int, int, str, int, int, int]]) -> str:
    net = target_group[0][0]
    header_end = block.find("\n")
    header = block[:header_end]
    rest = block[header_end:]
    pin_terms = "".join(
        f" ( {diode_name(t_net, sink, idx)} DIODE )"
        for t_net, sink, _x, _y, _orient, _stub_x, _stub_y, idx in target_group
    )
    if pin_terms.strip() not in header:
        use_idx = header.find(" + USE")
        if use_idx >= 0:
            header = header[:use_idx] + pin_terms + header[use_idx:]
        else:
            header = header + pin_terms
    stub_parts = []
    for _net, _sink, diode_x, diode_y, _orient, stub_x, stub_y, _idx in target_group:
        diode_pin_x = diode_x + DIODE_WIDTH_DBU // 2
        diode_pin_y = diode_y + DIODE_PIN_Y_OFFSET_DBU
        stub_parts.append(
            f"\n      NEW li1 ( {stub_x} {stub_y} ) ( {diode_pin_x} * )"
            f"\n      NEW li1 ( {diode_pin_x} {stub_y} ) ( * {diode_pin_y} )"
        )
    stub = "".join(stub_parts)
    semi = rest.rfind(" ;")
    if semi < 0:
        raise SystemExit(f"Could not find net terminator for {net}")
    if stub.strip() not in rest:
        rest = rest[:semi] + stub + rest[semi:]
    return header + rest


def patch_nets(text: str) -> str:
    by_net: dict[str, list[tuple[str, str, int, int, str, int, int, int]]] = {}
    for target in expanded_targets():
        by_net.setdefault(target[0], []).append(target)
    for net, group in by_net.items():
        marker = f"    - {net} "
        start = text.find(marker)
        if start < 0:
            raise SystemExit(f"Missing net block {net}")
        next_start = text.find("\n    - ", start + len(marker))
        end_nets = text.find("\nEND NETS", start)
        end = next_start if next_start >= 0 and next_start < end_nets else end_nets
        block = text[start:end]
        patched = patch_net_block(block, group)
        text = text[:start] + patched + text[end:]
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-def", required=True)
    parser.add_argument("--output-def", required=True)
    args = parser.parse_args()

    text = Path(args.input_def).read_text(encoding="ascii")
    for net, sink, *_rest, idx in expanded_targets():
        if diode_name(net, sink, idx) in text:
            raise SystemExit(f"Diode already present for {net}/{sink}")
    text = patch_components(text)
    text = patch_nets(text)
    Path(args.output_def).write_text(text, encoding="ascii")
    print(args.output_def)
    print(f"inserted_diodes {len(expanded_targets())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
