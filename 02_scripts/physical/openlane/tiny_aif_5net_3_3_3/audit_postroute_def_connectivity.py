#!/usr/bin/env python3
"""Route-graph connectivity audit for DEF nets touched by post-route GDS edits."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict, deque
from pathlib import Path


NET_RE = re.compile(r"^\s*-\s+(.+?)\s+\(")
LAYER_RE = re.compile(r"\b(?:ROUTED|NEW)\s+(li1|met1|met2|met3|met4|met5)\b")
POINT_RE = re.compile(r"\(\s*([*]|\d+)\s+([*]|\d+)(?:\s+[-]?\d+)?\s*\)")
VIA_RE = re.compile(r"\)\s+([A-Za-z0-9_]+)(?:\s*;)?\s*$")

VIA_LAYERS = {
    "L1M1": ("li1", "met1"),
    "M1M2": ("met1", "met2"),
    "M2M3": ("met2", "met3"),
    "M3M4": ("met3", "met4"),
    "M4M5": ("met4", "met5"),
}


def bbox_center(box: list[int]) -> tuple[int, int]:
    return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)


def via_layers(via_name: str) -> tuple[str, str] | None:
    for prefix, layers in VIA_LAYERS.items():
        if via_name.startswith(prefix):
            return layers
    return None


def parse_target_nets(touched_json: Path) -> tuple[set[str], dict[str, set[tuple[int, int]]]]:
    data = json.loads(touched_json.read_text(encoding="ascii"))
    targets: set[str] = set()
    removed_by_net: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for item in data["deleted_vias"]:
        center = tuple(item["center"])
        for net in item["def_nets"]:
            targets.add(net)
            removed_by_net[net].add(center)
    return targets, removed_by_net


def parse_net_blocks(def_path: Path, targets: set[str]) -> dict[str, list[str]]:
    blocks: dict[str, list[str]] = {}
    in_nets = False
    current_net: str | None = None
    current_lines: list[str] = []
    for line in def_path.read_text(encoding="ascii", errors="ignore").splitlines():
        if line.startswith("NETS "):
            in_nets = True
            continue
        if line.startswith("END NETS"):
            break
        if not in_nets:
            continue
        match = NET_RE.match(line)
        if match:
            if current_net in targets:
                blocks[current_net] = current_lines
            current_net = match.group(1)
            current_lines = [line]
        elif current_net is not None:
            current_lines.append(line)
        if line.rstrip().endswith(";"):
            if current_net in targets:
                blocks[current_net] = current_lines
            current_net = None
            current_lines = []
    return blocks


def add_edge(graph: dict[tuple[str, int, int], set[tuple[str, int, int]]], a, b) -> None:
    graph[a].add(b)
    graph[b].add(a)


def points_from_line(line: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    last_x: int | None = None
    last_y: int | None = None
    for raw_x, raw_y in POINT_RE.findall(line):
        if raw_x == "*" and last_x is None:
            continue
        if raw_y == "*" and last_y is None:
            continue
        x = last_x if raw_x == "*" else int(raw_x)
        y = last_y if raw_y == "*" else int(raw_y)
        assert x is not None and y is not None
        out.append((x, y))
        last_x, last_y = x, y
    return out


def build_graph(
    lines: list[str],
    removed_m2m3: set[tuple[int, int]] | None = None,
) -> tuple[dict[tuple[str, int, int], set[tuple[str, int, int]]], list[dict]]:
    graph: dict[tuple[str, int, int], set[tuple[str, int, int]]] = defaultdict(set)
    vias: list[dict] = []
    removed_m2m3 = removed_m2m3 or set()

    for line in lines:
        layer_match = LAYER_RE.search(line)
        if not layer_match:
            continue
        layer = layer_match.group(1)
        pts = points_from_line(line)
        if len(pts) >= 2:
            for p0, p1 in zip(pts, pts[1:]):
                add_edge(graph, (layer, *p0), (layer, *p1))
        elif len(pts) == 1:
            graph[(layer, *pts[0])]

        via_match = VIA_RE.search(line)
        if not via_match or not pts:
            continue
        via_name = via_match.group(1)
        layers = via_layers(via_name)
        if not layers:
            continue
        coord = pts[-1]
        removed = via_name.startswith("M2M3") and coord in removed_m2m3
        vias.append({
            "via": via_name,
            "coord": list(coord),
            "layers": list(layers),
            "removed": removed,
        })
        if not removed:
            add_edge(graph, (layers[0], *coord), (layers[1], *coord))
    return graph, vias


def components(graph: dict[tuple[str, int, int], set[tuple[str, int, int]]]) -> list[list[tuple[str, int, int]]]:
    seen = set()
    comps = []
    for node in graph:
        if node in seen:
            continue
        q = deque([node])
        seen.add(node)
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in graph[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def comp_summary(comps: list[list[tuple[str, int, int]]]) -> list[dict]:
    out = []
    for comp in comps:
        layers = sorted({n[0] for n in comp})
        xs = [n[1] for n in comp]
        ys = [n[2] for n in comp]
        out.append({
            "node_count": len(comp),
            "layers": layers,
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--def-file", required=True)
    parser.add_argument("--touched-json", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--md-out", required=True)
    args = parser.parse_args()

    targets, removed_by_net = parse_target_nets(Path(args.touched_json))
    blocks = parse_net_blocks(Path(args.def_file), targets)

    results = []
    disconnected = []
    for net in sorted(targets):
        baseline_graph, baseline_vias = build_graph(blocks.get(net, []))
        candidate_graph, candidate_vias = build_graph(blocks.get(net, []), removed_by_net[net])
        baseline_comps = components(baseline_graph)
        candidate_comps = components(candidate_graph)
        item = {
            "net": net,
            "removed_m2m3_coords": [list(c) for c in sorted(removed_by_net[net])],
            "baseline_component_count": len(baseline_comps),
            "candidate_component_count": len(candidate_comps),
            "component_count_delta": len(candidate_comps) - len(baseline_comps),
            "baseline_components": comp_summary(baseline_comps),
            "candidate_components": comp_summary(candidate_comps),
            "baseline_via_count": len(baseline_vias),
            "candidate_via_count": len([v for v in candidate_vias if not v["removed"]]),
            "removed_vias": [v for v in candidate_vias if v["removed"]],
        }
        results.append(item)
        if item["component_count_delta"] > 0:
            disconnected.append(item)

    out = {
        "def_file": args.def_file,
        "touched_json": args.touched_json,
        "target_net_count": len(targets),
        "disconnected_net_count": len(disconnected),
        "results": results,
    }
    Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="ascii")

    lines = [
        "# Post-Route DEF Connectivity Audit",
        "",
        f"DEF: `{args.def_file}`",
        f"Touched nets: `{args.touched_json}`",
        "",
        f"- Target nets: `{len(targets)}`",
        f"- Nets split by deleted vias: `{len(disconnected)}`",
        "",
        "| Net | Deleted Via Coord(s) | Baseline Components | Candidate Components | Delta |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in results:
        coords = ", ".join(f"({x}, {y})" for x, y in item["removed_m2m3_coords"])
        lines.append(
            f"| `{item['net']}` | `{coords}` | {item['baseline_component_count']} | "
            f"{item['candidate_component_count']} | {item['component_count_delta']} |"
        )
    lines.extend(["", "## Candidate Components", ""])
    for item in results:
        lines.append(f"### {item['net']}")
        for idx, comp in enumerate(item["candidate_components"][:8], 1):
            lines.append(
                f"- {idx}: nodes={comp['node_count']} layers={','.join(comp['layers'])} "
                f"bbox={tuple(comp['bbox'])}"
            )
        lines.append("")
    Path(args.md_out).write_text("\n".join(lines), encoding="ascii")

    print(args.md_out)
    print(args.json_out)
    print(f"target_nets {len(targets)}")
    print(f"disconnected_nets {len(disconnected)}")
    return 0 if not disconnected else 1


if __name__ == "__main__":
    raise SystemExit(main())
