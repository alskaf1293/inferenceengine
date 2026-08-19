#!/usr/bin/env python3
"""Generate local-neighbor PC topology manifests.

This script does not generate RTL or layout. It records the graph contract for
the local-neighbor branch so the later RTL/GDS generators have one explicit
source of truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_widths(value: str) -> list[int]:
    widths = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(widths) < 2:
        raise argparse.ArgumentTypeError("expected at least two comma-separated layer widths")
    if any(width <= 0 for width in widths):
        raise argparse.ArgumentTypeError("layer widths must be positive")
    return widths


def centered_window(length: int, center_num: int, center_den: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    center = int(round(center_num / max(center_den, 1)))
    start = center - (count // 2)
    start = max(0, min(start, length - count))
    return list(range(start, start + count))


def layer_pair_edges(lower_width: int, upper_width: int, degree: int) -> list[dict[str, int]]:
    """Return bidirectional local-window edges for a lower/upper layer pair.

    Edge entries are unique lower-to-upper weight connections. The bidirectional
    constraint means every lower neuron chooses nearby upper neurons and every
    upper neuron chooses nearby lower neurons; the union is used.
    """
    edge_set: set[tuple[int, int]] = set()
    for lower_idx in range(lower_width):
        center_num = lower_idx * max(upper_width - 1, 0)
        center_den = max(lower_width - 1, 1)
        for upper_idx in centered_window(upper_width, center_num, center_den, degree):
            edge_set.add((lower_idx, upper_idx))
    for upper_idx in range(upper_width):
        center_num = upper_idx * max(lower_width - 1, 0)
        center_den = max(upper_width - 1, 1)
        for lower_idx in centered_window(lower_width, center_num, center_den, degree):
            edge_set.add((lower_idx, upper_idx))
    return [
        {"lower": lower_idx, "upper": upper_idx}
        for lower_idx, upper_idx in sorted(edge_set)
    ]


def build_manifest(widths: list[int], degree: int, networks: int) -> dict[str, object]:
    pairs = []
    total_active = 0
    total_possible = 0
    for layer_idx in range(len(widths) - 1):
        lower_width = widths[layer_idx]
        upper_width = widths[layer_idx + 1]
        edges = layer_pair_edges(lower_width, upper_width, degree)
        possible = lower_width * upper_width
        active = len(edges)
        total_active += active
        total_possible += possible
        pairs.append(
            {
                "from_layer": layer_idx,
                "to_layer": layer_idx + 1,
                "lower_width": lower_width,
                "upper_width": upper_width,
                "degree": degree,
                "active_edges": active,
                "possible_edges": possible,
                "density": active / possible if possible else 0.0,
                "edges": edges,
            }
        )
    logical_neurons_per_network = sum(widths)
    return {
        "topology": "local_neighbor_pc",
        "numeric": "q4_10",
        "widths": widths,
        "layers": len(widths),
        "networks": networks,
        "degree": degree,
        "logical_neurons_per_network": logical_neurons_per_network,
        "logical_neurons_total": logical_neurons_per_network * networks,
        "active_edges_per_network": total_active,
        "possible_edges_per_network": total_possible,
        "edge_density": total_active / total_possible if total_possible else 0.0,
        "preserves": {
            "pc_equations": True,
            "q4_10": True,
            "parallel_neuron_updates": True,
            "mutable_state_and_weights": True,
            "shared_arithmetic": False,
        },
        "physical_intent": {
            "placement": "layer rows or columns preserve neuron index order",
            "routing": "only adjacent-layer local-window wires cross between neighboring physical layers",
            "baseline_flow": "pc_k8_layer_chain_q4_10 remains untouched",
        },
        "layer_pairs": pairs,
    }


def write_markdown(path: Path, manifest: dict[str, object]) -> None:
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    lines = [
        "# Local-Neighbor PC Topology",
        "",
        f"- topology: `{manifest['topology']}`",
        f"- numeric: `{manifest['numeric']}`",
        f"- widths: `{manifest['widths']}`",
        f"- layers: `{manifest['layers']}`",
        f"- networks: `{manifest['networks']}`",
        f"- degree: `{manifest['degree']}`",
        f"- logical neurons per network: `{manifest['logical_neurons_per_network']}`",
        f"- logical neurons total: `{manifest['logical_neurons_total']}`",
        f"- active edges per network: `{manifest['active_edges_per_network']}`",
        f"- possible edges per network: `{manifest['possible_edges_per_network']}`",
        f"- edge density: `{manifest['edge_density']}`",
        "",
        "This is a graph contract for the local-neighbor PC branch. It does not",
        "replace the current routed K8-chain baseline.",
        "",
        "## Layer Pair Summary",
        "",
        "| Pair | Shape | Active Edges | Possible Edges | Density |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for pair in pairs:
        assert isinstance(pair, dict)
        lines.append(
            "| "
            f"`{pair['from_layer']}->{pair['to_layer']}` | "
            f"`{pair['lower_width']}x{pair['upper_width']}` | "
            f"`{pair['active_edges']}` | "
            f"`{pair['possible_edges']}` | "
            f"`{pair['density']}` |"
        )
    lines.extend(
        [
            "",
            "## Preserved Contract",
            "",
            "- PC equations are unchanged.",
            "- Q4.10 remains the numeric baseline.",
            "- Neuron/layer updates remain parallel and independent.",
            "- State and weights remain mutable.",
            "- Shared arithmetic/MAC serialization is explicitly not part of this branch.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=parse_widths, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--networks", type=int, default=1)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    if args.degree <= 0:
        raise SystemExit("--degree must be positive")
    if args.networks <= 0:
        raise SystemExit("--networks must be positive")

    manifest = build_manifest(args.widths, args.degree, args.networks)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    write_markdown(args.out_md, manifest)
    print(json.dumps({k: manifest[k] for k in (
        "widths",
        "layers",
        "networks",
        "degree",
        "logical_neurons_total",
        "active_edges_per_network",
        "possible_edges_per_network",
        "edge_density",
    )}, indent=2))


if __name__ == "__main__":
    main()
