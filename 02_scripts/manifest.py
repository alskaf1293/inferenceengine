#!/usr/bin/env python3
"""Generate local-neighbor PC topology manifests.

This script does not generate RTL or layout. It records the graph contract for
the local-neighbor branch so the later RTL/GDS generators have one explicit
source of truth.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


Q_BITS = 14
FRAC_BITS = 10
Q_MIN = -(1 << (Q_BITS - 1))
Q_MAX = (1 << (Q_BITS - 1)) - 1


def q4_10_int(value: float) -> int:
    return int(np.clip(np.rint(float(value) * (1 << FRAC_BITS)), Q_MIN, Q_MAX))


def artifact_q_format(meta: dict[str, object]) -> tuple[int, int, str]:
    transfer = meta.get("transfer")
    numeric = transfer.get("numeric", "q4.10") if isinstance(transfer, dict) else "q4.10"
    match = re.fullmatch(r"q(\d+)\.(\d+)", str(numeric))
    if match is None:
        return Q_BITS, FRAC_BITS, "q4_10"
    integer_bits, frac_bits = (int(value) for value in match.groups())
    q_bits = 1 + integer_bits + frac_bits
    return q_bits, frac_bits, f"q{integer_bits}_{frac_bits}"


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
            "main_flow": "main_flow.py",
        },
        "layer_pairs": pairs,
    }


def artifact_role_spec(meta: dict[str, object], kernel: str) -> dict[str, object] | None:
    roles = meta.get("roles")
    if not isinstance(roles, dict):
        return None
    spec = roles.get(kernel)
    if not isinstance(spec, dict):
        return None
    return spec


def kernel_widths(kernel: str, hidden: int, meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        spec = artifact_role_spec(meta, kernel)
        if spec is not None and "widths" in spec:
            widths = [int(v) for v in spec["widths"]]  # type: ignore[index]
            if len(widths) < 2 or any(width <= 0 for width in widths):
                raise ValueError(f"invalid widths for artifact role {kernel}: {widths}")
            return widths
    if kernel in {"value", "policy"}:
        return [2, hidden, 4]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [4, hidden, top_dim]
    raise ValueError(f"unsupported artifact kernel: {kernel}")


def kernel_act_kinds(kernel: str, widths: list[int], meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        spec = artifact_role_spec(meta, kernel)
        if spec is not None and "act_kinds" in spec:
            act_kinds = [int(v) for v in spec["act_kinds"]]  # type: ignore[index]
            if len(act_kinds) != len(widths):
                raise ValueError(f"act_kinds for {kernel} must match widths")
            return act_kinds
    if kernel in {"value", "policy"}:
        return [1, 0, 0]
    if kernel in {"transition", "encoder", "decoder"}:
        return [0, 1, 0]
    return [1 for _ in widths]


def build_artifact_manifest(artifact: Path, kernel: str, degree: int, networks: int) -> dict[str, object]:
    data = np.load(artifact, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    q_bits, frac_bits, numeric_name = artifact_q_format(meta)
    q_min = -(1 << (q_bits - 1))
    q_max = (1 << (q_bits - 1)) - 1

    def quantize(value: float) -> int:
        return int(np.clip(np.rint(float(value) * (1 << frac_bits)), q_min, q_max))
    hidden = int(meta["hidden"])
    widths = kernel_widths(kernel, hidden, meta)
    manifest = build_manifest(widths, degree, networks)

    weight_arrays = [
        np.asarray(data[f"{kernel}_W{idx}"], dtype=np.float64)
        for idx in range(len(widths) - 1)
    ]
    bias_arrays = [
        np.asarray(data[f"{kernel}_b{idx}"], dtype=np.float64)
        for idx in range(len(widths) - 1)
    ]
    bias_arrays.append(np.zeros(widths[-1], dtype=np.float64))
    network_weights = []
    network_biases = []
    for network in range(networks):
        net_weights = []
        net_biases = []
        for idx in range(len(widths) - 1):
            weight_name = f"{kernel}_net{network}_W{idx}"
            bias_name = f"{kernel}_net{network}_b{idx}"
            net_weights.append(
                np.asarray(
                    data[weight_name] if weight_name in data.files else weight_arrays[idx],
                    dtype=np.float64,
                )
            )
            net_biases.append(
                np.asarray(
                    data[bias_name] if bias_name in data.files else bias_arrays[idx],
                    dtype=np.float64,
                )
            )
        net_biases.append(np.zeros(widths[-1], dtype=np.float64))
        network_weights.append(net_weights)
        network_biases.append(net_biases)

    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    total_active = 0
    total_possible = 0
    for idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        weights = weight_arrays[idx]
        expected_shape = (widths[idx], widths[idx + 1])
        if weights.shape != expected_shape:
            raise ValueError(f"{kernel}_W{idx} shape {weights.shape} != {expected_shape}")
        mask_name = f"{kernel}_mask{idx}"
        if mask_name in data.files:
            mask = np.asarray(data[mask_name], dtype=np.float64)
            if mask.shape != expected_shape:
                raise ValueError(f"{mask_name} shape {mask.shape} != {expected_shape}")
            edges = [
                {"lower": int(lower), "upper": int(upper)}
                for lower, upper in zip(*np.nonzero(mask))
            ]
            pair["edges"] = edges
            pair["active_edges"] = len(edges)
            pair["density"] = len(edges) / int(pair["possible_edges"]) if int(pair["possible_edges"]) else 0.0
        edges = pair["edges"]
        assert isinstance(edges, list)
        for edge in edges:
            assert isinstance(edge, dict)
            edge["weight_q"] = quantize(weights[int(edge["lower"]), int(edge["upper"])])
            edge["weight_q_by_network"] = [
                quantize(
                    network_weights[network][idx][
                        int(edge["lower"]), int(edge["upper"])
                    ]
                )
                for network in range(networks)
            ]
        total_active += int(pair["active_edges"])
        total_possible += int(pair["possible_edges"])

    manifest["source_artifact"] = str(artifact)
    manifest["numeric"] = numeric_name
    manifest["q_bits"] = q_bits
    manifest["frac_bits"] = frac_bits
    manifest["source_kernel"] = kernel
    manifest["active_edges_per_network"] = total_active
    manifest["possible_edges_per_network"] = total_possible
    manifest["edge_density"] = total_active / total_possible if total_possible else 0.0
    manifest["act_kinds"] = kernel_act_kinds(kernel, widths, meta)
    role_spec = artifact_role_spec(meta, kernel)
    manifest["output_activation"] = (
        str(role_spec.get("output_activation", "linear"))
        if role_spec is not None
        else "linear"
    )
    manifest["init_bias_q"] = [
        [quantize(value) for value in bias]
        for bias in bias_arrays
    ]
    manifest["init_bias_q_by_network"] = [
        [
            [quantize(value) for value in bias]
            for bias in network_biases[network]
        ]
        for network in range(networks)
    ]
    return manifest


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
    parser.add_argument("--widths", type=parse_widths)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--networks", type=int, default=1)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--kernel")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    if args.degree <= 0:
        raise SystemExit("--degree must be positive")
    if args.networks <= 0:
        raise SystemExit("--networks must be positive")
    if bool(args.artifact) != bool(args.kernel):
        raise SystemExit("--artifact and --kernel must be provided together")
    if args.artifact is None and args.widths is None:
        raise SystemExit("provide either --widths or --artifact/--kernel")

    if args.artifact is not None and args.kernel is not None:
        manifest = build_artifact_manifest(args.artifact, args.kernel, args.degree, args.networks)
    else:
        assert args.widths is not None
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
