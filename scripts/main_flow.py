#!/usr/bin/env python3
"""Run the main local-neighbor artifact-to-RTL verification flow."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from openlane_flow import (
    export_role_lefs,
    prepare_block_openlane,
    prepare_role_macro_parent_openlane,
    run_openlane_docker,
    run_orfs_direct_droute_parent,
    write_role_macro_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz"
ENGINE_KERNELS = ["encoder", "transition", "decoder", "policy", "value"]

ROLES = ("encoder", "decoder", "transition", "policy", "value")
REQUIRED_DEPLOYMENT_FIELDS = (
    "observation_preprocess",
    "role_io",
    "action_postprocess",
    "online_update",
    "continuous_experiment",
)
REQUIRED_EXPERIMENT_FIELDS = (
    "clean_gate",
    "perturbation",
    "degradation_gate",
    "recovery_gate",
    "seeds",
)


def load_artifact(path: Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    with np.load(path, allow_pickle=False) as source:
        if "meta_json" not in source.files:
            raise ValueError("artifact has no meta_json")
        arrays = {name: np.asarray(source[name]) for name in source.files if name != "meta_json"}
        meta = json.loads(str(source["meta_json"].item()))
    if not isinstance(meta, dict):
        raise ValueError("meta_json must decode to an object")
    return arrays, meta


def numeric_format(meta: dict[str, object]) -> tuple[int, int, str]:
    transfer = meta.get("transfer")
    raw = transfer.get("numeric", "q4.10") if isinstance(transfer, dict) else "q4.10"
    if str(raw).startswith("mixed:q7.16_policy,q11.20_roles"):
        return 32, 20, str(raw)
    match = re.fullmatch(r"q(\d+)\.(\d+)", str(raw))
    if match is None:
        raise ValueError(f"unsupported numeric format: {raw}")
    integer_bits, fraction_bits = (int(value) for value in match.groups())
    return 1 + integer_bits + fraction_bits, fraction_bits, str(raw)


def add_gate(gates: dict[str, dict[str, object]], name: str, passed: bool, details: object) -> None:
    gates[name] = {"passed": bool(passed), "details": details}


def behavioral_recovery_details(experiment: object) -> tuple[bool, dict[str, object]]:
    """Require behavior-level recovery, not merely improving model loss."""
    if not isinstance(experiment, dict):
        return False, {"errors": ["continuous_experiment is not an object"]}
    clean = experiment.get("clean_gate")
    degradation = experiment.get("degradation_gate")
    recovery = experiment.get("recovery_gate")
    errors: list[str] = []
    for name, gate in (("clean_gate", clean), ("degradation_gate", degradation), ("recovery_gate", recovery)):
        if not isinstance(gate, dict) or gate.get("passed") is not True:
            errors.append(f"{name}.passed must be true")
    if not isinstance(recovery, dict) or recovery.get("behavioral") is not True:
        errors.append("recovery_gate.behavioral must be true")
    if not isinstance(recovery, dict) or recovery.get("adaptive_passed") is not True:
        errors.append("recovery_gate.adaptive_passed must be true")
    if isinstance(recovery, dict):
        frozen_failed = recovery.get("frozen_passed") is False
        measured_advantage = (
            recovery.get("causal_online_advantage") is True
            and isinstance(recovery.get("online_recovery_speedup"), (int, float))
            and float(recovery["online_recovery_speedup"]) > 1.0
        )
        if not (frozen_failed or measured_advantage):
            errors.append(
                "recovery_gate must show either frozen failure or a matched "
                "online recovery speedup greater than 1"
            )
    return not errors, {"errors": errors}


def centered_window(length: int, center_num: int, center_den: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    center = int(round(center_num / max(center_den, 1)))
    start = max(0, min(center - count // 2, length - count))
    return list(range(start, start + count))


def expected_local_mask(lower_width: int, upper_width: int, degree: int) -> np.ndarray:
    mask = np.zeros((lower_width, upper_width), dtype=bool)
    for lower in range(lower_width):
        for upper in centered_window(
            upper_width,
            lower * max(upper_width - 1, 0),
            max(lower_width - 1, 1),
            degree,
        ):
            mask[lower, upper] = True
    for upper in range(upper_width):
        for lower in centered_window(
            lower_width,
            upper * max(lower_width - 1, 0),
            max(upper_width - 1, 1),
            degree,
        ):
            mask[lower, upper] = True
    return mask


def audit(path: Path) -> dict[str, object]:
    arrays, meta = load_artifact(path)
    gates: dict[str, dict[str, object]] = {}
    errors: list[str] = []
    warnings: list[str] = []

    roles = meta.get("roles")
    if not isinstance(roles, dict):
        roles = {}
        errors.append("meta.roles is missing or not an object")
    missing_roles = [role for role in ROLES if role not in roles]
    add_gate(gates, "five_roles", not missing_roles, {"missing": missing_roles})

    role_summary: dict[str, object] = {}
    total_neurons = 0
    total_active_edges = 0
    total_saturated = 0
    total_parameters = 0
    observed_masks: list[tuple[str, int, int, np.ndarray]] = []
    try:
        q_bits, fraction_bits, numeric = numeric_format(meta)
    except ValueError as exc:
        errors.append(str(exc))
        q_bits, fraction_bits, numeric = 14, 10, "invalid"
    q_min = -(1 << (q_bits - 1))
    q_max = (1 << (q_bits - 1)) - 1
    scale = 1 << fraction_bits

    for role in ROLES:
        spec = roles.get(role)
        if not isinstance(spec, dict):
            continue
        widths_raw = spec.get("widths")
        activations_raw = spec.get("act_kinds")
        if not isinstance(widths_raw, list) or len(widths_raw) < 2:
            errors.append(f"{role}: invalid widths")
            continue
        widths = [int(value) for value in widths_raw]
        if not isinstance(activations_raw, list) or len(activations_raw) != len(widths):
            errors.append(f"{role}: act_kinds does not match widths")
        networks = int(spec.get("networks", 1))
        total_neurons += sum(widths) * networks
        role_edges = 0
        role_parameters = 0
        role_saturated = 0
        for layer, (lower, upper) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            mask_name = f"{role}_mask{layer}"
            mask = arrays.get(mask_name)
            if mask is None or mask.shape != (lower, upper):
                errors.append(f"{role}: {mask_name} missing or has wrong shape")
                continue
            if not np.all((mask == 0) | (mask == 1)):
                errors.append(f"{role}: {mask_name} is not binary")
            observed_masks.append((f"{role}.layer{layer}", lower, upper, mask.astype(bool)))
            role_edges += int(np.count_nonzero(mask)) * networks
            for network in range(networks):
                prefix = role if networks == 1 else f"{role}_net{network}"
                weight_name = f"{prefix}_W{layer}"
                bias_name = f"{prefix}_b{layer}"
                weight = arrays.get(weight_name)
                bias = arrays.get(bias_name)
                if weight is None or weight.shape != (lower, upper):
                    errors.append(f"{role}: {weight_name} missing or has wrong shape")
                    continue
                if bias is None or bias.shape != (upper,):
                    errors.append(f"{role}: {bias_name} missing or has wrong shape")
                    continue
                if not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias)):
                    errors.append(f"{role}: non-finite values in layer {layer}")
                if np.any(weight[mask == 0] != 0):
                    errors.append(f"{role}: {weight_name} has nonzero weights outside its mask")
                quantized_weight = np.rint(weight * scale)
                quantized_bias = np.rint(bias * scale)
                role_saturated += int(np.count_nonzero((quantized_weight < q_min) | (quantized_weight > q_max)))
                role_saturated += int(np.count_nonzero((quantized_bias < q_min) | (quantized_bias > q_max)))
                role_parameters += int(weight.size + bias.size)
        total_active_edges += role_edges
        total_saturated += role_saturated
        total_parameters += role_parameters
        role_summary[role] = {
            "widths": widths,
            "networks": networks,
            "logical_neurons": sum(widths) * networks,
            "active_edges": role_edges,
            "parameters": role_parameters,
            "values_outside_numeric_range": role_saturated,
        }

    add_gate(gates, "array_schema", not errors, {"errors": errors})
    add_gate(
        gates,
        "quantization_range",
        total_saturated == 0,
        {"numeric": numeric, "values_outside_range": total_saturated, "values_checked": total_parameters},
    )

    locality = meta.get("locality")
    declared_degree = locality.get("degree") if isinstance(locality, dict) else None
    role_degrees = locality.get("role_degrees", {}) if isinstance(locality, dict) else {}
    locality_enabled = isinstance(locality, dict) and locality.get("enabled") is True
    mismatched_masks: list[str] = []
    valid_degrees = True
    if locality_enabled:
        for name, lower, upper, observed in observed_masks:
            role = name.split(".", 1)[0]
            layer = int(name.rsplit("layer", 1)[1])
            role_spec = roles.get(role, {})
            degree = role_spec.get("local_degree") if isinstance(role_spec, dict) else None
            pair_degrees = role_spec.get("pair_degrees") if isinstance(role_spec, dict) else None
            if isinstance(pair_degrees, list) and layer < len(pair_degrees):
                degree = pair_degrees[layer]
            if degree is None and isinstance(role_degrees, dict):
                degree = role_degrees.get(role)
            if degree is None:
                degree = declared_degree
            if not isinstance(degree, int) or degree <= 0:
                valid_degrees = False
                mismatched_masks.append(name)
            elif not np.array_equal(observed, expected_local_mask(lower, upper, degree)):
                mismatched_masks.append(name)
    locality_passed = (
        locality_enabled
        and valid_degrees
        and not mismatched_masks
    )
    add_gate(
        gates,
        "locality_contract",
        locality_passed,
        {
            "enabled": locality_enabled,
            "declared_degree": declared_degree,
            "role_degrees": role_degrees,
            "mask_rule": "bidirectional_centered_window_union",
            "mismatched_masks": mismatched_masks,
        },
    )

    deployment = meta.get("deployment")
    missing_deployment = [
        field for field in REQUIRED_DEPLOYMENT_FIELDS
        if not isinstance(deployment, dict) or field not in deployment
    ]
    role_io = deployment.get("role_io") if isinstance(deployment, dict) else None
    online_update = deployment.get("online_update") if isinstance(deployment, dict) else None
    deployment_errors: list[str] = []
    if not isinstance(role_io, dict) or role_io.get("policy") != "encoded_state_to_raw_action":
        deployment_errors.append("role_io.policy must be encoded_state_to_raw_action")
    if not isinstance(online_update, dict) or online_update.get("batch_size") != 1:
        deployment_errors.append("online_update.batch_size must be 1")
    if isinstance(online_update, dict):
        if online_update.get("deployment_replay") is not False:
            deployment_errors.append("online_update.deployment_replay must be false")
        if online_update.get("deployment_autograd") is not False:
            deployment_errors.append("online_update.deployment_autograd must be false")
        plastic_roles = online_update.get("plastic_roles", [])
        if meta.get("format") == "walker2d_adaptive_recovery_capture_v2" and not {
            "transition", "value", "policy"
        }.issubset(set(plastic_roles)):
            deployment_errors.append(
                "adaptive recovery artifacts require plastic transition, value, and policy roles"
            )
    add_gate(
        gates,
        "deployment_contract",
        not missing_deployment and not deployment_errors,
        {"missing": missing_deployment, "errors": deployment_errors},
    )

    experiment = deployment.get("continuous_experiment") if isinstance(deployment, dict) else None
    missing_experiment = [
        field for field in REQUIRED_EXPERIMENT_FIELDS
        if not isinstance(experiment, dict) or field not in experiment
    ]
    behavioral_passed, behavioral_details = behavioral_recovery_details(experiment)
    add_gate(
        gates,
        "continuous_recovery_contract",
        not missing_experiment and behavioral_passed,
        {"missing": missing_experiment, **behavioral_details},
    )

    transfer = meta.get("transfer")
    source_paths: dict[str, object] = {}
    if isinstance(transfer, dict):
        for field in ("source_checkpoint", "qat_policy_state"):
            value = transfer.get(field)
            if value:
                candidate = Path(str(value))
                source_paths[field] = {"path": str(candidate), "exists": candidate.exists()}
    missing_sources = [name for name, item in source_paths.items() if not bool(item["exists"])]
    add_gate(gates, "source_provenance", bool(source_paths) and not missing_sources, source_paths)

    if not isinstance(deployment, dict):
        warnings.append("artifact translates parameters but does not completely define deployed behavior")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    required_for_golden = (
        "five_roles",
        "array_schema",
        "quantization_range",
        "locality_contract",
        "deployment_contract",
        "continuous_recovery_contract",
        "source_provenance",
    )
    passed = all(bool(gates[name]["passed"]) for name in required_for_golden)
    return {
        "artifact": str(path),
        "sha256": digest,
        "format": meta.get("format"),
        "task_name": meta.get("task_name"),
        "numeric": numeric,
        "logical_neurons": total_neurons,
        "active_edges": total_active_edges,
        "roles": role_summary,
        "gates": gates,
        "warnings": warnings,
        "golden_artifact_ready": passed,
    }


MANIFEST_Q_BITS = 14
MANIFEST_FRAC_BITS = 10
MANIFEST_Q_MIN = -(1 << (MANIFEST_Q_BITS - 1))
MANIFEST_Q_MAX = (1 << (MANIFEST_Q_BITS - 1)) - 1


def manifest_artifact_q_format(meta: dict[str, object]) -> tuple[int, int, str]:
    transfer = meta.get("transfer")
    numeric = transfer.get("numeric", "q4.10") if isinstance(transfer, dict) else "q4.10"
    match = re.fullmatch(r"q(\d+)\.(\d+)", str(numeric))
    if match is None:
        return MANIFEST_Q_BITS, MANIFEST_FRAC_BITS, "q4_10"
    integer_bits, frac_bits = (int(value) for value in match.groups())
    q_bits = 1 + integer_bits + frac_bits
    return q_bits, frac_bits, f"q{integer_bits}_{frac_bits}"


def manifest_parse_widths(value: str) -> list[int]:
    widths = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(widths) < 2:
        raise argparse.ArgumentTypeError("expected at least two comma-separated layer widths")
    if any(width <= 0 for width in widths):
        raise argparse.ArgumentTypeError("layer widths must be positive")
    return widths


def manifest_centered_window(length: int, center_num: int, center_den: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    center = int(round(center_num / max(center_den, 1)))
    start = center - (count // 2)
    start = max(0, min(start, length - count))
    return list(range(start, start + count))


def manifest_layer_pair_edges(lower_width: int, upper_width: int, degree: int) -> list[dict[str, int]]:
    """Return bidirectional local-window edges for a lower/upper layer pair.

    Edge entries are unique lower-to-upper weight connections. The bidirectional
    constraint means every lower neuron chooses nearby upper neurons and every
    upper neuron chooses nearby lower neurons; the union is used.
    """
    edge_set: set[tuple[int, int]] = set()
    for lower_idx in range(lower_width):
        center_num = lower_idx * max(upper_width - 1, 0)
        center_den = max(lower_width - 1, 1)
        for upper_idx in manifest_centered_window(upper_width, center_num, center_den, degree):
            edge_set.add((lower_idx, upper_idx))
    for upper_idx in range(upper_width):
        center_num = upper_idx * max(lower_width - 1, 0)
        center_den = max(upper_width - 1, 1)
        for lower_idx in manifest_centered_window(lower_width, center_num, center_den, degree):
            edge_set.add((lower_idx, upper_idx))
    return [
        {"lower": lower_idx, "upper": upper_idx}
        for lower_idx, upper_idx in sorted(edge_set)
    ]


def build_local_manifest(widths: list[int], degree: int, networks: int) -> dict[str, object]:
    pairs = []
    total_active = 0
    total_possible = 0
    for layer_idx in range(len(widths) - 1):
        lower_width = widths[layer_idx]
        upper_width = widths[layer_idx + 1]
        edges = manifest_layer_pair_edges(lower_width, upper_width, degree)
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


def manifest_artifact_role_spec(meta: dict[str, object], kernel: str) -> dict[str, object] | None:
    roles = meta.get("roles")
    if not isinstance(roles, dict):
        return None
    spec = roles.get(kernel)
    if not isinstance(spec, dict):
        return None
    return spec


def manifest_kernel_widths(kernel: str, hidden: int, meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        spec = manifest_artifact_role_spec(meta, kernel)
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


def manifest_kernel_act_kinds(kernel: str, widths: list[int], meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        spec = manifest_artifact_role_spec(meta, kernel)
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
    q_bits, frac_bits, numeric_name = manifest_artifact_q_format(meta)
    q_min = -(1 << (q_bits - 1))
    q_max = (1 << (q_bits - 1)) - 1

    def quantize(value: float) -> int:
        return int(np.clip(np.rint(float(value) * (1 << frac_bits)), q_min, q_max))
    hidden = int(meta["hidden"])
    widths = manifest_kernel_widths(kernel, hidden, meta)
    manifest = build_local_manifest(widths, degree, networks)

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
    manifest["act_kinds"] = manifest_kernel_act_kinds(kernel, widths, meta)
    role_spec = manifest_artifact_role_spec(meta, kernel)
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


def write_manifest_markdown(path: Path, manifest: dict[str, object]) -> None:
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


TB_FRAC_BITS = 10
TB_Q_ONE = 1 << TB_FRAC_BITS
TB_Q_MAX = (1 << 13) - 1
TB_Q_MIN = -(1 << 13)


def tb_q_sat(value: int) -> int:
    return max(TB_Q_MIN, min(TB_Q_MAX, int(value)))


def tb_q_add(a: int, b: int) -> int:
    return tb_q_sat(a + b)


def tb_q_sub(a: int, b: int) -> int:
    return tb_q_sat(a - b)


def tb_q_mul(a: int, b: int) -> int:
    product = int(a) * int(b)
    half = 1 << (TB_FRAC_BITS - 1)
    magnitude = (abs(product) + half) >> TB_FRAC_BITS
    return tb_q_sat(magnitude if product >= 0 else -magnitude)


def tb_q_phi(value: int, act_kind: int) -> int:
    if act_kind == 1:
        return 0 if value < 0 else value
    return value


def tb_q_phi_prime(value: int, act_kind: int) -> int:
    if act_kind == 1:
        return TB_Q_ONE if value > 0 else 0
    return TB_Q_ONE


def tb_q_from_float(value: float) -> int:
    return tb_q_sat(round(value * TB_Q_ONE))


def tb_clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def simulate_reference_tb(
    manifest: dict[str, object],
    *,
    ticks: int,
    act_kind: int,
    gamma_q: int,
    alpha_q: int,
    learn: bool,
    initial_x_q: dict[int, list[int]] | None = None,
) -> tuple[
    list[list[list[int]]],
    list[list[list[int]]],
    list[list[list[int]]],
    list[list[list[int]]],
    list[int],
]:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    max_width = max(widths)
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_lists: list[list[tuple[int, int]]] = []
    for pair in pairs:
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        edge_lists.append([(int(edge["lower"]), int(edge["upper"])) for edge in edges])  # type: ignore[index]
    act_kinds = [int(v) for v in manifest.get("act_kinds", [act_kind for _ in range(layers)])]  # type: ignore[arg-type]
    if len(act_kinds) != layers:
        raise ValueError("act_kinds must match layer count")

    x = [[0 for _ in range(max_width)] for _ in range(layers)]
    eps = [[0 for _ in range(max_width)] for _ in range(layers)]
    raw_bias = manifest.get("init_bias_q")
    if raw_bias is None:
        bias = [[0 for _ in range(max_width)] for _ in range(layers)]
    else:
        bias = [
            [int(v) for v in row] + [0] * (max_width - len(row))  # type: ignore[arg-type]
            for row in raw_bias  # type: ignore[union-attr]
        ]
    weights = [
        [int(edge.get("weight_q", TB_Q_ONE)) for edge in edges]  # type: ignore[union-attr]
        for edges in [pair["edges"] for pair in pairs]  # type: ignore[index]
    ]

    default_init = [
        tb_q_from_float(1.0),
        tb_q_from_float(-0.5),
        tb_q_from_float(0.25),
        tb_q_from_float(0.0),
        tb_q_from_float(0.75),
        tb_q_from_float(-1.0),
        tb_q_from_float(0.125),
        tb_q_from_float(0.5),
    ]
    init = default_init[: widths[0]]
    if initial_x_q is None:
        for idx, value in enumerate(init):
            x[0][idx] = value
    else:
        init = []
        for layer_idx, values in initial_x_q.items():
            if layer_idx < 0 or layer_idx >= layers:
                raise ValueError(f"initial layer {layer_idx} outside layer range")
            if len(values) > widths[layer_idx]:
                raise ValueError(f"too many initial values for layer {layer_idx}")
            for idx, value in enumerate(values):
                x[layer_idx][idx] = tb_q_sat(value)

    x_trace: list[list[list[int]]] = []
    eps_trace: list[list[list[int]]] = []
    bias_trace: list[list[list[int]]] = []
    weight_trace: list[list[list[int]]] = []

    for _ in range(ticks):
        mu = [[bias[l][i] for i in range(max_width)] for l in range(layers)]
        back = [[0 for _ in range(max_width)] for _ in range(layers)]
        next_eps = [[0 for _ in range(max_width)] for _ in range(layers)]
        next_x = [[0 for _ in range(max_width)] for _ in range(layers)]

        for lp, edges in enumerate(edge_lists):
            for edge_idx, (lower, upper) in enumerate(edges):
                mu[lp + 1][upper] = tb_q_add(
                    mu[lp + 1][upper],
                    tb_q_mul(weights[lp][edge_idx], tb_q_phi(x[lp][lower], act_kinds[lp])),
                )

        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                next_eps[layer_idx][idx] = tb_q_sub(x[layer_idx][idx], mu[layer_idx][idx])

        for lp, edges in enumerate(edge_lists):
            for edge_idx, (lower, upper) in enumerate(edges):
                back[lp][lower] = tb_q_add(back[lp][lower], tb_q_mul(weights[lp][edge_idx], next_eps[lp + 1][upper]))

        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                next_x[layer_idx][idx] = tb_q_add(x[layer_idx][idx], tb_q_mul(gamma_q, tb_q_sub(tb_q_mul(tb_q_phi_prime(x[layer_idx][idx], act_kinds[layer_idx]), back[layer_idx][idx]), next_eps[layer_idx][idx])))

        if learn:
            for layer_idx, width in enumerate(widths):
                for idx in range(width):
                    bias[layer_idx][idx] = tb_q_add(bias[layer_idx][idx], tb_q_mul(alpha_q, next_eps[layer_idx][idx]))
            for lp, edges in enumerate(edge_lists):
                for edge_idx, (lower, upper) in enumerate(edges):
                    weights[lp][edge_idx] = tb_q_add(
                        weights[lp][edge_idx],
                        tb_q_mul(tb_q_mul(alpha_q, next_eps[lp + 1][upper]), tb_q_phi(x[lp][lower], act_kinds[lp])),
                    )

        x = next_x
        eps = next_eps
        x_trace.append([row[:] for row in x])
        eps_trace.append([row[:] for row in eps])
        bias_trace.append([row[:] for row in bias])
        weight_trace.append([row[:] for row in weights])

    return x_trace, eps_trace, bias_trace, weight_trace, init[: widths[0]]


def tb_sv_q(value: int) -> str:
    return f"-14'sd{abs(value)}" if value < 0 else f"14'sd{value}"


def write_reference_tb(path: Path, *, module: str, manifest: dict[str, object], ticks: int, act_kind: int, gamma_q: int, alpha_q: int, learn: bool) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = tb_clog2_width(networks)
    layer_addr_w = tb_clog2_width(len(widths))
    idx_addr_w = tb_clog2_width(max_width)
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    active_edges_total = int(manifest["active_edges_per_network"])
    logical_neurons_total = int(manifest["logical_neurons_total"])
    x_trace, eps_trace, bias_trace, weight_trace, init = simulate_reference_tb(
        manifest,
        ticks=ticks,
        act_kind=act_kind,
        gamma_q=gamma_q,
        alpha_q=alpha_q,
        learn=learn,
    )
    tb_module = f"tb_{module}_learn_equiv" if learn else f"tb_{module}_equiv"

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        f"  logic learn_enable_i = 1'b{1 if learn else 0};",
        f"  logic signed [13:0] alpha_q_i = {tb_sv_q(alpha_q)};",
        f"  logic signed [13:0] gamma_q_i = {tb_sv_q(gamma_q)};",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic tick_o;",
        f"  logic signed [{networks * max_width * 14 - 1}:0] final_x_flat_q_o;",
        f"  logic signed [{networks * len(widths) * max_width * 14 - 1}:0] all_x_flat_q_o;",
        "  logic [31:0] active_edges_per_network_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} #(.ACT_KIND({act_kind})) dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .load_x_i(load_x_i),",
        "    .load_network_i(load_network_i),",
        "    .load_layer_i(load_layer_i),",
        "    .load_index_i(load_index_i),",
        "    .load_value_q_i(load_value_q_i),",
        "    .tick_o(tick_o),",
        "    .final_x_flat_q_o(final_x_flat_q_o),",
        "    .all_x_flat_q_o(all_x_flat_q_o),",
        "    .active_edges_per_network_o(active_edges_per_network_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
        "    begin",
        "      @(negedge clk);",
        "      load_network_i = '0;",
        "      load_layer_i = layer;",
        "      load_index_i = idx;",
        "      load_value_q_i = value;",
        "      load_x_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      load_x_i = 1'b0;",
        "    end",
        "  endtask",
        "",
        "  task automatic do_tick;",
        "    begin",
        "      @(negedge clk);",
        "      tick_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      tick_i = 1'b0;",
        "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
        "        @(posedge clk);",
        "        if (tick_o) begin",
        "          @(negedge clk);",
        "          #1;",
        "          return;",
        "        end",
        "      end",
        "      $fatal(1, \"timeout waiting for tick_o\");",
        "      #1;",
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    repeat (2) @(posedge clk);",
        "    rst_n = 1'b1;",
        "    repeat (1) @(posedge clk);",
        "",
        f"    if (active_edges_per_network_o !== 32'd{active_edges_total}) $fatal(1, \"edge count mismatch\");",
        f"    if (logical_neurons_total_o !== 32'd{logical_neurons_total}) $fatal(1, \"neuron count mismatch\");",
    ]
    for idx, value in enumerate(init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {tb_sv_q(value)});")
    lines.append("")

    for tick_idx in range(ticks):
        lines.extend([f"    do_tick;  // Python reference tick {tick_idx + 1}"])
        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                x_expected = x_trace[tick_idx][layer_idx][idx]
                eps_expected = eps_trace[tick_idx][layer_idx][idx]
                lines.append(
                    f"    if (dut.x_state_q[0][{layer_idx}][{idx}] !== {tb_sv_q(x_expected)}) "
                    f"$fatal(1, \"x mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.x_state_q[0][{layer_idx}][{idx}]);"
                )
                lines.append(
                    f"    if (dut.eps_q[0][{layer_idx}][{idx}] !== {tb_sv_q(eps_expected)}) "
                    f"$fatal(1, \"eps mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.eps_q[0][{layer_idx}][{idx}]);"
                )
                if learn:
                    bias_expected = bias_trace[tick_idx][layer_idx][idx]
                    lines.append(
                        f"    if (dut.bias_q[0][{layer_idx}][{idx}] !== {tb_sv_q(bias_expected)}) "
                        f"$fatal(1, \"bias mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.bias_q[0][{layer_idx}][{idx}]);"
                    )
        if learn:
            for pair_idx, edge_count in enumerate(edge_counts):
                for edge_idx in range(edge_count):
                    weight_expected = weight_trace[tick_idx][pair_idx][edge_idx]
                    lines.append(
                        f"    if (dut.weight_q[0][{pair_idx}][{edge_idx}] !== {tb_sv_q(weight_expected)}) "
                        f"$fatal(1, \"weight mismatch tick {tick_idx + 1} pair{pair_idx} e{edge_idx}: got %0d\", dut.weight_q[0][{pair_idx}][{edge_idx}]);"
                    )
        lines.append("")

    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def sv_ident(value: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_$]", "_", value)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_verilator(
    testbench: str,
    top_module: str,
    *extra: str,
    env: dict[str, str] | None = None,
) -> None:
    """Build and run one generated SystemVerilog testbench."""
    effective_env = os.environ.copy() if env is None else env
    missing = [tool for tool in ("verilator", "g++", "make") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(f"missing RTL test dependencies: {', '.join(missing)}")

    testbench_path = Path(testbench)
    if not testbench_path.is_absolute():
        testbench_path = ROOT / testbench_path
    build_dir = Path(effective_env.get("VERILATOR_MDIR", "obj_dir"))
    if not build_dir.is_absolute():
        build_dir = ROOT / build_dir
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / f"V{top_module}"

    separator = extra.index("--") if "--" in extra else len(extra)
    verilator_extra = list(extra[:separator])
    simulation_extra = list(extra[separator + 1 :]) if separator < len(extra) else []
    flags = [
        "-sv", "--binary", "--timing", "-Wno-fatal",
        "-Wno-TIMESCALEMOD", "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND",
        "-Wno-DECLFILENAME", "-Wno-GENUNNAMED", "-Wno-VARHIDDEN",
        "-Wno-PROCASSINIT", "-Wno-UNUSEDSIGNAL", "-Wno-UNOPTFLAT",
        "-Wno-UNSIGNED", "-Wno-UNDRIVEN", "-Wno-LATCH",
        "-Wno-WIDTHCONCAT", "--Mdir", str(build_dir),
    ]
    optional_flags = {
        "VERILATOR_BUILD_JOBS": "--build-jobs",
        "VERILATOR_VERILATE_JOBS": "--verilate-jobs",
        "VERILATOR_THREADS": "--threads",
        "VERILATOR_OUTPUT_SPLIT": "--output-split",
        "VERILATOR_OUTPUT_SPLIT_CFUNCS": "--output-split-cfuncs",
    }
    for variable, flag in optional_flags.items():
        if effective_env.get(variable):
            flags.extend((flag, effective_env[variable]))

    if effective_env.get("VERILATOR_REUSE_BINARY", "0") != "1" or not binary.is_file():
        run(
            [
                "verilator", *flags, *verilator_extra, str(testbench_path),
                "--top-module", top_module,
            ],
            env=effective_env,
        )
    run([str(binary), *simulation_extra], env=effective_env)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def sv_q(value: int) -> str:
    return f"-14'sd{abs(int(value))}" if int(value) < 0 else f"14'sd{int(value)}"


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="ascii"))

def write_pkg(path: Path, *, module: str, manifest: dict[str, object]) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    max_edges = max(edge_counts) if edge_counts else 1
    layers = len(widths)
    max_width = max(widths)
    edge_addr_w = clog2_width(max_width)
    act_kinds = [int(v) for v in manifest.get("act_kinds", [1 for _ in range(layers)])]  # type: ignore[arg-type]
    if len(act_kinds) != layers:
        raise ValueError("act_kinds must match layer count")
    networks = int(manifest["networks"])
    raw_bias_by_network = manifest.get("init_bias_q_by_network")
    if raw_bias_by_network is None:
        raw_bias = manifest.get("init_bias_q")
        base_bias = (
            [[0 for _ in range(max_width)] for _ in range(layers)]
            if raw_bias is None
            else [
                [int(v) for v in row] + [0] * (max_width - len(row))  # type: ignore[arg-type]
                for row in raw_bias  # type: ignore[union-attr]
            ]
        )
        init_bias = [[row.copy() for row in base_bias] for _ in range(networks)]
    else:
        init_bias = [
            [
                [int(v) for v in row] + [0] * (max_width - len(row))
                for row in network_rows
            ]
            for network_rows in raw_bias_by_network  # type: ignore[union-attr]
        ]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"package {module}_pkg;",
        "  typedef logic signed [13:0] q_t;",
        "  typedef logic signed [27:0] qwide_t;",
        "  typedef struct packed {",
        f"    logic [{edge_addr_w - 1}:0] lower;",
        f"    logic [{edge_addr_w - 1}:0] upper;",
        "  } edge_t;",
        "",
        "  localparam int FRAC_BITS = 10;",
        "  localparam q_t Q_ZERO = 14'sd0;",
        "  localparam q_t Q_ONE = 14'sd1024;",
        "  localparam q_t Q_MAX = 14'sh1fff;",
        "  localparam q_t Q_MIN = 14'sh2000;",
        f"  localparam int LAYERS = {layers};",
        f"  localparam int NETWORKS = {networks};",
        f"  localparam int DEGREE = {int(manifest['degree'])};",
        f"  localparam int MAX_WIDTH = {max_width};",
        f"  localparam int MAX_EDGES = {max_edges};",
        "",
        f"  localparam int WIDTHS [0:{layers - 1}] = '{{{', '.join(str(v) for v in widths)}}};",
        f"  localparam int ACT_KINDS [0:{layers - 1}] = '{{{', '.join(str(v) for v in act_kinds)}}};",
        f"  localparam int EDGE_COUNTS [0:{layers - 2}] = '{{{', '.join(str(v) for v in edge_counts)}}};",
        "",
        f"  localparam edge_t EDGES [0:{layers - 2}][0:{max_edges - 1}] = '{{",
    ]
    for pair_idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        edge_items = []
        for edge in edges:
            assert isinstance(edge, dict)
            edge_items.append(f"'{{{edge_addr_w}'d{int(edge['lower'])}, {edge_addr_w}'d{int(edge['upper'])}}}")
        while len(edge_items) < max_edges:
            edge_items.append(f"'{{{edge_addr_w}'d0, {edge_addr_w}'d0}}")
        suffix = "," if pair_idx != len(pairs) - 1 else ""
        edge_text = ",\n      ".join(edge_items)
        lines.append(f"    '{{{edge_text}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            f"  localparam q_t INIT_WEIGHT_Q [0:{networks - 1}][0:{layers - 2}][0:{max_edges - 1}] = '{{",
        ]
    )
    for network in range(networks):
        pair_rows = []
        for pair in pairs:
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            weight_items = []
            for edge in edges:
                assert isinstance(edge, dict)
                by_network = edge.get("weight_q_by_network")
                value = (
                    int(by_network[network])  # type: ignore[index]
                    if isinstance(by_network, list)
                    else int(edge.get("weight_q", 1024))
                )
                weight_items.append(sv_q(value))
            while len(weight_items) < max_edges:
                weight_items.append("14'sd0")
            weight_text = ",\n        ".join(weight_items)
            pair_rows.append(f"'{{{weight_text}}}")
        suffix = "," if network != networks - 1 else ""
        pair_text = ",\n      ".join(pair_rows)
        lines.append(f"    '{{{pair_text}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            f"  localparam q_t INIT_BIAS_Q [0:{networks - 1}][0:{layers - 1}][0:{max_width - 1}] = '{{",
        ]
    )
    for network, network_rows in enumerate(init_bias):
        layer_rows = []
        for row in network_rows:
            items = [sv_q(value) for value in row[:max_width]]
            layer_rows.append(f"'{{{', '.join(items)}}}")
        suffix = "," if network != networks - 1 else ""
        lines.append(f"    '{{{', '.join(layer_rows)}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            "  function automatic q_t q_sat(input qwide_t value);",
            "    begin",
            "      if (value > $signed({{14{Q_MAX[13]}}, Q_MAX})) q_sat = Q_MAX;",
            "      else if (value < $signed({{14{Q_MIN[13]}}, Q_MIN})) q_sat = Q_MIN;",
            "      else q_sat = value[13:0];",
            "    end",
            "  endfunction",
            "",
            "  function automatic q_t q_add(input q_t a, input q_t b);",
            "    q_add = q_sat(qwide_t'(a) + qwide_t'(b));",
            "  endfunction",
            "",
            "  function automatic q_t q_sub(input q_t a, input q_t b);",
            "    q_sub = q_sat(qwide_t'(a) - qwide_t'(b));",
            "  endfunction",
            "",
            "  function automatic q_t q_mul(input q_t a, input q_t b);",
            "    qwide_t product;",
            "    qwide_t rounded;",
            "    begin",
            "      product = $signed(a) * $signed(b);",
            "      if (product >= 0) q_mul = q_sat((product + 28'sd512) >>> FRAC_BITS);",
            "      else q_mul = q_sat(-(((-product) + 28'sd512) >>> FRAC_BITS));",
            "    end",
            "  endfunction",
            "",
            "  function automatic q_t q_relu(input q_t value);",
            "    q_relu = value[13] ? Q_ZERO : value;",
            "  endfunction",
            "",
            "  function automatic q_t q_relu_prime(input q_t value);",
            "    q_relu_prime = (value[13] || value == Q_ZERO) ? Q_ZERO : Q_ONE;",
            "  endfunction",
            "",
            "  function automatic q_t q_phi(input q_t value, input int act_kind);",
            "    if (act_kind == 1) q_phi = q_relu(value);",
            "    else q_phi = value;",
            "  endfunction",
            "",
            "  function automatic q_t q_phi_prime(input q_t value, input int act_kind);",
            "    if (act_kind == 1) q_phi_prime = q_relu_prime(value);",
            "    else q_phi_prime = Q_ONE;",
            "  endfunction",
            "endpackage",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_reference_role_rtl(
    path: Path,
    *,
    module: str,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    act_kinds = [int(v) for v in manifest["act_kinds"]]  # type: ignore[index]
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    pair_addr_w = clog2_width(max(layers - 1, 1))
    edge_addr_w = clog2_width(max_edges)
    can_learn_bias = "1'b1" if (not frozen_params and learn_mode in {"full", "bias-only"}) else "1'b0"
    can_learn_weight = "1'b1" if (not frozen_params and learn_mode == "full") else "1'b0"
    weight_ref = "INIT_WEIGHT_Q[net_idx][pair_idx][edge_idx]" if frozen_params else "weight_q[net_idx][pair_idx][edge_idx]"
    bias_ref = "INIT_BIAS_Q[net_idx][layer_idx][idx]" if frozen_params else "bias_q[net_idx][layer_idx][idx]"
    bias_reset = "            /* frozen params: bias uses INIT_BIAS_Q directly */" if frozen_params else "            bias_q[n][l][i] <= INIT_BIAS_Q[n][l][i];"
    weight_reset = "            /* frozen params: weight uses INIT_WEIGHT_Q directly */" if frozen_params else "            weight_q[n][lp][e] <= INIT_WEIGHT_Q[n][lp][e];"
    bias_update = "          /* frozen params: no bias update */" if frozen_params else "          bias_q[net_idx][layer_idx][idx] <= q_add(bias_q[net_idx][layer_idx][idx], mul_y);"
    weight_update = "          /* frozen params: no weight update */" if frozen_params else "          weight_q[net_idx][pair_idx][edge_idx] <= q_add(weight_q[net_idx][pair_idx][edge_idx], mul_y);"

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"`include \"{module}_pkg.sv\"",
        "",
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {module}_pkg::*;",
        "",
        "  typedef enum logic [3:0] {",
        "    S_IDLE,",
        "    S_INIT,",
        "    S_PRED,",
        "    S_EPS,",
        "    S_BACK,",
        "    S_STATE_DERIV,",
        "    S_STATE_APPLY,",
        "    S_BIAS,",
        "    S_WUP_ALPHA,",
        "    S_WUP_APPLY,",
        "    S_DONE",
        "  } st_e;",
        "",
        "  st_e st;",
        f"  logic [{net_addr_w - 1}:0] net_idx;",
        f"  logic [{layer_addr_w - 1}:0] layer_idx;",
        f"  logic [{idx_addr_w - 1}:0] idx;",
        f"  logic [{pair_addr_w - 1}:0] pair_idx;",
        f"  logic [{edge_addr_w - 1}:0] edge_idx;",
        "  int lower_idx;",
        "  int upper_idx;",
        "  int upper_layer_idx;",
        "  q_t state_drive_q;",
        "  q_t learn_delta_q;",
        "",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t x_tick_q  [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t back_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "",
        "  q_t mul_a;",
        "  q_t mul_b;",
        "  q_t mul_y;",
        "",
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  generate",
        "    for (genvar all_n = 0; all_n < NETWORKS; all_n++) begin : G_ALL_OUT_N",
        "      for (genvar all_l = 0; all_l < LAYERS; all_l++) begin : G_ALL_OUT_L",
        "        for (genvar all_i = 0; all_i < MAX_WIDTH; all_i++) begin : G_ALL_OUT_I",
        "          if (all_i < WIDTHS[all_l]) begin : G_ACTIVE_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = x_state_q[all_n][all_l][all_i];",
        "          end else begin : G_UNUSED_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end",
        "    for (genvar out_n = 0; out_n < NETWORKS; out_n++) begin : G_FINAL_OUT_N",
        "      for (genvar out_i = 0; out_i < MAX_WIDTH; out_i++) begin : G_FINAL_OUT_I",
        "        if (out_i < WIDTHS[LAYERS-1]) begin : G_ACTIVE_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = x_state_q[out_n][LAYERS-1][out_i];",
        "        end else begin : G_UNUSED_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = Q_ZERO;",
        "        end",
        "      end",
        "    end",
        "  endgenerate",
        "",
        "  always_comb begin",
        "    lower_idx = int'(EDGES[pair_idx][edge_idx].lower);",
        "    upper_idx = int'(EDGES[pair_idx][edge_idx].upper);",
        "    upper_layer_idx = int'(pair_idx) + 1;",
        "    mul_a = Q_ZERO;",
        "    mul_b = Q_ZERO;",
        "    unique case (st)",
        "      S_PRED: begin",
        f"        mul_a = {weight_ref};",
        "        mul_b = q_phi(x_tick_q[net_idx][pair_idx][lower_idx], ACT_KINDS[pair_idx]);",
        "      end",
        "      S_BACK: begin",
        f"        mul_a = {weight_ref};",
        "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      S_STATE_DERIV: begin",
        "        mul_a = q_phi_prime(x_tick_q[net_idx][layer_idx][idx], ACT_KINDS[layer_idx]);",
        "        mul_b = back_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_STATE_APPLY: begin",
        "        mul_a = gamma_q_i;",
        "        mul_b = state_drive_q;",
        "      end",
        "      S_BIAS: begin",
        "        mul_a = alpha_q_i;",
        "        mul_b = eps_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_WUP_ALPHA: begin",
        "        mul_a = alpha_q_i;",
        "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      S_WUP_APPLY: begin",
        "        mul_a = learn_delta_q;",
        "        mul_b = q_phi(x_tick_q[net_idx][pair_idx][lower_idx], ACT_KINDS[pair_idx]);",
        "      end",
        "      default: begin",
        "        mul_a = Q_ZERO;",
        "        mul_b = Q_ZERO;",
        "      end",
        "    endcase",
        "  end",
        "  assign mul_y = q_mul(mul_a, mul_b);",
        "",
        "  task automatic advance_neuron(input st_e next_state);",
        "    begin",
        "      if (int'(idx) + 1 < WIDTHS[layer_idx]) begin",
        "        idx <= idx + 1'b1;",
        "      end else begin",
        "        idx <= '0;",
        "        if (int'(layer_idx) + 1 < LAYERS) begin",
        "          layer_idx <= layer_idx + 1'b1;",
        "        end else begin",
        "          layer_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  task automatic advance_edge(input st_e next_state);",
        "    begin",
        "      if (int'(edge_idx) + 1 < EDGE_COUNTS[pair_idx]) begin",
        "        edge_idx <= edge_idx + 1'b1;",
        "      end else begin",
        "        edge_idx <= '0;",
        "        if (int'(pair_idx) + 1 < LAYERS - 1) begin",
        "          pair_idx <= pair_idx + 1'b1;",
        "        end else begin",
        "          pair_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      net_idx <= '0;",
        "      layer_idx <= '0;",
        "      idx <= '0;",
        "      pair_idx <= '0;",
        "      edge_idx <= '0;",
        "      state_drive_q <= Q_ZERO;",
        "      learn_delta_q <= Q_ZERO;",
        "      for (int n = 0; n < NETWORKS; n++) begin",
        "        for (int l = 0; l < LAYERS; l++) begin",
        "          for (int i = 0; i < MAX_WIDTH; i++) begin",
        "            x_state_q[n][l][i] <= Q_ZERO;",
        "            x_tick_q[n][l][i] <= Q_ZERO;",
        "            eps_q[n][l][i] <= Q_ZERO;",
        bias_reset,
        "            mu_q[n][l][i] <= Q_ZERO;",
        "            back_q[n][l][i] <= Q_ZERO;",
        "          end",
        "        end",
        "        for (int lp = 0; lp < LAYERS - 1; lp++) begin",
        "          for (int e = 0; e < MAX_EDGES; e++) begin",
        weight_reset,
        "          end",
        "        end",
        "      end",
        "    end else begin",
        "      tick_o <= 1'b0;",
        "      if (load_x_i && st == S_IDLE &&",
        "          (int'(load_network_i) < NETWORKS) &&",
        "          (int'(load_layer_i) < LAYERS) &&",
        "          (int'(load_index_i) < WIDTHS[load_layer_i])) begin",
        "        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;",
        "      end",
        "",
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        "            net_idx <= '0;",
        "            layer_idx <= '0;",
        "            idx <= '0;",
        "            pair_idx <= '0;",
        "            edge_idx <= '0;",
        "            st <= S_INIT;",
        "          end",
        "        end",
        "",
        "        S_INIT: begin",
        "          x_tick_q[net_idx][layer_idx][idx] <= x_state_q[net_idx][layer_idx][idx];",
        f"          mu_q[net_idx][layer_idx][idx] <= {bias_ref};",
        "          back_q[net_idx][layer_idx][idx] <= Q_ZERO;",
        "          advance_neuron(S_PRED);",
        "        end",
        "",
        "        S_PRED: begin",
        "          mu_q[net_idx][upper_layer_idx][upper_idx] <= q_add(mu_q[net_idx][upper_layer_idx][upper_idx], mul_y);",
        "          advance_edge(S_EPS);",
        "        end",
        "",
        "        S_EPS: begin",
        "          eps_q[net_idx][layer_idx][idx] <= q_sub(x_tick_q[net_idx][layer_idx][idx], mu_q[net_idx][layer_idx][idx]);",
        "          advance_neuron(S_BACK);",
        "        end",
        "",
        "        S_BACK: begin",
        "          back_q[net_idx][pair_idx][lower_idx] <= q_add(back_q[net_idx][pair_idx][lower_idx], mul_y);",
        "          advance_edge(S_STATE_DERIV);",
        "        end",
        "",
        "        S_STATE_DERIV: begin",
        "          state_drive_q <= q_sub(mul_y, eps_q[net_idx][layer_idx][idx]);",
        "          st <= S_STATE_APPLY;",
        "        end",
        "",
        "        S_STATE_APPLY: begin",
        "          x_state_q[net_idx][layer_idx][idx] <= q_add(x_tick_q[net_idx][layer_idx][idx], mul_y);",
        "          st <= S_STATE_DERIV;",
        f"          advance_neuron((learn_enable_i && {can_learn_bias}) ? S_BIAS : S_DONE);",
        "        end",
        "",
        "        S_BIAS: begin",
        bias_update,
        f"          advance_neuron({can_learn_weight} ? S_WUP_ALPHA : S_DONE);",
        "        end",
        "",
        "        S_WUP_ALPHA: begin",
        "          learn_delta_q <= mul_y;",
        "          st <= S_WUP_APPLY;",
        "        end",
        "",
        "        S_WUP_APPLY: begin",
        weight_update,
        "          st <= S_WUP_ALPHA;",
        "          advance_edge(S_DONE);",
        "        end",
        "",
        "        S_DONE: begin",
        "          tick_o <= 1'b1;",
        "          st <= S_IDLE;",
        "        end",
        "",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    if not frozen_params:
        insert_at = lines.index("  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];")
        lines[insert_at:insert_at] = [
            "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
            "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")




def write_local_core_role_rtl(
    path: Path,
    *,
    module: str,
    pkg_module: str,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    act_kinds = [int(v) for v in manifest["act_kinds"]]  # type: ignore[index]
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    role_latency = 4 * total_neurons + 2 * active_edges + 1
    latency_w = clog2_width(role_latency + 1)
    core_module = sv_ident(f"{module}_neuron_core")
    synapse_module = sv_ident(f"{module}_synapse_core")

    wire_lines: list[str] = []
    inst_lines: list[str] = []
    output_lines: list[str] = []
    mu_init_lines: list[str] = []
    pred_lines: list[str] = []
    back_lines: list[str] = []
    param_lines: list[str] = []
    param_reset_lines: list[str] = []
    param_update_lines: list[str] = []
    debug_lines: list[str] = []
    can_learn_bias = (not frozen_params) and learn_mode in {"full", "bias-only"}
    can_learn_weight = (not frozen_params) and learn_mode == "full"
    synapse_wrapper_lines: list[str] = []
    neuron_wrapper_lines: list[str] = []
    for act_kind in sorted(set(act_kinds)):
        synapse_wrapper = sv_ident(f"{synapse_module}_act{act_kind}")
        synapse_wrapper_lines.extend(
            [
                "(* keep_hierarchy *)",
                f"module {synapse_wrapper} (",
                "    input logic clk, input logic rst_n, input logic state_reset_i, input logic update_i,",
                "    input logic signed [13:0] alpha_q_i, input logic signed [13:0] init_weight_q_i,",
                "    input logic signed [13:0] lower_x_q_i, input logic signed [13:0] upper_eps_q_i,",
                "    output logic signed [13:0] weight_q_o, output logic signed [13:0] pred_q_o,",
                "    output logic signed [13:0] back_q_o",
                ");",
                f"  {synapse_module} #(.ACT_KIND_LOCAL({act_kind})) u_core (.*);",
                "endmodule",
                "",
            ]
        )
        neuron_wrapper = sv_ident(f"{core_module}_act{act_kind}")
        neuron_wrapper_lines.extend(
            [
                "(* keep_hierarchy *)",
                f"module {neuron_wrapper} (",
                "    input logic clk, input logic rst_n, input logic state_reset_i, input logic load_i,",
                "    input logic signed [13:0] load_value_q_i, input logic update_i,",
                "    input logic signed [13:0] gamma_q_i, input logic signed [13:0] mu_q_i,",
                "    input logic signed [13:0] back_q_i, output logic signed [13:0] x_q_o,",
                "    output logic signed [13:0] eps_q_o, output logic signed [13:0] eps_state_q_o",
                ");",
                f"  {core_module} #(.ACT_KIND_LOCAL({act_kind})) u_core (.*);",
                "endmodule",
                "",
            ]
        )
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(max_width):
                x_name = sv_ident(f"x_n{n}_l{l}_i{i}")
                eps_name = sv_ident(f"eps_n{n}_l{l}_i{i}")
                eps_state_name = sv_ident(f"eps_state_n{n}_l{l}_i{i}")
                mu_name = sv_ident(f"mu_n{n}_l{l}_i{i}")
                back_name = sv_ident(f"back_n{n}_l{l}_i{i}")
                wire_lines.extend([f"  q_t {x_name};", f"  q_t {eps_name};", f"  q_t {eps_state_name};", f"  q_t {mu_name};", f"  q_t {back_name};"])
                dst = (n * layers * max_width + l * max_width + i) * 14
                final_dst = (n * max_width + i) * 14
                if i < width:
                    neuron_macro = sv_ident(f"{core_module}_act{act_kinds[l]}")
                    inst_lines.extend(
                        [
                            f"  {neuron_macro} u_core_n{n}_l{l}_i{i} (",
                            "    .clk(clk),",
                            "    .rst_n(rst_n),",
                            "    .state_reset_i(state_reset_i),",
                            f"    .load_i(load_x_i && st == S_IDLE && load_network_i == {net_addr_w}'d{n} && load_layer_i == {layer_addr_w}'d{l} && load_index_i == {idx_addr_w}'d{i}),",
                            "    .load_value_q_i(load_value_q_i),",
                            "    .update_i(update_cores),",
                            "    .gamma_q_i(gamma_q_i),",
                            f"    .mu_q_i({mu_name}),",
                            f"    .back_q_i({back_name}),",
                            f"    .x_q_o({x_name}),",
                            f"    .eps_q_o({eps_name}),",
                            f"    .eps_state_q_o({eps_state_name})",
                            "  );",
                            "",
                        ]
                    )
                    output_lines.append(f"  assign all_x_flat_q_o[{dst} +: 14] = {x_name};")
                    if l == layers - 1:
                        output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = {x_name};")
                    elif l == 0:
                        pass
                else:
                    output_lines.append(f"  assign all_x_flat_q_o[{dst} +: 14] = Q_ZERO;")
                    if l == layers - 1:
                        output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;")
                if i < width:
                    bias_name = sv_ident(f"bias_n{n}_l{l}_i{i}")
                    param_lines.append(f"  q_t {bias_name};")
                    param_reset_lines.append(f"      {bias_name} <= INIT_BIAS_Q[{n}][{l}][{i}];")
                    if can_learn_bias:
                        param_update_lines.append(f"      if (learn_enable_i && update_cores) {bias_name} <= q_add({bias_name}, q_mul(alpha_q_i, {eps_name}));")
                    mu_init_lines.append(f"    {mu_name} = {bias_name};")
                else:
                    mu_init_lines.append(f"    {mu_name} = {'INIT_BIAS_Q[%d][%d][%d]' % (n, l, i) if i < width else 'Q_ZERO'};")
                mu_init_lines.append(f"    {back_name} = Q_ZERO;")
                debug_lines.append(f"  assign x_state_q[{n}][{l}][{i}] = {x_name if i < width else 'Q_ZERO'};")
                debug_lines.append(f"  assign eps_q[{n}][{l}][{i}] = {eps_state_name if i < width else 'Q_ZERO'};")
                if i < width:
                    debug_lines.append(f"  assign bias_q[{n}][{l}][{i}] = {bias_name};")
                else:
                    debug_lines.append(f"  assign bias_q[{n}][{l}][{i}] = {'INIT_BIAS_Q[%d][%d][%d]' % (n, l, i) if i < width else 'Q_ZERO'};")
    for n in range(networks):
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            for edge_idx, edge in enumerate(edges):
                assert isinstance(edge, dict)
                lower = int(edge["lower"])
                upper = int(edge["upper"])
                lower_x = sv_ident(f"x_n{n}_l{pair_idx}_i{lower}")
                upper_mu = sv_ident(f"mu_n{n}_l{pair_idx + 1}_i{upper}")
                upper_eps = sv_ident(f"eps_n{n}_l{pair_idx + 1}_i{upper}")
                lower_back = sv_ident(f"back_n{n}_l{pair_idx}_i{lower}")
                weight_ref = sv_ident(f"weight_n{n}_p{pair_idx}_e{edge_idx}")
                pred_contrib = sv_ident(f"pred_n{n}_p{pair_idx}_e{edge_idx}")
                back_contrib = sv_ident(f"edge_back_n{n}_p{pair_idx}_e{edge_idx}")
                synapse_macro = sv_ident(f"{synapse_module}_act{act_kinds[pair_idx]}")
                wire_lines.extend([f"  q_t {weight_ref};", f"  q_t {pred_contrib};", f"  q_t {back_contrib};"])
                inst_lines.extend(
                    [
                        f"  {synapse_macro} u_synapse_n{n}_p{pair_idx}_e{edge_idx} (",
                        "    .clk(clk),",
                        "    .rst_n(rst_n),",
                        "    .state_reset_i(state_reset_i),",
                        f"    .update_i(learn_enable_i && update_cores && 1'b{int(can_learn_weight)}),",
                        "    .alpha_q_i(alpha_q_i),",
                        f"    .init_weight_q_i(INIT_WEIGHT_Q[{n}][{pair_idx}][{edge_idx}]),",
                        f"    .lower_x_q_i({lower_x}),",
                        f"    .upper_eps_q_i({upper_eps}),",
                        f"    .weight_q_o({weight_ref}),",
                        f"    .pred_q_o({pred_contrib}),",
                        f"    .back_q_o({back_contrib})",
                        "  );",
                        "",
                    ]
                )
                pred_lines.append(f"    {upper_mu} = q_add({upper_mu}, {pred_contrib});")
                back_lines.append(f"    {lower_back} = q_add({lower_back}, {back_contrib});")
                debug_lines.append(f"  assign weight_q[{n}][{pair_idx}][{edge_idx}] = {weight_ref};")
    for n in range(networks):
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            for edge_idx in range(int(pair["active_edges"]), max_edges):  # type: ignore[index]
                debug_lines.append(f"  assign weight_q[{n}][{pair_idx}][{edge_idx}] = Q_ZERO;")
    for n in range(networks):
        for i in range(widths[-1], max_width):
            final_dst = (n * max_width + i) * 14
            if f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;" not in output_lines:
                output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;")

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "(* keep_hierarchy *)",
        f"module {synapse_module} #(",
        "    parameter int ACT_KIND_LOCAL = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic update_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] init_weight_q_i,",
        "    input  logic signed [13:0] lower_x_q_i,",
        "    input  logic signed [13:0] upper_eps_q_i,",
        "    output logic signed [13:0] weight_q_o,",
        "    output logic signed [13:0] pred_q_o,",
        "    output logic signed [13:0] back_q_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  q_t weight_q;",
        "  q_t activated_q;",
        "  q_t delta_q;",
        "  assign activated_q = q_phi(lower_x_q_i, ACT_KIND_LOCAL);",
        "  assign pred_q_o = q_mul(weight_q, activated_q);",
        "  assign back_q_o = q_mul(weight_q, upper_eps_q_i);",
        "  assign delta_q = q_mul(q_mul(alpha_q_i, upper_eps_q_i), activated_q);",
        "  assign weight_q_o = weight_q;",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) weight_q <= init_weight_q_i;",
        "    else if (update_i) weight_q <= q_add(weight_q, delta_q);",
        "  end",
        "endmodule",
        "",
        *synapse_wrapper_lines,
        "(* keep_hierarchy *)",
        f"module {core_module} #(",
        "    parameter int ACT_KIND_LOCAL = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic load_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    input  logic update_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic signed [13:0] mu_q_i,",
        "    input  logic signed [13:0] back_q_i,",
        "    output logic signed [13:0] x_q_o,",
        "    output logic signed [13:0] eps_q_o,",
        "    output logic signed [13:0] eps_state_q_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  q_t x_q;",
        "  q_t eps_q;",
        "  q_t eps_next_q;",
        "  q_t state_drive_q;",
        "  q_t x_next_q;",
        "  assign eps_next_q = q_sub(x_q, mu_q_i);",
        "  assign state_drive_q = q_sub(q_mul(q_phi_prime(x_q, ACT_KIND_LOCAL), back_q_i), eps_next_q);",
        "  assign x_next_q = q_add(x_q, q_mul(gamma_q_i, state_drive_q));",
        "  assign x_q_o = x_q;",
        "  assign eps_q_o = eps_next_q;",
        "  assign eps_state_q_o = eps_q;",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      x_q <= Q_ZERO;",
        "      eps_q <= Q_ZERO;",
        "    end else begin",
        "      if (load_i) x_q <= load_value_q_i;",
        "      else if (update_i) x_q <= x_next_q;",
        "      if (update_i) eps_q <= eps_next_q;",
        "    end",
        "  end",
        "endmodule",
        "",
        *neuron_wrapper_lines,
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  typedef enum logic [1:0] {S_IDLE, S_BUSY} st_e;",
        "  st_e st;",
        f"  logic [{latency_w - 1}:0] wait_count;",
        "  logic update_cores;",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
        *param_lines,
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "  assign update_cores = (st == S_IDLE) && tick_i;",
        "  always_comb begin",
        *mu_init_lines,
        "",
        *pred_lines,
        "",
        *back_lines,
        "  end",
        "",
        *wire_lines,
        "",
        *debug_lines,
        "",
        *inst_lines,
        *output_lines,
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      wait_count <= '0;",
        *param_reset_lines,
        "    end else begin",
        "      tick_o <= 1'b0;",
        *param_update_lines,
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        f"            wait_count <= {latency_w}'d{role_latency};",
        "            st <= S_BUSY;",
        "          end",
        "        end",
        "        S_BUSY: begin",
        "          if (wait_count <= 1) begin",
        "            tick_o <= 1'b1;",
        "            wait_count <= '0;",
        "            st <= S_IDLE;",
        "          end else begin",
        "            wait_count <= wait_count - 1'b1;",
        "          end",
        "        end",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def artifact_keys(path: Path) -> set[str]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return set(data.files)


def artifact_meta(path: Path) -> dict[str, object]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return json.loads(str(data["meta_json"]))


def artifact_engine_kernels(meta: dict[str, object]) -> list[str]:
    roles = meta.get("roles")
    if isinstance(roles, dict):
        kernels = [kernel for kernel in ENGINE_KERNELS if kernel in roles]
        if kernels:
            missing = [kernel for kernel in ENGINE_KERNELS if kernel not in kernels]
            if missing:
                raise ValueError(f"artifact roles missing engine kernels: {', '.join(missing)}")
            return kernels
    return ENGINE_KERNELS


def physical_fixed_roles(meta: dict[str, object], setting: str) -> set[str]:
    normalized = setting.strip().lower()
    if normalized in {"", "none"}:
        return set()
    if normalized == "auto":
        online = meta.get("online_learning")
        if isinstance(online, dict) and online.get("fixed_g") is True:
            roles = {"value"}
            if online.get("policy_adaptation") == "frozen":
                roles.add("policy")
            return roles
        return set()
    return {role.strip() for role in normalized.split(",") if role.strip()}

"""
manifest is a hardware recipe for one PC network/role
.npz artifact
-> integrated local-neighbor manifest generation
-> manifest JSON

tells RTL generation:
how many layers
how many neurons per layer
which actiation each layer uses
which local-neighbor edges exist
what each edge weight is
what each bias is
which roles are fixed/plastic
"""

def write_role_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    manifest: dict[str, object],
    ticks: int,
) -> None:
    q_from_float = tb_q_from_float

    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(len(widths))
    idx_addr_w = clog2_width(max_width)
    final_bits = networks * max_width * 14
    all_bits = networks * len(widths) * max_width * 14
    active_edges = int(manifest["active_edges_per_network"])
    total_neurons = int(manifest["logical_neurons_total"])
    default_init = [
        q_from_float(1.0),
        q_from_float(-0.5),
        q_from_float(0.25),
        q_from_float(0.0),
        q_from_float(0.75),
        q_from_float(-1.0),
        q_from_float(0.125),
        q_from_float(0.5),
    ][: widths[0]]
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed [{final_bits - 1}:0] ref_final_x_flat_q_o;",
        f"  logic signed [{final_bits - 1}:0] dut_final_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] ref_all_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] dut_all_x_flat_q_o;",
        "  logic [31:0] ref_active_edges_per_network_o;",
        "  logic [31:0] dut_active_edges_per_network_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .load_x_i(load_x_i),",
                "    .load_network_i(load_network_i),",
                "    .load_layer_i(load_layer_i),",
                "    .load_index_i(load_index_i),",
                "    .load_value_q_i(load_value_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .final_x_flat_q_o({prefix}_final_x_flat_q_o),",
                f"    .all_x_flat_q_o({prefix}_all_x_flat_q_o),",
                f"    .active_edges_per_network_o({prefix}_active_edges_per_network_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
            "    begin",
            "      @(negedge clk);",
            "      load_network_i = '0;",
            "      load_layer_i = layer;",
            "      load_index_i = idx;",
            "      load_value_q_i = value;",
            "      load_x_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      load_x_i = 1'b0;",
            "    end",
            "  endtask",
            "",
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_final_x_flat_q_o !== dut_final_x_flat_q_o) $fatal(1, \"final output mismatch on tick %0d\", tick_no);",
            "          if (ref_all_x_flat_q_o !== dut_all_x_flat_q_o) $fatal(1, \"all-state output mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(default_init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def kernel_widths(kernel: str, hidden: int, meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        roles = meta.get("roles")
        if isinstance(roles, dict):
            spec = roles.get(kernel)
            if isinstance(spec, dict) and "widths" in spec:
                widths = [int(v) for v in spec["widths"]]  # type: ignore[index]
                if len(widths) < 2 or any(width <= 0 for width in widths):
                    raise ValueError(f"invalid artifact widths for {kernel}: {widths}")
                return widths
    if kernel in {"value", "policy"}:
        return [2, hidden, 4]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [4, hidden, top_dim]
    raise ValueError(f"unsupported engine kernel: {kernel}")


def q_bus_bits(width: int) -> int:
    return max(width, 1) * 14


def q_bus_decl(width: int) -> str:
    return f"[{q_bus_bits(width) - 1}:0]"

"""
Creates the five-role inference engine RTL wrapper
Writes a SystemVerilog file that instantiates:
encoder, transition, decoder, policy, and value networks
"""
def write_engine_top(path: Path, *, module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> None:
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    role_meta = {}
    for role, _block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        role_meta[role] = {
            "widths": widths,
            "layers": len(widths),
            "bottom": widths[0],
            "top": widths[-1],
            "max_width": max(widths),
            "networks": int(manifest["networks"]),
            "output_activation": str(manifest.get("output_activation", "linear")),
        }
    required = {"encoder", "transition", "decoder", "policy", "value"}
    missing_roles = sorted(required - set(role_meta))
    if missing_roles:
        raise ValueError(f"engine requires roles: {', '.join(missing_roles)}")
    encoder = role_meta["encoder"]
    transition = role_meta["transition"]
    decoder = role_meta["decoder"]
    policy = role_meta["policy"]
    value = role_meta["value"]
    obs_load_count = max(int(encoder["bottom"]), int(transition["bottom"]))
    latent_load_count = int(encoder["top"])
    load_count = max(obs_load_count, latent_load_count)
    load_idx_w = clog2_width(load_count)
    obs_bits = q_bus_decl(obs_load_count)
    latent_bits = q_bus_decl(latent_load_count)
    action_bits = q_bus_decl(int(policy["top"]))
    value_bits = q_bus_decl(int(value["top"]) * int(value["networks"]))
    decoder_bits = q_bus_decl(int(decoder["top"]))
    transition_bits = q_bus_decl(int(transition["top"]))

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        f"    input  logic signed {obs_bits} observation_q_i,",
        f"    input  logic signed {obs_bits} transition_context_q_i,",
        "    output logic tick_o,",
        f"    output logic signed {action_bits} action_q_o,",
        f"    output logic signed {value_bits} value_q_o,",
        f"    output logic signed {latent_bits} latent_state_q_o,",
        f"    output logic signed {decoder_bits} decoder_recon_q_o,",
        f"    output logic signed {transition_bits} transition_prediction_q_o,",
        "    output logic [31:0] active_edges_per_engine_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        "",
    ]
    if policy["output_activation"] == "tanh":
        tanh_values = [
            int(np.clip(np.rint(np.tanh(index / 1024.0) * 1024.0), 0, 1024))
            for index in range(4097)
        ]
        lines.extend(
            [
                "  function automatic logic signed [13:0] q_tanh(input logic signed [13:0] value);",
                "    integer magnitude;",
                "    integer lut_index;",
                "    logic signed [13:0] positive;",
                "    begin",
                "      magnitude = value < 0 ? -integer'($signed(value)) : integer'($signed(value));",
                "      if (magnitude >= 4096) lut_index = 4096;",
                "      else lut_index = magnitude;",
                "      case (lut_index)",
            ]
        )
        lines.extend(
            f"        {index}: positive = 14'sd{value};"
            for index, value in enumerate(tanh_values)
        )
        lines.extend(
            [
                "        default: positive = 14'sd1024;",
                "      endcase",
                "      q_tanh = value < 0 ? -positive : positive;",
                "    end",
                "  endfunction",
                "",
            ]
        )
    lines.extend([
        f"  assign active_edges_per_engine_o = 32'd{total_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  typedef enum logic [2:0] {",
        "    E_IDLE,",
        "    E_LOAD_OBS,",
        "    E_TICK_ENCODER,",
        "    E_LOAD_LATENT,",
        "    E_TICK_ROLES,",
        "    E_DONE",
        "  } engine_st_e;",
        "",
        "  engine_st_e engine_st_q;",
        f"  logic [{load_idx_w - 1}:0] load_idx_q;",
        f"  logic signed {obs_bits} observation_shift_q;",
        f"  logic signed {obs_bits} transition_context_shift_q;",
        f"  logic signed {latent_bits} latent_shift_q;",
        "",
    ])

    role_done_terms = []
    for role, block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        final_width = networks * max(widths) * 14
        net_addr_w = clog2_width(networks)
        layer_addr_w = clog2_width(len(widths))
        idx_addr_w = clog2_width(max(widths))
        load_layer_width = max(layer_addr_w, 1)
        tick_wire = f"{role}_tick_o"
        tick_in_wire = f"{role}_tick_i"
        done_wire = f"{role}_done_q"
        started_wire = f"{role}_started_q"
        load_wire = f"{role}_load_x"
        load_layer_wire = f"{role}_load_layer"
        load_value_wire = f"{role}_load_value_q"
        final_wire = f"{role}_final_x_flat_q"
        if role != "encoder":
            role_done_terms.append(f"{done_wire}")
        lines.extend(
            [
                f"  logic {tick_in_wire};",
                f"  logic {tick_wire};",
                f"  logic {done_wire};",
                f"  logic {started_wire};",
                f"  logic {load_wire};",
                f"  logic [{load_layer_width - 1}:0] {load_layer_wire};",
                f"  logic signed [13:0] {load_value_wire};",
                f"  logic signed [{final_width - 1}:0] {final_wire};",
                "",
                f"  {block_module} u_{role} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                f"    .tick_i({tick_in_wire}),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                f"    .load_x_i({load_wire}),",
                f"    .load_network_i({net_addr_w}'d0),",
                f"    .load_layer_i({layer_addr_w}'({load_layer_wire})),",
                f"    .load_index_i({idx_addr_w}'(load_idx_q)),",
                f"    .load_value_q_i({load_value_wire}),",
                f"    .tick_o({tick_wire}),",
                f"    .final_x_flat_q_o({final_wire})",
                "  );",
                "",
            ]
        )
    encoder_top_slice = "latent_shift_q[13:0]"
    all_roles_done = " & ".join(role_done_terms)
    action_assignments = (
        [
            f"  assign action_q_o[{axis * 14} +: 14] = q_tanh(policy_final_x_flat_q[{axis * 14} +: 14]);"
            for axis in range(int(policy["top"]))
        ]
        if policy["output_activation"] == "tanh"
        else [f"  assign action_q_o = policy_final_x_flat_q[{q_bus_bits(int(policy['top'])) - 1}:0];"]
    )
    lines.extend(
        [
            f"  assign latent_state_q_o = encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            f"  assign decoder_recon_q_o = decoder_final_x_flat_q[{q_bus_bits(int(decoder['top'])) - 1}:0];",
            f"  assign transition_prediction_q_o = transition_final_x_flat_q[{q_bus_bits(int(transition['top'])) - 1}:0];",
            *action_assignments,
            f"  for (genvar value_n = 0; value_n < {int(value['networks'])}; value_n++) begin : G_VALUE_OUT",
            f"    assign value_q_o[value_n*{q_bus_bits(int(value['top']))} +: {q_bus_bits(int(value['top']))}] = value_final_x_flat_q[value_n*{int(value['max_width']) * 14} +: {q_bus_bits(int(value['top']))}];",
            "  end",
            "",
            "  always_comb begin",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.extend(
            [
                f"    {role}_tick_i = 1'b0;",
                f"    {role}_load_x = 1'b0;",
                f"    {role}_load_layer = '0;",
                f"    {role}_load_value_q = 14'sd0;",
            ]
        )
    lines.extend(
        [
            "    unique case (engine_st_q)",
            "      E_LOAD_OBS: begin",
            f"        encoder_load_x = (load_idx_q < {int(encoder['bottom'])});",
            "        encoder_load_layer = '0;",
            "        encoder_load_value_q = observation_shift_q[13:0];",
            f"        transition_load_x = (load_idx_q < {int(transition['bottom'])});",
            "        transition_load_layer = '0;",
            "        transition_load_value_q = transition_context_shift_q[13:0];",
            "      end",
            "      E_TICK_ENCODER: begin",
            "        encoder_tick_i = !encoder_done_q && !encoder_started_q;",
            "      end",
            "      E_LOAD_LATENT: begin",
            f"        policy_load_x = (load_idx_q < {int(policy['bottom'])});",
            "        policy_load_layer = '0;",
            f"        policy_load_value_q = {encoder_top_slice};",
            f"        value_load_x = (load_idx_q < {int(value['bottom'])});",
            "        value_load_layer = '0;",
            f"        value_load_value_q = {encoder_top_slice};",
            f"        decoder_load_x = (load_idx_q < {int(decoder['top'])});",
            f"        decoder_load_layer = {clog2_width(decoder['layers'])}'d{int(decoder['layers']) - 1};",
            f"        decoder_load_value_q = {encoder_top_slice};",
            "      end",
            "      E_TICK_ROLES: begin",
            "        transition_tick_i = !transition_done_q && !transition_started_q;",
            "        decoder_tick_i = !decoder_done_q && !decoder_started_q;",
            "        policy_tick_i = !policy_done_q && !policy_started_q;",
            "        value_tick_i = !value_done_q && !value_started_q;",
            "      end",
            "      default: begin",
            "      end",
            "    endcase",
            "  end",
            "",
            "  always_ff @(posedge clk) begin",
            "    if (!rst_n || state_reset_i) begin",
            "      engine_st_q <= E_IDLE;",
            "      load_idx_q <= '0;",
            "      observation_shift_q <= '0;",
            "      transition_context_shift_q <= '0;",
            "      latent_shift_q <= '0;",
            "      tick_o <= 1'b0;",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.append(f"      {role}_done_q <= 1'b0;")
        lines.append(f"      {role}_started_q <= 1'b0;")
    lines.extend(
        [
            "    end else begin",
            "      tick_o <= 1'b0;",
            "      if (encoder_tick_o) encoder_done_q <= 1'b1;",
            "      if (transition_tick_o) transition_done_q <= 1'b1;",
            "      if (decoder_tick_o) decoder_done_q <= 1'b1;",
            "      if (policy_tick_o) policy_done_q <= 1'b1;",
            "      if (value_tick_o) value_done_q <= 1'b1;",
            "      if (encoder_tick_i) encoder_started_q <= 1'b1;",
            "      if (transition_tick_i) transition_started_q <= 1'b1;",
            "      if (decoder_tick_i) decoder_started_q <= 1'b1;",
            "      if (policy_tick_i) policy_started_q <= 1'b1;",
            "      if (value_tick_i) value_started_q <= 1'b1;",
            "",
            "      unique case (engine_st_q)",
            "        E_IDLE: begin",
            "          if (tick_i) begin",
            "            load_idx_q <= '0;",
            "            observation_shift_q <= observation_q_i;",
            "            transition_context_shift_q <= transition_context_q_i;",
            "            encoder_done_q <= 1'b0;",
            "            encoder_started_q <= 1'b0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_LOAD_OBS;",
            "          end",
            "        end",
            "        E_LOAD_OBS: begin",
            "          observation_shift_q <= observation_shift_q >>> 14;",
            "          transition_context_shift_q <= transition_context_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{obs_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            engine_st_q <= E_TICK_ENCODER;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ENCODER: begin",
            "          if (encoder_tick_o) begin",
            "            load_idx_q <= '0;",
            f"            latent_shift_q <= encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            "            engine_st_q <= E_LOAD_LATENT;",
            "          end",
            "        end",
            "        E_LOAD_LATENT: begin",
            "          latent_shift_q <= latent_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{latent_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_TICK_ROLES;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ROLES: begin",
            f"          if ({all_roles_done}) begin",
            "            engine_st_q <= E_DONE;",
            "          end",
            "        end",
            "        E_DONE: begin",
            "          tick_o <= 1'b1;",
            "          engine_st_q <= E_IDLE;",
            "        end",
            "        default: engine_st_q <= E_IDLE;",
            "      endcase",
            "    end",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

"""
RTL version A vs RTL version B

In this repo, it is used for:
original engine RTL
vs
local-core engine RTL
"""
def write_engine_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> None:
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, _block_module, manifest in blocks
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    obs_values = [1024, -512, 256, 0, 768, -1024, 128, 512][:obs_count]
    transition_values = [-256, 640, -128, 384, 0, 1024, -768, 256][:obs_count]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed {q_bus_decl(action_count)} ref_action_q_o;",
        f"  logic signed {q_bus_decl(action_count)} dut_action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} ref_value_q_o;",
        f"  logic signed {q_bus_decl(value_count)} dut_value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} ref_latent_state_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} dut_latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} ref_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} dut_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} ref_transition_prediction_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} dut_transition_prediction_q_o;",
        "  logic [31:0] ref_active_edges_per_engine_o;",
        "  logic [31:0] dut_active_edges_per_engine_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .observation_q_i(observation_q_i),",
                "    .transition_context_q_i(transition_context_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .action_q_o({prefix}_action_q_o),",
                f"    .value_q_o({prefix}_value_q_o),",
                f"    .latent_state_q_o({prefix}_latent_state_q_o),",
                f"    .decoder_recon_q_o({prefix}_decoder_recon_q_o),",
                f"    .transition_prediction_q_o({prefix}_transition_prediction_q_o),",
                f"    .active_edges_per_engine_o({prefix}_active_edges_per_engine_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 200000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"engine tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_action_q_o !== dut_action_q_o) $fatal(1, \"action mismatch on tick %0d\", tick_no);",
            "          if (ref_value_q_o !== dut_value_q_o) $fatal(1, \"value mismatch on tick %0d\", tick_no);",
            "          if (ref_latent_state_q_o !== dut_latent_state_q_o) $fatal(1, \"latent mismatch on tick %0d\", tick_no);",
            "          if (ref_decoder_recon_q_o !== dut_decoder_recon_q_o) $fatal(1, \"decoder mismatch on tick %0d\", tick_no);",
            "          if (ref_transition_prediction_q_o !== dut_transition_prediction_q_o) $fatal(1, \"transition mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for engine tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(obs_values):
        lines.append(f"    observation_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for idx, value in enumerate(transition_values):
        lines.append(f"    transition_context_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

"""
Given the five role manifests,
compute expected engine outputs in Python,
then write a SystemVerilog testbench that checks the RTL engine matches them
"""
def write_engine_equiv_tb(
    path: Path,
    *,
    module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> str:
    simulate = simulate_reference_tb

    manifests = {role: manifest for role, _block_module, manifest in blocks}
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, manifest in manifests.items()
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    # Keep smoke-test stimuli inside signed 14-bit Q4.10 range even for wide
    # Humanoid-scale observation vectors.
    obs_q = [((idx % 64) - 32) * 16 for idx in range(obs_count)]
    transition_context_q = [((idx % 64) - 32) * 8 for idx in range(obs_count)]
    role_state: dict[str, list[list[int]] | None] = {role: None for role in role_widths}

    def initial_for(role: str, overrides: dict[int, list[int]]) -> dict[int, list[int]]:
        initial: dict[int, list[int]] = {}
        prior = role_state[role]
        if prior is not None:
            for layer_idx, width in enumerate(role_widths[role]):
                initial[layer_idx] = prior[layer_idx][:width]
        for layer_idx, values in overrides.items():
            initial[layer_idx] = values[: role_widths[role][layer_idx]]
        return initial

    expected_by_tick = []
    for _ in range(max(ticks, 1)):
        encoder_x, *_ = simulate(
            manifests["encoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("encoder", {0: obs_q[: role_widths["encoder"][0]]}),
        )
        role_state["encoder"] = encoder_x[0]
        latent_q = encoder_x[0][-1][:latent_count]

        transition_x, *_ = simulate(
            manifests["transition"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("transition", {0: transition_context_q[: role_widths["transition"][0]]}),
        )
        role_state["transition"] = transition_x[0]

        decoder_x, *_ = simulate(
            manifests["decoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("decoder", {len(role_widths["decoder"]) - 1: latent_q[: role_widths["decoder"][-1]]}),
        )
        role_state["decoder"] = decoder_x[0]

        policy_x, *_ = simulate(
            manifests["policy"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("policy", {0: latent_q[: role_widths["policy"][0]]}),
        )
        role_state["policy"] = policy_x[0]

        value_x, *_ = simulate(
            manifests["value"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("value", {0: latent_q[: role_widths["value"][0]]}),
        )
        role_state["value"] = value_x[0]

        expected_by_tick.append(
            {
                "latent_state_q_o": latent_q,
                "action_q_o": policy_x[0][-1][:action_count],
                "value_q_o": value_x[0][-1][:value_count],
                "decoder_recon_q_o": decoder_x[0][-1][:decoder_count],
                "transition_prediction_q_o": transition_x[0][-1][:transition_count],
            }
        )
    tb_module = f"tb_{module}_engine_equiv"
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic tick_o;",
        f"  logic signed {q_bus_decl(action_count)} action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} transition_prediction_q_o;",
        "  logic [31:0] active_edges_per_engine_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "  logic seen_tick;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .observation_q_i(observation_q_i),",
        "    .transition_context_q_i(transition_context_q_i),",
        "    .tick_o(tick_o),",
        "    .action_q_o(action_q_o),",
        "    .value_q_o(value_q_o),",
        "    .latent_state_q_o(latent_state_q_o),",
        "    .decoder_recon_q_o(decoder_recon_q_o),",
        "    .transition_prediction_q_o(transition_prediction_q_o),",
        "    .active_edges_per_engine_o(active_edges_per_engine_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        "  initial begin",
    ]
    for idx, value in enumerate(obs_q):
        lines.append(f"    observation_q_i[({idx}*14) +: 14] = {sv_q(value)};")
        lines.append(f"    transition_context_q_i[({idx}*14) +: 14] = {sv_q(transition_context_q[idx])};")
    lines.extend(
        [
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"engine edge count mismatch\");",
            f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"engine neuron count mismatch\");",
        ]
    )
    for tick_idx, expected in enumerate(expected_by_tick):
        lines.extend(
            [
                "    @(negedge clk);",
                "    tick_i = 1'b1;",
                "    @(posedge clk);",
                "    @(negedge clk);",
                "    tick_i = 1'b0;",
                "    seen_tick = 1'b0;",
                "    for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
                "      @(posedge clk);",
                "      if (tick_o) begin",
                "        seen_tick = 1'b1;",
                "        @(negedge clk);",
                "        #1;",
                "        break;",
                "      end",
                "    end",
                f"    if (!seen_tick) $fatal(1, \"engine tick_o did not rise on timestep {tick_idx + 1}\");",
            ]
        )
        for signal, values in expected.items():
            for idx, value in enumerate(values):
                lines.append(
                    f"    if ({signal}[({idx}*14) +: 14] !== {sv_q(value)}) "
                    f"$fatal(1, \"timestep {tick_idx + 1} {signal} idx {idx} mismatch: got %0d\", {signal}[({idx}*14) +: 14]);"
                )
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return tb_module




def _trunc_div(numerator: int, denominator: int) -> int:
    if denominator == 0:
        raise ZeroDivisionError("fixed-point adaptive update denominator is zero")
    sign = -1 if (numerator < 0) != (denominator < 0) else 1
    return sign * (abs(numerator) // abs(denominator))


def _adaptive_pc_fixed_step(
    state: tuple[int, int, int, int, int],
    gradient: int,
    *,
    beta1: int,
    beta2: int,
    learning_rate: int,
    epsilon: int,
    frac_bits: int = 20,
    beta_frac_bits: int = 30,
) -> tuple[int, int, int, int, int]:
    """Independent integer reference for one local adaptive-PC synapse."""
    weight, first, second, beta1_power, beta2_power = state
    beta_one = 1 << beta_frac_bits
    first = (
        beta1 * first + (beta_one - beta1) * gradient
    ) >> beta_frac_bits
    gradient_square = (gradient * gradient) >> frac_bits
    second = (
        beta2 * second + (beta_one - beta2) * gradient_square
    ) >> beta_frac_bits
    beta1_power = (beta1_power * beta1) >> beta_frac_bits
    beta2_power = (beta2_power * beta2) >> beta_frac_bits
    correction1 = beta_one - beta1_power
    correction2 = beta_one - beta2_power
    first_hat = _trunc_div(first << beta_frac_bits, correction1)
    second_hat = (second << beta_frac_bits) // correction2
    root = math.isqrt(max(second_hat, 0) << frac_bits)
    normalized = _trunc_div(first_hat << frac_bits, root + epsilon)
    delta = (learning_rate * normalized) >> frac_bits
    return weight - delta, first, second, beta1_power, beta2_power


def write_adaptive_pc_synapse_rtl(path: Path, module: str) -> None:
    """Emit a local fixed-point w/m/v adaptive predictive-coding synapse."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer FRAC_BITS=20,
  parameter integer BETA_FRAC_BITS=30
)(
  input logic clk,input logic rst_n,input logic load_i,input logic update_i,
  input logic signed[63:0] weight_i,first_i,
  input logic[63:0] second_i,
  input logic[31:0] beta1_power_i,beta2_power_i,
  input logic signed[47:0] gradient_i,
  input logic[31:0] beta1_i,beta2_i,
  input logic signed[31:0] learning_rate_i,
  input logic[31:0] epsilon_i,
  output logic signed[63:0] weight_o,first_o,
  output logic[63:0] second_o,
  output logic[31:0] beta1_power_o,beta2_power_o
);
  localparam logic[31:0] BETA_ONE=32'(1<<BETA_FRAC_BITS);
  localparam logic[63:0] FRAC_ONE=64'(1<<FRAC_BITS);
  logic signed[63:0] weight_q,first_q;
  logic[63:0] second_q; logic[31:0] beta1_power_q,beta2_power_q;
  logic signed[127:0] first_mix,gradient_square,first_extended,first_hat_num,norm_extended,norm_num,delta_product,correction1_extended,denominator_extended;
  logic[127:0] second_mix,second_extended,second_hat_num,root_extended,root_input;
  logic signed[63:0] first_next,first_hat,normalized,delta,weight_next;
  logic[63:0] gradient_square_q,second_next,second_hat,root,denominator;
  logic[63:0] beta1_power_product,beta2_power_product;
  logic[31:0] beta1_power_next,beta2_power_next,correction1,correction2;

  function automatic [63:0] isqrt128(input logic[127:0] value);
    logic[127:0] remainder,result,bit_value;
    integer index;
    begin
      remainder=value; result='0; bit_value=128'(1)<<126;
      for(index=0;index<64;index=index+1) begin
        if(bit_value>remainder) bit_value=bit_value>>2;
      end
      for(index=0;index<64;index=index+1) begin
        if(bit_value!=0) begin
          if(remainder>=result+bit_value) begin
            remainder=remainder-(result+bit_value);
            result=(result>>1)+bit_value;
          end else result=result>>1;
          bit_value=bit_value>>2;
        end
      end
      isqrt128=result[63:0];
    end
  endfunction

  always_comb begin
    first_mix=$signed(first_q)*$signed({{1'b0,beta1_i}})
      +$signed(gradient_i)*$signed({{1'b0,(BETA_ONE-beta1_i)}});
    first_next=first_mix>>>BETA_FRAC_BITS;
    gradient_square=$signed(gradient_i)*$signed(gradient_i);
    gradient_square_q=gradient_square>>>FRAC_BITS;
    second_mix=second_q*beta2_i+gradient_square_q*(BETA_ONE-beta2_i);
    second_next=second_mix>>BETA_FRAC_BITS;
    beta1_power_product=beta1_power_q*beta1_i;
    beta2_power_product=beta2_power_q*beta2_i;
    beta1_power_next=beta1_power_product>>BETA_FRAC_BITS;
    beta2_power_next=beta2_power_product>>BETA_FRAC_BITS;
    correction1=BETA_ONE-beta1_power_next;
    correction2=BETA_ONE-beta2_power_next;
    correction1_extended=$signed({{96'd0,correction1}});
    first_extended={{{{64{{first_next[63]}}}},first_next}};
    first_hat_num=first_extended<<<BETA_FRAC_BITS;
    if(correction1==0) first_hat='0;
    else first_hat=$signed(first_hat_num)/$signed(correction1_extended);
    second_extended={{64'd0,second_next}};
    second_hat_num=second_extended<<BETA_FRAC_BITS;
    second_hat=(correction2==0)?'0:second_hat_num/correction2;
    root_extended={{64'd0,second_hat}};
    root_input=root_extended<<FRAC_BITS;
    root=isqrt128(root_input); denominator=root+epsilon_i;
    denominator_extended=$signed({{64'd0,denominator}});
    norm_extended={{{{64{{first_hat[63]}}}},first_hat}};
    norm_num=norm_extended<<<FRAC_BITS;
    if(denominator==0) normalized='0;
    else normalized=$signed(norm_num)/$signed(denominator_extended);
    delta_product=$signed(learning_rate_i)*$signed(normalized);
    delta=delta_product>>>FRAC_BITS; weight_next=weight_q-delta;
    weight_o=weight_q;first_o=first_q;second_o=second_q;
    beta1_power_o=beta1_power_q;beta2_power_o=beta2_power_q;
  end
  always_ff @(posedge clk) begin
    if(!rst_n) begin
      weight_q<='0;first_q<='0;second_q<='0;
      beta1_power_q<=BETA_ONE;beta2_power_q<=BETA_ONE;
    end else if(load_i) begin
      weight_q<=weight_i;first_q<=first_i;second_q<=second_i;
      beta1_power_q<=beta1_power_i;beta2_power_q<=beta2_power_i;
    end else if(update_i) begin
      weight_q<=weight_next;first_q<=first_next;second_q<=second_next;
      beta1_power_q<=beta1_power_next;beta2_power_q<=beta2_power_next;
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_synapse_test(path: Path, module: str) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    gradients=[round(value*(1<<frac_bits)) for value in (.25,-.5,.125,.75,-.2,.05)]
    state=(round(.1*(1<<frac_bits)),0,0,1<<beta_frac_bits,1<<beta_frac_bits)
    expected=[]
    for gradient in gradients:
        state=_adaptive_pc_fixed_step(
            state,gradient,beta1=beta1,beta2=beta2,
            learning_rate=learning_rate,epsilon=epsilon,
            frac_bits=frac_bits,beta_frac_bits=beta_frac_bits,
        );expected.append(state)
    def signed_literal(width: int, value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value < 0 else f"{width}'sd{value}"
    gradient_text=", ".join(signed_literal(48,value) for value in gradients)
    checks=[]
    for index,(weight,first,second,power1,power2) in enumerate(expected):
        checks.append(
            f'''gradient_i=gradients[{index}];update_i=1;@(negedge clk);update_i=0;
    if(weight_o!=={signed_literal(64,weight)})$fatal(1,"weight step {index}: %0d first=%0d second=%0d p1=%0d p2=%0d next_first_hat=%0d next_root=%0d next_norm=%0d next_delta=%0d",weight_o,first_o,second_o,beta1_power_o,beta2_power_o,dut.first_hat,dut.root,dut.normalized,dut.delta);
    if(first_o!=={signed_literal(64,first)})$fatal(1,"first step {index}: %0d",first_o);
    if(second_o!==64'd{second})$fatal(1,"second step {index}: %0d",second_o);
    if(beta1_power_o!==32'd{power1})$fatal(1,"beta1 power step {index}: %0d",beta1_power_o);
    if(beta2_power_o!==32'd{power2})$fatal(1,"beta2 power step {index}: %0d",beta2_power_o);'''
        )
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;
  logic signed[63:0]weight_i,first_i,weight_o,first_o;
  logic[63:0]second_i,second_o;logic[31:0]beta1_power_i,beta2_power_i,beta1_power_o,beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=32'd{epsilon};
  logic signed[47:0]gradients[0:{len(gradients)-1}]='{{{gradient_text}}};
  {module} dut(.*);
  initial begin
    repeat(2)@(negedge clk);rst_n=1;weight_i=64'sd{round(.1*(1<<frac_bits))};first_i=0;second_i=0;
    beta1_power_i=32'd{1<<beta_frac_bits};beta2_power_i=32'd{1<<beta_frac_bits};load_i=1;@(negedge clk);load_i=0;
    {''.join(checks)}
    $display("PASS tb_{module} ({len(gradients)} consecutive local adaptive updates)");$finish;
  end
endmodule
''',encoding="ascii")


def write_adaptive_pc_neuron_rtl(
    path: Path, module: str, synapse_module: str, fanin: int = 4
) -> None:
    """Emit one neuron-owned adaptive synapse bank and local arithmetic lane."""
    index_width=max(1,(fanin-1).bit_length())
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer FANIN={fanin},parameter integer INDEX_WIDTH={index_width}
)(
  input logic clk,input logic rst_n,
  input logic load_i,input logic[INDEX_WIDTH-1:0]load_index_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[INDEX_WIDTH-1:0]update_index_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[INDEX_WIDTH-1:0]read_index_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,
  output logic busy_o,done_o
);
  logic signed[63:0]weight_mem[0:FANIN-1],first_mem[0:FANIN-1];
  logic[63:0]second_mem[0:FANIN-1];
  logic[31:0]beta1_power_mem[0:FANIN-1],beta2_power_mem[0:FANIN-1];
  logic[INDEX_WIDTH-1:0]active_index_q;logic[1:0]state_q;
  logic primitive_load,primitive_update;
  logic signed[63:0]primitive_weight_o,primitive_first_o;logic[63:0]primitive_second_o;
  logic[31:0]primitive_beta1_power_o,primitive_beta2_power_o;
  assign primitive_load=(state_q==0)&&update_i;
  assign primitive_update=(state_q==1);
  assign busy_o=(state_q!=0);
  assign read_weight_o=weight_mem[read_index_i];assign read_first_o=first_mem[read_index_i];
  assign read_second_o=second_mem[read_index_i];
  assign read_beta1_power_o=beta1_power_mem[read_index_i];
  assign read_beta2_power_o=beta2_power_mem[read_index_i];
  {synapse_module} arithmetic(
    .clk(clk),.rst_n(rst_n),.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_index_i]),.first_i(first_mem[update_index_i]),
    .second_i(second_mem[update_index_i]),
    .beta1_power_i(beta1_power_mem[update_index_i]),.beta2_power_i(beta2_power_mem[update_index_i]),
    .gradient_i(gradient_i),.beta1_i(beta1_i),.beta2_i(beta2_i),
    .learning_rate_i(learning_rate_i),.epsilon_i(epsilon_i),
    .weight_o(primitive_weight_o),.first_o(primitive_first_o),.second_o(primitive_second_o),
    .beta1_power_o(primitive_beta1_power_o),.beta2_power_o(primitive_beta2_power_o));
  integer i;
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=0;active_index_q<=0;done_o<=0;
      for(i=0;i<FANIN;i=i+1)begin weight_mem[i]<=0;first_mem[i]<=0;second_mem[i]<=0;
        beta1_power_mem[i]<=32'(1<<30);beta2_power_mem[i]<=32'(1<<30);end
    end else begin
      done_o<=0;
      if(load_i&&state_q==0)begin weight_mem[load_index_i]<=load_weight_i;
        first_mem[load_index_i]<=load_first_i;second_mem[load_index_i]<=load_second_i;
        beta1_power_mem[load_index_i]<=load_beta1_power_i;beta2_power_mem[load_index_i]<=load_beta2_power_i;end
      case(state_q)
        0:if(update_i)begin active_index_q<=update_index_i;state_q<=1;end
        1:state_q<=2;
        2:begin weight_mem[active_index_q]<=primitive_weight_o;
          first_mem[active_index_q]<=primitive_first_o;second_mem[active_index_q]<=primitive_second_o;
          beta1_power_mem[active_index_q]<=primitive_beta1_power_o;
          beta2_power_mem[active_index_q]<=primitive_beta2_power_o;done_o<=1;state_q<=0;end
        default:state_q<=0;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_neuron_test(path: Path, module: str, fanin: int = 4) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    states=[(round((.05*(index+1))*(1<<frac_bits)),0,0,1<<beta_frac_bits,1<<beta_frac_bits) for index in range(fanin)]
    gradient_rounds=(
        (.25,-.5,.125,.75),
        (-.2,.05,.4,-.1),
        (.1,.2,-.3,.6),
    )
    quantized_rounds=[]
    for values in gradient_rounds:
        quantized=[round(value*(1<<frac_bits)) for value in values]
        quantized_rounds.append(quantized)
        states=[_adaptive_pc_fixed_step(state,gradient,beta1=beta1,beta2=beta2,
            learning_rate=learning_rate,epsilon=epsilon,frac_bits=frac_bits,
            beta_frac_bits=beta_frac_bits) for state,gradient in zip(states,quantized,strict=True)]
    def lit(width: int,value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value<0 else f"{width}'sd{value}"
    initial_weights=[round((.05*(index+1))*(1<<frac_bits)) for index in range(fanin)]
    loads="".join(
        f"load_index_i={index};load_weight_i={lit(64,weight)};load_i=1;@(negedge clk);load_i=0;"
        for index,weight in enumerate(initial_weights)
    )
    updates=""
    for gradients in quantized_rounds:
        updates += "".join(
            f"update_index_i={index};gradient_i={lit(48,gradient)};update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);"
            for index,gradient in enumerate(gradients)
        )
    checks="".join(
        f'''read_index_i={index};#1;
    if(read_weight_o!=={lit(64,state[0])})$fatal(1,"weight[{index}] %0d",read_weight_o);
    if(read_first_o!=={lit(64,state[1])})$fatal(1,"first[{index}] %0d",read_first_o);
    if(read_second_o!==64'd{state[2]})$fatal(1,"second[{index}] %0d",read_second_o);
    if(read_beta1_power_o!==32'd{state[3]})$fatal(1,"p1[{index}] %0d",read_beta1_power_o);
    if(read_beta2_power_o!==32'd{state[4]})$fatal(1,"p2[{index}] %0d",read_beta2_power_o);'''
        for index,state in enumerate(states)
    )
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;
  logic[1:0]load_index_i,update_index_i,read_index_i;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;
  logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits},load_beta2_power_i=32'd{1<<beta_frac_bits};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;
  logic[31:0]read_beta1_power_o,read_beta2_power_o;logic busy_o,done_o;
  {module} dut(.*);
  initial begin repeat(2)@(negedge clk);rst_n=1;{loads}{updates}{checks}
    $display("PASS tb_{module} ({fanin} local synapses, {len(gradient_rounds)} update rounds)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_five_role_rtl(
    path: Path, module: str, neuron_module: str
) -> None:
    """Emit fixed routing across the five adaptive PC role banks."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module}(
  input logic clk,input logic rst_n,input logic[2:0]role_i,
  input logic load_i,input logic[1:0]load_index_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[1:0]update_index_i,input logic signed[47:0]gradient_i,
  input logic[31:0]beta1_i,beta2_i,input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[1:0]read_index_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]role_weight[0:4],role_first[0:4];logic[63:0]role_second[0:4];
  logic[31:0]role_power1[0:4],role_power2[0:4];logic role_busy[0:4],role_done[0:4];
  genvar role;
  generate for(role=0;role<5;role=role+1)begin:roles
    {neuron_module} bank(
      .clk(clk),.rst_n(rst_n),.load_i(load_i&&(role_i==role)),.load_index_i(load_index_i),
      .load_weight_i(load_weight_i),.load_first_i(load_first_i),.load_second_i(load_second_i),
      .load_beta1_power_i(load_beta1_power_i),.load_beta2_power_i(load_beta2_power_i),
      .update_i(update_i&&(role_i==role)),.update_index_i(update_index_i),.gradient_i(gradient_i),
      .beta1_i(beta1_i),.beta2_i(beta2_i),.learning_rate_i(learning_rate_i),.epsilon_i(epsilon_i),
      .read_index_i(read_index_i),.read_weight_o(role_weight[role]),.read_first_o(role_first[role]),
      .read_second_o(role_second[role]),.read_beta1_power_o(role_power1[role]),
      .read_beta2_power_o(role_power2[role]),.busy_o(role_busy[role]),.done_o(role_done[role]));
  end endgenerate
  always_comb begin
    if(role_i<5)begin read_weight_o=role_weight[role_i];read_first_o=role_first[role_i];
      read_second_o=role_second[role_i];read_beta1_power_o=role_power1[role_i];
      read_beta2_power_o=role_power2[role_i];busy_o=role_busy[role_i];done_o=role_done[role_i];end
    else begin read_weight_o=0;read_first_o=0;read_second_o=0;read_beta1_power_o=0;
      read_beta2_power_o=0;busy_o=0;done_o=0;end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_five_role_test(path: Path, module: str) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    initial=[];gradients=[];expected=[]
    for role in range(5):
        weight=round((.1+.02*role)*(1<<frac_bits));gradient=round((.1*(role+1))*(1<<frac_bits))
        initial.append(weight);gradients.append(gradient)
        expected.append(_adaptive_pc_fixed_step((weight,0,0,1<<beta_frac_bits,1<<beta_frac_bits),gradient,
            beta1=beta1,beta2=beta2,learning_rate=learning_rate,epsilon=epsilon,
            frac_bits=frac_bits,beta_frac_bits=beta_frac_bits))
    def lit(width: int,value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value<0 else f"{width}'sd{value}"
    sequence=""
    for role,(weight,gradient) in enumerate(zip(initial,gradients,strict=True)):
        sequence+=f"role_i={role};load_weight_i={lit(64,weight)};load_i=1;@(negedge clk);load_i=0;gradient_i={lit(48,gradient)};update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);"
    for role,state in enumerate(expected):
        sequence+=f'''role_i={role};#1;
    if(read_weight_o!=={lit(64,state[0])})$fatal(1,"role {role} weight %0d",read_weight_o);
    if(read_first_o!=={lit(64,state[1])})$fatal(1,"role {role} first %0d",read_first_o);
    if(read_second_o!==64'd{state[2]})$fatal(1,"role {role} second %0d",read_second_o);'''
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;logic[2:0]role_i;
  logic[1:0]load_index_i=0,update_index_i=0,read_index_i=0;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits};
  logic[31:0]load_beta2_power_i=32'd{1<<beta_frac_bits},read_beta1_power_o,read_beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;logic busy_o,done_o;
  {module} dut(.*);
  initial begin repeat(2)@(negedge clk);rst_n=1;{sequence}
    $display("PASS tb_{module} (encoder/decoder/transition/policy/G local banks)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_role_store_rtl(
    path: Path, module: str, synapse_module: str
) -> None:
    """Emit a complete role-local parameter store with one adaptive lane."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer PARAMETERS=306,
  parameter integer ADDRESS_WIDTH=PARAMETERS>1?$clog2(PARAMETERS):1
)(
  input logic clk,input logic rst_n,
  input logic load_i,input logic[ADDRESS_WIDTH-1:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[ADDRESS_WIDTH-1:0]update_address_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[ADDRESS_WIDTH-1:0]read_address_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]weight_mem[0:PARAMETERS-1],first_mem[0:PARAMETERS-1];
  logic[63:0]second_mem[0:PARAMETERS-1];
  logic[31:0]beta1_power_mem[0:PARAMETERS-1],beta2_power_mem[0:PARAMETERS-1];
  logic[ADDRESS_WIDTH-1:0]active_address_q;logic[1:0]state_q;
  logic primitive_load,primitive_update;logic signed[47:0]gradient_q;
  logic signed[63:0]primitive_weight_o,primitive_first_o;logic[63:0]primitive_second_o;
  logic[31:0]primitive_beta1_power_o,primitive_beta2_power_o;
  assign primitive_load=(state_q==0)&&update_i;assign primitive_update=(state_q==1);
  assign busy_o=(state_q!=0);
  assign read_weight_o=weight_mem[read_address_i];assign read_first_o=first_mem[read_address_i];
  assign read_second_o=second_mem[read_address_i];
  assign read_beta1_power_o=beta1_power_mem[read_address_i];
  assign read_beta2_power_o=beta2_power_mem[read_address_i];
  {synapse_module} arithmetic(
    .clk,.rst_n,.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_address_i]),.first_i(first_mem[update_address_i]),
    .second_i(second_mem[update_address_i]),.beta1_power_i(beta1_power_mem[update_address_i]),
    .beta2_power_i(beta2_power_mem[update_address_i]),.gradient_i(gradient_q),
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,
    .weight_o(primitive_weight_o),.first_o(primitive_first_o),.second_o(primitive_second_o),
    .beta1_power_o(primitive_beta1_power_o),.beta2_power_o(primitive_beta2_power_o));
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=0;active_address_q<=0;gradient_q<=0;done_o<=0;end
    else begin
      done_o<=0;
      if(load_i&&state_q==0)begin weight_mem[load_address_i]<=load_weight_i;
        first_mem[load_address_i]<=load_first_i;second_mem[load_address_i]<=load_second_i;
        beta1_power_mem[load_address_i]<=load_beta1_power_i;
        beta2_power_mem[load_address_i]<=load_beta2_power_i;end
      case(state_q)
        0:if(update_i)begin active_address_q<=update_address_i;gradient_q<=gradient_i;state_q<=1;end
        1:state_q<=2;
        2:begin weight_mem[active_address_q]<=primitive_weight_o;
          first_mem[active_address_q]<=primitive_first_o;second_mem[active_address_q]<=primitive_second_o;
          beta1_power_mem[active_address_q]<=primitive_beta1_power_o;
          beta2_power_mem[active_address_q]<=primitive_beta2_power_o;done_o<=1;state_q<=0;end
        default:state_q<=0;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_full_engine_rtl(
    path: Path, module: str, store_module: str
) -> None:
    """Emit real-dimension adaptive stores for all five inference-engine roles."""
    counts=(306,306,76305,73484,144386)
    instances=[]
    for role,count in enumerate(counts):
        instances.append(f'''  {store_module} #(.PARAMETERS({count}),.ADDRESS_WIDTH(18)) role_{role}(
    .clk,.rst_n,.load_i(load_i&&(role_i==3'd{role})),.load_address_i(load_address_i),
    .load_weight_i,.load_first_i,.load_second_i,.load_beta1_power_i,.load_beta2_power_i,
    .update_i(update_i&&(role_i==3'd{role})),.update_address_i(update_address_i),.gradient_i,
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,.read_address_i,
    .read_weight_o(role_weight[{role}]),.read_first_o(role_first[{role}]),
    .read_second_o(role_second[{role}]),.read_beta1_power_o(role_power1[{role}]),
    .read_beta2_power_o(role_power2[{role}]),.busy_o(role_busy[{role}]),.done_o(role_done[{role}]));''')
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module}(
  input logic clk,input logic rst_n,input logic[2:0]role_i,
  input logic load_i,input logic[17:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[17:0]update_address_i,input logic signed[47:0]gradient_i,
  input logic[31:0]beta1_i,beta2_i,input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[17:0]read_address_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]role_weight[0:4],role_first[0:4];logic[63:0]role_second[0:4];
  logic[31:0]role_power1[0:4],role_power2[0:4];logic role_busy[0:4],role_done[0:4];
{chr(10).join(instances)}
  always_comb begin
    if(role_i<5)begin read_weight_o=role_weight[role_i];read_first_o=role_first[role_i];
      read_second_o=role_second[role_i];read_beta1_power_o=role_power1[role_i];
      read_beta2_power_o=role_power2[role_i];busy_o=role_busy[role_i];done_o=role_done[role_i];end
    else begin read_weight_o=0;read_first_o=0;read_second_o=0;read_beta1_power_o=0;
      read_beta2_power_o=0;busy_o=0;done_o=0;end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_full_engine_test(
    path: Path, module: str, memory_dir: Path, capture_path: Path | None = None
) -> None:
    """Exercise every adaptive state location in the real five-role topology."""
    counts=(306,306,76305,73484,144386);total=sum(counts)
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    initial_values: list[int] = []
    gradient_values: list[int] = []
    captured_mode=capture_path is not None
    if capture_path is not None:
        with np.load(capture_path,allow_pickle=False) as source:
            capture={name:np.asarray(source[name]) for name in source.files}

        def captured_role(prefixes: tuple[str,...]) -> tuple[list[int],list[int]]:
            weights: list[int]=[];gradients: list[int]=[]
            for prefix in prefixes:
                index=0
                while f"{prefix}_parameter_{index}_pre" in capture:
                    parameter=np.asarray(capture[f"{prefix}_parameter_{index}_pre"],dtype=np.float64).reshape(-1)
                    gradient=np.asarray(capture[f"{prefix}_gradient_{index}"],dtype=np.float64).reshape(-1)
                    weights.extend(np.rint(parameter*(1<<frac_bits)).astype(np.int64).tolist())
                    gradients.extend(np.rint(gradient*(1<<frac_bits)).astype(np.int64).tolist())
                    index+=1
            return weights,gradients

        identity=np.eye(17,dtype=np.float64).reshape(-1).tolist()+[0.0]*17
        identity_q=np.rint(np.asarray(identity)*(1<<frac_bits)).astype(np.int64).tolist()
        for weights,gradients in (
            (identity_q,[0]*306),(identity_q,[0]*306),
            captured_role(("transition",)),captured_role(("policy",)),captured_role(("g0","g1")),
        ):
            initial_values.extend(weights);gradient_values.extend(gradients)
        if len(initial_values)!=total or len(gradient_values)!=total:
            raise ValueError(
                f"captured adaptive topology mismatch: {len(initial_values)} states, expected {total}"
            )
    else:
        for role,count in enumerate(counts):
            for index in range(count):
                initial_values.append(((index%257)-128)*1024)
                gradient=(((index*17+role*13)%511)-255)*4096
                gradient_values.append(4096 if gradient==0 else gradient)

    expected=[[],[],[],[],[]]
    for weight,gradient in zip(initial_values,gradient_values,strict=True):
            state=_adaptive_pc_fixed_step((weight,0,0,1<<beta_frac_bits,1<<beta_frac_bits),gradient,
                beta1=beta1,beta2=beta2,learning_rate=learning_rate,epsilon=epsilon,
                frac_bits=frac_bits,beta_frac_bits=beta_frac_bits)
            for values,value in zip(expected,state,strict=True):values.append(value)
    memory_dir.mkdir(parents=True,exist_ok=True)
    widths=(64,48,64,64,64,32,32)
    names=("initial","gradient","weight","first","second","power1","power2")
    all_values=(initial_values,gradient_values,*expected)
    paths=[]
    for name,width,values in zip(names,widths,all_values,strict=True):
        target=(memory_dir/f"full_engine_expected_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{value&mask:0{width//4}x}\n" for value in values),encoding="ascii")
        paths.append(target)
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  localparam integer TOTAL={total};logic clk=0,rst_n=0,load_i=0,update_i=0;always #1 clk=~clk;
  logic[2:0]role_i;logic[17:0]load_address_i,update_address_i,read_address_i;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits};
  logic[31:0]load_beta2_power_i=32'd{1<<beta_frac_bits},read_beta1_power_o,read_beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;logic busy_o,done_o;
  logic signed[63:0]initial_weight[0:TOTAL-1];logic signed[47:0]captured_gradient[0:TOTAL-1];
  logic signed[63:0]expected_weight[0:TOTAL-1],expected_first[0:TOTAL-1];
  logic[63:0]expected_second[0:TOTAL-1];logic[31:0]expected_power1[0:TOTAL-1],expected_power2[0:TOTAL-1];
  integer role,index,offset,count;{module} dut(.*);
  initial begin
    $readmemh("{paths[0]}",initial_weight);$readmemh("{paths[1]}",captured_gradient);
    $readmemh("{paths[2]}",expected_weight);$readmemh("{paths[3]}",expected_first);
    $readmemh("{paths[4]}",expected_second);$readmemh("{paths[5]}",expected_power1);
    $readmemh("{paths[6]}",expected_power2);repeat(2)@(negedge clk);rst_n=1;offset=0;
    for(role=0;role<5;role=role+1)begin
      case(role)0:count=306;1:count=306;2:count=76305;3:count=73484;default:count=144386;endcase
      role_i=role;
      for(index=0;index<count;index=index+1)begin
        load_address_i=index;load_weight_i=initial_weight[offset+index];load_i=1;@(negedge clk);load_i=0;
        gradient_i=captured_gradient[offset+index];
        update_address_i=index;update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);
        read_address_i=index;#1;
        if(read_weight_o!==expected_weight[offset+index])$fatal(1,"role %0d weight %0d",role,index);
        if(read_first_o!==expected_first[offset+index])$fatal(1,"role %0d first %0d",role,index);
        if(read_second_o!==expected_second[offset+index])$fatal(1,"role %0d second %0d",role,index);
        if(read_beta1_power_o!==expected_power1[offset+index])$fatal(1,"role %0d p1 %0d",role,index);
        if(read_beta2_power_o!==expected_power2[offset+index])$fatal(1,"role %0d p2 %0d",role,index);
      end
      offset=offset+count;
    end
    $display("PASS tb_{module} (294787 real-dimension adaptive states{', captured PC gradients' if captured_mode else ''})");$finish;
  end
endmodule
''',encoding="ascii")


def write_adaptive_pc_trainable_mlp_rtl(
    path: Path, module: str, synapse_module: str
) -> None:
    """Emit a 256-hidden-layer MLP whose forward and update paths share weights."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer INPUTS=23,parameter integer OUTPUTS=17,parameter integer HIDDEN=256,
  parameter integer PARAMETERS=HIDDEN*INPUTS+HIDDEN+HIDDEN*HIDDEN+HIDDEN+OUTPUTS*HIDDEN+OUTPUTS,
  parameter integer ADDRESS_WIDTH=$clog2(PARAMETERS),parameter integer FRAC_BITS=20
)(
  input logic clk,input logic rst_n,input logic start_i,
  input logic signed[INPUTS*64-1:0]input_q_i,output logic done_o,
  output logic signed[OUTPUTS*64-1:0]output_q_o,
  input logic load_i,input logic[ADDRESS_WIDTH-1:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[ADDRESS_WIDTH-1:0]update_address_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  output logic busy_o,update_done_o
);
  localparam integer W0=0,B0=HIDDEN*INPUTS,W1=B0+HIDDEN,B1=W1+HIDDEN*HIDDEN;
  localparam integer W2=B1+HIDDEN,B2=W2+OUTPUTS*HIDDEN;
  typedef enum logic[2:0]{{IDLE,L0,L1,L2,UWAIT,UAPPLY}} state_t;state_t state_q;
  logic signed[63:0]weight_mem[0:PARAMETERS-1],first_mem[0:PARAMETERS-1];
  logic[63:0]second_mem[0:PARAMETERS-1];logic[31:0]power1_mem[0:PARAMETERS-1],power2_mem[0:PARAMETERS-1];
  logic signed[63:0]hidden0[0:HIDDEN-1],hidden1[0:HIDDEN-1],result[0:OUTPUTS-1];
  integer row_q,col_q;logic signed[127:0]accum_q;logic[ADDRESS_WIDTH-1:0]active_address_q;
  logic signed[47:0]gradient_q;logic primitive_load,primitive_update;
  logic signed[63:0]primitive_weight,primitive_first;logic[63:0]primitive_second;
  logic[31:0]primitive_power1,primitive_power2;
  logic signed[63:0]source_q,current_weight,q_product;logic signed[127:0]sum_q;
  function automatic logic signed[63:0]qmul(input logic signed[63:0]a,input logic signed[63:0]b);
    logic signed[127:0]wide;begin wide=a*b;qmul=wide>>>FRAC_BITS;end
  endfunction
  always_comb begin
    source_q=0;current_weight=0;
    case(state_q)
      L0:begin source_q=$signed(input_q_i[col_q*64+:64]);current_weight=weight_mem[W0+row_q*INPUTS+col_q];end
      L1:begin source_q=hidden0[col_q];current_weight=weight_mem[W1+row_q*HIDDEN+col_q];end
      L2:begin source_q=hidden1[col_q];current_weight=weight_mem[W2+row_q*HIDDEN+col_q];end
      default:begin source_q=0;current_weight=0;end
    endcase
    q_product=qmul(source_q,current_weight);sum_q=accum_q+q_product;
  end
  generate for(genvar o=0;o<OUTPUTS;o++)assign output_q_o[o*64+:64]=result[o];endgenerate
  assign primitive_load=(state_q==IDLE)&&update_i;assign primitive_update=(state_q==UWAIT);
  assign busy_o=(state_q!=IDLE);
  {synapse_module} arithmetic(.clk,.rst_n,.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_address_i]),.first_i(first_mem[update_address_i]),
    .second_i(second_mem[update_address_i]),.beta1_power_i(power1_mem[update_address_i]),
    .beta2_power_i(power2_mem[update_address_i]),.gradient_i(gradient_q),
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,.weight_o(primitive_weight),
    .first_o(primitive_first),.second_o(primitive_second),
    .beta1_power_o(primitive_power1),.beta2_power_o(primitive_power2));
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=IDLE;row_q<=0;col_q<=0;accum_q<=0;done_o<=0;update_done_o<=0;end
    else begin done_o<=0;update_done_o<=0;
      if(load_i&&state_q==IDLE)begin weight_mem[load_address_i]<=load_weight_i;
        first_mem[load_address_i]<=load_first_i;second_mem[load_address_i]<=load_second_i;
        power1_mem[load_address_i]<=load_beta1_power_i;power2_mem[load_address_i]<=load_beta2_power_i;end
      case(state_q)
        IDLE:begin
          if(start_i)begin row_q<=0;col_q<=0;accum_q<=$signed(weight_mem[B0]);state_q<=L0;end
          else if(update_i)begin active_address_q<=update_address_i;gradient_q<=gradient_i;state_q<=UWAIT;end
        end
        L0:if(col_q==INPUTS-1)begin hidden0[row_q]<=sum_q[63]?0:sum_q[63:0];col_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;accum_q<=$signed(weight_mem[B1]);state_q<=L1;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B0+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        L1:if(col_q==HIDDEN-1)begin hidden1[row_q]<=sum_q[63]?0:sum_q[63:0];col_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;accum_q<=$signed(weight_mem[B2]);state_q<=L2;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B1+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        L2:if(col_q==HIDDEN-1)begin result[row_q]<=sum_q[63:0];col_q<=0;
          if(row_q==OUTPUTS-1)begin row_q<=0;state_q<=IDLE;done_o<=1;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B2+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        UWAIT:state_q<=UAPPLY;
        UAPPLY:begin weight_mem[active_address_q]<=primitive_weight;first_mem[active_address_q]<=primitive_first;
          second_mem[active_address_q]<=primitive_second;power1_mem[active_address_q]<=primitive_power1;
          power2_mem[active_address_q]<=primitive_power2;state_q<=IDLE;update_done_o<=1;end
        default:state_q<=IDLE;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_transition_tick_test(
    path: Path,module: str,capture_path: Path,memory_dir: Path
) -> None:
    """Verify prediction -> captured PC update -> next prediction in shared RTL state."""
    with np.load(capture_path,allow_pickle=False) as source:
        data={name:np.asarray(source[name]) for name in source.files}
    frac=20;scale=1<<frac
    arrays=[];gradients=[];index=0
    while f"transition_parameter_{index}_pre" in data:
        arrays.append(data[f"transition_parameter_{index}_pre"].reshape(-1))
        gradients.append(data[f"transition_gradient_{index}"].reshape(-1));index+=1
    weight=np.rint(np.concatenate(arrays)*scale).astype(np.int64)
    gradient=np.rint(np.concatenate(gradients)*scale).astype(np.int64)
    beta1=round(.9*(1<<30));beta2=round(.999*(1<<30));lr=round(3e-4*scale)
    post=np.asarray([_adaptive_pc_fixed_step((int(w),0,0,1<<30,1<<30),int(g),
        beta1=beta1,beta2=beta2,learning_rate=lr,epsilon=1)[0]
        for w,g in zip(weight,gradient,strict=True)],dtype=np.int64)
    sample=np.rint(data["transition_input_batch"][0]*scale).astype(np.int64)
    def forward(flat: np.ndarray) -> np.ndarray:
        offset=0
        w0=flat[offset:offset+256*23].reshape(256,23);offset+=256*23
        b0=flat[offset:offset+256];offset+=256
        w1=flat[offset:offset+256*256].reshape(256,256);offset+=256*256
        b1=flat[offset:offset+256];offset+=256
        w2=flat[offset:offset+17*256].reshape(17,256);offset+=17*256
        b2=flat[offset:offset+17]
        def layer(w: np.ndarray,b: np.ndarray,x: np.ndarray,relu: bool) -> np.ndarray:
            y=np.asarray([int(b[r])+sum((int(w[r,c])*int(x[c]))>>frac for c in range(x.size)) for r in range(w.shape[0])],dtype=np.int64)
            return np.maximum(y,0) if relu else y
        return layer(w2,b2,layer(w1,b1,layer(w0,b0,sample,True),True),False)
    before,after=forward(weight),forward(post)
    memory_dir.mkdir(parents=True,exist_ok=True)
    vectors=(("weight",64,weight),("gradient",48,gradient),("input",64,sample),("before",64,before),("after",64,after))
    paths={}
    for name,width,values in vectors:
        target=(memory_dir/f"transition_tick_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(v)&mask:0{width//4}x}\n" for v in values),encoding="ascii");paths[name]=target
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam integer PARAMETERS=76305;logic clk=0,rst_n=0,start_i=0,done_o;
  logic signed[1471:0]input_q_i;logic signed[1087:0]output_q_o;logic load_i=0,update_i=0;
  logic[16:0]load_address_i,update_address_i;logic signed[63:0]load_weight_i,load_first_i=0;
  logic[63:0]load_second_i=0;logic[31:0]load_beta1_power_i=32'd{1<<30},load_beta2_power_i=32'd{1<<30};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{lr};logic[31:0]epsilon_i=1;logic busy_o,update_done_o;
  logic signed[63:0]weights[0:PARAMETERS-1],inputs[0:22],expected_before[0:16],expected_after[0:16];
  logic signed[47:0]gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;{module} dut(.*);
  task run_and_check(input integer phase);begin start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);
    for(i=0;i<17;i=i+1)if($signed(output_q_o[i*64+:64])!==(phase==0?expected_before[i]:expected_after[i]))$fatal(1,"phase %0d output %0d",phase,i);end endtask
  initial begin $readmemh("{paths['weight']}",weights);$readmemh("{paths['gradient']}",gradients);
    $readmemh("{paths['input']}",inputs);$readmemh("{paths['before']}",expected_before);$readmemh("{paths['after']}",expected_after);
    for(i=0;i<23;i=i+1)input_q_i[i*64+:64]=inputs[i];repeat(2)@(negedge clk);rst_n=1;
    for(i=0;i<PARAMETERS;i=i+1)begin load_address_i=i;load_weight_i=weights[i];load_i=1;@(negedge clk);load_i=0;end
    run_and_check(0);
    for(i=0;i<PARAMETERS;i=i+1)begin update_address_i=i;gradient_i=gradients[i];update_i=1;@(negedge clk);update_i=0;wait(update_done_o);@(negedge clk);end
    run_and_check(1);$display("PASS tb_{module} (shared-state prediction/update/prediction)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_role_tick_test(
    path: Path,module: str,capture_path: Path,memory_dir: Path,*,
    role: str,input_key: str,inputs: int,outputs: int,parameter_arrays: int
) -> None:
    """Generate the shared-state tick audit for policy or one G network."""
    with np.load(capture_path,allow_pickle=False) as source:
        data={name:np.asarray(source[name]) for name in source.files}
    frac=20;scale=1<<frac
    weight=np.rint(np.concatenate([data[f"{role}_parameter_{i}_pre"].reshape(-1)
        for i in range(parameter_arrays)])*scale).astype(np.int64)
    gradient=np.rint(np.concatenate([data[f"{role}_gradient_{i}"].reshape(-1)
        for i in range(parameter_arrays)])*scale).astype(np.int64)
    beta1=round(.9*(1<<30));beta2=round(.999*(1<<30));lr=round(3e-4*scale)
    post=np.asarray([_adaptive_pc_fixed_step((int(w),0,0,1<<30,1<<30),int(g),
        beta1=beta1,beta2=beta2,learning_rate=lr,epsilon=1)[0]
        for w,g in zip(weight,gradient,strict=True)],dtype=np.int64)
    sample=np.rint(data[input_key][0]*scale).astype(np.int64)
    parameters=256*inputs+256+256*256+256+outputs*256+outputs
    if weight.size!=parameters:
        raise ValueError(f"{role} captured {weight.size} parameters, expected {parameters}")
    def forward(flat: np.ndarray) -> np.ndarray:
        offset=0;w0=flat[offset:offset+256*inputs].reshape(256,inputs);offset+=256*inputs
        b0=flat[offset:offset+256];offset+=256;w1=flat[offset:offset+256*256].reshape(256,256);offset+=256*256
        b1=flat[offset:offset+256];offset+=256;w2=flat[offset:offset+outputs*256].reshape(outputs,256);offset+=outputs*256
        b2=flat[offset:offset+outputs]
        def layer(w: np.ndarray,b: np.ndarray,x: np.ndarray,relu: bool) -> np.ndarray:
            y=np.asarray([int(b[r])+sum((int(w[r,c])*int(x[c]))>>frac for c in range(x.size)) for r in range(w.shape[0])],dtype=np.int64)
            return np.maximum(y,0) if relu else y
        return layer(w2,b2,layer(w1,b1,layer(w0,b0,sample,True),True),False)
    before,after=forward(weight),forward(post);memory_dir.mkdir(parents=True,exist_ok=True)
    vectors=(("weight",64,weight),("gradient",48,gradient),("input",64,sample),("before",64,before),("after",64,after));paths={}
    for name,width,values in vectors:
        target=(memory_dir/f"{role}_tick_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(v)&mask:0{width//4}x}\n" for v in values),encoding="ascii");paths[name]=target
    address_width=max(1,(parameters-1).bit_length())
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam integer PARAMETERS={parameters};logic clk=0,rst_n=0,start_i=0,done_o;
  logic signed[{inputs*64-1}:0]input_q_i;logic signed[{outputs*64-1}:0]output_q_o;logic load_i=0,update_i=0;
  logic[{address_width-1}:0]load_address_i,update_address_i;logic signed[63:0]load_weight_i,load_first_i=0;
  logic[63:0]load_second_i=0;logic[31:0]load_beta1_power_i=32'd{1<<30},load_beta2_power_i=32'd{1<<30};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{lr};logic[31:0]epsilon_i=1;logic busy_o,update_done_o;
  logic signed[63:0]weights[0:PARAMETERS-1],inputs_mem[0:{inputs-1}],expected_before[0:{outputs-1}],expected_after[0:{outputs-1}];
  logic signed[47:0]gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;
  {module} #(.INPUTS({inputs}),.OUTPUTS({outputs}),.PARAMETERS(PARAMETERS),.ADDRESS_WIDTH({address_width})) dut(.*);
  task run_and_check(input integer phase);begin start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);
    for(i=0;i<{outputs};i=i+1)if($signed(output_q_o[i*64+:64])!==(phase==0?expected_before[i]:expected_after[i]))$fatal(1,"phase %0d output %0d",phase,i);end endtask
  initial begin $readmemh("{paths['weight']}",weights);$readmemh("{paths['gradient']}",gradients);
    $readmemh("{paths['input']}",inputs_mem);$readmemh("{paths['before']}",expected_before);$readmemh("{paths['after']}",expected_after);
    for(i=0;i<{inputs};i=i+1)input_q_i[i*64+:64]=inputs_mem[i];repeat(2)@(negedge clk);rst_n=1;
    for(i=0;i<PARAMETERS;i=i+1)begin load_address_i=i;load_weight_i=weights[i];load_i=1;@(negedge clk);load_i=0;end
    run_and_check(0);for(i=0;i<PARAMETERS;i=i+1)begin update_address_i=i;gradient_i=gradients[i];update_i=1;
      @(negedge clk);update_i=0;wait(update_done_o);@(negedge clk);end
    run_and_check(1);$display("PASS tb_{module} ({role} shared-state prediction/update/prediction)");$finish;end
endmodule
''',encoding="ascii")

def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a local-neighbor manifest from a Python artifact, generate RTL, generate equivalence testbenches, and run Verilator.")
    legacy_help = argparse.SUPPRESS
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--audit-artifact-only", action="store_true", help="Validate the deployment artifact and exit before RTL generation.")
    parser.add_argument("--artifact-audit-report", type=Path, help="Write the deployment-artifact audit as JSON.")
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--emit-local-core-role-rtl", action="store_true", help="Emit local neuron-core role RTL and compare it against reference RTL.")
    parser.add_argument("--module", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument("--physical-fixed-roles", default="auto", help="Comma-separated engine roles whose weights/biases synthesize as constants. Use 'auto' for fixed-G artifacts, or 'none' to disable.")
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--skip-learn", action="store_true")
    parser.add_argument("--skip-verilator", action="store_true")
    parser.add_argument("--run-openlane", action="store_true")
    parser.add_argument("--prepare-openlane", action="store_true")
    parser.add_argument("--openlane-roles", default="all")
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    parser.add_argument("--openlane-timeout-min", type=int, default=30)
    parser.add_argument("--openlane-heuristic-diodes", action="store_true", help=legacy_help)
    parser.add_argument("--openlane-diode-on-ports", choices=["none", "in", "out", "both"], default="none", help=legacy_help)
    parser.add_argument("--openlane-grt-ant-iters", type=int, default=8, help=legacy_help)
    parser.add_argument("--openlane-grt-ant-margin", type=int, default=10, help=legacy_help)
    parser.add_argument("--openlane-core-util", type=int, default=6)
    parser.add_argument("--openlane-density", type=float, default=None)
    parser.add_argument("--prepare-role-parent", action="store_true")
    parser.add_argument("--run-role-parent", action="store_true")
    parser.add_argument("--role-local-parent", action="store_true", help="Expose one external access port group per role instead of a shared serialized parent bus.")
    parser.add_argument("--orfs-direct-droute-parent", action="store_true", help="After parent global routing, finish detailed route with openroad/orfs:latest and stream out GDS.")
    parser.add_argument("--role-macro-work-dir", type=Path, default=None, help="OpenLane work dir containing hardened whole-role runs.")
    parser.add_argument("--adaptive-pc-synapse-only", action="store_true", help="Generate and verify the fixed-point synapse-local w/m/v adaptive PC primitive.")
    parser.add_argument("--adaptive-pc-full-engine-only", action="store_true", help="Generate and verify all adaptive states at the real five-role Walker dimensions.")
    parser.add_argument("--adaptive-pc-update-capture", type=Path, default=None, help="Captured real PC update used by the full-engine adaptive RTL audit.")
    parser.add_argument("--adaptive-pc-transition-tick-only", action="store_true", help="Verify shared-state transition prediction, adaptive PC update, and next prediction.")
    parser.add_argument("--adaptive-pc-all-role-ticks-only", action="store_true", help="Verify shared-state prediction/update/prediction for transition, policy, and twin G.")
    args = parser.parse_args()
    if args.audit_artifact_only:
        artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
        result = audit(artifact)
        rendered = json.dumps(result, indent=2) + "\n"
        if args.artifact_audit_report is not None:
            report = args.artifact_audit_report
            report = report if report.is_absolute() else ROOT / report
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(rendered, encoding="ascii")
        print(rendered, end="")
        return 0 if result["golden_artifact_ready"] else 1
    if args.adaptive_pc_all_role_ticks_only:
        if args.adaptive_pc_update_capture is None:
            raise SystemExit("--adaptive-pc-all-role-ticks-only requires --adaptive-pc-update-capture")
        capture=args.adaptive_pc_update_capture
        capture=capture if capture.is_absolute() else ROOT/capture
        out_dir=args.out_dir or Path("runs/adaptive_pc_all_role_ticks_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";role_module="adaptive_pc_trainable_mlp_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        specs=(
            ("transition","transition_input_batch",23,17,6),
            ("policy","observation_batch",17,6,6),
            ("g0","transition_input_batch",23,1,6),
            ("g1","transition_input_batch",23,1,6),
        )
        tests=[]
        for role,input_key,inputs,outputs,parameter_arrays in specs:
            module=f"{role_module}_{role}";role_rtl=rtl_dir/f"{module}.sv"
            tb=tb_dir/f"tb_{module}.sv"
            write_adaptive_pc_trainable_mlp_rtl(role_rtl,module,synapse_module)
            if role=="transition":
                write_adaptive_pc_transition_tick_test(tb,module,capture,memory_dir)
            else:
                write_adaptive_pc_role_tick_test(tb,module,capture,memory_dir,role=role,
                    input_key=input_key,inputs=inputs,outputs=outputs,parameter_arrays=parameter_arrays)
            tests.append((role,module,tb,role_rtl))
        if not args.skip_verilator:
            for role,module,tb,role_rtl in tests:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/f"obj_{role}")
                run_verilator(rel(tb),f"tb_{module}",rel(synapse_rtl),rel(role_rtl), env=env)
        print(f"Adaptive all-role tick RTL: {rtl_dir}")
        return 0
    if args.adaptive_pc_transition_tick_only:
        if args.adaptive_pc_update_capture is None:
            raise SystemExit("--adaptive-pc-transition-tick-only requires --adaptive-pc-update-capture")
        capture=args.adaptive_pc_update_capture
        capture=capture if capture.is_absolute() else ROOT/capture
        out_dir=args.out_dir or Path("runs/adaptive_pc_transition_tick_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";role_module="adaptive_pc_trainable_transition_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv";role_rtl=rtl_dir/f"{role_module}.sv"
        tb=tb_dir/f"tb_{role_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        write_adaptive_pc_trainable_mlp_rtl(role_rtl,role_module,synapse_module)
        write_adaptive_pc_transition_tick_test(tb,role_module,capture,memory_dir)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator(rel(tb),f"tb_{role_module}",rel(synapse_rtl),rel(role_rtl), env=env)
        print(f"Adaptive transition tick RTL: {role_rtl}")
        return 0
    if args.adaptive_pc_full_engine_only:
        out_dir=args.out_dir or Path("runs/adaptive_pc_full_engine_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";store_module="adaptive_pc_role_store_q20"
        engine_module="adaptive_pc_full_five_role_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv";store_rtl=rtl_dir/f"{store_module}.sv"
        engine_rtl=rtl_dir/f"{engine_module}.sv";tb=tb_dir/f"tb_{engine_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        write_adaptive_pc_role_store_rtl(store_rtl,store_module,synapse_module)
        write_adaptive_pc_full_engine_rtl(engine_rtl,engine_module,store_module)
        capture=(
            args.adaptive_pc_update_capture
            if args.adaptive_pc_update_capture is None or args.adaptive_pc_update_capture.is_absolute()
            else ROOT/args.adaptive_pc_update_capture
        )
        write_adaptive_pc_full_engine_test(tb,engine_module,memory_dir,capture)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator(rel(tb),f"tb_{engine_module}",rel(synapse_rtl),rel(store_rtl),rel(engine_rtl), env=env)
        print(f"Adaptive full five-role RTL: {engine_rtl}")
        return 0
    if args.adaptive_pc_synapse_only:
        out_dir=args.out_dir or Path("runs/adaptive_pc_synapse_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir=out_dir/"generated",out_dir/"tb"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        module="adaptive_pc_synapse_q20"
        rtl,tb=rtl_dir/f"{module}.sv",tb_dir/f"tb_{module}.sv"
        neuron_module="adaptive_pc_neuron_q20"
        neuron_rtl,neuron_tb=rtl_dir/f"{neuron_module}.sv",tb_dir/f"tb_{neuron_module}.sv"
        engine_module="adaptive_pc_five_role_update_q20"
        engine_rtl,engine_tb=rtl_dir/f"{engine_module}.sv",tb_dir/f"tb_{engine_module}.sv"
        write_adaptive_pc_synapse_rtl(rtl,module)
        write_adaptive_pc_synapse_test(tb,module)
        write_adaptive_pc_neuron_rtl(neuron_rtl,neuron_module,module)
        write_adaptive_pc_neuron_test(neuron_tb,neuron_module)
        write_adaptive_pc_five_role_rtl(engine_rtl,engine_module,neuron_module)
        write_adaptive_pc_five_role_test(engine_tb,engine_module)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator(rel(tb),f"tb_{module}",rel(rtl), env=env)
            env["VERILATOR_MDIR"]=str(out_dir/"obj_neuron")
            run_verilator(rel(neuron_tb),f"tb_{neuron_module}",rel(rtl),rel(neuron_rtl), env=env)
            env["VERILATOR_MDIR"]=str(out_dir/"obj_engine")
            run_verilator(rel(engine_tb),f"tb_{engine_module}",rel(rtl),rel(neuron_rtl),rel(engine_rtl), env=env)
        print(f"Adaptive PC synapse RTL: {rtl}")
        print(f"Adaptive PC neuron RTL:  {neuron_rtl}")
        print(f"Adaptive five-role RTL:  {engine_rtl}")
        return 0
    if args.prepare_openlane or args.run_openlane or args.prepare_role_parent or args.run_role_parent:
        args.emit_local_core_role_rtl = True
    artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")

    meta = artifact_meta(artifact)
    task_name = sv_ident(str(meta.get("task_name", "artifact_engine")))
    module = sv_ident(args.module or f"{task_name}_engine_local_q4_10")
    out_dir = args.out_dir if args.out_dir is not None else Path("runs") / f"{module}_flow"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    rtl_dir = out_dir / "generated"
    tb_dir = out_dir / "tb"

    keys = artifact_keys(artifact)
    hidden = int(meta["hidden"])
    kernels = artifact_engine_kernels(meta)
    fixed_roles = physical_fixed_roles(meta, args.physical_fixed_roles)
    unknown_fixed = sorted(fixed_roles - set(kernels))
    if unknown_fixed:
        raise SystemExit(f"--physical-fixed-roles contains roles not in artifact: {', '.join(unknown_fixed)}")
    blocks: list[tuple[str, str, dict[str, object]]] = []
    local_core_blocks: list[tuple[str, str, dict[str, object]]] = []
    local_core_sources: list[Path] = []
    for kernel in kernels:
        block_module = sv_ident(f"{module}_{kernel}")
        topology_json = out_dir / f"{block_module}_topology.json"
        topology_md = out_dir / f"{block_module}_topology.md"
        role_spec = meta.get("roles", {}).get(kernel, {}) if isinstance(meta.get("roles"), dict) else {}
        role_networks = int(role_spec.get("networks", 1)) if isinstance(role_spec, dict) else 1
        if f"{kernel}_W0" in keys:
            role_manifest = build_artifact_manifest(artifact, kernel, args.degree, role_networks)
        else:
            role_manifest = build_local_manifest(kernel_widths(kernel, hidden, meta), args.degree, role_networks)
        topology_json.parent.mkdir(parents=True, exist_ok=True)
        topology_json.write_text(json.dumps(role_manifest, indent=2) + "\n", encoding="ascii")
        write_manifest_markdown(topology_md, role_manifest)
        role_is_fixed = kernel in fixed_roles
        role_learn_mode = "none" if role_is_fixed else args.learn_mode
        rtl_dir.mkdir(parents=True, exist_ok=True)
        write_pkg(rtl_dir / f"{block_module}_pkg.sv", module=block_module, manifest=role_manifest)
        write_reference_role_rtl(rtl_dir / f"{block_module}.sv", module=block_module, manifest=role_manifest, learn_mode=role_learn_mode, frozen_params=role_is_fixed)

        tests = [(f"tb_{block_module}_equiv", False)]
        if not args.skip_learn and not role_is_fixed:
            tests.append((f"tb_{block_module}_learn_equiv", True))
        for tb_module, learn in tests:
            tb_sv = tb_dir / f"{tb_module}.sv"
            tb_sv.parent.mkdir(parents=True, exist_ok=True)
            write_reference_tb(tb_sv, module=block_module, manifest=role_manifest, ticks=args.ticks, act_kind=1, gamma_q=102, alpha_q=102, learn=learn)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                run_verilator( rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(rtl_dir / f"{block_module}.sv"), env=env)
        blocks.append((kernel, block_module, load_json(topology_json)))
        if args.emit_local_core_role_rtl:
            local_core_module_role = sv_ident(f"{block_module}_local_core")
            local_core_module_role_sv = rtl_dir / f"{local_core_module_role}.sv"
            write_local_core_role_rtl(local_core_module_role_sv, module=local_core_module_role, pkg_module=block_module, manifest=blocks[-1][2], learn_mode=role_learn_mode, frozen_params=role_is_fixed)
            local_core_blocks.append((kernel, local_core_module_role, blocks[-1][2]))
            local_core_sources.append(local_core_module_role_sv)
            local_core_tests = [(f"tb_{local_core_module_role}_equiv", False)]
            if not args.skip_learn and not role_is_fixed:
                local_core_tests.append((f"tb_{local_core_module_role}_learn_equiv", True))
            for tb_module, learn in local_core_tests:
                tb_sv = tb_dir / f"{tb_module}.sv"
                tb_sv.parent.mkdir(parents=True, exist_ok=True)
                write_reference_tb(tb_sv, module=local_core_module_role, manifest=role_manifest, ticks=args.ticks, act_kind=1, gamma_q=102, alpha_q=102, learn=learn)
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                    run_verilator( rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(local_core_module_role_sv), env=env)
            compare_tb = tb_dir / f"tb_{block_module}_vs_local_core_equiv.sv"
            compare_tb_module = f"tb_{block_module}_vs_local_core_equiv"
            write_role_compare_tb(compare_tb, ref_module=block_module, dut_module=local_core_module_role, tb_module=compare_tb_module, manifest=blocks[-1][2], ticks=args.ticks)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                run_verilator( rel(compare_tb), compare_tb_module, "-I" + rel(rtl_dir), rel(rtl_dir / f"{block_module}.sv"), rel(local_core_module_role_sv), env=env)
    engine_sv = rtl_dir / f"{module}.sv"
    write_engine_top(engine_sv, module=module, blocks=blocks)
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    tb_sv = tb_dir / f"tb_{module}_engine_equiv.sv"
    tb_module = write_engine_equiv_tb(tb_sv, module=module, blocks=blocks, total_edges=total_edges, total_neurons=total_neurons, ticks=args.ticks)
    if not args.skip_verilator:
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
        rtl_sources = [rel(rtl_dir / f"{block_module}.sv") for _, block_module, _ in blocks]
        run_verilator( rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(engine_sv), *rtl_sources, env=env)

    if args.emit_local_core_role_rtl:
        if len(local_core_blocks) != len(blocks):
            raise SystemExit("local-core engine compare requires local-core RTL for every role")
        local_core_engine_module = sv_ident(f"{module}_local_core")
        local_core_engine_sv = rtl_dir / f"{local_core_engine_module}.sv"
        write_engine_top(local_core_engine_sv, module=local_core_engine_module, blocks=local_core_blocks)
        compare_tb = tb_dir / f"tb_{module}_vs_local_core_engine_equiv.sv"
        compare_tb_module = f"tb_{module}_vs_local_core_engine_equiv"
        write_engine_compare_tb(compare_tb, ref_module=module, dut_module=local_core_engine_module, tb_module=compare_tb_module, blocks=blocks, total_edges=total_edges, total_neurons=total_neurons, ticks=args.ticks)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
            rtl_sources = [rtl_dir / f"{block_module}.sv" for _, block_module, _ in blocks]
            run_verilator( rel(compare_tb), compare_tb_module, "-I" + rel(rtl_dir), rel(engine_sv), rel(local_core_engine_sv), *[rel(path) for path in rtl_sources], *[rel(path) for path in local_core_sources], env=env)

    openlane_work_dir = args.openlane_work_dir or Path("/tmp") / f"ol_{module}_flow"
    openlane_run_tag = args.openlane_run_tag or f"{module}_route"

    role_dirs: dict[str, str] = {}
    if args.prepare_openlane or args.run_openlane:
        selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
        unknown_roles = sorted(selected_roles - set(kernels))
        if unknown_roles:
            raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
        openlane_blocks = local_core_blocks
        if len(openlane_blocks) != len(blocks):
            raise SystemExit("OpenLane requires local-core RTL for every role")
        openlane_lookup = {role: (block_module, manifest) for role, block_module, manifest in openlane_blocks}
        for role in kernels:
            if role not in selected_roles:
                continue
            prep_module, manifest = openlane_lookup[role]
            base_module = prep_module.removesuffix("_local_core")
            block_sv = rtl_dir / f"{prep_module}.sv"
            support_sv = [rtl_dir / f"{base_module}_pkg.sv"]
            role_dir = openlane_work_dir / "roles" / prep_module
            prepare_block_openlane(work_dir=role_dir, module=prep_module, block_sv=block_sv, support_sv=support_sv, role_name=role, manifest=manifest, clock_period=100.0, heuristic_diodes=args.openlane_heuristic_diodes, diode_on_ports=args.openlane_diode_on_ports, grt_ant_iters=args.openlane_grt_ant_iters, grt_ant_margin=args.openlane_grt_ant_margin, core_util=args.openlane_core_util, placement_density=args.openlane_density, extra_config={
                "SYNTH_NO_FLAT": True,
                "PL_RESIZER_DESIGN_OPTIMIZATIONS": True,
                "PL_RESIZER_TIMING_OPTIMIZATIONS": False,
                "GLB_RESIZER_DESIGN_OPTIMIZATIONS": True,
                "GLB_RESIZER_TIMING_OPTIMIZATIONS": False,
                "DRT_OPT_ITERS": 32,
            })
            role_dirs[role] = str(role_dir)
        openlane_work_dir.mkdir(parents=True, exist_ok=True)
        (openlane_work_dir / "hierarchy_manifest.json").write_text(
            json.dumps(
                {
                    "design_name": module,
                    "kind": "hierarchical_role_macro_plan",
                    "front_end": "artifact -> role RTL -> role/full-wrapper Verilator",
                    "physical_strategy": "harden each role first, then route the five-role parent wrapper",
                    "role_dirs": role_dirs,
                    "parent_wrapper": str(engine_sv),
                    "status": "role_openlane_dirs_prepared",
                },
                indent=2,
            )
            + "\n",
            encoding="ascii",
        )
    if args.run_openlane or args.prepare_role_parent or args.run_role_parent:
        for role, role_dir_text in role_dirs.items():
            role_dir = Path(role_dir_text)
            completed_gds = (
                role_dir
                / "runs"
                / f"{openlane_run_tag}_{role}"
                / "results"
                / "signoff"
                / f"{role_dir.name}.klayout.gds"
            )
            if completed_gds.exists():
                continue
            if args.run_openlane:
                run_openlane_docker(work_dir=role_dir, run_tag=f"{openlane_run_tag}_{role}", cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        if args.prepare_role_parent or args.run_role_parent:
            role_macro_root = args.role_macro_work_dir or openlane_work_dir
            role_macro_root = role_macro_root if role_macro_root.is_absolute() else ROOT / role_macro_root
            macro_out_dir = out_dir / "role_macro_composition"
            target_parent_module = local_core_engine_module
            target_parent_engine_sv = local_core_engine_sv
            target_parent_blocks = local_core_blocks
            role_macro_manifest = write_role_macro_manifest(path=macro_out_dir / "role_macro_composition.json", module=target_parent_module, roles=kernels, role_root=role_macro_root, blocks=target_parent_blocks, engine_sv=target_parent_engine_sv)
            (macro_out_dir / "README.md").write_text(
                "\n".join(
                    [
                        "# Role Macro Composition",
                        "",
                        "This directory records the fast physical hierarchy:",
                        "",
                        "```text",
                        "whole role GDS/LEF -> five-role inference engine parent",
                        "```",
                        "",
                        f"Status: `{role_macro_manifest['status']}`",
                        "",
                    ]
                ),
                encoding="ascii",
            )
            role_macro_manifest = export_role_lefs(role_manifest=role_macro_manifest, out_dir=macro_out_dir, cpus=args.openlane_cpus, memory=args.openlane_memory)
            (macro_out_dir / "role_macro_composition.json").write_text(
                json.dumps(role_macro_manifest, indent=2) + "\n",
                encoding="ascii",
            )
            parent_dir = macro_out_dir / "engine_parent"
            prepare_role_macro_parent_openlane(work_dir=parent_dir, module=target_parent_module, rtl_dir=rtl_dir, engine_sv=target_parent_engine_sv, blocks=target_parent_blocks, role_manifest=role_macro_manifest, total_neurons=total_neurons, total_edges=total_edges, clock_period=100.0, rtl_style="sequential", heuristic_diodes=args.openlane_heuristic_diodes, diode_on_ports=args.openlane_diode_on_ports, grt_ant_iters=args.openlane_grt_ant_iters, grt_ant_margin=args.openlane_grt_ant_margin, core_util=args.openlane_core_util, placement_density=args.openlane_density, role_local_parent=args.role_local_parent)
            if args.run_role_parent:
                parent_run_tag = f"{openlane_run_tag}_role_macro_parent"
                parent_ok = run_openlane_docker(work_dir=parent_dir, run_tag=parent_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min, allow_failure=args.orfs_direct_droute_parent)
                if args.orfs_direct_droute_parent:
                    gds = run_orfs_direct_droute_parent(work_dir=parent_dir, run_tag=parent_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
                    print(f"ORFS direct-route parent GDS:     {gds}")

    print("Main local engine flow complete.")
    print(f"Engine RTL: {engine_sv}")
    print(f"Tests:      {tb_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
