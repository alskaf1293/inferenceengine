#!/usr/bin/env python3
"""Run the main local-neighbor artifact-to-RTL verification flow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from openlane_flow import (
    export_role_lefs,
    prepare_block_openlane,
    prepare_plain_openlane,
    prepare_role_macro_parent_openlane,
    run_openlane_docker,
    run_orfs_direct_droute_parent,
    write_role_macro_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = (
    ROOT / "runs" / "smoke_test_cartpole" / "cartpole_five_role_smoke.npz"
)
ENGINE_KERNELS = ["encoder", "transition", "decoder", "policy", "value"]

LOCAL_RTL_STACK_TESTS = (
    (
        "local_replay_memory",
        ("rtl/local_replay_memory.sv", "tb/tb_local_replay_memory.sv"),
        "tb_local_replay_memory",
    ),
    (
        "local_replay_neuron",
        ("rtl/local_replay_memory.sv", "rtl/local_replay_neuron.sv", "tb/tb_local_replay_neuron.sv"),
        "tb_local_replay_neuron",
    ),
    (
        "local_pc_synapse",
        ("rtl/local_pc_synapse.sv", "tb/tb_local_pc_synapse.sv"),
        "tb_local_pc_synapse",
    ),
    (
        "local_pc_neuron",
        (
            "rtl/local_replay_memory.sv",
            "rtl/local_replay_neuron.sv",
            "rtl/local_pc_synapse.sv",
            "rtl/local_pc_neuron.sv",
            "tb/tb_local_pc_neuron.sv",
        ),
        "tb_local_pc_neuron",
    ),
    (
        "local_pc_network_slice",
        (
            "rtl/local_replay_memory.sv",
            "rtl/local_replay_neuron.sv",
            "rtl/local_pc_synapse.sv",
            "rtl/local_pc_neuron.sv",
            "rtl/local_pc_network_slice.sv",
            "tb/tb_local_pc_network_slice.sv",
        ),
        "tb_local_pc_network_slice",
    ),
    (
        "local_pc_role_block",
        (
            "rtl/local_replay_memory.sv",
            "rtl/local_replay_neuron.sv",
            "rtl/local_pc_synapse.sv",
            "rtl/local_pc_neuron.sv",
            "rtl/local_pc_role_block.sv",
            "tb/tb_local_pc_role_block.sv",
        ),
        "tb_local_pc_role_block",
    ),
    (
        "local_pc_five_role_skeleton",
        (
            "rtl/local_replay_memory.sv",
            "rtl/local_replay_neuron.sv",
            "rtl/local_pc_synapse.sv",
            "rtl/local_pc_neuron.sv",
            "rtl/local_pc_role_block.sv",
            "rtl/local_pc_five_role_skeleton.sv",
            "tb/tb_local_pc_five_role_skeleton.sv",
        ),
        "tb_local_pc_five_role_skeleton",
    ),
)

ROLES = ("encoder", "decoder", "transition", "policy", "value")
LOCAL_RTL_ENGINE_ROLES = ("encoder", "transition", "decoder", "policy", "value")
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


def build_role_ownership_manifest(role: str, module: str, manifest: dict[str, object]) -> dict[str, object]:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest.get("networks", 1))
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    neurons: list[dict[str, object]] = []
    synapses: list[dict[str, object]] = []
    memories: list[dict[str, object]] = []

    for network in range(networks):
        for layer_idx, width in enumerate(widths):
            for neuron_idx in range(width):
                neuron_id = f"{role}.net{network}.layer{layer_idx}.neuron{neuron_idx}"
                neurons.append(
                    {
                        "id": neuron_id,
                        "role": role,
                        "module": module,
                        "network": network,
                        "layer": layer_idx,
                        "index": neuron_idx,
                        "owner_scope": "neuron",
                        "state_owned": ["activity", "prediction_error", "bias"],
                    }
                )
                memories.append(
                    {
                        "id": f"{neuron_id}.experience_memory",
                        "owner": neuron_id,
                        "owner_scope": "neuron",
                        "fields": ["activity", "prediction_error"],
                        "bounded": True,
                        "role_wide": False,
                    }
                )
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            for edge_idx, edge in enumerate(edges):
                assert isinstance(edge, dict)
                src = f"{role}.net{network}.layer{int(pair['from_layer'])}.neuron{int(edge['lower'])}"
                dst = f"{role}.net{network}.layer{int(pair['to_layer'])}.neuron{int(edge['upper'])}"
                synapses.append(
                    {
                        "id": f"{dst}.synapse_from.layer{int(pair['from_layer'])}.neuron{int(edge['lower'])}",
                        "role": role,
                        "module": module,
                        "network": network,
                        "layer_pair": pair_idx,
                        "edge_index": edge_idx,
                        "source_neuron": src,
                        "destination_neuron": dst,
                        "owner": dst,
                        "owner_scope": "synapse",
                        "state_owned": ["weight", "eligibility", "slow_weight_if_enabled"],
                    }
                )
    return {
        "role": role,
        "module": module,
        "numeric": manifest.get("numeric"),
        "widths": widths,
        "networks": networks,
        "neurons": neurons,
        "synapses": synapses,
        "local_memories": memories,
        "counts": {
            "neurons": len(neurons),
            "synapses": len(synapses),
            "local_memories": len(memories),
        },
    }


def build_engine_ownership_manifest(module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> dict[str, object]:
    roles = [build_role_ownership_manifest(role, block_module, manifest) for role, block_module, manifest in blocks]
    return {
        "schema": "neuron_synapse_ownership_manifest_v1",
        "engine_module": module,
        "global_coordination_allowed": ["clock", "reset", "phase", "fan_in_slot", "fixed_modulatory_scalars"],
        "forbidden_global_owners": [
            "central_replay_buffer",
            "global_sampler",
            "role_wide_experience_store",
            "layer_wide_experience_store",
            "central_training_datapath",
        ],
        "roles": roles,
        "counts": {
            "roles": len(roles),
            "neurons": sum(int(role["counts"]["neurons"]) for role in roles),  # type: ignore[index]
            "synapses": sum(int(role["counts"]["synapses"]) for role in roles),  # type: ignore[index]
            "local_memories": sum(int(role["counts"]["local_memories"]) for role in roles),  # type: ignore[index]
        },
    }


def audit_engine_ownership_manifest(manifest: dict[str, object]) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    roles = manifest.get("roles")
    if not isinstance(roles, list) or not roles:
        errors.append("roles must be a non-empty list")
        roles = []
    seen_neurons: set[str] = set()
    seen_synapses: set[str] = set()
    for role in roles:
        if not isinstance(role, dict):
            errors.append("role entry is not an object")
            continue
        role_name = str(role.get("role", "<missing>"))
        neurons = role.get("neurons")
        synapses = role.get("synapses")
        memories = role.get("local_memories")
        if not isinstance(neurons, list):
            errors.append(f"{role_name}: neurons must be a list")
            neurons = []
        if not isinstance(synapses, list):
            errors.append(f"{role_name}: synapses must be a list")
            synapses = []
        if not isinstance(memories, list):
            errors.append(f"{role_name}: local_memories must be a list")
            memories = []
        role_neurons: set[str] = set()
        for neuron in neurons:
            if not isinstance(neuron, dict):
                errors.append(f"{role_name}: neuron entry is not an object")
                continue
            neuron_id = str(neuron.get("id", ""))
            if not neuron_id:
                errors.append(f"{role_name}: neuron without id")
                continue
            if neuron_id in seen_neurons:
                errors.append(f"duplicate neuron id: {neuron_id}")
            seen_neurons.add(neuron_id)
            role_neurons.add(neuron_id)
            if neuron.get("owner_scope") != "neuron":
                errors.append(f"{neuron_id}: owner_scope must be neuron")
            state_owned = neuron.get("state_owned")
            if not isinstance(state_owned, list) or not {"activity", "prediction_error", "bias"}.issubset(set(state_owned)):
                errors.append(f"{neuron_id}: missing required neuron-owned state")
        for synapse in synapses:
            if not isinstance(synapse, dict):
                errors.append(f"{role_name}: synapse entry is not an object")
                continue
            synapse_id = str(synapse.get("id", ""))
            if not synapse_id:
                errors.append(f"{role_name}: synapse without id")
                continue
            if synapse_id in seen_synapses:
                errors.append(f"duplicate synapse id: {synapse_id}")
            seen_synapses.add(synapse_id)
            if synapse.get("owner_scope") != "synapse":
                errors.append(f"{synapse_id}: owner_scope must be synapse")
            owner = str(synapse.get("owner", ""))
            destination = str(synapse.get("destination_neuron", ""))
            source = str(synapse.get("source_neuron", ""))
            if owner != destination:
                errors.append(f"{synapse_id}: synapse owner must equal destination neuron")
            if destination not in role_neurons:
                errors.append(f"{synapse_id}: destination neuron is undeclared")
            if source not in role_neurons:
                errors.append(f"{synapse_id}: source neuron is undeclared")
            state_owned = synapse.get("state_owned")
            if not isinstance(state_owned, list) or "weight" not in state_owned:
                errors.append(f"{synapse_id}: missing synapse-owned weight")
        for memory in memories:
            if not isinstance(memory, dict):
                errors.append(f"{role_name}: memory entry is not an object")
                continue
            memory_id = str(memory.get("id", ""))
            owner = str(memory.get("owner", ""))
            if memory.get("owner_scope") != "neuron":
                errors.append(f"{memory_id}: memory owner_scope must be neuron")
            if owner not in role_neurons:
                errors.append(f"{memory_id}: memory owner is undeclared")
            if memory.get("bounded") is not True:
                errors.append(f"{memory_id}: memory must be bounded")
            if memory.get("role_wide") is not False:
                errors.append(f"{memory_id}: memory must not be role-wide")
    forbidden = manifest.get("forbidden_global_owners")
    if not isinstance(forbidden, list) or not forbidden:
        errors.append("forbidden_global_owners must be declared")
    counts = manifest.get("counts")
    if isinstance(counts, dict):
        if int(counts.get("neurons", -1)) != len(seen_neurons):
            errors.append("neuron count does not match declared neurons")
        if int(counts.get("synapses", -1)) != len(seen_synapses):
            errors.append("synapse count does not match declared synapses")
    else:
        errors.append("counts object is missing")
    return {
        "schema": "neuron_synapse_ownership_audit_v1",
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "counts": counts if isinstance(counts, dict) else {},
    }


def write_engine_ownership_artifacts(out_dir: Path, module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> tuple[Path, Path, dict[str, object]]:
    ownership_manifest = build_engine_ownership_manifest(module, blocks)
    ownership_audit = audit_engine_ownership_manifest(ownership_manifest)
    manifest_path = out_dir / "ownership_manifest.json"
    audit_path = out_dir / "ownership_audit.json"
    manifest_path.write_text(json.dumps(ownership_manifest, indent=2) + "\n", encoding="ascii")
    audit_path.write_text(json.dumps(ownership_audit, indent=2) + "\n", encoding="ascii")
    if ownership_audit.get("passed") is not True:
        raise RuntimeError(f"ownership audit failed: {ownership_audit['errors']}")
    return manifest_path, audit_path, ownership_audit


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


def run_local_rtl_stack() -> int:
    build_dir = ROOT / "runs" / "rtl_local_replay"
    build_dir.mkdir(parents=True, exist_ok=True)
    for name, sources, top in LOCAL_RTL_STACK_TESTS:
        output = build_dir / f"{top}.vvp"
        compile_cmd = [
            "iverilog",
            "-g2012",
            "-Wall",
            "-o",
            str(output),
            *sources,
        ]
        print("+ " + " ".join(compile_cmd), flush=True)
        subprocess.run(compile_cmd, cwd=ROOT, check=True)
        run_cmd = ["vvp", str(output)]
        print("+ " + " ".join(run_cmd), flush=True)
        subprocess.run(run_cmd, cwd=ROOT, check=True)

        lint_cmd = ["verilator", "--lint-only", "--timing", "--Wall", "--top-module", top, *sources]
        print("+ " + " ".join(lint_cmd), flush=True)
        subprocess.run(lint_cmd, cwd=ROOT, check=True)
        print(f"local RTL stack stage PASS: {name}", flush=True)
    print("local RTL stack PASS")
    return 0


LOCAL_TILE_MODULE = "local_pc_neuron_tile"
LOCAL_TILE_FANIN = 4
LOCAL_TILE_DATA_WIDTH = 16
LOCAL_TILE_FRAC_BITS = 8
LOCAL_TILE_ADDR_WIDTH = 6


def write_local_pc_neuron_tile_wrapper(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""`default_nettype none

module {LOCAL_TILE_MODULE} (
  input  logic clk,
  input  logic rst_n,
  input  logic load_i,
  input  logic [1:0] load_synapse_i,
  input  logic signed [15:0] load_weight_i,
  input  logic signed [15:0] load_eligibility_i,
  input  logic live_write_i,
  input  logic signed [15:0] live_activity_i,
  input  logic signed [15:0] live_error_i,
  input  logic recall_valid_i,
  input  logic [5:0] recall_slot_i,
  input  logic update_i,
  input  logic signed [63:0] pre_activity_i,
  input  logic signed [15:0] decay_i,
  input  logic signed [15:0] learning_rate_i,
  input  logic signed [15:0] precision_i,
  input  logic signed [15:0] target_rate_i,
  input  logic signed [15:0] transition_coupling_i,
  output logic recall_valid_o,
  output logic signed [15:0] recall_activity_o,
  output logic signed [15:0] recall_error_o,
  output logic signed [15:0] activation_sum_o,
  output logic signed [63:0] weight_o,
  output logic signed [63:0] eligibility_o,
  output logic signed [63:0] target_weight_o,
  output logic signed [63:0] adam_m_o,
  output logic signed [63:0] adam_v_o
);
  local_pc_neuron #(
    .FANIN({LOCAL_TILE_FANIN}),
    .DATA_WIDTH({LOCAL_TILE_DATA_WIDTH}),
    .FRAC_BITS({LOCAL_TILE_FRAC_BITS}),
    .ADDR_WIDTH({LOCAL_TILE_ADDR_WIDTH})
  ) u_tile (
    .clk(clk),
    .rst_n(rst_n),
    .load_i(load_i),
    .load_synapse_i(load_synapse_i),
    .load_weight_i(load_weight_i),
    .load_eligibility_i(load_eligibility_i),
    .live_write_i(live_write_i),
    .live_activity_i(live_activity_i),
    .live_error_i(live_error_i),
    .recall_valid_i(recall_valid_i),
    .recall_slot_i(recall_slot_i),
    .update_i(update_i),
    .pre_activity_i(pre_activity_i),
    .decay_i(decay_i),
    .learning_rate_i(learning_rate_i),
    .precision_i(precision_i),
    .target_rate_i(target_rate_i),
    .transition_coupling_i(transition_coupling_i),
    .recall_valid_o(recall_valid_o),
    .recall_activity_o(recall_activity_o),
    .recall_error_o(recall_error_o),
    .activation_sum_o(activation_sum_o),
    .weight_o(weight_o),
    .eligibility_o(eligibility_o),
    .target_weight_o(target_weight_o),
    .adam_m_o(adam_m_o),
    .adam_v_o(adam_v_o)
  );
endmodule

`default_nettype wire
""",
        encoding="ascii",
    )


def local_tile_pin_order_lines() -> list[str]:
    return [
        "#S",
        "@min_distance=2.0",
        "clk",
        "rst_n",
        "load_i",
        "load_synapse_i.*",
        "load_weight_i.*",
        "load_eligibility_i.*",
        "live_write_i",
        "live_activity_i.*",
        "live_error_i.*",
        "",
        "#W",
        "@min_distance=2.0",
        "recall_valid_i",
        "recall_slot_i.*",
        "update_i",
        "pre_activity_i.*",
        "decay_i.*",
        "learning_rate_i.*",
        "precision_i.*",
        "target_rate_i.*",
        "transition_coupling_i.*",
        "",
        "#E",
        "@min_distance=2.0",
        "recall_valid_o",
        "recall_activity_o.*",
        "recall_error_o.*",
        "activation_sum_o.*",
        "",
        "#N",
        "@min_distance=2.0",
        "weight_o.*",
        "eligibility_o.*",
        "target_weight_o.*",
        "adam_m_o.*",
        "adam_v_o.*",
        "",
    ]


def write_local_tile_manifest(work_dir: Path, *, run_tag: str | None, openlane_ran: bool) -> dict[str, object]:
    run_dir = work_dir / "runs" / run_tag if run_tag else None
    gds = run_dir / "results" / "signoff" / f"{LOCAL_TILE_MODULE}.klayout.gds" if run_dir else None
    final_def = run_dir / "results" / "final" / "def" / f"{LOCAL_TILE_MODULE}.def" if run_dir else None
    gate_netlist = run_dir / "results" / "final" / "verilog" / "gl" / f"{LOCAL_TILE_MODULE}.v" if run_dir else None
    manifest = {
        "kind": "gds5_local_pc_neuron_tile_optimizer_target_precision_transition",
        "hardware_claim": "local_tile_gds_only",
        "walker_full_engine": False,
        "anchor": "transition_precision_epistemic_batch64_warmup5000_three_seed",
        "top_module": LOCAL_TILE_MODULE,
        "fanin": LOCAL_TILE_FANIN,
        "data_width": LOCAL_TILE_DATA_WIDTH,
        "frac_bits": LOCAL_TILE_FRAC_BITS,
        "addr_width": LOCAL_TILE_ADDR_WIDTH,
        "replay_slots": 1 << LOCAL_TILE_ADDR_WIDTH,
        "batch64_capacity": True,
        "local_replay_owner": True,
        "synapse_owned_weight": True,
        "synapse_owned_eligibility": True,
        "batch64_grad_accumulator": True,
        "adam_state": True,
        "target_state": True,
        "entropy_precision_state": True,
        "transition_coupling_path": True,
        "openlane_ran": openlane_ran,
        "run_tag": run_tag,
        "gds": str(gds) if gds and gds.exists() else None,
        "def": str(final_def) if final_def and final_def.exists() else None,
        "gate_netlist": str(gate_netlist) if gate_netlist and gate_netlist.exists() else None,
        "status": "gds5_complete" if gds and gds.exists() else "prepared",
        "implemented_steps": [
            "per-synapse batch64 gradient accumulator",
            "per-synapse Adam-equivalent m/v optimizer state",
            "per-synapse target slow copy",
            "explicit precision/temperature modulation input",
            "transition-coupling gradient input path",
        ],
        "next_steps": [
            "replace autograd role updates with PC/local gradient role-by-role",
            "compose multiple tiles into a role block",
            "route a five-role skeleton",
        ],
    }
    (work_dir / "gds5_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    return manifest


def prepare_local_tile_gds(work_dir: Path) -> dict[str, object]:
    work_dir = work_dir if work_dir.is_absolute() else ROOT / work_dir
    wrapper = work_dir / "src" / f"{LOCAL_TILE_MODULE}.sv"
    write_local_pc_neuron_tile_wrapper(wrapper)
    sources = [
        ROOT / "rtl" / "local_replay_memory.sv",
        ROOT / "rtl" / "local_replay_neuron.sv",
        ROOT / "rtl" / "local_pc_synapse.sv",
        ROOT / "rtl" / "local_pc_neuron.sv",
        wrapper,
    ]
    prepare_plain_openlane(
        work_dir=work_dir,
        module=LOCAL_TILE_MODULE,
        sources=sources,
        pin_order_lines=local_tile_pin_order_lines(),
        clock_period=100.0,
        die_area="0 0 1600 1600",
        core_area="40 40 1560 1560",
        density=0.45,
        core_util=25,
        heuristic_diodes=False,
        diode_on_ports="none",
        run_signoff=False,
        extra_config={
            "DESIGN_IS_CORE": False,
            "FP_PDN_MULTILAYER": False,
            "SYNTH_ELABORATE_ONLY": False,
        },
    )
    return write_local_tile_manifest(work_dir, run_tag=None, openlane_ran=False)


def run_local_tile_gds(work_dir: Path, *, run_tag: str, cpus: int, memory: str, timeout_min: int | None) -> dict[str, object]:
    work_dir = work_dir if work_dir.is_absolute() else ROOT / work_dir
    prepare_local_tile_gds(work_dir)
    run_openlane_docker(work_dir=work_dir, run_tag=run_tag, cpus=cpus, memory=memory, timeout_min=timeout_min)
    return write_local_tile_manifest(work_dir, run_tag=run_tag, openlane_ran=True)


HIERARCHY_SUPPORT_SV = [
    ROOT / "rtl" / "local_replay_memory.sv",
    ROOT / "rtl" / "local_replay_neuron.sv",
    ROOT / "rtl" / "local_pc_synapse.sv",
    ROOT / "rtl" / "local_pc_neuron.sv",
]


def hierarchy_pin_order_lines(kind: str) -> list[str]:
    common_west = [
        "load_i", "load_neuron_i", "load_weight_i.*", "load_eligibility_i.*",
        "live_write_i", "live_activity_i.*", "live_error_i.*", "recall_valid_i",
        "recall_slot_i.*", "update_i", "decay_i.*", "learning_rate_i.*",
        "precision_i.*", "target_rate_i.*", "transition_coupling_i.*",
    ]
    if kind == "five_role":
        common_west.insert(1, "load_role_i.*")
        east = ["recall_valid_o", "policy_activity_o.*", "value_activity_o.*"]
        north: list[str] = []
    else:
        east = ["recall_valid_o", "recall_activity_o.*", "recall_error_o.*", "activation_sum_o.*"]
        north = ["weight_o.*", "target_weight_o.*", "adam_m_o.*", "adam_v_o.*"]
    return [
        "#S", "@min_distance=2.0", "clk", "rst_n", "",
        "#W", "@min_distance=2.0", *common_west, "",
        "#E", "@min_distance=2.0", *east, "",
        "#N", "@min_distance=2.0", *north, "",
    ]


def hierarchy_manifest(work_dir: Path, *, kind: str, module: str, run_tag: str | None, openlane_ran: bool) -> dict[str, object]:
    run_dir = work_dir / "runs" / run_tag if run_tag else None
    gds = run_dir / "results" / "signoff" / f"{module}.klayout.gds" if run_dir else None
    final_def = run_dir / "results" / "final" / "def" / f"{module}.def" if run_dir else None
    gate_netlist = run_dir / "results" / "final" / "verilog" / "gl" / f"{module}.v" if run_dir else None
    manifest = {
        "kind": kind,
        "hardware_claim": "hierarchical_gds_skeleton_only",
        "walker_full_engine": False,
        "module": module,
        "openlane_ran": openlane_ran,
        "run_tag": run_tag,
        "gds": str(gds) if gds and gds.exists() else None,
        "def": str(final_def) if final_def and final_def.exists() else None,
        "gate_netlist": str(gate_netlist) if gate_netlist and gate_netlist.exists() else None,
        "status": "complete" if gds and gds.exists() else "prepared",
        "preserves": [
            "local tile-owned replay memory",
            "per-synapse batch64 accumulator",
            "per-synapse optimizer state",
            "per-synapse target copy",
            "explicit precision and transition-coupling inputs",
        ],
    }
    (work_dir / f"{kind}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    return manifest


def prepare_hierarchy_gds(work_dir: Path, *, kind: str) -> dict[str, object]:
    work_dir = work_dir if work_dir.is_absolute() else ROOT / work_dir
    run_signoff = kind in {"gds8_role_block_signoff", "gds9_five_role_signoff", "gds10_role_block_clean", "gds10_five_role_clean"}
    clean_physical = kind in {"gds10_role_block_clean", "gds10_five_role_clean"}
    if kind in {"gds6_role_block", "gds8_role_block_signoff", "gds10_role_block_clean"}:
        module = "local_pc_role_block"
        sources = [*HIERARCHY_SUPPORT_SV, ROOT / "rtl" / "local_pc_role_block.sv"]
        if clean_physical:
            die_area, core_area, density, util = "0 0 2800 2800", "100 100 2700 2700", 0.28, 14
        else:
            die_area, core_area, density, util = "0 0 2200 2200", "50 50 2150 2150", 0.42, 25
        pins = hierarchy_pin_order_lines("role_block")
    elif kind in {"gds7_five_role_skeleton", "gds9_five_role_signoff", "gds10_five_role_clean"}:
        module = "local_pc_five_role_skeleton"
        sources = [*HIERARCHY_SUPPORT_SV, ROOT / "rtl" / "local_pc_role_block.sv", ROOT / "rtl" / "local_pc_five_role_skeleton.sv"]
        if clean_physical:
            die_area, core_area, density, util = "0 0 5000 5000", "140 140 4860 4860", 0.24, 12
        else:
            die_area, core_area, density, util = "0 0 3600 3600", "80 80 3520 3520", 0.35, 20
        pins = hierarchy_pin_order_lines("five_role")
    else:
        raise ValueError(f"unknown hierarchy kind: {kind}")
    extra_config = {"DESIGN_IS_CORE": False, "FP_PDN_MULTILAYER": False}
    if clean_physical:
        extra_config.update({
            "RUN_HEURISTIC_DIODE_INSERTION": True,
            "DIODE_ON_PORTS": "both",
            "HEURISTIC_ANTENNA_THRESHOLD": 75,
            "HEURISTIC_ANTENNA_INSERTION_MODE": "balanced",
            "GRT_REPAIR_ANTENNAS": True,
            "GRT_ANT_ITERS": 64,
            "GRT_MAX_DIODE_INS_ITERS": 64,
            "GRT_ANT_MARGIN": 25,
            "MAX_FANOUT_CONSTRAINT": 64,
            "PL_RESIZER_MAX_SLEW_MARGIN": 35,
            "PL_RESIZER_MAX_CAP_MARGIN": 20,
            "GLB_RESIZER_MAX_SLEW_MARGIN": 25,
            "GLB_RESIZER_MAX_CAP_MARGIN": 15,
            "GRT_ADJUSTMENT": 0.18,
            "DRT_OPT_ITERS": 40,
        })
    prepare_plain_openlane(
        work_dir=work_dir,
        module=module,
        sources=sources,
        pin_order_lines=pins,
        clock_period=100.0,
        die_area=die_area,
        core_area=core_area,
        density=density,
        core_util=util,
        heuristic_diodes=clean_physical,
        diode_on_ports="both" if clean_physical else "none",
        run_signoff=run_signoff,
        extra_config=extra_config,
    )
    return hierarchy_manifest(work_dir, kind=kind, module=module, run_tag=None, openlane_ran=False)


def run_hierarchy_gds(work_dir: Path, *, kind: str, run_tag: str, cpus: int, memory: str, timeout_min: int | None) -> dict[str, object]:
    work_dir = work_dir if work_dir.is_absolute() else ROOT / work_dir
    prepared = prepare_hierarchy_gds(work_dir, kind=kind)
    module = str(prepared["module"])
    run_openlane_docker(work_dir=work_dir, run_tag=run_tag, cpus=cpus, memory=memory, timeout_min=timeout_min)
    return hierarchy_manifest(work_dir, kind=kind, module=module, run_tag=run_tag, openlane_ran=True)


def default_local_rtl_engine_manifest() -> dict:
    return {
        "module": "local_rtl_engine_stub",
        "roles": [
            {"name": name, "index": idx, "neurons": 2, "fanin": 1}
            for idx, name in enumerate(LOCAL_RTL_ENGINE_ROLES)
        ],
        "data_width": 16,
        "frac_bits": 8,
        "addr_width": 4,
        "batch_size": 16,
    }


def load_local_rtl_engine_manifest(path: Path | None) -> dict:
    manifest = default_local_rtl_engine_manifest()
    if path is not None:
        loaded = json.loads(path.read_text(encoding="ascii"))
        manifest.update(loaded)
    roles = manifest.get("roles", [])
    if not roles:
        raise ValueError("local RTL engine manifest must declare at least one role")
    if len(roles) > 8:
        raise ValueError("generated smoke shell supports up to 8 roles")
    for idx, role in enumerate(roles):
        role.setdefault("index", idx)
        role.setdefault("neurons", 2)
        role.setdefault("fanin", 1)
        if role["neurons"] != 2 or role["fanin"] != 1:
            raise ValueError("current generated shell requires neurons=2 and fanin=1 per role")
    return manifest


def write_generated_local_rtl_engine(out_dir: Path, manifest: dict) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rtl_dir = out_dir / "rtl"
    tb_dir = out_dir / "tb"
    rtl_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    module_name = sv_ident(str(manifest.get("module", "local_rtl_engine_stub")))
    tb_module = f"tb_{module_name}"
    roles = manifest["roles"]
    engine_path = rtl_dir / f"{module_name}.sv"
    tb_path = tb_dir / f"{tb_module}.sv"
    manifest_path = out_dir / "manifest.json"

    port_decls = [
        "input  logic clk",
        "input  logic rst_n",
        "input  logic recall_start_i",
        "input  logic load_i",
        "input  logic [2:0] load_role_i",
        "input  logic load_neuron_i",
        "input  logic signed [DATA_WIDTH-1:0] load_weight_i",
        "input  logic signed [DATA_WIDTH-1:0] load_eligibility_i",
        "input  logic live_write_i",
        "input  logic update_i",
        "input  logic signed [DATA_WIDTH-1:0] decay_i",
        "input  logic signed [DATA_WIDTH-1:0] learning_rate_i",
        "output logic recall_valid_o",
        "output logic recall_done_o",
    ]
    for role in roles:
        ident = sv_ident(role["name"])
        port_decls.extend([
            f"input  logic signed [DATA_WIDTH-1:0] {ident}_activity_i",
            f"input  logic signed [DATA_WIDTH-1:0] {ident}_error_i",
            f"output logic signed [DATA_WIDTH-1:0] {ident}_sum_o",
            f"output logic signed [DATA_WIDTH-1:0] {ident}_recall_activity_o",
        ])

    lines = [
        "`default_nettype none",
        "/* verilator lint_off DECLFILENAME */",
        "",
        "// Generated composition smoke shell: five named roles built from local PC network slices.",
        f"module {module_name} #(",
        "  parameter integer DATA_WIDTH = 16,",
        "  parameter integer FRAC_BITS = 8,",
        "  parameter integer ADDR_WIDTH = 4,",
        "  parameter integer BATCH_SIZE = 16",
        ")(",
    ]
    for idx, decl in enumerate(port_decls):
        comma = "," if idx + 1 < len(port_decls) else ""
        lines.append(f"  {decl}{comma}")
    lines.extend([
        ");",
        f"  localparam integer ROLE_COUNT = {len(roles)};",
        "  logic [ROLE_COUNT-1:0] role_valid;",
        "  logic [ROLE_COUNT-1:0] role_done;",
        "  assign recall_valid_o = &role_valid;",
        "  assign recall_done_o = &role_done;",
        "  logic signed [DATA_WIDTH-1:0] precision_const = 16'sd256;",
        "  logic signed [DATA_WIDTH-1:0] target_rate_const = 16'sd13;",
        "  logic signed [DATA_WIDTH-1:0] transition_coupling_const = '0;",
        "",
    ])

    for role_pos, role in enumerate(roles):
        ident = sv_ident(role["name"])
        role_index = int(role["index"])
        lines.extend([
            "  /* verilator lint_off UNUSEDSIGNAL */",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_n1_sum;",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_n1_recall_activity;",
            "  /* verilator lint_on UNUSEDSIGNAL */",
            f"  local_pc_network_slice #(",
            "    .DATA_WIDTH(DATA_WIDTH),",
            "    .FRAC_BITS(FRAC_BITS),",
            "    .ADDR_WIDTH(ADDR_WIDTH),",
            "    .BATCH_SIZE(BATCH_SIZE)",
            f"  ) u_{ident} (",
            "    .clk(clk),",
            "    .rst_n(rst_n),",
            "    .recall_start_i(recall_start_i),",
            f"    .load_i(load_i && (load_role_i == 3'd{role_index})),",
            "    .load_neuron_i(load_neuron_i),",
            "    .load_weight_i(load_weight_i),",
            "    .load_eligibility_i(load_eligibility_i),",
            "    .live_write_i(live_write_i),",
            f"    .neuron0_activity_i({ident}_activity_i),",
            f"    .neuron0_error_i({ident}_error_i),",
            f"    .neuron1_activity_i({ident}_activity_i),",
            f"    .neuron1_error_i({ident}_error_i),",
            "    .update_i(update_i),",
            "    .decay_i(decay_i),",
            "    .learning_rate_i(learning_rate_i),",
            "    .precision_i(precision_const),",
            "    .target_rate_i(target_rate_const),",
            "    .transition_coupling_i(transition_coupling_const),",
            f"    .recall_valid_o(role_valid[{role_pos}]),",
            f"    .recall_done_o(role_done[{role_pos}]),",
            f"    .neuron0_sum_o({ident}_sum_o),",
            f"    .neuron1_sum_o({ident}_n1_sum),",
            f"    .neuron0_recall_activity_o({ident}_recall_activity_o),",
            f"    .neuron1_recall_activity_o({ident}_n1_recall_activity)",
            "  );",
            "",
        ])
    lines.extend([
        "endmodule",
        "",
        "/* verilator lint_on DECLFILENAME */",
        "`default_nettype wire",
        "",
    ])
    engine_path.write_text("\n".join(lines), encoding="ascii")

    tb = [
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  localparam integer DATA_WIDTH = 16;",
        "",
        "  logic clk;",
        "  logic rst_n;",
        "  logic recall_start;",
        "  logic load;",
        "  logic [2:0] load_role;",
        "  logic load_neuron;",
        "  logic signed [DATA_WIDTH-1:0] load_weight;",
        "  logic signed [DATA_WIDTH-1:0] load_eligibility;",
        "  logic live_write;",
        "  logic update;",
        "  logic signed [DATA_WIDTH-1:0] decay;",
        "  logic signed [DATA_WIDTH-1:0] learning_rate;",
        "  logic recall_valid;",
        "  logic recall_done;",
    ]
    for role in roles:
        ident = sv_ident(role["name"])
        tb.extend([
            f"  logic signed [DATA_WIDTH-1:0] {ident}_activity;",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_error;",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_sum;",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_recall_activity;",
        ])
    tb.extend([
        "  integer i;",
        "  integer observed;",
        "",
        "  always #5 clk = !clk;",
        "",
        f"  {module_name} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .recall_start_i(recall_start),",
        "    .load_i(load),",
        "    .load_role_i(load_role),",
        "    .load_neuron_i(load_neuron),",
        "    .load_weight_i(load_weight),",
        "    .load_eligibility_i(load_eligibility),",
        "    .live_write_i(live_write),",
        "    .update_i(update),",
        "    .decay_i(decay),",
        "    .learning_rate_i(learning_rate),",
        "    .recall_valid_o(recall_valid),",
        "    .recall_done_o(recall_done),",
    ])
    role_ports = []
    for role in roles:
        ident = sv_ident(role["name"])
        role_ports.extend([
            f"    .{ident}_activity_i({ident}_activity)",
            f"    .{ident}_error_i({ident}_error)",
            f"    .{ident}_sum_o({ident}_sum)",
            f"    .{ident}_recall_activity_o({ident}_recall_activity)",
        ])
    for idx, line in enumerate(role_ports):
        comma = "," if idx + 1 < len(role_ports) else ""
        tb.append(f"{line}{comma}")
    tb.extend([
        "  );",
        "",
        "  task load_role_weight(input logic [2:0] role, input logic neuron, input logic signed [DATA_WIDTH-1:0] value);",
        "    begin",
        "      @(negedge clk);",
        "      load = 1'b1;",
        "      load_role = role;",
        "      load_neuron = neuron;",
        "      load_weight = value;",
        "      load_eligibility = '0;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      load = 1'b0;",
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    clk = 1'b0;",
        "    rst_n = 1'b0;",
        "    recall_start = 1'b0;",
        "    load = 1'b0;",
        "    load_role = '0;",
        "    load_neuron = 1'b0;",
        "    load_weight = '0;",
        "    load_eligibility = '0;",
        "    live_write = 1'b0;",
        "    update = 1'b0;",
        "    decay = 16'sd230;",
        "    learning_rate = 16'sd26;",
        "    observed = 0;",
    ])
    for role_pos, role in enumerate(roles):
        ident = sv_ident(role["name"])
        tb.extend([
            f"    {ident}_activity = '0;",
            f"    {ident}_error = '0;",
        ])
    tb.extend([
        "",
        "    repeat (3) @(posedge clk);",
        "    rst_n = 1'b1;",
        "",
    ])
    for role_pos, role in enumerate(roles):
        role_index = int(role["index"])
        tb.extend([
            f"    load_role_weight(3'd{role_index}, 1'b0, 16'sd{256 + 32 * role_pos});",
            f"    load_role_weight(3'd{role_index}, 1'b1, 16'sd{384 + 32 * role_pos});",
        ])
    tb.extend([
        "",
        "    for (i = 0; i < 16; i = i + 1) begin",
        "      @(negedge clk);",
        "      live_write = 1'b1;",
    ])
    for role_pos, role in enumerate(roles):
        ident = sv_ident(role["name"])
        tb.extend([
            f"      {ident}_activity = 16'sd{256 + 64 * role_pos} + i[15:0];",
            f"      {ident}_error = 16'sd{16 + role_pos};",
        ])
    tb.extend([
        "      @(posedge clk);",
        "    end",
        "    @(negedge clk);",
        "    live_write = 1'b0;",
        "",
        "    @(negedge clk);",
        "    recall_start = 1'b1;",
        "    @(negedge clk);",
        "    recall_start = 1'b0;",
        "",
        "    while (observed < 1) begin",
        "      @(posedge clk);",
        "      if (recall_valid) begin",
        "        observed = observed + 1;",
        "      end",
        "    end",
        "    #1;",
        "    if (^recall_done === 1'bx) $fatal(1, \"recall_done unknown\");",
        "",
    ])
    for role in roles:
        ident = sv_ident(role["name"])
        tb.extend([
            f"    if (^{ident}_recall_activity === 1'bx) $fatal(1, \"{ident} recalled activity unknown\");",
            f"    if (^{ident}_sum === 1'bx) $fatal(1, \"{ident} sum unknown\");",
        ])
    tb.extend([
        "    update = 1'b1;",
        "    @(posedge clk);",
        "    @(negedge clk);",
        "    update = 1'b0;",
        "",
        f"    $display(\"generated local RTL engine stub PASS: roles={len(roles)}\");",
        "    $finish;",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
        "",
    ])
    tb_path.write_text("\n".join(tb), encoding="ascii")

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    return engine_path, tb_path, manifest_path


def run_generated_local_rtl_engine(manifest_path: Path | None, out_dir: Path | None) -> int:
    manifest = load_local_rtl_engine_manifest(manifest_path)
    build_root = out_dir or Path("runs/local_rtl_engine_stub")
    build_root = build_root if build_root.is_absolute() else ROOT / build_root
    engine_path, tb_path, written_manifest = write_generated_local_rtl_engine(build_root, manifest)
    build_dir = build_root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        "rtl/local_replay_memory.sv",
        "rtl/local_replay_neuron.sv",
        "rtl/local_pc_synapse.sv",
        "rtl/local_pc_neuron.sv",
        "rtl/local_pc_network_slice.sv",
        str(engine_path.relative_to(ROOT)),
        str(tb_path.relative_to(ROOT)),
    ]
    tb_top = f"tb_{sv_ident(str(manifest.get('module', 'local_rtl_engine_stub')))}"
    output = build_dir / f"{tb_top}.vvp"
    compile_cmd = ["iverilog", "-g2012", "-Wall", "-o", str(output), *sources]
    print("+ " + " ".join(compile_cmd), flush=True)
    subprocess.run(compile_cmd, cwd=ROOT, check=True)
    run_cmd = ["vvp", str(output)]
    print("+ " + " ".join(run_cmd), flush=True)
    subprocess.run(run_cmd, cwd=ROOT, check=True)
    lint_cmd = ["verilator", "--lint-only", "--timing", "--Wall", "--top-module", tb_top, *sources]
    print("+ " + " ".join(lint_cmd), flush=True)
    subprocess.run(lint_cmd, cwd=ROOT, check=True)
    print(json.dumps({"generated_local_rtl_engine_stub": "PASS", "manifest": str(written_manifest.relative_to(ROOT))}, indent=2))
    return 0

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
    timing_mode = "--no-timing" if effective_env.get("VERILATOR_NO_TIMING") == "1" else "--timing"
    flags = [
        "-sv", "--binary", timing_mode, "-Wno-fatal",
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
    replay_wire_lines: list[str] = []
    replay_inst_lines: list[str] = []
    replay_output_lines: list[str] = []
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
                    replay_idx = n * layers * max_width + l * max_width + i
                    replay_valid_name = sv_ident(f"replay_valid_n{n}_l{l}_i{i}")
                    replay_data_name = sv_ident(f"replay_data_n{n}_l{l}_i{i}")
                    replay_write_slot_name = sv_ident(f"replay_write_slot_n{n}_l{l}_i{i}")
                    replay_count_name = sv_ident(f"replay_count_n{n}_l{l}_i{i}")
                    replay_wire_lines.extend(
                        [
                            f"  logic {replay_valid_name};",
                            f"  logic [27:0] {replay_data_name};",
                            f"  logic [3:0] {replay_write_slot_name};",
                            f"  logic [4:0] {replay_count_name};",
                        ]
                    )
                    replay_inst_lines.extend(
                        [
                            "  local_replay_owner #(.DATA_WIDTH(28), .ADDR_WIDTH(4)) "
                            f"u_replay_n{n}_l{l}_i{i} (",
                            "    .clk(clk),",
                            "    .rst_n(replay_rst_n),",
                            "    .live_write_i(replay_live_write_i),",
                            f"    .live_data_i({{{x_name}, {eps_state_name}}}),",
                            "    .recall_valid_i(replay_controller_valid),",
                            "    .recall_slot_i(replay_slot),",
                            f"    .recall_valid_o({replay_valid_name}),",
                            f"    .recall_data_o({replay_data_name}),",
                            f"    .write_slot_o({replay_write_slot_name}),",
                            f"    .stored_count_o({replay_count_name})",
                            "  );",
                            "",
                        ]
                    )
                    replay_output_lines.extend(
                        [
                            f"  assign replay_valid_vec[{replay_idx}] = {replay_valid_name};",
                            f"  assign replay_x_flat_q_o[{dst} +: 14] = {replay_data_name}[27:14];",
                            f"  assign replay_eps_flat_q_o[{dst} +: 14] = {replay_data_name}[13:0];",
                        ]
                    )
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
                    replay_output_lines.extend(
                        [
                            f"  assign replay_valid_vec[{n * layers * max_width + l * max_width + i}] = 1'b1;",
                            f"  assign replay_x_flat_q_o[{dst} +: 14] = Q_ZERO;",
                            f"  assign replay_eps_flat_q_o[{dst} +: 14] = Q_ZERO;",
                        ]
                    )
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
        "    input  logic replay_live_write_i,",
        "    input  logic replay_recall_start_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic replay_recall_valid_o,",
        "    output logic replay_recall_done_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] replay_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] replay_eps_flat_q_o,",
        "    output logic [31:0] replay_local_memories_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  typedef enum logic [1:0] {S_IDLE, S_BUSY} st_e;",
        "  st_e st;",
        f"  logic [{latency_w - 1}:0] wait_count;",
        "  logic update_cores;",
        "  logic replay_rst_n;",
        "  logic replay_controller_busy;",
        "  logic replay_controller_valid;",
        "  logic [3:0] replay_slot;",
        "  logic [4:0] replay_batch_index;",
        f"  logic [{networks * layers * max_width - 1}:0] replay_valid_vec;",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
        *param_lines,
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        f"  assign replay_local_memories_o = 32'd{total_neurons};",
        "  assign replay_rst_n = rst_n && !state_reset_i;",
        "  assign replay_recall_valid_o = &replay_valid_vec;",
        "  assign update_cores = (st == S_IDLE) && tick_i;",
        "  local_replay_batch_controller #(.ADDR_WIDTH(4), .BATCH_SIZE(16)) u_replay_controller (",
        "    .clk(clk),",
        "    .rst_n(replay_rst_n),",
        "    .start_i(replay_recall_start_i),",
        "    .busy_o(replay_controller_busy),",
        "    .valid_o(replay_controller_valid),",
        "    .done_o(replay_recall_done_o),",
        "    .slot_o(replay_slot),",
        "    .batch_index_o(replay_batch_index)",
        "  );",
        "  always_comb begin",
        *mu_init_lines,
        "",
        *pred_lines,
        "",
        *back_lines,
        "  end",
        "",
        *wire_lines,
        *replay_wire_lines,
        "",
        *debug_lines,
        "",
        *inst_lines,
        *replay_inst_lines,
        *output_lines,
        *replay_output_lines,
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

def write_local_core_replay_tb(
    path: Path,
    *,
    module: str,
    tb_module: str,
    manifest: dict[str, object],
    ticks: int,
) -> None:
    q_from_float = tb_q_from_float

    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    final_bits = networks * max_width * 14
    all_bits = networks * layers * max_width * 14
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
        "  logic replay_live_write_i = 1'b0;",
        "  logic replay_recall_start_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic tick_o;",
        "  logic replay_recall_valid_o;",
        "  logic replay_recall_done_o;",
        f"  logic signed [{final_bits - 1}:0] final_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] all_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] replay_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] replay_eps_flat_q_o;",
        "  logic [31:0] replay_local_memories_o;",
        "  logic [31:0] active_edges_per_network_o;",
        "  logic [31:0] logical_neurons_total_o;",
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
        "    .load_x_i(load_x_i),",
        "    .load_network_i(load_network_i),",
        "    .load_layer_i(load_layer_i),",
        "    .load_index_i(load_index_i),",
        "    .load_value_q_i(load_value_q_i),",
        "    .replay_live_write_i(replay_live_write_i),",
        "    .replay_recall_start_i(replay_recall_start_i),",
        "    .tick_o(tick_o),",
        "    .final_x_flat_q_o(final_x_flat_q_o),",
        "    .all_x_flat_q_o(all_x_flat_q_o),",
        "    .replay_recall_valid_o(replay_recall_valid_o),",
        "    .replay_recall_done_o(replay_recall_done_o),",
        "    .replay_x_flat_q_o(replay_x_flat_q_o),",
        "    .replay_eps_flat_q_o(replay_eps_flat_q_o),",
        "    .replay_local_memories_o(replay_local_memories_o),",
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
        "  task automatic do_tick(input int tick_no);",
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
        "      $fatal(1, \"timeout waiting for tick_o on tick %0d\", tick_no);",
        "    end",
        "  endtask",
        "",
        "  task automatic write_all_replay_slots;",
        "    begin",
        "      repeat (16) begin",
        "        @(negedge clk);",
        "        replay_live_write_i = 1'b1;",
        "        @(posedge clk);",
        "      end",
        "      @(negedge clk);",
        "      replay_live_write_i = 1'b0;",
        "    end",
        "  endtask",
        "",
        "  task automatic recall_once;",
        "    begin",
        "      @(negedge clk);",
        "      replay_recall_start_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      replay_recall_start_i = 1'b0;",
        "      for (int wait_cycle = 0; wait_cycle < 1000; wait_cycle++) begin",
        "        @(posedge clk);",
        "        if (replay_recall_valid_o) begin",
        "          #1;",
        "          return;",
        "        end",
        "      end",
        "      $fatal(1, \"timeout waiting for replay recall\");",
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    repeat (2) @(posedge clk);",
        "    rst_n = 1'b1;",
        "    repeat (1) @(posedge clk);",
        f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"neuron count mismatch\");",
        f"    if (replay_local_memories_o !== 32'd{total_neurons}) $fatal(1, \"local replay memory count mismatch\");",
    ]
    for idx, value in enumerate(default_init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    for tick_idx in range(max(ticks, 1)):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            "    write_all_replay_slots();",
            "    recall_once();",
            "    if (replay_x_flat_q_o !== all_x_flat_q_o) $fatal(1, \"recalled local x fields mismatch\");",
        ]
    )
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(max_width):
                dst = (n * layers * max_width + l * max_width + i) * 14
                if i < width:
                    lines.append(
                        f"    if (replay_eps_flat_q_o[{dst} +: 14] !== dut.eps_q[{n}][{l}][{i}]) "
                        f"$fatal(1, \"recalled local eps mismatch n{n} l{l} i{i}\");"
                    )
                else:
                    lines.append(
                        f"    if (replay_eps_flat_q_o[{dst} +: 14] !== 14'sd0) "
                        f"$fatal(1, \"inactive replay eps nonzero n{n} l{l} i{i}\");"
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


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


def run_local_inference_bridge(output: Path) -> int:
    output = output if output.is_absolute() else ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    bridge_dir = output.parent
    python = shutil.which("python3") or "python3"
    script = ROOT / "scripts" / "inference_engine.py"

    commands = [
        [python, str(script), "audit-distributed-field-memory", "--batch-size", "16", "--audit-memory-size", "64", "--audit-observation-dim", "17", "--audit-action-dim", "6", "--audit-phase", "5", "--local-recall-stride", "3", "--output", str(bridge_dir / "distributed_field_memory_recall_audit")],
        [python, str(script), "policy-ablation", "--policy-objective", "variational", "--seed", "7", "--device", "cpu", "--timesteps", "32", "--batch-size", "16", "--learning-starts", "16", "--log-every", "0", "--eval-episodes", "1", "--audit-gradient-accumulator", str(bridge_dir / "batch16_gradient_accumulator_audit_smoke_audit.json"), "--output", str(bridge_dir / "batch16_gradient_accumulator_audit_smoke_run"), "--tolerance", "1e-5"],
        [python, str(script), "audit-local-adam", "--seed", "7", "--learning-rate", "0.0003", "--audit-adam-steps", "64", "--audit-adam-size", "257", "--output", str(bridge_dir / "local_adam_equivalence_audit"), "--tolerance", "1e-6"],
        [python, str(script), "audit-local-target-copy", "--seed", "7", "--target-rate", "0.005", "--output", str(bridge_dir / "local_target_copy_audit"), "--tolerance", "1e-12"],
        [python, str(script), "audit-local-temperature", "--seed", "7", "--batch-size", "16", "--audit-action-dim", "6", "--initial-entropy-coefficient", "1.0", "--learning-rate", "0.0003", "--audit-temperature-steps", "64", "--output", str(bridge_dir / "local_temperature_precision_audit"), "--tolerance", "1e-5"],
        [python, str(script), "audit-local-pc-gradient", "--seed", "7", "--batch-size", "16", "--audit-pc-input-dim", "17", "--audit-pc-output-dim", "32", "--output", str(bridge_dir / "local_pc_gradient_audit"), "--tolerance", "1e-7"],
        [python, str(script), "audit-local-pc-mlp-gradient", "--seed", "7", "--batch-size", "16", "--audit-pc-input-dim", "17", "--audit-pc-hidden-dim", "32", "--audit-pc-output-dim", "6", "--output", str(bridge_dir / "local_pc_mlp_gradient_audit"), "--tolerance", "1e-7"],
        [python, str(script), "audit-walker-anchor-role-inventory", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--output", str(bridge_dir / "walker_anchor_role_inventory")],
        [python, str(script), "audit-integrated-local-update-parity", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--policy-samples", "64", "--output", str(bridge_dir / "integrated_local_update_parity_audit"), "--tolerance", "1e-5"],
        [python, str(script), "audit-integrated-local-trajectory-parity", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--policy-samples", "64", "--audit-trajectory-steps", "8", "--output", str(bridge_dir / "integrated_local_trajectory_parity_audit"), "--tolerance", "1e-5"],
        [python, str(script), "audit-walker-critic-local-gradient", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--output", str(bridge_dir / "walker_critic_local_gradient_audit"), "--tolerance", "1e-6"],
        [python, str(script), "audit-walker-policy-local-gradient", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--policy-samples", "64", "--output", str(bridge_dir / "walker_policy_local_gradient_audit"), "--tolerance", "1e-5"],
    ]

    failures: list[dict[str, object]] = []
    for command in commands:
        completed = subprocess.run(command, cwd=ROOT)
        # The short policy-ablation smoke exits nonzero because it is not a gait
        # claim. The accumulator audit JSON is the relevant pass/fail artifact.
        is_batch_smoke = "--audit-gradient-accumulator" in command
        if completed.returncode != 0 and not is_batch_smoke:
            failures.append({"command": command, "returncode": completed.returncode})

    manifest_cmd = [python, str(script), "audit-local-integration-manifest", "--output", str(output)]
    manifest_completed = subprocess.run(manifest_cmd, cwd=ROOT)
    if manifest_completed.returncode != 0:
        failures.append({"command": manifest_cmd, "returncode": manifest_completed.returncode})
    if failures:
        print(json.dumps({"local_inference_bridge": str(output), "failures": failures}, indent=2))
        return 1
    print(json.dumps({"local_inference_bridge": str(output), "status": "PASS"}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the active software-to-local-hardware artifact, RTL, "
            "equivalence, and physical-design flow."
        )
    )
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument(
        "--run-local-rtl-stack",
        action="store_true",
        help="Run the checked-in local memory/synapse/neuron/network RTL stack.",
    )
    parser.add_argument(
        "--run-generated-local-rtl-engine",
        action="store_true",
        help="Generate and verify the five-role local RTL engine shell.",
    )
    parser.add_argument(
        "--run-local-inference-bridge",
        action="store_true",
        help="Run the localized learner-to-hardware bridge audits.",
    )
    parser.add_argument(
        "--local-inference-bridge-output",
        type=Path,
        default=Path("runs/millidge_m3/local_inference_bridge_manifest.json"),
    )
    parser.add_argument("--local-rtl-manifest", type=Path, default=None)
    parser.add_argument("--local-rtl-out-dir", type=Path, default=None)
    parser.add_argument("--audit-artifact-only", action="store_true")
    parser.add_argument("--artifact-audit-report", type=Path)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--emit-local-core-role-rtl", action="store_true")
    parser.add_argument("--module", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument("--physical-fixed-roles", default="auto")
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--skip-learn", action="store_true")
    parser.add_argument("--skip-verilator", action="store_true")
    parser.add_argument("--prepare-local-tile-gds", action="store_true")
    parser.add_argument("--run-local-tile-gds", action="store_true")
    parser.add_argument(
        "--local-tile-work-dir",
        type=Path,
        default=Path("runs/gds5_local_pc_neuron_tile_optimizer_target_precision_transition"),
    )
    parser.add_argument("--local-tile-run-tag", default="gds5_local_pc_neuron_tile_optimizer_target_precision_transition")
    parser.add_argument("--prepare-gds6-role-block", action="store_true")
    parser.add_argument("--run-gds6-role-block", action="store_true")
    parser.add_argument("--gds6-work-dir", type=Path, default=Path("runs/gds6_local_pc_role_block"))
    parser.add_argument("--gds6-run-tag", default="gds6_local_pc_role_block")
    parser.add_argument("--prepare-gds7-five-role", action="store_true")
    parser.add_argument("--run-gds7-five-role", action="store_true")
    parser.add_argument("--gds7-work-dir", type=Path, default=Path("runs/gds7_local_pc_five_role_skeleton"))
    parser.add_argument("--gds7-run-tag", default="gds7_local_pc_five_role_skeleton")
    parser.add_argument("--prepare-gds8-role-block-signoff", action="store_true")
    parser.add_argument("--run-gds8-role-block-signoff", action="store_true")
    parser.add_argument("--gds8-work-dir", type=Path, default=Path("runs/gds8_local_pc_role_block_signoff"))
    parser.add_argument("--gds8-run-tag", default="gds8_local_pc_role_block_signoff")
    parser.add_argument("--prepare-gds9-five-role-signoff", action="store_true")
    parser.add_argument("--run-gds9-five-role-signoff", action="store_true")
    parser.add_argument("--gds9-work-dir", type=Path, default=Path("runs/gds9_local_pc_five_role_signoff"))
    parser.add_argument("--gds9-run-tag", default="gds9_local_pc_five_role_signoff")
    parser.add_argument("--prepare-gds10-role-block-clean", action="store_true")
    parser.add_argument("--run-gds10-role-block-clean", action="store_true")
    parser.add_argument("--gds10-role-work-dir", type=Path, default=Path("runs/gds10_local_pc_role_block_clean"))
    parser.add_argument("--gds10-role-run-tag", default="gds10_local_pc_role_block_clean")
    parser.add_argument("--prepare-gds10-five-role-clean", action="store_true")
    parser.add_argument("--run-gds10-five-role-clean", action="store_true")
    parser.add_argument("--gds10-five-work-dir", type=Path, default=Path("runs/gds10_local_pc_five_role_clean"))
    parser.add_argument("--gds10-five-run-tag", default="gds10_local_pc_five_role_clean")
    parser.add_argument("--run-openlane", action="store_true")
    parser.add_argument("--prepare-openlane", action="store_true")
    parser.add_argument("--openlane-roles", default="all")
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    parser.add_argument("--openlane-timeout-min", type=int, default=30)
    parser.add_argument("--openlane-heuristic-diodes", action="store_true")
    parser.add_argument(
        "--openlane-diode-on-ports",
        choices=["none", "in", "out", "both"],
        default="none",
    )
    parser.add_argument("--openlane-grt-ant-iters", type=int, default=8)
    parser.add_argument("--openlane-grt-ant-margin", type=int, default=10)
    parser.add_argument("--openlane-core-util", type=int, default=6)
    parser.add_argument("--openlane-density", type=float, default=None)
    parser.add_argument("--prepare-role-parent", action="store_true")
    parser.add_argument("--run-role-parent", action="store_true")
    parser.add_argument("--role-local-parent", action="store_true")
    parser.add_argument("--orfs-direct-droute-parent", action="store_true")
    parser.add_argument("--role-macro-work-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.run_local_rtl_stack:
        return run_local_rtl_stack()
    if args.run_local_inference_bridge:
        return run_local_inference_bridge(args.local_inference_bridge_output)
    if args.run_generated_local_rtl_engine:
        return run_generated_local_rtl_engine(
            args.local_rtl_manifest, args.local_rtl_out_dir
        )
    if args.prepare_local_tile_gds:
        work_dir = args.local_tile_work_dir
        work_dir = work_dir if work_dir.is_absolute() else ROOT / work_dir
        manifest = prepare_local_tile_gds(work_dir)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.run_local_tile_gds:
        work_dir = args.local_tile_work_dir
        work_dir = work_dir if work_dir.is_absolute() else ROOT / work_dir
        manifest = run_local_tile_gds(
            work_dir,
            run_tag=args.local_tile_run_tag,
            cpus=args.openlane_cpus,
            memory=args.openlane_memory,
            timeout_min=args.openlane_timeout_min,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.prepare_gds6_role_block:
        work_dir = args.gds6_work_dir if args.gds6_work_dir.is_absolute() else ROOT / args.gds6_work_dir
        print(json.dumps(prepare_hierarchy_gds(work_dir, kind="gds6_role_block"), indent=2))
        return 0
    if args.run_gds6_role_block:
        work_dir = args.gds6_work_dir if args.gds6_work_dir.is_absolute() else ROOT / args.gds6_work_dir
        manifest = run_hierarchy_gds(work_dir, kind="gds6_role_block", run_tag=args.gds6_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.prepare_gds7_five_role:
        work_dir = args.gds7_work_dir if args.gds7_work_dir.is_absolute() else ROOT / args.gds7_work_dir
        print(json.dumps(prepare_hierarchy_gds(work_dir, kind="gds7_five_role_skeleton"), indent=2))
        return 0
    if args.run_gds7_five_role:
        work_dir = args.gds7_work_dir if args.gds7_work_dir.is_absolute() else ROOT / args.gds7_work_dir
        manifest = run_hierarchy_gds(work_dir, kind="gds7_five_role_skeleton", run_tag=args.gds7_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.prepare_gds8_role_block_signoff:
        work_dir = args.gds8_work_dir if args.gds8_work_dir.is_absolute() else ROOT / args.gds8_work_dir
        print(json.dumps(prepare_hierarchy_gds(work_dir, kind="gds8_role_block_signoff"), indent=2))
        return 0
    if args.run_gds8_role_block_signoff:
        work_dir = args.gds8_work_dir if args.gds8_work_dir.is_absolute() else ROOT / args.gds8_work_dir
        manifest = run_hierarchy_gds(work_dir, kind="gds8_role_block_signoff", run_tag=args.gds8_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.prepare_gds9_five_role_signoff:
        work_dir = args.gds9_work_dir if args.gds9_work_dir.is_absolute() else ROOT / args.gds9_work_dir
        print(json.dumps(prepare_hierarchy_gds(work_dir, kind="gds9_five_role_signoff"), indent=2))
        return 0
    if args.run_gds9_five_role_signoff:
        work_dir = args.gds9_work_dir if args.gds9_work_dir.is_absolute() else ROOT / args.gds9_work_dir
        manifest = run_hierarchy_gds(work_dir, kind="gds9_five_role_signoff", run_tag=args.gds9_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.prepare_gds10_role_block_clean:
        work_dir = args.gds10_role_work_dir if args.gds10_role_work_dir.is_absolute() else ROOT / args.gds10_role_work_dir
        print(json.dumps(prepare_hierarchy_gds(work_dir, kind="gds10_role_block_clean"), indent=2))
        return 0
    if args.run_gds10_role_block_clean:
        work_dir = args.gds10_role_work_dir if args.gds10_role_work_dir.is_absolute() else ROOT / args.gds10_role_work_dir
        manifest = run_hierarchy_gds(work_dir, kind="gds10_role_block_clean", run_tag=args.gds10_role_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.prepare_gds10_five_role_clean:
        work_dir = args.gds10_five_work_dir if args.gds10_five_work_dir.is_absolute() else ROOT / args.gds10_five_work_dir
        print(json.dumps(prepare_hierarchy_gds(work_dir, kind="gds10_five_role_clean"), indent=2))
        return 0
    if args.run_gds10_five_role_clean:
        work_dir = args.gds10_five_work_dir if args.gds10_five_work_dir.is_absolute() else ROOT / args.gds10_five_work_dir
        manifest = run_hierarchy_gds(work_dir, kind="gds10_five_role_clean", run_tag=args.gds10_five_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.audit_artifact_only:
        artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
        result = audit(artifact)
        rendered = json.dumps(result, indent=2) + "\n"
        if args.artifact_audit_report is not None:
            report = (
                args.artifact_audit_report
                if args.artifact_audit_report.is_absolute()
                else ROOT / args.artifact_audit_report
            )
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(rendered, encoding="ascii")
        print(rendered, end="")
        return 0 if result["golden_artifact_ready"] else 1
    if (
        args.prepare_openlane
        or args.run_openlane
        or args.prepare_role_parent
        or args.run_role_parent
    ):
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
                    run_verilator( rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(ROOT / "rtl" / "local_replay_memory.sv"), rel(local_core_module_role_sv), env=env)
            compare_tb = tb_dir / f"tb_{block_module}_vs_local_core_equiv.sv"
            compare_tb_module = f"tb_{block_module}_vs_local_core_equiv"
            write_role_compare_tb(compare_tb, ref_module=block_module, dut_module=local_core_module_role, tb_module=compare_tb_module, manifest=blocks[-1][2], ticks=args.ticks)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                run_verilator( rel(compare_tb), compare_tb_module, "-I" + rel(rtl_dir), rel(ROOT / "rtl" / "local_replay_memory.sv"), rel(rtl_dir / f"{block_module}.sv"), rel(local_core_module_role_sv), env=env)
            replay_tb = tb_dir / f"tb_{local_core_module_role}_local_replay.sv"
            replay_tb_module = f"tb_{local_core_module_role}_local_replay"
            write_local_core_replay_tb(replay_tb, module=local_core_module_role, tb_module=replay_tb_module, manifest=blocks[-1][2], ticks=args.ticks)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{replay_tb_module}_obj")
                run_verilator(
                    rel(replay_tb),
                    replay_tb_module,
                    "-I" + rel(rtl_dir),
                    rel(ROOT / "rtl" / "local_replay_memory.sv"),
                    rel(local_core_module_role_sv),
                    env=env,
                )
    ownership_manifest_path, ownership_audit_path, ownership_audit = write_engine_ownership_artifacts(out_dir, module, blocks)
    print(json.dumps({
        "ownership_manifest": rel(ownership_manifest_path),
        "ownership_audit": rel(ownership_audit_path),
        "ownership_passed": ownership_audit["passed"],
        "ownership_counts": ownership_audit["counts"],
    }, indent=2))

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
            run_verilator( rel(compare_tb), compare_tb_module, "-I" + rel(rtl_dir), rel(ROOT / "rtl" / "local_replay_memory.sv"), rel(engine_sv), rel(local_core_engine_sv), *[rel(path) for path in rtl_sources], *[rel(path) for path in local_core_sources], env=env)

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
            support_sv = [rtl_dir / f"{base_module}_pkg.sv", ROOT / "rtl" / "local_replay_memory.sv"]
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
