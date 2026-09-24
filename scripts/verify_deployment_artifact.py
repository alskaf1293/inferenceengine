#!/usr/bin/env python3
"""Audit whether an artifact fully specifies a hardware deployment experiment.

This is intentionally independent of the RTL generator. Passing the generator
only proves that arrays can be translated. This audit additionally checks that
the artifact records enough semantics to reproduce closed-loop behavior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = audit(args.artifact)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="ascii")
    print(rendered, end="")
    return 0 if result["golden_artifact_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
