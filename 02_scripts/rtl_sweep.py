#!/usr/bin/env python3
"""Current RTL proof runner for the Algorithm-1 active-inference path.

Older substrate/research sweeps were split to 02_scripts/legacy/rtl_sweep_legacy.py so
this file stays focused on the current CartPole Algorithm-1 RTL evidence stack.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_python_rtl"))
from run_cartpole_millidge import (
    ACTION_SIZE as CARTPOLE_ACTION_SIZE,
    STATE_SIZE as CARTPOLE_STATE_SIZE,
    _run_command as run_cartpole_command,
)
from online_pc_engine import OnlinePCEngine, OnlinePCOp

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", sys.executable)


# Type 1: General helper function
def rel(path: Path) -> str:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return str(path.relative_to(ROOT))


# Type 1: General helper function
def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    if env is None:
        env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    result = subprocess.run(cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, end='')
        raise subprocess.CalledProcessError(result.returncode, cmd, output=result.stdout)
    return result


def load_legacy_rtl_sweep():
    path = ROOT / "02_scripts" / "legacy" / "rtl_sweep_legacy.py"
    spec = importlib.util.spec_from_file_location("rtl_sweep_legacy", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# Type 1: General helper function
def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved summary: {rel(path)}')


def write_two_lane_value_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["op_index", "out_0", "out_1"])
        writer.writeheader()
        for row in rows:
            if str(row.get("kernel")) != "value":
                continue
            writer.writerow({
                "op_index": int(row["op_index"]),
                "out_0": float(row["out_0"]),
                "out_1": float(row["out_1"]),
            })


# Type 3: Theta / weight-format helper function
def kernel_bridge_f32_hex(value: float) -> str:
    bits = struct.unpack(">I", struct.pack(">f", np.float32(value)))[0]
    return f"32'h{bits:08X}"


# Type 3: Theta / weight-format helper function
def kernel_bridge_emit_theta_table(name: str, weights: np.ndarray) -> str:
    weights = np.asarray(weights, dtype=np.float32)
    rows = []
    for i, row in enumerate(weights):
        vals = ", ".join(kernel_bridge_f32_hex(v) for v in row)
        rows.append(f"    {i}: '{{ {vals} }}")
    body = ",\n".join(rows)
    return (
        f"  localparam logic [31:0] {name} [0:{weights.shape[0] - 1}][0:{weights.shape[1] - 1}] = '{{\n"
        f"{body}\n"
        f"  }};\n"
    )


# Type 3: Theta / weight-format helper function
def kernel_bridge_emit_theta_table_positional(name: str, weights: np.ndarray) -> str:
    weights = np.asarray(weights, dtype=np.float32)
    rows = []
    for row in weights:
        vals = ", ".join(kernel_bridge_f32_hex(v) for v in row)
        rows.append(f"    '{{ {vals} }}")
    body = ",\n".join(rows)
    return (
        f"  localparam logic [31:0] {name} [0:{weights.shape[0] - 1}][0:{weights.shape[1] - 1}] = '{{\n"
        f"{body}\n"
        f"  }};\n"
    )


# Type 2: Artifact / Python-truth function
# used in almost every AIF suite
def cartpole_online_load_artifact(path: Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    arrays = {name: np.asarray(data[name], dtype=np.float32) for name in data.files if name != "meta_json"}
    return meta, arrays


# Type 2: Artifact / Python-truth function
def cartpole_online_full_aif_algorithm1_cmd(
    *,
    episodes: int,
    steps: int,
    seed: int,
    hidden: int,
    ambiguity_scale: float,
    out_dir: Path,
    artifact: Path,
) -> list[str]:
    return [
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--hidden", str(hidden),
        "--device", "cpu",
        "--value-backend", "pc",
        "--policy-backend", "pc",
        "--transition-backend", "pc",
        "--observation-backend", "pc",
        "--pc-value-substrate", "online",
        "--pc-policy-substrate", "online",
        "--pc-transition-substrate", "online",
        "--pc-observation-substrate", "online",
        "--pc-optimizer", "online",
        "--pc-query", "2",
        "--pc-infer", "2",
        "--pc-learn", "1",
        "--no-adaptive-inference",
        "--continuous-pc-state",
        "--max-steps-per-episode", str(steps),
        "--infotime", "1",
        "--aif-target-mode", "algorithm1",
        "--aif-ambiguity-scale", str(ambiguity_scale),
        "--out-csv", str(out_dir / "full_aif_trace.csv"),
        "--export-op-artifact", str(artifact),
        "--export-op-csv", str(out_dir / "full_aif_ops.csv"),
    ]


# Type 5: Python oracle helper function
def cartpole_online_kernel_shape(prefix: str, hidden: int) -> tuple[int, int, int, bool]:
    if prefix == "transition":
        return (CARTPOLE_STATE_SIZE, hidden, CARTPOLE_STATE_SIZE + CARTPOLE_ACTION_SIZE, True)
    if prefix in {"encoder", "decoder"}:
        return (CARTPOLE_STATE_SIZE, hidden, CARTPOLE_STATE_SIZE, True)
    if prefix in {"value", "policy"}:
        return (CARTPOLE_ACTION_SIZE, hidden, CARTPOLE_STATE_SIZE, False)
    raise ValueError(f"unknown kernel: {prefix}")


# Type 5: Python oracle helper function
def cartpole_online_make_engine(meta: dict[str, object], arrays: dict[str, np.ndarray], prefix: str) -> OnlinePCEngine:
    k0, k1, k2, transition_acts = cartpole_online_kernel_shape(prefix, int(meta["hidden"]))
    act_lut = ["linear", "relu", "linear"] if transition_acts else ["relu", "linear", "linear"]
    engine = OnlinePCEngine(
        k_lut=[k0, k1, k2],
        act_lut=act_lut,
        alpha=0.0,
        gamma=0.1,
        seed=0,
        rtl_init=True,
        gen_k_lut=[8, 64, 64],
        top_rtl_width=True,
    )
    engine.net.layers[0].W = np.asarray(arrays[f"{prefix}_W0"], dtype=np.float64).copy()
    engine.net.layers[0].bias = np.asarray(arrays[f"{prefix}_b0"], dtype=np.float64).copy()
    engine.net.layers[1].W = np.asarray(arrays[f"{prefix}_W1"], dtype=np.float64).copy()
    engine.net.layers[1].bias = np.asarray(arrays[f"{prefix}_b1"], dtype=np.float64).copy()
    return engine


# Type 5: Python oracle helper function
def cartpole_online_probe_name(op: dict[str, object]) -> str:
    return f"audit_probe_after__{op['name']}__{int(op['op_index'])}"


# Type 5: Python oracle / learning-audit function
def cartpole_online_generate_learning_audit(
    meta: dict[str, object],
    arrays: dict[str, np.ndarray],
    ops_path: Path,
    expected_path: Path,
    audit_path: Path,
) -> int:
    kernels = ["encoder", "decoder", "value", "policy", "transition"]
    engines = {kernel: cartpole_online_make_engine(meta, arrays, kernel) for kernel in kernels}
    value_scale = float(meta.get("value_scale", 1.0))
    audit_rows: list[dict[str, object]] = []
    expected_rows: list[dict[str, object]] = []
    out_ops: list[dict[str, object]] = []
    last_query_before_learn: dict[str, np.ndarray] = {}
    audit_index = 100000

    for op in meta["ops"]:
        op_for_rtl = dict(op)
        op_for_rtl["op_index"] = len(out_ops)
        out_ops.append(op_for_rtl)

        kernel = str(op["kernel"])
        engine = engines[kernel]
        bottom = op["bottom"]
        engine.run_op(OnlinePCOp(
            name=str(op["name"]),
            ticks=int(op["ticks"]),
            alpha=float(op["alpha"]),
            gamma=float(op["gamma"]),
            top=np.asarray(op["top"], dtype=np.float64),
            bottom=None if bottom is None else np.asarray(bottom, dtype=np.float64),
            clamp_top=bool(op["clamp_top"]),
            clamp_bottom=bool(op["clamp_bottom"]),
            reset_state=bool(op["reset_state"]),
        ))
        got = np.asarray(engine.read_bottom(), dtype=np.float64)
        expected_rows.append({
            "op_index": op_for_rtl["op_index"],
            "source_op_index": int(op["op_index"]),
            "kernel": kernel,
            "name": str(op["name"]),
            "is_probe": 0,
            "out": got.copy(),
        })

        if float(op["alpha"]) == 0.0 and bool(op["clamp_top"]) and not bool(op["clamp_bottom"]):
            last_query_before_learn[kernel] = got.copy()

        if float(op["alpha"]) != 0.0 and bool(op["clamp_bottom"]):
            probe = {
                "op_index": len(out_ops),
                "kernel": kernel,
                "name": cartpole_online_probe_name(op),
                "ticks": int(op["ticks"]),
                "alpha": 0.0,
                "gamma": float(op["gamma"]) if float(op["gamma"]) != 0.0 else 0.1,
                "top": list(op["top"]),
                "bottom": None,
                "clamp_top": True,
                "clamp_bottom": False,
                "reset_state": True,
                "episode": int(op.get("episode", 0)),
                "step": int(op.get("step", 0)),
            }
            out_ops.append(probe)
            engine.run_op(OnlinePCOp(
                name=str(probe["name"]),
                ticks=int(probe["ticks"]),
                alpha=0.0,
                gamma=float(probe["gamma"]),
                top=np.asarray(probe["top"], dtype=np.float64),
                bottom=None,
                clamp_top=True,
                clamp_bottom=False,
                reset_state=True,
            ))
            probe_out = np.asarray(engine.read_bottom(), dtype=np.float64)
            before = last_query_before_learn.get(kernel)
            delta = float(np.max(np.abs(probe_out - before))) if before is not None else float("nan")
            expected_rows.append({
                "op_index": probe["op_index"],
                "source_op_index": int(op["op_index"]),
                "kernel": kernel,
                "name": str(probe["name"]),
                "is_probe": 1,
                "out": probe_out.copy(),
            })
            audit_rows.append({
                "audit_index": audit_index,
                "kernel": kernel,
                "learn_source_op_index": int(op["op_index"]),
                "learn_name": str(op["name"]),
                "probe_op_index": int(probe["op_index"]),
                "before_after_delta": delta,
                "probe_out": probe_out.copy(),
            })
            audit_index += 1
            last_query_before_learn[kernel] = probe_out.copy()

    ops_path.parent.mkdir(parents=True, exist_ok=True)
    with ops_path.open("w", encoding="utf-8") as f:
        for op in out_ops:
            kernel = str(op["kernel"])
            top = [float(v) for v in op["top"]]
            bottom_raw = op["bottom"]
            bottom = [] if bottom_raw is None else [float(v) for v in bottom_raw]
            if len(top) > 6:
                raise ValueError(f"audit op top vector too wide for {kernel}: {len(top)}")
            if len(bottom) > 4:
                raise ValueError(f"audit op bottom vector too wide for {kernel}: {len(bottom)}")
            values = [
                int(op["op_index"]),
                ONLINE_MIXED_KERNEL_IDS[kernel],
                int(op["ticks"]),
                float(op["alpha"]),
                float(op["gamma"]),
                int(bool(op["clamp_top"])),
                int(bool(op["clamp_bottom"])),
                int(bool(op["reset_state"])),
                *top,
                *([0.0] * (6 - len(top))),
                *bottom,
                *([0.0] * (4 - len(bottom))),
            ]
            f.write(" ".join(str(v) for v in values) + "\n")

    with expected_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["op_index", "source_op_index", "kernel", "name", "is_probe", "out_0", "out_1", "out_2", "out_3"])
        for row in expected_rows:
            out = np.asarray(row["out"], dtype=np.float64)
            padded = list(out) + [0.0] * (4 - len(out))
            writer.writerow([row["op_index"], row["source_op_index"], row["kernel"], row["name"], row["is_probe"], *padded[:4]])

    with audit_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "audit_index", "kernel", "learn_source_op_index", "learn_name",
            "probe_op_index", "before_after_delta", "probe_out_0", "probe_out_1", "probe_out_2", "probe_out_3",
        ])
        for row in audit_rows:
            out = np.asarray(row["probe_out"], dtype=np.float64)
            padded = list(out) + [0.0] * (4 - len(out))
            writer.writerow([
                row["audit_index"], row["kernel"], row["learn_source_op_index"], row["learn_name"],
                row["probe_op_index"], row["before_after_delta"], *padded[:4],
            ])
    return len(out_ops)


ONLINE_MIXED_KERNEL_IDS = {
    "encoder": 0,
    "decoder": 1,
    "value": 2,
    "policy": 3,
    "transition": 4,
}


# Type 5: Python oracle helper function
def cartpole_online_softmax(values: list[float] | np.ndarray) -> np.ndarray:
    z = np.asarray(values, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


# Type 4: RTL .dat writer function
def cartpole_online_write_mixed_ops(meta: dict[str, object], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for op in meta["ops"]:
            kernel = str(op["kernel"])
            top = [float(v) for v in op["top"]]
            bottom_raw = op["bottom"]
            bottom = [] if bottom_raw is None else [float(v) for v in bottom_raw]
            if len(top) > 6:
                raise ValueError(f"mixed op top vector too wide for {kernel}: {len(top)}")
            if len(bottom) > 4:
                raise ValueError(f"mixed op bottom vector too wide for {kernel}: {len(bottom)}")
            values = [
                int(op["op_index"]),
                ONLINE_MIXED_KERNEL_IDS[kernel],
                int(op["ticks"]),
                float(op["alpha"]),
                float(op["gamma"]),
                int(bool(op["clamp_top"])),
                int(bool(op["clamp_bottom"])),
                int(bool(op["reset_state"])),
                *top,
                *([0.0] * (6 - len(top))),
                *bottom,
                *([0.0] * (4 - len(bottom))),
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(meta["ops"])


# Type 4: RTL .dat writer function
def cartpole_online_write_aif_engine_scalar_ops(meta: dict[str, object], path: Path) -> int:
    terms_by_step = {
        (int(term["episode"]), int(term["step"])): term
        for term in meta.get("aif_terms", [])
    }
    ops_by_key = {
        (int(op["episode"]), int(op["step"]), str(op["name"])): op
        for op in meta["ops"]
    }
    discount = float(meta.get("discount", 0.99))
    epistemic_scale = float(meta.get("aif_epistemic_scale", 0.01))
    ambiguity_scale = float(meta.get("aif_ambiguity_scale", 0.0))
    capture_ids = {
        "cartpole_transition_query": 1,
        "cartpole_encoder_query_next": 2,
        "cartpole_decoder_query_next": 3,
        "cartpole_value_query_next": 4,
    }
    scalar_target_names = {
        "cartpole_value_infer",
        "cartpole_value_learn",
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for op in meta["ops"]:
            kernel = str(op["kernel"])
            name = str(op["name"])
            episode = int(op["episode"])
            step = int(op["step"])
            top = [float(v) for v in op["top"]]
            bottom_raw = op["bottom"]
            bottom = [] if bottom_raw is None else [float(v) for v in bottom_raw]
            if len(top) > 6:
                raise ValueError(f"mixed op top vector too wide for {kernel}: {len(top)}")
            if len(bottom) > 4:
                raise ValueError(f"mixed op bottom vector too wide for {kernel}: {len(bottom)}")

            term = terms_by_step.get((episode, step), {})
            encoder_next = ops_by_key.get((episode, step, "cartpole_encoder_query_next"))
            policy_next = ops_by_key.get((episode, step, "cartpole_policy_query_next"))
            if encoder_next is None or policy_next is None:
                raise ValueError(f"missing Algorithm-1 scalar source ops for episode={episode} step={step}")
            obs_next = [float(v) for v in encoder_next["top"]]
            next_probs = [float(v) for v in cartpole_online_softmax(policy_next["output"])]

            values = [
                int(op["op_index"]),
                ONLINE_MIXED_KERNEL_IDS[kernel],
                int(op["ticks"]),
                float(op["alpha"]),
                float(op["gamma"]),
                int(bool(op["clamp_top"])),
                int(bool(op["clamp_bottom"])),
                int(bool(op["reset_state"])),
                capture_ids.get(name, 0),
                int(name in scalar_target_names),
                float(term.get("reward_term", 0.0)),
                discount,
                epistemic_scale,
                ambiguity_scale,
                *top,
                *([0.0] * (6 - len(top))),
                *bottom,
                *([0.0] * (4 - len(bottom))),
                *obs_next,
                *next_probs,
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(meta["ops"])


# Type 4: RTL .dat writer function
def cartpole_online_write_aif_algorithm1_steps(meta: dict[str, object], path: Path) -> int:
    terms = list(meta.get("aif_terms", []))
    ops_by_key = {
        (int(op["episode"]), int(op["step"]), str(op["name"])): op
        for op in meta["ops"]
    }
    discount = float(meta.get("discount", 0.99))
    epistemic_scale = float(meta.get("aif_epistemic_scale", 0.01))
    ambiguity_scale = float(meta.get("aif_ambiguity_scale", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, term in enumerate(terms):
            episode = int(term["episode"])
            step = int(term["step"])
            encoder_current = ops_by_key[(episode, step, "cartpole_encoder_query_current")]
            encoder_next = ops_by_key[(episode, step, "cartpole_encoder_query_next")]
            transition_query = ops_by_key[(episode, step, "cartpole_transition_query")]
            policy_next = ops_by_key[(episode, step, "cartpole_policy_query_next")]
            policy_infer = ops_by_key[(episode, step, "cartpole_policy_infer")]
            learn_op = ops_by_key[(episode, step, "cartpole_encoder_learn")]
            query_ticks = int(encoder_current["ticks"])
            infer_ticks = int(ops_by_key[(episode, step, "cartpole_encoder_infer")]["ticks"])
            learn_ticks = int(learn_op["ticks"])
            alpha_learn = float(learn_op["alpha"])
            gamma_infer = float(encoder_current["gamma"])
            obs_current = [float(v) for v in encoder_current["top"]]
            obs_next = [float(v) for v in encoder_next["top"]]
            action_onehot = [float(v) for v in transition_query["top"][4:6]]
            policy_target = [float(v) for v in policy_infer["bottom"]]
            next_policy_probs = [float(v) for v in cartpole_online_softmax(policy_next["output"])]
            values = [
                idx,
                int(encoder_current["op_index"]),
                query_ticks,
                infer_ticks,
                learn_ticks,
                alpha_learn,
                gamma_infer,
                float(term["reward_term"]),
                discount,
                epistemic_scale,
                ambiguity_scale,
                *obs_current,
                *obs_next,
                *action_onehot,
                *policy_target,
                *next_policy_probs,
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(terms)


# Type 4: RTL .dat writer function
def cartpole_online_write_aif_environment_steps(meta: dict[str, object], path: Path) -> int:
    terms = list(meta.get("aif_terms", []))
    ops_by_key = {
        (int(op["episode"]), int(op["step"]), str(op["name"])): op
        for op in meta["ops"]
    }
    discount = float(meta.get("discount", 0.99))
    epistemic_scale = float(meta.get("aif_epistemic_scale", 0.01))
    ambiguity_scale = float(meta.get("aif_ambiguity_scale", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, term in enumerate(terms):
            episode = int(term["episode"])
            step = int(term["step"])
            encoder_current = ops_by_key[(episode, step, "cartpole_encoder_query_current")]
            encoder_next = ops_by_key[(episode, step, "cartpole_encoder_query_next")]
            policy_infer = ops_by_key[(episode, step, "cartpole_policy_infer")]
            learn_op = ops_by_key[(episode, step, "cartpole_encoder_learn")]
            query_ticks = int(encoder_current["ticks"])
            infer_ticks = int(ops_by_key[(episode, step, "cartpole_encoder_infer")]["ticks"])
            learn_ticks = int(learn_op["ticks"])
            alpha_learn = float(learn_op["alpha"])
            gamma_infer = float(encoder_current["gamma"])
            obs_current = [float(v) for v in encoder_current["top"]]
            obs_next = [float(v) for v in encoder_next["top"]]
            policy_target = [float(v) for v in policy_infer["bottom"]]
            done = int(bool(term.get("done", False)))
            action = int(term["action"])
            values = [
                idx,
                int(encoder_current["op_index"]),
                query_ticks,
                infer_ticks,
                learn_ticks,
                alpha_learn,
                gamma_infer,
                float(term["reward_term"]),
                discount,
                epistemic_scale,
                ambiguity_scale,
                done,
                action,
                *obs_current,
                *obs_next,
                *policy_target,
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(terms)


# Type 4: RTL .dat writer function
def cartpole_online_write_aif_scalar_terms(meta: dict[str, object], path: Path) -> int:
    terms = list(meta.get("aif_terms", []))
    ops_by_key = {
        (int(op["episode"]), int(op["step"]), str(op["name"])): op
        for op in meta["ops"]
    }
    discount = float(meta.get("discount", 0.99))
    epistemic_scale = float(meta.get("aif_epistemic_scale", 0.01))
    ambiguity_scale = float(meta.get("aif_ambiguity_scale", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, term in enumerate(terms):
            episode = int(term["episode"])
            step = int(term["step"])
            transition_query = ops_by_key[(episode, step, "cartpole_transition_query")]
            encoder_next = ops_by_key[(episode, step, "cartpole_encoder_query_next")]
            decoder_next = ops_by_key[(episode, step, "cartpole_decoder_query_next")]
            value_next = ops_by_key[(episode, step, "cartpole_value_query_next")]
            policy_next = ops_by_key[(episode, step, "cartpole_policy_query_next")]
            pred_next = [float(v) for v in transition_query["output"]]
            s_hat_next = [float(v) for v in encoder_next["output"]]
            decoded_obs = [float(v) for v in decoder_next["output"]]
            obs_next = [float(v) for v in encoder_next["top"]]
            next_probs = [float(v) for v in cartpole_online_softmax(policy_next["output"])]
            next_g = [float(v) for v in value_next["output"]]
            if abs(float(term.get("bootstrapped_efe", 0.0))) <= 1e-12:
                next_g = [0.0 for _ in next_g]
            values = [
                idx,
                float(term["reward_term"]),
                discount,
                epistemic_scale,
                ambiguity_scale,
                *pred_next,
                *s_hat_next,
                *decoded_obs,
                *obs_next,
                *next_probs,
                *next_g,
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(terms)


# Type 3: Theta / weight-package writer function
def cartpole_online_write_mixed_theta(arrays: dict[str, np.ndarray]) -> None:
    def pad_weight(weight: np.ndarray) -> np.ndarray:
        weight = np.asarray(weight, dtype=np.float32)
        if weight.shape[0] > 256 or weight.shape[1] > 256:
            raise ValueError(f"weight shape {weight.shape} does not fit 256x256 mixed theta table")
        padded = np.zeros((256, 256), dtype=np.float32)
        padded[: weight.shape[0], : weight.shape[1]] = weight
        return padded

    kernels = ["encoder", "decoder", "value", "policy", "transition"]
    out = [
        "// =====================================================================",
        "// theta_init_pkg.sv (auto-generated by current Algorithm-1 rtl_sweep.py)",
        "// Contains five local Algorithm-1 PC kernel weight tables.",
        "// =====================================================================\n",
        "package theta_init_pkg;\n",
    ]
    out.append(kernel_bridge_emit_theta_table("THETA_L0", np.zeros((8, 256), dtype=np.float32)))
    out.append("")
    out.append(kernel_bridge_emit_theta_table("THETA_L1", np.zeros((256, 256), dtype=np.float32)))
    out.append("")
    out.append(kernel_bridge_emit_theta_table("THETA_L2", np.zeros((256, 32), dtype=np.float32)))
    out.append("")
    for kernel in kernels:
        prefix = kernel.upper()
        out.append(kernel_bridge_emit_theta_table_positional(f"{prefix}_THETA_L0", pad_weight(arrays[f"{kernel}_W0"])))
        out.append("")
        out.append(kernel_bridge_emit_theta_table_positional(f"{prefix}_THETA_L1", pad_weight(arrays[f"{kernel}_W1"])))
        out.append("")
    out.append("endpackage : theta_init_pkg\n")
    (ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv").write_text("\n".join(out), encoding="utf-8")


# Type 6: RTL suite runner function
def aif_engine_top_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay full-AIF ops through synthesizable aif_engine_top.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-target-mode", choices=["legacy", "algorithm1"], default="algorithm1")
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--aif-target-mode",
            args.aif_target_mode,
            "--aif-ambiguity-scale",
            str(args.aif_ambiguity_scale),
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing aif_engine_top kernels: {', '.join(missing)}")

    replay_check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")
    if meta.get("aif_terms"):
        term_check = run_cmd([
            PY,
            "02_scripts/check_rtl_trace.py",
            "--kind",
            "cartpole-aif-terms",
            "--artifact",
            str(args.artifact),
            "--tol",
            "1e-09",
        ])
        print(term_check.stdout, end="")

    ops_path = args.out_dir / "aif_engine_ops.dat"
    rtl_csv = args.out_dir / "aif_engine_ops_rtl.csv"
    op_count = cartpole_online_write_mixed_ops(meta, ops_path)
    hidden = int(meta["hidden"])

    # save current theta_init_pkg.sv
    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        # Overwrite theta_init_pkg.sv with weights from the Python artifact.
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_engine_top_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")

        # Compile/run RTL with those weights.
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_engine_top_ops.sv",
            "tb_aif_engine_top_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={ops_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/check_rtl_trace.py",
            "--kind",
            "cartpole-online-mixed-top-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved aif_engine_top RTL trace: {rel(rtl_csv)}")
    finally:
        # restore the old theta_init_pkg.sv afterward
        theta_path.write_text(original_theta, encoding="utf-8")


# Type 6: RTL suite runner function
def aif_engine_top_scalar_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay full-AIF ops through aif_engine_top with RTL scalar EFE targets.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # if the user runs this suite with --generate, first run the Python
    # CartPole AIF code and export a fresh .npz artifact
    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--aif-target-mode",
            "algorithm1",
            "--aif-ambiguity-scale",
            str(args.aif_ambiguity_scale),
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing aif_engine_top kernels: {', '.join(missing)}")
    if not meta.get("aif_terms"):
        raise SystemExit("artifact has no aif_terms; generate with --aif-target-mode algorithm1")

    replay_check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")
    term_check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-aif-terms",
        "--artifact",
        str(args.artifact),
        "--tol",
        "1e-09",
    ])
    print(term_check.stdout, end="")

    ops_path = args.out_dir / "aif_engine_scalar_ops.dat"
    rtl_csv = args.out_dir / "aif_engine_scalar_ops_rtl.csv"
    op_count = cartpole_online_write_aif_engine_scalar_ops(meta, ops_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_engine_top_scalar_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_engine_top_scalar_ops.sv",
            "tb_aif_engine_top_scalar_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={ops_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/check_rtl_trace.py",
            "--kind",
            "cartpole-online-mixed-top-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved scalar-integrated aif_engine_top RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


# Type 6: RTL suite runner function
def aif_algorithm1_step_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay Algorithm-1 environment steps through an autonomous RTL step controller.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--aif-target-mode",
            "algorithm1",
            "--aif-ambiguity-scale",
            str(args.aif_ambiguity_scale),
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing aif_algorithm1_step kernels: {', '.join(missing)}")
    if not meta.get("aif_terms"):
        raise SystemExit("artifact has no aif_terms; generate with --aif-target-mode algorithm1")

    replay_check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")
    term_check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-aif-terms",
        "--artifact",
        str(args.artifact),
        "--tol",
        "1e-09",
    ])
    print(term_check.stdout, end="")

    steps_path = args.out_dir / "aif_algorithm1_steps.dat"
    rtl_csv = args.out_dir / "aif_algorithm1_step_rtl.csv"
    step_count = cartpole_online_write_aif_algorithm1_steps(meta, steps_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_algorithm1_step_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_algorithm1_step_ops.sv",
            "tb_aif_algorithm1_step_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GSTEPS={step_count}",
            "--",
            f"+DATA={steps_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/check_rtl_trace.py",
            "--kind",
            "cartpole-online-mixed-top-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved Algorithm-1 step-controller RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


# Type 6: RTL suite runner function
def aif_environment_loop_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay Algorithm-1 through the environment valid/ready RTL boundary.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--aif-target-mode",
            "algorithm1",
            "--aif-ambiguity-scale",
            str(args.aif_ambiguity_scale),
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing aif_environment_loop kernels: {', '.join(missing)}")
    if not meta.get("aif_terms"):
        raise SystemExit("artifact has no aif_terms; generate with --aif-target-mode algorithm1")

    replay_check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")
    term_check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-aif-terms",
        "--artifact",
        str(args.artifact),
        "--tol",
        "1e-09",
    ])
    print(term_check.stdout, end="")

    steps_path = args.out_dir / "aif_environment_steps.dat"
    rtl_csv = args.out_dir / "aif_environment_loop_rtl.csv"
    step_count = cartpole_online_write_aif_environment_steps(meta, steps_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_environment_loop_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_environment_loop_ops.sv",
            "tb_aif_environment_loop_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GSTEPS={step_count}",
            "--",
            f"+DATA={steps_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/check_rtl_trace.py",
            "--kind",
            "cartpole-online-env-loop-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved environment-loop RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


# Type 6: RTL suite runner function
def aif_learning_audit_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Audit RTL online learning for encoder/decoder/transition/policy/value PC kernels.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--min-delta", type=float, default=1e-07)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes", "1",
            "--hidden", str(args.hidden),
            "--device", "cpu",
            "--value-backend", "pc",
            "--policy-backend", "pc",
            "--transition-backend", "pc",
            "--observation-backend", "pc",
            "--pc-value-substrate", "online",
            "--pc-policy-substrate", "online",
            "--pc-transition-substrate", "online",
            "--pc-observation-substrate", "online",
            "--pc-optimizer", "online",
            "--pc-query", "2",
            "--pc-infer", "2",
            "--pc-learn", "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode", str(args.steps),
            "--infotime", "1",
            "--aif-target-mode", "algorithm1",
            "--aif-ambiguity-scale", str(args.aif_ambiguity_scale),
            "--out-csv", str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact", str(args.artifact),
            "--export-op-csv", str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing learning-audit kernels: {', '.join(missing)}")

    ops_path = args.out_dir / "aif_learning_audit_ops.dat"
    expected_path = args.out_dir / "aif_learning_audit_expected.csv"
    audit_path = args.out_dir / "aif_learning_audit.csv"
    rtl_csv = args.out_dir / "aif_learning_audit_rtl.csv"
    op_count = cartpole_online_generate_learning_audit(meta, arrays, ops_path, expected_path, audit_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")

    # run RTL, check it, then restore the original weight file
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_learning_audit_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_engine_top_ops.sv",
            "tb_aif_engine_top_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={ops_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/check_rtl_trace.py",
            "--kind",
            "cartpole-online-learning-audit-rtl",
            "--csv",
            str(rtl_csv),
            "--expected",
            str(expected_path),
            "--audit",
            str(audit_path),
            "--tol",
            str(args.tol),
            "--min-delta",
            str(args.min_delta),
        ])
        print(check.stdout, end="")
        print(f"Saved learning audit RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


# Type 6: RTL suite runner function
"""
for each seed, generate a Python CartPole Algorithm-1 run,
run RTL against it, check RTL matches Python, 
check RTL learning actually changes all five kernels,
then write a summary.
"""
def aif_long_replay_rtl_main() -> None:
    parser = argparse.ArgumentParser(
        description="Run longer seeded Algorithm-1 replays through env-loop RTL and five-kernel learning audit."
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_long_replay")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--tol", type=float, default=5e-03)
    parser.add_argument("--min-delta", type=float, default=1e-07)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    summary_rows: list[dict[str, object]] = []
    try:
        for seed in args.seeds:
            seed_dir = args.out_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            artifact = seed_dir / "full_aif_ops.npz"
            cmd = cartpole_online_full_aif_algorithm1_cmd(
                episodes=args.episodes,
                steps=args.steps,
                seed=seed,
                hidden=args.hidden,
                ambiguity_scale=args.aif_ambiguity_scale,
                out_dir=seed_dir,
                artifact=artifact,
            )
            print(
                f"Generating long Algorithm-1 op artifact: seed={seed} "
                f"episodes={args.episodes} steps={args.steps}",
                flush=True,
            )
            run_cartpole_command("full-aif", cmd)

            meta, arrays = cartpole_online_load_artifact(artifact)
            terms = list(meta.get("aif_terms", []))
            done_count = sum(1 for term in terms if bool(term.get("done", False)))
            if len(terms) != args.episodes * args.steps:
                raise SystemExit(
                    f"seed={seed} expected {args.episodes * args.steps} terms, got {len(terms)}"
                )
            if done_count < args.episodes:
                raise SystemExit(
                    f"seed={seed} expected at least {args.episodes} episode-boundary done terms, got {done_count}"
                )

            replay_check = run_cmd([
                PY,
                "02_scripts/check_rtl_trace.py",
                "--kind",
                "cartpole-online-ops",
                "--artifact",
                str(artifact),
                "--tol",
                "5e-09",
            ])
            print(replay_check.stdout, end="")
            term_check = run_cmd([
                PY,
                "02_scripts/check_rtl_trace.py",
                "--kind",
                "cartpole-aif-terms",
                "--artifact",
                str(artifact),
                "--tol",
                "1e-09",
            ])
            print(term_check.stdout, end="")
            machine_trace_json = seed_dir / "full_aif_machine_trace.json"
            machine_trace_csv = seed_dir / "full_aif_machine_trace.csv"
            machine_check = run_cmd([
                PY,
                "02_scripts/check_rtl_trace.py",
                "--kind",
                "cartpole-machine-trace",
                "--artifact",
                str(artifact),
                "--json",
                str(machine_trace_json),
            ])
            print(machine_check.stdout, end="")

            hidden = int(meta["hidden"])
            cartpole_online_write_mixed_theta(arrays)

            env_steps_path = seed_dir / "aif_environment_steps.dat"
            env_rtl_csv = seed_dir / "aif_environment_loop_rtl.csv"
            env_step_count = cartpole_online_write_aif_environment_steps(meta, env_steps_path)
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = f"obj_dir/aif_long_env_seed_{seed}"
            env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
            env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
            run_cmd([
                "./02_scripts/run_test.sh",
                "03_rtl/tb/aif/tb_aif_environment_loop_ops.sv",
                "tb_aif_environment_loop_ops",
                f"-GHIDDEN={hidden}",
                "-GMAX_K=8",
                f"-GSTEPS={env_step_count}",
                "--",
                f"+DATA={env_steps_path}",
                f"+CSV={env_rtl_csv}",
            ], env=env)
            env_check = run_cmd([
                PY,
                "02_scripts/check_rtl_trace.py",
                "--kind",
                "cartpole-online-env-loop-rtl",
                "--artifact",
                str(artifact),
                "--csv",
                str(env_rtl_csv),
                "--tol",
                str(args.tol),
            ])
            print(env_check.stdout, end="")

            audit_ops_path = seed_dir / "aif_learning_audit_ops.dat"
            audit_expected_path = seed_dir / "aif_learning_audit_expected.csv"
            audit_path = seed_dir / "aif_learning_audit.csv"
            audit_rtl_csv = seed_dir / "aif_learning_audit_rtl.csv"
            audit_op_count = cartpole_online_generate_learning_audit(
                meta,
                arrays,
                audit_ops_path,
                audit_expected_path,
                audit_path,
            )
            cartpole_online_write_mixed_theta(arrays)
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = f"obj_dir/aif_long_audit_seed_{seed}"
            env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
            env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
            run_cmd([
                "./02_scripts/run_test.sh",
                "03_rtl/tb/aif/tb_aif_engine_top_ops.sv",
                "tb_aif_engine_top_ops",
                f"-GHIDDEN={hidden}",
                "-GMAX_K=8",
                f"-GOPS={audit_op_count}",
                "--",
                f"+DATA={audit_ops_path}",
                f"+CSV={audit_rtl_csv}",
            ], env=env)
            audit_check = run_cmd([
                PY,
                "02_scripts/check_rtl_trace.py",
                "--kind",
                "cartpole-online-learning-audit-rtl",
                "--csv",
                str(audit_rtl_csv),
                "--expected",
                str(audit_expected_path),
                "--audit",
                str(audit_path),
                "--tol",
                str(args.tol),
                "--min-delta",
                str(args.min_delta),
            ])
            print(audit_check.stdout, end="")

            summary_rows.append({
                "seed": seed,
                "episodes": args.episodes,
                "steps_per_episode": args.steps,
                "aif_terms": len(terms),
                "done_terms": done_count,
                "env_steps": env_step_count,
                "audit_ops": audit_op_count,
                "artifact": rel(artifact),
                "machine_trace_json": rel(machine_trace_json),
                "machine_trace_csv": rel(machine_trace_csv),
                "env_rtl_csv": rel(env_rtl_csv),
                "audit_rtl_csv": rel(audit_rtl_csv),
            })
            print(
                f"PASS long replay seed={seed}: terms={len(terms)} "
                f"done_terms={done_count} env_steps={env_step_count} audit_ops={audit_op_count}"
            )
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")

    summary_path = args.out_dir / "summary.csv"
    write_summary(summary_path, summary_rows)
    print(f"PASS long Algorithm-1 replay sweep; saved summary: {rel(summary_path)}")


# Type 6: RTL suite runner function
def aif_scalar_terms_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay Algorithm-1 scalar terms through RTL.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-05)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes", "1",
            "--hidden", str(args.hidden),
            "--device", "cpu",
            "--value-backend", "pc",
            "--policy-backend", "pc",
            "--transition-backend", "pc",
            "--observation-backend", "pc",
            "--pc-value-substrate", "online",
            "--pc-policy-substrate", "online",
            "--pc-transition-substrate", "online",
            "--pc-observation-substrate", "online",
            "--pc-optimizer", "online",
            "--pc-query", "2",
            "--pc-infer", "2",
            "--pc-learn", "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode", str(args.steps),
            "--infotime", "1",
            "--aif-target-mode", "algorithm1",
            "--aif-ambiguity-scale", "0.01",
            "--out-csv", str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact", str(args.artifact),
            "--export-op-csv", str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, _ = cartpole_online_load_artifact(args.artifact)
    term_check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-aif-terms",
        "--artifact",
        str(args.artifact),
        "--tol",
        "1e-09",
    ])
    print(term_check.stdout, end="")

    data_path = args.out_dir / "aif_scalar_terms.dat"
    rtl_csv = args.out_dir / "aif_scalar_terms_rtl.csv"
    row_count = cartpole_online_write_aif_scalar_terms(meta, data_path)
    env = os.environ.copy()
    env["VERILATOR_MDIR"] = "obj_dir/aif_scalar_terms"
    env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
    env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
    run_cmd([
        "./02_scripts/run_test.sh",
        "03_rtl/tb/aif/tb_aif_scalar_terms.sv",
        "tb_aif_scalar_terms",
        f"-GROWS={row_count}",
        "--",
        f"+DATA={data_path}",
        f"+CSV={rtl_csv}",
    ], env=env)
    check = run_cmd([
        PY,
        "02_scripts/check_rtl_trace.py",
        "--kind",
        "cartpole-aif-scalar-rtl",
        "--artifact",
        str(args.artifact),
        "--csv",
        str(rtl_csv),
        "--tol",
        str(args.tol),
    ])
    print(check.stdout, end="")
    print(f"Saved AIF scalar RTL trace: {rel(rtl_csv)}")


# Type 6: RTL suite runner function
def mortality_reset_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Verify state reset preserves learned synapses while rst_n restores birth weights.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "mortality_clean_reset.csv"
    env = os.environ.copy()
    env["VERILATOR_MDIR"] = "obj_dir/mortality_clean_reset"
    env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
    env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
    run_cmd([
        "./02_scripts/run_test.sh",
        "03_rtl/tb/aif/tb_mortality_clean_reset.sv",
        "tb_mortality_clean_reset",
        "--",
        f"+CSV={csv_path}",
    ], env=env)
    print(f"PASS mortality-clean reset contract; saved trace: {rel(csv_path)}")


# Type 6: RTL suite runner function
def synth_sanity_main() -> None:
    parser = argparse.ArgumentParser(description="Lint/Yosys sanity for the small Algorithm-1 RTL substrate.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "synth")
    parser.add_argument("--top", default="aif_environment_loop_top")
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--full-yosys", action="store_true", help="Run Yosys elaboration/check after sv2v conversion. This can be slow.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    hardfloat_sources = [
        "HardFloat/source/HardFloat_primitives.v",
        "HardFloat/source/HardFloat_consts.vi",
        "HardFloat/source/HardFloat_localFuncs.vi",
        "HardFloat/source/HardFloat_rawFN.v",
        "HardFloat/source/addRecFN.v",
        "HardFloat/source/compareRecFN.v",
        "HardFloat/source/divSqrtRecFN_small.v",
        "HardFloat/source/fNToRecFN.v",
        "HardFloat/source/iNToRecFN.v",
        "HardFloat/source/isSigNaNRecFN.v",
        "HardFloat/source/mulAddRecFN.v",
        "HardFloat/source/mulRecFN.v",
        "HardFloat/source/recFNToFN.v",
        "HardFloat/source/recFNToIN.v",
        "HardFloat/source/recFNToRecFN.v",
        "HardFloat/source/8086-SSE/HardFloat_specialize.v",
    ]
    rtl_sources = [
        "03_rtl/hf_mac32.sv",
        "03_rtl/activation_relu32.sv",
        "03_rtl/nc_neuralcomputer.sv",
        "03_rtl/online_pc_engine_top.sv",
        "03_rtl/aif_scalar_terms.sv",
        "03_rtl/aif_engine_top.sv",
        "03_rtl/aif_environment_loop_top.sv",
    ]
    verilator_log = args.out_dir / "aif_environment_loop_verilator_lint.log"
    sv2v_log = args.out_dir / "aif_environment_loop_sv2v.log"
    sv2v_out = args.out_dir / "aif_environment_loop_sv2v.v"
    yosys_log = args.out_dir / "aif_environment_loop_yosys.log"
    summary_path = args.out_dir / "aif_environment_loop_synth_sanity.md"

    def run_capture(cmd: list[str], log_path: Path) -> int:
        result = subprocess.run(cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log_path.write_text(result.stdout, encoding="utf-8")
        return int(result.returncode)

    verilator = shutil.which("verilator")
    if verilator is None:
        verilator_status = "SKIP: verilator not found"
        verilator_rc = 127
        verilator_log.write_text("verilator not found in PATH\n", encoding="utf-8")
    else:
        verilator_cmd = [
            verilator,
            "-sv",
            "--lint-only",
            "-DSYNTH_SANITY_ZERO_THETA",
            "-Wno-fatal",
            "-Wno-TIMESCALEMOD", "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND", "-Wno-DECLFILENAME",
            "-Wno-GENUNNAMED", "-Wno-VARHIDDEN", "-Wno-PROCASSINIT", "-Wno-UNUSEDSIGNAL",
            "-Wno-UNOPTFLAT", "-Wno-UNSIGNED", "-Wno-UNDRIVEN", "-Wno-LATCH", "-Wno-WIDTHCONCAT",
            "-IHardFloat/source",
            "-IHardFloat/source/8086-SSE",
            f"-GHIDDEN={args.hidden}",
            f"-GMAX_K={args.max_k}",
            *hardfloat_sources,
            *rtl_sources,
            "--top-module",
            args.top,
        ]
        verilator_rc = run_capture(verilator_cmd, verilator_log)
        verilator_status = "PASS" if verilator_rc == 0 else f"FAIL rc={verilator_rc}"

    sv2v = shutil.which("sv2v")
    if sv2v is None:
        sv2v_status = "SKIP: sv2v not found in PATH"
        sv2v_rc = 127
        sv2v_log.write_text("sv2v not found in PATH\n", encoding="utf-8")
    else:
        sv2v_cmd = [
            sv2v,
            "-DSYNTH_SANITY_ZERO_THETA",
            "-IHardFloat/source",
            "-IHardFloat/source/8086-SSE",
            *hardfloat_sources,
            *rtl_sources,
            f"--top={args.top}",
            f"--write={sv2v_out}",
        ]
        sv2v_rc = run_capture(sv2v_cmd, sv2v_log)
        sv2v_status = "PASS" if sv2v_rc == 0 else f"FAIL rc={sv2v_rc}"

    yosys = shutil.which("yosys")
    if not args.full_yosys:
        yosys_status = "SKIP: pass --full-yosys for slow Yosys elaboration"
        yosys_rc = 0
        yosys_log.write_text("Skipped by default. Re-run with --full-yosys for Yosys elaboration/check.\n", encoding="utf-8")
    elif yosys is None:
        yosys_status = "SKIP: yosys not found in PATH"
        yosys_rc = 127
        yosys_log.write_text("yosys not found in PATH\n", encoding="utf-8")
    elif sv2v_rc != 0:
        yosys_status = "SKIP: sv2v conversion failed"
        yosys_rc = 1
        yosys_log.write_text("Skipped because sv2v conversion failed.\n", encoding="utf-8")
    else:
        yosys_cmd = [
            yosys,
            "-p",
            f"read_verilog {rel(sv2v_out)}; hierarchy -check -top {args.top}; proc; check; stat -top {args.top}",
        ]
        yosys_rc = run_capture(yosys_cmd, yosys_log)
        yosys_status = "PASS" if yosys_rc == 0 else f"FAIL rc={yosys_rc}"

    yosys_cell_lines: list[str] = []
    if yosys_log.exists():
        for line in yosys_log.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("Number of cells:") or stripped.startswith("Number of wires:") or stripped.startswith("Number of wire bits:"):
                yosys_cell_lines.append(stripped)

    summary = [
        "# AIF Environment Loop Synthesis Sanity",
        "",
        f"Top: `{args.top}`",
        f"Parameters: `HIDDEN={args.hidden}`, `MAX_K={args.max_k}`",
        "",
        f"Verilator lint: **{verilator_status}**",
        f"sv2v conversion: **{sv2v_status}**",
        f"Yosys check/stat: **{yosys_status}**",
        "",
        "Logs:",
        f"- `{rel(verilator_log)}`",
        f"- `{rel(sv2v_log)}`",
        f"- `{rel(sv2v_out)}`",
        f"- `{rel(yosys_log)}`",
    ]
    if yosys_cell_lines:
        summary.extend(["", "Yosys stat extract:", "```text", *yosys_cell_lines[-10:], "```"])
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Verilator lint: {verilator_status}")
    print(f"sv2v conversion: {sv2v_status}")
    print(f"Yosys check/stat: {yosys_status}")
    print(f"Saved synthesis sanity summary: {rel(summary_path)}")

    if verilator_rc != 0:
        raise SystemExit(1)
    if sv2v_rc != 0:
        raise SystemExit(1)
    if args.full_yosys and yosys is not None and yosys_rc != 0:
        raise SystemExit(1)


def gpu_smoke_main() -> None:
    proc = subprocess.run(
        ["nvidia-smi"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("=== nvidia-smi ===")
    print((proc.stdout or "").strip() or f"nvidia-smi exited with code {proc.returncode}")
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    print("\n=== torch cuda ===")
    try:
        import torch
    except ImportError as exc:
        print(f"PyTorch import failed: {exc}")
        raise SystemExit(1)

    print(f"torch: {torch.__version__}")
    print(f"torch cuda build: {torch.version.cuda}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"device count: {torch.cuda.device_count()}")
    if not torch.cuda.is_available():
        raise SystemExit(1)

    for idx in range(torch.cuda.device_count()):
        print(f"device {idx}: {torch.cuda.get_device_name(idx)}")

    x = torch.randn(2048, 2048, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print(f"matmul smoke: shape={tuple(y.shape)} device={y.device}")


def cartpole_chip_value_trace_main() -> None:
    parser = argparse.ArgumentParser(description="Run the CartPole value op artifact through cartpole_pc_chip_top.")
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "cartpole_online_ops")
    parser.add_argument("--tol", type=float, default=5e-4)
    args = parser.parse_args()

    legacy = load_legacy_rtl_sweep()
    meta, arrays = legacy.cartpole_online_load_artifact(args.artifact)
    if not bool(meta.get("continuous_state")):
        raise SystemExit("artifact must use continuous PC state")
    hidden = int(meta["hidden"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    value_ops_path = args.out_dir / "value_ops.dat"
    chip_csv = args.out_dir / "value_ops_chip.csv"
    compare_json = args.out_dir / "value_ops_chip_compare.json"
    compare_md = args.out_dir / "value_ops_chip_compare.md"
    op_count = legacy.cartpole_online_write_value_ops(meta, value_ops_path)

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        legacy.cartpole_online_write_value_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/cartpole_pc_chip_value_ops"
        env.setdefault("VERILATOR_BUILD_JOBS", "4")
        env.setdefault("VERILATOR_VERILATE_JOBS", "4")
        print(run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/online/tb_cartpole_pc_chip_value_ops.sv",
            "tb_cartpole_pc_chip_value_ops",
            "03_rtl/cartpole_pc_chip_top.sv",
            f"-GHIDDEN={hidden}",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={value_ops_path}",
            f"+CSV={chip_csv}",
        ], env=env).stdout, end="")
        check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-online-value-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(chip_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(run_cmd([
            PY,
            "02_scripts/check_rtl_trace.py",
            "--kind",
            "cartpole-chip-trace",
            "--actual",
            str(chip_csv),
            "--expected",
            str(args.out_dir / "value_ops_rtl.csv"),
            "--json-out",
            str(compare_json),
            "--md-out",
            str(compare_md),
            "--tolerance",
            str(args.tol),
        ]).stdout, end="")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")

    print(f"Saved CartPole chip value trace: {rel(chip_csv)}")
    print(f"Saved CartPole chip compare: {rel(compare_md)}")


SWEEPS = {
    "aif-algorithm1-step": aif_algorithm1_step_rtl_main,
    "aif-engine-top": aif_engine_top_rtl_main,
    "aif-engine-top-scalar": aif_engine_top_scalar_rtl_main,
    "aif-environment-loop": aif_environment_loop_rtl_main,
    "aif-learning-audit": aif_learning_audit_rtl_main,
    "aif-long-replay": aif_long_replay_rtl_main,
    "aif-scalar-terms": aif_scalar_terms_rtl_main,
    "cartpole-chip-value-trace": cartpole_chip_value_trace_main,
    "gpu-smoke": gpu_smoke_main,
    "mortality-reset": mortality_reset_rtl_main,
    "synth-sanity": synth_sanity_main,
}


# Type 7: Command-line dispatch function
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one current Algorithm-1 RTL proof sweep; remaining args are passed through.",
        add_help=False,
    )
    parser.add_argument("--suite", required=True, choices=sorted(SWEEPS))
    if len(sys.argv) == 1 or sys.argv[1:] in (["-h"], ["--help"]):
        parser.print_help()
        print("\nLegacy sweeps live in 02_scripts/legacy/rtl_sweep_legacy.py.")
        return
    args, rest = parser.parse_known_args()
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0], *rest]
        SWEEPS[args.suite]()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
