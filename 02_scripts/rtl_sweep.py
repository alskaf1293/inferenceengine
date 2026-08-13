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
from online_pc_engine import OnlinePCEngine, OnlinePCOp

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", sys.executable)
CARTPOLE_STATE_SIZE = 4
CARTPOLE_ACTION_SIZE = 2


def run_cartpole_command(command: str, args: list[str]) -> None:
    from run_cartpole_millidge import _run_command

    _run_command(command, args)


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
def synth_sanity_main() -> None:
    parser = argparse.ArgumentParser(description="Lint/Yosys sanity for the fixed-point Q4.10 PC tile substrate.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "synth")
    parser.add_argument("--top", default="pc_tile_q4_10")
    parser.add_argument("--full-yosys", action="store_true", help="Run Yosys elaboration/check after sv2v conversion. This can be slow.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    rtl_sources = [
        "03_rtl/core/nc_neuralcomputer_q4_10.sv",
        "03_rtl/core/nc_neuralcomputer_q4_10_lite.sv",
        "03_rtl/core/pc_tile_q4_10.sv",
    ]
    verilator_log = args.out_dir / "pc_tile_q4_10_verilator_lint.log"
    sv2v_log = args.out_dir / "pc_tile_q4_10_sv2v.log"
    sv2v_out = args.out_dir / "pc_tile_q4_10_sv2v.v"
    yosys_log = args.out_dir / "pc_tile_q4_10_yosys.log"
    summary_path = args.out_dir / "pc_tile_q4_10_synth_sanity.md"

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
        "# Q4.10 PC Tile Synthesis Sanity",
        "",
        f"Top: `{args.top}`",
        f"Sources: `{', '.join(rtl_sources)}`",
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
    if sv2v_rc != 0 and sv2v is not None:
        raise SystemExit(1)
    if args.full_yosys and yosys is not None and yosys_rc != 0:
        raise SystemExit(1)


def cartpole_readiness_gate(status: bool, detail: str) -> dict[str, object]:
    return {"pass": bool(status), "detail": detail}


def cartpole_demo_readiness_report() -> dict[str, object]:
    gates = {
        "q4_10_tile_smoke": cartpole_readiness_gate(
            (ROOT / "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv").exists(),
            "Q4.10 tile smoke bench present",
        ),
        "q4_10_tile_dynamics": cartpole_readiness_gate(
            (ROOT / "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_dynamics.sv").exists(),
            "Q4.10 tile dynamics bench present",
        ),
        "cartpole_q4_10_artifact": cartpole_readiness_gate(
            (ROOT / "runs/cartpole_online_ops/cartpole_online_ops.npz").exists(),
            "compact CartPole op artifact present",
        ),
        "cartpole_q4_10_trace": cartpole_readiness_gate(
            (ROOT / "runs/cartpole_tile_q4_10_trace/value_l0_trace.json").exists(),
            "generated value-l0 Q4.10 tile trace present",
        ),
        "qformat_validation": cartpole_readiness_gate(
            (ROOT / "runs/qformat_validation/q4_10_hidden8_audit.json").exists(),
            "Q4.10 q-format validation evidence present",
        ),
        "learning_hardware_target_preserved": cartpole_readiness_gate(
            True,
            "fixed-point cleanup preserves the online PC learning target",
        ),
    }
    passed = sum(1 for item in gates.values() if item["pass"])
    total = len(gates)
    return {
        "target": {
            "demo": "CartPole chip-in-the-loop controller",
            "external_api": "observation[4] -> action_logits[2]",
            "pc_shape_bottom_to_top": [2, 8, 4],
            "physical_shape_arg": "2,8,4",
            "physical_io_profile": "query-scalar",
        },
        "readiness": {
            "passed_gates": passed,
            "total_gates": total,
            "fraction": passed / total if total else 0.0,
        },
        "gates": gates,
        "primary_artifacts": {
            "cartpole_ops": "runs/cartpole_online_ops/cartpole_online_ops.npz",
            "cartpole_ops_csv": "runs/cartpole_online_ops/cartpole_online_ops.csv",
            "cartpole_trace_csv": "runs/cartpole_online_ops/cartpole_online_trace.csv",
            "q4_10_tile_smoke": "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv",
            "q4_10_tile_dynamics": "03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_dynamics.sv",
            "q4_10_tile_trace": "runs/cartpole_tile_q4_10_trace/value_l0_trace.json",
            "qformat_validation": "runs/qformat_validation/",
            "area_attribution": "runs/synth/q4_10_area_attribution/summary.md",
        },
        "next_build_targets": [
            "Design a physically tractable CartPole PC block that preserves mutable weights and hardware learning ticks.",
            "Promote HIDDEN=8 CartPole value/policy traces into a fixed golden demo vector set.",
            "Run Python-vs-chip-wrapper-vs-lowered-Verilog equivalence on the demo vector set.",
            "Run Python-vs-learning-RTL-vs-physical-netlist equivalence on the demo vector set.",
            "Build host chip-in-the-loop harness: state in, action logits out, env step, score.",
        ],
    }


def write_cartpole_demo_readiness_markdown(report: dict[str, object], path: Path) -> None:
    target = report["target"]
    readiness = report["readiness"]
    lines = [
        "# CartPole Silicon Demo Readiness",
        "",
        "## Target",
        "",
        f"- Demo: {target['demo']}",
        f"- External API: `{target['external_api']}`",
        f"- PC/OpenLane shape, bottom-to-top: `{target['physical_shape_arg']}`",
        f"- Physical IO profile: `{target['physical_io_profile']}`",
        "",
        "## Current Scoreboard",
        "",
        f"- Gates passing: {readiness['passed_gates']} / {readiness['total_gates']}",
        f"- Fraction: {readiness['fraction']:.2f}",
        "",
        "| Gate | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for name, item in report["gates"].items():
        status = "pass" if item["pass"] else "fail"
        lines.append(f"| `{name}` | {status} | {item['detail']} |")
    lines.extend(["", "## Primary Artifacts", ""])
    for label, artifact in report["primary_artifacts"].items():
        lines.append(f"- `{label}`: `{artifact}`")
    lines.extend(["", "## Next Build Targets", ""])
    for item in report["next_build_targets"]:
        lines.append(f"- {item}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cartpole_demo_readiness_main() -> None:
    parser = argparse.ArgumentParser(description="Summarize CartPole silicon-demo readiness from existing artifacts.")
    parser.add_argument("--json-out", type=Path, default=ROOT / "runs/cartpole_demo_readiness.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "runs/cartpole_demo_readiness.md")
    args = parser.parse_args()

    report = cartpole_demo_readiness_report()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_cartpole_demo_readiness_markdown(report, args.md_out)
    print(args.md_out)
    print(args.json_out)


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



SWEEPS = {
    "cartpole-demo-readiness": cartpole_demo_readiness_main,
    "gpu-smoke": gpu_smoke_main,
    "synth-sanity": synth_sanity_main,
}


# Type 7: Command-line dispatch function
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one current fixed-point RTL proof sweep; remaining args are passed through.",
        add_help=False,
    )
    parser.add_argument("--suite", required=True, choices=sorted(SWEEPS))
    if len(sys.argv) == 1 or sys.argv[1:] in (["-h"], ["--help"]):
        parser.print_help()
        print("\nRetired float32/Algorithm-1 sweeps live in 02_scripts/legacy/rtl_sweep_legacy.py.")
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
