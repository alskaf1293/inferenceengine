#!/usr/bin/env python3
"""Replay CartPole online-PC artifacts under explicit numeric quantization.

This is deliberately a software gate, not a replacement for the RTL. It replays
the existing CartPole online op artifact through the same OnlinePCEngine and
PCNetNLayer structure with explicit numeric quantization at PC tick boundaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01_python_rtl"))

from online_pc_engine import OnlinePCEngine, OnlinePCOp  # noqa: E402
from pc_network import Layer  # noqa: E402


Quantizer = Callable[[np.ndarray | float], np.ndarray]


def centered_window(length: int, center_num: int, center_den: int, count: int) -> range:
    """Return a contiguous clipped index window centered on a rational point."""
    if length <= 0 or count <= 0:
        return range(0, 0)
    if count >= length:
        return range(0, length)

    center = int(round(center_num / max(center_den, 1)))
    start = center - (count // 2)
    start = max(0, min(start, length - count))
    return range(start, start + count)


def q_float32(value: np.ndarray | float) -> np.ndarray:
    return np.asarray(value, dtype=np.float32).astype(np.float64)


def make_q_fixed(integer_bits: int, frac_bits: int) -> Quantizer:
    scale = float(1 << frac_bits)
    # Qm.n here means signed total range [-2^(m-1), 2^(m-1)-2^-n].
    qmin = -(1 << (integer_bits - 1))
    qmax = (1 << (integer_bits - 1)) - (1.0 / scale)

    def quantize(value: np.ndarray | float) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        clipped = np.clip(arr, qmin, qmax)
        return np.round(clipped * scale) / scale

    return quantize


def quantizer_by_name(name: str) -> Quantizer:
    normalized = name.lower().replace(".", "_").replace("-", "_")
    if normalized in {"fp32", "float32", "fp32_probe"}:
        return q_float32
    fixed_match = re.fullmatch(r"q0?([0-9]+)_([0-9]+)", normalized)
    if fixed_match:
        return make_q_fixed(int(fixed_match.group(1)), int(fixed_match.group(2)))
    raise ValueError(f"unknown numeric mode: {name}")


def as_float_list(values: object | None) -> list[float] | None:
    if values is None:
        return None
    return [float(v) for v in values]  # type: ignore[union-attr]


class QuantizedLayer(Layer):
    """Layer.tick with explicit quantization on stored state and datapath cuts."""

    def __init__(self, source: Layer, quantize: Quantizer, weight_mask: np.ndarray | None = None):
        self.quantize = quantize
        self.weight_mask = None if weight_mask is None else np.asarray(weight_mask, dtype=np.float64)
        if self.weight_mask is not None and self.weight_mask.shape != source.W.shape:
            raise ValueError(f"weight mask shape {self.weight_mask.shape} != layer W shape {source.W.shape}")
        super().__init__(
            k=source.k,
            n=source.n,
            m=source.m,
            winit_matrix=self._mask_w(quantize(source.W)),
            phi="linear",
            wclip=source.wclip,
            xclip=source.xclip,
            eps_clip=source.eps_clip,
            gamma=float(quantize(source.gamma)),
            alpha=float(quantize(source.alpha)),
            bias_lr_scale=float(quantize(source.bls)),
            x_init=float(quantize(source.x_init)),
            bias_init=quantize(source.bias),
        )
        self.phi_fn = source.phi_fn
        self.x_state = quantize(source.x_state)
        self.eps = quantize(source.eps)
        self.back_kn = self._mask_w(quantize(source.back_kn))

    def _mask_w(self, values: np.ndarray) -> np.ndarray:
        if self.weight_mask is None:
            return values
        return np.asarray(values, dtype=np.float64) * self.weight_mask

    def set_rates(self, alpha: float, gamma: float) -> None:
        self.alpha = float(self.quantize(alpha))
        self.gamma = float(self.quantize(gamma))

    def reset_state(self) -> None:
        self.x_state = self.quantize(np.full(self.k, self.x_init, dtype=np.float64))
        self.eps = self.quantize(np.zeros(self.k, dtype=np.float64))
        self.back_kn = self.quantize(np.zeros((self.k, self.n), dtype=np.float64))

    def tick(
        self,
        x_up: np.ndarray,
        back_from_down: np.ndarray,
        clamp_vec: np.ndarray,
        obs_vec: np.ndarray,
    ) -> None:
        q = self.quantize
        x_up = q(x_up)
        back_from_down = q(back_from_down)
        obs_vec = q(obs_vec)

        if self.n > 0:
            phi_xup, _ = self.phi_fn(x_up)
            phi_xup = q(phi_xup)
            mu = q(q(self.W @ phi_xup) + self.bias)
        else:
            phi_xup = q(np.zeros(0, dtype=np.float64))
            mu = q(self.bias)

        x_eff = q(np.where(clamp_vec, obs_vec, self.x_state))
        eps = q(x_eff - mu)
        if self.eps_clip is not None:
            eps = q(np.clip(eps, -self.eps_clip, self.eps_clip))

        _, phi_prime = self.phi_fn(x_eff)
        phi_prime = q(phi_prime)
        if self.m > 0:
            back_sum = q(back_from_down.sum(axis=1))
            back_eff = q(phi_prime * back_sum)
        else:
            back_eff = q(np.zeros(self.k, dtype=np.float64))

        if self.n > 0:
            self.back_kn = self._mask_w(q(self.W * eps[:, np.newaxis]))

        mi = q(self.alpha * eps)
        if self.n > 0:
            self.W = self._mask_w(q(np.clip(q(self.W + q(np.outer(mi, phi_xup))), -self.wclip, self.wclip)))
        self.bias = q(np.clip(q(self.bias + q(mi * self.bls)), -self.wclip, self.wclip))

        new_x = q(self.x_state + q(self.gamma * q(back_eff - eps)))
        if self.xclip is not None:
            new_x = q(np.clip(new_x, -self.xclip, self.xclip))
        self.x_state = q(np.where(clamp_vec, obs_vec, new_x))
        self.eps = eps


def load_artifact(path: Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    arrays = {name: np.asarray(data[name], dtype=np.float64) for name in data.files if name != "meta_json"}
    return meta, arrays


def kernel_shape(prefix: str, hidden: int) -> tuple[list[int], list[str]]:
    if prefix in {"transition", "encoder", "decoder"}:
        top_dim = 6 if prefix == "transition" else 4
        return [4, hidden, top_dim], ["linear", "relu", "linear"]
    if prefix in {"value", "policy"}:
        return [2, hidden, 4], ["relu", "linear", "linear"]
    raise ValueError(f"unknown kernel prefix: {prefix}")


def adjacent_weight_mask(lower_width: int, upper_width: int, lower_to_upper: int, upper_to_lower: int) -> np.ndarray:
    """Return a bidirectional local-neighborhood mask for W[lower, upper]."""
    mask = np.zeros((lower_width, upper_width), dtype=np.float64)
    for lower_idx in range(lower_width):
        center_num = lower_idx * max(upper_width - 1, 0)
        center_den = max(lower_width - 1, 1)
        for upper_idx in centered_window(upper_width, center_num, center_den, lower_to_upper):
            mask[lower_idx, upper_idx] = 1.0
    for upper_idx in range(upper_width):
        center_num = upper_idx * max(lower_width - 1, 0)
        center_den = max(upper_width - 1, 1)
        for lower_idx in centered_window(lower_width, center_num, center_den, upper_to_lower):
            mask[lower_idx, upper_idx] = 1.0
    return mask


def make_weight_masks(k_lut: list[int], lower_to_upper: int | None, upper_to_lower: int | None) -> list[np.ndarray | None]:
    if lower_to_upper is None and upper_to_lower is None:
        return [None for _ in range(len(k_lut))]
    if lower_to_upper is None or upper_to_lower is None:
        raise ValueError("sparse masks require both lower_to_upper and upper_to_lower degrees")
    masks: list[np.ndarray | None] = []
    for idx, lower_width in enumerate(k_lut):
        if idx == len(k_lut) - 1:
            masks.append(None)
        else:
            masks.append(adjacent_weight_mask(lower_width, k_lut[idx + 1], lower_to_upper, upper_to_lower))
    return masks


def artifact_weight_masks(arrays: dict[str, np.ndarray], prefix: str, k_lut: list[int]) -> list[np.ndarray | None]:
    masks: list[np.ndarray | None] = []
    for idx in range(len(k_lut)):
        if idx == len(k_lut) - 1:
            masks.append(None)
            continue
        name = f"{prefix}_mask{idx}"
        if name not in arrays:
            return [None for _ in range(len(k_lut))]
        masks.append(np.asarray(arrays[name], dtype=np.float64))
    return masks


def sparse_mask_summary(kernels: list[str], hidden: int, lower_to_upper: int | None, upper_to_lower: int | None) -> dict[str, object]:
    if lower_to_upper is None and upper_to_lower is None:
        return {"enabled": False, "lower_to_upper": None, "upper_to_lower": None, "kernels": {}}
    out: dict[str, object] = {
        "enabled": True,
        "lower_to_upper": lower_to_upper,
        "upper_to_lower": upper_to_lower,
        "kernels": {},
    }
    kernel_out: dict[str, object] = {}
    for kernel in kernels:
        k_lut, _ = kernel_shape(kernel, hidden)
        # k_lut = [3,4,2]
        """
            masks[0].shape == (2, 64)
            masks[1].shape == (64, 4)
            masks[2] == None
        """
        masks = make_weight_masks(k_lut, lower_to_upper, upper_to_lower)
        layer_rows = []
        for idx, mask in enumerate(masks[:-1]):
            """
            mask = np.array([
                [1, 0, 1],
                [0, 1, 0],
            ])
            mask.size == 6
            """
            assert mask is not None
            possible = int(mask.size)
            active = int(np.count_nonzero(mask))
            layer_rows.append(
                {
                    "layer": idx,
                    "shape": list(mask.shape),
                    "active_edges": active,
                    "possible_edges": possible,
                    "density": active / possible if possible else 0.0,
                }
            )
        kernel_out[kernel] = layer_rows
    out["kernels"] = kernel_out
    return out


def make_engine(
    meta: dict[str, object],
    arrays: dict[str, np.ndarray],
    prefix: str,
    quantize: Quantizer,
    *,
    sparse_lower_to_upper: int | None = None,
    sparse_upper_to_lower: int | None = None,
    use_artifact_masks: bool = False,
) -> OnlinePCEngine:
    hidden = int(meta["hidden"])
    k_lut, act_lut = kernel_shape(prefix, hidden)
    engine = OnlinePCEngine(
        k_lut=k_lut,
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
    if use_artifact_masks:
        masks = artifact_weight_masks(arrays, prefix, k_lut)
    else:
        masks = make_weight_masks(k_lut, sparse_lower_to_upper, sparse_upper_to_lower)
    engine.net.layers = [
        QuantizedLayer(layer, quantize, weight_mask=masks[idx])
        for idx, layer in enumerate(engine.net.layers)
    ]
    return engine


def available_kernels(meta: dict[str, object]) -> list[str]:
    kernels = ["value", "policy"]
    if bool(meta.get("has_transition", False)):
        kernels.append("transition")
    if bool(meta.get("has_encoder", False)):
        kernels.append("encoder")
    if bool(meta.get("has_decoder", False)):
        kernels.append("decoder")
    return kernels


@dataclass
class ReplayResult:
    rows: list[dict[str, object]]
    max_abs_vs_artifact: float
    max_abs_by_kernel: dict[str, float]
    final_weight_checksums: dict[str, float]

"""
engines = {
    "value": value_engine,
    "policy": policy_engine,
    "encoder": encoder_engine,
}
"""
def replay(
    meta: dict[str, object],
    arrays: dict[str, np.ndarray], # initial artifact weights and biases
    kernels: list[str],
    quantize: Quantizer,
    numeric_name: str,
    *,
    sparse_lower_to_upper: int | None = None,
    sparse_upper_to_lower: int | None = None,
    use_artifact_masks: bool = False,
) -> ReplayResult:
    engines = {
        kernel: make_engine(
            meta,
            arrays,
            kernel,
            quantize,
            sparse_lower_to_upper=sparse_lower_to_upper,
            sparse_upper_to_lower=sparse_upper_to_lower,
            use_artifact_masks=use_artifact_masks,
        )
        for kernel in kernels
    }
    value_scale = float(meta.get("value_scale", 1.0))
    rows: list[dict[str, object]] = []
    max_abs = 0.0
    max_abs_by_kernel = {kernel: 0.0 for kernel in kernels}

    for op in list(meta["ops"]):
        kernel = str(op["kernel"])
        if kernel not in engines:
            continue
        bottom = as_float_list(op["bottom"])
        engine = engines[kernel]
        engine.run_op(
            OnlinePCOp(
                name=str(op["name"]),
                ticks=int(op["ticks"]),
                alpha=float(op["alpha"]),
                gamma=float(op["gamma"]),
                top=as_float_list(op["top"]),
                bottom=bottom,
                clamp_top=bool(op["clamp_top"]),
                clamp_bottom=bool(op["clamp_bottom"]),
                reset_state=bool(op["reset_state"]),
            )
        )
        got = np.asarray(engine.read_bottom(), dtype=np.float64)
        if kernel == "value":
            got = got * value_scale
        want = np.asarray(op["output"], dtype=np.float64)
        diff = np.abs(got - want)
        err = float(np.max(diff)) if diff.size else 0.0
        max_abs = max(max_abs, err)
        max_abs_by_kernel[kernel] = max(max_abs_by_kernel[kernel], err)
        row = {
            "numeric": numeric_name,
            "op_index": int(op["op_index"]),
            "kernel": kernel,
            "name": str(op["name"]),
            "ticks": int(op["ticks"]),
            "max_abs_vs_artifact": err,
        }
        for idx, value in enumerate(got):
            row[f"out_{idx}"] = float(value)
        rows.append(row)

    final_weight_checksums = {}
    for kernel, engine in engines.items():
        checksum = 0.0
        for layer in engine.net.layers:
            checksum += float(np.sum(np.abs(layer.W)))
            checksum += float(np.sum(np.abs(layer.bias)))
        final_weight_checksums[kernel] = checksum

    return ReplayResult(
        rows=rows,
        max_abs_vs_artifact=max_abs,
        max_abs_by_kernel=max_abs_by_kernel,
        final_weight_checksums=final_weight_checksums,
    )

# main writing functions

def compare_rows(
    left: ReplayResult,
    right: ReplayResult,
    left_name: str,
    right_name: str,
) -> tuple[float, dict[str, float]]:
    max_abs = 0.0
    by_kernel: dict[str, float] = {}
    right_by_key = {
        (int(row["op_index"]), str(row["kernel"]), str(row["name"])): row
        for row in right.rows
    }
    for row in left.rows:
        key = (int(row["op_index"]), str(row["kernel"]), str(row["name"]))
        other = right_by_key[key]
        outs = [name for name in row if name.startswith("out_")]
        if not outs:
            continue
        got = np.asarray([float(row[name]) for name in outs], dtype=np.float64)
        want = np.asarray([float(other[name]) for name in outs], dtype=np.float64)
        err = float(np.max(np.abs(got - want)))
        max_abs = max(max_abs, err)
        kernel = str(row["kernel"])
        by_kernel[kernel] = max(by_kernel.get(kernel, 0.0), err)
    if left_name == right_name:
        raise ValueError("comparison labels must differ")
    return max_abs, by_kernel


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: dict[str, object]) -> None:
    numeric = str(summary["numeric"])
    lines = [
        f"# CartPole {numeric} Numeric Probe",
        "",
        f"- status: `{summary['status']}`",
        f"- artifact: `{summary['artifact']}`",
        f"- kernels: `{', '.join(summary['kernels'])}`",
        f"- op_count: `{summary['op_count']}`",
        f"- tolerance: `{summary['tolerance']}`",
        f"- numeric: `{numeric}`",
        f"- sparse_topology: `{summary['sparse_topology']}`",
        "",
        "## Error Summary",
        f"- fp32 max abs vs artifact: `{summary['fp32']['max_abs_vs_artifact']}`",
        f"- {numeric} max abs vs artifact: `{summary[numeric]['max_abs_vs_artifact']}`",
        f"- {numeric} max abs vs fp32 probe: `{summary[f'{numeric}_vs_fp32']['max_abs']}`",
        "",
        "## Artifacts",
        f"- rows_csv: `{summary['rows_csv']}`",
        f"- json: `{summary['json']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz",
    )
    parser.add_argument(
        "--kernels",
        nargs="+",
        default=["value"],
        help="Kernels to replay, or 'all'. Default probes the CartPole value chip path.",
    )
    parser.add_argument("--tolerance", type=float, default=5e-2)
    parser.add_argument(
        "--numeric",
        default="q4_10",
        help="Numeric mode to compare against fp32. Example: q4_10.",
    )
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "cartpole_artifact_replay.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "runs" / "cartpole_artifact_replay.md")
    parser.add_argument("--rows-csv", type=Path, default=ROOT / "runs" / "cartpole_artifact_replay_rows.csv")
    parser.add_argument(
        "--sparse-lower-to-upper",
        type=int,
        default=None,
        help="Enable adjacent sparse masks: max local connections from each lower-layer neuron to the layer above.",
    )
    parser.add_argument(
        "--sparse-upper-to-lower",
        type=int,
        default=None,
        help="Enable adjacent sparse masks: max local connections from each upper-layer neuron to the layer below.",
    )
    parser.add_argument(
        "--use-artifact-masks",
        action="store_true",
        help="Use *_mask arrays stored in the .npz artifact when present.",
    )
    args = parser.parse_args()

    meta, arrays = load_artifact(args.artifact)
    kernels = available_kernels(meta) if args.kernels == ["all"] else list(args.kernels)
    unknown = sorted(set(kernels) - set(available_kernels(meta)))
    if unknown:
        raise SystemExit(f"artifact does not contain kernels: {', '.join(unknown)}")

    numeric_name = args.numeric.lower().replace(".", "_").replace("-", "_")
    if numeric_name.startswith("q0"):
        numeric_name = "q" + numeric_name[2:]
    quantize = quantizer_by_name(numeric_name)
    hidden = int(meta["hidden"])

    fp32 = replay(
        meta,
        arrays,
        kernels,
        q_float32,
        "fp32_probe",
        sparse_lower_to_upper=args.sparse_lower_to_upper,
        sparse_upper_to_lower=args.sparse_upper_to_lower,
        use_artifact_masks=args.use_artifact_masks,
    )
    numeric = replay(
        meta,
        arrays,
        kernels,
        quantize,
        f"{numeric_name}_probe",
        sparse_lower_to_upper=args.sparse_lower_to_upper,
        sparse_upper_to_lower=args.sparse_upper_to_lower,
        use_artifact_masks=args.use_artifact_masks,
    )
    numeric_vs_fp32, numeric_vs_fp32_by_kernel = compare_rows(numeric, fp32, numeric_name, "fp32")
    all_rows = fp32.rows + numeric.rows
    write_rows(args.rows_csv, all_rows)

    status = "pass" if numeric.max_abs_vs_artifact <= args.tolerance else "fail"
    summary: dict[str, object] = {
        "status": status,
        "artifact": str(args.artifact),
        "kernels": kernels,
        "op_count": len(numeric.rows),
        "tolerance": args.tolerance,
        "numeric": numeric_name,
        "sparse_topology": sparse_mask_summary(
            kernels,
            hidden,
            args.sparse_lower_to_upper,
            args.sparse_upper_to_lower,
        ),
        "use_artifact_masks": args.use_artifact_masks,
        "fp32": {
            "max_abs_vs_artifact": fp32.max_abs_vs_artifact,
            "max_abs_by_kernel": fp32.max_abs_by_kernel,
            "final_weight_checksums": fp32.final_weight_checksums,
        },
        numeric_name: {
            "max_abs_vs_artifact": numeric.max_abs_vs_artifact,
            "max_abs_by_kernel": numeric.max_abs_by_kernel,
            "final_weight_checksums": numeric.final_weight_checksums,
        },
        f"{numeric_name}_vs_fp32": {
            "max_abs": numeric_vs_fp32,
            "max_abs_by_kernel": numeric_vs_fp32_by_kernel,
        },
        "rows_csv": str(args.rows_csv),
        "json": str(args.out_json),
        "markdown": str(args.out_md),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.out_md, summary)
    print(json.dumps(summary, indent=2))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
