#!/usr/bin/env python3
"""Run the CartPole value op artifact through cartpole_pc_chip_top."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", "python3")


def load_legacy():
    path = ROOT / "02_scripts" / "legacy" / "rtl_sweep_legacy.py"
    spec = importlib.util.spec_from_file_location("rtl_sweep_legacy", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        print(proc.stdout, end="")
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout)
    return proc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "cartpole_online_ops")
    parser.add_argument("--tol", type=float, default=5e-4)
    args = parser.parse_args()

    legacy = load_legacy()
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
            "02_scripts/check_cartpole_chip_trace.py",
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

    print(f"Saved CartPole chip value trace: {chip_csv.resolve().relative_to(ROOT)}")
    print(f"Saved CartPole chip compare: {compare_md.resolve().relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
