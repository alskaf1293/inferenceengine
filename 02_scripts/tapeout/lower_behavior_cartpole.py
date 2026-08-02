#!/usr/bin/env python3
"""Lower a generated CartPole chip OpenLane work dir to Verilog-2005."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from .sv2v_yosys import rewrite


def run_sv2v(
    sv2v_bin: Path,
    top: str,
    include_dirs: list[str],
    verilog_files: list[str],
    out_path: Path,
    defines: list[str] | None = None,
) -> None:
    cmd = [str(sv2v_bin), f"--top={top}"]
    for define in defines or []:
        cmd.append(f"-D{define}")
    for include_dir in include_dirs:
        cmd.append(f"-I{include_dir}")
    cmd.extend(verilog_files)
    with out_path.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/ol_cartpole_pc_chip_value"))
    parser.add_argument("--lowered-work-dir", type=Path, default=Path("/tmp/ol_cartpole_pc_chip_value_lowered"))
    parser.add_argument("--sv2v-bin", type=Path, default=Path("sv2v"))
    parser.add_argument("--top", default=None)
    args = parser.parse_args()

    config_path = args.work_dir / "config.json"
    if not config_path.exists():
        raise SystemExit(f"missing config: {config_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    top = args.top or str(config["DESIGN_NAME"])
    raw_lowered = args.work_dir / f"{top}.sv2v.raw.v"
    yosys_lowered = args.work_dir / f"{top}.sv2v.yosys.v"

    run_sv2v(
        args.sv2v_bin,
        top,
        [str(path) for path in config.get("VERILOG_INCLUDE_DIRS", [])],
        [str(path) for path in config["VERILOG_FILES"]],
        raw_lowered,
        [str(item) for item in config.get("SYNTH_DEFINES", [])],
    )
    patched, rewrites = rewrite(raw_lowered.read_text(encoding="utf-8"))
    yosys_lowered.write_text(patched, encoding="utf-8")

    if args.lowered_work_dir.exists():
        shutil.rmtree(args.lowered_work_dir)
    shutil.copytree(args.work_dir, args.lowered_work_dir)
    lowered_src = args.lowered_work_dir / "src" / yosys_lowered.name
    lowered_src.write_text(patched, encoding="utf-8")

    lowered_config = dict(config)
    lowered_config["VERILOG_FILES"] = [str(lowered_src)]
    lowered_config["VERILOG_INCLUDE_DIRS"] = []
    (args.lowered_work_dir / "config.json").write_text(
        json.dumps(lowered_config, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest_path = args.lowered_work_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update(
        {
            "status": "lowered",
            "lowering": "sv2v",
            "sv2v_bin": str(args.sv2v_bin),
            "raw_lowered_verilog": str(raw_lowered),
            "yosys_lowered_verilog": str(yosys_lowered),
            "openlane_lowered_verilog": str(lowered_src),
            "rewritten_assignment_patterns": rewrites,
            "lowered_work_dir": str(args.lowered_work_dir),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"raw_lowered={raw_lowered}")
    print(f"yosys_lowered={yosys_lowered}")
    print(f"openlane_work_dir={args.lowered_work_dir}")
    print(f"rewritten_assignment_patterns={rewrites}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
