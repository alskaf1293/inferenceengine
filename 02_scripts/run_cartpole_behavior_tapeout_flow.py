#!/usr/bin/env python3
"""Run the behavior-faithful CartPole chip through RTL, prepare, and OpenLane.

This is intentionally not the deleted fixed-q10 policy shortcut.  The RTL gate
replays CartPole value PC operations against the Python artifact, then the
physical gate prepares the HardFloat/online-PC CartPole OpenLane design.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tapeout import behavior_cartpole, lower_behavior_cartpole, signoff, sv2v_yosys


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
RUN_SHAPE = ROOT / "physical" / "experimental" / "openlane" / "pc_network_shape" / "scripts" / "run_shape.sh"
REPAIR_TARGETED_ANTENNA = (
    ROOT / "physical" / "experimental" / "openlane" / "pc_network_shape" / "scripts" / "repair_targeted_antenna_from_run.sh"
)
OPENLANE_IMAGE = "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64"
PHYSICAL_PROFILES = {
    "compact": {
        "die_area": "0 0 8000 8000",
        "core_area": "100 100 7900 7900",
        "pl_target_density": 0.18,
        "grt_adjustment": 0.20,
    },
    "route_relief": {
        "die_area": "0 0 10000 10000",
        "core_area": "120 120 9880 9880",
        "pl_target_density": 0.12,
        "grt_adjustment": 0.15,
    },
    "max_relief": {
        "die_area": "0 0 14000 14000",
        "core_area": "150 150 13850 13850",
        "pl_target_density": 0.08,
        "grt_adjustment": 0.10,
    },
}


def run(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def run_logged(
    cmd: list[str],
    log_path: Path,
    env: dict[str, str] | None = None,
    timeout_seconds: int | None = None,
) -> None:
    print("+ " + " ".join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            text=True,
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
        )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def prepare(args: argparse.Namespace, work_dir: Path) -> None:
    cmd = [
        str(PYTHON),
        "02_scripts/run_cartpole_behavior_tapeout_flow.py",
        "prepare",
        "--numeric",
        args.numeric,
        "--artifact",
        str(args.artifact),
        "--work-dir",
        str(work_dir),
        "--die-area",
        args.resolved_die_area,
        "--core-area",
        args.resolved_core_area,
        "--pl-target-density",
        str(args.resolved_pl_target_density),
        "--grt-adjustment",
        str(args.resolved_grt_adjustment),
        "--routing-cores",
        str(args.routing_cores),
        "--gpl-cell-padding",
        str(args.resolved_gpl_cell_padding),
        "--dpl-cell-padding",
        str(args.resolved_dpl_cell_padding),
        "--drt-opt-iters",
        str(args.resolved_drt_opt_iters),
        "--diode-padding",
        str(args.resolved_diode_padding),
    ]
    if not args.resolved_grt_repair_antennas:
        cmd.append("--no-grt-repair-antennas")
    if args.skip_strategy_abc:
        cmd.append("--skip-strategy-abc")
    run(cmd)


def lower_if_requested(args: argparse.Namespace, work_dir: Path, lowered_work_dir: Path) -> str:
    if not args.lower:
        return "skipped"
    sv2v = shutil.which(str(args.sv2v_bin))
    if sv2v is None:
        return "missing_sv2v"
    run(
        [
            str(PYTHON),
            "02_scripts/run_cartpole_behavior_tapeout_flow.py",
            "lower",
            "--work-dir",
            str(work_dir),
            "--lowered-work-dir",
            str(lowered_work_dir),
            "--sv2v-bin",
            sv2v,
        ]
    )
    return "pass"


def docker_safe_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_.-")
    return cleaned[:120] or "cartpole_openlane"


def run_openlane(
    work_dir: Path,
    run_tag: str,
    cpus: int,
    memory: str,
    log_path: Path,
    timeout_minutes: int | None,
) -> Path:
    container_name = docker_safe_name(f"ol_{run_tag}_{os.getpid()}")
    env = os.environ.copy()
    env.update(
        {
            "WORK_DIR": str(work_dir),
            "RUN_TAG": run_tag,
            "OPENLANE_IMAGE": OPENLANE_IMAGE,
            "OPENLANE_DOCKER_ARGS": f"--memory {memory} --cpus {cpus}",
            "OPENLANE_CONTAINER_NAME": container_name,
        }
    )
    try:
        run_logged(
            [str(RUN_SHAPE.relative_to(ROOT))],
            log_path,
            env=env,
            timeout_seconds=timeout_minutes * 60 if timeout_minutes else None,
        )
    except subprocess.TimeoutExpired:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[TIMEOUT]: stopping OpenLane container {container_name}\n")
        subprocess.run(["docker", "stop", container_name], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise
    return work_dir / "runs" / run_tag


def maybe_run_targeted_antenna_repair(
    run_dir: Path,
    result: dict[str, object],
    out_prefix: Path,
    log_path: Path,
    diode_count: int,
) -> dict[str, object] | None:
    metrics = result.get("metrics", {})
    if not isinstance(metrics, dict):
        return None
    pin_violations = metrics.get("pin_antenna_violations")
    net_violations = metrics.get("net_antenna_violations")
    if not pin_violations and not net_violations:
        return None

    target_pins = run_dir / "reports" / "signoff" / "42-antenna_violators_pins.txt"
    if not target_pins.exists():
        return {
            "status": "skipped",
            "reason": f"missing target pins file: {target_pins}",
        }

    env = os.environ.copy()
    env.update(
        {
            "RUN_DIR": str(run_dir),
            "TARGET_PINS_FILE": str(target_pins),
            "OUT_PREFIX": str(out_prefix),
            "TARGET_DIODE_COUNT": str(diode_count),
            "OPENLANE_IMAGE": OPENLANE_IMAGE,
        }
    )
    try:
        run_logged([str(REPAIR_TARGETED_ANTENNA.relative_to(ROOT))], log_path, env=env)
    except subprocess.CalledProcessError as exc:
        return {
            "status": f"fail:{exc.returncode}",
            "log": str(log_path),
            "target_pins": str(target_pins),
        }

    artifacts = {}
    for suffix in (".odb", ".def", ".nl.v", ".antenna.openroad.log"):
        artifact = Path(f"{out_prefix}{suffix}")
        if artifact.exists():
            artifacts[suffix] = str(artifact)
    return {
        "status": "complete",
        "log": str(log_path),
        "target_pins": str(target_pins),
        "diode_count": diode_count,
        "artifacts": artifacts,
    }


def write_markdown(path: Path, summary: dict[str, object]) -> None:
    sign = summary.get("signoff")
    lines = [
        "# CartPole Behavior Tapeout Flow",
        "",
        f"- status: `{summary['status']}`",
        f"- artifact: `{summary['artifact']}`",
        f"- rtl_trace: `{summary['rtl_trace']}`",
        f"- prepare: `{summary['prepare']}`",
        f"- lowering: `{summary['lowering']}`",
        f"- openlane: `{summary['openlane']}`",
        f"- work_dir: `{summary['work_dir']}`",
        f"- run_tag: `{summary['run_tag']}`",
        f"- physical_profile: `{summary['physical_profile']}`",
        f"- die_area: `{summary['die_area']}`",
        f"- core_area: `{summary['core_area']}`",
        f"- pl_target_density: `{summary['pl_target_density']}`",
        f"- grt_adjustment: `{summary['grt_adjustment']}`",
        f"- gpl_cell_padding: `{summary.get('gpl_cell_padding', 'not_recorded')}`",
        f"- dpl_cell_padding: `{summary.get('dpl_cell_padding', 'not_recorded')}`",
        f"- drt_opt_iters: `{summary.get('drt_opt_iters', 'not_recorded')}`",
        f"- diode_padding: `{summary.get('diode_padding', 'not_recorded')}`",
        f"- grt_repair_antennas: `{summary.get('grt_repair_antennas', 'not_recorded')}`",
        f"- routing_cores: `{summary['routing_cores']}`",
        f"- openlane_timeout_minutes: `{summary['openlane_timeout_minutes']}`",
    ]
    if summary.get("openlane_log"):
        lines.append(f"- openlane_log: `{summary['openlane_log']}`")
    repair = summary.get("targeted_antenna_repair")
    if isinstance(repair, dict):
        lines.extend(["", "## Targeted Antenna Repair", f"- status: `{repair['status']}`"])
        for key in ("reason", "log", "target_pins", "diode_count"):
            if repair.get(key) is not None:
                lines.append(f"- {key}: `{repair[key]}`")
        artifacts = repair.get("artifacts")
        if isinstance(artifacts, dict):
            for kind, item in artifacts.items():
                lines.append(f"- artifact_{kind.lstrip('.')}: `{item}`")
    if isinstance(sign, dict):
        lines.extend(
            [
                "",
                "## Signoff",
                f"- routed_clean: `{sign['routed_clean']}`",
                f"- antenna_clean: `{sign['antenna_clean']}`",
                f"- physical_signoff_clean: `{sign['physical_signoff_clean']}`",
                f"- full_signoff_clean: `{sign['full_signoff_clean']}`",
                "",
                "## Metrics",
            ]
        )
        for key, value in sign["metrics"].items():
            lines.append(f"- {key}: `{value}`")
        lines.extend(["", "## Artifacts"])
        for kind, paths in sign["artifacts"].items():
            for item in paths:
                lines.append(f"- {kind}: `{item}`")
        if sign["failures"]:
            lines.extend(["", "## Failures"])
            lines.extend(f"- {item}" for item in sign["failures"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


TAPEOUT_COMMANDS = {
    "prepare": behavior_cartpole.main,
    "lower": lower_behavior_cartpole.main,
    "postprocess-sv2v": sv2v_yosys.main,
}


def maybe_dispatch_tapeout_helper() -> int | None:
    if len(sys.argv) < 2 or sys.argv[1] not in TAPEOUT_COMMANDS:
        return None
    command, *rest = sys.argv[1:]
    sys.argv = [f"{sys.argv[0]} {command}", *rest]
    return TAPEOUT_COMMANDS[command]()


def main() -> int:
    helper_status = maybe_dispatch_tapeout_helper()
    if helper_status is not None:
        return helper_status

    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/ol_cartpole_behavior_value"))
    parser.add_argument("--lowered-work-dir", type=Path, default=Path("/tmp/ol_cartpole_behavior_value_lowered"))
    parser.add_argument("--numeric", choices=("float32",), default="float32")
    parser.add_argument("--run-openlane", action="store_true")
    parser.add_argument("--lower", action="store_true")
    parser.add_argument("--sv2v-bin", default="sv2v")
    parser.add_argument("--physical-profile", choices=sorted(PHYSICAL_PROFILES), default="route_relief")
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float)
    parser.add_argument("--grt-adjustment", type=float)
    parser.add_argument("--gpl-cell-padding", type=int)
    parser.add_argument("--dpl-cell-padding", type=int)
    parser.add_argument("--drt-opt-iters", type=int)
    parser.add_argument("--diode-padding", type=int)
    parser.add_argument("--grt-repair-antennas", action="store_true", dest="grt_repair_antennas")
    parser.add_argument("--no-grt-repair-antennas", action="store_false", dest="grt_repair_antennas")
    parser.set_defaults(grt_repair_antennas=None)
    parser.add_argument("--skip-strategy-abc", action="store_true")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--memory", default="12g")
    parser.add_argument(
        "--openlane-timeout-minutes",
        type=int,
        default=None,
        help="Stop the OpenLane Docker container after this many minutes and record a timeout.",
    )
    parser.add_argument(
        "--routing-cores",
        type=int,
        default=1,
        help="OpenROAD detailed-routing worker count. Lower values reduce peak memory for huge float32 designs.",
    )
    parser.add_argument("--run-tag", default="cartpole_behavior_value")
    parser.add_argument("--targeted-antenna-repair", action="store_true")
    parser.add_argument("--targeted-diode-count", type=int, default=2)
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "cartpole_behavior_tapeout_flow.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "runs" / "cartpole_behavior_tapeout_flow.md")
    args = parser.parse_args()
    profile = PHYSICAL_PROFILES[args.physical_profile]
    args.resolved_die_area = args.die_area or profile["die_area"]
    args.resolved_core_area = args.core_area or profile["core_area"]
    args.resolved_pl_target_density = (
        args.pl_target_density if args.pl_target_density is not None else profile["pl_target_density"]
    )
    args.resolved_grt_adjustment = (
        args.grt_adjustment if args.grt_adjustment is not None else profile["grt_adjustment"]
    )
    args.resolved_gpl_cell_padding = args.gpl_cell_padding if args.gpl_cell_padding is not None else profile.get("gpl_cell_padding", 0)
    args.resolved_dpl_cell_padding = args.dpl_cell_padding if args.dpl_cell_padding is not None else profile.get("dpl_cell_padding", 0)
    args.resolved_drt_opt_iters = args.drt_opt_iters if args.drt_opt_iters is not None else profile.get("drt_opt_iters", 64)
    args.resolved_diode_padding = args.diode_padding if args.diode_padding is not None else profile.get("diode_padding", 4)
    args.resolved_grt_repair_antennas = (
        args.grt_repair_antennas if args.grt_repair_antennas is not None else profile.get("grt_repair_antennas", True)
    )
    summary: dict[str, object] = {
        "product": f"cartpole_behavior_value_pc_{args.numeric}",
        "numeric": args.numeric,
        "status": "fail",
        "artifact": str(args.artifact),
        "work_dir": str(args.work_dir),
        "lowered_work_dir": str(args.lowered_work_dir),
        "run_tag": args.run_tag,
        "physical_profile": args.physical_profile,
        "die_area": args.resolved_die_area,
        "core_area": args.resolved_core_area,
        "pl_target_density": args.resolved_pl_target_density,
        "grt_adjustment": args.resolved_grt_adjustment,
        "gpl_cell_padding": args.resolved_gpl_cell_padding,
        "dpl_cell_padding": args.resolved_dpl_cell_padding,
        "drt_opt_iters": args.resolved_drt_opt_iters,
        "diode_padding": args.resolved_diode_padding,
        "grt_repair_antennas": args.resolved_grt_repair_antennas,
        "routing_cores": args.routing_cores,
        "openlane_timeout_minutes": args.openlane_timeout_minutes,
        "rtl_trace": "not_run",
        "prepare": "not_run",
        "lowering": "not_run",
        "openlane": "not_run",
        "openlane_log": None,
        "targeted_antenna_repair": "not_run",
        "signoff": None,
    }

    try:
        run([
            str(PYTHON),
            "02_scripts/rtl_sweep.py",
            "--suite",
            "cartpole-chip-value-trace",
            "--artifact",
            str(args.artifact),
        ])
        summary["rtl_trace"] = "pass"
    except subprocess.CalledProcessError as exc:
        summary["rtl_trace"] = f"fail:{exc.returncode}"

    if summary["rtl_trace"] == "pass":
        try:
            prepare(args, args.work_dir)
            summary["prepare"] = "pass"
        except subprocess.CalledProcessError as exc:
            summary["prepare"] = f"fail:{exc.returncode}"

    physical_work_dir = args.work_dir
    if summary["prepare"] == "pass":
        try:
            summary["lowering"] = lower_if_requested(args, args.work_dir, args.lowered_work_dir)
            if summary["lowering"] == "pass":
                physical_work_dir = args.lowered_work_dir
        except subprocess.CalledProcessError as exc:
            summary["lowering"] = f"fail:{exc.returncode}"

    if args.run_openlane and summary["prepare"] == "pass" and not str(summary["lowering"]).startswith("fail"):
        log_path = args.out_json.with_suffix(".openlane.log")
        summary["openlane_log"] = str(log_path)
        try:
            run_dir = run_openlane(
                physical_work_dir,
                args.run_tag,
                args.cpus,
                args.memory,
                log_path,
                args.openlane_timeout_minutes,
            )
            summary["openlane"] = "complete"
            result = signoff.check(run_dir, allow_magic_noise=False)
            summary["signoff"] = result
            if args.targeted_antenna_repair and not result.get("antenna_clean"):
                repair_prefix = args.out_json.with_suffix("")
                repair_prefix = repair_prefix.parent / f"{repair_prefix.name}.targeted_ant"
                repair_log = args.out_json.with_suffix(".targeted_antenna_repair.log")
                summary["targeted_antenna_repair"] = maybe_run_targeted_antenna_repair(
                    run_dir=run_dir,
                    result=result,
                    out_prefix=repair_prefix,
                    log_path=repair_log,
                    diode_count=args.targeted_diode_count,
                )
            if result.get("physical_signoff_clean"):
                summary["status"] = "physical_signoff_clean"
                if result.get("full_signoff_clean"):
                    summary["status"] = "full_signoff_clean"
        except subprocess.CalledProcessError as exc:
            summary["openlane"] = f"fail:{exc.returncode}"
        except subprocess.TimeoutExpired:
            summary["openlane"] = f"timeout:{args.openlane_timeout_minutes}m"
        except Exception as exc:
            summary["openlane"] = f"fail:{type(exc).__name__}:{exc}"
    elif summary["prepare"] == "pass":
        summary["status"] = "prepared"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.out_md, summary)
    print(json.dumps(summary, indent=2))

    if args.run_openlane:
        return 0 if summary["status"] in {"physical_signoff_clean", "full_signoff_clean"} else 1
    return 0 if summary["status"] == "prepared" else 1


if __name__ == "__main__":
    raise SystemExit(main())
