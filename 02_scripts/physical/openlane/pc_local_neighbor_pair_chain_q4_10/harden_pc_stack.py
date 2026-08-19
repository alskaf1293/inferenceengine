#!/usr/bin/env python3
"""Harden/package generated local-neighbor PC stack abstractions.

Current supported targets:
  layer, route mode
  network, route mode
  inference-engine, route mode
  stack, route mode

This is intentionally a wrapper around generate_pc_layer_chain.py so the stable
front door remains the same for topology generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10"


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def self_cmd() -> list[str]:
    return [str(Path(__file__).resolve())]


def run_tag_for(target: str, layers: int, width: int, mode: str) -> str:
    suffix = "_pdnlight" if mode == "route" else ""
    if target == "layer":
        return f"pc_layer_local_neighbor_w{width}_{mode}{suffix}"
    if target == "inference-engine":
        raise ValueError("use ie_run_tag_for for inference-engine targets")
    return f"pc_{target}_local_neighbor_l{layers}_w{width}_{mode}{suffix}"


def ie_run_tag_for(networks: int, layers: int, width: int, mode: str) -> str:
    if mode == "route":
        return f"pc_ie_local_neighbor_n{networks}_l{layers}_w{width}_macro_route_noant_pdnlight"
    return f"pc_ie_local_neighbor_n{networks}_l{layers}_w{width}_{mode}"


def legacy_ie_run_tags(networks: int, layers: int, width: int, mode: str) -> list[str]:
    if mode != "route":
        return []
    return [
        f"pc_ie_local_neighbor_n{networks}_l{layers}_w{width}_macro_route_noant_48g_pdnlight",
        f"pc_ie_local_neighbor_n{networks}_l{layers}_w{width}_macro_route_48g_pdnlight",
        f"pc_ie_local_neighbor_n{networks}_l{layers}_w{width}_macro_route_pdnlight",
        f"pc_ie_local_neighbor_n{networks}_l{layers}_w{width}_route_wide_pdnlight",
        f"pc_ie_local_neighbor_n{networks}_l{layers}_w{width}_route_pdnlight",
    ]


def generator_run_tag_for(layers: int, width: int, mode: str) -> str:
    suffix = "_pdnlight" if mode == "route" else ""
    return f"pc_local_neighbor_l{layers}_w{width}_{mode}{suffix}"


def generated_bundle(layers: int, width: int) -> Path:
    return ROOT / "generated" / f"local_neighbor_l{layers}_w{width}"


def generated_ie_bundle(networks: int, layers: int, width: int) -> Path:
    return ROOT / "generated" / f"inference_engine_n{networks}_l{layers}_w{width}"


def artifact_dir(target: str, layers: int, width: int, mode: str, networks: int = 1) -> Path:
    if target == "layer":
        return REPO / "artifacts" / "layers" / f"local_neighbor_w{width}_{mode}"
    if target == "network":
        return REPO / "artifacts" / "networks" / f"local_neighbor_l{layers}_w{width}_{mode}"
    if target == "inference-engine":
        return (
            REPO
            / "artifacts"
            / "inference_engines"
            / f"local_neighbor_n{networks}_l{layers}_w{width}_{mode}"
        )
    raise ValueError(f"unknown target: {target}")


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    if src.resolve() == dst.resolve():
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def copy_first_existing(srcs: list[Path], dst: Path) -> bool:
    for src in srcs:
        if copy_if_exists(src, dst):
            return True
    return False


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def read_metrics(run_dir: Path) -> dict[str, str]:
    metrics_path = run_dir / "reports" / "metrics.csv"
    if not metrics_path.exists():
        return {}
    with metrics_path.open() as f:
        return dict(next(csv.DictReader(f)))


def metric_summary(metrics: dict[str, str]) -> dict[str, str]:
    keys = [
        "DIEAREA_mm^2",
        "CoreArea_um^2",
        "wire_length",
        "vias",
        "synth_cell_count",
        "TotalCells",
        "Peak_Memory_Usage_MB",
        "total_runtime",
        "routed_runtime",
    ]
    return {key: metrics[key] for key in keys if metrics.get(key)}


def signoff_status(metrics: dict[str, str], copied: dict[str, bool]) -> dict[str, object]:
    def as_int(key: str) -> int | None:
        value = metrics.get(key, "")
        if value in {"", "-1"}:
            return None
        try:
            return int(float(value))
        except ValueError:
            return None

    drt = as_int("tritonRoute_violations")
    pin_ant = as_int("pin_antenna_violations")
    net_ant = as_int("net_antenna_violations")
    return {
        "flow_status": metrics.get("flow_status"),
        "drt_violations": drt,
        "pin_antenna_violations": pin_ant,
        "net_antenna_violations": net_ant,
        "magic_drc_violations": as_int("Magic_violations"),
        "lvs_total_errors": as_int("lvs_total_errors"),
        "klayout_violations": as_int("klayout_violations"),
        "has_final_def": copied.get("final_def", False),
        "has_final_odb": copied.get("final_odb", False),
        "has_final_gds": copied.get("final_gds", False),
        "route_smoke_clean": drt == 0 and pin_ant == 0 and net_ant == 0,
    }


def dependency(path: Path) -> dict[str, object]:
    dep: dict[str, object] = {"path": rel(path), "exists": path.exists()}
    manifest = path / "artifact_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        dep["target"] = data.get("target")
        dep["shape"] = data.get("shape")
        dep["status"] = data.get("status")
    return dep


def manifest_status(path: Path) -> dict[str, object]:
    manifest = path / "artifact_manifest.json"
    if not manifest.exists():
        raise SystemExit(f"missing artifact manifest: {manifest}")
    data = json.loads(manifest.read_text())
    status = data.get("status")
    if not isinstance(status, dict):
        raise SystemExit(f"artifact manifest has no status object: {manifest}")
    return status


def require_route_smoke_clean(path: Path, label: str) -> None:
    status = manifest_status(path)
    if status.get("route_smoke_clean") is not True:
        raise SystemExit(
            f"{label} is not route-smoke clean: {path}\n"
            f"  drt={status.get('drt_violations')} "
            f"antenna={status.get('pin_antenna_violations')}/"
            f"{status.get('net_antenna_violations')}"
        )


def resolve_existing_ie_run_tag(
    run_tag: str,
    networks: int,
    layers: int,
    width: int,
    mode: str,
) -> str:
    if (ROOT / "runs" / run_tag).exists():
        return run_tag
    for fallback in legacy_ie_run_tags(networks, layers, width, mode):
        if (ROOT / "runs" / fallback).exists():
            return fallback
    return run_tag


def package_network(
    target: str,
    layers: int,
    width: int,
    mode: str,
    run_tag: str,
    dependencies: dict[str, object] | None = None,
) -> Path:
    bundle = generated_bundle(layers, width)
    out = artifact_dir(target, layers, width, mode)
    out.mkdir(parents=True, exist_ok=True)

    for rel_path in [
        "config.json",
        "pin_order.cfg",
        "macro_placement.cfg",
        "run_summary.json",
        "src/top.v",
    ]:
        copy_if_exists(bundle / rel_path, out / rel_path)

    run_dir = ROOT / "runs" / run_tag
    design_name = f"pc_local_neighbor_l{layers}_w{width}_smoke"
    copied = {
        "final_def": copy_if_exists(
            run_dir / "results" / "final" / "def" / f"{design_name}.def",
            out / "views" / "final.def",
        ),
        "final_odb": copy_if_exists(
            run_dir / "results" / "routing" / f"{design_name}.odb",
            out / "views" / "final.odb",
        ),
        "final_verilog": copy_if_exists(
            run_dir
            / "results"
            / "final"
            / "verilog"
            / "gl"
            / f"{design_name}.v",
            out / "views" / "final.v",
        ),
        "final_netlist": copy_if_exists(
            run_dir
            / "results"
            / "final"
            / "verilog"
            / "gl"
            / f"{design_name}.nl.v",
            out / "views" / "final.nl.v",
        ),
        "metrics_csv": copy_if_exists(
            run_dir / "reports" / "metrics.csv",
            out / "metrics.csv",
        ),
        "manufacturability": copy_if_exists(
            run_dir / "reports" / "manufacturability.rpt",
            out / "manufacturability.rpt",
        ),
    }

    metrics = read_metrics(run_dir)
    manifest = {
        "target": target,
        "shape": {
            "layers": layers,
            "width": width,
            "k8_width_groups": width // 8,
            "internal_frozen_pair_stages": layers * (width // 8),
        },
        "mode": mode,
        "run_tag": run_tag,
        "top_module": design_name,
        "source_bundle": rel(bundle),
        "artifact_dir": rel(out),
        "dependencies": dependencies or {},
        "copied": copied,
        "metrics": metric_summary(metrics),
        "status": signoff_status(metrics, copied),
        "scope": (
            f"route-smoke {target} artifact: DRT/antenna feasibility and final "
            "DEF/ODB when available; not full GDS/DRC/LVS signoff"
        ),
    }
    (out / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def generate_inference_engine(networks: int, layers: int, width: int, mode: str) -> str:
    width_groups = width // 8
    total_rows = layers
    total_cols = networks * width_groups
    design_name = f"pc_ie_local_neighbor_n{networks}_l{layers}_w{width}_smoke"

    run(["python3", str(SCRIPT_DIR / "generate_pair_abstract_lef.py")])
    run(
        [
            str(SCRIPT_DIR / "generate_pair_chain.py"),
            "--rows",
            str(total_rows),
            "--cols",
            str(total_cols),
            "--design-name",
            design_name,
            "--mode",
            mode,
        ]
    )

    out = generated_ie_bundle(networks, layers, width)
    src_out = out / "src"
    src_out.mkdir(parents=True, exist_ok=True)
    for rel_path in ["config.json", "pin_order.cfg", "macro_placement.cfg"]:
        shutil.copy2(ROOT / rel_path, out / rel_path)
    shutil.copy2(ROOT / "src" / f"{design_name}.v", src_out / "top.v")
    shutil.copy2(ROOT / "src" / f"{design_name}.v", src_out / f"{design_name}.v")

    summary = {
        "target": "inference-engine",
        "networks": networks,
        "layers_per_network": layers,
        "width": width,
        "k8_width_groups": width_groups,
        "total_layer_rows": total_rows,
        "network_banks_side_by_side": networks,
        "total_physical_cols": total_cols,
        "internal_frozen_pair_stages": networks * layers * width_groups,
        "mode": mode,
        "top_module": design_name,
        "source_files": {
            "top": "src/top.v",
            "named_top": f"src/{design_name}.v",
            "config": "config.json",
            "pin_order": "pin_order.cfg",
            "macro_placement": "macro_placement.cfg",
        },
        "scope": (
            "route-smoke IE composition: five network banks generated from the "
            "same local-neighbor primitive; not full GDS/DRC/LVS signoff"
        ),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print()
    print("generated PC inference-engine route-smoke shell")
    print(f"  networks: {networks}")
    print(f"  layers per network: {layers}")
    print(f"  width: {width}")
    print(f"  K8 width groups per layer: {width_groups}")
    print(f"  physical grid: {total_rows} rows x {total_cols} cols")
    print(f"  internal frozen pair stages: {networks * layers * width_groups}")
    print(f"  top module: {design_name}")
    print(f"  bundle: {out}")
    return design_name


def package_inference_engine(
    networks: int,
    layers: int,
    width: int,
    mode: str,
    run_tag: str,
    design_name: str,
    network_artifact: Path | None = None,
) -> Path:
    bundle = generated_ie_bundle(networks, layers, width)
    out = artifact_dir("inference-engine", layers, width, mode, networks)
    out.mkdir(parents=True, exist_ok=True)

    for rel_path in [
        "config.json",
        "pin_order.cfg",
        "macro_placement.cfg",
        "run_summary.json",
        "src/top.v",
    ]:
        copy_if_exists(bundle / rel_path, out / rel_path)

    run_dir = ROOT / "runs" / run_tag
    copied = {
        "final_def": copy_if_exists(
            run_dir / "results" / "final" / "def" / f"{design_name}.def",
            out / "views" / "final.def",
        ),
        "final_odb": copy_if_exists(
            run_dir / "results" / "routing" / f"{design_name}.odb",
            out / "views" / "final.odb",
        ),
        "final_gds": copy_if_exists(
            out / "views" / "final.gds",
            out / "views" / "final.gds",
        ),
        "final_verilog": copy_first_existing(
            [
                run_dir / "results" / "final" / "verilog" / "gl" / f"{design_name}.v",
                run_dir / "results" / "routing" / f"{design_name}.v",
                run_dir / "results" / "synthesis" / f"{design_name}.v",
            ],
            out / "views" / "final.v",
        ),
        "final_netlist": copy_first_existing(
            [
                run_dir / "results" / "final" / "verilog" / "gl" / f"{design_name}.nl.v",
                run_dir / "results" / "routing" / f"{design_name}.nl.v",
            ],
            out / "views" / "final.nl.v",
        ),
        "metrics_csv": copy_if_exists(
            run_dir / "reports" / "metrics.csv",
            out / "metrics.csv",
        ),
        "manufacturability": copy_if_exists(
            run_dir / "reports" / "manufacturability.rpt",
            out / "manufacturability.rpt",
        ),
        "gds_streamout": copy_if_exists(
            out / "gds_streamout.rpt",
            out / "gds_streamout.rpt",
        ),
    }
    metrics = read_metrics(run_dir)

    network_dep = network_artifact or artifact_dir("network", layers, width, mode)
    manifest = {
        "target": "inference-engine",
        "shape": {
            "networks": networks,
            "layers_per_network": layers,
            "width": width,
            "k8_width_groups_per_layer": width // 8,
            "total_physical_rows": layers,
            "total_physical_cols": networks * (width // 8),
            "internal_frozen_pair_stages": networks * layers * (width // 8),
            "logical_pc_neurons": networks * layers * width,
        },
        "mode": mode,
        "run_tag": run_tag,
        "top_module": design_name,
        "source_bundle": rel(bundle),
        "artifact_dir": rel(out),
        "dependencies": {
            "network_artifact": dependency(network_dep),
            "leaf_macro_artifact": dependency(
                REPO / "artifacts" / "hardened" / "pc_local_neighbor_2macro_direct_q4_10"
            ),
        },
        "copied": copied,
        "metrics": metric_summary(metrics),
        "status": signoff_status(metrics, copied),
        "scope": (
            "route-smoke inference-engine artifact: DRT/antenna feasibility and "
            "final DEF/ODB/GDS when available; not full DRC/LVS signoff"
        ),
    }
    (out / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target", choices=["layer", "network", "inference-engine", "stack"], required=True
    )
    parser.add_argument("--networks", type=int, default=5)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--mode", choices=["route"], default="route")
    parser.add_argument(
        "--skip-openlane",
        action="store_true",
        help="Only generate/package existing results; do not launch OpenLane.",
    )
    parser.add_argument(
        "--source-run-tag",
        help="Existing OpenLane run tag to package, useful with --skip-openlane.",
    )
    parser.add_argument(
        "--stream-gds",
        action="store_true",
        help="For inference-engine route artifacts, stream hierarchical GDS after routing.",
    )
    parser.add_argument(
        "--layer-artifact",
        type=Path,
        help="Layer artifact consumed by network targets. Defaults to artifacts/layers/local_neighbor_wWIDTH_MODE.",
    )
    parser.add_argument(
        "--network-artifact",
        type=Path,
        help="Network artifact consumed by inference-engine targets. Defaults to artifacts/networks/local_neighbor_lLAYERS_wWIDTH_MODE.",
    )
    parser.add_argument(
        "--allow-dirty-deps",
        action="store_true",
        help="Do not fail when a declared layer/network dependency is missing or not route-smoke clean.",
    )
    args = parser.parse_args()

    if args.target == "layer":
        if args.layers not in {None, 1}:
            raise SystemExit("--target layer always uses --layers 1")
        args.layers = 1
    elif args.target != "stack" and args.layers is None:
        raise SystemExit("--layers is required for network and inference-engine targets")
    elif args.layers is None:
        raise SystemExit("--layers is required for stack targets")

    if args.layers < 1:
        raise SystemExit("--layers must be >= 1")
    if args.networks < 1:
        raise SystemExit("--networks must be >= 1")
    if args.width < 8 or args.width % 8 != 0:
        raise SystemExit("--width must be a multiple of 8 and >= 8")

    if args.target == "stack":
        layer_artifact = artifact_dir("layer", 1, args.width, args.mode)
        network_artifact = artifact_dir("network", args.layers, args.width, args.mode)
        stack_env = dict(os.environ)

        layer_cmd = self_cmd() + [
            "--target",
            "layer",
            "--width",
            str(args.width),
            "--mode",
            args.mode,
        ]
        network_cmd = self_cmd() + [
            "--target",
            "network",
            "--layers",
            str(args.layers),
            "--width",
            str(args.width),
            "--mode",
            args.mode,
            "--layer-artifact",
            str(layer_artifact),
        ]
        ie_cmd = self_cmd() + [
            "--target",
            "inference-engine",
            "--networks",
            str(args.networks),
            "--layers",
            str(args.layers),
            "--width",
            str(args.width),
            "--mode",
            args.mode,
            "--network-artifact",
            str(network_artifact),
        ]
        if args.skip_openlane:
            layer_cmd.append("--skip-openlane")
            network_cmd.append("--skip-openlane")
            ie_cmd.append("--skip-openlane")
        if args.allow_dirty_deps:
            network_cmd.append("--allow-dirty-deps")
            ie_cmd.append("--allow-dirty-deps")
        if args.source_run_tag:
            ie_cmd.extend(["--source-run-tag", args.source_run_tag])
        if args.stream_gds:
            ie_cmd.append("--stream-gds")

        run(layer_cmd, env=stack_env)
        run(network_cmd, env=stack_env)
        run(ie_cmd, env=stack_env)

        artifact = artifact_dir(
            "inference-engine", args.layers, args.width, args.mode, args.networks
        )
        run_tag = args.source_run_tag or resolve_existing_ie_run_tag(
            ie_run_tag_for(args.networks, args.layers, args.width, args.mode),
            args.networks, args.layers, args.width, args.mode
        )
    elif args.target in {"layer", "network"}:
        run_tag = args.source_run_tag or run_tag_for(
            args.target, args.layers, args.width, args.mode
        )
        cmd = [
            str(SCRIPT_DIR / "generate_pc_layer_chain.py"),
            "--layers",
            str(args.layers),
            "--width",
            str(args.width),
            "--mode",
            args.mode,
        ]
        if not args.skip_openlane:
            cmd.extend(["--run-openlane", "--run-tag", run_tag])
        run(cmd, env=dict(os.environ, RUN_TAG=run_tag))

        if args.skip_openlane and not (ROOT / "runs" / run_tag).exists():
            fallback = generator_run_tag_for(args.layers, args.width, args.mode)
            if (ROOT / "runs" / fallback).exists():
                run_tag = fallback

        dependencies: dict[str, object] = {}
        if args.target == "network":
            layer_artifact = args.layer_artifact or artifact_dir(
                "layer", 1, args.width, args.mode
            )
            if not args.allow_dirty_deps:
                require_route_smoke_clean(layer_artifact, "layer dependency")
            dependencies["layer_artifact"] = dependency(layer_artifact)
            dependencies["leaf_macro_artifact"] = dependency(
                REPO / "artifacts" / "hardened" / "pc_local_neighbor_2macro_direct_q4_10"
            )
        else:
            dependencies["leaf_macro_artifact"] = dependency(
                REPO / "artifacts" / "hardened" / "pc_local_neighbor_2macro_direct_q4_10"
            )

        artifact = package_network(
            args.target,
            args.layers,
            args.width,
            args.mode,
            run_tag,
            dependencies,
        )
    else:
        run_tag = args.source_run_tag or ie_run_tag_for(
            args.networks, args.layers, args.width, args.mode
        )
        if args.skip_openlane and not args.source_run_tag:
            run_tag = resolve_existing_ie_run_tag(
                run_tag, args.networks, args.layers, args.width, args.mode
            )
        network_artifact = args.network_artifact or artifact_dir(
            "network", args.layers, args.width, args.mode
        )
        if not args.allow_dirty_deps:
            require_route_smoke_clean(network_artifact, "network dependency")
        design_name = generate_inference_engine(
            args.networks, args.layers, args.width, args.mode
        )
        if not args.skip_openlane:
            run(
                [str(SCRIPT_DIR / "run_openlane_ie_macro_route_smoke.sh")],
                env=dict(os.environ, RUN_TAG=run_tag),
            )
        if args.stream_gds:
            run(
                [str(SCRIPT_DIR / "stream_ie_route_gds.sh")],
                env=dict(
                    os.environ,
                    RUN_TAG=run_tag,
                    DESIGN_NAME=design_name,
                    ARTIFACT_DIR=str(
                        artifact_dir(
                            "inference-engine",
                            args.layers,
                            args.width,
                            args.mode,
                            args.networks,
                        )
                    ),
                ),
            )
        artifact = package_inference_engine(
            args.networks,
            args.layers,
            args.width,
            args.mode,
            run_tag,
            design_name,
            network_artifact,
        )

    print()
    print("packaged PC stack artifact")
    print(f"  target: {args.target}")
    if args.target == "inference-engine":
        print(f"  networks: {args.networks}")
    print(f"  layers: {args.layers}")
    print(f"  width: {args.width}")
    print(f"  mode: {args.mode}")
    print(f"  run tag: {run_tag}")
    print(f"  artifact: {artifact}")


if __name__ == "__main__":
    main()
