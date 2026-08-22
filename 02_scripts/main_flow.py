#!/usr/bin/env python3
"""Run the main local-neighbor artifact-to-RTL verification flow."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz"
DEFAULT_SV2V = ROOT / "tools" / "sv2v"
ENGINE_KERNELS = ["encoder", "transition", "decoder", "policy", "value"]
SV2V_ASSIGN_PATTERN = re.compile(
    r"(localparam\s+\[[^\n]+?\]\s+\w+\s*=\s*)'\{\n(.*?)\n\s*\};",
    re.S,
)


def sv_ident(value: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_$]", "_", value)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def rewrite_sv2v_for_yosys(text: str) -> tuple[str, int]:
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        values = re.findall(r"\d+:\s*([^,\n]+)", match.group(2))
        if not values:
            return match.group(0)
        count += 1
        return match.group(1) + "{" + ", ".join(reversed(values)) + "};"

    return SV2V_ASSIGN_PATTERN.sub(repl, text), count


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="ascii"))


def artifact_keys(path: Path) -> set[str]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return set(data.files)


def artifact_hidden(path: Path) -> int:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    return int(meta["hidden"])


def kernel_widths(kernel: str, hidden: int) -> list[int]:
    if kernel in {"value", "policy"}:
        return [2, hidden, 4]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [4, hidden, top_dim]
    raise ValueError(f"unsupported engine kernel: {kernel}")


def write_engine_top(path: Path, *, module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> None:
    final_bits = [int(block[2]["networks"]) * max(int(v) for v in block[2]["widths"]) * 14 for block in blocks]  # type: ignore[index]
    total_final_bits = sum(final_bits)
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)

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
        "    output logic tick_o,",
        f"    output logic signed [{total_final_bits - 1}:0] final_x_all_flat_q_o,",
        "    output logic [31:0] active_edges_per_engine_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        "",
        f"  assign active_edges_per_engine_o = 32'd{total_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
    ]

    done_terms = []
    offset = 0
    for role, block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        final_width = networks * max(widths) * 14
        net_addr_w = clog2_width(networks)
        layer_addr_w = clog2_width(len(widths))
        idx_addr_w = clog2_width(max(widths))
        tick_wire = f"{role}_tick_o"
        done_wire = f"{role}_done_q"
        final_wire = f"{role}_final_x_flat_q"
        done_terms.append(f"({done_wire} || {tick_wire})")
        lines.extend(
            [
                f"  logic {tick_wire};",
                f"  logic {done_wire};",
                f"  logic signed [{final_width - 1}:0] {final_wire};",
                f"  logic [31:0] {role}_active_edges_per_network;",
                f"  logic [31:0] {role}_logical_neurons_total;",
                "",
                f"  {block_module} u_{role} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .load_x_i(1'b0),",
                f"    .load_network_i({net_addr_w}'d0),",
                f"    .load_layer_i({layer_addr_w}'d0),",
                f"    .load_index_i({idx_addr_w}'d0),",
                "    .load_value_q_i(14'sd0),",
                f"    .tick_o({tick_wire}),",
                f"    .final_x_flat_q_o({final_wire}),",
                f"    .active_edges_per_network_o({role}_active_edges_per_network),",
                f"    .logical_neurons_total_o({role}_logical_neurons_total)",
                "  );",
                f"  assign final_x_all_flat_q_o[{offset + final_width - 1}:{offset}] = {final_wire};",
                "",
            ]
        )
        offset += final_width

    lines.extend(
        [
            "  logic engine_busy_q;",
            f"  wire all_blocks_done = {' & '.join(done_terms)};",
            "",
            "  always_ff @(posedge clk) begin",
            "    if (!rst_n || state_reset_i) begin",
            "      tick_o <= 1'b0;",
            "      engine_busy_q <= 1'b0;",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.append(f"      {role}_done_q <= 1'b0;")
    lines.extend(
        [
            "    end else begin",
            "      tick_o <= 1'b0;",
            "      if (tick_i && !engine_busy_q) begin",
            "        engine_busy_q <= 1'b1;",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.append(f"        {role}_done_q <= 1'b0;")
    lines.append("      end")
    for role, _block_module, _manifest in blocks:
        lines.append(f"      if ({role}_tick_o) {role}_done_q <= 1'b1;")
    lines.extend(
        [
            "      if (engine_busy_q && all_blocks_done) begin",
            "        tick_o <= 1'b1;",
            "        engine_busy_q <= 1'b0;",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.append(f"        {role}_done_q <= 1'b0;")
    lines.extend(
        [
            "      end",
            "    end",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_engine_smoke_tb(path: Path, *, module: str, final_bits: int, total_edges: int, total_neurons: int) -> str:
    tb_module = f"tb_{module}_smoke"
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
        "  logic tick_o;",
        f"  logic signed [{final_bits - 1}:0] final_x_all_flat_q_o;",
        "  logic [31:0] active_edges_per_engine_o;",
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
        "    .tick_o(tick_o),",
        "    .final_x_all_flat_q_o(final_x_all_flat_q_o),",
        "    .active_edges_per_engine_o(active_edges_per_engine_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        "  initial begin",
        "    repeat (2) @(posedge clk);",
        "    rst_n = 1'b1;",
        "    repeat (1) @(posedge clk);",
        f"    if (active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"engine edge count mismatch\");",
        f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"engine neuron count mismatch\");",
        "    @(negedge clk);",
        "    tick_i = 1'b1;",
        "    @(posedge clk);",
        "    @(negedge clk);",
        "    tick_i = 1'b0;",
        "    for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
        "      @(posedge clk);",
        "      if (tick_o) break;",
        "    end",
        "    if (!tick_o) $fatal(1, \"engine tick_o did not rise\");",
        f"    $display(\"PASS {tb_module}\");",
        "    $finish;",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return tb_module


def write_engine_pin_order(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#S",
                "@min_distance=2.0",
                "clk",
                "rst_n",
                "state_reset_i",
                "tick_i",
                "learn_enable_i",
                "alpha_q_i.*",
                "gamma_q_i.*",
                "",
                "#E",
                "@min_distance=2.0",
                "tick_o",
                "final_x_all_flat_q_o.*",
                "active_edges_per_engine_o.*",
                "logical_neurons_total_o.*",
                "",
            ]
        ),
        encoding="ascii",
    )


def engine_floorplan(total_neurons: int, total_edges: int) -> tuple[str, str, float]:
    if total_neurons <= 100 and total_edges <= 400:
        return "0 0 7000 5500", "150 150 6850 5350", 0.08
    return "0 0 10000 8000", "200 200 9800 7800", 0.06


def prepare_engine_openlane(
    *,
    work_dir: Path,
    module: str,
    rtl_dir: Path,
    engine_sv: Path,
    block_modules: list[str],
    total_neurons: int,
    total_edges: int,
    clock_period: float,
    rtl_style: str,
) -> None:
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    sv_sources = [engine_sv] + [rtl_dir / f"{block}.sv" for block in block_modules]
    copied_sources = []
    for src in sv_sources:
        dst = src_dir / src.name
        shutil.copy2(src, dst)
        copied_sources.append(dst)
        pkg = src.with_name(src.stem + "_pkg.sv")
        if pkg.exists():
            shutil.copy2(pkg, src_dir / pkg.name)

    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    cmd = [str(DEFAULT_SV2V), f"-I{src_dir}", f"--top={module}", *[str(src) for src in copied_sources]]
    with raw_v.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)
    lowered, rewrites = rewrite_sv2v_for_yosys(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    pin_order = work_dir / "pin_order.cfg"
    write_engine_pin_order(pin_order)
    die_area, core_area, density = engine_floorplan(total_neurons, total_edges)
    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [str(lowered_v)],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": clock_period,
        "FP_PIN_ORDER_CFG": str(pin_order),
        "FP_IO_HLAYER": "met5",
        "FP_IO_VLAYER": "met4",
        "FP_SIZING": "absolute",
        "DIE_AREA": die_area,
        "CORE_AREA": core_area,
        "FP_CORE_UTIL": 6,
        "PL_TARGET_DENSITY": density,
        "RUN_LINTER": False,
        "RUN_CVC": False,
        "SYNTH_SHARE_RESOURCES": False,
        "SYNTH_STRATEGY": "AREA 3",
        "RUN_KLAYOUT_XOR": False,
        "RUN_IRDROP_REPORT": False,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": False,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": False,
        "QUIT_ON_SYNTH_CHECKS": False,
        "QUIT_ON_TIMING_VIOLATIONS": False,
        "QUIT_ON_HOLD_VIOLATIONS": False,
        "QUIT_ON_SETUP_VIOLATIONS": False,
        "QUIT_ON_MAGIC_DRC": False,
        "QUIT_ON_LVS_ERROR": False,
        "QUIT_ON_TR_DRC": False,
        "QUIT_ON_UNMAPPED_CELLS": 0,
        "RT_MAX_LAYER": "met5",
        "DRT_MAX_LAYER": "met5",
        "DRT_OPT_ITERS": 8,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_ADJUSTMENT": 0.30,
        "GRT_REPAIR_ANTENNAS": False,
        "RUN_HEURISTIC_DIODE_INSERTION": False,
        "DIODE_ON_PORTS": "none",
        "RUN_FILL_INSERTION": False,
        "ROUTING_CORES": 4,
        "RUN_MAGIC": False,
        "RUN_MAGIC_DRC": False,
        "RUN_LVS": False,
        "RUN_SPEF_EXTRACTION": False,
    }
    (work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "kind": "cartpole_engine_local_q4_10",
                "blocks": block_modules,
                "rtl_style": rtl_style,
                "logical_neurons_total": total_neurons,
                "active_edges_total": total_edges,
                "engine_sv": str(engine_sv),
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )


def run_openlane_docker(*, work_dir: Path, run_tag: str, cpus: int, memory: str) -> None:
    openlane_root = os.environ.get("OPENLANE_ROOT", "/home/gregoryv/Documents/mortalcomputer/OpenLane")
    pdk_root = os.environ.get("PDK_ROOT", "/home/gregoryv/.ciel")
    pdk = os.environ.get("PDK", "sky130A")
    image = os.environ.get(
        "OPENLANE_IMAGE",
        "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64",
    )
    run(
        [
            "docker",
            "run",
            "--rm",
            "--name",
            f"ol_{run_tag}_{os.getpid()}",
            "--memory",
            memory,
            "--cpus",
            str(cpus),
            "-v",
            "/tmp:/tmp",
            "-v",
            f"{ROOT}:{ROOT}",
            "-v",
            f"{pdk_root}:{pdk_root}",
            "-v",
            f"{openlane_root}:/openlane",
            "-e",
            f"PWD={ROOT}",
            "-e",
            f"PDK_ROOT={pdk_root}",
            "-e",
            f"PDK={pdk}",
            image,
            "/openlane/flow.tcl",
            "-design",
            str(work_dir),
            "-tag",
            run_tag,
            "-overwrite",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a local-neighbor manifest from a Python artifact, generate RTL, "
            "generate equivalence testbenches, and run Verilator."
        )
    )
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--kernel", default="policy")
    parser.add_argument("--engine", choices=["cartpole"], default=None)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--networks", type=int, default=1)
    parser.add_argument("--module", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--rtl-style", choices=["flat", "sequential"], default="flat")
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--skip-learn", action="store_true")
    parser.add_argument("--skip-verilator", action="store_true")
    parser.add_argument("--run-openlane", action="store_true")
    parser.add_argument("--prepare-openlane", action="store_true")
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    args = parser.parse_args()

    artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")

    module = sv_ident(args.module or (f"{args.engine}_engine_local_q4_10" if args.engine else f"cartpole_{args.kernel}_local_q4_10"))
    out_dir = args.out_dir if args.out_dir is not None else Path("runs") / f"{module}_flow"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    rtl_dir = out_dir / "generated"
    tb_dir = out_dir / "tb"

    if args.engine:
        keys = artifact_keys(artifact)
        hidden = artifact_hidden(artifact)
        blocks: list[tuple[str, str, dict[str, object]]] = []
        for kernel in ENGINE_KERNELS:
            block_module = sv_ident(f"{module}_{kernel}")
            topology_json = out_dir / f"{block_module}_topology.json"
            topology_md = out_dir / f"{block_module}_topology.md"
            cmd = [
                sys.executable,
                "02_scripts/manifest.py",
                "--degree",
                str(args.degree),
                "--networks",
                "1",
                "--out-json",
                str(topology_json),
                "--out-md",
                str(topology_md),
            ]
            if f"{kernel}_W0" in keys:
                cmd.extend(["--artifact", str(artifact), "--kernel", kernel])
            else:
                widths = ",".join(str(width) for width in kernel_widths(kernel, hidden))
                cmd.extend(["--widths", widths])
            run(cmd)
            run(
                [
                    sys.executable,
                    "02_scripts/rtl_gen.py",
                    "--topology-json",
                    str(topology_json),
                    "--module",
                    block_module,
                    "--out-dir",
                    str(rtl_dir),
                    "--rtl-style",
                    args.rtl_style,
                    "--learn-mode",
                    args.learn_mode,
                ]
            )

            tests = [(f"tb_{block_module}_equiv", False)]
            if not args.skip_learn:
                tests.append((f"tb_{block_module}_learn_equiv", True))
            for tb_module, learn in tests:
                tb_sv = tb_dir / f"{tb_module}.sv"
                cmd = [
                    sys.executable,
                    "02_scripts/tb_gen.py",
                    "--topology-json",
                    str(topology_json),
                    "--module",
                    block_module,
                    "--out-sv",
                    str(tb_sv),
                    "--ticks",
                    str(args.ticks),
                ]
                if learn:
                    cmd.append("--learn")
                run(cmd)
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                    run(
                        [
                            "./02_scripts/run_test.sh",
                            rel(tb_sv),
                            tb_module,
                            "-I" + rel(rtl_dir),
                            rel(rtl_dir / f"{block_module}.sv"),
                        ],
                        env=env,
                    )
            blocks.append((kernel, block_module, load_json(topology_json)))

        engine_sv = rtl_dir / f"{module}.sv"
        write_engine_top(engine_sv, module=module, blocks=blocks)
        final_bits = sum(int(block[2]["networks"]) * max(int(v) for v in block[2]["widths"]) * 14 for block in blocks)  # type: ignore[index]
        total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
        total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
        tb_sv = tb_dir / f"tb_{module}_smoke.sv"
        tb_module = write_engine_smoke_tb(
            tb_sv,
            module=module,
            final_bits=final_bits,
            total_edges=total_edges,
            total_neurons=total_neurons,
        )
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
            rtl_sources = [rel(rtl_dir / f"{block_module}.sv") for _, block_module, _ in blocks]
            run(
                [
                    "./02_scripts/run_test.sh",
                    rel(tb_sv),
                    tb_module,
                    "-I" + rel(rtl_dir),
                    rel(engine_sv),
                    *rtl_sources,
                ],
                env=env,
            )

        openlane_work_dir = args.openlane_work_dir or Path("/tmp") / f"ol_{module}_flow"
        openlane_run_tag = args.openlane_run_tag or f"{module}_route"
        if args.prepare_openlane or args.run_openlane:
            prepare_engine_openlane(
                work_dir=openlane_work_dir,
                module=module,
                rtl_dir=rtl_dir,
                engine_sv=engine_sv,
                block_modules=[block_module for _, block_module, _ in blocks],
                total_neurons=total_neurons,
                total_edges=total_edges,
                clock_period=100.0,
                rtl_style=args.rtl_style,
            )
            print(f"OpenLane work dir: {openlane_work_dir}")
        print()
        print("OpenLane command:")
        print(
            "python3 02_scripts/main_flow.py --engine cartpole --run-openlane"
            + " --rtl-style "
            + args.rtl_style
            + " --openlane-work-dir "
            + str(openlane_work_dir)
            + " --openlane-run-tag "
            + openlane_run_tag
        )
        if args.run_openlane:
            run_openlane_docker(
                work_dir=openlane_work_dir,
                run_tag=openlane_run_tag,
                cpus=args.openlane_cpus,
                memory=args.openlane_memory,
            )

        print()
        print("Main local engine flow complete.")
        print(f"Engine RTL: {engine_sv}")
        print(f"Tests:      {tb_dir}")
        return 0

    topology_json = out_dir / f"{module}_topology.json"
    topology_md = out_dir / f"{module}_topology.md"
    rtl_sv = rtl_dir / f"{module}.sv"

    run(
        [
            sys.executable,
            "02_scripts/manifest.py",
            "--artifact",
            str(artifact),
            "--kernel",
            args.kernel,
            "--degree",
            str(args.degree),
            "--networks",
            str(args.networks),
            "--out-json",
            str(topology_json),
            "--out-md",
            str(topology_md),
        ]
    )
    run(
        [
            sys.executable,
            "02_scripts/rtl_gen.py",
            "--topology-json",
            str(topology_json),
            "--module",
            module,
            "--out-dir",
            str(rtl_dir),
            "--rtl-style",
            args.rtl_style,
            "--learn-mode",
            args.learn_mode,
        ]
    )

    tests = [(f"tb_{module}_equiv", False)]
    if not args.skip_learn:
        tests.append((f"tb_{module}_learn_equiv", True))

    for tb_module, learn in tests:
        tb_sv = tb_dir / f"{tb_module}.sv"
        cmd = [
            sys.executable,
            "02_scripts/tb_gen.py",
            "--topology-json",
            str(topology_json),
            "--module",
            module,
            "--out-sv",
            str(tb_sv),
            "--ticks",
            str(args.ticks),
        ]
        if learn:
            cmd.append("--learn")
        run(cmd)

        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
            run(
                [
                    "./02_scripts/run_test.sh",
                    rel(tb_sv),
                    tb_module,
                    "-I" + rel(rtl_dir),
                    rel(rtl_sv),
                ],
                env=env,
            )

    print()
    print("Main local flow complete.")
    print(f"Topology: {topology_json}")
    print(f"RTL:      {rtl_sv}")
    print(f"Tests:    {tb_dir}")
    if args.run_openlane:
        raise SystemExit("OpenLane/GDS is supported through --engine cartpole.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
