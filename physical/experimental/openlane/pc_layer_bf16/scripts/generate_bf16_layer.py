#!/usr/bin/env python3
"""Generate a standalone BF16 PC layer OpenLane work directory.

This is the CartPole-facing successor to the older float32 `pc_layer_k3_n3_m3`
macro recipe.  It keeps the full PC layer contract at the macro boundary:
x observations/state, downward back input, KxN back matrix, NxK transpose, and
runtime theta/alpha/gamma inputs.  The generated layer is then lowered with
sv2v so OpenLane sees Verilog-2005.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_SV2V = ROOT / "tools" / "sv2v-v0.0.13" / "sv2v-Linux" / "sv2v"
sys.path.insert(0, str(ROOT / "02_scripts"))

from tapeout.sv2v_yosys import rewrite  # noqa: E402


def bits(width: int) -> str:
    return f"[{width - 1}:0]" if width > 1 else ""


def emit_slice(name: str, index: int) -> str:
    return f"{name}[{32 * index + 31}:{32 * index}]"


def emit_wrapper(module: str, k: int, n: int, m: int, runtime_theta: bool) -> str:
    back_in_words = max(m * k, 1)
    lines: list[str] = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "import bf16_pkg::*;",
        "",
        f"module {module} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    input wire [31:0] alpha_ieee,",
        "    input wire [31:0] gamma_ieee,",
        f"    input wire [{k - 1}:0] x_set_en_vec,",
        f"    input wire [{32 * k - 1}:0] x_obs_flat,",
        f"    input wire [{32 * n - 1}:0] x_up_flat,",
        f"    input wire [{32 * back_in_words - 1}:0] back_from_down_flat,",
    ]
    if runtime_theta:
        lines.append(f"    input wire [{32 * k * n - 1}:0] theta_flat,")
    lines.extend([
        "    output wire busy_o,",
        "    output wire done_o,",
        "    output wire back_up_valid_o,",
        f"    output wire [{32 * k - 1}:0] x_state_flat,",
        f"    output wire [{32 * k * n - 1}:0] back_matrix_kn_flat,",
        f"    output wire [{32 * k * n - 1}:0] back_matrix_nk_flat",
        ");",
        "",
        f"    wire [{k - 1}:0] busy_vec;",
        f"    wire [{k - 1}:0] done_vec;",
        f"    wire [{k - 1}:0] back_valid_vec;",
        "",
        "    reg start_q;",
        "    wire start_edge = start_tick & ~start_q;",
        "",
        "    always @(posedge clk or negedge rst_n) begin",
        "        if (!rst_n) start_q <= 1'b0;",
        "        else start_q <= start_tick;",
        "    end",
        "",
        f"    reg [{k - 1}:0] done_latched;",
        "    always @(posedge clk or negedge rst_n) begin",
        f"        if (!rst_n) done_latched <= {k}'b0;",
        f"        else if (start_edge) done_latched <= {k}'b0;",
        "        else done_latched <= done_latched | done_vec;",
        "    end",
        "",
        "    reg done_all_q;",
        "    wire done_all_now = &done_latched;",
        "    always @(posedge clk or negedge rst_n) begin",
        "        if (!rst_n) done_all_q <= 1'b0;",
        "        else done_all_q <= done_all_now;",
        "    end",
        "",
        f"    reg [{k - 1}:0] back_valid_latched;",
        "    always @(posedge clk or negedge rst_n) begin",
        f"        if (!rst_n) back_valid_latched <= {k}'b0;",
        f"        else if (start_edge) back_valid_latched <= {k}'b0;",
        "        else back_valid_latched <= back_valid_latched | back_valid_vec;",
        "    end",
        "",
        "    assign busy_o = |busy_vec;",
        "    assign done_o = done_all_now & ~done_all_q;",
        "    assign back_up_valid_o = &back_valid_latched;",
        "",
    ])

    for i in range(k):
        lines.extend(
            [
                f"    wire [31:0] theta_{i} [{n}];",
                f"    wire [31:0] x_vec_{i} [{n}];",
                f"    wire [31:0] back_in_{i} [{max(m, 1)}];",
                f"    wire [31:0] back_vec_{i} [{n}];",
            ]
        )
    lines.append("")

    for i in range(k):
        for j in range(n):
            if runtime_theta:
                theta_expr = emit_slice("theta_flat", i * n + j)
            else:
                theta_expr = f"32'h3A8{(i * n + j) & 0xFFF:03X}00"
            lines.append(f"    assign theta_{i}[{j}] = {theta_expr};")
            lines.append(f"    assign x_vec_{i}[{j}] = {emit_slice('x_up_flat', j)};")
        if m == 0:
            lines.append(f"    assign back_in_{i}[0] = 32'h00000000;")
        else:
            for r in range(m):
                lines.append(
                    f"    assign back_in_{i}[{r}] = {emit_slice('back_from_down_flat', r * k + i)};"
                )
        lines.append("")

    for i in range(k):
        lines.extend(
            [
                "    neuron_core_single_back_bf16 #(",
                "        .CLAMP_HARD(1'b0),",
                "        .ACT_KIND(1),",
                f"        .N({n}),",
                f"        .M({max(m, 1)})",
                f"    ) u_core{i} (",
                "        .clk(clk),",
                "        .rst_n(rst_n),",
                f"        .theta_preset_ieee(theta_{i}),",
                "        .start_tick(start_tick),",
                "        .state_reset_i(state_reset_i),",
                f"        .busy_o(busy_vec[{i}]),",
                f"        .done_o(done_vec[{i}]),",
                "        .alpha_ieee(alpha_ieee),",
                "        .gamma_ieee(gamma_ieee),",
                f"        .x_set_en(x_set_en_vec[{i}]),",
                f"        .x_obs_ieee({emit_slice('x_obs_flat', i)}),",
                f"        .x_vec_ieee(x_vec_{i}),",
                f"        .back_in_ieee(back_in_{i}),",
                f"        .x_i_ieee({emit_slice('x_state_flat', i)}),",
                f"        .back_vec_valid_o(back_valid_vec[{i}]),",
                f"        .back_vec_ieee(back_vec_{i})",
                "    );",
                "",
            ]
        )

    for i in range(k):
        for j in range(n):
            lines.append(
                f"    assign {emit_slice('back_matrix_kn_flat', i * n + j)} = back_vec_{i}[{j}];"
            )
    lines.append("")
    for j in range(n):
        for i in range(k):
            lines.append(
                f"    assign {emit_slice('back_matrix_nk_flat', j * k + i)} = back_vec_{i}[{j}];"
            )

    lines.extend(["endmodule", "", "`default_nettype wire", ""])
    return "\n".join(lines)


def emit_stream_adapter_concrete(module: str, k: int, n: int, m: int, act: int) -> str:
    src = (ROOT / "03_rtl/pc_layer_bf16_stream_adapter.sv").read_text(encoding="ascii")
    start = src.index("module pc_layer_bf16_stream_adapter #(")
    end = src.index("\nendmodule", start) + len("\nendmodule")
    body = src[start:end]
    port_start = body.index(") (\n", body.index("parameter logic [31:0] X_INIT_IEEE_THIS_LAYER"))
    body = f"module {module} (\n" + body[port_start + len(") (\n") :]
    insert_at = body.index(");\n") + len(");\n")
    concrete_params = f"""
  localparam int K = {k};
  localparam int N = {n};
  localparam int M = {max(m, 1)};
  localparam bit CLAMP_HARD_THIS_LAYER = 1'b1;
  localparam int ACT_THIS_LAYER = {act};
  localparam logic [31:0] THETA_PRESET_IEEE_PER_NEURON [K][N] = '{{default:'{{default:32'h0000_0000}}}};
  localparam logic [31:0] X_INIT_IEEE_THIS_LAYER = 32'h3A83126F;
"""
    body = body[:insert_at] + concrete_params + body[insert_at:]
    body = body.replace(".K(K),", f".K({k}),")
    body = body.replace(".N(N),", f".N({n}),")
    body = body.replace(".M(M),", f".M({max(m, 1)}),")
    body = body.replace(".CLAMP_HARD_THIS_LAYER(CLAMP_HARD_THIS_LAYER),", ".CLAMP_HARD_THIS_LAYER(1'b1),")
    body = body.replace(".ACT_THIS_LAYER(ACT_THIS_LAYER),", f".ACT_THIS_LAYER({act}),")
    return body + "\n\n`default_nettype wire\n"


def emit_stream_wrapper(module: str, adapter_module: str) -> str:
    lines: list[str] = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "import bf16_pkg::*;",
        "",
        f"module {module} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire cmd_valid_i,",
        "    output wire cmd_ready_o,",
        "    input wire [3:0] cmd_op_i,",
        "    input wire [15:0] cmd_ticks_i,",
        "    input wire cmd_reset_state_i,",
        "    input wire cmd_clamp_top_i,",
        "    input wire cmd_clamp_bottom_i,",
        "    input wire [31:0] cmd_alpha_ieee_i,",
        "    input wire [31:0] cmd_gamma_ieee_i,",
        "    output wire busy_o,",
        "    output wire done_o,",
        "    input wire in_valid_i,",
        "    output wire in_ready_o,",
        "    input wire [3:0] in_kind_i,",
        "    input wire [15:0] in_index_i,",
        "    input wire [31:0] in_data_ieee_i,",
        "    output wire out_valid_o,",
        "    input wire out_ready_i,",
        "    output wire [3:0] out_kind_o,",
        "    output wire [15:0] out_index_o,",
        "    output wire [31:0] out_data_ieee_o",
        ");",
        "",
        f"    {adapter_module} u_stream (",
        "        .clk(clk),",
        "        .rst_n(rst_n),",
        "        .cmd_valid_i(cmd_valid_i),",
        "        .cmd_ready_o(cmd_ready_o),",
        "        .cmd_op_i(cmd_op_i),",
        "        .cmd_ticks_i(cmd_ticks_i),",
        "        .cmd_reset_state_i(cmd_reset_state_i),",
        "        .cmd_clamp_top_i(cmd_clamp_top_i),",
        "        .cmd_clamp_bottom_i(cmd_clamp_bottom_i),",
        "        .cmd_alpha_ieee_i(cmd_alpha_ieee_i),",
        "        .cmd_gamma_ieee_i(cmd_gamma_ieee_i),",
        "        .busy_o(busy_o),",
        "        .done_o(done_o),",
        "        .in_valid_i(in_valid_i),",
        "        .in_ready_o(in_ready_o),",
        "        .in_kind_i(in_kind_i),",
        "        .in_index_i(in_index_i),",
        "        .in_data_ieee_i(in_data_ieee_i),",
        "        .out_valid_o(out_valid_o),",
        "        .out_ready_i(out_ready_i),",
        "        .out_kind_o(out_kind_o),",
        "        .out_index_o(out_index_o),",
        "        .out_data_ieee_o(out_data_ieee_o)",
        "    );",
        "",
        "    wire _unused = &{1'b0, VPWR, VGND};",
        "endmodule",
        "",
        "`default_nettype wire",
        "",
    ]
    return "\n".join(lines)


def write_pin_order(path: Path, k: int, n: int, m: int, runtime_theta: bool) -> None:
    east_pins = ["back_from_down_flat.*"]
    if runtime_theta:
        east_pins.append("theta_flat.*")
    groups = [
        ("#S", ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_ieee.*", "gamma_ieee.*"]),
        ("#W", ["x_set_en_vec.*", "x_obs_flat.*", "x_up_flat.*"]),
        ("#E", east_pins),
        ("#N", ["busy_o", "done_o", "back_up_valid_o", "x_state_flat.*", "back_matrix_kn_flat.*", "back_matrix_nk_flat.*"]),
    ]
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def write_stream_pin_order(path: Path) -> None:
    groups = [
        (
            "#S",
            [
                "VPWR",
                "VGND",
                "clk",
                "rst_n",
                "cmd_valid_i",
                "cmd_ready_o",
                "cmd_op_i.*",
                "cmd_ticks_i.*",
                "cmd_reset_state_i",
                "cmd_clamp_top_i",
                "cmd_clamp_bottom_i",
            ],
        ),
        ("#W", ["cmd_alpha_ieee_i.*", "cmd_gamma_ieee_i.*", "in_valid_i", "in_ready_o", "in_kind_i.*", "in_index_i.*", "in_data_ieee_i.*"]),
        ("#E", ["out_valid_o", "out_ready_i", "out_kind_o.*", "out_index_o.*", "out_data_ieee_o.*"]),
        ("#N", ["busy_o", "done_o"]),
    ]
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def estimate_floorplan(k: int, n: int, m: int, stream_adapter: bool = False) -> tuple[str, str, float]:
    # Use the old wide-layer recipe as the floorplan floor, then scale with
    # arithmetic/interface size.  This is intentionally roomy for first proof.
    scale = max(1.0, (k * (n + max(m, 1))) / 18.0)
    width = int(math.ceil(10400 * math.sqrt(scale) / 100.0) * 100)
    height = int(math.ceil(3400 * math.sqrt(scale) / 100.0) * 100)
    width = max(width, 10400)
    height = max(height, 3400)
    density = 0.08 if not stream_adapter else 0.06
    return f"0 0 {width} {height}", f"100 100 {width - 100} {height - 100}", density


def run_sv2v(sv2v: Path, top: str, srcs: list[Path], out: Path, defines: list[str]) -> None:
    cmd = [str(sv2v), f"--top={top}"]
    for define in defines:
        cmd.append(f"-D{define}")
    cmd.extend(str(src) for src in srcs)
    with out.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sv2v-bin", type=Path, default=DEFAULT_SV2V)
    parser.add_argument("--clock-period", type=float, default=100.0)
    parser.add_argument("--die-area")
    parser.add_argument("--core-area")
    parser.add_argument("--pl-target-density", type=float)
    parser.add_argument("--grt-adjustment", type=float, default=0.20)
    parser.add_argument("--drt-opt-iters", type=int, default=16)
    parser.add_argument("--grt-repair-antennas", action="store_true")
    parser.add_argument(
        "--stream-adapter",
        action="store_true",
        help="Generate the bounded-stream pc_layer_bf16_stream_adapter macro boundary instead of the old full-interface layer boundary.",
    )
    parser.add_argument("--act-kind", type=int, default=1)
    parser.add_argument(
        "--runtime-theta",
        action="store_true",
        help="Expose theta presets as macro inputs. Default fixes theta presets at the boundary for tapeout-style CartPole layers.",
    )
    parser.add_argument(
        "--bf16-sync-reset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compile BF16 layer flops with synchronous reset. This avoids OpenLane-unmapped async-load flops.",
    )
    args = parser.parse_args()

    if args.k <= 0 or args.n <= 0 or args.m < 0:
        raise SystemExit("expected k>0, n>0, m>=0")

    module = (
        f"pc_layer_bf16_stream_k{args.k}_n{args.n}_m{args.m}"
        if args.stream_adapter
        else f"pc_layer_bf16_k{args.k}_n{args.n}_m{args.m}"
    )
    src_dir = args.work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    wrapper_sv = src_dir / f"{module}.sv"
    if args.stream_adapter:
        adapter_module = f"{module}_adapter_concrete"
        concrete_adapter_sv = src_dir / f"{adapter_module}.sv"
        concrete_adapter_sv.write_text(
            emit_stream_adapter_concrete(adapter_module, args.k, args.n, args.m, args.act_kind),
            encoding="ascii",
        )
        wrapper_sv.write_text(emit_stream_wrapper(module, adapter_module), encoding="ascii")
    else:
        wrapper_sv.write_text(emit_wrapper(module, args.k, args.n, args.m, args.runtime_theta), encoding="ascii")

    raw_v = src_dir / f"{module}.sv2v.raw.v"
    lowered_v = src_dir / f"{module}.sv2v.yosys.v"
    srcs = [ROOT / "03_rtl/bf16_arith.sv", ROOT / "03_rtl/nc_neuralcomputer_bf16.sv"]
    if args.stream_adapter:
        srcs.append(concrete_adapter_sv)
    srcs.append(wrapper_sv)
    run_sv2v(
        args.sv2v_bin,
        module,
        srcs,
        raw_v,
        ["BF16_SYNC_RESET"] if args.bf16_sync_reset else [],
    )
    lowered, rewrites = rewrite(raw_v.read_text(encoding="utf-8"))
    lowered_v.write_text(lowered, encoding="utf-8")

    pin_order = args.work_dir / "pin_order.cfg"
    if args.stream_adapter:
        write_stream_pin_order(pin_order)
    else:
        write_pin_order(pin_order, args.k, args.n, args.m, args.runtime_theta)

    die_area, core_area, density = estimate_floorplan(args.k, args.n, args.m, args.stream_adapter)
    config = {
        "DESIGN_NAME": module,
        "VERILOG_FILES": [str(lowered_v)],
        "CLOCK_PORT": "clk",
        "CLOCK_PERIOD": args.clock_period,
        "FP_PIN_ORDER_CFG": str(pin_order),
        "FP_SIZING": "absolute",
        "DIE_AREA": args.die_area or die_area,
        "CORE_AREA": args.core_area or core_area,
        "FP_CORE_UTIL": 5,
        "PL_TARGET_DENSITY": args.pl_target_density if args.pl_target_density is not None else density,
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
        "RT_MIN_LAYER": "li1",
        "DRT_MAX_LAYER": "met5",
        "DRT_MIN_LAYER": "li1",
        "DRT_OPT_ITERS": args.drt_opt_iters,
        "GRT_ALLOW_CONGESTION": True,
        "GRT_ADJUSTMENT": args.grt_adjustment,
        "GRT_REPAIR_ANTENNAS": args.grt_repair_antennas,
        "SYNTH_DEFINES": ["BF16_SYNC_RESET"] if args.bf16_sync_reset else [],
        "GRT_ANT_ITERS": 3,
        "GRT_MAX_DIODE_INS_ITERS": 3,
        "RUN_HEURISTIC_DIODE_INSERTION": False,
        "DIODE_ON_PORTS": "none",
        "RUN_FILL_INSERTION": False,
        "ROUTING_CORES": 1,
    }
    (args.work_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    (args.work_dir / "manifest.json").write_text(
        json.dumps(
            {
                "design_name": module,
                "k": args.k,
                "n": args.n,
                "m": args.m,
                "wrapper_sv": str(wrapper_sv),
                "concrete_adapter_sv": str(concrete_adapter_sv) if args.stream_adapter else None,
                "lowered_verilog": str(lowered_v),
                "rewritten_assignment_patterns": rewrites,
                "bf16_sync_reset": args.bf16_sync_reset,
                "runtime_theta": args.runtime_theta,
                "stream_adapter": args.stream_adapter,
                "act_kind": args.act_kind,
                "status": "prepared",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )
    print(args.work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
