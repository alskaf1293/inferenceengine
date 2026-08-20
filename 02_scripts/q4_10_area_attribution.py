#!/usr/bin/env python3
"""Synthesize Q4.10 PC blocks and summarize what the cells are doing."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SV2V = ROOT / "tools/sv2v-v0.0.13/sv2v-Linux/sv2v"
LIBERTY = Path("/home/gregoryv/.ciel/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib")


WRAPPERS = {
    "core_n8_m1": r"""
module core_n8_m1_area_top (
    input logic clk, rst_n, start_tick, state_reset_i, x_set_en,
    input logic signed [13:0] alpha_q, gamma_q, x_obs_q,
    input logic signed [13:0] theta0, theta1, theta2, theta3, theta4, theta5, theta6, theta7,
    input logic signed [13:0] x0, x1, x2, x3, x4, x5, x6, x7,
    input logic signed [13:0] back0,
    output logic busy_o, done_o, back_vec_valid_o,
    output logic signed [13:0] x_i_q,
    output logic signed [13:0] back_vec0, back_vec1, back_vec2, back_vec3,
    output logic signed [13:0] back_vec4, back_vec5, back_vec6, back_vec7
);
  logic signed [13:0] theta [8];
  logic signed [13:0] x_vec [8];
  logic signed [13:0] back_in [1];
  logic signed [13:0] back_vec [8];
  assign theta[0] = theta0; assign theta[1] = theta1; assign theta[2] = theta2; assign theta[3] = theta3;
  assign theta[4] = theta4; assign theta[5] = theta5; assign theta[6] = theta6; assign theta[7] = theta7;
  assign x_vec[0] = x0; assign x_vec[1] = x1; assign x_vec[2] = x2; assign x_vec[3] = x3;
  assign x_vec[4] = x4; assign x_vec[5] = x5; assign x_vec[6] = x6; assign x_vec[7] = x7;
  assign back_in[0] = back0;
  assign back_vec0 = back_vec[0]; assign back_vec1 = back_vec[1]; assign back_vec2 = back_vec[2]; assign back_vec3 = back_vec[3];
  assign back_vec4 = back_vec[4]; assign back_vec5 = back_vec[5]; assign back_vec6 = back_vec[6]; assign back_vec7 = back_vec[7];
  neuron_core_single_back_q4_10 #(.N(8), .M(1), .ACT_KIND(1)) dut (
    .clk(clk), .rst_n(rst_n), .theta_preset_q(theta), .start_tick(start_tick),
    .state_reset_i(state_reset_i), .busy_o(busy_o), .done_o(done_o),
    .alpha_q(alpha_q), .gamma_q(gamma_q), .x_set_en(x_set_en), .x_obs_q(x_obs_q),
    .x_vec_q(x_vec), .back_in_q(back_in), .x_i_q(x_i_q),
    .back_vec_valid_o(back_vec_valid_o), .back_vec_q(back_vec)
  );
endmodule
""",
    "core_n4_m2": r"""
module core_n4_m2_area_top (
    input logic clk, rst_n, start_tick, state_reset_i, x_set_en,
    input logic signed [13:0] alpha_q, gamma_q, x_obs_q,
    input logic signed [13:0] theta0, theta1, theta2, theta3,
    input logic signed [13:0] x0, x1, x2, x3,
    input logic signed [13:0] back0, back1,
    output logic busy_o, done_o, back_vec_valid_o,
    output logic signed [13:0] x_i_q,
    output logic signed [13:0] back_vec0, back_vec1, back_vec2, back_vec3
);
  logic signed [13:0] theta [4];
  logic signed [13:0] x_vec [4];
  logic signed [13:0] back_in [2];
  logic signed [13:0] back_vec [4];
  assign theta[0] = theta0; assign theta[1] = theta1; assign theta[2] = theta2; assign theta[3] = theta3;
  assign x_vec[0] = x0; assign x_vec[1] = x1; assign x_vec[2] = x2; assign x_vec[3] = x3;
  assign back_in[0] = back0; assign back_in[1] = back1;
  assign back_vec0 = back_vec[0]; assign back_vec1 = back_vec[1]; assign back_vec2 = back_vec[2]; assign back_vec3 = back_vec[3];
  neuron_core_single_back_q4_10 #(.N(4), .M(2), .ACT_KIND(0)) dut (
    .clk(clk), .rst_n(rst_n), .theta_preset_q(theta), .start_tick(start_tick),
    .state_reset_i(state_reset_i), .busy_o(busy_o), .done_o(done_o),
    .alpha_q(alpha_q), .gamma_q(gamma_q), .x_set_en(x_set_en), .x_obs_q(x_obs_q),
    .x_vec_q(x_vec), .back_in_q(back_in), .x_i_q(x_i_q),
    .back_vec_valid_o(back_vec_valid_o), .back_vec_q(back_vec)
  );
endmodule
""",
    "lite_core_n4_m2": r"""
module lite_core_n4_m2_area_top (
    input logic clk, rst_n, start_tick, state_reset_i, x_set_en,
    input logic signed [13:0] alpha_q, gamma_q, x_obs_q,
    input logic signed [13:0] theta0, theta1, theta2, theta3,
    input logic signed [13:0] x0, x1, x2, x3,
    input logic signed [13:0] back0, back1,
    output logic busy_o, done_o, back_vec_valid_o,
    output logic signed [13:0] x_i_q,
    output logic signed [13:0] back_vec0, back_vec1, back_vec2, back_vec3
);
  logic signed [13:0] theta [4];
  logic signed [13:0] x_vec [4];
  logic signed [13:0] back_in [2];
  logic signed [13:0] back_vec [4];
  assign theta[0] = theta0; assign theta[1] = theta1; assign theta[2] = theta2; assign theta[3] = theta3;
  assign x_vec[0] = x0; assign x_vec[1] = x1; assign x_vec[2] = x2; assign x_vec[3] = x3;
  assign back_in[0] = back0; assign back_in[1] = back1;
  assign back_vec0 = back_vec[0]; assign back_vec1 = back_vec[1]; assign back_vec2 = back_vec[2]; assign back_vec3 = back_vec[3];
  neuron_core_single_back_q4_10_lite #(.N(4), .M(2), .ACT_KIND(0)) dut (
    .clk(clk), .rst_n(rst_n), .theta_preset_q(theta), .start_tick(start_tick),
    .state_reset_i(state_reset_i), .busy_o(busy_o), .done_o(done_o),
    .alpha_q(alpha_q), .gamma_q(gamma_q), .x_set_en(x_set_en), .x_obs_q(x_obs_q),
    .x_vec_q(x_vec), .back_in_q(back_in), .x_i_q(x_i_q),
    .back_vec_valid_o(back_vec_valid_o), .back_vec_q(back_vec)
  );
endmodule
""",
    "lite_nosat_core_n4_m2": r"""
module lite_nosat_core_n4_m2_area_top (
    input logic clk, rst_n, start_tick, state_reset_i, x_set_en,
    input logic signed [13:0] alpha_q, gamma_q, x_obs_q,
    input logic signed [13:0] theta0, theta1, theta2, theta3,
    input logic signed [13:0] x0, x1, x2, x3,
    input logic signed [13:0] back0, back1,
    output logic busy_o, done_o, back_vec_valid_o,
    output logic signed [13:0] x_i_q,
    output logic signed [13:0] back_vec0, back_vec1, back_vec2, back_vec3
);
  logic signed [13:0] theta [4];
  logic signed [13:0] x_vec [4];
  logic signed [13:0] back_in [2];
  logic signed [13:0] back_vec [4];
  assign theta[0] = theta0; assign theta[1] = theta1; assign theta[2] = theta2; assign theta[3] = theta3;
  assign x_vec[0] = x0; assign x_vec[1] = x1; assign x_vec[2] = x2; assign x_vec[3] = x3;
  assign back_in[0] = back0; assign back_in[1] = back1;
  assign back_vec0 = back_vec[0]; assign back_vec1 = back_vec[1]; assign back_vec2 = back_vec[2]; assign back_vec3 = back_vec[3];
  neuron_core_single_back_q4_10_lite #(.N(4), .M(2), .ACT_KIND(0), .SATURATING(1'b0)) dut (
    .clk(clk), .rst_n(rst_n), .theta_preset_q(theta), .start_tick(start_tick),
    .state_reset_i(state_reset_i), .busy_o(busy_o), .done_o(done_o),
    .alpha_q(alpha_q), .gamma_q(gamma_q), .x_set_en(x_set_en), .x_obs_q(x_obs_q),
    .x_vec_q(x_vec), .back_in_q(back_in), .x_i_q(x_i_q),
    .back_vec_valid_o(back_vec_valid_o), .back_vec_q(back_vec)
  );
endmodule
""",
    "fixed_core_n4_m2": r"""
module fixed_core_n4_m2_area_top (
    input logic clk, rst_n, start_tick, state_reset_i, x_set_en,
    input logic signed [13:0] alpha_q, gamma_q, x_obs_q,
    input logic signed [13:0] theta0, theta1, theta2, theta3,
    input logic signed [13:0] x0, x1, x2, x3,
    input logic signed [13:0] back0, back1,
    output logic busy_o, done_o, back_vec_valid_o,
    output logic signed [13:0] x_i_q,
    output logic signed [13:0] back_vec0, back_vec1, back_vec2, back_vec3
);
  logic signed [13:0] theta [4];
  logic signed [13:0] x_vec [4];
  logic signed [13:0] back_in [2];
  logic signed [13:0] back_vec [4];
  assign theta[0] = theta0; assign theta[1] = theta1; assign theta[2] = theta2; assign theta[3] = theta3;
  assign x_vec[0] = x0; assign x_vec[1] = x1; assign x_vec[2] = x2; assign x_vec[3] = x3;
  assign back_in[0] = back0; assign back_in[1] = back1;
  assign back_vec0 = back_vec[0]; assign back_vec1 = back_vec[1]; assign back_vec2 = back_vec[2]; assign back_vec3 = back_vec[3];
  neuron_core_q4_10_fixed_n4_m2_linear dut (
    .clk(clk), .rst_n(rst_n), .theta_preset_q(theta), .start_tick(start_tick),
    .state_reset_i(state_reset_i), .busy_o(busy_o), .done_o(done_o),
    .alpha_q(alpha_q), .gamma_q(gamma_q), .x_set_en(x_set_en), .x_obs_q(x_obs_q),
    .x_vec_q(x_vec), .back_in_q(back_in), .x_i_q(x_i_q),
    .back_vec_valid_o(back_vec_valid_o), .back_vec_q(back_vec)
  );
endmodule
""",
    "tile_k2_n8_m1": r"""
module tile_k2_n8_m1_area_top (
    input logic clk, rst_n, enable_i, state_reset_i,
    input logic signed [13:0] alpha_q, gamma_q,
    input logic sensory_valid_i, input logic [2:0] sensory_addr_i, input logic signed [13:0] sensory_q_i,
    input logic back_valid_i, input logic [0:0] back_addr_i, input logic signed [13:0] back_q_i,
    input logic clamp_valid_i, input logic [0:0] clamp_addr_i, input logic signed [13:0] clamp_q_i,
    output logic tile_busy_o, tile_tick_o, action_valid_o,
    output logic [0:0] active_neuron_o,
    output logic signed [13:0] action_q_o,
    output logic signed [13:0] debug_x_q_o, debug_back_q_o, debug_backvec_q_o
);
  localparam logic signed [13:0] THETA_INIT [0:1][0:7] = '{default: '{default: 14'sd0}};
  localparam logic signed [13:0] BIAS_INIT [0:1] = '{default: 14'sd0};
  pc_tile_q4_10 #(.K(2), .N(8), .M(1), .ACT_KIND(1), .THETA_INIT_Q(THETA_INIT), .BIAS_INIT_Q(BIAS_INIT)) dut (
    .clk(clk), .rst_n(rst_n), .enable_i(enable_i), .state_reset_i(state_reset_i),
    .alpha_q(alpha_q), .gamma_q(gamma_q),
    .sensory_valid_i(sensory_valid_i), .sensory_addr_i(sensory_addr_i), .sensory_q_i(sensory_q_i),
    .back_valid_i(back_valid_i), .back_addr_i(back_addr_i), .back_q_i(back_q_i),
    .clamp_valid_i(clamp_valid_i), .clamp_addr_i(clamp_addr_i), .clamp_q_i(clamp_q_i),
    .tile_busy_o(tile_busy_o), .tile_tick_o(tile_tick_o), .active_neuron_o(active_neuron_o),
    .action_q_o(action_q_o), .action_valid_o(action_valid_o),
    .debug_read_en_i(1'b1), .debug_x_addr_i(sensory_addr_i), .debug_back_addr_i(back_addr_i),
    .debug_backvec_addr_i(sensory_addr_i), .debug_x_q_o(debug_x_q_o),
    .debug_back_q_o(debug_back_q_o), .debug_backvec_q_o(debug_backvec_q_o)
  );
endmodule
""",
}


def classify(cell_type: str) -> str:
    name = cell_type.replace("sky130_fd_sc_hd__", "")
    if name.startswith("$_DFF") or name.startswith(("df", "edf", "sdfr", "dfr")) or "df" in name:
        return "registers"
    if name.startswith(("fa", "ha", "maj", "xor", "xnor")) or "add" in name:
        return "adder_arithmetic"
    if name.startswith(("mux", "a21", "a22", "o21", "o22", "and", "or", "nand", "nor", "inv", "buf", "conb")):
        return "control_mux_logic"
    if name.startswith(("clkinv", "clkbuf", "clk")):
        return "clock"
    if name.startswith(("tap", "decap", "diode", "fill")):
        return "physical_only"
    return "other_logic"


def run(cmd: list[str], *, cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def synth(name: str, wrapper: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper_sv = out_dir / f"{name}.sv"
    raw_v = out_dir / f"{name}.raw.v"
    json_out = out_dir / f"{name}.json"
    log_out = out_dir / f"{name}.yosys.log"
    wrapper_sv.write_text(wrapper, encoding="ascii")
    run(
        [
            str(SV2V),
            "--top",
            f"{name}_area_top",
            "03_rtl/core/nc_neuralcomputer_q4_10.sv",
            "03_rtl/core/nc_neuralcomputer_q4_10_lite.sv",
            "03_rtl/core/nc_neuralcomputer_q4_10_fixed_n4_m2.sv",
            "03_rtl/core/pc_tile_q4_10.sv",
            str(wrapper_sv),
            "-w",
            str(raw_v),
        ],
        cwd=ROOT,
    )
    yosys_cmd = (
        f"read_verilog {raw_v}; "
        f"hierarchy -top {name}_area_top; "
        "proc; opt; memory; opt; fsm; opt; flatten; opt; techmap; opt; "
        f"abc -liberty {LIBERTY}; "
        f"stat -liberty {LIBERTY}; "
        f"write_json {json_out}"
    )
    with log_out.open("w", encoding="utf-8") as handle:
        subprocess.run(["yosys", "-p", yosys_cmd], cwd=ROOT, check=True, stdout=handle, stderr=subprocess.STDOUT)
    data = json.loads(json_out.read_text(encoding="utf-8"))
    top = data["modules"][f"{name}_area_top"]
    cell_types = Counter(cell["type"] for cell in top.get("cells", {}).values())
    categories = Counter()
    for cell_type, count in cell_types.items():
        categories[classify(cell_type)] += count
    area = None
    text = log_out.read_text(encoding="utf-8", errors="ignore")
    for match in re.finditer(r"Chip area for module '\\?[^']+':\s+([0-9.]+)", text):
        area = float(match.group(1))
    return {
        "name": name,
        "cell_count": sum(cell_types.values()),
        "area_um2": area,
        "categories": dict(categories),
        "top_cell_types": cell_types.most_common(40),
        "log": str(log_out),
        "json": str(json_out),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/synth/q4_10_area_attribution")
    args = parser.parse_args()
    results = [synth(name, wrapper, args.out_dir) for name, wrapper in WRAPPERS.items()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
    lines = ["# Q4.10 Area Attribution", ""]
    for result in results:
        lines.append(f"## {result['name']}")
        lines.append("")
        lines.append(f"- cells: {result['cell_count']}")
        lines.append(f"- area_um2: {result['area_um2']}")
        lines.append("- categories:")
        for category, count in sorted(result["categories"].items(), key=lambda item: item[1], reverse=True):
            lines.append(f"  - {category}: {count}")
        lines.append("- top cell types:")
        for cell_type, count in result["top_cell_types"][:15]:
            lines.append(f"  - {cell_type}: {count}")
        lines.append("")
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="ascii")
    print(args.out_dir / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
