// ======================================================================
// tb_mortality_clean_reset.sv
//
// Proves the reset contract:
//   rst_n          = mortality / birth reset, reloads local synapses
//   reset_state_i  = activity/scratch reset, preserves learned synapses
//   learn ticks    = mutate resident synapses in-place
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_mortality_clean_reset;
  `include "03_rtl/tb/common/tb_logger.sv"

  localparam int NUM_LAYERS = 3;
  localparam int K0 = 2;
  localparam int K1 = 3;
  localparam int K2 = 2;
  localparam int MAX_K = 8;
  localparam int TICK_COUNT_W = 16;
  localparam int K_LUT[NUM_LAYERS] = '{K0, K1, K2};
  localparam act_kind_e ACT_LUT[NUM_LAYERS] = '{ACT_LINEAR, ACT_LINEAR, ACT_LINEAR};

  localparam logic [31:0] THETA_L0_LOCAL [0:K0-1][0:K1-1] = '{
    '{32'h3DCC_CCCD, 32'h3E4C_CCCD, 32'hBE19_999A},
    '{32'hBE4C_CCCD, 32'h3E19_999A, 32'h3DCC_CCCD}
  };
  localparam logic [31:0] THETA_L1_LOCAL [0:K1-1][0:K2-1] = '{
    '{32'h3E99_999A, 32'hBE4C_CCCD},
    '{32'h3E4C_CCCD, 32'h3E99_999A},
    '{32'hBE19_999A, 32'h3DCC_CCCD}
  };

  logic clk, rst_n;
  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  function automatic [31:0] f2b(input real r);
    f2b = real_to_f32(r);
  endfunction

  function automatic real b2f(input [31:0] b);
    int unsigned u;
    u = b;
    return f32_to_real(u);
  endfunction

  function automatic real absr(input real x);
    return (x < 0.0) ? -x : x;
  endfunction

  logic start_i, busy_o, done_o;
  logic [TICK_COUNT_W-1:0] tick_count_i;
  logic [31:0] alpha_ieee_i, gamma_ieee_i;
  logic clamp_top_i, clamp_bottom_i, reset_state_i;
  logic [32*MAX_K-1:0] top_obs_flat_i, bottom_obs_flat_i;
  logic [32*MAX_K-1:0] bottom_state_flat_o;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] x_state_flat_all_o;

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS),
    .MAX_K(MAX_K),
    .K_LUT(K_LUT),
    .M0(0),
    .ACT_LUT(ACT_LUT),
    .THETA_L0_PARAM(THETA_L0_LOCAL),
    .THETA_L1_PARAM(THETA_L1_LOCAL),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .start_i(start_i),
    .tick_count_i(tick_count_i),
    .alpha_ieee_i(alpha_ieee_i),
    .gamma_ieee_i(gamma_ieee_i),
    .clamp_top_i(clamp_top_i),
    .clamp_bottom_i(clamp_bottom_i),
    .reset_state_i(reset_state_i),
    .top_obs_flat_i(top_obs_flat_i),
    .bottom_obs_flat_i(bottom_obs_flat_i),
    .busy_o(busy_o),
    .done_o(done_o),
    .bottom_state_flat_o(bottom_state_flat_o),
    .x_state_flat_all_o(x_state_flat_all_o)
  );

  task automatic birth_reset();
    rst_n = 1'b0;
    start_i = 1'b0;
    tick_count_i = '0;
    alpha_ieee_i = f2b(0.0);
    gamma_ieee_i = f2b(0.1);
    clamp_top_i = 1'b0;
    clamp_bottom_i = 1'b0;
    reset_state_i = 1'b0;
    top_obs_flat_i = '0;
    bottom_obs_flat_i = '0;
    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (5) @(posedge clk);
  endtask

  task automatic pack2(input real top0, input real top1, input real bottom0, input real bottom1);
    top_obs_flat_i = '0;
    bottom_obs_flat_i = '0;
    top_obs_flat_i[32*0 +: 32] = f2b(top0);
    top_obs_flat_i[32*1 +: 32] = f2b(top1);
    bottom_obs_flat_i[32*0 +: 32] = f2b(bottom0);
    bottom_obs_flat_i[32*1 +: 32] = f2b(bottom1);
  endtask

  task automatic run_op(input string name,
                        input int ticks,
                        input real alpha_r,
                        input real gamma_r,
                        input bit clamp_top,
                        input bit clamp_bottom,
                        input bit state_reset,
                        input real top0,
                        input real top1,
                        input real bottom0,
                        input real bottom1,
                        output real out0,
                        output real out1);
    int guard;
    pack2(top0, top1, bottom0, bottom1);
    tick_count_i = ticks[TICK_COUNT_W-1:0];
    alpha_ieee_i = f2b(alpha_r);
    gamma_ieee_i = f2b(gamma_r);
    clamp_top_i = clamp_top;
    clamp_bottom_i = clamp_bottom;
    reset_state_i = state_reset;

    @(posedge clk) start_i = 1'b1;
    @(posedge clk) start_i = 1'b0;

    guard = 0;
    while (!done_o) begin
      @(posedge clk);
      guard++;
      if (guard > 65536) $fatal(1, "[TB] op '%s' deadlocked", name);
    end
    out0 = b2f(bottom_state_flat_o[32*0 +: 32]);
    out1 = b2f(bottom_state_flat_o[32*1 +: 32]);
    csv_row($sformatf("%s,%0.9f,%0.9f", name, out0, out1));
    @(posedge clk);
  endtask

  initial begin
    string csv_path;
    real birth0, birth1;
    real learned0, learned1;
    real learned_after_state0, learned_after_state1;
    real reborn0, reborn1;
    real scratch0, scratch1;
    real diff_learned, diff_state, diff_reborn;

    csv_path = "runs/mortality_clean_reset.csv";
    void'($value$plusargs("CSV=%s", csv_path));
    csv_open(csv_path, "phase,out_0,out_1");

    birth_reset();
    run_op("birth_query", 8, 0.0, 0.1, 1'b1, 1'b0, 1'b1, 0.25, -0.5, 0.0, 0.0, birth0, birth1);
    run_op("learn", 8, 0.08, 0.1, 1'b1, 1'b1, 1'b0, 0.25, -0.5, 0.6, -0.35, scratch0, scratch1);
    run_op("learned_query_after_state_reset", 8, 0.0, 0.1, 1'b1, 1'b0, 1'b1, 0.25, -0.5, 0.0, 0.0, learned0, learned1);
    run_op("second_state_reset_query", 8, 0.0, 0.1, 1'b1, 1'b0, 1'b1, 0.25, -0.5, 0.0, 0.0, learned_after_state0, learned_after_state1);

    birth_reset();
    run_op("reborn_query", 8, 0.0, 0.1, 1'b1, 1'b0, 1'b1, 0.25, -0.5, 0.0, 0.0, reborn0, reborn1);

    diff_learned = absr(learned0 - birth0) + absr(learned1 - birth1);
    diff_state = absr(learned_after_state0 - learned0) + absr(learned_after_state1 - learned1);
    diff_reborn = absr(reborn0 - birth0) + absr(reborn1 - birth1);

    if (diff_learned <= 1.0e-3) begin
      $fatal(1, "[TB] learn op did not produce a persistent behavior change: diff=%0.9f", diff_learned);
    end
    if (diff_state > 1.0e-5) begin
      $fatal(1, "[TB] state reset changed learned synapses: diff=%0.9f", diff_state);
    end
    if (diff_reborn > 1.0e-5) begin
      $fatal(1, "[TB] mortality reset did not restore birth weights: diff=%0.9f", diff_reborn);
    end

    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
