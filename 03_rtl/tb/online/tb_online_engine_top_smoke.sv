// ======================================================================
// tb_online_engine_top_smoke.sv
//
// Command-level smoke test for online_pc_engine_top.  It sends multi-tick
// OnlinePCOp-shaped commands to the wrapper rather than manually pulsing one
// pc_network_nlayer tick at a time.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_online_engine_top_smoke;
  `include "03_rtl/tb/common/tb_logger.sv"

  localparam int NUM_LAYERS = 3;
  localparam int K0 = 2;
  localparam int K1 = 3;
  localparam int K2 = 2;
  localparam int MAX_K = 8;
  localparam int TICK_COUNT_W = 16;
  localparam int K_LUT[NUM_LAYERS] = '{K0, K1, K2};
  localparam act_kind_e ACT_LUT[NUM_LAYERS] = '{ACT_LINEAR, ACT_RELU, ACT_LINEAR};

  logic clk, rst_n;
  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  initial begin
    rst_n = 1'b0;
    #50 rst_n = 1'b1;
  end

  function automatic [31:0] f2b(input real r);
    f2b = real_to_f32(r);
  endfunction

  function automatic real b2f(input [31:0] b);
    int unsigned u;
    u = b;
    return f32_to_real(u);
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

  task automatic clear_vectors();
    top_obs_flat_i = '0;
    bottom_obs_flat_i = '0;
  endtask

  task automatic pack_top(input real top0, input real top1);
    top_obs_flat_i[32*0 +: 32] = f2b(top0);
    top_obs_flat_i[32*1 +: 32] = f2b(top1);
  endtask

  task automatic pack_bottom(input real bottom0, input real bottom1);
    bottom_obs_flat_i[32*0 +: 32] = f2b(bottom0);
    bottom_obs_flat_i[32*1 +: 32] = f2b(bottom1);
  endtask

  task automatic run_op(input string name,
                        input int ticks,
                        input real alpha_r,
                        input real gamma_r,
                        input bit clamp_top,
                        input bit clamp_bottom,
                        input real top0,
                        input real top1,
                        input real bottom0,
                        input real bottom1);
    int guard;
    clear_vectors();
    pack_top(top0, top1);
    pack_bottom(bottom0, bottom1);
    tick_count_i = ticks[TICK_COUNT_W-1:0];
    alpha_ieee_i = f2b(alpha_r);
    gamma_ieee_i = f2b(gamma_r);
    clamp_top_i = clamp_top;
    clamp_bottom_i = clamp_bottom;
    reset_state_i = 1'b0;

    @(posedge clk) start_i = 1'b1;
    @(posedge clk) start_i = 1'b0;

    guard = 0;
    while (!done_o) begin
      @(posedge clk);
      guard++;
      if (guard > 65536) $fatal(1, "[TB] op '%s' deadlocked", name);
    end
    csv_row($sformatf(
      "%s,%0d,%0.9f,%0.9f,%0d,%0d,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f",
      name, ticks, alpha_r, gamma_r, clamp_top, clamp_bottom,
      top0, top1, bottom0, bottom1,
      b2f(bottom_state_flat_o[32*0 +: 32]),
      b2f(bottom_state_flat_o[32*1 +: 32]),
      b2f(x_state_flat_all_o[1][32*0 +: 32]),
      b2f(x_state_flat_all_o[1][32*1 +: 32]),
      b2f(x_state_flat_all_o[1][32*2 +: 32])
    ));
    @(posedge clk);
  endtask

  initial begin
    string csv_path;
    csv_path = "runs/online_engine_top_smoke.csv";
    void'($value$plusargs("CSV=%s", csv_path));

    start_i = 1'b0;
    tick_count_i = '0;
    alpha_ieee_i = f2b(0.0);
    gamma_ieee_i = f2b(0.1);
    clamp_top_i = 1'b0;
    clamp_bottom_i = 1'b0;
    reset_state_i = 1'b0;
    clear_vectors();

    wait(rst_n);
    repeat (5) @(posedge clk);

    csv_open(csv_path, "op,ticks,alpha,gamma,clamp_top,clamp_bottom,top_0,top_1,bottom_0,bottom_1,out_0,out_1,l1_x_0,l1_x_1,l1_x_2");

    run_op("query_a", 3, 0.0, 0.1, 1'b1, 1'b0, 0.25, -0.5, 0.0, 0.0);
    run_op("learn_a", 3, 0.05, 0.1, 1'b1, 1'b1, 0.25, -0.5, 0.4, -0.2);
    run_op("query_b", 3, 0.0, 0.1, 1'b1, 1'b0, -0.1, 0.35, 0.0, 0.0);
    run_op("learn_b", 3, 0.05, 0.1, 1'b1, 1'b1, -0.1, 0.35, -0.3, 0.15);
    run_op("query_after_learn", 3, 0.0, 0.1, 1'b1, 1'b0, 0.25, -0.5, 0.0, 0.0);

    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
