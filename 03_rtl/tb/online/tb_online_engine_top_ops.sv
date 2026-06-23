// ======================================================================
// tb_online_engine_top_ops.sv
//
// File-driven replay for online_pc_engine_top. DATA rows:
//   op_index ticks alpha gamma clamp_top clamp_bottom reset_state top[0:K2-1] bottom[0:K0-1]
//
// The testbench preserves RTL network state and weights across rows. Initial
// weights come from theta_init_pkg.sv, generated from the op artifact.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_online_engine_top_ops #(
  parameter int K0 = 2,
  parameter int K1 = 8,
  parameter int K2 = 4,
  parameter int MAX_K = 8,
  parameter int OPS = 40,
  parameter bit TRANSITION_ACTS = 1'b0,
  parameter int TICK_COUNT_W = 16
);
  `include "03_rtl/tb/common/tb_logger.sv"

  localparam int NUM_LAYERS = 3;
  localparam int K_LUT[NUM_LAYERS] = '{K0, K1, K2};
  localparam act_kind_e ACT_LUT_VALUE[NUM_LAYERS] = '{ACT_RELU, ACT_LINEAR, ACT_LINEAR};
  localparam act_kind_e ACT_LUT_TRANSITION[NUM_LAYERS] = '{ACT_LINEAR, ACT_RELU, ACT_LINEAR};
  localparam act_kind_e ACT_LUT[NUM_LAYERS] = TRANSITION_ACTS ? ACT_LUT_TRANSITION : ACT_LUT_VALUE;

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
    .THETA_L0_PARAM(THETA_L0),
    .THETA_L1_PARAM(THETA_L1),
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

  task automatic reset_dut();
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

  task automatic pack_vectors(input real top [MAX_K], input real bottom [MAX_K]);
    top_obs_flat_i = '0;
    bottom_obs_flat_i = '0;
    for (int i = 0; i < K2; i++) begin
      top_obs_flat_i[32*i +: 32] = f2b(top[i]);
    end
    for (int i = 0; i < K0; i++) begin
      bottom_obs_flat_i[32*i +: 32] = f2b(bottom[i]);
    end
  endtask

  task automatic run_op(input int ticks,
                        input real alpha_r,
                        input real gamma_r,
                        input bit clamp_top,
                        input bit clamp_bottom,
                        input bit reset_state,
                        input real top [MAX_K],
                        input real bottom [MAX_K]);
    int guard;
    pack_vectors(top, bottom);
    tick_count_i = ticks[TICK_COUNT_W-1:0];
    alpha_ieee_i = f2b(alpha_r);
    gamma_ieee_i = f2b(gamma_r);
    clamp_top_i = clamp_top;
    clamp_bottom_i = clamp_bottom;
    reset_state_i = reset_state;

    @(posedge clk) start_i = 1'b1;
    @(posedge clk) start_i = 1'b0;

    guard = 0;
    while (!done_o) begin
      @(posedge clk);
      guard++;
      if (guard > 65536) $fatal(1, "[TB] op deadlocked");
    end
    @(posedge clk);
  endtask

  task automatic write_row(input int op_index);
    csv_row($sformatf(
      "%0d,%0.9f,%0.9f,%0.9f,%0.9f",
      op_index,
      b2f(bottom_state_flat_o[32*0 +: 32]),
      b2f(bottom_state_flat_o[32*1 +: 32]),
      (K0 > 2) ? b2f(bottom_state_flat_o[32*2 +: 32]) : 0.0,
      (K0 > 3) ? b2f(bottom_state_flat_o[32*3 +: 32]) : 0.0
    ));
  endtask

  initial begin
    string data_path, csv_path;
    int fd, op_index, ticks, clamp_top_v, clamp_bottom_v, reset_state_v, code;
    real alpha_r, gamma_r;
    real top [MAX_K];
    real bottom [MAX_K];

    data_path = "runs/full_aif_ops/top_ops.dat";
    csv_path = "runs/full_aif_ops/top_ops_rtl.csv";
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", csv_path));

    reset_dut();

    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);
    csv_open(csv_path, "op_index,out_0,out_1,out_2,out_3");

    for (int row = 0; row < OPS; row++) begin
      for (int i = 0; i < MAX_K; i++) begin
        top[i] = 0.0;
        bottom[i] = 0.0;
      end
      code = $fscanf(fd, "%d %d %f %f %d %d %d", op_index, ticks, alpha_r, gamma_r, clamp_top_v, clamp_bottom_v, reset_state_v);
      if (code != 7) $fatal(1, "[TB] malformed op header row=%0d code=%0d", row, code);
      for (int i = 0; i < K2; i++) begin
        code = $fscanf(fd, "%f", top[i]);
        if (code != 1) $fatal(1, "[TB] malformed top row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < K0; i++) begin
        code = $fscanf(fd, "%f", bottom[i]);
        if (code != 1) $fatal(1, "[TB] malformed bottom row=%0d i=%0d", row, i);
      end
      run_op(ticks, alpha_r, gamma_r, clamp_top_v != 0, clamp_bottom_v != 0, reset_state_v != 0, top, bottom);
      write_row(op_index);
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
