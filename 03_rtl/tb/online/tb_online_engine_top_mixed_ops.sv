// ======================================================================
// tb_online_engine_top_mixed_ops.sv
//
// Mixed Algorithm-1-style replay for online_pc_engine_top. DATA rows:
//   op_index kernel_id ticks alpha gamma clamp_top clamp_bottom reset_state top[0:5] bottom[0:3]
//
// The bench keeps five independent online PC engines alive at once:
//   0 encoder, 1 decoder, 2 value, 3 policy, 4 transition.
// Each engine owns its local state and theta table for the whole replay.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import theta_init_pkg::*;
import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_online_engine_top_mixed_ops #(
  parameter int HIDDEN = 4,
  parameter int MAX_K = 8,
  parameter int OPS = 40,
  parameter int TICK_COUNT_W = 16
);
  `include "03_rtl/tb/common/tb_logger.sv"

  localparam int NUM_LAYERS = 3;
  localparam int K_ENCODER[NUM_LAYERS]    = '{4, HIDDEN, 4};
  localparam int K_DECODER[NUM_LAYERS]    = '{4, HIDDEN, 4};
  localparam int K_VALUE[NUM_LAYERS]      = '{2, HIDDEN, 4};
  localparam int K_POLICY[NUM_LAYERS]     = '{2, HIDDEN, 4};
  localparam int K_TRANSITION[NUM_LAYERS] = '{4, HIDDEN, 6};

  localparam act_kind_e ACT_OBS[NUM_LAYERS] = '{ACT_LINEAR, ACT_RELU, ACT_LINEAR};
  localparam act_kind_e ACT_Q[NUM_LAYERS]   = '{ACT_RELU, ACT_LINEAR, ACT_LINEAR};
  localparam act_kind_e ACT_TRANS[NUM_LAYERS] = '{ACT_LINEAR, ACT_RELU, ACT_LINEAR};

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

  logic start_encoder, start_decoder, start_value, start_policy, start_transition;
  logic busy_encoder, busy_decoder, busy_value, busy_policy, busy_transition;
  logic done_encoder, done_decoder, done_value, done_policy, done_transition;

  logic [TICK_COUNT_W-1:0] tick_count_i;
  logic [31:0] alpha_ieee_i, gamma_ieee_i;
  logic clamp_top_i, clamp_bottom_i, reset_state_i;
  logic [32*MAX_K-1:0] top_obs_flat_i, bottom_obs_flat_i;

  logic [32*MAX_K-1:0] bottom_encoder, bottom_decoder, bottom_value, bottom_policy, bottom_transition;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] unused_encoder_all, unused_decoder_all;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] unused_value_all, unused_policy_all, unused_transition_all;

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_ENCODER), .M0(0), .ACT_LUT(ACT_OBS),
    .THETA_L0_PARAM(ENCODER_THETA_L0), .THETA_L1_PARAM(ENCODER_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_encoder (
    .clk(clk), .rst_n(rst_n), .start_i(start_encoder), .tick_count_i(tick_count_i),
    .alpha_ieee_i(alpha_ieee_i), .gamma_ieee_i(gamma_ieee_i),
    .clamp_top_i(clamp_top_i), .clamp_bottom_i(clamp_bottom_i), .reset_state_i(reset_state_i),
    .top_obs_flat_i(top_obs_flat_i), .bottom_obs_flat_i(bottom_obs_flat_i),
    .busy_o(busy_encoder), .done_o(done_encoder), .bottom_state_flat_o(bottom_encoder),
    .x_state_flat_all_o(unused_encoder_all)
  );

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_DECODER), .M0(0), .ACT_LUT(ACT_OBS),
    .THETA_L0_PARAM(DECODER_THETA_L0), .THETA_L1_PARAM(DECODER_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_decoder (
    .clk(clk), .rst_n(rst_n), .start_i(start_decoder), .tick_count_i(tick_count_i),
    .alpha_ieee_i(alpha_ieee_i), .gamma_ieee_i(gamma_ieee_i),
    .clamp_top_i(clamp_top_i), .clamp_bottom_i(clamp_bottom_i), .reset_state_i(reset_state_i),
    .top_obs_flat_i(top_obs_flat_i), .bottom_obs_flat_i(bottom_obs_flat_i),
    .busy_o(busy_decoder), .done_o(done_decoder), .bottom_state_flat_o(bottom_decoder),
    .x_state_flat_all_o(unused_decoder_all)
  );

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_VALUE), .M0(0), .ACT_LUT(ACT_Q),
    .THETA_L0_PARAM(VALUE_THETA_L0), .THETA_L1_PARAM(VALUE_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_value (
    .clk(clk), .rst_n(rst_n), .start_i(start_value), .tick_count_i(tick_count_i),
    .alpha_ieee_i(alpha_ieee_i), .gamma_ieee_i(gamma_ieee_i),
    .clamp_top_i(clamp_top_i), .clamp_bottom_i(clamp_bottom_i), .reset_state_i(reset_state_i),
    .top_obs_flat_i(top_obs_flat_i), .bottom_obs_flat_i(bottom_obs_flat_i),
    .busy_o(busy_value), .done_o(done_value), .bottom_state_flat_o(bottom_value),
    .x_state_flat_all_o(unused_value_all)
  );

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_POLICY), .M0(0), .ACT_LUT(ACT_Q),
    .THETA_L0_PARAM(POLICY_THETA_L0), .THETA_L1_PARAM(POLICY_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_policy (
    .clk(clk), .rst_n(rst_n), .start_i(start_policy), .tick_count_i(tick_count_i),
    .alpha_ieee_i(alpha_ieee_i), .gamma_ieee_i(gamma_ieee_i),
    .clamp_top_i(clamp_top_i), .clamp_bottom_i(clamp_bottom_i), .reset_state_i(reset_state_i),
    .top_obs_flat_i(top_obs_flat_i), .bottom_obs_flat_i(bottom_obs_flat_i),
    .busy_o(busy_policy), .done_o(done_policy), .bottom_state_flat_o(bottom_policy),
    .x_state_flat_all_o(unused_policy_all)
  );

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_TRANSITION), .M0(0), .ACT_LUT(ACT_TRANS),
    .THETA_L0_PARAM(TRANSITION_THETA_L0), .THETA_L1_PARAM(TRANSITION_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_transition (
    .clk(clk), .rst_n(rst_n), .start_i(start_transition), .tick_count_i(tick_count_i),
    .alpha_ieee_i(alpha_ieee_i), .gamma_ieee_i(gamma_ieee_i),
    .clamp_top_i(clamp_top_i), .clamp_bottom_i(clamp_bottom_i), .reset_state_i(reset_state_i),
    .top_obs_flat_i(top_obs_flat_i), .bottom_obs_flat_i(bottom_obs_flat_i),
    .busy_o(busy_transition), .done_o(done_transition), .bottom_state_flat_o(bottom_transition),
    .x_state_flat_all_o(unused_transition_all)
  );

  task automatic clear_starts();
    start_encoder = 1'b0;
    start_decoder = 1'b0;
    start_value = 1'b0;
    start_policy = 1'b0;
    start_transition = 1'b0;
  endtask

  task automatic reset_dut();
    rst_n = 1'b0;
    clear_starts();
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
    for (int i = 0; i < MAX_K; i++) begin
      top_obs_flat_i[32*i +: 32] = f2b(top[i]);
      bottom_obs_flat_i[32*i +: 32] = f2b(bottom[i]);
    end
  endtask

  task automatic run_op(input int kernel_id,
                        input int ticks,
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

    @(posedge clk);
    unique case (kernel_id)
      0: start_encoder = 1'b1;
      1: start_decoder = 1'b1;
      2: start_value = 1'b1;
      3: start_policy = 1'b1;
      4: start_transition = 1'b1;
      default: $fatal(1, "[TB] unknown kernel_id=%0d", kernel_id);
    endcase
    @(posedge clk);
    clear_starts();

    guard = 0;
    unique case (kernel_id)
      0: while (!done_encoder) begin @(posedge clk); guard++; if (guard > 65536) $fatal(1, "[TB] encoder deadlocked"); end
      1: while (!done_decoder) begin @(posedge clk); guard++; if (guard > 65536) $fatal(1, "[TB] decoder deadlocked"); end
      2: while (!done_value) begin @(posedge clk); guard++; if (guard > 65536) $fatal(1, "[TB] value deadlocked"); end
      3: while (!done_policy) begin @(posedge clk); guard++; if (guard > 65536) $fatal(1, "[TB] policy deadlocked"); end
      4: while (!done_transition) begin @(posedge clk); guard++; if (guard > 65536) $fatal(1, "[TB] transition deadlocked"); end
    endcase
    @(posedge clk);
  endtask

  task automatic write_row(input int op_index, input int kernel_id);
    logic [32*MAX_K-1:0] out_flat;
    unique case (kernel_id)
      0: out_flat = bottom_encoder;
      1: out_flat = bottom_decoder;
      2: out_flat = bottom_value;
      3: out_flat = bottom_policy;
      4: out_flat = bottom_transition;
      default: out_flat = '0;
    endcase
    csv_row($sformatf(
      "%0d,%0d,%0.9f,%0.9f,%0.9f,%0.9f",
      op_index,
      kernel_id,
      b2f(out_flat[32*0 +: 32]),
      b2f(out_flat[32*1 +: 32]),
      b2f(out_flat[32*2 +: 32]),
      b2f(out_flat[32*3 +: 32])
    ));
  endtask

  initial begin
    string data_path, csv_path;
    int fd, op_index, kernel_id, ticks, clamp_top_v, clamp_bottom_v, reset_state_v, code;
    real alpha_r, gamma_r;
    real top [MAX_K];
    real bottom [MAX_K];

    data_path = "runs/full_aif_ops/mixed_top_ops.dat";
    csv_path = "runs/full_aif_ops/mixed_top_ops_rtl.csv";
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", csv_path));

    reset_dut();

    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);
    csv_open(csv_path, "op_index,kernel_id,out_0,out_1,out_2,out_3");

    for (int row = 0; row < OPS; row++) begin
      for (int i = 0; i < MAX_K; i++) begin
        top[i] = 0.0;
        bottom[i] = 0.0;
      end
      code = $fscanf(fd, "%d %d %d %f %f %d %d %d",
                     op_index, kernel_id, ticks, alpha_r, gamma_r,
                     clamp_top_v, clamp_bottom_v, reset_state_v);
      if (code != 8) $fatal(1, "[TB] malformed op header row=%0d code=%0d", row, code);
      for (int i = 0; i < 6; i++) begin
        code = $fscanf(fd, "%f", top[i]);
        if (code != 1) $fatal(1, "[TB] malformed top row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", bottom[i]);
        if (code != 1) $fatal(1, "[TB] malformed bottom row=%0d i=%0d", row, i);
      end
      run_op(kernel_id, ticks, alpha_r, gamma_r, clamp_top_v != 0, clamp_bottom_v != 0, reset_state_v != 0, top, bottom);
      write_row(op_index, kernel_id);
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
