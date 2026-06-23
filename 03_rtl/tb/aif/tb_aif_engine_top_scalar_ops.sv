// ======================================================================
// tb_aif_engine_top_scalar_ops.sv
//
// File-driven replay for aif_engine_top with the Algorithm-1 scalar target
// path enabled. DATA rows:
//   op_index kernel_id ticks alpha gamma clamp_top clamp_bottom reset_state
//   scalar_capture use_scalar_target reward discount epistemic_scale ambiguity_scale
//   top[0:5] bottom[0:3] obs_next[0:3] next_policy_probs[0:1]
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_aif_engine_top_scalar_ops #(
  parameter int HIDDEN = 4,
  parameter int MAX_K = 8,
  parameter int OPS = 40,
  parameter int TICK_COUNT_W = 16
);
  `include "03_rtl/tb/common/tb_logger.sv"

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
  logic [2:0] kernel_id_i, kernel_id_o, scalar_capture_i;
  logic [TICK_COUNT_W-1:0] tick_count_i;
  logic [31:0] alpha_ieee_i, gamma_ieee_i;
  logic clamp_top_i, clamp_bottom_i, reset_state_i, use_scalar_efe_target_i;
  logic [32*MAX_K-1:0] top_obs_flat_i, bottom_obs_flat_i;
  logic [32*4-1:0] scalar_obs_next_flat_i;
  logic [32*2-1:0] scalar_next_policy_probs_flat_i;
  logic [31:0] scalar_reward_ieee_i, scalar_discount_ieee_i;
  logic [31:0] scalar_epistemic_scale_ieee_i, scalar_ambiguity_scale_ieee_i;
  logic [32*MAX_K-1:0] bottom_state_flat_o;
  logic [31:0] scalar_transition_error_ieee_o, scalar_decoder_recon_error_ieee_o;
  logic [31:0] scalar_bootstrapped_efe_ieee_o, scalar_epistemic_term_ieee_o;
  logic [31:0] scalar_ambiguity_term_ieee_o, scalar_efe_target_ieee_o;

  aif_engine_top #(
    .HIDDEN(HIDDEN),
    .MAX_K(MAX_K),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .start_i(start_i),
    .kernel_id_i(kernel_id_i),
    .tick_count_i(tick_count_i),
    .alpha_ieee_i(alpha_ieee_i),
    .gamma_ieee_i(gamma_ieee_i),
    .clamp_top_i(clamp_top_i),
    .clamp_bottom_i(clamp_bottom_i),
    .reset_state_i(reset_state_i),
    .top_obs_flat_i(top_obs_flat_i),
    .bottom_obs_flat_i(bottom_obs_flat_i),
    .scalar_capture_i(scalar_capture_i),
    .use_scalar_efe_target_i(use_scalar_efe_target_i),
    .scalar_obs_next_flat_i(scalar_obs_next_flat_i),
    .scalar_next_policy_probs_flat_i(scalar_next_policy_probs_flat_i),
    .scalar_reward_ieee_i(scalar_reward_ieee_i),
    .scalar_discount_ieee_i(scalar_discount_ieee_i),
    .scalar_epistemic_scale_ieee_i(scalar_epistemic_scale_ieee_i),
    .scalar_ambiguity_scale_ieee_i(scalar_ambiguity_scale_ieee_i),
    .busy_o(busy_o),
    .done_o(done_o),
    .kernel_id_o(kernel_id_o),
    .bottom_state_flat_o(bottom_state_flat_o),
    .scalar_transition_error_ieee_o(scalar_transition_error_ieee_o),
    .scalar_decoder_recon_error_ieee_o(scalar_decoder_recon_error_ieee_o),
    .scalar_bootstrapped_efe_ieee_o(scalar_bootstrapped_efe_ieee_o),
    .scalar_epistemic_term_ieee_o(scalar_epistemic_term_ieee_o),
    .scalar_ambiguity_term_ieee_o(scalar_ambiguity_term_ieee_o),
    .scalar_efe_target_ieee_o(scalar_efe_target_ieee_o)
  );

  task automatic reset_dut();
    rst_n = 1'b0;
    start_i = 1'b0;
    kernel_id_i = 3'd0;
    scalar_capture_i = 3'd0;
    tick_count_i = '0;
    alpha_ieee_i = f2b(0.0);
    gamma_ieee_i = f2b(0.1);
    clamp_top_i = 1'b0;
    clamp_bottom_i = 1'b0;
    reset_state_i = 1'b0;
    use_scalar_efe_target_i = 1'b0;
    top_obs_flat_i = '0;
    bottom_obs_flat_i = '0;
    scalar_obs_next_flat_i = '0;
    scalar_next_policy_probs_flat_i = '0;
    scalar_reward_ieee_i = f2b(0.0);
    scalar_discount_ieee_i = f2b(0.99);
    scalar_epistemic_scale_ieee_i = f2b(0.01);
    scalar_ambiguity_scale_ieee_i = f2b(0.0);
    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (5) @(posedge clk);
  endtask

  task automatic pack_vectors(input real top [MAX_K],
                              input real bottom [MAX_K],
                              input real obs_next [4],
                              input real next_probs [2]);
    top_obs_flat_i = '0;
    bottom_obs_flat_i = '0;
    scalar_obs_next_flat_i = '0;
    scalar_next_policy_probs_flat_i = '0;
    for (int i = 0; i < MAX_K; i++) begin
      top_obs_flat_i[32*i +: 32] = f2b(top[i]);
      bottom_obs_flat_i[32*i +: 32] = f2b(bottom[i]);
    end
    for (int i = 0; i < 4; i++) begin
      scalar_obs_next_flat_i[32*i +: 32] = f2b(obs_next[i]);
    end
    for (int i = 0; i < 2; i++) begin
      scalar_next_policy_probs_flat_i[32*i +: 32] = f2b(next_probs[i]);
    end
  endtask

  task automatic run_op(input int kernel_id,
                        input int ticks,
                        input real alpha_r,
                        input real gamma_r,
                        input bit clamp_top,
                        input bit clamp_bottom,
                        input bit reset_state,
                        input int scalar_capture,
                        input bit use_scalar_target,
                        input real reward_r,
                        input real discount_r,
                        input real epistemic_scale_r,
                        input real ambiguity_scale_r,
                        input real top [MAX_K],
                        input real bottom [MAX_K],
                        input real obs_next [4],
                        input real next_probs [2]);
    int guard;
    pack_vectors(top, bottom, obs_next, next_probs);
    kernel_id_i = kernel_id[2:0];
    tick_count_i = ticks[TICK_COUNT_W-1:0];
    alpha_ieee_i = f2b(alpha_r);
    gamma_ieee_i = f2b(gamma_r);
    clamp_top_i = clamp_top;
    clamp_bottom_i = clamp_bottom;
    reset_state_i = reset_state;
    scalar_capture_i = scalar_capture[2:0];
    use_scalar_efe_target_i = use_scalar_target;
    scalar_reward_ieee_i = f2b(reward_r);
    scalar_discount_ieee_i = f2b(discount_r);
    scalar_epistemic_scale_ieee_i = f2b(epistemic_scale_r);
    scalar_ambiguity_scale_ieee_i = f2b(ambiguity_scale_r);

    @(posedge clk) start_i = 1'b1;
    @(posedge clk) start_i = 1'b0;

    guard = 0;
    while (!done_o) begin
      @(posedge clk);
      guard++;
      if (guard > 65536) $fatal(1, "[TB] aif_engine_top scalar replay deadlocked");
    end
    @(posedge clk);
  endtask

  task automatic write_row(input int op_index);
    csv_row($sformatf(
      "%0d,%0d,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f",
      op_index,
      kernel_id_o,
      b2f(bottom_state_flat_o[32*0 +: 32]),
      b2f(bottom_state_flat_o[32*1 +: 32]),
      b2f(bottom_state_flat_o[32*2 +: 32]),
      b2f(bottom_state_flat_o[32*3 +: 32]),
      b2f(scalar_efe_target_ieee_o)
    ));
  endtask

  initial begin
    string data_path, csv_path;
    int fd, op_index, kernel_id, ticks, clamp_top_v, clamp_bottom_v, reset_state_v;
    int scalar_capture_v, use_scalar_target_v, code;
    real alpha_r, gamma_r, reward_r, discount_r, epistemic_scale_r, ambiguity_scale_r;
    real top [MAX_K];
    real bottom [MAX_K];
    real obs_next [4];
    real next_probs [2];

    data_path = "runs/full_aif_algorithm1_ops/aif_engine_scalar_ops.dat";
    csv_path = "runs/full_aif_algorithm1_ops/aif_engine_scalar_ops_rtl.csv";
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", csv_path));

    reset_dut();

    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);
    csv_open(csv_path, "op_index,kernel_id,out_0,out_1,out_2,out_3,scalar_efe_target");

    for (int row = 0; row < OPS; row++) begin
      for (int i = 0; i < MAX_K; i++) begin
        top[i] = 0.0;
        bottom[i] = 0.0;
      end
      for (int i = 0; i < 4; i++) obs_next[i] = 0.0;
      for (int i = 0; i < 2; i++) next_probs[i] = 0.0;

      code = $fscanf(fd, "%d %d %d %f %f %d %d %d %d %d %f %f %f %f",
                     op_index, kernel_id, ticks, alpha_r, gamma_r,
                     clamp_top_v, clamp_bottom_v, reset_state_v,
                     scalar_capture_v, use_scalar_target_v,
                     reward_r, discount_r, epistemic_scale_r, ambiguity_scale_r);
      if (code != 14) $fatal(1, "[TB] malformed scalar op header row=%0d code=%0d", row, code);
      for (int i = 0; i < 6; i++) begin
        code = $fscanf(fd, "%f", top[i]);
        if (code != 1) $fatal(1, "[TB] malformed top row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", bottom[i]);
        if (code != 1) $fatal(1, "[TB] malformed bottom row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", obs_next[i]);
        if (code != 1) $fatal(1, "[TB] malformed obs_next row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 2; i++) begin
        code = $fscanf(fd, "%f", next_probs[i]);
        if (code != 1) $fatal(1, "[TB] malformed next_probs row=%0d i=%0d", row, i);
      end

      run_op(kernel_id, ticks, alpha_r, gamma_r,
             clamp_top_v != 0, clamp_bottom_v != 0, reset_state_v != 0,
             scalar_capture_v, use_scalar_target_v != 0,
             reward_r, discount_r, epistemic_scale_r, ambiguity_scale_r,
             top, bottom, obs_next, next_probs);
      write_row(op_index);
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
