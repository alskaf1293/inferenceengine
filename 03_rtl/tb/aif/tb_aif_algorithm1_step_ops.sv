// ======================================================================
// tb_aif_algorithm1_step_ops.sv
//
// File-driven replay for aif_algorithm1_step_top. DATA rows:
//   step op_base query_ticks infer_ticks learn_ticks alpha gamma
//   reward discount epistemic_scale ambiguity_scale
//   obs_current[0:3] obs_next[0:3] action_onehot[0:1]
//   policy_target[0:1] next_policy_probs[0:1]
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_aif_algorithm1_step_ops #(
  parameter int HIDDEN = 4,
  parameter int MAX_K = 8,
  parameter int STEPS = 2,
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

  logic start_i, reset_state_i, busy_o, done_o, internal_op_done_o;
  logic [4:0] internal_op_index_o;
  logic [2:0] internal_kernel_id_o;
  logic [TICK_COUNT_W-1:0] query_ticks_i, infer_ticks_i, learn_ticks_i;
  logic [31:0] alpha_learn_ieee_i, gamma_infer_ieee_i;
  logic [31:0] reward_ieee_i, discount_ieee_i;
  logic [31:0] epistemic_scale_ieee_i, ambiguity_scale_ieee_i;
  logic [32*4-1:0] obs_current_flat_i, obs_next_flat_i;
  logic [32*2-1:0] action_onehot_flat_i, policy_target_flat_i, next_policy_probs_flat_i;
  logic [32*MAX_K-1:0] internal_bottom_state_flat_o;
  logic [31:0] scalar_efe_target_ieee_o;
  logic [32*2-1:0] policy_logits_flat_o, value_after_learn_flat_o;

  int active_op_base;

  aif_algorithm1_step_top #(
    .HIDDEN(HIDDEN),
    .MAX_K(MAX_K),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .start_i(start_i),
    .reset_state_i(reset_state_i),
    .query_ticks_i(query_ticks_i),
    .infer_ticks_i(infer_ticks_i),
    .learn_ticks_i(learn_ticks_i),
    .alpha_learn_ieee_i(alpha_learn_ieee_i),
    .gamma_infer_ieee_i(gamma_infer_ieee_i),
    .reward_ieee_i(reward_ieee_i),
    .discount_ieee_i(discount_ieee_i),
    .epistemic_scale_ieee_i(epistemic_scale_ieee_i),
    .ambiguity_scale_ieee_i(ambiguity_scale_ieee_i),
    .obs_current_flat_i(obs_current_flat_i),
    .obs_next_flat_i(obs_next_flat_i),
    .action_onehot_flat_i(action_onehot_flat_i),
    .policy_target_flat_i(policy_target_flat_i),
    .next_policy_probs_flat_i(next_policy_probs_flat_i),
    .busy_o(busy_o),
    .done_o(done_o),
    .internal_op_index_o(internal_op_index_o),
    .internal_op_done_o(internal_op_done_o),
    .internal_kernel_id_o(internal_kernel_id_o),
    .internal_bottom_state_flat_o(internal_bottom_state_flat_o),
    .scalar_efe_target_ieee_o(scalar_efe_target_ieee_o),
    .policy_logits_flat_o(policy_logits_flat_o),
    .value_after_learn_flat_o(value_after_learn_flat_o)
  );

  task automatic reset_dut();
    rst_n = 1'b0;
    start_i = 1'b0;
    reset_state_i = 1'b0;
    query_ticks_i = '0;
    infer_ticks_i = '0;
    learn_ticks_i = '0;
    alpha_learn_ieee_i = f2b(0.001);
    gamma_infer_ieee_i = f2b(0.1);
    reward_ieee_i = f2b(0.0);
    discount_ieee_i = f2b(0.99);
    epistemic_scale_ieee_i = f2b(0.01);
    ambiguity_scale_ieee_i = f2b(0.0);
    obs_current_flat_i = '0;
    obs_next_flat_i = '0;
    action_onehot_flat_i = '0;
    policy_target_flat_i = '0;
    next_policy_probs_flat_i = '0;
    active_op_base = 0;
    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (5) @(posedge clk);
  endtask

  task automatic pack_step(input real obs_current [4],
                           input real obs_next [4],
                           input real action_onehot [2],
                           input real policy_target [2],
                           input real next_policy_probs [2]);
    obs_current_flat_i = '0;
    obs_next_flat_i = '0;
    action_onehot_flat_i = '0;
    policy_target_flat_i = '0;
    next_policy_probs_flat_i = '0;
    for (int i = 0; i < 4; i++) begin
      obs_current_flat_i[32*i +: 32] = f2b(obs_current[i]);
      obs_next_flat_i[32*i +: 32] = f2b(obs_next[i]);
    end
    for (int i = 0; i < 2; i++) begin
      action_onehot_flat_i[32*i +: 32] = f2b(action_onehot[i]);
      policy_target_flat_i[32*i +: 32] = f2b(policy_target[i]);
      next_policy_probs_flat_i[32*i +: 32] = f2b(next_policy_probs[i]);
    end
  endtask

  task automatic write_internal_row();
    csv_row($sformatf(
      "%0d,%0d,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f",
      active_op_base + internal_op_index_o,
      internal_kernel_id_o,
      b2f(internal_bottom_state_flat_o[32*0 +: 32]),
      b2f(internal_bottom_state_flat_o[32*1 +: 32]),
      b2f(internal_bottom_state_flat_o[32*2 +: 32]),
      b2f(internal_bottom_state_flat_o[32*3 +: 32]),
      b2f(scalar_efe_target_ieee_o)
    ));
  endtask

  task automatic run_step(input int op_base,
                          input int query_ticks,
                          input int infer_ticks,
                          input int learn_ticks,
                          input real alpha_learn,
                          input real gamma_infer,
                          input real reward,
                          input real discount,
                          input real epistemic_scale,
                          input real ambiguity_scale,
                          input real obs_current [4],
                          input real obs_next [4],
                          input real action_onehot [2],
                          input real policy_target [2],
                          input real next_policy_probs [2],
                          input bit reset_state);
    int guard;
    active_op_base = op_base;
    pack_step(obs_current, obs_next, action_onehot, policy_target, next_policy_probs);
    query_ticks_i = query_ticks[TICK_COUNT_W-1:0];
    infer_ticks_i = infer_ticks[TICK_COUNT_W-1:0];
    learn_ticks_i = learn_ticks[TICK_COUNT_W-1:0];
    alpha_learn_ieee_i = f2b(alpha_learn);
    gamma_infer_ieee_i = f2b(gamma_infer);
    reward_ieee_i = f2b(reward);
    discount_ieee_i = f2b(discount);
    epistemic_scale_ieee_i = f2b(epistemic_scale);
    ambiguity_scale_ieee_i = f2b(ambiguity_scale);
    reset_state_i = reset_state;

    @(posedge clk) start_i = 1'b1;
    @(posedge clk) start_i = 1'b0;

    guard = 0;
    while (!done_o) begin
      @(posedge clk);
      if (internal_op_done_o) write_internal_row();
      guard++;
      if (guard > 1048576) $fatal(1, "[TB] aif_algorithm1_step_top deadlocked");
    end
    @(posedge clk);
  endtask

  initial begin
    string data_path, csv_path;
    int fd, step, op_base, query_ticks, infer_ticks, learn_ticks, code;
    real alpha_learn, gamma_infer, reward, discount, epistemic_scale, ambiguity_scale;
    real obs_current [4];
    real obs_next [4];
    real action_onehot [2];
    real policy_target [2];
    real next_policy_probs [2];

    data_path = "runs/full_aif_algorithm1_ops/aif_algorithm1_steps.dat";
    csv_path = "runs/full_aif_algorithm1_ops/aif_algorithm1_step_rtl.csv";
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", csv_path));

    reset_dut();

    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);
    csv_open(csv_path, "op_index,kernel_id,out_0,out_1,out_2,out_3,scalar_efe_target");

    for (int row = 0; row < STEPS; row++) begin
      code = $fscanf(fd, "%d %d %d %d %d %f %f %f %f %f %f",
                     step, op_base, query_ticks, infer_ticks, learn_ticks,
                     alpha_learn, gamma_infer, reward, discount,
                     epistemic_scale, ambiguity_scale);
      if (code != 11) $fatal(1, "[TB] malformed step header row=%0d code=%0d", row, code);
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", obs_current[i]);
        if (code != 1) $fatal(1, "[TB] malformed obs_current row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", obs_next[i]);
        if (code != 1) $fatal(1, "[TB] malformed obs_next row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 2; i++) begin
        code = $fscanf(fd, "%f", action_onehot[i]);
        if (code != 1) $fatal(1, "[TB] malformed action row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 2; i++) begin
        code = $fscanf(fd, "%f", policy_target[i]);
        if (code != 1) $fatal(1, "[TB] malformed policy_target row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 2; i++) begin
        code = $fscanf(fd, "%f", next_policy_probs[i]);
        if (code != 1) $fatal(1, "[TB] malformed next_policy_probs row=%0d i=%0d", row, i);
      end

      run_step(op_base, query_ticks, infer_ticks, learn_ticks, alpha_learn, gamma_infer,
               reward, discount, epistemic_scale, ambiguity_scale,
               obs_current, obs_next, action_onehot, policy_target, next_policy_probs,
               row == 0);
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
