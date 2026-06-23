// ======================================================================
// tb_aif_environment_loop_ops.sv
//
// File-driven replay for the environment-facing Algorithm-1 loop. DATA rows:
//   step op_base query_ticks infer_ticks learn_ticks alpha gamma
//   reward discount epistemic_scale ambiguity_scale done force_action
//   obs_current[0:3] obs_next[0:3] policy_target[0:1]
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_aif_environment_loop_ops #(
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

  logic reset_state_i;
  logic [TICK_COUNT_W-1:0] query_ticks_i, infer_ticks_i, learn_ticks_i;
  logic [31:0] alpha_learn_ieee_i, gamma_infer_ieee_i;
  logic [31:0] discount_ieee_i, epistemic_scale_ieee_i, ambiguity_scale_ieee_i;
  logic [32*2-1:0] policy_target_flat_i;
  logic obs_valid_i, obs_ready_o;
  logic [32*4-1:0] obs_flat_i;
  logic action_valid_o, action_ready_i, action_o;
  logic [32*2-1:0] action_onehot_flat_o, policy_logits_flat_o;
  logic force_action_valid_i, force_action_i;
  logic env_next_valid_i, env_next_ready_o;
  logic [32*4-1:0] env_next_obs_flat_i;
  logic [31:0] env_reward_ieee_i;
  logic env_done_i;
  logic busy_o, done_o, episode_done_o, internal_op_done_o;
  logic [4:0] internal_op_index_o;
  logic [2:0] internal_kernel_id_o;
  logic [32*MAX_K-1:0] internal_bottom_state_flat_o;
  logic [31:0] scalar_efe_target_ieee_o;
  logic [32*2-1:0] next_policy_probs_flat_o, value_after_learn_flat_o;

  int active_op_base;

  aif_environment_loop_top #(
    .HIDDEN(HIDDEN),
    .MAX_K(MAX_K),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .reset_state_i(reset_state_i),
    .query_ticks_i(query_ticks_i),
    .infer_ticks_i(infer_ticks_i),
    .learn_ticks_i(learn_ticks_i),
    .alpha_learn_ieee_i(alpha_learn_ieee_i),
    .gamma_infer_ieee_i(gamma_infer_ieee_i),
    .discount_ieee_i(discount_ieee_i),
    .epistemic_scale_ieee_i(epistemic_scale_ieee_i),
    .ambiguity_scale_ieee_i(ambiguity_scale_ieee_i),
    .policy_target_flat_i(policy_target_flat_i),
    .obs_valid_i(obs_valid_i),
    .obs_ready_o(obs_ready_o),
    .obs_flat_i(obs_flat_i),
    .action_valid_o(action_valid_o),
    .action_ready_i(action_ready_i),
    .action_o(action_o),
    .action_onehot_flat_o(action_onehot_flat_o),
    .policy_logits_flat_o(policy_logits_flat_o),
    .force_action_valid_i(force_action_valid_i),
    .force_action_i(force_action_i),
    .env_next_valid_i(env_next_valid_i),
    .env_next_ready_o(env_next_ready_o),
    .env_next_obs_flat_i(env_next_obs_flat_i),
    .env_reward_ieee_i(env_reward_ieee_i),
    .env_done_i(env_done_i),
    .busy_o(busy_o),
    .done_o(done_o),
    .episode_done_o(episode_done_o),
    .internal_op_index_o(internal_op_index_o),
    .internal_op_done_o(internal_op_done_o),
    .internal_kernel_id_o(internal_kernel_id_o),
    .internal_bottom_state_flat_o(internal_bottom_state_flat_o),
    .scalar_efe_target_ieee_o(scalar_efe_target_ieee_o),
    .next_policy_probs_flat_o(next_policy_probs_flat_o),
    .value_after_learn_flat_o(value_after_learn_flat_o)
  );

  task automatic reset_dut();
    rst_n = 1'b0;
    reset_state_i = 1'b0;
    query_ticks_i = '0;
    infer_ticks_i = '0;
    learn_ticks_i = '0;
    alpha_learn_ieee_i = f2b(0.001);
    gamma_infer_ieee_i = f2b(0.1);
    discount_ieee_i = f2b(0.99);
    epistemic_scale_ieee_i = f2b(0.01);
    ambiguity_scale_ieee_i = f2b(0.0);
    policy_target_flat_i = '0;
    obs_valid_i = 1'b0;
    obs_flat_i = '0;
    action_ready_i = 1'b0;
    force_action_valid_i = 1'b0;
    force_action_i = 1'b0;
    env_next_valid_i = 1'b0;
    env_next_obs_flat_i = '0;
    env_reward_ieee_i = f2b(0.0);
    env_done_i = 1'b0;
    active_op_base = 0;
    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (5) @(posedge clk);
  endtask

  task automatic pack_inputs(input real obs_current [4],
                             input real obs_next [4],
                             input real policy_target [2]);
    obs_flat_i = '0;
    env_next_obs_flat_i = '0;
    policy_target_flat_i = '0;
    for (int i = 0; i < 4; i++) begin
      obs_flat_i[32*i +: 32] = f2b(obs_current[i]);
      env_next_obs_flat_i[32*i +: 32] = f2b(obs_next[i]);
    end
    for (int i = 0; i < 2; i++) begin
      policy_target_flat_i[32*i +: 32] = f2b(policy_target[i]);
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

  task automatic wait_and_log_until(input bit stop_on_action, input bit stop_on_done);
    int guard;
    guard = 0;
    while (1) begin
      @(posedge clk);
      if (internal_op_done_o) write_internal_row();
      if (stop_on_action && action_valid_o) break;
      if (stop_on_done && done_o) break;
      guard++;
      if (guard > 1048576) $fatal(1, "[TB] aif_environment_loop_top deadlocked");
    end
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
                          input int done_v,
                          input int force_action,
                          input real obs_current [4],
                          input real obs_next [4],
                          input real policy_target [2],
                          input bit reset_state);
    active_op_base = op_base;
    pack_inputs(obs_current, obs_next, policy_target);
    query_ticks_i = query_ticks[TICK_COUNT_W-1:0];
    infer_ticks_i = infer_ticks[TICK_COUNT_W-1:0];
    learn_ticks_i = learn_ticks[TICK_COUNT_W-1:0];
    alpha_learn_ieee_i = f2b(alpha_learn);
    gamma_infer_ieee_i = f2b(gamma_infer);
    discount_ieee_i = f2b(discount);
    epistemic_scale_ieee_i = f2b(epistemic_scale);
    ambiguity_scale_ieee_i = f2b(ambiguity_scale);
    reset_state_i = reset_state;
    force_action_valid_i = 1'b1;
    force_action_i = force_action != 0;

    while (!obs_ready_o) @(posedge clk);
    obs_valid_i = 1'b1;
    @(posedge clk);
    obs_valid_i = 1'b0;

    wait_and_log_until(1'b1, 1'b0);
    if (action_o !== (force_action != 0)) begin
      $fatal(1, "[TB] action mismatch got=%0d expected=%0d", action_o, force_action);
    end
    action_ready_i = 1'b1;
    @(posedge clk);
    action_ready_i = 1'b0;

    env_reward_ieee_i = f2b(reward);
    env_done_i = done_v != 0;
    while (!env_next_ready_o) @(posedge clk);
    env_next_valid_i = 1'b1;
    @(posedge clk);
    env_next_valid_i = 1'b0;

    wait_and_log_until(1'b0, 1'b1);
    @(posedge clk);
  endtask

  initial begin
    string data_path, csv_path;
    int fd, step, op_base, query_ticks, infer_ticks, learn_ticks, done_v, force_action, code;
    real alpha_learn, gamma_infer, reward, discount, epistemic_scale, ambiguity_scale;
    real obs_current [4];
    real obs_next [4];
    real policy_target [2];

    data_path = "runs/full_aif_algorithm1_ops/aif_environment_steps.dat";
    csv_path = "runs/full_aif_algorithm1_ops/aif_environment_loop_rtl.csv";
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", csv_path));

    reset_dut();

    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);
    csv_open(csv_path, "op_index,kernel_id,out_0,out_1,out_2,out_3,scalar_efe_target");

    for (int row = 0; row < STEPS; row++) begin
      code = $fscanf(fd, "%d %d %d %d %d %f %f %f %f %f %f %d %d",
                     step, op_base, query_ticks, infer_ticks, learn_ticks,
                     alpha_learn, gamma_infer, reward, discount,
                     epistemic_scale, ambiguity_scale, done_v, force_action);
      if (code != 13) $fatal(1, "[TB] malformed env step header row=%0d code=%0d", row, code);
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", obs_current[i]);
        if (code != 1) $fatal(1, "[TB] malformed obs_current row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", obs_next[i]);
        if (code != 1) $fatal(1, "[TB] malformed obs_next row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 2; i++) begin
        code = $fscanf(fd, "%f", policy_target[i]);
        if (code != 1) $fatal(1, "[TB] malformed policy_target row=%0d i=%0d", row, i);
      end
      run_step(op_base, query_ticks, infer_ticks, learn_ticks, alpha_learn, gamma_infer,
               reward, discount, epistemic_scale, ambiguity_scale, done_v, force_action,
               obs_current, obs_next, policy_target, 1'b0);
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
