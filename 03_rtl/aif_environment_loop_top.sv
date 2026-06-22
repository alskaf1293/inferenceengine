// ======================================================================
// aif_environment_loop_top.sv
//
// Environment-facing Algorithm-1 loop for one transition. This is the first
// clean boundary where the machine touches the world:
//   obs_valid/ready -> pre-action PC inference -> action_valid/ready ->
//   next_obs/reward/done valid/ready -> online PC learning/update.
//
// Policy-target inputs remain explicit for now. Action selection and the
// next-policy probabilities consumed by the scalar EFE target are generated in
// RTL with a cheap one-hot argmax policy rule.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

module aif_argmax2_f32 (
  input  logic [31:0] a0_ieee,
  input  logic [31:0] a1_ieee,
  output logic action_o,
  output logic [32*2-1:0] action_onehot_flat_o
);
  localparam logic [31:0] F32_ZERO = 32'h0000_0000;
  localparam logic [31:0] F32_ONE  = 32'h3F80_0000;
  logic [32:0] a0_rec, a1_rec;
  logic lt, eq, gt, unordered;

  hf_f2rec32 A0 (.in_ieee(a0_ieee), .out_rec(a0_rec));
  hf_f2rec32 A1 (.in_ieee(a1_ieee), .out_rec(a1_rec));
  compareRecFN #(.expWidth(8), .sigWidth(24)) CMP (
    .a(a0_rec),
    .b(a1_rec),
    .signaling(1'b0),
    .lt(lt),
    .eq(eq),
    .gt(gt),
    .unordered(unordered),
    .exceptionFlags()
  );

  assign action_o = (lt & ~unordered) ? 1'b1 : 1'b0;
  assign action_onehot_flat_o[32*0 +: 32] = action_o ? F32_ZERO : F32_ONE;
  assign action_onehot_flat_o[32*1 +: 32] = action_o ? F32_ONE : F32_ZERO;
endmodule


module aif_environment_loop_top #(
  parameter int HIDDEN = 4,
  parameter int MAX_K = 8,
  parameter int TICK_COUNT_W = 16
)(
  input  logic clk,
  input  logic rst_n,

  input  logic reset_state_i,
  input  logic [TICK_COUNT_W-1:0] query_ticks_i,
  input  logic [TICK_COUNT_W-1:0] infer_ticks_i,
  input  logic [TICK_COUNT_W-1:0] learn_ticks_i,
  input  logic [31:0] alpha_learn_ieee_i,
  input  logic [31:0] gamma_infer_ieee_i,
  input  logic [31:0] discount_ieee_i,
  input  logic [31:0] epistemic_scale_ieee_i,
  input  logic [31:0] ambiguity_scale_ieee_i,
  input  logic [32*2-1:0] policy_target_flat_i,

  input  logic obs_valid_i,
  output logic obs_ready_o,
  input  logic [32*4-1:0] obs_flat_i,

  output logic action_valid_o,
  input  logic action_ready_i,
  output logic action_o,
  output logic [32*2-1:0] action_onehot_flat_o,
  output logic [32*2-1:0] policy_logits_flat_o,

  input  logic force_action_valid_i,
  input  logic force_action_i,

  input  logic env_next_valid_i,
  output logic env_next_ready_o,
  input  logic [32*4-1:0] env_next_obs_flat_i,
  input  logic [31:0] env_reward_ieee_i,
  input  logic env_done_i,

  output logic busy_o,
  output logic done_o,
  output logic episode_done_o,
  output logic [4:0] internal_op_index_o,
  output logic internal_op_done_o,
  output logic [2:0] internal_kernel_id_o,
  output logic [32*MAX_K-1:0] internal_bottom_state_flat_o,
  output logic [31:0] scalar_efe_target_ieee_o,
  output logic [32*2-1:0] next_policy_probs_flat_o,
  output logic [32*2-1:0] value_after_learn_flat_o
);
  localparam int OP_COUNT = 25;
  localparam logic [31:0] F32_ZERO = 32'h0000_0000;
  localparam logic [31:0] F32_ONE  = 32'h3F80_0000;

  localparam logic [2:0] K_ENCODER    = 3'd0;
  localparam logic [2:0] K_DECODER    = 3'd1;
  localparam logic [2:0] K_VALUE      = 3'd2;
  localparam logic [2:0] K_POLICY     = 3'd3;
  localparam logic [2:0] K_TRANSITION = 3'd4;

  localparam logic [2:0] CAPTURE_NONE       = 3'd0;
  localparam logic [2:0] CAPTURE_PRED_NEXT  = 3'd1;
  localparam logic [2:0] CAPTURE_S_HAT_NEXT = 3'd2;
  localparam logic [2:0] CAPTURE_DECODED    = 3'd3;
  localparam logic [2:0] CAPTURE_NEXT_G     = 3'd4;

  typedef enum logic [2:0] {
    S_WAIT_OBS,
    S_START_OP,
    S_WAIT_OP,
    S_CAPTURE_OP,
    S_ACTION,
    S_WAIT_NEXT,
    S_DONE
  } state_e;

  state_e state_q, state_d;
  logic [4:0] op_idx_q, op_idx_d;

  logic [32*4-1:0] obs_current_q, obs_next_q;
  logic [31:0] reward_q;
  logic done_q;
  logic [32*4-1:0] s_current_q, s_next_q;
  logic [32*2-1:0] value_current_q;
  logic [32*2-1:0] policy_logits_q;
  logic [32*2-1:0] next_policy_logits_q;
  logic [32*2-1:0] next_policy_probs_q;
  logic [32*2-1:0] value_after_learn_q;
  logic action_q;
  logic [32*2-1:0] action_onehot_q;
  logic [32*2-1:0] argmax_action_onehot;
  logic [32*2-1:0] next_argmax_onehot;
  logic argmax_action;
  logic unused_next_argmax_action;
  logic [4:0] episode_reset_mask_q;

  logic engine_start;
  logic engine_busy, engine_done;
  logic [2:0] engine_kernel_id;
  logic [TICK_COUNT_W-1:0] engine_ticks;
  logic [31:0] engine_alpha, engine_gamma;
  logic engine_clamp_top, engine_clamp_bottom, engine_reset_state;
  logic [32*MAX_K-1:0] engine_top, engine_bottom;
  logic [2:0] engine_scalar_capture;
  logic engine_use_scalar_target;
  logic [32*MAX_K-1:0] engine_bottom_state;
  logic [31:0] scalar_transition_error, scalar_decoder_recon_error;
  logic [31:0] scalar_bootstrapped_efe, scalar_epistemic_term, scalar_ambiguity_term;

  function automatic [32*MAX_K-1:0] pad4(input logic [32*4-1:0] x);
    pad4 = '0;
    pad4[32*4-1:0] = x;
  endfunction

  function automatic [32*MAX_K-1:0] pad2(input logic [32*2-1:0] x);
    pad2 = '0;
    pad2[32*2-1:0] = x;
  endfunction

  function automatic [32*2-1:0] forced_onehot(input logic action);
    forced_onehot[32*0 +: 32] = action ? F32_ZERO : F32_ONE;
    forced_onehot[32*1 +: 32] = action ? F32_ONE : F32_ZERO;
  endfunction

  function automatic [32*MAX_K-1:0] transition_top(
    input logic [32*4-1:0] state_flat,
    input logic [32*2-1:0] action_flat
  );
    transition_top = '0;
    transition_top[32*0 +: 32] = state_flat[32*0 +: 32];
    transition_top[32*1 +: 32] = state_flat[32*1 +: 32];
    transition_top[32*2 +: 32] = state_flat[32*2 +: 32];
    transition_top[32*3 +: 32] = state_flat[32*3 +: 32];
    transition_top[32*4 +: 32] = action_flat[32*0 +: 32];
    transition_top[32*5 +: 32] = action_flat[32*1 +: 32];
  endfunction

  function automatic [4:0] kernel_reset_bit(input logic [2:0] kernel_id);
    unique case (kernel_id)
      K_ENCODER:    kernel_reset_bit = 5'b00001;
      K_DECODER:    kernel_reset_bit = 5'b00010;
      K_VALUE:      kernel_reset_bit = 5'b00100;
      K_POLICY:     kernel_reset_bit = 5'b01000;
      K_TRANSITION: kernel_reset_bit = 5'b10000;
      default:      kernel_reset_bit = 5'b00000;
    endcase
  endfunction

  aif_argmax2_f32 u_argmax (
    .a0_ieee(policy_logits_q[32*0 +: 32]),
    .a1_ieee(policy_logits_q[32*1 +: 32]),
    .action_o(argmax_action),
    .action_onehot_flat_o(argmax_action_onehot)
  );

  aif_argmax2_f32 u_next_argmax (
    .a0_ieee(engine_bottom_state[32*0 +: 32]),
    .a1_ieee(engine_bottom_state[32*1 +: 32]),
    .action_o(unused_next_argmax_action),
    .action_onehot_flat_o(next_argmax_onehot)
  );

  always_comb begin
    engine_kernel_id = K_ENCODER;
    engine_ticks = query_ticks_i;
    engine_alpha = 32'h0000_0000;
    engine_gamma = gamma_infer_ieee_i;
    engine_clamp_top = 1'b1;
    engine_clamp_bottom = 1'b0;
    engine_reset_state = reset_state_i;
    engine_top = '0;
    engine_bottom = '0;
    engine_scalar_capture = CAPTURE_NONE;
    engine_use_scalar_target = 1'b0;

    unique case (op_idx_q)
      5'd0: begin
        engine_kernel_id = K_ENCODER;
        engine_top = pad4(obs_current_q);
      end
      5'd1: begin
        engine_kernel_id = K_ENCODER;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(obs_current_q);
        engine_bottom = pad4(obs_current_q);
      end
      5'd2: begin
        engine_kernel_id = K_ENCODER;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(obs_current_q);
        engine_bottom = pad4(obs_current_q);
      end
      5'd3: begin
        engine_kernel_id = K_DECODER;
        engine_top = pad4(s_current_q);
      end
      5'd4: begin
        engine_kernel_id = K_DECODER;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(s_current_q);
        engine_bottom = pad4(obs_current_q);
      end
      5'd5: begin
        engine_kernel_id = K_DECODER;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(s_current_q);
        engine_bottom = pad4(obs_current_q);
      end
      5'd6: begin
        engine_kernel_id = K_POLICY;
        engine_top = pad4(s_current_q);
      end
      5'd7: begin
        engine_kernel_id = K_TRANSITION;
        engine_top = transition_top(s_current_q, action_onehot_q);
        engine_scalar_capture = CAPTURE_PRED_NEXT;
      end
      5'd8: begin
        engine_kernel_id = K_ENCODER;
        engine_top = pad4(obs_next_q);
        engine_scalar_capture = CAPTURE_S_HAT_NEXT;
      end
      5'd9: begin
        engine_kernel_id = K_ENCODER;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(obs_next_q);
        engine_bottom = pad4(obs_next_q);
      end
      5'd10: begin
        engine_kernel_id = K_ENCODER;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(obs_next_q);
        engine_bottom = pad4(obs_next_q);
      end
      5'd11: begin
        engine_kernel_id = K_DECODER;
        engine_top = pad4(s_next_q);
        engine_scalar_capture = CAPTURE_DECODED;
      end
      5'd12: begin
        engine_kernel_id = K_DECODER;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(s_next_q);
        engine_bottom = pad4(obs_next_q);
      end
      5'd13: begin
        engine_kernel_id = K_DECODER;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(s_next_q);
        engine_bottom = pad4(obs_next_q);
      end
      5'd14: begin
        engine_kernel_id = K_TRANSITION;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = transition_top(s_current_q, action_onehot_q);
        engine_bottom = pad4(s_next_q);
      end
      5'd15: begin
        engine_kernel_id = K_TRANSITION;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = transition_top(s_current_q, action_onehot_q);
        engine_bottom = pad4(s_next_q);
      end
      5'd16: begin
        engine_kernel_id = K_VALUE;
        engine_top = pad4(s_current_q);
      end
      5'd17: begin
        engine_kernel_id = K_VALUE;
        engine_top = pad4(s_next_q);
        engine_scalar_capture = CAPTURE_NEXT_G;
      end
      5'd18: begin
        engine_kernel_id = K_POLICY;
        engine_top = pad4(s_next_q);
      end
      5'd19: begin
        engine_kernel_id = K_VALUE;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_use_scalar_target = 1'b1;
        engine_top = pad4(s_current_q);
        engine_bottom = pad2(value_current_q);
      end
      5'd20: begin
        engine_kernel_id = K_VALUE;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_use_scalar_target = 1'b1;
        engine_top = pad4(s_current_q);
        engine_bottom = pad2(value_current_q);
      end
      5'd21: begin
        engine_kernel_id = K_VALUE;
        engine_top = pad4(s_current_q);
      end
      5'd22: begin
        engine_kernel_id = K_POLICY;
        engine_top = pad4(s_current_q);
      end
      5'd23: begin
        engine_kernel_id = K_POLICY;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(s_current_q);
        engine_bottom = pad2(policy_target_flat_i);
      end
      5'd24: begin
        engine_kernel_id = K_POLICY;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(s_current_q);
        engine_bottom = pad2(policy_target_flat_i);
      end
      default: begin end
    endcase

    engine_reset_state = reset_state_i || |(episode_reset_mask_q & kernel_reset_bit(engine_kernel_id));
  end

  aif_engine_top #(
    .HIDDEN(HIDDEN),
    .MAX_K(MAX_K),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_engine (
    .clk(clk),
    .rst_n(rst_n),
    .start_i(engine_start),
    .kernel_id_i(engine_kernel_id),
    .tick_count_i(engine_ticks),
    .alpha_ieee_i(engine_alpha),
    .gamma_ieee_i(engine_gamma),
    .clamp_top_i(engine_clamp_top),
    .clamp_bottom_i(engine_clamp_bottom),
    .reset_state_i(engine_reset_state),
    .top_obs_flat_i(engine_top),
    .bottom_obs_flat_i(engine_bottom),
    .scalar_capture_i(engine_scalar_capture),
    .use_scalar_efe_target_i(engine_use_scalar_target),
    .scalar_obs_next_flat_i(obs_next_q),
    .scalar_next_policy_probs_flat_i(done_q ? '0 : next_policy_probs_q),
    .scalar_reward_ieee_i(reward_q),
    .scalar_discount_ieee_i(discount_ieee_i),
    .scalar_epistemic_scale_ieee_i(epistemic_scale_ieee_i),
    .scalar_ambiguity_scale_ieee_i(ambiguity_scale_ieee_i),
    .busy_o(engine_busy),
    .done_o(engine_done),
    .kernel_id_o(internal_kernel_id_o),
    .bottom_state_flat_o(engine_bottom_state),
    .scalar_transition_error_ieee_o(scalar_transition_error),
    .scalar_decoder_recon_error_ieee_o(scalar_decoder_recon_error),
    .scalar_bootstrapped_efe_ieee_o(scalar_bootstrapped_efe),
    .scalar_epistemic_term_ieee_o(scalar_epistemic_term),
    .scalar_ambiguity_term_ieee_o(scalar_ambiguity_term),
    .scalar_efe_target_ieee_o(scalar_efe_target_ieee_o)
  );

  always_comb begin
    state_d = state_q;
    op_idx_d = op_idx_q;
    engine_start = 1'b0;
    obs_ready_o = 1'b0;
    action_valid_o = 1'b0;
    env_next_ready_o = 1'b0;
    done_o = 1'b0;

    unique case (state_q)
      S_WAIT_OBS: begin
        obs_ready_o = 1'b1;
        if (obs_valid_i) begin
          op_idx_d = 5'd0;
          state_d = S_START_OP;
        end
      end
      S_START_OP: begin
        engine_start = 1'b1;
        state_d = S_WAIT_OP;
      end
      S_WAIT_OP: begin
        if (engine_done) begin
          state_d = S_CAPTURE_OP;
        end
      end
      S_CAPTURE_OP: begin
        if (op_idx_q == 5'd6) begin
          state_d = S_ACTION;
        end else if (op_idx_q == OP_COUNT - 1) begin
          state_d = S_DONE;
        end else begin
          op_idx_d = op_idx_q + 5'd1;
          state_d = S_START_OP;
        end
      end
      S_ACTION: begin
        action_valid_o = 1'b1;
        if (action_ready_i) begin
          state_d = S_WAIT_NEXT;
        end
      end
      S_WAIT_NEXT: begin
        env_next_ready_o = 1'b1;
        if (env_next_valid_i) begin
          op_idx_d = 5'd7;
          state_d = S_START_OP;
        end
      end
      S_DONE: begin
        done_o = 1'b1;
        state_d = S_WAIT_OBS;
      end
      default: state_d = S_WAIT_OBS;
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q <= S_WAIT_OBS;
      op_idx_q <= 5'd0;
      obs_current_q <= '0;
      obs_next_q <= '0;
      reward_q <= 32'h0000_0000;
      done_q <= 1'b0;
      s_current_q <= '0;
      s_next_q <= '0;
      value_current_q <= '0;
      policy_logits_q <= '0;
      next_policy_logits_q <= '0;
      next_policy_probs_q <= forced_onehot(1'b0);
      value_after_learn_q <= '0;
      action_q <= 1'b0;
      action_onehot_q <= forced_onehot(1'b0);
      episode_reset_mask_q <= 5'b00000;
    end else begin
      state_q <= state_d;
      op_idx_q <= op_idx_d;

      if (state_q == S_START_OP) begin
        episode_reset_mask_q <= episode_reset_mask_q & ~kernel_reset_bit(engine_kernel_id);
      end

      if (state_q == S_WAIT_OBS && obs_valid_i && obs_ready_o) begin
        obs_current_q <= obs_flat_i;
      end

      if (state_q == S_WAIT_NEXT && env_next_valid_i && env_next_ready_o) begin
        obs_next_q <= env_next_obs_flat_i;
        reward_q <= env_reward_ieee_i;
        done_q <= env_done_i;
      end

      if (state_q == S_DONE && done_q) begin
        episode_reset_mask_q <= 5'b11111;
      end

      if (state_q == S_WAIT_OP && engine_done) begin
        unique case (op_idx_q)
          5'd0: s_current_q <= engine_bottom_state[32*4-1:0];
          5'd6: begin
            policy_logits_q <= engine_bottom_state[32*2-1:0];
            action_q <= force_action_valid_i ? force_action_i : argmax_action;
            action_onehot_q <= force_action_valid_i ? forced_onehot(force_action_i) : argmax_action_onehot;
          end
          5'd8: s_next_q <= engine_bottom_state[32*4-1:0];
          5'd18: begin
            next_policy_logits_q <= engine_bottom_state[32*2-1:0];
            next_policy_probs_q <= next_argmax_onehot;
          end
          5'd16: value_current_q <= engine_bottom_state[32*2-1:0];
          5'd21: value_after_learn_q <= engine_bottom_state[32*2-1:0];
          default: begin end
        endcase
      end
    end
  end

  assign busy_o = (state_q != S_WAIT_OBS) || engine_busy;
  assign episode_done_o = done_q;
  assign internal_op_index_o = op_idx_q;
  assign internal_op_done_o = (state_q == S_WAIT_OP) && engine_done;
  assign internal_bottom_state_flat_o = engine_bottom_state;
  assign action_o = action_q;
  assign action_onehot_flat_o = action_onehot_q;
  assign policy_logits_flat_o = policy_logits_q;
  assign next_policy_probs_flat_o = next_policy_probs_q;
  assign value_after_learn_flat_o = value_after_learn_q;

endmodule

`default_nettype wire
