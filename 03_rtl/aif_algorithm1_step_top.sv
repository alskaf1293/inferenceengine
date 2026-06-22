// ======================================================================
// aif_algorithm1_step_top.sv
//
// One-step Algorithm-1 controller around aif_engine_top. The five PC kernels
// still live and learn inside aif_engine_top; this module supplies the op
// sequence for a single environment transition:
//   encode/decode current, policy query, transition predict,
//   encode/decode next, transition learn, value target/update, policy update.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

module aif_algorithm1_step_top #(
  parameter int HIDDEN = 4,
  parameter int MAX_K = 8,
  parameter int TICK_COUNT_W = 16
)(
  input  logic clk,
  input  logic rst_n,

  input  logic start_i,
  input  logic reset_state_i,
  input  logic [TICK_COUNT_W-1:0] query_ticks_i,
  input  logic [TICK_COUNT_W-1:0] infer_ticks_i,
  input  logic [TICK_COUNT_W-1:0] learn_ticks_i,
  input  logic [31:0] alpha_learn_ieee_i,
  input  logic [31:0] gamma_infer_ieee_i,
  input  logic [31:0] reward_ieee_i,
  input  logic [31:0] discount_ieee_i,
  input  logic [31:0] epistemic_scale_ieee_i,
  input  logic [31:0] ambiguity_scale_ieee_i,
  input  logic [32*4-1:0] obs_current_flat_i,
  input  logic [32*4-1:0] obs_next_flat_i,
  input  logic [32*2-1:0] action_onehot_flat_i,
  input  logic [32*2-1:0] policy_target_flat_i,
  input  logic [32*2-1:0] next_policy_probs_flat_i,

  output logic busy_o,
  output logic done_o,
  output logic [4:0] internal_op_index_o,
  output logic internal_op_done_o,
  output logic [2:0] internal_kernel_id_o,
  output logic [32*MAX_K-1:0] internal_bottom_state_flat_o,
  output logic [31:0] scalar_efe_target_ieee_o,
  output logic [32*2-1:0] policy_logits_flat_o,
  output logic [32*2-1:0] value_after_learn_flat_o
);
  localparam int OP_COUNT = 25;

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
    S_IDLE,
    S_START,
    S_WAIT,
    S_CAPTURE,
    S_DONE
  } state_e;

  state_e state_q, state_d;
  logic [4:0] op_idx_q, op_idx_d;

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

  logic [32*4-1:0] s_current_q;
  logic [32*4-1:0] s_next_q;
  logic [32*2-1:0] value_current_q;
  logic [32*2-1:0] policy_logits_q;
  logic [32*2-1:0] value_after_learn_q;

  function automatic [32*MAX_K-1:0] pad4(input logic [32*4-1:0] x);
    pad4 = '0;
    pad4[32*4-1:0] = x;
  endfunction

  function automatic [32*MAX_K-1:0] pad2(input logic [32*2-1:0] x);
    pad2 = '0;
    pad2[32*2-1:0] = x;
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

  always_comb begin
    engine_kernel_id = K_ENCODER;
    engine_ticks = query_ticks_i;
    engine_alpha = 32'h0000_0000;
    engine_gamma = gamma_infer_ieee_i;
    engine_clamp_top = 1'b1;
    engine_clamp_bottom = 1'b0;
    engine_reset_state = reset_state_i && (op_idx_q == 5'd0);
    engine_top = '0;
    engine_bottom = '0;
    engine_scalar_capture = CAPTURE_NONE;
    engine_use_scalar_target = 1'b0;

    unique case (op_idx_q)
      5'd0: begin
        engine_kernel_id = K_ENCODER;
        engine_top = pad4(obs_current_flat_i);
      end
      5'd1: begin
        engine_kernel_id = K_ENCODER;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(obs_current_flat_i);
        engine_bottom = pad4(obs_current_flat_i);
      end
      5'd2: begin
        engine_kernel_id = K_ENCODER;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(obs_current_flat_i);
        engine_bottom = pad4(obs_current_flat_i);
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
        engine_bottom = pad4(obs_current_flat_i);
      end
      5'd5: begin
        engine_kernel_id = K_DECODER;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(s_current_q);
        engine_bottom = pad4(obs_current_flat_i);
      end
      5'd6: begin
        engine_kernel_id = K_POLICY;
        engine_top = pad4(s_current_q);
      end
      5'd7: begin
        engine_kernel_id = K_TRANSITION;
        engine_top = transition_top(s_current_q, action_onehot_flat_i);
        engine_scalar_capture = CAPTURE_PRED_NEXT;
      end
      5'd8: begin
        engine_kernel_id = K_ENCODER;
        engine_top = pad4(obs_next_flat_i);
        engine_scalar_capture = CAPTURE_S_HAT_NEXT;
      end
      5'd9: begin
        engine_kernel_id = K_ENCODER;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(obs_next_flat_i);
        engine_bottom = pad4(obs_next_flat_i);
      end
      5'd10: begin
        engine_kernel_id = K_ENCODER;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(obs_next_flat_i);
        engine_bottom = pad4(obs_next_flat_i);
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
        engine_bottom = pad4(obs_next_flat_i);
      end
      5'd13: begin
        engine_kernel_id = K_DECODER;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = pad4(s_next_q);
        engine_bottom = pad4(obs_next_flat_i);
      end
      5'd14: begin
        engine_kernel_id = K_TRANSITION;
        engine_ticks = infer_ticks_i;
        engine_clamp_bottom = 1'b1;
        engine_top = transition_top(s_current_q, action_onehot_flat_i);
        engine_bottom = pad4(s_next_q);
      end
      5'd15: begin
        engine_kernel_id = K_TRANSITION;
        engine_ticks = learn_ticks_i;
        engine_alpha = alpha_learn_ieee_i;
        engine_gamma = 32'h0000_0000;
        engine_clamp_bottom = 1'b1;
        engine_top = transition_top(s_current_q, action_onehot_flat_i);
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
    .scalar_obs_next_flat_i(obs_next_flat_i),
    .scalar_next_policy_probs_flat_i(next_policy_probs_flat_i),
    .scalar_reward_ieee_i(reward_ieee_i),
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
    done_o = 1'b0;

    unique case (state_q)
      S_IDLE: begin
        if (start_i) begin
          op_idx_d = 5'd0;
          state_d = S_START;
        end
      end
      S_START: begin
        engine_start = 1'b1;
        state_d = S_WAIT;
      end
      S_WAIT: begin
        if (engine_done) begin
          state_d = S_CAPTURE;
        end
      end
      S_CAPTURE: begin
        if (op_idx_q == OP_COUNT - 1) begin
          state_d = S_DONE;
        end else begin
          op_idx_d = op_idx_q + 5'd1;
          state_d = S_START;
        end
      end
      S_DONE: begin
        done_o = 1'b1;
        state_d = S_IDLE;
      end
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      op_idx_q <= 5'd0;
      s_current_q <= '0;
      s_next_q <= '0;
      value_current_q <= '0;
      policy_logits_q <= '0;
      value_after_learn_q <= '0;
    end else begin
      state_q <= state_d;
      op_idx_q <= op_idx_d;

      if (state_q == S_WAIT && engine_done) begin
        unique case (op_idx_q)
          5'd0: s_current_q <= engine_bottom_state[32*4-1:0];
          5'd6: policy_logits_q <= engine_bottom_state[32*2-1:0];
          5'd8: s_next_q <= engine_bottom_state[32*4-1:0];
          5'd16: value_current_q <= engine_bottom_state[32*2-1:0];
          5'd21: value_after_learn_q <= engine_bottom_state[32*2-1:0];
          default: begin end
        endcase
      end
    end
  end

  assign busy_o = (state_q != S_IDLE) || engine_busy;
  assign internal_op_index_o = op_idx_q;
  assign internal_op_done_o = (state_q == S_WAIT) && engine_done;
  assign internal_bottom_state_flat_o = engine_bottom_state;
  assign policy_logits_flat_o = policy_logits_q;
  assign value_after_learn_flat_o = value_after_learn_q;

endmodule

`default_nettype wire
