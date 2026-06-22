// ======================================================================
// aif_engine_top.sv
//
// First synthesizable Algorithm-1 substrate wrapper. It owns five mortal
// online PC subnetworks:
//   0 encoder, 1 decoder, 2 G/value, 3 policy, 4 transition.
//
// This wrapper accepts one op/control record at a time while the five engines
// preserve their local state/weights across calls. It also owns the first
// Algorithm-1 scalar datapath: transition/decoder/value/policy observations can
// be captured from PC engine outputs, converted into an EFE target, and used as
// the bottom clamp for G_psi.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

`ifndef SYNTH_SANITY_ZERO_THETA
import theta_init_pkg::*;
`endif

module aif_engine_top #(
  parameter int HIDDEN = 4,
  parameter int MAX_K = 8,
  parameter int TICK_COUNT_W = 16
)(
  input  logic clk,
  input  logic rst_n,

  input  logic start_i,
  input  logic [2:0] kernel_id_i,
  input  logic [TICK_COUNT_W-1:0] tick_count_i,
  input  logic [31:0] alpha_ieee_i,
  input  logic [31:0] gamma_ieee_i,
  input  logic clamp_top_i,
  input  logic clamp_bottom_i,
  input  logic reset_state_i,
  input  logic [32*MAX_K-1:0] top_obs_flat_i,
  input  logic [32*MAX_K-1:0] bottom_obs_flat_i,
  input  logic [2:0] scalar_capture_i,
  input  logic use_scalar_efe_target_i,
  input  logic [32*4-1:0] scalar_obs_next_flat_i,
  input  logic [32*2-1:0] scalar_next_policy_probs_flat_i,
  input  logic [31:0] scalar_reward_ieee_i,
  input  logic [31:0] scalar_discount_ieee_i,
  input  logic [31:0] scalar_epistemic_scale_ieee_i,
  input  logic [31:0] scalar_ambiguity_scale_ieee_i,

  output logic busy_o,
  output logic done_o,
  output logic [2:0] kernel_id_o,
  output logic [32*MAX_K-1:0] bottom_state_flat_o,
  output logic [31:0] scalar_transition_error_ieee_o,
  output logic [31:0] scalar_decoder_recon_error_ieee_o,
  output logic [31:0] scalar_bootstrapped_efe_ieee_o,
  output logic [31:0] scalar_epistemic_term_ieee_o,
  output logic [31:0] scalar_ambiguity_term_ieee_o,
  output logic [31:0] scalar_efe_target_ieee_o
);
  localparam int NUM_LAYERS = 3;
  localparam int K_ENCODER[NUM_LAYERS]    = '{4, HIDDEN, 4};
  localparam int K_DECODER[NUM_LAYERS]    = '{4, HIDDEN, 4};
  localparam int K_VALUE[NUM_LAYERS]      = '{2, HIDDEN, 4};
  localparam int K_POLICY[NUM_LAYERS]     = '{2, HIDDEN, 4};
  localparam int K_TRANSITION[NUM_LAYERS] = '{4, HIDDEN, 6};

`ifdef SYNTH_SANITY_ZERO_THETA
  localparam logic [31:0] ENCODER_THETA_L0    [4][HIDDEN] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] ENCODER_THETA_L1    [HIDDEN][4] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] DECODER_THETA_L0    [4][HIDDEN] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] DECODER_THETA_L1    [HIDDEN][4] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] VALUE_THETA_L0      [2][HIDDEN] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] VALUE_THETA_L1      [HIDDEN][4] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] POLICY_THETA_L0     [2][HIDDEN] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] POLICY_THETA_L1     [HIDDEN][4] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] TRANSITION_THETA_L0 [4][HIDDEN] = '{default:'{default:32'h0000_0000}};
  localparam logic [31:0] TRANSITION_THETA_L1 [HIDDEN][6] = '{default:'{default:32'h0000_0000}};
`endif

  localparam act_kind_e ACT_OBS[NUM_LAYERS]   = '{ACT_LINEAR, ACT_RELU, ACT_LINEAR};
  localparam act_kind_e ACT_Q[NUM_LAYERS]     = '{ACT_RELU, ACT_LINEAR, ACT_LINEAR};
  localparam act_kind_e ACT_TRANS[NUM_LAYERS] = '{ACT_LINEAR, ACT_RELU, ACT_LINEAR};

  typedef enum logic [1:0] {
    S_IDLE,
    S_START,
    S_WAIT,
    S_DONE
  } state_e;

  state_e state_q, state_d;

  logic [2:0] kernel_q, kernel_d;
  logic [TICK_COUNT_W-1:0] ticks_q;
  logic [31:0] alpha_q, gamma_q;
  logic clamp_top_q, clamp_bottom_q, reset_state_q;
  logic [32*MAX_K-1:0] top_q, bottom_q;
  logic [2:0] scalar_capture_q;
  logic [32*4-1:0] scalar_pred_next_state_q;
  logic [32*4-1:0] scalar_s_hat_next_q;
  logic [32*4-1:0] scalar_decoded_obs_q;
  logic [32*2-1:0] scalar_next_g_q;
  logic [32*MAX_K-1:0] bottom_latch_value;

  logic start_encoder, start_decoder, start_value, start_policy, start_transition;
  logic busy_encoder, busy_decoder, busy_value, busy_policy, busy_transition;
  logic done_encoder, done_decoder, done_value, done_policy, done_transition;
  logic [32*MAX_K-1:0] bottom_encoder, bottom_decoder, bottom_value, bottom_policy, bottom_transition;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] unused_encoder_all, unused_decoder_all;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] unused_value_all, unused_policy_all, unused_transition_all;

  logic selected_done;
  logic selected_busy;
  logic [32*MAX_K-1:0] selected_bottom_flat;

  localparam logic [2:0] CAPTURE_NONE       = 3'd0;
  localparam logic [2:0] CAPTURE_PRED_NEXT  = 3'd1;
  localparam logic [2:0] CAPTURE_S_HAT_NEXT = 3'd2;
  localparam logic [2:0] CAPTURE_DECODED    = 3'd3;
  localparam logic [2:0] CAPTURE_NEXT_G     = 3'd4;

  always_comb begin
    bottom_latch_value = bottom_obs_flat_i;
    if (use_scalar_efe_target_i && kernel_id_i == 3'd2 && clamp_bottom_i) begin
      bottom_latch_value[32*0 +: 32] = scalar_efe_target_ieee_o;
    end
  end

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_ENCODER), .M0(0), .ACT_LUT(ACT_OBS),
    .THETA_L0_PARAM(ENCODER_THETA_L0), .THETA_L1_PARAM(ENCODER_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_encoder (
    .clk(clk), .rst_n(rst_n), .start_i(start_encoder), .tick_count_i(ticks_q),
    .alpha_ieee_i(alpha_q), .gamma_ieee_i(gamma_q),
    .clamp_top_i(clamp_top_q), .clamp_bottom_i(clamp_bottom_q), .reset_state_i(reset_state_q),
    .top_obs_flat_i(top_q), .bottom_obs_flat_i(bottom_q),
    .busy_o(busy_encoder), .done_o(done_encoder), .bottom_state_flat_o(bottom_encoder),
    .x_state_flat_all_o(unused_encoder_all)
  );

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_DECODER), .M0(0), .ACT_LUT(ACT_OBS),
    .THETA_L0_PARAM(DECODER_THETA_L0), .THETA_L1_PARAM(DECODER_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_decoder (
    .clk(clk), .rst_n(rst_n), .start_i(start_decoder), .tick_count_i(ticks_q),
    .alpha_ieee_i(alpha_q), .gamma_ieee_i(gamma_q),
    .clamp_top_i(clamp_top_q), .clamp_bottom_i(clamp_bottom_q), .reset_state_i(reset_state_q),
    .top_obs_flat_i(top_q), .bottom_obs_flat_i(bottom_q),
    .busy_o(busy_decoder), .done_o(done_decoder), .bottom_state_flat_o(bottom_decoder),
    .x_state_flat_all_o(unused_decoder_all)
  );

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_VALUE), .M0(0), .ACT_LUT(ACT_Q),
    .THETA_L0_PARAM(VALUE_THETA_L0), .THETA_L1_PARAM(VALUE_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_value (
    .clk(clk), .rst_n(rst_n), .start_i(start_value), .tick_count_i(ticks_q),
    .alpha_ieee_i(alpha_q), .gamma_ieee_i(gamma_q),
    .clamp_top_i(clamp_top_q), .clamp_bottom_i(clamp_bottom_q), .reset_state_i(reset_state_q),
    .top_obs_flat_i(top_q), .bottom_obs_flat_i(bottom_q),
    .busy_o(busy_value), .done_o(done_value), .bottom_state_flat_o(bottom_value),
    .x_state_flat_all_o(unused_value_all)
  );

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_POLICY), .M0(0), .ACT_LUT(ACT_Q),
    .THETA_L0_PARAM(POLICY_THETA_L0), .THETA_L1_PARAM(POLICY_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_policy (
    .clk(clk), .rst_n(rst_n), .start_i(start_policy), .tick_count_i(ticks_q),
    .alpha_ieee_i(alpha_q), .gamma_ieee_i(gamma_q),
    .clamp_top_i(clamp_top_q), .clamp_bottom_i(clamp_bottom_q), .reset_state_i(reset_state_q),
    .top_obs_flat_i(top_q), .bottom_obs_flat_i(bottom_q),
    .busy_o(busy_policy), .done_o(done_policy), .bottom_state_flat_o(bottom_policy),
    .x_state_flat_all_o(unused_policy_all)
  );

  online_pc_engine_top #(
    .NUM_LAYERS(NUM_LAYERS), .MAX_K(MAX_K), .K_LUT(K_TRANSITION), .M0(0), .ACT_LUT(ACT_TRANS),
    .THETA_L0_PARAM(TRANSITION_THETA_L0), .THETA_L1_PARAM(TRANSITION_THETA_L1),
    .TICK_COUNT_W(TICK_COUNT_W)
  ) u_transition (
    .clk(clk), .rst_n(rst_n), .start_i(start_transition), .tick_count_i(ticks_q),
    .alpha_ieee_i(alpha_q), .gamma_ieee_i(gamma_q),
    .clamp_top_i(clamp_top_q), .clamp_bottom_i(clamp_bottom_q), .reset_state_i(reset_state_q),
    .top_obs_flat_i(top_q), .bottom_obs_flat_i(bottom_q),
    .busy_o(busy_transition), .done_o(done_transition), .bottom_state_flat_o(bottom_transition),
    .x_state_flat_all_o(unused_transition_all)
  );

  aif_scalar_terms u_scalar_terms (
    .pred_next_state_flat_i(scalar_pred_next_state_q),
    .s_hat_next_flat_i(scalar_s_hat_next_q),
    .decoded_obs_flat_i(scalar_decoded_obs_q),
    .obs_next_flat_i(scalar_obs_next_flat_i),
    .next_policy_probs_flat_i(scalar_next_policy_probs_flat_i),
    .next_g_flat_i(scalar_next_g_q),
    .reward_ieee_i(scalar_reward_ieee_i),
    .discount_ieee_i(scalar_discount_ieee_i),
    .epistemic_scale_ieee_i(scalar_epistemic_scale_ieee_i),
    .ambiguity_scale_ieee_i(scalar_ambiguity_scale_ieee_i),
    .transition_error_ieee_o(scalar_transition_error_ieee_o),
    .decoder_recon_error_ieee_o(scalar_decoder_recon_error_ieee_o),
    .bootstrapped_efe_ieee_o(scalar_bootstrapped_efe_ieee_o),
    .epistemic_term_ieee_o(scalar_epistemic_term_ieee_o),
    .ambiguity_term_ieee_o(scalar_ambiguity_term_ieee_o),
    .efe_target_ieee_o(scalar_efe_target_ieee_o)
  );

  always_comb begin
    unique case (kernel_q)
      3'd0: begin
        selected_done = done_encoder;
        selected_busy = busy_encoder;
        selected_bottom_flat = bottom_encoder;
      end
      3'd1: begin
        selected_done = done_decoder;
        selected_busy = busy_decoder;
        selected_bottom_flat = bottom_decoder;
      end
      3'd2: begin
        selected_done = done_value;
        selected_busy = busy_value;
        selected_bottom_flat = bottom_value;
      end
      3'd3: begin
        selected_done = done_policy;
        selected_busy = busy_policy;
        selected_bottom_flat = bottom_policy;
      end
      3'd4: begin
        selected_done = done_transition;
        selected_busy = busy_transition;
        selected_bottom_flat = bottom_transition;
      end
      default: begin
        selected_done = 1'b0;
        selected_busy = 1'b0;
        selected_bottom_flat = '0;
      end
    endcase
  end

  assign bottom_state_flat_o = selected_bottom_flat;

  always_comb begin
    state_d = state_q;
    kernel_d = kernel_q;
    start_encoder = 1'b0;
    start_decoder = 1'b0;
    start_value = 1'b0;
    start_policy = 1'b0;
    start_transition = 1'b0;
    done_o = 1'b0;

    unique case (state_q)
      S_IDLE: begin
        if (start_i) begin
          kernel_d = kernel_id_i;
          state_d = S_START;
        end
      end

      S_START: begin
        unique case (kernel_q)
          3'd0: start_encoder = 1'b1;
          3'd1: start_decoder = 1'b1;
          3'd2: start_value = 1'b1;
          3'd3: start_policy = 1'b1;
          3'd4: start_transition = 1'b1;
          default: begin end
        endcase
        state_d = S_WAIT;
      end

      S_WAIT: begin
        if (selected_done) begin
          state_d = S_DONE;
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
      kernel_q <= 3'd0;
      ticks_q <= '0;
      alpha_q <= 32'h0000_0000;
      gamma_q <= 32'h0000_0000;
      clamp_top_q <= 1'b0;
      clamp_bottom_q <= 1'b0;
      reset_state_q <= 1'b0;
      top_q <= '0;
      bottom_q <= '0;
      scalar_capture_q <= CAPTURE_NONE;
      scalar_pred_next_state_q <= '0;
      scalar_s_hat_next_q <= '0;
      scalar_decoded_obs_q <= '0;
      scalar_next_g_q <= '0;
    end else begin
      state_q <= state_d;
      kernel_q <= kernel_d;

      if (state_q == S_IDLE && start_i) begin
        ticks_q <= tick_count_i;
        alpha_q <= alpha_ieee_i;
        gamma_q <= gamma_ieee_i;
        clamp_top_q <= clamp_top_i;
        clamp_bottom_q <= clamp_bottom_i;
        reset_state_q <= reset_state_i;
        top_q <= top_obs_flat_i;
        bottom_q <= bottom_latch_value;
        scalar_capture_q <= scalar_capture_i;
        if (reset_state_i) begin
          scalar_capture_q <= CAPTURE_NONE;
          scalar_pred_next_state_q <= '0;
          scalar_s_hat_next_q <= '0;
          scalar_decoded_obs_q <= '0;
          scalar_next_g_q <= '0;
        end
      end

      if (state_q == S_WAIT && selected_done && !reset_state_q) begin
        unique case (scalar_capture_q)
          CAPTURE_PRED_NEXT: begin
            scalar_pred_next_state_q <= selected_bottom_flat[32*4-1:0];
          end
          CAPTURE_S_HAT_NEXT: begin
            scalar_s_hat_next_q <= selected_bottom_flat[32*4-1:0];
          end
          CAPTURE_DECODED: begin
            scalar_decoded_obs_q <= selected_bottom_flat[32*4-1:0];
          end
          CAPTURE_NEXT_G: begin
            scalar_next_g_q <= selected_bottom_flat[32*2-1:0];
          end
          default: begin end
        endcase
      end
    end
  end

  assign busy_o = (state_q != S_IDLE) || selected_busy;
  assign kernel_id_o = kernel_q;

endmodule

`default_nettype wire
