// ======================================================================
// aif_scalar_terms.sv
//
// Float32 scalar glue for the first Algorithm-1 hardware substrate:
//   transition_error = mean((s_hat_next - pred_next_state)^2)
//   decoder_error    = mean((obs_next - decoded_obs_next)^2)
//   bootstrap        = dot(next_policy_probs, next_g)
//   efe_target       = reward + ep_scale*transition_error
//                      - ambiguity_scale*decoder_error
//                      + discount*bootstrap
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

module aif_mean_square_error4 (
  input  logic [31:0] a0_ieee,
  input  logic [31:0] a1_ieee,
  input  logic [31:0] a2_ieee,
  input  logic [31:0] a3_ieee,
  input  logic [31:0] b0_ieee,
  input  logic [31:0] b1_ieee,
  input  logic [31:0] b2_ieee,
  input  logic [31:0] b3_ieee,
  output logic [31:0] mse_ieee
);
  localparam logic [31:0] ONE_QUARTER = 32'h3E80_0000;
  logic [32:0] a_rec [4];
  logic [32:0] b_rec [4];
  logic [32:0] diff_rec [4];
  logic [32:0] sq_rec [4];
  logic [32:0] sum01_rec, sum23_rec, sum_rec;
  logic [32:0] quarter_rec, mse_rec;
  logic [4:0] unused_flags [8];

  hf_f2rec32 A0 (.in_ieee(a0_ieee), .out_rec(a_rec[0]));
  hf_f2rec32 A1 (.in_ieee(a1_ieee), .out_rec(a_rec[1]));
  hf_f2rec32 A2 (.in_ieee(a2_ieee), .out_rec(a_rec[2]));
  hf_f2rec32 A3 (.in_ieee(a3_ieee), .out_rec(a_rec[3]));
  hf_f2rec32 B0 (.in_ieee(b0_ieee), .out_rec(b_rec[0]));
  hf_f2rec32 B1 (.in_ieee(b1_ieee), .out_rec(b_rec[1]));
  hf_f2rec32 B2 (.in_ieee(b2_ieee), .out_rec(b_rec[2]));
  hf_f2rec32 B3 (.in_ieee(b3_ieee), .out_rec(b_rec[3]));
  hf_f2rec32 Q  (.in_ieee(ONE_QUARTER), .out_rec(quarter_rec));

  hf_add32 D0 (.subOp(1'b1), .rnd_mode(3'b000), .a_rec(a_rec[0]), .b_rec(b_rec[0]), .sum_rec(diff_rec[0]), .flags(unused_flags[0]));
  hf_add32 D1 (.subOp(1'b1), .rnd_mode(3'b000), .a_rec(a_rec[1]), .b_rec(b_rec[1]), .sum_rec(diff_rec[1]), .flags(unused_flags[1]));
  hf_add32 D2 (.subOp(1'b1), .rnd_mode(3'b000), .a_rec(a_rec[2]), .b_rec(b_rec[2]), .sum_rec(diff_rec[2]), .flags(unused_flags[2]));
  hf_add32 D3 (.subOp(1'b1), .rnd_mode(3'b000), .a_rec(a_rec[3]), .b_rec(b_rec[3]), .sum_rec(diff_rec[3]), .flags(unused_flags[3]));

  hf_mul32 S0 (.rnd_mode(3'b000), .a_rec(diff_rec[0]), .b_rec(diff_rec[0]), .prod_rec(sq_rec[0]), .flags(unused_flags[4]));
  hf_mul32 S1 (.rnd_mode(3'b000), .a_rec(diff_rec[1]), .b_rec(diff_rec[1]), .prod_rec(sq_rec[1]), .flags(unused_flags[5]));
  hf_mul32 S2 (.rnd_mode(3'b000), .a_rec(diff_rec[2]), .b_rec(diff_rec[2]), .prod_rec(sq_rec[2]), .flags(unused_flags[6]));
  hf_mul32 S3 (.rnd_mode(3'b000), .a_rec(diff_rec[3]), .b_rec(diff_rec[3]), .prod_rec(sq_rec[3]), .flags(unused_flags[7]));

  hf_add32 A01 (.subOp(1'b0), .rnd_mode(3'b000), .a_rec(sq_rec[0]), .b_rec(sq_rec[1]), .sum_rec(sum01_rec), .flags());
  hf_add32 A23 (.subOp(1'b0), .rnd_mode(3'b000), .a_rec(sq_rec[2]), .b_rec(sq_rec[3]), .sum_rec(sum23_rec), .flags());
  hf_add32 AS  (.subOp(1'b0), .rnd_mode(3'b000), .a_rec(sum01_rec), .b_rec(sum23_rec), .sum_rec(sum_rec), .flags());
  hf_mul32 AVG (.rnd_mode(3'b000), .a_rec(sum_rec), .b_rec(quarter_rec), .prod_rec(mse_rec), .flags());
  hf_rec2f32 OUT (.in_rec(mse_rec), .out_ieee(mse_ieee));
endmodule


module aif_dot2 (
  input  logic [31:0] a0_ieee,
  input  logic [31:0] a1_ieee,
  input  logic [31:0] b0_ieee,
  input  logic [31:0] b1_ieee,
  output logic [31:0] dot_ieee
);
  logic [32:0] a0_rec, a1_rec, b0_rec, b1_rec;
  logic [32:0] p0_rec, p1_rec, dot_rec;

  hf_f2rec32 A0 (.in_ieee(a0_ieee), .out_rec(a0_rec));
  hf_f2rec32 A1 (.in_ieee(a1_ieee), .out_rec(a1_rec));
  hf_f2rec32 B0 (.in_ieee(b0_ieee), .out_rec(b0_rec));
  hf_f2rec32 B1 (.in_ieee(b1_ieee), .out_rec(b1_rec));
  hf_mul32 P0 (.rnd_mode(3'b000), .a_rec(a0_rec), .b_rec(b0_rec), .prod_rec(p0_rec), .flags());
  hf_mul32 P1 (.rnd_mode(3'b000), .a_rec(a1_rec), .b_rec(b1_rec), .prod_rec(p1_rec), .flags());
  hf_add32 SUM (.subOp(1'b0), .rnd_mode(3'b000), .a_rec(p0_rec), .b_rec(p1_rec), .sum_rec(dot_rec), .flags());
  hf_rec2f32 OUT (.in_rec(dot_rec), .out_ieee(dot_ieee));
endmodule


module aif_scalar_terms (
  input  logic [32*4-1:0] pred_next_state_flat_i,
  input  logic [32*4-1:0] s_hat_next_flat_i,
  input  logic [32*4-1:0] decoded_obs_flat_i,
  input  logic [32*4-1:0] obs_next_flat_i,
  input  logic [32*2-1:0] next_policy_probs_flat_i,
  input  logic [32*2-1:0] next_g_flat_i,
  input  logic [31:0] reward_ieee_i,
  input  logic [31:0] discount_ieee_i,
  input  logic [31:0] epistemic_scale_ieee_i,
  input  logic [31:0] ambiguity_scale_ieee_i,

  output logic [31:0] transition_error_ieee_o,
  output logic [31:0] decoder_recon_error_ieee_o,
  output logic [31:0] bootstrapped_efe_ieee_o,
  output logic [31:0] epistemic_term_ieee_o,
  output logic [31:0] ambiguity_term_ieee_o,
  output logic [31:0] efe_target_ieee_o
);
  logic [32:0] transition_error_rec, decoder_error_rec, bootstrap_rec;
  logic [32:0] reward_rec, discount_rec, epistemic_scale_rec, ambiguity_scale_rec;
  logic [32:0] epistemic_rec, ambiguity_rec, discounted_bootstrap_rec;
  logic [32:0] reward_plus_epistemic_rec, minus_ambiguity_rec, efe_target_rec;

  aif_mean_square_error4 TRANS_ERR (
    .a0_ieee(s_hat_next_flat_i[32*0 +: 32]),
    .a1_ieee(s_hat_next_flat_i[32*1 +: 32]),
    .a2_ieee(s_hat_next_flat_i[32*2 +: 32]),
    .a3_ieee(s_hat_next_flat_i[32*3 +: 32]),
    .b0_ieee(pred_next_state_flat_i[32*0 +: 32]),
    .b1_ieee(pred_next_state_flat_i[32*1 +: 32]),
    .b2_ieee(pred_next_state_flat_i[32*2 +: 32]),
    .b3_ieee(pred_next_state_flat_i[32*3 +: 32]),
    .mse_ieee(transition_error_ieee_o)
  );

  aif_mean_square_error4 DEC_ERR (
    .a0_ieee(obs_next_flat_i[32*0 +: 32]),
    .a1_ieee(obs_next_flat_i[32*1 +: 32]),
    .a2_ieee(obs_next_flat_i[32*2 +: 32]),
    .a3_ieee(obs_next_flat_i[32*3 +: 32]),
    .b0_ieee(decoded_obs_flat_i[32*0 +: 32]),
    .b1_ieee(decoded_obs_flat_i[32*1 +: 32]),
    .b2_ieee(decoded_obs_flat_i[32*2 +: 32]),
    .b3_ieee(decoded_obs_flat_i[32*3 +: 32]),
    .mse_ieee(decoder_recon_error_ieee_o)
  );

  aif_dot2 BOOTSTRAP (
    .a0_ieee(next_policy_probs_flat_i[32*0 +: 32]),
    .a1_ieee(next_policy_probs_flat_i[32*1 +: 32]),
    .b0_ieee(next_g_flat_i[32*0 +: 32]),
    .b1_ieee(next_g_flat_i[32*1 +: 32]),
    .dot_ieee(bootstrapped_efe_ieee_o)
  );

  hf_f2rec32 TE (.in_ieee(transition_error_ieee_o), .out_rec(transition_error_rec));
  hf_f2rec32 DE (.in_ieee(decoder_recon_error_ieee_o), .out_rec(decoder_error_rec));
  hf_f2rec32 BS (.in_ieee(bootstrapped_efe_ieee_o), .out_rec(bootstrap_rec));
  hf_f2rec32 RW (.in_ieee(reward_ieee_i), .out_rec(reward_rec));
  hf_f2rec32 DC (.in_ieee(discount_ieee_i), .out_rec(discount_rec));
  hf_f2rec32 ES (.in_ieee(epistemic_scale_ieee_i), .out_rec(epistemic_scale_rec));
  hf_f2rec32 AS (.in_ieee(ambiguity_scale_ieee_i), .out_rec(ambiguity_scale_rec));

  hf_mul32 M_EP (.rnd_mode(3'b000), .a_rec(epistemic_scale_rec), .b_rec(transition_error_rec), .prod_rec(epistemic_rec), .flags());
  hf_mul32 M_AM (.rnd_mode(3'b000), .a_rec(ambiguity_scale_rec), .b_rec(decoder_error_rec), .prod_rec(ambiguity_rec), .flags());
  hf_mul32 M_BT (.rnd_mode(3'b000), .a_rec(discount_rec), .b_rec(bootstrap_rec), .prod_rec(discounted_bootstrap_rec), .flags());

  hf_rec2f32 EP_OUT (.in_rec(epistemic_rec), .out_ieee(epistemic_term_ieee_o));
  hf_rec2f32 AM_OUT (.in_rec(ambiguity_rec), .out_ieee(ambiguity_term_ieee_o));

  hf_add32 ADD_EP (.subOp(1'b0), .rnd_mode(3'b000), .a_rec(reward_rec), .b_rec(epistemic_rec), .sum_rec(reward_plus_epistemic_rec), .flags());
  hf_add32 SUB_AM (.subOp(1'b1), .rnd_mode(3'b000), .a_rec(reward_plus_epistemic_rec), .b_rec(ambiguity_rec), .sum_rec(minus_ambiguity_rec), .flags());
  hf_add32 ADD_BT (.subOp(1'b0), .rnd_mode(3'b000), .a_rec(minus_ambiguity_rec), .b_rec(discounted_bootstrap_rec), .sum_rec(efe_target_rec), .flags());
  hf_rec2f32 TARGET_OUT (.in_rec(efe_target_rec), .out_ieee(efe_target_ieee_o));
endmodule

`default_nettype wire
