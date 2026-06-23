// ======================================================================
// tb_aif_scalar_terms.sv
//
// File-driven checker for aif_scalar_terms. DATA rows:
//   idx reward discount epistemic_scale ambiguity_scale
//   pred_next_state[4] s_hat_next[4] decoded_obs[4] obs_next[4]
//   next_policy_probs[2] next_g[2]
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_aif_scalar_terms #(
  parameter int ROWS = 2
);
  `include "03_rtl/tb/common/tb_logger.sv"

  function automatic [31:0] f2b(input real r);
    f2b = real_to_f32(r);
  endfunction

  function automatic real b2f(input [31:0] b);
    int unsigned u;
    u = b;
    return f32_to_real(u);
  endfunction

  logic [32*4-1:0] pred_next_state_flat_i;
  logic [32*4-1:0] s_hat_next_flat_i;
  logic [32*4-1:0] decoded_obs_flat_i;
  logic [32*4-1:0] obs_next_flat_i;
  logic [32*2-1:0] next_policy_probs_flat_i;
  logic [32*2-1:0] next_g_flat_i;
  logic [31:0] reward_ieee_i;
  logic [31:0] discount_ieee_i;
  logic [31:0] epistemic_scale_ieee_i;
  logic [31:0] ambiguity_scale_ieee_i;
  logic [31:0] transition_error_ieee_o;
  logic [31:0] decoder_recon_error_ieee_o;
  logic [31:0] bootstrapped_efe_ieee_o;
  logic [31:0] epistemic_term_ieee_o;
  logic [31:0] ambiguity_term_ieee_o;
  logic [31:0] efe_target_ieee_o;

  aif_scalar_terms dut (
    .pred_next_state_flat_i(pred_next_state_flat_i),
    .s_hat_next_flat_i(s_hat_next_flat_i),
    .decoded_obs_flat_i(decoded_obs_flat_i),
    .obs_next_flat_i(obs_next_flat_i),
    .next_policy_probs_flat_i(next_policy_probs_flat_i),
    .next_g_flat_i(next_g_flat_i),
    .reward_ieee_i(reward_ieee_i),
    .discount_ieee_i(discount_ieee_i),
    .epistemic_scale_ieee_i(epistemic_scale_ieee_i),
    .ambiguity_scale_ieee_i(ambiguity_scale_ieee_i),
    .transition_error_ieee_o(transition_error_ieee_o),
    .decoder_recon_error_ieee_o(decoder_recon_error_ieee_o),
    .bootstrapped_efe_ieee_o(bootstrapped_efe_ieee_o),
    .epistemic_term_ieee_o(epistemic_term_ieee_o),
    .ambiguity_term_ieee_o(ambiguity_term_ieee_o),
    .efe_target_ieee_o(efe_target_ieee_o)
  );

  task automatic pack4(output logic [32*4-1:0] flat, input real values [4]);
    flat = '0;
    for (int i = 0; i < 4; i++) begin
      flat[32*i +: 32] = f2b(values[i]);
    end
  endtask

  task automatic pack2(output logic [32*2-1:0] flat, input real values [2]);
    flat = '0;
    for (int i = 0; i < 2; i++) begin
      flat[32*i +: 32] = f2b(values[i]);
    end
  endtask

  initial begin
    string data_path, csv_path;
    int fd, idx, code;
    real reward_r, discount_r, epistemic_scale_r, ambiguity_scale_r;
    real pred_next [4];
    real s_hat_next [4];
    real decoded_obs [4];
    real obs_next [4];
    real next_probs [2];
    real next_g [2];

    data_path = "runs/full_aif_algorithm1_ops/aif_scalar_terms.dat";
    csv_path = "runs/full_aif_algorithm1_ops/aif_scalar_terms_rtl.csv";
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", csv_path));

    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);
    csv_open(csv_path, "idx,transition_error,decoder_recon_error,bootstrapped_efe,epistemic_term,ambiguity_term,efe_target");

    for (int row = 0; row < ROWS; row++) begin
      code = $fscanf(fd, "%d %f %f %f %f", idx, reward_r, discount_r, epistemic_scale_r, ambiguity_scale_r);
      if (code != 5) $fatal(1, "[TB] malformed scalar header row=%0d code=%0d", row, code);
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", pred_next[i]);
        if (code != 1) $fatal(1, "[TB] malformed pred_next row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", s_hat_next[i]);
        if (code != 1) $fatal(1, "[TB] malformed s_hat_next row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", decoded_obs[i]);
        if (code != 1) $fatal(1, "[TB] malformed decoded_obs row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", obs_next[i]);
        if (code != 1) $fatal(1, "[TB] malformed obs_next row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 2; i++) begin
        code = $fscanf(fd, "%f", next_probs[i]);
        if (code != 1) $fatal(1, "[TB] malformed next_probs row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 2; i++) begin
        code = $fscanf(fd, "%f", next_g[i]);
        if (code != 1) $fatal(1, "[TB] malformed next_g row=%0d i=%0d", row, i);
      end

      reward_ieee_i = f2b(reward_r);
      discount_ieee_i = f2b(discount_r);
      epistemic_scale_ieee_i = f2b(epistemic_scale_r);
      ambiguity_scale_ieee_i = f2b(ambiguity_scale_r);
      pack4(pred_next_state_flat_i, pred_next);
      pack4(s_hat_next_flat_i, s_hat_next);
      pack4(decoded_obs_flat_i, decoded_obs);
      pack4(obs_next_flat_i, obs_next);
      pack2(next_policy_probs_flat_i, next_probs);
      pack2(next_g_flat_i, next_g);

      #1;
      csv_row($sformatf(
        "%0d,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f",
        idx,
        b2f(transition_error_ieee_o),
        b2f(decoder_recon_error_ieee_o),
        b2f(bootstrapped_efe_ieee_o),
        b2f(epistemic_term_ieee_o),
        b2f(ambiguity_term_ieee_o),
        b2f(efe_target_ieee_o)
      ));
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
