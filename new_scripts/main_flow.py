#!/usr/bin/env python3
"""Original Q4.10 predictive-coding neuron: emit RTL and run its regression.

The two circuit sources below are unchanged from Git revision 2037093.
Each neuron owns its weights, bias, state and prediction error. One shared
multiplier executes prediction, backward contributions and local learning.
Numbers are signed 14-bit integers scaled by 1024, representing [-8, 8).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REVISION = '203709398eda3f0aabaa2f3090a8d1bc756979c2'

Q410_RTL = {
    'nc_neuralcomputer_q4_10.sv': r'''`timescale 1ns/1ps
`default_nettype none

package q4_10_pkg;
  typedef logic signed [13:0] q_t;
  typedef logic signed [27:0] qmul_t;

  localparam int FRAC_BITS = 10;
  localparam q_t Q_ZERO = 14'sd0;
  localparam q_t Q_ONE = 14'sd1024;
  localparam q_t Q_MAX = 14'sh1fff;
  localparam q_t Q_MIN = 14'sh2000;

  function automatic q_t q_sat(input logic signed [27:0] value);
    begin
      if (value > $signed({{14{Q_MAX[13]}}, Q_MAX})) q_sat = Q_MAX;
      else if (value < $signed({{14{Q_MIN[13]}}, Q_MIN})) q_sat = Q_MIN;
      else q_sat = value[13:0];
    end
  endfunction

  function automatic q_t q_add(input q_t a, input q_t b);
    q_add = q_sat($signed(a) + $signed(b));
  endfunction

  function automatic q_t q_sub(input q_t a, input q_t b);
    q_sub = q_sat($signed(a) - $signed(b));
  endfunction

  function automatic q_t q_mul(input q_t a, input q_t b);
    qmul_t product;
    logic signed [27:0] rounded;
    begin
      product = $signed(a) * $signed(b);
      if (product >= 0) rounded = product + 28'sd512;
      else rounded = product - 28'sd512;
      q_mul = q_sat(rounded >>> FRAC_BITS);
    end
  endfunction

  function automatic q_t q_fma(input q_t a, input q_t b, input q_t c);
    q_fma = q_add(q_mul(a, b), c);
  endfunction

  function automatic q_t q_relu(input q_t value);
    q_relu = value[13] ? Q_ZERO : value;
  endfunction

  function automatic q_t q_relu_prime(input q_t value);
    q_relu_prime = (value[13] || value == Q_ZERO) ? Q_ZERO : Q_ONE;
  endfunction
endpackage

module activation_q4_10 #(
    parameter int ACT_KIND = 1
) (
    input  logic signed [13:0] in_q,
    output logic signed [13:0] f_q,
    output logic signed [13:0] fp_q
);
  import q4_10_pkg::*;

  always_comb begin
    unique case (ACT_KIND)
      0: begin
        f_q = in_q;
        fp_q = Q_ONE;
      end
      1: begin
        f_q = q_relu(in_q);
        fp_q = q_relu_prime(in_q);
      end
      default: begin
        f_q = in_q;
        fp_q = Q_ONE;
      end
    endcase
  end
endmodule

module neuron_core_single_back_q4_10 #(
    parameter bit CLAMP_HARD = 1'b1,
    parameter int ACT_KIND = 1,
    parameter int N = 8,
    parameter int M = 1,
    parameter logic signed [13:0] X_I_INIT_Q = 14'sd0,
    parameter logic signed [13:0] BIAS_INIT_Q = 14'sd0,
    parameter logic signed [13:0] BIAS_LR_SCALE_Q = 14'sd1024,
    parameter bit FREEZE_BIAS = 1'b0,
    parameter int N_SAFE = (N > 1) ? N : 2,
    parameter int M_SAFE = (M > 1) ? M : 2
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic signed [13:0]       theta_preset_q [N],
    input  logic                     start_tick,
    input  logic                     state_reset_i,
    output logic                     busy_o,
    output logic                     done_o,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     x_set_en,
    input  logic signed [13:0]       x_obs_q,
    input  logic signed [13:0]       x_vec_q [N],
    input  logic signed [13:0]       back_in_q [M],
    output logic signed [13:0]       x_i_q,
    output logic                     back_vec_valid_o,
    output logic signed [13:0]       back_vec_q [N]
);
  import q4_10_pkg::*;

  localparam int N_EFF = N + 1;

  typedef enum logic [3:0] {
    S_IDLE,
    S_PRED,
    S_ERR,
    S_BACKSUM,
    S_BACKEFF,
    S_BACKVEC,
    S_WUP,
    S_WUP_BIAS,
    S_STATE
  } st_e;

  logic [$clog2(N_EFF)-1:0] j;
  logic [$clog2(M_SAFE)-1:0] r;

  q_t x_i;
  q_t x_i_eff;
  assign x_i_eff = x_set_en ? x_obs_q : x_i;
  assign x_i_q = x_i_eff;

  q_t phi_xi_unused, phi_prime_xi;
  activation_q4_10 #(.ACT_KIND(ACT_KIND)) ACT_LOCAL_FEAT (
    .in_q(x_i_eff),
    .f_q(phi_xi_unused),
    .fp_q(phi_prime_xi)
  );

  q_t mu_acc, eps_i, m_i, back_sum, back_eff;
  q_t theta [N_EFF];
  q_t x_col_q [N];
  q_t back_vec_state_q [N];

  wire is_bias_idx = (j == N);
  wire signed [13:0] xj_in_feat = is_bias_idx ? Q_ONE : x_col_q[(j < N) ? j : 0];
  q_t xj_act_raw, xj_actp_unused;
  activation_q4_10 #(.ACT_KIND(ACT_KIND)) ACT_PRE (
    .in_q(xj_in_feat),
    .f_q(xj_act_raw),
    .fp_q(xj_actp_unused)
  );
  wire signed [13:0] xj_act = is_bias_idx ? Q_ONE : xj_act_raw;

  q_t back_sum_c_in, back_acc_out;
  assign back_sum_c_in = (r == '0) ? Q_ZERO : back_sum;
  assign back_acc_out = q_add(back_sum_c_in, back_in_q[r]);

  q_t mu_c_in, pred_mac_out;
  assign mu_c_in = (j == '0) ? Q_ZERO : mu_acc;
  assign pred_mac_out = q_add(mul_y, mu_c_in);

  q_t err_sub_out;
  assign err_sub_out = q_sub(x_i_eff, mu_acc);

  q_t sub_back_minus_eps, state_out;
  assign sub_back_minus_eps = q_sub(back_eff, eps_i);
  assign state_out = q_add(mul_y, x_i);

  q_t m_i_bias_scaled, m_i_eff, weight_out;
  assign m_i_eff = (j == N) ? m_i_bias_scaled : m_i;
  assign weight_out = q_add(mul_y, theta[j]);

  q_t mul_a, mul_b, mul_y;
  always_comb begin
    mul_a = Q_ZERO;
    mul_b = Q_ZERO;
    unique case (st)
      S_PRED: begin
        mul_a = theta[j];
        mul_b = xj_act;
      end
      S_ERR: begin
        mul_a = alpha_q;
        mul_b = err_sub_out;
      end
      S_BACKEFF: begin
        mul_a = back_sum;
        mul_b = phi_prime_xi;
      end
      S_BACKVEC: begin
        mul_a = theta[(j < N) ? j : 0];
        mul_b = eps_i;
      end
      S_WUP: begin
        if ((j == N) && (BIAS_LR_SCALE_Q != Q_ONE)) begin
          mul_a = m_i;
          mul_b = BIAS_LR_SCALE_Q;
        end else begin
          mul_a = m_i_eff;
          mul_b = xj_act;
        end
      end
      S_WUP_BIAS: begin
        mul_a = m_i_bias_scaled;
        mul_b = xj_act;
      end
      S_STATE: begin
        mul_a = gamma_q;
        mul_b = sub_back_minus_eps;
      end
      default: begin
        mul_a = Q_ZERO;
        mul_b = Q_ZERO;
      end
    endcase
  end
  assign mul_y = q_mul(mul_a, mul_b);

  generate
    for (genvar go = 0; go < N; go++) begin : G_BACK_OUT_Q
      assign back_vec_q[go] = back_vec_state_q[go];
    end
  endgenerate

  st_e st;
  logic start_q;
  always_ff @(posedge clk) begin
    if (!rst_n) start_q <= 1'b0;
    else start_q <= start_tick;
  end
  wire start_edge = start_tick & ~start_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE;
      j <= '0;
      r <= '0;
      busy_o <= 1'b0;
      done_o <= 1'b0;
      back_vec_valid_o <= 1'b0;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      m_i_bias_scaled <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
      for (int k = 0; k < N; k++) theta[k] <= theta_preset_q[k];
      theta[N] <= BIAS_INIT_Q;
      for (int k = 0; k < N; k++) x_col_q[k] <= Q_ZERO;
      for (int k = 0; k < N; k++) back_vec_state_q[k] <= Q_ZERO;
      x_i <= X_I_INIT_Q;
    end else if (state_reset_i) begin
      st <= S_IDLE;
      j <= '0;
      r <= '0;
      busy_o <= 1'b0;
      done_o <= 1'b0;
      back_vec_valid_o <= 1'b0;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      m_i_bias_scaled <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
      for (int k = 0; k < N; k++) x_col_q[k] <= Q_ZERO;
      for (int k = 0; k < N; k++) back_vec_state_q[k] <= Q_ZERO;
      x_i <= X_I_INIT_Q;
    end else begin
      done_o <= 1'b0;
      back_vec_valid_o <= 1'b0;

      unique case (st)
        S_IDLE: begin
          busy_o <= 1'b0;
          if (start_edge) begin
            busy_o <= 1'b1;
            mu_acc <= Q_ZERO;
            back_sum <= Q_ZERO;
            j <= '0;
            r <= '0;
            for (int k = 0; k < N; k++) x_col_q[k] <= x_vec_q[k];
            st <= S_PRED;
          end
        end

        S_PRED: begin
          mu_acc <= pred_mac_out;
          if (j == N_EFF - 1) st <= S_ERR;
          else j <= j + 1'b1;
        end

        S_ERR: begin
          eps_i <= err_sub_out;
          m_i <= mul_y;
          m_i_bias_scaled <= mul_y;
          r <= '0;
          back_sum <= Q_ZERO;
          st <= S_BACKSUM;
        end

        S_BACKSUM: begin
          back_sum <= back_acc_out;
          if (r == M - 1) begin
            j <= '0;
            st <= S_BACKEFF;
          end else begin
            r <= r + 1'b1;
          end
        end

        S_BACKEFF: begin
          back_eff <= mul_y;
          j <= '0;
          st <= S_BACKVEC;
        end

        S_BACKVEC: begin
          if (j < N) back_vec_state_q[j] <= mul_y;
          if (j == N - 1) begin
            back_vec_valid_o <= 1'b1;
            j <= '0;
            st <= S_WUP;
          end else begin
            j <= j + 1'b1;
          end
        end

        S_WUP: begin
          if (FREEZE_BIAS && (j == N)) begin
            theta[j] <= theta[j];
            st <= S_STATE;
          end else if ((j == N) && (BIAS_LR_SCALE_Q != Q_ONE)) begin
            m_i_bias_scaled <= mul_y;
            st <= S_WUP_BIAS;
          end else begin
            theta[j] <= weight_out;
            if (j == N_EFF - 1) st <= S_STATE;
            else j <= j + 1'b1;
          end
        end

        S_WUP_BIAS: begin
          theta[j] <= weight_out;
          st <= S_STATE;
        end

        S_STATE: begin
          if (CLAMP_HARD && x_set_en) x_i <= x_obs_q;
          else x_i <= state_out;
          busy_o <= 1'b0;
          done_o <= 1'b1;
          st <= S_IDLE;
        end
      endcase
    end
  end
endmodule

`default_nettype wire
''',
    'nc_neuralcomputer_q4_10_lite.sv': r'''`timescale 1ns/1ps
`default_nettype none

module neuron_core_single_back_q4_10_lite #(
    parameter bit CLAMP_HARD = 1'b1,
    parameter int ACT_KIND = 1,
    parameter int N = 4,
    parameter int M = 2,
    parameter bit SATURATING = 1'b1,
    parameter logic signed [13:0] X_I_INIT_Q = 14'sd0,
    parameter logic signed [13:0] BIAS_INIT_Q = 14'sd0,
    parameter int N_SAFE = (N > 1) ? N : 2,
    parameter int M_SAFE = (M > 1) ? M : 2
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic signed [13:0]       theta_preset_q [N],
    input  logic                     start_tick,
    input  logic                     state_reset_i,
    output logic                     busy_o,
    output logic                     done_o,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     x_set_en,
    input  logic signed [13:0]       x_obs_q,
    input  logic signed [13:0]       x_vec_q [N],
    input  logic signed [13:0]       back_in_q [M],
    output logic signed [13:0]       x_i_q,
    output logic                     back_vec_valid_o,
    output logic signed [13:0]       back_vec_q [N]
);
  import q4_10_pkg::*;

  localparam int N_EFF = N + 1;

  function automatic q_t l_sat(input logic signed [27:0] value);
    begin
      if (SATURATING) l_sat = q_sat(value);
      else l_sat = value[13:0];
    end
  endfunction

  function automatic q_t l_add(input q_t a, input q_t b);
    l_add = l_sat($signed(a) + $signed(b));
  endfunction

  function automatic q_t l_sub(input q_t a, input q_t b);
    l_sub = l_sat($signed(a) - $signed(b));
  endfunction

  function automatic q_t l_mul(input q_t a, input q_t b);
    qmul_t product;
    logic signed [27:0] rounded;
    begin
      product = $signed(a) * $signed(b);
      if (product >= 0) rounded = product + 28'sd512;
      else rounded = product - 28'sd512;
      l_mul = l_sat(rounded >>> FRAC_BITS);
    end
  endfunction

  typedef enum logic [3:0] {
    S_IDLE,
    S_PRED,
    S_ERR,
    S_BACKSUM,
    S_BACKEFF,
    S_BACKVEC,
    S_WUP,
    S_STATE
  } st_e;

  st_e st;
  logic [$clog2(N_EFF)-1:0] j;
  logic [$clog2(M_SAFE)-1:0] r;

  q_t x_i;
  q_t mu_acc;
  q_t eps_i;
  q_t m_i;
  q_t back_sum;
  q_t back_eff;
  q_t theta [N_EFF];
  q_t back_vec_state_q [N];

  q_t x_i_eff;
  assign x_i_eff = x_set_en ? x_obs_q : x_i;
  assign x_i_q = x_i_eff;
  assign busy_o = (st != S_IDLE);

  q_t phi_xi_unused;
  q_t phi_prime_xi;
  activation_q4_10 #(.ACT_KIND(ACT_KIND)) ACT_LOCAL_FEAT (
    .in_q(x_i_eff),
    .f_q(phi_xi_unused),
    .fp_q(phi_prime_xi)
  );

  wire is_bias_idx = (j == N);
  wire signed [13:0] xj_raw = is_bias_idx ? Q_ONE : x_vec_q[(j < N) ? j : 0];
  q_t xj_act_raw;
  q_t xj_actp_unused;
  activation_q4_10 #(.ACT_KIND(ACT_KIND)) ACT_PRE (
    .in_q(xj_raw),
    .f_q(xj_act_raw),
    .fp_q(xj_actp_unused)
  );
  wire signed [13:0] xj_act = is_bias_idx ? Q_ONE : xj_act_raw;

  q_t mul_a;
  q_t mul_b;
  q_t mul_y;
  always_comb begin
    mul_a = Q_ZERO;
    mul_b = Q_ZERO;
    unique case (st)
      S_PRED: begin
        mul_a = theta[j];
        mul_b = xj_act;
      end
      S_ERR: begin
        mul_a = alpha_q;
        mul_b = l_sub(x_i_eff, mu_acc);
      end
      S_BACKEFF: begin
        mul_a = back_sum;
        mul_b = phi_prime_xi;
      end
      S_BACKVEC: begin
        mul_a = theta[(j < N) ? j : 0];
        mul_b = eps_i;
      end
      S_WUP: begin
        mul_a = m_i;
        mul_b = xj_act;
      end
      S_STATE: begin
        mul_a = gamma_q;
        mul_b = l_sub(back_eff, eps_i);
      end
      default: begin
        mul_a = Q_ZERO;
        mul_b = Q_ZERO;
      end
    endcase
  end
  assign mul_y = l_mul(mul_a, mul_b);

  generate
    for (genvar go = 0; go < N; go++) begin : G_BACK_OUT_Q
      assign back_vec_q[go] = back_vec_state_q[go];
    end
  endgenerate

  always_ff @(posedge clk) begin
    done_o <= 1'b0;
    back_vec_valid_o <= 1'b0;

    if (!rst_n) begin
      st <= S_IDLE;
      j <= '0;
      r <= '0;
      x_i <= X_I_INIT_Q;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
      for (int k = 0; k < N; k++) theta[k] <= theta_preset_q[k];
      theta[N] <= BIAS_INIT_Q;
    end else if (state_reset_i) begin
      st <= S_IDLE;
      j <= '0;
      r <= '0;
      x_i <= X_I_INIT_Q;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
    end else begin
      unique case (st)
        S_IDLE: begin
          if (start_tick) begin
            mu_acc <= Q_ZERO;
            back_sum <= Q_ZERO;
            j <= '0;
            r <= '0;
            st <= S_PRED;
          end
        end

        S_PRED: begin
          mu_acc <= l_add((j == '0) ? Q_ZERO : mu_acc, mul_y);
          if (j == N_EFF - 1) st <= S_ERR;
          else j <= j + 1'b1;
        end

        S_ERR: begin
          eps_i <= l_sub(x_i_eff, mu_acc);
          m_i <= mul_y;
          r <= '0;
          back_sum <= Q_ZERO;
          st <= S_BACKSUM;
        end

        S_BACKSUM: begin
          back_sum <= l_add((r == '0) ? Q_ZERO : back_sum, back_in_q[r]);
          if (r == M - 1) begin
            j <= '0;
            st <= S_BACKEFF;
          end else begin
            r <= r + 1'b1;
          end
        end

        S_BACKEFF: begin
          back_eff <= mul_y;
          j <= '0;
          st <= S_BACKVEC;
        end

        S_BACKVEC: begin
          if (j < N) back_vec_state_q[j] <= mul_y;
          if (j == N - 1) begin
            back_vec_valid_o <= 1'b1;
            j <= '0;
            st <= S_WUP;
          end else begin
            j <= j + 1'b1;
          end
        end

        S_WUP: begin
          theta[j] <= l_add(theta[j], mul_y);
          if (j == N_EFF - 1) st <= S_STATE;
          else j <= j + 1'b1;
        end

        S_STATE: begin
          if (CLAMP_HARD && x_set_en) x_i <= x_obs_q;
          else x_i <= l_add(x_i, mul_y);
          done_o <= 1'b1;
          st <= S_IDLE;
        end

        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

`default_nettype wire
''',
}

NEURON_TESTBENCH = r'''`timescale 1ns/1ps
`default_nettype none

module tb_q4_10_lite_equiv;
  import q4_10_pkg::*;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic start_tick = 1'b0;
  logic state_reset_i = 1'b0;
  logic signed [13:0] theta [4];
  logic signed [13:0] x_vec [4];
  logic signed [13:0] back_in [2];
  logic signed [13:0] x_ref;
  logic signed [13:0] x_lite;
  logic signed [13:0] back_ref [4];
  logic signed [13:0] back_lite [4];
  logic busy_ref, done_ref, valid_ref;
  logic busy_lite, done_lite, valid_lite;

  always #5 clk = ~clk;

  neuron_core_single_back_q4_10 #(
    .ACT_KIND(0),
    .N(4),
    .M(2),
    .X_I_INIT_Q(14'sd20)
  ) ref_core (
    .clk(clk),
    .rst_n(rst_n),
    .theta_preset_q(theta),
    .start_tick(start_tick),
    .state_reset_i(state_reset_i),
    .busy_o(busy_ref),
    .done_o(done_ref),
    .alpha_q(14'sd51),
    .gamma_q(14'sd102),
    .x_set_en(1'b0),
    .x_obs_q(Q_ZERO),
    .x_vec_q(x_vec),
    .back_in_q(back_in),
    .x_i_q(x_ref),
    .back_vec_valid_o(valid_ref),
    .back_vec_q(back_ref)
  );

  neuron_core_single_back_q4_10_lite #(
    .ACT_KIND(0),
    .N(4),
    .M(2),
    .X_I_INIT_Q(14'sd20)
  ) lite_core (
    .clk(clk),
    .rst_n(rst_n),
    .theta_preset_q(theta),
    .start_tick(start_tick),
    .state_reset_i(state_reset_i),
    .busy_o(busy_lite),
    .done_o(done_lite),
    .alpha_q(14'sd51),
    .gamma_q(14'sd102),
    .x_set_en(1'b0),
    .x_obs_q(Q_ZERO),
    .x_vec_q(x_vec),
    .back_in_q(back_in),
    .x_i_q(x_lite),
    .back_vec_valid_o(valid_lite),
    .back_vec_q(back_lite)
  );

  initial begin
    theta[0] = 14'sd256;
    theta[1] = -14'sd128;
    theta[2] = 14'sd64;
    theta[3] = 14'sd32;
    x_vec[0] = 14'sd128;
    x_vec[1] = -14'sd64;
    x_vec[2] = 14'sd32;
    x_vec[3] = 14'sd16;
    back_in[0] = 14'sd24;
    back_in[1] = -14'sd12;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;
    repeat (2) @(posedge clk);
    @(negedge clk);
    start_tick = 1'b1;
    @(negedge clk);
    start_tick = 1'b0;

    repeat (120) begin
      @(posedge clk);
      if (done_ref || done_lite) begin
        if (!done_ref || !done_lite) $fatal(1, "done mismatch ref=%0b lite=%0b", done_ref, done_lite);
        if (x_ref !== x_lite) $fatal(1, "x mismatch ref=%0d lite=%0d", x_ref, x_lite);
        for (int i = 0; i < 4; i++) begin
          if (back_ref[i] !== back_lite[i]) $fatal(1, "back[%0d] mismatch ref=%0d lite=%0d", i, back_ref[i], back_lite[i]);
        end
        $display("PASS tb_q4_10_lite_equiv x=%0d back0=%0d", x_lite, back_lite[0]);
        $finish;
      end
    end
    $fatal(1, "lite equivalence test timed out");
  end
endmodule

`default_nettype wire
'''

def emit_rtl(output):
    """Write the original circuit sources into a generated run directory."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, source in Q410_RTL.items():
        path = output / name
        path.write_text(source)
        paths.append(path)
    return paths


def simulate(output, top, sources, testbench):
    """Compile and execute one RTL test; save the command and tool output."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    bench = output / (top + '.sv')
    bench.write_text(testbench)
    command = ['verilator', '--binary', '--timing', '--assert', '-Wno-fatal',
               '--top-module', top, '-j', '2', '--Mdir', str(output / 'obj'),
               *[str(p) for p in sources], str(bench)]
    environment = {**os.environ, 'LC_ALL': 'C', 'LANG': 'C'}
    with (output / 'build.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=120, env=environment)
    result = subprocess.run([str(output / 'obj' / ('V' + top))],
                            capture_output=True, text=True, timeout=30, env=environment)
    (output / 'simulation.log').write_text(result.stdout + result.stderr)
    passed = result.returncode == 0 and 'PASS' in result.stdout
    report = {'passed': passed, 'top': top, 'source_revision': REVISION,
              'command': command, 'source_sha256': {
                  p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*sources, bench]}}
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    if not passed:
        raise RuntimeError('RTL regression failed: ' + str(output / 'simulation.log'))
    return report


def test_neuron(output):
    """Run the historical original-versus-lite neuron equivalence test."""
    output = Path(output).resolve()
    sources = emit_rtl(output / 'sources')
    return simulate(output, 'tb_q4_10_lite_equiv', sources, NEURON_TESTBENCH)


def test_layer(output, neurons=2):
    """Check the restored layer wrapper against independent neuron instances."""
    from openlane_flow import layer_test
    return layer_test(output, neurons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['emit', 'test', 'layer-test'])
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/q410_tests')
    parser.add_argument('--neurons', type=int, choices=[2, 4, 8], default=2)
    args = parser.parse_args()
    if args.command == 'emit':
        for path in emit_rtl(args.output):
            print(path)
        return 0
    if args.command == 'test':
        report = test_neuron(args.output)
    else:
        report = test_layer(args.output, args.neurons)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
