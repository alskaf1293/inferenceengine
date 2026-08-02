`timescale 1ns/1ps
`default_nettype none

package q4_12_pkg;
  typedef logic signed [15:0] q_t;
  typedef logic signed [31:0] qmul_t;

  localparam int FRAC_BITS = 12;
  localparam q_t Q_ZERO = 16'sd0;
  localparam q_t Q_ONE = 16'sd4096;
  localparam q_t Q_MAX = 16'sh7fff;
  localparam q_t Q_MIN = 16'sh8000;

  function automatic q_t q_sat(input logic signed [31:0] value);
    begin
      if (value > $signed({{16{Q_MAX[15]}}, Q_MAX})) q_sat = Q_MAX;
      else if (value < $signed({{16{Q_MIN[15]}}, Q_MIN})) q_sat = Q_MIN;
      else q_sat = value[15:0];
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
    logic signed [31:0] rounded;
    begin
      product = $signed(a) * $signed(b);
      if (product >= 0) rounded = product + 32'sd2048;
      else rounded = product - 32'sd2048;
      q_mul = q_sat(rounded >>> FRAC_BITS);
    end
  endfunction

  function automatic q_t q_fma(input q_t a, input q_t b, input q_t c);
    q_fma = q_add(q_mul(a, b), c);
  endfunction

  function automatic q_t q_relu(input q_t value);
    q_relu = value[15] ? Q_ZERO : value;
  endfunction

  function automatic q_t q_relu_prime(input q_t value);
    q_relu_prime = (value[15] || value == Q_ZERO) ? Q_ZERO : Q_ONE;
  endfunction
endpackage

module activation_q4_12 #(
    parameter int ACT_KIND = 1
) (
    input  logic signed [15:0] in_q,
    output logic signed [15:0] f_q,
    output logic signed [15:0] fp_q
);
  import q4_12_pkg::*;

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

module neuron_core_single_back_q4_12 #(
    parameter bit CLAMP_HARD = 1'b1,
    parameter int ACT_KIND = 1,
    parameter int N = 8,
    parameter int M = 1,
    parameter logic signed [15:0] X_I_INIT_Q = 16'sd4,
    parameter logic signed [15:0] BIAS_INIT_Q = 16'sd0,
    parameter logic signed [15:0] BIAS_LR_SCALE_Q = 16'sd4096,
    parameter bit FREEZE_BIAS = 1'b0,
    parameter int N_SAFE = (N > 1) ? N : 2,
    parameter int M_SAFE = (M > 1) ? M : 2
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic signed [15:0]       theta_preset_q [N],
    input  logic                     start_tick,
    input  logic                     state_reset_i,
    output logic                     busy_o,
    output logic                     done_o,
    input  logic signed [15:0]       alpha_q,
    input  logic signed [15:0]       gamma_q,
    input  logic                     x_set_en,
    input  logic signed [15:0]       x_obs_q,
    input  logic signed [15:0]       x_vec_q [N],
    input  logic signed [15:0]       back_in_q [M],
    output logic signed [15:0]       x_i_q,
    output logic                     back_vec_valid_o,
    output logic signed [15:0]       back_vec_q [N]
);
  import q4_12_pkg::*;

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
  activation_q4_12 #(.ACT_KIND(ACT_KIND)) ACT_LOCAL_FEAT (
    .in_q(x_i_eff),
    .f_q(phi_xi_unused),
    .fp_q(phi_prime_xi)
  );

  q_t mu_acc, eps_i, m_i, back_sum, back_eff;
  q_t theta [N_EFF];
  q_t x_col_q [N];
  q_t back_vec_state_q [N];

  wire is_bias_idx = (j == N);
  wire signed [15:0] xj_in_feat = is_bias_idx ? Q_ONE : x_col_q[(j < N) ? j : 0];
  q_t xj_act_raw, xj_actp_unused;
  activation_q4_12 #(.ACT_KIND(ACT_KIND)) ACT_PRE (
    .in_q(xj_in_feat),
    .f_q(xj_act_raw),
    .fp_q(xj_actp_unused)
  );
  wire signed [15:0] xj_act = is_bias_idx ? Q_ONE : xj_act_raw;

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
