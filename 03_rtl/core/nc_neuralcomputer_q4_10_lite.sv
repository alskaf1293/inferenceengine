`timescale 1ns/1ps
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
