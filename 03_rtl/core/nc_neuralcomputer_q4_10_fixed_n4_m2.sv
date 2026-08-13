`timescale 1ns/1ps
`default_nettype none

module neuron_core_q4_10_fixed_n4_m2_linear #(
    parameter bit CLAMP_HARD = 1'b1,
    parameter logic signed [13:0] X_I_INIT_Q = 14'sd0,
    parameter logic signed [13:0] BIAS_INIT_Q = 14'sd0
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic signed [13:0]       theta_preset_q [4],
    input  logic                     start_tick,
    input  logic                     state_reset_i,
    output logic                     busy_o,
    output logic                     done_o,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     x_set_en,
    input  logic signed [13:0]       x_obs_q,
    input  logic signed [13:0]       x_vec_q [4],
    input  logic signed [13:0]       back_in_q [2],
    output logic signed [13:0]       x_i_q,
    output logic                     back_vec_valid_o,
    output logic signed [13:0]       back_vec_q [4]
);
  import q4_10_pkg::*;

  typedef enum logic [4:0] {
    S_IDLE,
    S_PRED0,
    S_PRED1,
    S_PRED2,
    S_PRED3,
    S_PREDB,
    S_ERR,
    S_BACK0,
    S_BACK1,
    S_BACKEFF,
    S_BACKVEC0,
    S_BACKVEC1,
    S_BACKVEC2,
    S_BACKVEC3,
    S_WUP0,
    S_WUP1,
    S_WUP2,
    S_WUP3,
    S_WUPB,
    S_STATE
  } st_e;

  st_e st;
  logic start_q;

  q_t x_i;
  q_t mu_acc;
  q_t eps_i;
  q_t m_i;
  q_t back_sum;
  q_t back_eff;
  q_t theta0;
  q_t theta1;
  q_t theta2;
  q_t theta3;
  q_t theta_bias;
  q_t back_vec0;
  q_t back_vec1;
  q_t back_vec2;
  q_t back_vec3;

  q_t x_i_eff;
  assign x_i_eff = x_set_en ? x_obs_q : x_i;
  assign x_i_q = x_i_eff;
  assign busy_o = (st != S_IDLE);

  assign back_vec_q[0] = back_vec0;
  assign back_vec_q[1] = back_vec1;
  assign back_vec_q[2] = back_vec2;
  assign back_vec_q[3] = back_vec3;

  wire start_edge = start_tick & ~start_q;

  q_t err_sub_out;
  q_t state_delta_in;
  assign err_sub_out = q_sub(x_i_eff, mu_acc);
  assign state_delta_in = q_sub(back_eff, eps_i);

  q_t mul_a;
  q_t mul_b;
  q_t mul_y;
  always_comb begin
    mul_a = Q_ZERO;
    mul_b = Q_ZERO;
    unique case (st)
      S_PRED0: begin mul_a = theta0;      mul_b = x_vec_q[0]; end
      S_PRED1: begin mul_a = theta1;      mul_b = x_vec_q[1]; end
      S_PRED2: begin mul_a = theta2;      mul_b = x_vec_q[2]; end
      S_PRED3: begin mul_a = theta3;      mul_b = x_vec_q[3]; end
      S_PREDB: begin mul_a = theta_bias;  mul_b = Q_ONE; end
      S_ERR: begin mul_a = alpha_q;       mul_b = err_sub_out; end
      S_BACKEFF: begin mul_a = back_sum;  mul_b = Q_ONE; end
      S_BACKVEC0: begin mul_a = theta0;   mul_b = eps_i; end
      S_BACKVEC1: begin mul_a = theta1;   mul_b = eps_i; end
      S_BACKVEC2: begin mul_a = theta2;   mul_b = eps_i; end
      S_BACKVEC3: begin mul_a = theta3;   mul_b = eps_i; end
      S_WUP0: begin mul_a = m_i;          mul_b = x_vec_q[0]; end
      S_WUP1: begin mul_a = m_i;          mul_b = x_vec_q[1]; end
      S_WUP2: begin mul_a = m_i;          mul_b = x_vec_q[2]; end
      S_WUP3: begin mul_a = m_i;          mul_b = x_vec_q[3]; end
      S_WUPB: begin mul_a = m_i;          mul_b = Q_ONE; end
      S_STATE: begin mul_a = gamma_q;     mul_b = state_delta_in; end
      default: begin mul_a = Q_ZERO;      mul_b = Q_ZERO; end
    endcase
  end
  assign mul_y = q_mul(mul_a, mul_b);

  always_ff @(posedge clk) begin
    if (!rst_n) start_q <= 1'b0;
    else start_q <= start_tick;
  end

  always_ff @(posedge clk) begin
    done_o <= 1'b0;
    back_vec_valid_o <= 1'b0;

    if (!rst_n) begin
      st <= S_IDLE;
      x_i <= X_I_INIT_Q;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
      theta0 <= theta_preset_q[0];
      theta1 <= theta_preset_q[1];
      theta2 <= theta_preset_q[2];
      theta3 <= theta_preset_q[3];
      theta_bias <= BIAS_INIT_Q;
      back_vec0 <= Q_ZERO;
      back_vec1 <= Q_ZERO;
      back_vec2 <= Q_ZERO;
      back_vec3 <= Q_ZERO;
    end else if (state_reset_i) begin
      st <= S_IDLE;
      x_i <= X_I_INIT_Q;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
      back_vec0 <= Q_ZERO;
      back_vec1 <= Q_ZERO;
      back_vec2 <= Q_ZERO;
      back_vec3 <= Q_ZERO;
    end else begin
      unique case (st)
        S_IDLE: begin
          if (start_edge) begin
            mu_acc <= Q_ZERO;
            back_sum <= Q_ZERO;
            st <= S_PRED0;
          end
        end

        S_PRED0: begin mu_acc <= mul_y; st <= S_PRED1; end
        S_PRED1: begin mu_acc <= q_add(mu_acc, mul_y); st <= S_PRED2; end
        S_PRED2: begin mu_acc <= q_add(mu_acc, mul_y); st <= S_PRED3; end
        S_PRED3: begin mu_acc <= q_add(mu_acc, mul_y); st <= S_PREDB; end
        S_PREDB: begin mu_acc <= q_add(mu_acc, mul_y); st <= S_ERR; end

        S_ERR: begin
          eps_i <= err_sub_out;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_BACK0;
        end

        S_BACK0: begin back_sum <= back_in_q[0]; st <= S_BACK1; end
        S_BACK1: begin back_sum <= q_add(back_sum, back_in_q[1]); st <= S_BACKEFF; end

        S_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_BACKVEC0;
        end

        S_BACKVEC0: begin back_vec0 <= mul_y; st <= S_BACKVEC1; end
        S_BACKVEC1: begin back_vec1 <= mul_y; st <= S_BACKVEC2; end
        S_BACKVEC2: begin back_vec2 <= mul_y; st <= S_BACKVEC3; end
        S_BACKVEC3: begin
          back_vec3 <= mul_y;
          back_vec_valid_o <= 1'b1;
          st <= S_WUP0;
        end

        S_WUP0: begin theta0 <= q_add(theta0, mul_y); st <= S_WUP1; end
        S_WUP1: begin theta1 <= q_add(theta1, mul_y); st <= S_WUP2; end
        S_WUP2: begin theta2 <= q_add(theta2, mul_y); st <= S_WUP3; end
        S_WUP3: begin theta3 <= q_add(theta3, mul_y); st <= S_WUPB; end
        S_WUPB: begin theta_bias <= q_add(theta_bias, mul_y); st <= S_STATE; end

        S_STATE: begin
          if (CLAMP_HARD && x_set_en) x_i <= x_obs_q;
          else x_i <= q_add(x_i, mul_y);
          done_o <= 1'b1;
          st <= S_IDLE;
        end

        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

`default_nettype wire
