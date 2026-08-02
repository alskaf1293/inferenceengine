`timescale 1ns/1ps
`default_nettype none

module cartpole_value_l1_fixed_tile_q4_10 (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     enable_i,
    input  logic                     state_reset_i,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     sensory_valid_i,
    input  logic [1:0]               sensory_addr_i,
    input  logic signed [13:0]       sensory_q_i,
    input  logic                     back_valid_i,
    input  logic [0:0]               back_addr_i,
    input  logic signed [13:0]       back_q_i,
    input  logic                     clamp_valid_i,
    input  logic [2:0]               clamp_addr_i,
    input  logic signed [13:0]       clamp_q_i,
    output logic                     tile_busy_o,
    output logic                     tile_tick_o,
    output logic [2:0]               active_neuron_o,
    output logic signed [13:0]       action_q_o,
    output logic                     action_valid_o,
    input  logic                     debug_read_en_i,
    input  logic [1:0]               debug_x_addr_i,
    input  logic [0:0]               debug_back_addr_i,
    input  logic [1:0]               debug_backvec_addr_i,
    output logic signed [13:0]       debug_x_q_o,
    output logic signed [13:0]       debug_back_q_o,
    output logic signed [13:0]       debug_backvec_q_o
);
  import q4_10_pkg::*;

  typedef enum logic [7:0] {
    S_IDLE,
    S_K0_PRED_0,
    S_K0_PRED_1,
    S_K0_PRED_2,
    S_K0_PRED_3,
    S_K0_PRED_BIAS,
    S_K0_ERR,
    S_K0_BACKSUM_0,
    S_K0_BACKSUM_1,
    S_K0_BACKEFF,
    S_K0_BACKVEC_0,
    S_K0_BACKVEC_1,
    S_K0_BACKVEC_2,
    S_K0_BACKVEC_3,
    S_K0_WUP_0,
    S_K0_WUP_1,
    S_K0_WUP_2,
    S_K0_WUP_3,
    S_K0_WUP_BIAS,
    S_K0_STATE,
    S_K1_PRED_0,
    S_K1_PRED_1,
    S_K1_PRED_2,
    S_K1_PRED_3,
    S_K1_PRED_BIAS,
    S_K1_ERR,
    S_K1_BACKSUM_0,
    S_K1_BACKSUM_1,
    S_K1_BACKEFF,
    S_K1_BACKVEC_0,
    S_K1_BACKVEC_1,
    S_K1_BACKVEC_2,
    S_K1_BACKVEC_3,
    S_K1_WUP_0,
    S_K1_WUP_1,
    S_K1_WUP_2,
    S_K1_WUP_3,
    S_K1_WUP_BIAS,
    S_K1_STATE,
    S_K2_PRED_0,
    S_K2_PRED_1,
    S_K2_PRED_2,
    S_K2_PRED_3,
    S_K2_PRED_BIAS,
    S_K2_ERR,
    S_K2_BACKSUM_0,
    S_K2_BACKSUM_1,
    S_K2_BACKEFF,
    S_K2_BACKVEC_0,
    S_K2_BACKVEC_1,
    S_K2_BACKVEC_2,
    S_K2_BACKVEC_3,
    S_K2_WUP_0,
    S_K2_WUP_1,
    S_K2_WUP_2,
    S_K2_WUP_3,
    S_K2_WUP_BIAS,
    S_K2_STATE,
    S_K3_PRED_0,
    S_K3_PRED_1,
    S_K3_PRED_2,
    S_K3_PRED_3,
    S_K3_PRED_BIAS,
    S_K3_ERR,
    S_K3_BACKSUM_0,
    S_K3_BACKSUM_1,
    S_K3_BACKEFF,
    S_K3_BACKVEC_0,
    S_K3_BACKVEC_1,
    S_K3_BACKVEC_2,
    S_K3_BACKVEC_3,
    S_K3_WUP_0,
    S_K3_WUP_1,
    S_K3_WUP_2,
    S_K3_WUP_3,
    S_K3_WUP_BIAS,
    S_K3_STATE,
    S_K4_PRED_0,
    S_K4_PRED_1,
    S_K4_PRED_2,
    S_K4_PRED_3,
    S_K4_PRED_BIAS,
    S_K4_ERR,
    S_K4_BACKSUM_0,
    S_K4_BACKSUM_1,
    S_K4_BACKEFF,
    S_K4_BACKVEC_0,
    S_K4_BACKVEC_1,
    S_K4_BACKVEC_2,
    S_K4_BACKVEC_3,
    S_K4_WUP_0,
    S_K4_WUP_1,
    S_K4_WUP_2,
    S_K4_WUP_3,
    S_K4_WUP_BIAS,
    S_K4_STATE,
    S_K5_PRED_0,
    S_K5_PRED_1,
    S_K5_PRED_2,
    S_K5_PRED_3,
    S_K5_PRED_BIAS,
    S_K5_ERR,
    S_K5_BACKSUM_0,
    S_K5_BACKSUM_1,
    S_K5_BACKEFF,
    S_K5_BACKVEC_0,
    S_K5_BACKVEC_1,
    S_K5_BACKVEC_2,
    S_K5_BACKVEC_3,
    S_K5_WUP_0,
    S_K5_WUP_1,
    S_K5_WUP_2,
    S_K5_WUP_3,
    S_K5_WUP_BIAS,
    S_K5_STATE,
    S_K6_PRED_0,
    S_K6_PRED_1,
    S_K6_PRED_2,
    S_K6_PRED_3,
    S_K6_PRED_BIAS,
    S_K6_ERR,
    S_K6_BACKSUM_0,
    S_K6_BACKSUM_1,
    S_K6_BACKEFF,
    S_K6_BACKVEC_0,
    S_K6_BACKVEC_1,
    S_K6_BACKVEC_2,
    S_K6_BACKVEC_3,
    S_K6_WUP_0,
    S_K6_WUP_1,
    S_K6_WUP_2,
    S_K6_WUP_3,
    S_K6_WUP_BIAS,
    S_K6_STATE,
    S_K7_PRED_0,
    S_K7_PRED_1,
    S_K7_PRED_2,
    S_K7_PRED_3,
    S_K7_PRED_BIAS,
    S_K7_ERR,
    S_K7_BACKSUM_0,
    S_K7_BACKSUM_1,
    S_K7_BACKEFF,
    S_K7_BACKVEC_0,
    S_K7_BACKVEC_1,
    S_K7_BACKVEC_2,
    S_K7_BACKVEC_3,
    S_K7_WUP_0,
    S_K7_WUP_1,
    S_K7_WUP_2,
    S_K7_WUP_3,
    S_K7_WUP_BIAS,
    S_K7_STATE
  } st_e;

  st_e st;
  q_t x_mem0;
  q_t x_mem1;
  q_t x_mem2;
  q_t x_mem3;
  q_t back_mem0;
  q_t back_mem1;
  q_t backvec0;
  q_t backvec1;
  q_t backvec2;
  q_t backvec3;
  q_t x_state0;
  q_t x_state1;
  q_t x_state2;
  q_t x_state3;
  q_t x_state4;
  q_t x_state5;
  q_t x_state6;
  q_t x_state7;
  q_t clamp0;
  q_t clamp1;
  q_t clamp2;
  q_t clamp3;
  q_t clamp4;
  q_t clamp5;
  q_t clamp6;
  q_t clamp7;
  logic clamp_en0;
  logic clamp_en1;
  logic clamp_en2;
  logic clamp_en3;
  logic clamp_en4;
  logic clamp_en5;
  logic clamp_en6;
  logic clamp_en7;
  q_t theta0_0;
  q_t theta0_1;
  q_t theta0_2;
  q_t theta0_3;
  q_t theta1_0;
  q_t theta1_1;
  q_t theta1_2;
  q_t theta1_3;
  q_t theta2_0;
  q_t theta2_1;
  q_t theta2_2;
  q_t theta2_3;
  q_t theta3_0;
  q_t theta3_1;
  q_t theta3_2;
  q_t theta3_3;
  q_t theta4_0;
  q_t theta4_1;
  q_t theta4_2;
  q_t theta4_3;
  q_t theta5_0;
  q_t theta5_1;
  q_t theta5_2;
  q_t theta5_3;
  q_t theta6_0;
  q_t theta6_1;
  q_t theta6_2;
  q_t theta6_3;
  q_t theta7_0;
  q_t theta7_1;
  q_t theta7_2;
  q_t theta7_3;
  q_t bias0;
  q_t bias1;
  q_t bias2;
  q_t bias3;
  q_t bias4;
  q_t bias5;
  q_t bias6;
  q_t bias7;
  q_t mu_acc;
  q_t eps_i;
  q_t m_i;
  q_t back_sum;
  q_t back_eff;
  q_t mul_a;
  q_t mul_b;
  q_t mul_y;
  q_t add_a;
  q_t add_b;
  q_t add_y;
  q_t sub_a;
  q_t sub_b;
  q_t sub_y;

  assign tile_busy_o = (st != S_IDLE);
  assign mul_y = q_mul(mul_a, mul_b);
  assign add_y = q_add(add_a, add_b);
  assign sub_y = q_sub(sub_a, sub_b);

  always_comb begin
    mul_a = Q_ZERO;
    mul_b = Q_ZERO;
    add_a = Q_ZERO;
    add_b = Q_ZERO;
    sub_a = Q_ZERO;
    sub_b = Q_ZERO;
    unique case (st)
      S_K0_PRED_0: begin
        mul_a = theta0_0;
        mul_b = x_mem0;
      end

      S_K0_PRED_1: begin
        mul_a = theta0_1;
        mul_b = x_mem1;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K0_PRED_2: begin
        mul_a = theta0_2;
        mul_b = x_mem2;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K0_PRED_3: begin
        mul_a = theta0_3;
        mul_b = x_mem3;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K0_PRED_BIAS: begin
        mul_a = bias0;
        mul_b = Q_ONE;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K0_ERR: begin
        sub_a = (clamp_en0 ? clamp0 : x_state0);
        sub_b = mu_acc;
        mul_a = alpha_q;
        mul_b = sub_y;
      end

      S_K0_BACKSUM_0: begin
        add_a = back_sum;
        add_b = back_mem0;
      end

      S_K0_BACKSUM_1: begin
        add_a = back_sum;
        add_b = back_mem1;
      end

      S_K0_BACKEFF: begin
        mul_a = back_sum;
        mul_b = Q_ONE;
      end

      S_K0_BACKVEC_0: begin
        mul_a = theta0_0;
        mul_b = eps_i;
      end

      S_K0_BACKVEC_1: begin
        mul_a = theta0_1;
        mul_b = eps_i;
      end

      S_K0_BACKVEC_2: begin
        mul_a = theta0_2;
        mul_b = eps_i;
      end

      S_K0_BACKVEC_3: begin
        mul_a = theta0_3;
        mul_b = eps_i;
      end

      S_K0_WUP_0: begin
        mul_a = m_i;
        mul_b = x_mem0;
        add_a = theta0_0;
        add_b = mul_y;
      end

      S_K0_WUP_1: begin
        mul_a = m_i;
        mul_b = x_mem1;
        add_a = theta0_1;
        add_b = mul_y;
      end

      S_K0_WUP_2: begin
        mul_a = m_i;
        mul_b = x_mem2;
        add_a = theta0_2;
        add_b = mul_y;
      end

      S_K0_WUP_3: begin
        mul_a = m_i;
        mul_b = x_mem3;
        add_a = theta0_3;
        add_b = mul_y;
      end

      S_K0_WUP_BIAS: begin
        mul_a = m_i;
        mul_b = Q_ONE;
        add_a = bias0;
        add_b = mul_y;
      end

      S_K0_STATE: begin
        sub_a = back_eff;
        sub_b = eps_i;
        mul_a = gamma_q;
        mul_b = sub_y;
        add_a = x_state0;
        add_b = mul_y;
      end

      S_K1_PRED_0: begin
        mul_a = theta1_0;
        mul_b = x_mem0;
      end

      S_K1_PRED_1: begin
        mul_a = theta1_1;
        mul_b = x_mem1;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K1_PRED_2: begin
        mul_a = theta1_2;
        mul_b = x_mem2;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K1_PRED_3: begin
        mul_a = theta1_3;
        mul_b = x_mem3;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K1_PRED_BIAS: begin
        mul_a = bias1;
        mul_b = Q_ONE;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K1_ERR: begin
        sub_a = (clamp_en1 ? clamp1 : x_state1);
        sub_b = mu_acc;
        mul_a = alpha_q;
        mul_b = sub_y;
      end

      S_K1_BACKSUM_0: begin
        add_a = back_sum;
        add_b = back_mem0;
      end

      S_K1_BACKSUM_1: begin
        add_a = back_sum;
        add_b = back_mem1;
      end

      S_K1_BACKEFF: begin
        mul_a = back_sum;
        mul_b = Q_ONE;
      end

      S_K1_BACKVEC_0: begin
        mul_a = theta1_0;
        mul_b = eps_i;
        add_a = backvec0;
        add_b = mul_y;
      end

      S_K1_BACKVEC_1: begin
        mul_a = theta1_1;
        mul_b = eps_i;
        add_a = backvec1;
        add_b = mul_y;
      end

      S_K1_BACKVEC_2: begin
        mul_a = theta1_2;
        mul_b = eps_i;
        add_a = backvec2;
        add_b = mul_y;
      end

      S_K1_BACKVEC_3: begin
        mul_a = theta1_3;
        mul_b = eps_i;
        add_a = backvec3;
        add_b = mul_y;
      end

      S_K1_WUP_0: begin
        mul_a = m_i;
        mul_b = x_mem0;
        add_a = theta1_0;
        add_b = mul_y;
      end

      S_K1_WUP_1: begin
        mul_a = m_i;
        mul_b = x_mem1;
        add_a = theta1_1;
        add_b = mul_y;
      end

      S_K1_WUP_2: begin
        mul_a = m_i;
        mul_b = x_mem2;
        add_a = theta1_2;
        add_b = mul_y;
      end

      S_K1_WUP_3: begin
        mul_a = m_i;
        mul_b = x_mem3;
        add_a = theta1_3;
        add_b = mul_y;
      end

      S_K1_WUP_BIAS: begin
        mul_a = m_i;
        mul_b = Q_ONE;
        add_a = bias1;
        add_b = mul_y;
      end

      S_K1_STATE: begin
        sub_a = back_eff;
        sub_b = eps_i;
        mul_a = gamma_q;
        mul_b = sub_y;
        add_a = x_state1;
        add_b = mul_y;
      end

      S_K2_PRED_0: begin
        mul_a = theta2_0;
        mul_b = x_mem0;
      end

      S_K2_PRED_1: begin
        mul_a = theta2_1;
        mul_b = x_mem1;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K2_PRED_2: begin
        mul_a = theta2_2;
        mul_b = x_mem2;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K2_PRED_3: begin
        mul_a = theta2_3;
        mul_b = x_mem3;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K2_PRED_BIAS: begin
        mul_a = bias2;
        mul_b = Q_ONE;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K2_ERR: begin
        sub_a = (clamp_en2 ? clamp2 : x_state2);
        sub_b = mu_acc;
        mul_a = alpha_q;
        mul_b = sub_y;
      end

      S_K2_BACKSUM_0: begin
        add_a = back_sum;
        add_b = back_mem0;
      end

      S_K2_BACKSUM_1: begin
        add_a = back_sum;
        add_b = back_mem1;
      end

      S_K2_BACKEFF: begin
        mul_a = back_sum;
        mul_b = Q_ONE;
      end

      S_K2_BACKVEC_0: begin
        mul_a = theta2_0;
        mul_b = eps_i;
        add_a = backvec0;
        add_b = mul_y;
      end

      S_K2_BACKVEC_1: begin
        mul_a = theta2_1;
        mul_b = eps_i;
        add_a = backvec1;
        add_b = mul_y;
      end

      S_K2_BACKVEC_2: begin
        mul_a = theta2_2;
        mul_b = eps_i;
        add_a = backvec2;
        add_b = mul_y;
      end

      S_K2_BACKVEC_3: begin
        mul_a = theta2_3;
        mul_b = eps_i;
        add_a = backvec3;
        add_b = mul_y;
      end

      S_K2_WUP_0: begin
        mul_a = m_i;
        mul_b = x_mem0;
        add_a = theta2_0;
        add_b = mul_y;
      end

      S_K2_WUP_1: begin
        mul_a = m_i;
        mul_b = x_mem1;
        add_a = theta2_1;
        add_b = mul_y;
      end

      S_K2_WUP_2: begin
        mul_a = m_i;
        mul_b = x_mem2;
        add_a = theta2_2;
        add_b = mul_y;
      end

      S_K2_WUP_3: begin
        mul_a = m_i;
        mul_b = x_mem3;
        add_a = theta2_3;
        add_b = mul_y;
      end

      S_K2_WUP_BIAS: begin
        mul_a = m_i;
        mul_b = Q_ONE;
        add_a = bias2;
        add_b = mul_y;
      end

      S_K2_STATE: begin
        sub_a = back_eff;
        sub_b = eps_i;
        mul_a = gamma_q;
        mul_b = sub_y;
        add_a = x_state2;
        add_b = mul_y;
      end

      S_K3_PRED_0: begin
        mul_a = theta3_0;
        mul_b = x_mem0;
      end

      S_K3_PRED_1: begin
        mul_a = theta3_1;
        mul_b = x_mem1;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K3_PRED_2: begin
        mul_a = theta3_2;
        mul_b = x_mem2;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K3_PRED_3: begin
        mul_a = theta3_3;
        mul_b = x_mem3;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K3_PRED_BIAS: begin
        mul_a = bias3;
        mul_b = Q_ONE;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K3_ERR: begin
        sub_a = (clamp_en3 ? clamp3 : x_state3);
        sub_b = mu_acc;
        mul_a = alpha_q;
        mul_b = sub_y;
      end

      S_K3_BACKSUM_0: begin
        add_a = back_sum;
        add_b = back_mem0;
      end

      S_K3_BACKSUM_1: begin
        add_a = back_sum;
        add_b = back_mem1;
      end

      S_K3_BACKEFF: begin
        mul_a = back_sum;
        mul_b = Q_ONE;
      end

      S_K3_BACKVEC_0: begin
        mul_a = theta3_0;
        mul_b = eps_i;
        add_a = backvec0;
        add_b = mul_y;
      end

      S_K3_BACKVEC_1: begin
        mul_a = theta3_1;
        mul_b = eps_i;
        add_a = backvec1;
        add_b = mul_y;
      end

      S_K3_BACKVEC_2: begin
        mul_a = theta3_2;
        mul_b = eps_i;
        add_a = backvec2;
        add_b = mul_y;
      end

      S_K3_BACKVEC_3: begin
        mul_a = theta3_3;
        mul_b = eps_i;
        add_a = backvec3;
        add_b = mul_y;
      end

      S_K3_WUP_0: begin
        mul_a = m_i;
        mul_b = x_mem0;
        add_a = theta3_0;
        add_b = mul_y;
      end

      S_K3_WUP_1: begin
        mul_a = m_i;
        mul_b = x_mem1;
        add_a = theta3_1;
        add_b = mul_y;
      end

      S_K3_WUP_2: begin
        mul_a = m_i;
        mul_b = x_mem2;
        add_a = theta3_2;
        add_b = mul_y;
      end

      S_K3_WUP_3: begin
        mul_a = m_i;
        mul_b = x_mem3;
        add_a = theta3_3;
        add_b = mul_y;
      end

      S_K3_WUP_BIAS: begin
        mul_a = m_i;
        mul_b = Q_ONE;
        add_a = bias3;
        add_b = mul_y;
      end

      S_K3_STATE: begin
        sub_a = back_eff;
        sub_b = eps_i;
        mul_a = gamma_q;
        mul_b = sub_y;
        add_a = x_state3;
        add_b = mul_y;
      end

      S_K4_PRED_0: begin
        mul_a = theta4_0;
        mul_b = x_mem0;
      end

      S_K4_PRED_1: begin
        mul_a = theta4_1;
        mul_b = x_mem1;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K4_PRED_2: begin
        mul_a = theta4_2;
        mul_b = x_mem2;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K4_PRED_3: begin
        mul_a = theta4_3;
        mul_b = x_mem3;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K4_PRED_BIAS: begin
        mul_a = bias4;
        mul_b = Q_ONE;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K4_ERR: begin
        sub_a = (clamp_en4 ? clamp4 : x_state4);
        sub_b = mu_acc;
        mul_a = alpha_q;
        mul_b = sub_y;
      end

      S_K4_BACKSUM_0: begin
        add_a = back_sum;
        add_b = back_mem0;
      end

      S_K4_BACKSUM_1: begin
        add_a = back_sum;
        add_b = back_mem1;
      end

      S_K4_BACKEFF: begin
        mul_a = back_sum;
        mul_b = Q_ONE;
      end

      S_K4_BACKVEC_0: begin
        mul_a = theta4_0;
        mul_b = eps_i;
        add_a = backvec0;
        add_b = mul_y;
      end

      S_K4_BACKVEC_1: begin
        mul_a = theta4_1;
        mul_b = eps_i;
        add_a = backvec1;
        add_b = mul_y;
      end

      S_K4_BACKVEC_2: begin
        mul_a = theta4_2;
        mul_b = eps_i;
        add_a = backvec2;
        add_b = mul_y;
      end

      S_K4_BACKVEC_3: begin
        mul_a = theta4_3;
        mul_b = eps_i;
        add_a = backvec3;
        add_b = mul_y;
      end

      S_K4_WUP_0: begin
        mul_a = m_i;
        mul_b = x_mem0;
        add_a = theta4_0;
        add_b = mul_y;
      end

      S_K4_WUP_1: begin
        mul_a = m_i;
        mul_b = x_mem1;
        add_a = theta4_1;
        add_b = mul_y;
      end

      S_K4_WUP_2: begin
        mul_a = m_i;
        mul_b = x_mem2;
        add_a = theta4_2;
        add_b = mul_y;
      end

      S_K4_WUP_3: begin
        mul_a = m_i;
        mul_b = x_mem3;
        add_a = theta4_3;
        add_b = mul_y;
      end

      S_K4_WUP_BIAS: begin
        mul_a = m_i;
        mul_b = Q_ONE;
        add_a = bias4;
        add_b = mul_y;
      end

      S_K4_STATE: begin
        sub_a = back_eff;
        sub_b = eps_i;
        mul_a = gamma_q;
        mul_b = sub_y;
        add_a = x_state4;
        add_b = mul_y;
      end

      S_K5_PRED_0: begin
        mul_a = theta5_0;
        mul_b = x_mem0;
      end

      S_K5_PRED_1: begin
        mul_a = theta5_1;
        mul_b = x_mem1;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K5_PRED_2: begin
        mul_a = theta5_2;
        mul_b = x_mem2;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K5_PRED_3: begin
        mul_a = theta5_3;
        mul_b = x_mem3;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K5_PRED_BIAS: begin
        mul_a = bias5;
        mul_b = Q_ONE;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K5_ERR: begin
        sub_a = (clamp_en5 ? clamp5 : x_state5);
        sub_b = mu_acc;
        mul_a = alpha_q;
        mul_b = sub_y;
      end

      S_K5_BACKSUM_0: begin
        add_a = back_sum;
        add_b = back_mem0;
      end

      S_K5_BACKSUM_1: begin
        add_a = back_sum;
        add_b = back_mem1;
      end

      S_K5_BACKEFF: begin
        mul_a = back_sum;
        mul_b = Q_ONE;
      end

      S_K5_BACKVEC_0: begin
        mul_a = theta5_0;
        mul_b = eps_i;
        add_a = backvec0;
        add_b = mul_y;
      end

      S_K5_BACKVEC_1: begin
        mul_a = theta5_1;
        mul_b = eps_i;
        add_a = backvec1;
        add_b = mul_y;
      end

      S_K5_BACKVEC_2: begin
        mul_a = theta5_2;
        mul_b = eps_i;
        add_a = backvec2;
        add_b = mul_y;
      end

      S_K5_BACKVEC_3: begin
        mul_a = theta5_3;
        mul_b = eps_i;
        add_a = backvec3;
        add_b = mul_y;
      end

      S_K5_WUP_0: begin
        mul_a = m_i;
        mul_b = x_mem0;
        add_a = theta5_0;
        add_b = mul_y;
      end

      S_K5_WUP_1: begin
        mul_a = m_i;
        mul_b = x_mem1;
        add_a = theta5_1;
        add_b = mul_y;
      end

      S_K5_WUP_2: begin
        mul_a = m_i;
        mul_b = x_mem2;
        add_a = theta5_2;
        add_b = mul_y;
      end

      S_K5_WUP_3: begin
        mul_a = m_i;
        mul_b = x_mem3;
        add_a = theta5_3;
        add_b = mul_y;
      end

      S_K5_WUP_BIAS: begin
        mul_a = m_i;
        mul_b = Q_ONE;
        add_a = bias5;
        add_b = mul_y;
      end

      S_K5_STATE: begin
        sub_a = back_eff;
        sub_b = eps_i;
        mul_a = gamma_q;
        mul_b = sub_y;
        add_a = x_state5;
        add_b = mul_y;
      end

      S_K6_PRED_0: begin
        mul_a = theta6_0;
        mul_b = x_mem0;
      end

      S_K6_PRED_1: begin
        mul_a = theta6_1;
        mul_b = x_mem1;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K6_PRED_2: begin
        mul_a = theta6_2;
        mul_b = x_mem2;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K6_PRED_3: begin
        mul_a = theta6_3;
        mul_b = x_mem3;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K6_PRED_BIAS: begin
        mul_a = bias6;
        mul_b = Q_ONE;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K6_ERR: begin
        sub_a = (clamp_en6 ? clamp6 : x_state6);
        sub_b = mu_acc;
        mul_a = alpha_q;
        mul_b = sub_y;
      end

      S_K6_BACKSUM_0: begin
        add_a = back_sum;
        add_b = back_mem0;
      end

      S_K6_BACKSUM_1: begin
        add_a = back_sum;
        add_b = back_mem1;
      end

      S_K6_BACKEFF: begin
        mul_a = back_sum;
        mul_b = Q_ONE;
      end

      S_K6_BACKVEC_0: begin
        mul_a = theta6_0;
        mul_b = eps_i;
        add_a = backvec0;
        add_b = mul_y;
      end

      S_K6_BACKVEC_1: begin
        mul_a = theta6_1;
        mul_b = eps_i;
        add_a = backvec1;
        add_b = mul_y;
      end

      S_K6_BACKVEC_2: begin
        mul_a = theta6_2;
        mul_b = eps_i;
        add_a = backvec2;
        add_b = mul_y;
      end

      S_K6_BACKVEC_3: begin
        mul_a = theta6_3;
        mul_b = eps_i;
        add_a = backvec3;
        add_b = mul_y;
      end

      S_K6_WUP_0: begin
        mul_a = m_i;
        mul_b = x_mem0;
        add_a = theta6_0;
        add_b = mul_y;
      end

      S_K6_WUP_1: begin
        mul_a = m_i;
        mul_b = x_mem1;
        add_a = theta6_1;
        add_b = mul_y;
      end

      S_K6_WUP_2: begin
        mul_a = m_i;
        mul_b = x_mem2;
        add_a = theta6_2;
        add_b = mul_y;
      end

      S_K6_WUP_3: begin
        mul_a = m_i;
        mul_b = x_mem3;
        add_a = theta6_3;
        add_b = mul_y;
      end

      S_K6_WUP_BIAS: begin
        mul_a = m_i;
        mul_b = Q_ONE;
        add_a = bias6;
        add_b = mul_y;
      end

      S_K6_STATE: begin
        sub_a = back_eff;
        sub_b = eps_i;
        mul_a = gamma_q;
        mul_b = sub_y;
        add_a = x_state6;
        add_b = mul_y;
      end

      S_K7_PRED_0: begin
        mul_a = theta7_0;
        mul_b = x_mem0;
      end

      S_K7_PRED_1: begin
        mul_a = theta7_1;
        mul_b = x_mem1;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K7_PRED_2: begin
        mul_a = theta7_2;
        mul_b = x_mem2;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K7_PRED_3: begin
        mul_a = theta7_3;
        mul_b = x_mem3;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K7_PRED_BIAS: begin
        mul_a = bias7;
        mul_b = Q_ONE;
        add_a = mu_acc;
        add_b = mul_y;
      end

      S_K7_ERR: begin
        sub_a = (clamp_en7 ? clamp7 : x_state7);
        sub_b = mu_acc;
        mul_a = alpha_q;
        mul_b = sub_y;
      end

      S_K7_BACKSUM_0: begin
        add_a = back_sum;
        add_b = back_mem0;
      end

      S_K7_BACKSUM_1: begin
        add_a = back_sum;
        add_b = back_mem1;
      end

      S_K7_BACKEFF: begin
        mul_a = back_sum;
        mul_b = Q_ONE;
      end

      S_K7_BACKVEC_0: begin
        mul_a = theta7_0;
        mul_b = eps_i;
        add_a = backvec0;
        add_b = mul_y;
      end

      S_K7_BACKVEC_1: begin
        mul_a = theta7_1;
        mul_b = eps_i;
        add_a = backvec1;
        add_b = mul_y;
      end

      S_K7_BACKVEC_2: begin
        mul_a = theta7_2;
        mul_b = eps_i;
        add_a = backvec2;
        add_b = mul_y;
      end

      S_K7_BACKVEC_3: begin
        mul_a = theta7_3;
        mul_b = eps_i;
        add_a = backvec3;
        add_b = mul_y;
      end

      S_K7_WUP_0: begin
        mul_a = m_i;
        mul_b = x_mem0;
        add_a = theta7_0;
        add_b = mul_y;
      end

      S_K7_WUP_1: begin
        mul_a = m_i;
        mul_b = x_mem1;
        add_a = theta7_1;
        add_b = mul_y;
      end

      S_K7_WUP_2: begin
        mul_a = m_i;
        mul_b = x_mem2;
        add_a = theta7_2;
        add_b = mul_y;
      end

      S_K7_WUP_3: begin
        mul_a = m_i;
        mul_b = x_mem3;
        add_a = theta7_3;
        add_b = mul_y;
      end

      S_K7_WUP_BIAS: begin
        mul_a = m_i;
        mul_b = Q_ONE;
        add_a = bias7;
        add_b = mul_y;
      end

      S_K7_STATE: begin
        sub_a = back_eff;
        sub_b = eps_i;
        mul_a = gamma_q;
        mul_b = sub_y;
        add_a = x_state7;
        add_b = mul_y;
      end

      default: begin end
    endcase
  end

  always_comb begin
    debug_x_q_o = Q_ZERO;
    debug_back_q_o = Q_ZERO;
    debug_backvec_q_o = Q_ZERO;
    if (debug_read_en_i) begin
    unique case (debug_x_addr_i)
      2'd0: debug_x_q_o = x_mem0;
      2'd1: debug_x_q_o = x_mem1;
      2'd2: debug_x_q_o = x_mem2;
      2'd3: debug_x_q_o = x_mem3;
      default: debug_x_q_o = Q_ZERO;
    endcase
      unique case (debug_back_addr_i)
        1'd0: debug_back_q_o = back_mem0;
        1'd1: debug_back_q_o = back_mem1;
        default: debug_back_q_o = Q_ZERO;
      endcase
    unique case (debug_backvec_addr_i)
      2'd0: debug_backvec_q_o = backvec0;
      2'd1: debug_backvec_q_o = backvec1;
      2'd2: debug_backvec_q_o = backvec2;
      2'd3: debug_backvec_q_o = backvec3;
      default: debug_backvec_q_o = Q_ZERO;
    endcase
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE;
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;
      action_q_o <= Q_ZERO;
      active_neuron_o <= 3'd0;
      x_mem0 <= Q_ZERO;
      x_mem1 <= Q_ZERO;
      x_mem2 <= Q_ZERO;
      x_mem3 <= Q_ZERO;
      back_mem0 <= Q_ZERO;
      back_mem1 <= Q_ZERO;
      backvec0 <= Q_ZERO;
      backvec1 <= Q_ZERO;
      backvec2 <= Q_ZERO;
      backvec3 <= Q_ZERO;
      x_state0 <= Q_ZERO;
      x_state1 <= Q_ZERO;
      x_state2 <= Q_ZERO;
      x_state3 <= Q_ZERO;
      x_state4 <= Q_ZERO;
      x_state5 <= Q_ZERO;
      x_state6 <= Q_ZERO;
      x_state7 <= Q_ZERO;
      clamp0 <= Q_ZERO;
      clamp1 <= Q_ZERO;
      clamp2 <= Q_ZERO;
      clamp3 <= Q_ZERO;
      clamp4 <= Q_ZERO;
      clamp5 <= Q_ZERO;
      clamp6 <= Q_ZERO;
      clamp7 <= Q_ZERO;
      clamp_en0 <= 1'b0;
      clamp_en1 <= 1'b0;
      clamp_en2 <= 1'b0;
      clamp_en3 <= 1'b0;
      clamp_en4 <= 1'b0;
      clamp_en5 <= 1'b0;
      clamp_en6 <= 1'b0;
      clamp_en7 <= 1'b0;
      theta0_0 <= 14'sd567;
      theta0_1 <= -14'sd514;
      theta0_2 <= 14'sd46;
      theta0_3 <= -14'sd494;
      theta1_0 <= 14'sd223;
      theta1_1 <= -14'sd249;
      theta1_2 <= 14'sd222;
      theta1_3 <= -14'sd151;
      theta2_0 <= 14'sd601;
      theta2_1 <= -14'sd429;
      theta2_2 <= -14'sd432;
      theta2_3 <= -14'sd432;
      theta3_0 <= 14'sd651;
      theta3_1 <= 14'sd241;
      theta3_2 <= 14'sd697;
      theta3_3 <= -14'sd598;
      theta4_0 <= -14'sd718;
      theta4_1 <= -14'sd566;
      theta4_2 <= -14'sd487;
      theta4_3 <= 14'sd293;
      theta5_0 <= 14'sd259;
      theta5_1 <= 14'sd602;
      theta5_2 <= -14'sd374;
      theta5_3 <= -14'sd494;
      theta6_0 <= 14'sd384;
      theta6_1 <= -14'sd293;
      theta6_2 <= 14'sd439;
      theta6_3 <= -14'sd172;
      theta7_0 <= 14'sd414;
      theta7_1 <= -14'sd563;
      theta7_2 <= -14'sd365;
      theta7_3 <= 14'sd221;
      bias0 <= 14'sd0;
      bias1 <= 14'sd0;
      bias2 <= 14'sd0;
      bias3 <= 14'sd0;
      bias4 <= 14'sd0;
      bias5 <= 14'sd0;
      bias6 <= 14'sd0;
      bias7 <= 14'sd0;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
    end else if (state_reset_i) begin
      st <= S_IDLE;
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;
      action_q_o <= Q_ZERO;
      active_neuron_o <= 3'd0;
      x_mem0 <= Q_ZERO;
      x_mem1 <= Q_ZERO;
      x_mem2 <= Q_ZERO;
      x_mem3 <= Q_ZERO;
      back_mem0 <= Q_ZERO;
      back_mem1 <= Q_ZERO;
      backvec0 <= Q_ZERO;
      backvec1 <= Q_ZERO;
      backvec2 <= Q_ZERO;
      backvec3 <= Q_ZERO;
      x_state0 <= Q_ZERO;
      x_state1 <= Q_ZERO;
      x_state2 <= Q_ZERO;
      x_state3 <= Q_ZERO;
      x_state4 <= Q_ZERO;
      x_state5 <= Q_ZERO;
      x_state6 <= Q_ZERO;
      x_state7 <= Q_ZERO;
      clamp0 <= Q_ZERO;
      clamp1 <= Q_ZERO;
      clamp2 <= Q_ZERO;
      clamp3 <= Q_ZERO;
      clamp4 <= Q_ZERO;
      clamp5 <= Q_ZERO;
      clamp6 <= Q_ZERO;
      clamp7 <= Q_ZERO;
      clamp_en0 <= 1'b0;
      clamp_en1 <= 1'b0;
      clamp_en2 <= 1'b0;
      clamp_en3 <= 1'b0;
      clamp_en4 <= 1'b0;
      clamp_en5 <= 1'b0;
      clamp_en6 <= 1'b0;
      clamp_en7 <= 1'b0;
      mu_acc <= Q_ZERO;
      eps_i <= Q_ZERO;
      m_i <= Q_ZERO;
      back_sum <= Q_ZERO;
      back_eff <= Q_ZERO;
    end else begin
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;

      if (sensory_valid_i) begin
        unique case (sensory_addr_i)
          2'd0: x_mem0 <= sensory_q_i;
          2'd1: x_mem1 <= sensory_q_i;
          2'd2: x_mem2 <= sensory_q_i;
          2'd3: x_mem3 <= sensory_q_i;
          default: begin end
        endcase
      end
      if (back_valid_i) begin
        unique case (back_addr_i)
          1'd0: back_mem0 <= back_q_i;
          1'd1: back_mem1 <= back_q_i;
          default: begin end
        endcase
      end
      if (clamp_valid_i) begin
        unique case (clamp_addr_i)
          3'd0: begin clamp0 <= clamp_q_i; clamp_en0 <= 1'b1; end
          3'd1: begin clamp1 <= clamp_q_i; clamp_en1 <= 1'b1; end
          3'd2: begin clamp2 <= clamp_q_i; clamp_en2 <= 1'b1; end
          3'd3: begin clamp3 <= clamp_q_i; clamp_en3 <= 1'b1; end
          3'd4: begin clamp4 <= clamp_q_i; clamp_en4 <= 1'b1; end
          3'd5: begin clamp5 <= clamp_q_i; clamp_en5 <= 1'b1; end
          3'd6: begin clamp6 <= clamp_q_i; clamp_en6 <= 1'b1; end
          3'd7: begin clamp7 <= clamp_q_i; clamp_en7 <= 1'b1; end
          default: begin end
        endcase
      end

      unique case (st)
        S_IDLE: begin
          if (enable_i) begin
            active_neuron_o <= 3'd0;
            mu_acc <= Q_ZERO;
            back_sum <= Q_ZERO;
            backvec0 <= Q_ZERO;
            backvec1 <= Q_ZERO;
            backvec2 <= Q_ZERO;
            backvec3 <= Q_ZERO;
            st <= S_K0_PRED_0;
          end
        end

        S_K0_PRED_0: begin
          backvec0 <= Q_ZERO;
          backvec1 <= Q_ZERO;
          backvec2 <= Q_ZERO;
          backvec3 <= Q_ZERO;
          mu_acc <= mul_y;
          st <= S_K0_PRED_1;
        end

        S_K0_PRED_1: begin
          mu_acc <= add_y;
          st <= S_K0_PRED_2;
        end

        S_K0_PRED_2: begin
          mu_acc <= add_y;
          st <= S_K0_PRED_3;
        end

        S_K0_PRED_3: begin
          mu_acc <= add_y;
          st <= S_K0_PRED_BIAS;
        end

        S_K0_PRED_BIAS: begin
          mu_acc <= add_y;
          st <= S_K0_ERR;
        end

        S_K0_ERR: begin
          eps_i <= sub_y;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_K0_BACKSUM_0;
        end

        S_K0_BACKSUM_0: begin
          back_sum <= add_y;
          st <= S_K0_BACKSUM_1;
        end

        S_K0_BACKSUM_1: begin
          back_sum <= add_y;
          st <= S_K0_BACKEFF;
        end

        S_K0_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_K0_BACKVEC_0;
        end

        S_K0_BACKVEC_0: begin
          backvec0 <= mul_y;
          st <= S_K0_BACKVEC_1;
        end

        S_K0_BACKVEC_1: begin
          backvec1 <= mul_y;
          st <= S_K0_BACKVEC_2;
        end

        S_K0_BACKVEC_2: begin
          backvec2 <= mul_y;
          st <= S_K0_BACKVEC_3;
        end

        S_K0_BACKVEC_3: begin
          backvec3 <= mul_y;
          st <= S_K0_WUP_0;
        end

        S_K0_WUP_0: begin
          theta0_0 <= add_y;
          st <= S_K0_WUP_1;
        end

        S_K0_WUP_1: begin
          theta0_1 <= add_y;
          st <= S_K0_WUP_2;
        end

        S_K0_WUP_2: begin
          theta0_2 <= add_y;
          st <= S_K0_WUP_3;
        end

        S_K0_WUP_3: begin
          theta0_3 <= add_y;
          st <= S_K0_WUP_BIAS;
        end

        S_K0_WUP_BIAS: begin
          bias0 <= add_y;
          st <= S_K0_STATE;
        end

        S_K0_STATE: begin
          x_state0 <= (clamp_en0 ? clamp0 : add_y);
          x_mem0 <= (clamp_en0 ? clamp0 : add_y);
          active_neuron_o <= 3'd1;
          mu_acc <= Q_ZERO;
          back_sum <= Q_ZERO;
          st <= S_K1_PRED_0;
        end

        S_K1_PRED_0: begin
          mu_acc <= mul_y;
          st <= S_K1_PRED_1;
        end

        S_K1_PRED_1: begin
          mu_acc <= add_y;
          st <= S_K1_PRED_2;
        end

        S_K1_PRED_2: begin
          mu_acc <= add_y;
          st <= S_K1_PRED_3;
        end

        S_K1_PRED_3: begin
          mu_acc <= add_y;
          st <= S_K1_PRED_BIAS;
        end

        S_K1_PRED_BIAS: begin
          mu_acc <= add_y;
          st <= S_K1_ERR;
        end

        S_K1_ERR: begin
          eps_i <= sub_y;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_K1_BACKSUM_0;
        end

        S_K1_BACKSUM_0: begin
          back_sum <= add_y;
          st <= S_K1_BACKSUM_1;
        end

        S_K1_BACKSUM_1: begin
          back_sum <= add_y;
          st <= S_K1_BACKEFF;
        end

        S_K1_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_K1_BACKVEC_0;
        end

        S_K1_BACKVEC_0: begin
          backvec0 <= add_y;
          st <= S_K1_BACKVEC_1;
        end

        S_K1_BACKVEC_1: begin
          backvec1 <= add_y;
          st <= S_K1_BACKVEC_2;
        end

        S_K1_BACKVEC_2: begin
          backvec2 <= add_y;
          st <= S_K1_BACKVEC_3;
        end

        S_K1_BACKVEC_3: begin
          backvec3 <= add_y;
          st <= S_K1_WUP_0;
        end

        S_K1_WUP_0: begin
          theta1_0 <= add_y;
          st <= S_K1_WUP_1;
        end

        S_K1_WUP_1: begin
          theta1_1 <= add_y;
          st <= S_K1_WUP_2;
        end

        S_K1_WUP_2: begin
          theta1_2 <= add_y;
          st <= S_K1_WUP_3;
        end

        S_K1_WUP_3: begin
          theta1_3 <= add_y;
          st <= S_K1_WUP_BIAS;
        end

        S_K1_WUP_BIAS: begin
          bias1 <= add_y;
          st <= S_K1_STATE;
        end

        S_K1_STATE: begin
          x_state1 <= (clamp_en1 ? clamp1 : add_y);
          x_mem1 <= (clamp_en1 ? clamp1 : add_y);
          active_neuron_o <= 3'd2;
          mu_acc <= Q_ZERO;
          back_sum <= Q_ZERO;
          st <= S_K2_PRED_0;
        end

        S_K2_PRED_0: begin
          mu_acc <= mul_y;
          st <= S_K2_PRED_1;
        end

        S_K2_PRED_1: begin
          mu_acc <= add_y;
          st <= S_K2_PRED_2;
        end

        S_K2_PRED_2: begin
          mu_acc <= add_y;
          st <= S_K2_PRED_3;
        end

        S_K2_PRED_3: begin
          mu_acc <= add_y;
          st <= S_K2_PRED_BIAS;
        end

        S_K2_PRED_BIAS: begin
          mu_acc <= add_y;
          st <= S_K2_ERR;
        end

        S_K2_ERR: begin
          eps_i <= sub_y;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_K2_BACKSUM_0;
        end

        S_K2_BACKSUM_0: begin
          back_sum <= add_y;
          st <= S_K2_BACKSUM_1;
        end

        S_K2_BACKSUM_1: begin
          back_sum <= add_y;
          st <= S_K2_BACKEFF;
        end

        S_K2_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_K2_BACKVEC_0;
        end

        S_K2_BACKVEC_0: begin
          backvec0 <= add_y;
          st <= S_K2_BACKVEC_1;
        end

        S_K2_BACKVEC_1: begin
          backvec1 <= add_y;
          st <= S_K2_BACKVEC_2;
        end

        S_K2_BACKVEC_2: begin
          backvec2 <= add_y;
          st <= S_K2_BACKVEC_3;
        end

        S_K2_BACKVEC_3: begin
          backvec3 <= add_y;
          st <= S_K2_WUP_0;
        end

        S_K2_WUP_0: begin
          theta2_0 <= add_y;
          st <= S_K2_WUP_1;
        end

        S_K2_WUP_1: begin
          theta2_1 <= add_y;
          st <= S_K2_WUP_2;
        end

        S_K2_WUP_2: begin
          theta2_2 <= add_y;
          st <= S_K2_WUP_3;
        end

        S_K2_WUP_3: begin
          theta2_3 <= add_y;
          st <= S_K2_WUP_BIAS;
        end

        S_K2_WUP_BIAS: begin
          bias2 <= add_y;
          st <= S_K2_STATE;
        end

        S_K2_STATE: begin
          x_state2 <= (clamp_en2 ? clamp2 : add_y);
          x_mem2 <= (clamp_en2 ? clamp2 : add_y);
          active_neuron_o <= 3'd3;
          mu_acc <= Q_ZERO;
          back_sum <= Q_ZERO;
          st <= S_K3_PRED_0;
        end

        S_K3_PRED_0: begin
          mu_acc <= mul_y;
          st <= S_K3_PRED_1;
        end

        S_K3_PRED_1: begin
          mu_acc <= add_y;
          st <= S_K3_PRED_2;
        end

        S_K3_PRED_2: begin
          mu_acc <= add_y;
          st <= S_K3_PRED_3;
        end

        S_K3_PRED_3: begin
          mu_acc <= add_y;
          st <= S_K3_PRED_BIAS;
        end

        S_K3_PRED_BIAS: begin
          mu_acc <= add_y;
          st <= S_K3_ERR;
        end

        S_K3_ERR: begin
          eps_i <= sub_y;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_K3_BACKSUM_0;
        end

        S_K3_BACKSUM_0: begin
          back_sum <= add_y;
          st <= S_K3_BACKSUM_1;
        end

        S_K3_BACKSUM_1: begin
          back_sum <= add_y;
          st <= S_K3_BACKEFF;
        end

        S_K3_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_K3_BACKVEC_0;
        end

        S_K3_BACKVEC_0: begin
          backvec0 <= add_y;
          st <= S_K3_BACKVEC_1;
        end

        S_K3_BACKVEC_1: begin
          backvec1 <= add_y;
          st <= S_K3_BACKVEC_2;
        end

        S_K3_BACKVEC_2: begin
          backvec2 <= add_y;
          st <= S_K3_BACKVEC_3;
        end

        S_K3_BACKVEC_3: begin
          backvec3 <= add_y;
          st <= S_K3_WUP_0;
        end

        S_K3_WUP_0: begin
          theta3_0 <= add_y;
          st <= S_K3_WUP_1;
        end

        S_K3_WUP_1: begin
          theta3_1 <= add_y;
          st <= S_K3_WUP_2;
        end

        S_K3_WUP_2: begin
          theta3_2 <= add_y;
          st <= S_K3_WUP_3;
        end

        S_K3_WUP_3: begin
          theta3_3 <= add_y;
          st <= S_K3_WUP_BIAS;
        end

        S_K3_WUP_BIAS: begin
          bias3 <= add_y;
          st <= S_K3_STATE;
        end

        S_K3_STATE: begin
          x_state3 <= (clamp_en3 ? clamp3 : add_y);
          x_mem3 <= (clamp_en3 ? clamp3 : add_y);
          active_neuron_o <= 3'd4;
          mu_acc <= Q_ZERO;
          back_sum <= Q_ZERO;
          st <= S_K4_PRED_0;
        end

        S_K4_PRED_0: begin
          mu_acc <= mul_y;
          st <= S_K4_PRED_1;
        end

        S_K4_PRED_1: begin
          mu_acc <= add_y;
          st <= S_K4_PRED_2;
        end

        S_K4_PRED_2: begin
          mu_acc <= add_y;
          st <= S_K4_PRED_3;
        end

        S_K4_PRED_3: begin
          mu_acc <= add_y;
          st <= S_K4_PRED_BIAS;
        end

        S_K4_PRED_BIAS: begin
          mu_acc <= add_y;
          st <= S_K4_ERR;
        end

        S_K4_ERR: begin
          eps_i <= sub_y;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_K4_BACKSUM_0;
        end

        S_K4_BACKSUM_0: begin
          back_sum <= add_y;
          st <= S_K4_BACKSUM_1;
        end

        S_K4_BACKSUM_1: begin
          back_sum <= add_y;
          st <= S_K4_BACKEFF;
        end

        S_K4_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_K4_BACKVEC_0;
        end

        S_K4_BACKVEC_0: begin
          backvec0 <= add_y;
          st <= S_K4_BACKVEC_1;
        end

        S_K4_BACKVEC_1: begin
          backvec1 <= add_y;
          st <= S_K4_BACKVEC_2;
        end

        S_K4_BACKVEC_2: begin
          backvec2 <= add_y;
          st <= S_K4_BACKVEC_3;
        end

        S_K4_BACKVEC_3: begin
          backvec3 <= add_y;
          st <= S_K4_WUP_0;
        end

        S_K4_WUP_0: begin
          theta4_0 <= add_y;
          st <= S_K4_WUP_1;
        end

        S_K4_WUP_1: begin
          theta4_1 <= add_y;
          st <= S_K4_WUP_2;
        end

        S_K4_WUP_2: begin
          theta4_2 <= add_y;
          st <= S_K4_WUP_3;
        end

        S_K4_WUP_3: begin
          theta4_3 <= add_y;
          st <= S_K4_WUP_BIAS;
        end

        S_K4_WUP_BIAS: begin
          bias4 <= add_y;
          st <= S_K4_STATE;
        end

        S_K4_STATE: begin
          x_state4 <= (clamp_en4 ? clamp4 : add_y);
          active_neuron_o <= 3'd5;
          mu_acc <= Q_ZERO;
          back_sum <= Q_ZERO;
          st <= S_K5_PRED_0;
        end

        S_K5_PRED_0: begin
          mu_acc <= mul_y;
          st <= S_K5_PRED_1;
        end

        S_K5_PRED_1: begin
          mu_acc <= add_y;
          st <= S_K5_PRED_2;
        end

        S_K5_PRED_2: begin
          mu_acc <= add_y;
          st <= S_K5_PRED_3;
        end

        S_K5_PRED_3: begin
          mu_acc <= add_y;
          st <= S_K5_PRED_BIAS;
        end

        S_K5_PRED_BIAS: begin
          mu_acc <= add_y;
          st <= S_K5_ERR;
        end

        S_K5_ERR: begin
          eps_i <= sub_y;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_K5_BACKSUM_0;
        end

        S_K5_BACKSUM_0: begin
          back_sum <= add_y;
          st <= S_K5_BACKSUM_1;
        end

        S_K5_BACKSUM_1: begin
          back_sum <= add_y;
          st <= S_K5_BACKEFF;
        end

        S_K5_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_K5_BACKVEC_0;
        end

        S_K5_BACKVEC_0: begin
          backvec0 <= add_y;
          st <= S_K5_BACKVEC_1;
        end

        S_K5_BACKVEC_1: begin
          backvec1 <= add_y;
          st <= S_K5_BACKVEC_2;
        end

        S_K5_BACKVEC_2: begin
          backvec2 <= add_y;
          st <= S_K5_BACKVEC_3;
        end

        S_K5_BACKVEC_3: begin
          backvec3 <= add_y;
          st <= S_K5_WUP_0;
        end

        S_K5_WUP_0: begin
          theta5_0 <= add_y;
          st <= S_K5_WUP_1;
        end

        S_K5_WUP_1: begin
          theta5_1 <= add_y;
          st <= S_K5_WUP_2;
        end

        S_K5_WUP_2: begin
          theta5_2 <= add_y;
          st <= S_K5_WUP_3;
        end

        S_K5_WUP_3: begin
          theta5_3 <= add_y;
          st <= S_K5_WUP_BIAS;
        end

        S_K5_WUP_BIAS: begin
          bias5 <= add_y;
          st <= S_K5_STATE;
        end

        S_K5_STATE: begin
          x_state5 <= (clamp_en5 ? clamp5 : add_y);
          active_neuron_o <= 3'd6;
          mu_acc <= Q_ZERO;
          back_sum <= Q_ZERO;
          st <= S_K6_PRED_0;
        end

        S_K6_PRED_0: begin
          mu_acc <= mul_y;
          st <= S_K6_PRED_1;
        end

        S_K6_PRED_1: begin
          mu_acc <= add_y;
          st <= S_K6_PRED_2;
        end

        S_K6_PRED_2: begin
          mu_acc <= add_y;
          st <= S_K6_PRED_3;
        end

        S_K6_PRED_3: begin
          mu_acc <= add_y;
          st <= S_K6_PRED_BIAS;
        end

        S_K6_PRED_BIAS: begin
          mu_acc <= add_y;
          st <= S_K6_ERR;
        end

        S_K6_ERR: begin
          eps_i <= sub_y;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_K6_BACKSUM_0;
        end

        S_K6_BACKSUM_0: begin
          back_sum <= add_y;
          st <= S_K6_BACKSUM_1;
        end

        S_K6_BACKSUM_1: begin
          back_sum <= add_y;
          st <= S_K6_BACKEFF;
        end

        S_K6_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_K6_BACKVEC_0;
        end

        S_K6_BACKVEC_0: begin
          backvec0 <= add_y;
          st <= S_K6_BACKVEC_1;
        end

        S_K6_BACKVEC_1: begin
          backvec1 <= add_y;
          st <= S_K6_BACKVEC_2;
        end

        S_K6_BACKVEC_2: begin
          backvec2 <= add_y;
          st <= S_K6_BACKVEC_3;
        end

        S_K6_BACKVEC_3: begin
          backvec3 <= add_y;
          st <= S_K6_WUP_0;
        end

        S_K6_WUP_0: begin
          theta6_0 <= add_y;
          st <= S_K6_WUP_1;
        end

        S_K6_WUP_1: begin
          theta6_1 <= add_y;
          st <= S_K6_WUP_2;
        end

        S_K6_WUP_2: begin
          theta6_2 <= add_y;
          st <= S_K6_WUP_3;
        end

        S_K6_WUP_3: begin
          theta6_3 <= add_y;
          st <= S_K6_WUP_BIAS;
        end

        S_K6_WUP_BIAS: begin
          bias6 <= add_y;
          st <= S_K6_STATE;
        end

        S_K6_STATE: begin
          x_state6 <= (clamp_en6 ? clamp6 : add_y);
          active_neuron_o <= 3'd7;
          mu_acc <= Q_ZERO;
          back_sum <= Q_ZERO;
          st <= S_K7_PRED_0;
        end

        S_K7_PRED_0: begin
          mu_acc <= mul_y;
          st <= S_K7_PRED_1;
        end

        S_K7_PRED_1: begin
          mu_acc <= add_y;
          st <= S_K7_PRED_2;
        end

        S_K7_PRED_2: begin
          mu_acc <= add_y;
          st <= S_K7_PRED_3;
        end

        S_K7_PRED_3: begin
          mu_acc <= add_y;
          st <= S_K7_PRED_BIAS;
        end

        S_K7_PRED_BIAS: begin
          mu_acc <= add_y;
          st <= S_K7_ERR;
        end

        S_K7_ERR: begin
          eps_i <= sub_y;
          m_i <= mul_y;
          back_sum <= Q_ZERO;
          st <= S_K7_BACKSUM_0;
        end

        S_K7_BACKSUM_0: begin
          back_sum <= add_y;
          st <= S_K7_BACKSUM_1;
        end

        S_K7_BACKSUM_1: begin
          back_sum <= add_y;
          st <= S_K7_BACKEFF;
        end

        S_K7_BACKEFF: begin
          back_eff <= mul_y;
          st <= S_K7_BACKVEC_0;
        end

        S_K7_BACKVEC_0: begin
          backvec0 <= add_y;
          st <= S_K7_BACKVEC_1;
        end

        S_K7_BACKVEC_1: begin
          backvec1 <= add_y;
          st <= S_K7_BACKVEC_2;
        end

        S_K7_BACKVEC_2: begin
          backvec2 <= add_y;
          st <= S_K7_BACKVEC_3;
        end

        S_K7_BACKVEC_3: begin
          backvec3 <= add_y;
          st <= S_K7_WUP_0;
        end

        S_K7_WUP_0: begin
          theta7_0 <= add_y;
          st <= S_K7_WUP_1;
        end

        S_K7_WUP_1: begin
          theta7_1 <= add_y;
          st <= S_K7_WUP_2;
        end

        S_K7_WUP_2: begin
          theta7_2 <= add_y;
          st <= S_K7_WUP_3;
        end

        S_K7_WUP_3: begin
          theta7_3 <= add_y;
          st <= S_K7_WUP_BIAS;
        end

        S_K7_WUP_BIAS: begin
          bias7 <= add_y;
          st <= S_K7_STATE;
        end

        S_K7_STATE: begin
          x_state7 <= (clamp_en7 ? clamp7 : add_y);
          tile_tick_o <= 1'b1;
          action_valid_o <= 1'b1;
          action_q_o <= (clamp_en7 ? clamp7 : add_y);
          if (enable_i) begin
            active_neuron_o <= 3'd0;
            mu_acc <= Q_ZERO;
            back_sum <= Q_ZERO;
            st <= S_K0_PRED_0;
          end else begin
            st <= S_IDLE;
          end
        end

        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

`default_nettype wire
