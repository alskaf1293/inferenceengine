`timescale 1ns/1ps
`default_nettype none

module local_neighbor_layerpair_8x8_degree4_struct_q4_10 #(
    parameter int ACT_KIND = 1
) (
    input  logic clk,
    input  logic rst_n,
    input  logic state_reset_i,
    input  logic tick_i,
    input  logic learn_enable_i,
    input  logic signed [13:0] alpha_q_i,
    input  logic signed [13:0] gamma_q_i,
    input  logic load_x_i,
    input  logic [0:0] load_network_i,
    input  logic [0:0] load_layer_i,
    input  logic [2:0] load_index_i,
    input  logic signed [13:0] load_value_q_i,
    output logic tick_o,
    output logic signed [111:0] final_x_flat_q_o,
    output logic [31:0] active_edges_per_network_o,
    output logic [31:0] logical_neurons_total_o
);
  typedef logic signed [13:0] q_t;
  localparam int NETWORKS = 1;
  localparam int LAYERS = 2;
  localparam int MAX_WIDTH = 8;
  localparam int MAX_EDGES = 38;

  localparam int FRAC_BITS = 10;
  localparam signed [13:0] Q_ZERO = 14'sd0;
  localparam signed [13:0] Q_ONE = 14'sd1024;
  localparam signed [13:0] Q_MAX = 14'sh1fff;
  localparam signed [13:0] Q_MIN = 14'sh2000;

  function automatic signed [13:0] q_sat(input signed [27:0] value);
    begin
      if (value > $signed({{14{Q_MAX[13]}}, Q_MAX})) q_sat = Q_MAX;
      else if (value < $signed({{14{Q_MIN[13]}}, Q_MIN})) q_sat = Q_MIN;
      else q_sat = value[13:0];
    end
  endfunction

  function automatic signed [13:0] q_add(input signed [13:0] a, input signed [13:0] b);
    q_add = q_sat($signed({{14{a[13]}}, a}) + $signed({{14{b[13]}}, b}));
  endfunction

  function automatic signed [13:0] q_sub(input signed [13:0] a, input signed [13:0] b);
    q_sub = q_sat($signed({{14{a[13]}}, a}) - $signed({{14{b[13]}}, b}));
  endfunction

  function automatic signed [13:0] q_mul(input signed [13:0] a, input signed [13:0] b);
    logic signed [27:0] product;
    logic signed [27:0] rounded;
    begin
      product = $signed(a) * $signed(b);
      if (product >= 0) rounded = product + 28'sd512;
      else rounded = product - 28'sd512;
      q_mul = q_sat(rounded >>> FRAC_BITS);
    end
  endfunction

  function automatic signed [13:0] q_relu(input signed [13:0] value);
    q_relu = value[13] ? Q_ZERO : value;
  endfunction

  function automatic signed [13:0] q_relu_prime(input signed [13:0] value);
    q_relu_prime = (value[13] || value == Q_ZERO) ? Q_ZERO : Q_ONE;
  endfunction

  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];
  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];
  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];
  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];

  q_t mu_next   [NETWORKS][LAYERS][MAX_WIDTH];
  q_t eps_next  [NETWORKS][LAYERS][MAX_WIDTH];
  q_t back_next [NETWORKS][LAYERS][MAX_WIDTH];
  q_t x_next    [NETWORKS][LAYERS][MAX_WIDTH];

  assign active_edges_per_network_o = 32'd38;
  assign logical_neurons_total_o = 32'd16;

  assign final_x_flat_q_o[0 +: 14] = x_state_q[0][1][0];
  assign final_x_flat_q_o[14 +: 14] = x_state_q[0][1][1];
  assign final_x_flat_q_o[28 +: 14] = x_state_q[0][1][2];
  assign final_x_flat_q_o[42 +: 14] = x_state_q[0][1][3];
  assign final_x_flat_q_o[56 +: 14] = x_state_q[0][1][4];
  assign final_x_flat_q_o[70 +: 14] = x_state_q[0][1][5];
  assign final_x_flat_q_o[84 +: 14] = x_state_q[0][1][6];
  assign final_x_flat_q_o[98 +: 14] = x_state_q[0][1][7];

  always_comb begin
    mu_next[0][0][0] = bias_q[0][0][0];
    back_next[0][0][0] = Q_ZERO;
    eps_next[0][0][0] = eps_q[0][0][0];
    x_next[0][0][0] = x_state_q[0][0][0];
    mu_next[0][0][1] = bias_q[0][0][1];
    back_next[0][0][1] = Q_ZERO;
    eps_next[0][0][1] = eps_q[0][0][1];
    x_next[0][0][1] = x_state_q[0][0][1];
    mu_next[0][0][2] = bias_q[0][0][2];
    back_next[0][0][2] = Q_ZERO;
    eps_next[0][0][2] = eps_q[0][0][2];
    x_next[0][0][2] = x_state_q[0][0][2];
    mu_next[0][0][3] = bias_q[0][0][3];
    back_next[0][0][3] = Q_ZERO;
    eps_next[0][0][3] = eps_q[0][0][3];
    x_next[0][0][3] = x_state_q[0][0][3];
    mu_next[0][0][4] = bias_q[0][0][4];
    back_next[0][0][4] = Q_ZERO;
    eps_next[0][0][4] = eps_q[0][0][4];
    x_next[0][0][4] = x_state_q[0][0][4];
    mu_next[0][0][5] = bias_q[0][0][5];
    back_next[0][0][5] = Q_ZERO;
    eps_next[0][0][5] = eps_q[0][0][5];
    x_next[0][0][5] = x_state_q[0][0][5];
    mu_next[0][0][6] = bias_q[0][0][6];
    back_next[0][0][6] = Q_ZERO;
    eps_next[0][0][6] = eps_q[0][0][6];
    x_next[0][0][6] = x_state_q[0][0][6];
    mu_next[0][0][7] = bias_q[0][0][7];
    back_next[0][0][7] = Q_ZERO;
    eps_next[0][0][7] = eps_q[0][0][7];
    x_next[0][0][7] = x_state_q[0][0][7];
    mu_next[0][1][0] = bias_q[0][1][0];
    back_next[0][1][0] = Q_ZERO;
    eps_next[0][1][0] = eps_q[0][1][0];
    x_next[0][1][0] = x_state_q[0][1][0];
    mu_next[0][1][1] = bias_q[0][1][1];
    back_next[0][1][1] = Q_ZERO;
    eps_next[0][1][1] = eps_q[0][1][1];
    x_next[0][1][1] = x_state_q[0][1][1];
    mu_next[0][1][2] = bias_q[0][1][2];
    back_next[0][1][2] = Q_ZERO;
    eps_next[0][1][2] = eps_q[0][1][2];
    x_next[0][1][2] = x_state_q[0][1][2];
    mu_next[0][1][3] = bias_q[0][1][3];
    back_next[0][1][3] = Q_ZERO;
    eps_next[0][1][3] = eps_q[0][1][3];
    x_next[0][1][3] = x_state_q[0][1][3];
    mu_next[0][1][4] = bias_q[0][1][4];
    back_next[0][1][4] = Q_ZERO;
    eps_next[0][1][4] = eps_q[0][1][4];
    x_next[0][1][4] = x_state_q[0][1][4];
    mu_next[0][1][5] = bias_q[0][1][5];
    back_next[0][1][5] = Q_ZERO;
    eps_next[0][1][5] = eps_q[0][1][5];
    x_next[0][1][5] = x_state_q[0][1][5];
    mu_next[0][1][6] = bias_q[0][1][6];
    back_next[0][1][6] = Q_ZERO;
    eps_next[0][1][6] = eps_q[0][1][6];
    x_next[0][1][6] = x_state_q[0][1][6];
    mu_next[0][1][7] = bias_q[0][1][7];
    back_next[0][1][7] = Q_ZERO;
    eps_next[0][1][7] = eps_q[0][1][7];
    x_next[0][1][7] = x_state_q[0][1][7];

    mu_next[0][1][0] = q_add(mu_next[0][1][0], q_mul(weight_q[0][0][0], q_relu(x_state_q[0][0][0])));
    mu_next[0][1][1] = q_add(mu_next[0][1][1], q_mul(weight_q[0][0][1], q_relu(x_state_q[0][0][0])));
    mu_next[0][1][2] = q_add(mu_next[0][1][2], q_mul(weight_q[0][0][2], q_relu(x_state_q[0][0][0])));
    mu_next[0][1][3] = q_add(mu_next[0][1][3], q_mul(weight_q[0][0][3], q_relu(x_state_q[0][0][0])));
    mu_next[0][1][0] = q_add(mu_next[0][1][0], q_mul(weight_q[0][0][4], q_relu(x_state_q[0][0][1])));
    mu_next[0][1][1] = q_add(mu_next[0][1][1], q_mul(weight_q[0][0][5], q_relu(x_state_q[0][0][1])));
    mu_next[0][1][2] = q_add(mu_next[0][1][2], q_mul(weight_q[0][0][6], q_relu(x_state_q[0][0][1])));
    mu_next[0][1][3] = q_add(mu_next[0][1][3], q_mul(weight_q[0][0][7], q_relu(x_state_q[0][0][1])));
    mu_next[0][1][0] = q_add(mu_next[0][1][0], q_mul(weight_q[0][0][8], q_relu(x_state_q[0][0][2])));
    mu_next[0][1][1] = q_add(mu_next[0][1][1], q_mul(weight_q[0][0][9], q_relu(x_state_q[0][0][2])));
    mu_next[0][1][2] = q_add(mu_next[0][1][2], q_mul(weight_q[0][0][10], q_relu(x_state_q[0][0][2])));
    mu_next[0][1][3] = q_add(mu_next[0][1][3], q_mul(weight_q[0][0][11], q_relu(x_state_q[0][0][2])));
    mu_next[0][1][4] = q_add(mu_next[0][1][4], q_mul(weight_q[0][0][12], q_relu(x_state_q[0][0][2])));
    mu_next[0][1][0] = q_add(mu_next[0][1][0], q_mul(weight_q[0][0][13], q_relu(x_state_q[0][0][3])));
    mu_next[0][1][1] = q_add(mu_next[0][1][1], q_mul(weight_q[0][0][14], q_relu(x_state_q[0][0][3])));
    mu_next[0][1][2] = q_add(mu_next[0][1][2], q_mul(weight_q[0][0][15], q_relu(x_state_q[0][0][3])));
    mu_next[0][1][3] = q_add(mu_next[0][1][3], q_mul(weight_q[0][0][16], q_relu(x_state_q[0][0][3])));
    mu_next[0][1][4] = q_add(mu_next[0][1][4], q_mul(weight_q[0][0][17], q_relu(x_state_q[0][0][3])));
    mu_next[0][1][5] = q_add(mu_next[0][1][5], q_mul(weight_q[0][0][18], q_relu(x_state_q[0][0][3])));
    mu_next[0][1][2] = q_add(mu_next[0][1][2], q_mul(weight_q[0][0][19], q_relu(x_state_q[0][0][4])));
    mu_next[0][1][3] = q_add(mu_next[0][1][3], q_mul(weight_q[0][0][20], q_relu(x_state_q[0][0][4])));
    mu_next[0][1][4] = q_add(mu_next[0][1][4], q_mul(weight_q[0][0][21], q_relu(x_state_q[0][0][4])));
    mu_next[0][1][5] = q_add(mu_next[0][1][5], q_mul(weight_q[0][0][22], q_relu(x_state_q[0][0][4])));
    mu_next[0][1][6] = q_add(mu_next[0][1][6], q_mul(weight_q[0][0][23], q_relu(x_state_q[0][0][4])));
    mu_next[0][1][7] = q_add(mu_next[0][1][7], q_mul(weight_q[0][0][24], q_relu(x_state_q[0][0][4])));
    mu_next[0][1][3] = q_add(mu_next[0][1][3], q_mul(weight_q[0][0][25], q_relu(x_state_q[0][0][5])));
    mu_next[0][1][4] = q_add(mu_next[0][1][4], q_mul(weight_q[0][0][26], q_relu(x_state_q[0][0][5])));
    mu_next[0][1][5] = q_add(mu_next[0][1][5], q_mul(weight_q[0][0][27], q_relu(x_state_q[0][0][5])));
    mu_next[0][1][6] = q_add(mu_next[0][1][6], q_mul(weight_q[0][0][28], q_relu(x_state_q[0][0][5])));
    mu_next[0][1][7] = q_add(mu_next[0][1][7], q_mul(weight_q[0][0][29], q_relu(x_state_q[0][0][5])));
    mu_next[0][1][4] = q_add(mu_next[0][1][4], q_mul(weight_q[0][0][30], q_relu(x_state_q[0][0][6])));
    mu_next[0][1][5] = q_add(mu_next[0][1][5], q_mul(weight_q[0][0][31], q_relu(x_state_q[0][0][6])));
    mu_next[0][1][6] = q_add(mu_next[0][1][6], q_mul(weight_q[0][0][32], q_relu(x_state_q[0][0][6])));
    mu_next[0][1][7] = q_add(mu_next[0][1][7], q_mul(weight_q[0][0][33], q_relu(x_state_q[0][0][6])));
    mu_next[0][1][4] = q_add(mu_next[0][1][4], q_mul(weight_q[0][0][34], q_relu(x_state_q[0][0][7])));
    mu_next[0][1][5] = q_add(mu_next[0][1][5], q_mul(weight_q[0][0][35], q_relu(x_state_q[0][0][7])));
    mu_next[0][1][6] = q_add(mu_next[0][1][6], q_mul(weight_q[0][0][36], q_relu(x_state_q[0][0][7])));
    mu_next[0][1][7] = q_add(mu_next[0][1][7], q_mul(weight_q[0][0][37], q_relu(x_state_q[0][0][7])));

    eps_next[0][0][0] = q_sub(x_state_q[0][0][0], mu_next[0][0][0]);
    eps_next[0][0][1] = q_sub(x_state_q[0][0][1], mu_next[0][0][1]);
    eps_next[0][0][2] = q_sub(x_state_q[0][0][2], mu_next[0][0][2]);
    eps_next[0][0][3] = q_sub(x_state_q[0][0][3], mu_next[0][0][3]);
    eps_next[0][0][4] = q_sub(x_state_q[0][0][4], mu_next[0][0][4]);
    eps_next[0][0][5] = q_sub(x_state_q[0][0][5], mu_next[0][0][5]);
    eps_next[0][0][6] = q_sub(x_state_q[0][0][6], mu_next[0][0][6]);
    eps_next[0][0][7] = q_sub(x_state_q[0][0][7], mu_next[0][0][7]);
    eps_next[0][1][0] = q_sub(x_state_q[0][1][0], mu_next[0][1][0]);
    eps_next[0][1][1] = q_sub(x_state_q[0][1][1], mu_next[0][1][1]);
    eps_next[0][1][2] = q_sub(x_state_q[0][1][2], mu_next[0][1][2]);
    eps_next[0][1][3] = q_sub(x_state_q[0][1][3], mu_next[0][1][3]);
    eps_next[0][1][4] = q_sub(x_state_q[0][1][4], mu_next[0][1][4]);
    eps_next[0][1][5] = q_sub(x_state_q[0][1][5], mu_next[0][1][5]);
    eps_next[0][1][6] = q_sub(x_state_q[0][1][6], mu_next[0][1][6]);
    eps_next[0][1][7] = q_sub(x_state_q[0][1][7], mu_next[0][1][7]);

    back_next[0][0][0] = q_add(back_next[0][0][0], q_mul(weight_q[0][0][0], eps_next[0][1][0]));
    back_next[0][0][0] = q_add(back_next[0][0][0], q_mul(weight_q[0][0][1], eps_next[0][1][1]));
    back_next[0][0][0] = q_add(back_next[0][0][0], q_mul(weight_q[0][0][2], eps_next[0][1][2]));
    back_next[0][0][0] = q_add(back_next[0][0][0], q_mul(weight_q[0][0][3], eps_next[0][1][3]));
    back_next[0][0][1] = q_add(back_next[0][0][1], q_mul(weight_q[0][0][4], eps_next[0][1][0]));
    back_next[0][0][1] = q_add(back_next[0][0][1], q_mul(weight_q[0][0][5], eps_next[0][1][1]));
    back_next[0][0][1] = q_add(back_next[0][0][1], q_mul(weight_q[0][0][6], eps_next[0][1][2]));
    back_next[0][0][1] = q_add(back_next[0][0][1], q_mul(weight_q[0][0][7], eps_next[0][1][3]));
    back_next[0][0][2] = q_add(back_next[0][0][2], q_mul(weight_q[0][0][8], eps_next[0][1][0]));
    back_next[0][0][2] = q_add(back_next[0][0][2], q_mul(weight_q[0][0][9], eps_next[0][1][1]));
    back_next[0][0][2] = q_add(back_next[0][0][2], q_mul(weight_q[0][0][10], eps_next[0][1][2]));
    back_next[0][0][2] = q_add(back_next[0][0][2], q_mul(weight_q[0][0][11], eps_next[0][1][3]));
    back_next[0][0][2] = q_add(back_next[0][0][2], q_mul(weight_q[0][0][12], eps_next[0][1][4]));
    back_next[0][0][3] = q_add(back_next[0][0][3], q_mul(weight_q[0][0][13], eps_next[0][1][0]));
    back_next[0][0][3] = q_add(back_next[0][0][3], q_mul(weight_q[0][0][14], eps_next[0][1][1]));
    back_next[0][0][3] = q_add(back_next[0][0][3], q_mul(weight_q[0][0][15], eps_next[0][1][2]));
    back_next[0][0][3] = q_add(back_next[0][0][3], q_mul(weight_q[0][0][16], eps_next[0][1][3]));
    back_next[0][0][3] = q_add(back_next[0][0][3], q_mul(weight_q[0][0][17], eps_next[0][1][4]));
    back_next[0][0][3] = q_add(back_next[0][0][3], q_mul(weight_q[0][0][18], eps_next[0][1][5]));
    back_next[0][0][4] = q_add(back_next[0][0][4], q_mul(weight_q[0][0][19], eps_next[0][1][2]));
    back_next[0][0][4] = q_add(back_next[0][0][4], q_mul(weight_q[0][0][20], eps_next[0][1][3]));
    back_next[0][0][4] = q_add(back_next[0][0][4], q_mul(weight_q[0][0][21], eps_next[0][1][4]));
    back_next[0][0][4] = q_add(back_next[0][0][4], q_mul(weight_q[0][0][22], eps_next[0][1][5]));
    back_next[0][0][4] = q_add(back_next[0][0][4], q_mul(weight_q[0][0][23], eps_next[0][1][6]));
    back_next[0][0][4] = q_add(back_next[0][0][4], q_mul(weight_q[0][0][24], eps_next[0][1][7]));
    back_next[0][0][5] = q_add(back_next[0][0][5], q_mul(weight_q[0][0][25], eps_next[0][1][3]));
    back_next[0][0][5] = q_add(back_next[0][0][5], q_mul(weight_q[0][0][26], eps_next[0][1][4]));
    back_next[0][0][5] = q_add(back_next[0][0][5], q_mul(weight_q[0][0][27], eps_next[0][1][5]));
    back_next[0][0][5] = q_add(back_next[0][0][5], q_mul(weight_q[0][0][28], eps_next[0][1][6]));
    back_next[0][0][5] = q_add(back_next[0][0][5], q_mul(weight_q[0][0][29], eps_next[0][1][7]));
    back_next[0][0][6] = q_add(back_next[0][0][6], q_mul(weight_q[0][0][30], eps_next[0][1][4]));
    back_next[0][0][6] = q_add(back_next[0][0][6], q_mul(weight_q[0][0][31], eps_next[0][1][5]));
    back_next[0][0][6] = q_add(back_next[0][0][6], q_mul(weight_q[0][0][32], eps_next[0][1][6]));
    back_next[0][0][6] = q_add(back_next[0][0][6], q_mul(weight_q[0][0][33], eps_next[0][1][7]));
    back_next[0][0][7] = q_add(back_next[0][0][7], q_mul(weight_q[0][0][34], eps_next[0][1][4]));
    back_next[0][0][7] = q_add(back_next[0][0][7], q_mul(weight_q[0][0][35], eps_next[0][1][5]));
    back_next[0][0][7] = q_add(back_next[0][0][7], q_mul(weight_q[0][0][36], eps_next[0][1][6]));
    back_next[0][0][7] = q_add(back_next[0][0][7], q_mul(weight_q[0][0][37], eps_next[0][1][7]));

    x_next[0][0][0] = q_add(x_state_q[0][0][0], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][0]), back_next[0][0][0]), eps_next[0][0][0])));
    x_next[0][0][1] = q_add(x_state_q[0][0][1], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][1]), back_next[0][0][1]), eps_next[0][0][1])));
    x_next[0][0][2] = q_add(x_state_q[0][0][2], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][2]), back_next[0][0][2]), eps_next[0][0][2])));
    x_next[0][0][3] = q_add(x_state_q[0][0][3], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][3]), back_next[0][0][3]), eps_next[0][0][3])));
    x_next[0][0][4] = q_add(x_state_q[0][0][4], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][4]), back_next[0][0][4]), eps_next[0][0][4])));
    x_next[0][0][5] = q_add(x_state_q[0][0][5], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][5]), back_next[0][0][5]), eps_next[0][0][5])));
    x_next[0][0][6] = q_add(x_state_q[0][0][6], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][6]), back_next[0][0][6]), eps_next[0][0][6])));
    x_next[0][0][7] = q_add(x_state_q[0][0][7], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][7]), back_next[0][0][7]), eps_next[0][0][7])));
    x_next[0][1][0] = q_add(x_state_q[0][1][0], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][0]), back_next[0][1][0]), eps_next[0][1][0])));
    x_next[0][1][1] = q_add(x_state_q[0][1][1], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][1]), back_next[0][1][1]), eps_next[0][1][1])));
    x_next[0][1][2] = q_add(x_state_q[0][1][2], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][2]), back_next[0][1][2]), eps_next[0][1][2])));
    x_next[0][1][3] = q_add(x_state_q[0][1][3], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][3]), back_next[0][1][3]), eps_next[0][1][3])));
    x_next[0][1][4] = q_add(x_state_q[0][1][4], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][4]), back_next[0][1][4]), eps_next[0][1][4])));
    x_next[0][1][5] = q_add(x_state_q[0][1][5], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][5]), back_next[0][1][5]), eps_next[0][1][5])));
    x_next[0][1][6] = q_add(x_state_q[0][1][6], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][6]), back_next[0][1][6]), eps_next[0][1][6])));
    x_next[0][1][7] = q_add(x_state_q[0][1][7], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][7]), back_next[0][1][7]), eps_next[0][1][7])));
  end

  always_ff @(posedge clk) begin
    if (!rst_n || state_reset_i) begin
      tick_o <= 1'b0;
      x_state_q[0][0][0] <= Q_ZERO;
      eps_q[0][0][0] <= Q_ZERO;
      bias_q[0][0][0] <= Q_ZERO;
      x_state_q[0][0][1] <= Q_ZERO;
      eps_q[0][0][1] <= Q_ZERO;
      bias_q[0][0][1] <= Q_ZERO;
      x_state_q[0][0][2] <= Q_ZERO;
      eps_q[0][0][2] <= Q_ZERO;
      bias_q[0][0][2] <= Q_ZERO;
      x_state_q[0][0][3] <= Q_ZERO;
      eps_q[0][0][3] <= Q_ZERO;
      bias_q[0][0][3] <= Q_ZERO;
      x_state_q[0][0][4] <= Q_ZERO;
      eps_q[0][0][4] <= Q_ZERO;
      bias_q[0][0][4] <= Q_ZERO;
      x_state_q[0][0][5] <= Q_ZERO;
      eps_q[0][0][5] <= Q_ZERO;
      bias_q[0][0][5] <= Q_ZERO;
      x_state_q[0][0][6] <= Q_ZERO;
      eps_q[0][0][6] <= Q_ZERO;
      bias_q[0][0][6] <= Q_ZERO;
      x_state_q[0][0][7] <= Q_ZERO;
      eps_q[0][0][7] <= Q_ZERO;
      bias_q[0][0][7] <= Q_ZERO;
      x_state_q[0][1][0] <= Q_ZERO;
      eps_q[0][1][0] <= Q_ZERO;
      bias_q[0][1][0] <= Q_ZERO;
      x_state_q[0][1][1] <= Q_ZERO;
      eps_q[0][1][1] <= Q_ZERO;
      bias_q[0][1][1] <= Q_ZERO;
      x_state_q[0][1][2] <= Q_ZERO;
      eps_q[0][1][2] <= Q_ZERO;
      bias_q[0][1][2] <= Q_ZERO;
      x_state_q[0][1][3] <= Q_ZERO;
      eps_q[0][1][3] <= Q_ZERO;
      bias_q[0][1][3] <= Q_ZERO;
      x_state_q[0][1][4] <= Q_ZERO;
      eps_q[0][1][4] <= Q_ZERO;
      bias_q[0][1][4] <= Q_ZERO;
      x_state_q[0][1][5] <= Q_ZERO;
      eps_q[0][1][5] <= Q_ZERO;
      bias_q[0][1][5] <= Q_ZERO;
      x_state_q[0][1][6] <= Q_ZERO;
      eps_q[0][1][6] <= Q_ZERO;
      bias_q[0][1][6] <= Q_ZERO;
      x_state_q[0][1][7] <= Q_ZERO;
      eps_q[0][1][7] <= Q_ZERO;
      bias_q[0][1][7] <= Q_ZERO;
      weight_q[0][0][0] <= Q_ONE;
      weight_q[0][0][1] <= Q_ONE;
      weight_q[0][0][2] <= Q_ONE;
      weight_q[0][0][3] <= Q_ONE;
      weight_q[0][0][4] <= Q_ONE;
      weight_q[0][0][5] <= Q_ONE;
      weight_q[0][0][6] <= Q_ONE;
      weight_q[0][0][7] <= Q_ONE;
      weight_q[0][0][8] <= Q_ONE;
      weight_q[0][0][9] <= Q_ONE;
      weight_q[0][0][10] <= Q_ONE;
      weight_q[0][0][11] <= Q_ONE;
      weight_q[0][0][12] <= Q_ONE;
      weight_q[0][0][13] <= Q_ONE;
      weight_q[0][0][14] <= Q_ONE;
      weight_q[0][0][15] <= Q_ONE;
      weight_q[0][0][16] <= Q_ONE;
      weight_q[0][0][17] <= Q_ONE;
      weight_q[0][0][18] <= Q_ONE;
      weight_q[0][0][19] <= Q_ONE;
      weight_q[0][0][20] <= Q_ONE;
      weight_q[0][0][21] <= Q_ONE;
      weight_q[0][0][22] <= Q_ONE;
      weight_q[0][0][23] <= Q_ONE;
      weight_q[0][0][24] <= Q_ONE;
      weight_q[0][0][25] <= Q_ONE;
      weight_q[0][0][26] <= Q_ONE;
      weight_q[0][0][27] <= Q_ONE;
      weight_q[0][0][28] <= Q_ONE;
      weight_q[0][0][29] <= Q_ONE;
      weight_q[0][0][30] <= Q_ONE;
      weight_q[0][0][31] <= Q_ONE;
      weight_q[0][0][32] <= Q_ONE;
      weight_q[0][0][33] <= Q_ONE;
      weight_q[0][0][34] <= Q_ONE;
      weight_q[0][0][35] <= Q_ONE;
      weight_q[0][0][36] <= Q_ONE;
      weight_q[0][0][37] <= Q_ONE;
    end else begin
      tick_o <= tick_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd0 && load_index_i == 3'd0) x_state_q[0][0][0] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd0 && load_index_i == 3'd1) x_state_q[0][0][1] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd0 && load_index_i == 3'd2) x_state_q[0][0][2] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd0 && load_index_i == 3'd3) x_state_q[0][0][3] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd0 && load_index_i == 3'd4) x_state_q[0][0][4] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd0 && load_index_i == 3'd5) x_state_q[0][0][5] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd0 && load_index_i == 3'd6) x_state_q[0][0][6] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd0 && load_index_i == 3'd7) x_state_q[0][0][7] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd1 && load_index_i == 3'd0) x_state_q[0][1][0] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd1 && load_index_i == 3'd1) x_state_q[0][1][1] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd1 && load_index_i == 3'd2) x_state_q[0][1][2] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd1 && load_index_i == 3'd3) x_state_q[0][1][3] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd1 && load_index_i == 3'd4) x_state_q[0][1][4] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd1 && load_index_i == 3'd5) x_state_q[0][1][5] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd1 && load_index_i == 3'd6) x_state_q[0][1][6] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 1'd1 && load_index_i == 3'd7) x_state_q[0][1][7] <= load_value_q_i;
      if (tick_i) begin
        x_state_q[0][0][0] <= x_next[0][0][0];
        eps_q[0][0][0] <= eps_next[0][0][0];
        if (learn_enable_i) bias_q[0][0][0] <= q_add(bias_q[0][0][0], q_mul(alpha_q_i, eps_next[0][0][0]));
        x_state_q[0][0][1] <= x_next[0][0][1];
        eps_q[0][0][1] <= eps_next[0][0][1];
        if (learn_enable_i) bias_q[0][0][1] <= q_add(bias_q[0][0][1], q_mul(alpha_q_i, eps_next[0][0][1]));
        x_state_q[0][0][2] <= x_next[0][0][2];
        eps_q[0][0][2] <= eps_next[0][0][2];
        if (learn_enable_i) bias_q[0][0][2] <= q_add(bias_q[0][0][2], q_mul(alpha_q_i, eps_next[0][0][2]));
        x_state_q[0][0][3] <= x_next[0][0][3];
        eps_q[0][0][3] <= eps_next[0][0][3];
        if (learn_enable_i) bias_q[0][0][3] <= q_add(bias_q[0][0][3], q_mul(alpha_q_i, eps_next[0][0][3]));
        x_state_q[0][0][4] <= x_next[0][0][4];
        eps_q[0][0][4] <= eps_next[0][0][4];
        if (learn_enable_i) bias_q[0][0][4] <= q_add(bias_q[0][0][4], q_mul(alpha_q_i, eps_next[0][0][4]));
        x_state_q[0][0][5] <= x_next[0][0][5];
        eps_q[0][0][5] <= eps_next[0][0][5];
        if (learn_enable_i) bias_q[0][0][5] <= q_add(bias_q[0][0][5], q_mul(alpha_q_i, eps_next[0][0][5]));
        x_state_q[0][0][6] <= x_next[0][0][6];
        eps_q[0][0][6] <= eps_next[0][0][6];
        if (learn_enable_i) bias_q[0][0][6] <= q_add(bias_q[0][0][6], q_mul(alpha_q_i, eps_next[0][0][6]));
        x_state_q[0][0][7] <= x_next[0][0][7];
        eps_q[0][0][7] <= eps_next[0][0][7];
        if (learn_enable_i) bias_q[0][0][7] <= q_add(bias_q[0][0][7], q_mul(alpha_q_i, eps_next[0][0][7]));
        x_state_q[0][1][0] <= x_next[0][1][0];
        eps_q[0][1][0] <= eps_next[0][1][0];
        if (learn_enable_i) bias_q[0][1][0] <= q_add(bias_q[0][1][0], q_mul(alpha_q_i, eps_next[0][1][0]));
        x_state_q[0][1][1] <= x_next[0][1][1];
        eps_q[0][1][1] <= eps_next[0][1][1];
        if (learn_enable_i) bias_q[0][1][1] <= q_add(bias_q[0][1][1], q_mul(alpha_q_i, eps_next[0][1][1]));
        x_state_q[0][1][2] <= x_next[0][1][2];
        eps_q[0][1][2] <= eps_next[0][1][2];
        if (learn_enable_i) bias_q[0][1][2] <= q_add(bias_q[0][1][2], q_mul(alpha_q_i, eps_next[0][1][2]));
        x_state_q[0][1][3] <= x_next[0][1][3];
        eps_q[0][1][3] <= eps_next[0][1][3];
        if (learn_enable_i) bias_q[0][1][3] <= q_add(bias_q[0][1][3], q_mul(alpha_q_i, eps_next[0][1][3]));
        x_state_q[0][1][4] <= x_next[0][1][4];
        eps_q[0][1][4] <= eps_next[0][1][4];
        if (learn_enable_i) bias_q[0][1][4] <= q_add(bias_q[0][1][4], q_mul(alpha_q_i, eps_next[0][1][4]));
        x_state_q[0][1][5] <= x_next[0][1][5];
        eps_q[0][1][5] <= eps_next[0][1][5];
        if (learn_enable_i) bias_q[0][1][5] <= q_add(bias_q[0][1][5], q_mul(alpha_q_i, eps_next[0][1][5]));
        x_state_q[0][1][6] <= x_next[0][1][6];
        eps_q[0][1][6] <= eps_next[0][1][6];
        if (learn_enable_i) bias_q[0][1][6] <= q_add(bias_q[0][1][6], q_mul(alpha_q_i, eps_next[0][1][6]));
        x_state_q[0][1][7] <= x_next[0][1][7];
        eps_q[0][1][7] <= eps_next[0][1][7];
        if (learn_enable_i) bias_q[0][1][7] <= q_add(bias_q[0][1][7], q_mul(alpha_q_i, eps_next[0][1][7]));
        if (learn_enable_i) weight_q[0][0][0] <= q_add(weight_q[0][0][0], q_mul(q_mul(alpha_q_i, eps_next[0][1][0]), q_relu(x_state_q[0][0][0])));
        if (learn_enable_i) weight_q[0][0][1] <= q_add(weight_q[0][0][1], q_mul(q_mul(alpha_q_i, eps_next[0][1][1]), q_relu(x_state_q[0][0][0])));
        if (learn_enable_i) weight_q[0][0][2] <= q_add(weight_q[0][0][2], q_mul(q_mul(alpha_q_i, eps_next[0][1][2]), q_relu(x_state_q[0][0][0])));
        if (learn_enable_i) weight_q[0][0][3] <= q_add(weight_q[0][0][3], q_mul(q_mul(alpha_q_i, eps_next[0][1][3]), q_relu(x_state_q[0][0][0])));
        if (learn_enable_i) weight_q[0][0][4] <= q_add(weight_q[0][0][4], q_mul(q_mul(alpha_q_i, eps_next[0][1][0]), q_relu(x_state_q[0][0][1])));
        if (learn_enable_i) weight_q[0][0][5] <= q_add(weight_q[0][0][5], q_mul(q_mul(alpha_q_i, eps_next[0][1][1]), q_relu(x_state_q[0][0][1])));
        if (learn_enable_i) weight_q[0][0][6] <= q_add(weight_q[0][0][6], q_mul(q_mul(alpha_q_i, eps_next[0][1][2]), q_relu(x_state_q[0][0][1])));
        if (learn_enable_i) weight_q[0][0][7] <= q_add(weight_q[0][0][7], q_mul(q_mul(alpha_q_i, eps_next[0][1][3]), q_relu(x_state_q[0][0][1])));
        if (learn_enable_i) weight_q[0][0][8] <= q_add(weight_q[0][0][8], q_mul(q_mul(alpha_q_i, eps_next[0][1][0]), q_relu(x_state_q[0][0][2])));
        if (learn_enable_i) weight_q[0][0][9] <= q_add(weight_q[0][0][9], q_mul(q_mul(alpha_q_i, eps_next[0][1][1]), q_relu(x_state_q[0][0][2])));
        if (learn_enable_i) weight_q[0][0][10] <= q_add(weight_q[0][0][10], q_mul(q_mul(alpha_q_i, eps_next[0][1][2]), q_relu(x_state_q[0][0][2])));
        if (learn_enable_i) weight_q[0][0][11] <= q_add(weight_q[0][0][11], q_mul(q_mul(alpha_q_i, eps_next[0][1][3]), q_relu(x_state_q[0][0][2])));
        if (learn_enable_i) weight_q[0][0][12] <= q_add(weight_q[0][0][12], q_mul(q_mul(alpha_q_i, eps_next[0][1][4]), q_relu(x_state_q[0][0][2])));
        if (learn_enable_i) weight_q[0][0][13] <= q_add(weight_q[0][0][13], q_mul(q_mul(alpha_q_i, eps_next[0][1][0]), q_relu(x_state_q[0][0][3])));
        if (learn_enable_i) weight_q[0][0][14] <= q_add(weight_q[0][0][14], q_mul(q_mul(alpha_q_i, eps_next[0][1][1]), q_relu(x_state_q[0][0][3])));
        if (learn_enable_i) weight_q[0][0][15] <= q_add(weight_q[0][0][15], q_mul(q_mul(alpha_q_i, eps_next[0][1][2]), q_relu(x_state_q[0][0][3])));
        if (learn_enable_i) weight_q[0][0][16] <= q_add(weight_q[0][0][16], q_mul(q_mul(alpha_q_i, eps_next[0][1][3]), q_relu(x_state_q[0][0][3])));
        if (learn_enable_i) weight_q[0][0][17] <= q_add(weight_q[0][0][17], q_mul(q_mul(alpha_q_i, eps_next[0][1][4]), q_relu(x_state_q[0][0][3])));
        if (learn_enable_i) weight_q[0][0][18] <= q_add(weight_q[0][0][18], q_mul(q_mul(alpha_q_i, eps_next[0][1][5]), q_relu(x_state_q[0][0][3])));
        if (learn_enable_i) weight_q[0][0][19] <= q_add(weight_q[0][0][19], q_mul(q_mul(alpha_q_i, eps_next[0][1][2]), q_relu(x_state_q[0][0][4])));
        if (learn_enable_i) weight_q[0][0][20] <= q_add(weight_q[0][0][20], q_mul(q_mul(alpha_q_i, eps_next[0][1][3]), q_relu(x_state_q[0][0][4])));
        if (learn_enable_i) weight_q[0][0][21] <= q_add(weight_q[0][0][21], q_mul(q_mul(alpha_q_i, eps_next[0][1][4]), q_relu(x_state_q[0][0][4])));
        if (learn_enable_i) weight_q[0][0][22] <= q_add(weight_q[0][0][22], q_mul(q_mul(alpha_q_i, eps_next[0][1][5]), q_relu(x_state_q[0][0][4])));
        if (learn_enable_i) weight_q[0][0][23] <= q_add(weight_q[0][0][23], q_mul(q_mul(alpha_q_i, eps_next[0][1][6]), q_relu(x_state_q[0][0][4])));
        if (learn_enable_i) weight_q[0][0][24] <= q_add(weight_q[0][0][24], q_mul(q_mul(alpha_q_i, eps_next[0][1][7]), q_relu(x_state_q[0][0][4])));
        if (learn_enable_i) weight_q[0][0][25] <= q_add(weight_q[0][0][25], q_mul(q_mul(alpha_q_i, eps_next[0][1][3]), q_relu(x_state_q[0][0][5])));
        if (learn_enable_i) weight_q[0][0][26] <= q_add(weight_q[0][0][26], q_mul(q_mul(alpha_q_i, eps_next[0][1][4]), q_relu(x_state_q[0][0][5])));
        if (learn_enable_i) weight_q[0][0][27] <= q_add(weight_q[0][0][27], q_mul(q_mul(alpha_q_i, eps_next[0][1][5]), q_relu(x_state_q[0][0][5])));
        if (learn_enable_i) weight_q[0][0][28] <= q_add(weight_q[0][0][28], q_mul(q_mul(alpha_q_i, eps_next[0][1][6]), q_relu(x_state_q[0][0][5])));
        if (learn_enable_i) weight_q[0][0][29] <= q_add(weight_q[0][0][29], q_mul(q_mul(alpha_q_i, eps_next[0][1][7]), q_relu(x_state_q[0][0][5])));
        if (learn_enable_i) weight_q[0][0][30] <= q_add(weight_q[0][0][30], q_mul(q_mul(alpha_q_i, eps_next[0][1][4]), q_relu(x_state_q[0][0][6])));
        if (learn_enable_i) weight_q[0][0][31] <= q_add(weight_q[0][0][31], q_mul(q_mul(alpha_q_i, eps_next[0][1][5]), q_relu(x_state_q[0][0][6])));
        if (learn_enable_i) weight_q[0][0][32] <= q_add(weight_q[0][0][32], q_mul(q_mul(alpha_q_i, eps_next[0][1][6]), q_relu(x_state_q[0][0][6])));
        if (learn_enable_i) weight_q[0][0][33] <= q_add(weight_q[0][0][33], q_mul(q_mul(alpha_q_i, eps_next[0][1][7]), q_relu(x_state_q[0][0][6])));
        if (learn_enable_i) weight_q[0][0][34] <= q_add(weight_q[0][0][34], q_mul(q_mul(alpha_q_i, eps_next[0][1][4]), q_relu(x_state_q[0][0][7])));
        if (learn_enable_i) weight_q[0][0][35] <= q_add(weight_q[0][0][35], q_mul(q_mul(alpha_q_i, eps_next[0][1][5]), q_relu(x_state_q[0][0][7])));
        if (learn_enable_i) weight_q[0][0][36] <= q_add(weight_q[0][0][36], q_mul(q_mul(alpha_q_i, eps_next[0][1][6]), q_relu(x_state_q[0][0][7])));
        if (learn_enable_i) weight_q[0][0][37] <= q_add(weight_q[0][0][37], q_mul(q_mul(alpha_q_i, eps_next[0][1][7]), q_relu(x_state_q[0][0][7])));
      end
    end
  end

endmodule

`default_nettype wire
