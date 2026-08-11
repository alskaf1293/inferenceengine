`timescale 1ns/1ps
`default_nettype none

module local_neighbor_one_neuron_degree4_struct_q4_10 #(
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
    input  logic [1:0] load_layer_i,
    input  logic [1:0] load_index_i,
    input  logic signed [13:0] load_value_q_i,
    output logic tick_o,
    output logic signed [55:0] final_x_flat_q_o,
    output logic [31:0] active_edges_per_network_o,
    output logic [31:0] logical_neurons_total_o
);
  typedef logic signed [13:0] q_t;
  localparam int NETWORKS = 1;
  localparam int LAYERS = 3;
  localparam int MAX_WIDTH = 4;
  localparam int MAX_EDGES = 4;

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

  assign active_edges_per_network_o = 32'd8;
  assign logical_neurons_total_o = 32'd9;

  assign final_x_flat_q_o[0 +: 14] = x_state_q[0][2][0];
  assign final_x_flat_q_o[14 +: 14] = x_state_q[0][2][1];
  assign final_x_flat_q_o[28 +: 14] = x_state_q[0][2][2];
  assign final_x_flat_q_o[42 +: 14] = x_state_q[0][2][3];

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
    mu_next[0][1][0] = bias_q[0][1][0];
    back_next[0][1][0] = Q_ZERO;
    eps_next[0][1][0] = eps_q[0][1][0];
    x_next[0][1][0] = x_state_q[0][1][0];
    mu_next[0][1][1] = Q_ZERO;
    back_next[0][1][1] = Q_ZERO;
    eps_next[0][1][1] = Q_ZERO;
    x_next[0][1][1] = Q_ZERO;
    mu_next[0][1][2] = Q_ZERO;
    back_next[0][1][2] = Q_ZERO;
    eps_next[0][1][2] = Q_ZERO;
    x_next[0][1][2] = Q_ZERO;
    mu_next[0][1][3] = Q_ZERO;
    back_next[0][1][3] = Q_ZERO;
    eps_next[0][1][3] = Q_ZERO;
    x_next[0][1][3] = Q_ZERO;
    mu_next[0][2][0] = bias_q[0][2][0];
    back_next[0][2][0] = Q_ZERO;
    eps_next[0][2][0] = eps_q[0][2][0];
    x_next[0][2][0] = x_state_q[0][2][0];
    mu_next[0][2][1] = bias_q[0][2][1];
    back_next[0][2][1] = Q_ZERO;
    eps_next[0][2][1] = eps_q[0][2][1];
    x_next[0][2][1] = x_state_q[0][2][1];
    mu_next[0][2][2] = bias_q[0][2][2];
    back_next[0][2][2] = Q_ZERO;
    eps_next[0][2][2] = eps_q[0][2][2];
    x_next[0][2][2] = x_state_q[0][2][2];
    mu_next[0][2][3] = bias_q[0][2][3];
    back_next[0][2][3] = Q_ZERO;
    eps_next[0][2][3] = eps_q[0][2][3];
    x_next[0][2][3] = x_state_q[0][2][3];

    mu_next[0][1][0] = q_add(mu_next[0][1][0], q_mul(weight_q[0][0][0], q_relu(x_state_q[0][0][0])));
    mu_next[0][1][0] = q_add(mu_next[0][1][0], q_mul(weight_q[0][0][1], q_relu(x_state_q[0][0][1])));
    mu_next[0][1][0] = q_add(mu_next[0][1][0], q_mul(weight_q[0][0][2], q_relu(x_state_q[0][0][2])));
    mu_next[0][1][0] = q_add(mu_next[0][1][0], q_mul(weight_q[0][0][3], q_relu(x_state_q[0][0][3])));
    mu_next[0][2][0] = q_add(mu_next[0][2][0], q_mul(weight_q[0][1][0], q_relu(x_state_q[0][1][0])));
    mu_next[0][2][1] = q_add(mu_next[0][2][1], q_mul(weight_q[0][1][1], q_relu(x_state_q[0][1][0])));
    mu_next[0][2][2] = q_add(mu_next[0][2][2], q_mul(weight_q[0][1][2], q_relu(x_state_q[0][1][0])));
    mu_next[0][2][3] = q_add(mu_next[0][2][3], q_mul(weight_q[0][1][3], q_relu(x_state_q[0][1][0])));

    eps_next[0][0][0] = q_sub(x_state_q[0][0][0], mu_next[0][0][0]);
    eps_next[0][0][1] = q_sub(x_state_q[0][0][1], mu_next[0][0][1]);
    eps_next[0][0][2] = q_sub(x_state_q[0][0][2], mu_next[0][0][2]);
    eps_next[0][0][3] = q_sub(x_state_q[0][0][3], mu_next[0][0][3]);
    eps_next[0][1][0] = q_sub(x_state_q[0][1][0], mu_next[0][1][0]);
    eps_next[0][2][0] = q_sub(x_state_q[0][2][0], mu_next[0][2][0]);
    eps_next[0][2][1] = q_sub(x_state_q[0][2][1], mu_next[0][2][1]);
    eps_next[0][2][2] = q_sub(x_state_q[0][2][2], mu_next[0][2][2]);
    eps_next[0][2][3] = q_sub(x_state_q[0][2][3], mu_next[0][2][3]);

    back_next[0][0][0] = q_add(back_next[0][0][0], q_mul(weight_q[0][0][0], eps_next[0][1][0]));
    back_next[0][0][1] = q_add(back_next[0][0][1], q_mul(weight_q[0][0][1], eps_next[0][1][0]));
    back_next[0][0][2] = q_add(back_next[0][0][2], q_mul(weight_q[0][0][2], eps_next[0][1][0]));
    back_next[0][0][3] = q_add(back_next[0][0][3], q_mul(weight_q[0][0][3], eps_next[0][1][0]));
    back_next[0][1][0] = q_add(back_next[0][1][0], q_mul(weight_q[0][1][0], eps_next[0][2][0]));
    back_next[0][1][0] = q_add(back_next[0][1][0], q_mul(weight_q[0][1][1], eps_next[0][2][1]));
    back_next[0][1][0] = q_add(back_next[0][1][0], q_mul(weight_q[0][1][2], eps_next[0][2][2]));
    back_next[0][1][0] = q_add(back_next[0][1][0], q_mul(weight_q[0][1][3], eps_next[0][2][3]));

    x_next[0][0][0] = q_add(x_state_q[0][0][0], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][0]), back_next[0][0][0]), eps_next[0][0][0])));
    x_next[0][0][1] = q_add(x_state_q[0][0][1], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][1]), back_next[0][0][1]), eps_next[0][0][1])));
    x_next[0][0][2] = q_add(x_state_q[0][0][2], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][2]), back_next[0][0][2]), eps_next[0][0][2])));
    x_next[0][0][3] = q_add(x_state_q[0][0][3], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][0][3]), back_next[0][0][3]), eps_next[0][0][3])));
    x_next[0][1][0] = q_add(x_state_q[0][1][0], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][1][0]), back_next[0][1][0]), eps_next[0][1][0])));
    x_next[0][2][0] = q_add(x_state_q[0][2][0], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][2][0]), back_next[0][2][0]), eps_next[0][2][0])));
    x_next[0][2][1] = q_add(x_state_q[0][2][1], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][2][1]), back_next[0][2][1]), eps_next[0][2][1])));
    x_next[0][2][2] = q_add(x_state_q[0][2][2], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][2][2]), back_next[0][2][2]), eps_next[0][2][2])));
    x_next[0][2][3] = q_add(x_state_q[0][2][3], q_mul(gamma_q_i, q_sub(q_mul(q_relu_prime(x_state_q[0][2][3]), back_next[0][2][3]), eps_next[0][2][3])));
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
      x_state_q[0][2][0] <= Q_ZERO;
      eps_q[0][2][0] <= Q_ZERO;
      bias_q[0][2][0] <= Q_ZERO;
      x_state_q[0][2][1] <= Q_ZERO;
      eps_q[0][2][1] <= Q_ZERO;
      bias_q[0][2][1] <= Q_ZERO;
      x_state_q[0][2][2] <= Q_ZERO;
      eps_q[0][2][2] <= Q_ZERO;
      bias_q[0][2][2] <= Q_ZERO;
      x_state_q[0][2][3] <= Q_ZERO;
      eps_q[0][2][3] <= Q_ZERO;
      bias_q[0][2][3] <= Q_ZERO;
      weight_q[0][0][0] <= Q_ONE;
      weight_q[0][0][1] <= Q_ONE;
      weight_q[0][0][2] <= Q_ONE;
      weight_q[0][0][3] <= Q_ONE;
      weight_q[0][1][0] <= Q_ONE;
      weight_q[0][1][1] <= Q_ONE;
      weight_q[0][1][2] <= Q_ONE;
      weight_q[0][1][3] <= Q_ONE;
    end else begin
      tick_o <= tick_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd0 && load_index_i == 2'd0) x_state_q[0][0][0] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd0 && load_index_i == 2'd1) x_state_q[0][0][1] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd0 && load_index_i == 2'd2) x_state_q[0][0][2] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd0 && load_index_i == 2'd3) x_state_q[0][0][3] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd1 && load_index_i == 2'd0) x_state_q[0][1][0] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd2 && load_index_i == 2'd0) x_state_q[0][2][0] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd2 && load_index_i == 2'd1) x_state_q[0][2][1] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd2 && load_index_i == 2'd2) x_state_q[0][2][2] <= load_value_q_i;
      if (load_x_i && load_network_i == 1'd0 && load_layer_i == 2'd2 && load_index_i == 2'd3) x_state_q[0][2][3] <= load_value_q_i;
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
        x_state_q[0][1][0] <= x_next[0][1][0];
        eps_q[0][1][0] <= eps_next[0][1][0];
        if (learn_enable_i) bias_q[0][1][0] <= q_add(bias_q[0][1][0], q_mul(alpha_q_i, eps_next[0][1][0]));
        x_state_q[0][2][0] <= x_next[0][2][0];
        eps_q[0][2][0] <= eps_next[0][2][0];
        if (learn_enable_i) bias_q[0][2][0] <= q_add(bias_q[0][2][0], q_mul(alpha_q_i, eps_next[0][2][0]));
        x_state_q[0][2][1] <= x_next[0][2][1];
        eps_q[0][2][1] <= eps_next[0][2][1];
        if (learn_enable_i) bias_q[0][2][1] <= q_add(bias_q[0][2][1], q_mul(alpha_q_i, eps_next[0][2][1]));
        x_state_q[0][2][2] <= x_next[0][2][2];
        eps_q[0][2][2] <= eps_next[0][2][2];
        if (learn_enable_i) bias_q[0][2][2] <= q_add(bias_q[0][2][2], q_mul(alpha_q_i, eps_next[0][2][2]));
        x_state_q[0][2][3] <= x_next[0][2][3];
        eps_q[0][2][3] <= eps_next[0][2][3];
        if (learn_enable_i) bias_q[0][2][3] <= q_add(bias_q[0][2][3], q_mul(alpha_q_i, eps_next[0][2][3]));
        if (learn_enable_i) weight_q[0][0][0] <= q_add(weight_q[0][0][0], q_mul(q_mul(alpha_q_i, eps_next[0][1][0]), q_relu(x_state_q[0][0][0])));
        if (learn_enable_i) weight_q[0][0][1] <= q_add(weight_q[0][0][1], q_mul(q_mul(alpha_q_i, eps_next[0][1][0]), q_relu(x_state_q[0][0][1])));
        if (learn_enable_i) weight_q[0][0][2] <= q_add(weight_q[0][0][2], q_mul(q_mul(alpha_q_i, eps_next[0][1][0]), q_relu(x_state_q[0][0][2])));
        if (learn_enable_i) weight_q[0][0][3] <= q_add(weight_q[0][0][3], q_mul(q_mul(alpha_q_i, eps_next[0][1][0]), q_relu(x_state_q[0][0][3])));
        if (learn_enable_i) weight_q[0][1][0] <= q_add(weight_q[0][1][0], q_mul(q_mul(alpha_q_i, eps_next[0][2][0]), q_relu(x_state_q[0][1][0])));
        if (learn_enable_i) weight_q[0][1][1] <= q_add(weight_q[0][1][1], q_mul(q_mul(alpha_q_i, eps_next[0][2][1]), q_relu(x_state_q[0][1][0])));
        if (learn_enable_i) weight_q[0][1][2] <= q_add(weight_q[0][1][2], q_mul(q_mul(alpha_q_i, eps_next[0][2][2]), q_relu(x_state_q[0][1][0])));
        if (learn_enable_i) weight_q[0][1][3] <= q_add(weight_q[0][1][3], q_mul(q_mul(alpha_q_i, eps_next[0][2][3]), q_relu(x_state_q[0][1][0])));
      end
    end
  end

endmodule

`default_nettype wire
