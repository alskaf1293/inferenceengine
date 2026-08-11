`timescale 1ns/1ps
`default_nettype none

module local_neighbor_8x8x8x8_degree4_n1_seq_q4_10 #(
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
    input  logic [2:0] load_index_i,
    input  logic signed [13:0] load_value_q_i,
    output logic tick_o,
    output logic signed [111:0] final_x_flat_q_o,
    output logic [31:0] active_edges_per_network_o,
    output logic [31:0] logical_neurons_total_o
);
  typedef logic signed [13:0] q_t;
  localparam int NETWORKS = 1;
  localparam int LAYERS = 4;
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

  function automatic int layer_width(input int l);
    begin
      unique case (l)
        0: layer_width = 8;
        1: layer_width = 8;
        2: layer_width = 8;
        3: layer_width = 8;
        default: layer_width = 0;
      endcase
    end
  endfunction

  function automatic int edge_count(input int lp);
    begin
      unique case (lp)
        0: edge_count = 38;
        1: edge_count = 38;
        2: edge_count = 38;
        default: edge_count = 0;
      endcase
    end
  endfunction

  function automatic int edge_lower(input int lp, input int e);
    begin
      edge_lower = 0;
      unique case (lp)
        0: begin
          unique case (e)
            0: edge_lower = 0;
            1: edge_lower = 0;
            2: edge_lower = 0;
            3: edge_lower = 0;
            4: edge_lower = 1;
            5: edge_lower = 1;
            6: edge_lower = 1;
            7: edge_lower = 1;
            8: edge_lower = 2;
            9: edge_lower = 2;
            10: edge_lower = 2;
            11: edge_lower = 2;
            12: edge_lower = 2;
            13: edge_lower = 3;
            14: edge_lower = 3;
            15: edge_lower = 3;
            16: edge_lower = 3;
            17: edge_lower = 3;
            18: edge_lower = 3;
            19: edge_lower = 4;
            20: edge_lower = 4;
            21: edge_lower = 4;
            22: edge_lower = 4;
            23: edge_lower = 4;
            24: edge_lower = 4;
            25: edge_lower = 5;
            26: edge_lower = 5;
            27: edge_lower = 5;
            28: edge_lower = 5;
            29: edge_lower = 5;
            30: edge_lower = 6;
            31: edge_lower = 6;
            32: edge_lower = 6;
            33: edge_lower = 6;
            34: edge_lower = 7;
            35: edge_lower = 7;
            36: edge_lower = 7;
            37: edge_lower = 7;
            default: edge_lower = 0;
          endcase
        end
        1: begin
          unique case (e)
            0: edge_lower = 0;
            1: edge_lower = 0;
            2: edge_lower = 0;
            3: edge_lower = 0;
            4: edge_lower = 1;
            5: edge_lower = 1;
            6: edge_lower = 1;
            7: edge_lower = 1;
            8: edge_lower = 2;
            9: edge_lower = 2;
            10: edge_lower = 2;
            11: edge_lower = 2;
            12: edge_lower = 2;
            13: edge_lower = 3;
            14: edge_lower = 3;
            15: edge_lower = 3;
            16: edge_lower = 3;
            17: edge_lower = 3;
            18: edge_lower = 3;
            19: edge_lower = 4;
            20: edge_lower = 4;
            21: edge_lower = 4;
            22: edge_lower = 4;
            23: edge_lower = 4;
            24: edge_lower = 4;
            25: edge_lower = 5;
            26: edge_lower = 5;
            27: edge_lower = 5;
            28: edge_lower = 5;
            29: edge_lower = 5;
            30: edge_lower = 6;
            31: edge_lower = 6;
            32: edge_lower = 6;
            33: edge_lower = 6;
            34: edge_lower = 7;
            35: edge_lower = 7;
            36: edge_lower = 7;
            37: edge_lower = 7;
            default: edge_lower = 0;
          endcase
        end
        2: begin
          unique case (e)
            0: edge_lower = 0;
            1: edge_lower = 0;
            2: edge_lower = 0;
            3: edge_lower = 0;
            4: edge_lower = 1;
            5: edge_lower = 1;
            6: edge_lower = 1;
            7: edge_lower = 1;
            8: edge_lower = 2;
            9: edge_lower = 2;
            10: edge_lower = 2;
            11: edge_lower = 2;
            12: edge_lower = 2;
            13: edge_lower = 3;
            14: edge_lower = 3;
            15: edge_lower = 3;
            16: edge_lower = 3;
            17: edge_lower = 3;
            18: edge_lower = 3;
            19: edge_lower = 4;
            20: edge_lower = 4;
            21: edge_lower = 4;
            22: edge_lower = 4;
            23: edge_lower = 4;
            24: edge_lower = 4;
            25: edge_lower = 5;
            26: edge_lower = 5;
            27: edge_lower = 5;
            28: edge_lower = 5;
            29: edge_lower = 5;
            30: edge_lower = 6;
            31: edge_lower = 6;
            32: edge_lower = 6;
            33: edge_lower = 6;
            34: edge_lower = 7;
            35: edge_lower = 7;
            36: edge_lower = 7;
            37: edge_lower = 7;
            default: edge_lower = 0;
          endcase
        end
        default: edge_lower = 0;
      endcase
    end
  endfunction

  function automatic int edge_upper(input int lp, input int e);
    begin
      edge_upper = 0;
      unique case (lp)
        0: begin
          unique case (e)
            0: edge_upper = 0;
            1: edge_upper = 1;
            2: edge_upper = 2;
            3: edge_upper = 3;
            4: edge_upper = 0;
            5: edge_upper = 1;
            6: edge_upper = 2;
            7: edge_upper = 3;
            8: edge_upper = 0;
            9: edge_upper = 1;
            10: edge_upper = 2;
            11: edge_upper = 3;
            12: edge_upper = 4;
            13: edge_upper = 0;
            14: edge_upper = 1;
            15: edge_upper = 2;
            16: edge_upper = 3;
            17: edge_upper = 4;
            18: edge_upper = 5;
            19: edge_upper = 2;
            20: edge_upper = 3;
            21: edge_upper = 4;
            22: edge_upper = 5;
            23: edge_upper = 6;
            24: edge_upper = 7;
            25: edge_upper = 3;
            26: edge_upper = 4;
            27: edge_upper = 5;
            28: edge_upper = 6;
            29: edge_upper = 7;
            30: edge_upper = 4;
            31: edge_upper = 5;
            32: edge_upper = 6;
            33: edge_upper = 7;
            34: edge_upper = 4;
            35: edge_upper = 5;
            36: edge_upper = 6;
            37: edge_upper = 7;
            default: edge_upper = 0;
          endcase
        end
        1: begin
          unique case (e)
            0: edge_upper = 0;
            1: edge_upper = 1;
            2: edge_upper = 2;
            3: edge_upper = 3;
            4: edge_upper = 0;
            5: edge_upper = 1;
            6: edge_upper = 2;
            7: edge_upper = 3;
            8: edge_upper = 0;
            9: edge_upper = 1;
            10: edge_upper = 2;
            11: edge_upper = 3;
            12: edge_upper = 4;
            13: edge_upper = 0;
            14: edge_upper = 1;
            15: edge_upper = 2;
            16: edge_upper = 3;
            17: edge_upper = 4;
            18: edge_upper = 5;
            19: edge_upper = 2;
            20: edge_upper = 3;
            21: edge_upper = 4;
            22: edge_upper = 5;
            23: edge_upper = 6;
            24: edge_upper = 7;
            25: edge_upper = 3;
            26: edge_upper = 4;
            27: edge_upper = 5;
            28: edge_upper = 6;
            29: edge_upper = 7;
            30: edge_upper = 4;
            31: edge_upper = 5;
            32: edge_upper = 6;
            33: edge_upper = 7;
            34: edge_upper = 4;
            35: edge_upper = 5;
            36: edge_upper = 6;
            37: edge_upper = 7;
            default: edge_upper = 0;
          endcase
        end
        2: begin
          unique case (e)
            0: edge_upper = 0;
            1: edge_upper = 1;
            2: edge_upper = 2;
            3: edge_upper = 3;
            4: edge_upper = 0;
            5: edge_upper = 1;
            6: edge_upper = 2;
            7: edge_upper = 3;
            8: edge_upper = 0;
            9: edge_upper = 1;
            10: edge_upper = 2;
            11: edge_upper = 3;
            12: edge_upper = 4;
            13: edge_upper = 0;
            14: edge_upper = 1;
            15: edge_upper = 2;
            16: edge_upper = 3;
            17: edge_upper = 4;
            18: edge_upper = 5;
            19: edge_upper = 2;
            20: edge_upper = 3;
            21: edge_upper = 4;
            22: edge_upper = 5;
            23: edge_upper = 6;
            24: edge_upper = 7;
            25: edge_upper = 3;
            26: edge_upper = 4;
            27: edge_upper = 5;
            28: edge_upper = 6;
            29: edge_upper = 7;
            30: edge_upper = 4;
            31: edge_upper = 5;
            32: edge_upper = 6;
            33: edge_upper = 7;
            34: edge_upper = 4;
            35: edge_upper = 5;
            36: edge_upper = 6;
            37: edge_upper = 7;
            default: edge_upper = 0;
          endcase
        end
        default: edge_upper = 0;
      endcase
    end
  endfunction

  typedef enum logic [3:0] {
    S_IDLE,
    S_INIT,
    S_PRED,
    S_EPS,
    S_BACK,
    S_STATE_DERIV,
    S_STATE_APPLY,
    S_BIAS,
    S_WUP_ALPHA,
    S_WUP_APPLY,
    S_DONE
  } st_e;

  st_e st;
  logic [0:0] net_idx;
  logic [1:0] layer_idx;
  logic [2:0] idx;
  logic [1:0] pair_idx;
  logic [5:0] edge_idx;
  int lower_idx;
  int upper_idx;
  int upper_layer_idx;
  q_t state_drive_q;
  q_t learn_delta_q;

  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];
  q_t x_tick_q  [NETWORKS][LAYERS][MAX_WIDTH];
  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];
  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];
  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];
  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];
  q_t back_q    [NETWORKS][LAYERS][MAX_WIDTH];

  q_t mul_a;
  q_t mul_b;
  q_t mul_y;

  assign active_edges_per_network_o = 32'd114;
  assign logical_neurons_total_o = 32'd32;

  assign final_x_flat_q_o[0 +: 14] = x_state_q[0][3][0];
  assign final_x_flat_q_o[14 +: 14] = x_state_q[0][3][1];
  assign final_x_flat_q_o[28 +: 14] = x_state_q[0][3][2];
  assign final_x_flat_q_o[42 +: 14] = x_state_q[0][3][3];
  assign final_x_flat_q_o[56 +: 14] = x_state_q[0][3][4];
  assign final_x_flat_q_o[70 +: 14] = x_state_q[0][3][5];
  assign final_x_flat_q_o[84 +: 14] = x_state_q[0][3][6];
  assign final_x_flat_q_o[98 +: 14] = x_state_q[0][3][7];

  always_comb begin
    lower_idx = edge_lower(pair_idx, edge_idx);
    upper_idx = edge_upper(pair_idx, edge_idx);
    upper_layer_idx = pair_idx + 1;
    mul_a = Q_ZERO;
    mul_b = Q_ZERO;
    unique case (st)
      S_PRED: begin
        mul_a = weight_q[net_idx][pair_idx][edge_idx];
        mul_b = q_relu(x_tick_q[net_idx][pair_idx][lower_idx]);
      end
      S_BACK: begin
        mul_a = weight_q[net_idx][pair_idx][edge_idx];
        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];
      end
      S_STATE_DERIV: begin
        mul_a = q_relu_prime(x_tick_q[net_idx][layer_idx][idx]);
        mul_b = back_q[net_idx][layer_idx][idx];
      end
      S_STATE_APPLY: begin
        mul_a = gamma_q_i;
        mul_b = state_drive_q;
      end
      S_BIAS: begin
        mul_a = alpha_q_i;
        mul_b = eps_q[net_idx][layer_idx][idx];
      end
      S_WUP_ALPHA: begin
        mul_a = alpha_q_i;
        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];
      end
      S_WUP_APPLY: begin
        mul_a = learn_delta_q;
        mul_b = q_relu(x_tick_q[net_idx][pair_idx][lower_idx]);
      end
      default: begin
        mul_a = Q_ZERO;
        mul_b = Q_ZERO;
      end
    endcase
  end
  assign mul_y = q_mul(mul_a, mul_b);

  task automatic advance_neuron(input st_e next_state);
    begin
      if (idx + 1'b1 < layer_width(layer_idx)) begin
        idx <= idx + 1'b1;
      end else begin
        idx <= '0;
        if (layer_idx + 1'b1 < LAYERS) begin
          layer_idx <= layer_idx + 1'b1;
        end else begin
          layer_idx <= '0;
          if (net_idx + 1'b1 < NETWORKS) begin
            net_idx <= net_idx + 1'b1;
          end else begin
            net_idx <= '0;
            st <= next_state;
          end
        end
      end
    end
  endtask

  task automatic advance_edge(input st_e next_state);
    begin
      if (edge_idx + 1'b1 < edge_count(pair_idx)) begin
        edge_idx <= edge_idx + 1'b1;
      end else begin
        edge_idx <= '0;
        if (pair_idx + 1'b1 < LAYERS - 1) begin
          pair_idx <= pair_idx + 1'b1;
        end else begin
          pair_idx <= '0;
          if (net_idx + 1'b1 < NETWORKS) begin
            net_idx <= net_idx + 1'b1;
          end else begin
            net_idx <= '0;
            st <= next_state;
          end
        end
      end
    end
  endtask

  always_ff @(posedge clk) begin
    if (!rst_n || state_reset_i) begin
      st <= S_IDLE;
      tick_o <= 1'b0;
      net_idx <= '0;
      layer_idx <= '0;
      idx <= '0;
      pair_idx <= '0;
      edge_idx <= '0;
      state_drive_q <= Q_ZERO;
      learn_delta_q <= Q_ZERO;
      x_state_q[0][0][0] <= Q_ZERO;
      x_tick_q[0][0][0] <= Q_ZERO;
      eps_q[0][0][0] <= Q_ZERO;
      bias_q[0][0][0] <= Q_ZERO;
      mu_q[0][0][0] <= Q_ZERO;
      back_q[0][0][0] <= Q_ZERO;
      x_state_q[0][0][1] <= Q_ZERO;
      x_tick_q[0][0][1] <= Q_ZERO;
      eps_q[0][0][1] <= Q_ZERO;
      bias_q[0][0][1] <= Q_ZERO;
      mu_q[0][0][1] <= Q_ZERO;
      back_q[0][0][1] <= Q_ZERO;
      x_state_q[0][0][2] <= Q_ZERO;
      x_tick_q[0][0][2] <= Q_ZERO;
      eps_q[0][0][2] <= Q_ZERO;
      bias_q[0][0][2] <= Q_ZERO;
      mu_q[0][0][2] <= Q_ZERO;
      back_q[0][0][2] <= Q_ZERO;
      x_state_q[0][0][3] <= Q_ZERO;
      x_tick_q[0][0][3] <= Q_ZERO;
      eps_q[0][0][3] <= Q_ZERO;
      bias_q[0][0][3] <= Q_ZERO;
      mu_q[0][0][3] <= Q_ZERO;
      back_q[0][0][3] <= Q_ZERO;
      x_state_q[0][0][4] <= Q_ZERO;
      x_tick_q[0][0][4] <= Q_ZERO;
      eps_q[0][0][4] <= Q_ZERO;
      bias_q[0][0][4] <= Q_ZERO;
      mu_q[0][0][4] <= Q_ZERO;
      back_q[0][0][4] <= Q_ZERO;
      x_state_q[0][0][5] <= Q_ZERO;
      x_tick_q[0][0][5] <= Q_ZERO;
      eps_q[0][0][5] <= Q_ZERO;
      bias_q[0][0][5] <= Q_ZERO;
      mu_q[0][0][5] <= Q_ZERO;
      back_q[0][0][5] <= Q_ZERO;
      x_state_q[0][0][6] <= Q_ZERO;
      x_tick_q[0][0][6] <= Q_ZERO;
      eps_q[0][0][6] <= Q_ZERO;
      bias_q[0][0][6] <= Q_ZERO;
      mu_q[0][0][6] <= Q_ZERO;
      back_q[0][0][6] <= Q_ZERO;
      x_state_q[0][0][7] <= Q_ZERO;
      x_tick_q[0][0][7] <= Q_ZERO;
      eps_q[0][0][7] <= Q_ZERO;
      bias_q[0][0][7] <= Q_ZERO;
      mu_q[0][0][7] <= Q_ZERO;
      back_q[0][0][7] <= Q_ZERO;
      x_state_q[0][1][0] <= Q_ZERO;
      x_tick_q[0][1][0] <= Q_ZERO;
      eps_q[0][1][0] <= Q_ZERO;
      bias_q[0][1][0] <= Q_ZERO;
      mu_q[0][1][0] <= Q_ZERO;
      back_q[0][1][0] <= Q_ZERO;
      x_state_q[0][1][1] <= Q_ZERO;
      x_tick_q[0][1][1] <= Q_ZERO;
      eps_q[0][1][1] <= Q_ZERO;
      bias_q[0][1][1] <= Q_ZERO;
      mu_q[0][1][1] <= Q_ZERO;
      back_q[0][1][1] <= Q_ZERO;
      x_state_q[0][1][2] <= Q_ZERO;
      x_tick_q[0][1][2] <= Q_ZERO;
      eps_q[0][1][2] <= Q_ZERO;
      bias_q[0][1][2] <= Q_ZERO;
      mu_q[0][1][2] <= Q_ZERO;
      back_q[0][1][2] <= Q_ZERO;
      x_state_q[0][1][3] <= Q_ZERO;
      x_tick_q[0][1][3] <= Q_ZERO;
      eps_q[0][1][3] <= Q_ZERO;
      bias_q[0][1][3] <= Q_ZERO;
      mu_q[0][1][3] <= Q_ZERO;
      back_q[0][1][3] <= Q_ZERO;
      x_state_q[0][1][4] <= Q_ZERO;
      x_tick_q[0][1][4] <= Q_ZERO;
      eps_q[0][1][4] <= Q_ZERO;
      bias_q[0][1][4] <= Q_ZERO;
      mu_q[0][1][4] <= Q_ZERO;
      back_q[0][1][4] <= Q_ZERO;
      x_state_q[0][1][5] <= Q_ZERO;
      x_tick_q[0][1][5] <= Q_ZERO;
      eps_q[0][1][5] <= Q_ZERO;
      bias_q[0][1][5] <= Q_ZERO;
      mu_q[0][1][5] <= Q_ZERO;
      back_q[0][1][5] <= Q_ZERO;
      x_state_q[0][1][6] <= Q_ZERO;
      x_tick_q[0][1][6] <= Q_ZERO;
      eps_q[0][1][6] <= Q_ZERO;
      bias_q[0][1][6] <= Q_ZERO;
      mu_q[0][1][6] <= Q_ZERO;
      back_q[0][1][6] <= Q_ZERO;
      x_state_q[0][1][7] <= Q_ZERO;
      x_tick_q[0][1][7] <= Q_ZERO;
      eps_q[0][1][7] <= Q_ZERO;
      bias_q[0][1][7] <= Q_ZERO;
      mu_q[0][1][7] <= Q_ZERO;
      back_q[0][1][7] <= Q_ZERO;
      x_state_q[0][2][0] <= Q_ZERO;
      x_tick_q[0][2][0] <= Q_ZERO;
      eps_q[0][2][0] <= Q_ZERO;
      bias_q[0][2][0] <= Q_ZERO;
      mu_q[0][2][0] <= Q_ZERO;
      back_q[0][2][0] <= Q_ZERO;
      x_state_q[0][2][1] <= Q_ZERO;
      x_tick_q[0][2][1] <= Q_ZERO;
      eps_q[0][2][1] <= Q_ZERO;
      bias_q[0][2][1] <= Q_ZERO;
      mu_q[0][2][1] <= Q_ZERO;
      back_q[0][2][1] <= Q_ZERO;
      x_state_q[0][2][2] <= Q_ZERO;
      x_tick_q[0][2][2] <= Q_ZERO;
      eps_q[0][2][2] <= Q_ZERO;
      bias_q[0][2][2] <= Q_ZERO;
      mu_q[0][2][2] <= Q_ZERO;
      back_q[0][2][2] <= Q_ZERO;
      x_state_q[0][2][3] <= Q_ZERO;
      x_tick_q[0][2][3] <= Q_ZERO;
      eps_q[0][2][3] <= Q_ZERO;
      bias_q[0][2][3] <= Q_ZERO;
      mu_q[0][2][3] <= Q_ZERO;
      back_q[0][2][3] <= Q_ZERO;
      x_state_q[0][2][4] <= Q_ZERO;
      x_tick_q[0][2][4] <= Q_ZERO;
      eps_q[0][2][4] <= Q_ZERO;
      bias_q[0][2][4] <= Q_ZERO;
      mu_q[0][2][4] <= Q_ZERO;
      back_q[0][2][4] <= Q_ZERO;
      x_state_q[0][2][5] <= Q_ZERO;
      x_tick_q[0][2][5] <= Q_ZERO;
      eps_q[0][2][5] <= Q_ZERO;
      bias_q[0][2][5] <= Q_ZERO;
      mu_q[0][2][5] <= Q_ZERO;
      back_q[0][2][5] <= Q_ZERO;
      x_state_q[0][2][6] <= Q_ZERO;
      x_tick_q[0][2][6] <= Q_ZERO;
      eps_q[0][2][6] <= Q_ZERO;
      bias_q[0][2][6] <= Q_ZERO;
      mu_q[0][2][6] <= Q_ZERO;
      back_q[0][2][6] <= Q_ZERO;
      x_state_q[0][2][7] <= Q_ZERO;
      x_tick_q[0][2][7] <= Q_ZERO;
      eps_q[0][2][7] <= Q_ZERO;
      bias_q[0][2][7] <= Q_ZERO;
      mu_q[0][2][7] <= Q_ZERO;
      back_q[0][2][7] <= Q_ZERO;
      x_state_q[0][3][0] <= Q_ZERO;
      x_tick_q[0][3][0] <= Q_ZERO;
      eps_q[0][3][0] <= Q_ZERO;
      bias_q[0][3][0] <= Q_ZERO;
      mu_q[0][3][0] <= Q_ZERO;
      back_q[0][3][0] <= Q_ZERO;
      x_state_q[0][3][1] <= Q_ZERO;
      x_tick_q[0][3][1] <= Q_ZERO;
      eps_q[0][3][1] <= Q_ZERO;
      bias_q[0][3][1] <= Q_ZERO;
      mu_q[0][3][1] <= Q_ZERO;
      back_q[0][3][1] <= Q_ZERO;
      x_state_q[0][3][2] <= Q_ZERO;
      x_tick_q[0][3][2] <= Q_ZERO;
      eps_q[0][3][2] <= Q_ZERO;
      bias_q[0][3][2] <= Q_ZERO;
      mu_q[0][3][2] <= Q_ZERO;
      back_q[0][3][2] <= Q_ZERO;
      x_state_q[0][3][3] <= Q_ZERO;
      x_tick_q[0][3][3] <= Q_ZERO;
      eps_q[0][3][3] <= Q_ZERO;
      bias_q[0][3][3] <= Q_ZERO;
      mu_q[0][3][3] <= Q_ZERO;
      back_q[0][3][3] <= Q_ZERO;
      x_state_q[0][3][4] <= Q_ZERO;
      x_tick_q[0][3][4] <= Q_ZERO;
      eps_q[0][3][4] <= Q_ZERO;
      bias_q[0][3][4] <= Q_ZERO;
      mu_q[0][3][4] <= Q_ZERO;
      back_q[0][3][4] <= Q_ZERO;
      x_state_q[0][3][5] <= Q_ZERO;
      x_tick_q[0][3][5] <= Q_ZERO;
      eps_q[0][3][5] <= Q_ZERO;
      bias_q[0][3][5] <= Q_ZERO;
      mu_q[0][3][5] <= Q_ZERO;
      back_q[0][3][5] <= Q_ZERO;
      x_state_q[0][3][6] <= Q_ZERO;
      x_tick_q[0][3][6] <= Q_ZERO;
      eps_q[0][3][6] <= Q_ZERO;
      bias_q[0][3][6] <= Q_ZERO;
      mu_q[0][3][6] <= Q_ZERO;
      back_q[0][3][6] <= Q_ZERO;
      x_state_q[0][3][7] <= Q_ZERO;
      x_tick_q[0][3][7] <= Q_ZERO;
      eps_q[0][3][7] <= Q_ZERO;
      bias_q[0][3][7] <= Q_ZERO;
      mu_q[0][3][7] <= Q_ZERO;
      back_q[0][3][7] <= Q_ZERO;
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
      weight_q[0][1][0] <= Q_ONE;
      weight_q[0][1][1] <= Q_ONE;
      weight_q[0][1][2] <= Q_ONE;
      weight_q[0][1][3] <= Q_ONE;
      weight_q[0][1][4] <= Q_ONE;
      weight_q[0][1][5] <= Q_ONE;
      weight_q[0][1][6] <= Q_ONE;
      weight_q[0][1][7] <= Q_ONE;
      weight_q[0][1][8] <= Q_ONE;
      weight_q[0][1][9] <= Q_ONE;
      weight_q[0][1][10] <= Q_ONE;
      weight_q[0][1][11] <= Q_ONE;
      weight_q[0][1][12] <= Q_ONE;
      weight_q[0][1][13] <= Q_ONE;
      weight_q[0][1][14] <= Q_ONE;
      weight_q[0][1][15] <= Q_ONE;
      weight_q[0][1][16] <= Q_ONE;
      weight_q[0][1][17] <= Q_ONE;
      weight_q[0][1][18] <= Q_ONE;
      weight_q[0][1][19] <= Q_ONE;
      weight_q[0][1][20] <= Q_ONE;
      weight_q[0][1][21] <= Q_ONE;
      weight_q[0][1][22] <= Q_ONE;
      weight_q[0][1][23] <= Q_ONE;
      weight_q[0][1][24] <= Q_ONE;
      weight_q[0][1][25] <= Q_ONE;
      weight_q[0][1][26] <= Q_ONE;
      weight_q[0][1][27] <= Q_ONE;
      weight_q[0][1][28] <= Q_ONE;
      weight_q[0][1][29] <= Q_ONE;
      weight_q[0][1][30] <= Q_ONE;
      weight_q[0][1][31] <= Q_ONE;
      weight_q[0][1][32] <= Q_ONE;
      weight_q[0][1][33] <= Q_ONE;
      weight_q[0][1][34] <= Q_ONE;
      weight_q[0][1][35] <= Q_ONE;
      weight_q[0][1][36] <= Q_ONE;
      weight_q[0][1][37] <= Q_ONE;
      weight_q[0][2][0] <= Q_ONE;
      weight_q[0][2][1] <= Q_ONE;
      weight_q[0][2][2] <= Q_ONE;
      weight_q[0][2][3] <= Q_ONE;
      weight_q[0][2][4] <= Q_ONE;
      weight_q[0][2][5] <= Q_ONE;
      weight_q[0][2][6] <= Q_ONE;
      weight_q[0][2][7] <= Q_ONE;
      weight_q[0][2][8] <= Q_ONE;
      weight_q[0][2][9] <= Q_ONE;
      weight_q[0][2][10] <= Q_ONE;
      weight_q[0][2][11] <= Q_ONE;
      weight_q[0][2][12] <= Q_ONE;
      weight_q[0][2][13] <= Q_ONE;
      weight_q[0][2][14] <= Q_ONE;
      weight_q[0][2][15] <= Q_ONE;
      weight_q[0][2][16] <= Q_ONE;
      weight_q[0][2][17] <= Q_ONE;
      weight_q[0][2][18] <= Q_ONE;
      weight_q[0][2][19] <= Q_ONE;
      weight_q[0][2][20] <= Q_ONE;
      weight_q[0][2][21] <= Q_ONE;
      weight_q[0][2][22] <= Q_ONE;
      weight_q[0][2][23] <= Q_ONE;
      weight_q[0][2][24] <= Q_ONE;
      weight_q[0][2][25] <= Q_ONE;
      weight_q[0][2][26] <= Q_ONE;
      weight_q[0][2][27] <= Q_ONE;
      weight_q[0][2][28] <= Q_ONE;
      weight_q[0][2][29] <= Q_ONE;
      weight_q[0][2][30] <= Q_ONE;
      weight_q[0][2][31] <= Q_ONE;
      weight_q[0][2][32] <= Q_ONE;
      weight_q[0][2][33] <= Q_ONE;
      weight_q[0][2][34] <= Q_ONE;
      weight_q[0][2][35] <= Q_ONE;
      weight_q[0][2][36] <= Q_ONE;
      weight_q[0][2][37] <= Q_ONE;
    end else begin
      tick_o <= 1'b0;
      if (load_x_i && st == S_IDLE) begin
        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;
      end

      unique case (st)
        S_IDLE: begin
          if (tick_i) begin
            net_idx <= '0;
            layer_idx <= '0;
            idx <= '0;
            pair_idx <= '0;
            edge_idx <= '0;
            st <= S_INIT;
          end
        end

        S_INIT: begin
          x_tick_q[net_idx][layer_idx][idx] <= x_state_q[net_idx][layer_idx][idx];
          mu_q[net_idx][layer_idx][idx] <= bias_q[net_idx][layer_idx][idx];
          back_q[net_idx][layer_idx][idx] <= Q_ZERO;
          advance_neuron(S_PRED);
        end

        S_PRED: begin
          mu_q[net_idx][upper_layer_idx][upper_idx] <= q_add(mu_q[net_idx][upper_layer_idx][upper_idx], mul_y);
          advance_edge(S_EPS);
        end

        S_EPS: begin
          eps_q[net_idx][layer_idx][idx] <= q_sub(x_state_q[net_idx][layer_idx][idx], mu_q[net_idx][layer_idx][idx]);
          advance_neuron(S_BACK);
        end

        S_BACK: begin
          back_q[net_idx][pair_idx][lower_idx] <= q_add(back_q[net_idx][pair_idx][lower_idx], mul_y);
          advance_edge(S_STATE_DERIV);
        end

        S_STATE_DERIV: begin
          state_drive_q <= q_sub(mul_y, eps_q[net_idx][layer_idx][idx]);
          st <= S_STATE_APPLY;
        end

        S_STATE_APPLY: begin
          x_state_q[net_idx][layer_idx][idx] <= q_add(x_tick_q[net_idx][layer_idx][idx], mul_y);
          st <= S_STATE_DERIV;
          advance_neuron((learn_enable_i && (
            1'b1
          )) ? S_BIAS : S_DONE);
        end

        S_BIAS: begin
          bias_q[net_idx][layer_idx][idx] <= q_add(bias_q[net_idx][layer_idx][idx], mul_y);
          advance_neuron(S_WUP_ALPHA);
        end

        S_WUP_ALPHA: begin
          learn_delta_q <= mul_y;
          st <= S_WUP_APPLY;
        end

        S_WUP_APPLY: begin
          weight_q[net_idx][pair_idx][edge_idx] <= q_add(weight_q[net_idx][pair_idx][edge_idx], mul_y);
          st <= S_WUP_ALPHA;
          advance_edge(S_DONE);
        end

        S_DONE: begin
          tick_o <= 1'b1;
          st <= S_IDLE;
        end

        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

`default_nettype wire
