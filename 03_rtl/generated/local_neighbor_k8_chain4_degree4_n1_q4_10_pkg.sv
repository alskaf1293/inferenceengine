`timescale 1ns/1ps
`default_nettype none

package local_neighbor_k8_chain4_degree4_n1_q4_10_pkg;
  typedef logic signed [13:0] q_t;
  typedef logic signed [27:0] qwide_t;
  typedef struct packed {
    logic [2:0] lower;
    logic [2:0] upper;
  } edge_t;

  localparam int FRAC_BITS = 10;
  localparam q_t Q_ZERO = 14'sd0;
  localparam q_t Q_ONE = 14'sd1024;
  localparam q_t Q_MAX = 14'sh1fff;
  localparam q_t Q_MIN = 14'sh2000;
  localparam int LAYERS = 4;
  localparam int NETWORKS = 1;
  localparam int DEGREE = 4;
  localparam int MAX_WIDTH = 8;
  localparam int MAX_EDGES = 38;

  localparam int WIDTHS [0:3] = '{8, 8, 8, 8};
  localparam int EDGE_COUNTS [0:2] = '{38, 38, 38};

  localparam edge_t EDGES [0:2][0:37] = '{
    '{'{3'd0, 3'd0}, '{3'd0, 3'd1}, '{3'd0, 3'd2}, '{3'd0, 3'd3}, '{3'd1, 3'd0}, '{3'd1, 3'd1}, '{3'd1, 3'd2}, '{3'd1, 3'd3}, '{3'd2, 3'd0}, '{3'd2, 3'd1}, '{3'd2, 3'd2}, '{3'd2, 3'd3}, '{3'd2, 3'd4}, '{3'd3, 3'd0}, '{3'd3, 3'd1}, '{3'd3, 3'd2}, '{3'd3, 3'd3}, '{3'd3, 3'd4}, '{3'd3, 3'd5}, '{3'd4, 3'd2}, '{3'd4, 3'd3}, '{3'd4, 3'd4}, '{3'd4, 3'd5}, '{3'd4, 3'd6}, '{3'd4, 3'd7}, '{3'd5, 3'd3}, '{3'd5, 3'd4}, '{3'd5, 3'd5}, '{3'd5, 3'd6}, '{3'd5, 3'd7}, '{3'd6, 3'd4}, '{3'd6, 3'd5}, '{3'd6, 3'd6}, '{3'd6, 3'd7}, '{3'd7, 3'd4}, '{3'd7, 3'd5}, '{3'd7, 3'd6}, '{3'd7, 3'd7}},
    '{'{3'd0, 3'd0}, '{3'd0, 3'd1}, '{3'd0, 3'd2}, '{3'd0, 3'd3}, '{3'd1, 3'd0}, '{3'd1, 3'd1}, '{3'd1, 3'd2}, '{3'd1, 3'd3}, '{3'd2, 3'd0}, '{3'd2, 3'd1}, '{3'd2, 3'd2}, '{3'd2, 3'd3}, '{3'd2, 3'd4}, '{3'd3, 3'd0}, '{3'd3, 3'd1}, '{3'd3, 3'd2}, '{3'd3, 3'd3}, '{3'd3, 3'd4}, '{3'd3, 3'd5}, '{3'd4, 3'd2}, '{3'd4, 3'd3}, '{3'd4, 3'd4}, '{3'd4, 3'd5}, '{3'd4, 3'd6}, '{3'd4, 3'd7}, '{3'd5, 3'd3}, '{3'd5, 3'd4}, '{3'd5, 3'd5}, '{3'd5, 3'd6}, '{3'd5, 3'd7}, '{3'd6, 3'd4}, '{3'd6, 3'd5}, '{3'd6, 3'd6}, '{3'd6, 3'd7}, '{3'd7, 3'd4}, '{3'd7, 3'd5}, '{3'd7, 3'd6}, '{3'd7, 3'd7}},
    '{'{3'd0, 3'd0}, '{3'd0, 3'd1}, '{3'd0, 3'd2}, '{3'd0, 3'd3}, '{3'd1, 3'd0}, '{3'd1, 3'd1}, '{3'd1, 3'd2}, '{3'd1, 3'd3}, '{3'd2, 3'd0}, '{3'd2, 3'd1}, '{3'd2, 3'd2}, '{3'd2, 3'd3}, '{3'd2, 3'd4}, '{3'd3, 3'd0}, '{3'd3, 3'd1}, '{3'd3, 3'd2}, '{3'd3, 3'd3}, '{3'd3, 3'd4}, '{3'd3, 3'd5}, '{3'd4, 3'd2}, '{3'd4, 3'd3}, '{3'd4, 3'd4}, '{3'd4, 3'd5}, '{3'd4, 3'd6}, '{3'd4, 3'd7}, '{3'd5, 3'd3}, '{3'd5, 3'd4}, '{3'd5, 3'd5}, '{3'd5, 3'd6}, '{3'd5, 3'd7}, '{3'd6, 3'd4}, '{3'd6, 3'd5}, '{3'd6, 3'd6}, '{3'd6, 3'd7}, '{3'd7, 3'd4}, '{3'd7, 3'd5}, '{3'd7, 3'd6}, '{3'd7, 3'd7}}
  };

  function automatic q_t q_sat(input qwide_t value);
    begin
      if (value > $signed({{14{Q_MAX[13]}}, Q_MAX})) q_sat = Q_MAX;
      else if (value < $signed({{14{Q_MIN[13]}}, Q_MIN})) q_sat = Q_MIN;
      else q_sat = value[13:0];
    end
  endfunction

  function automatic q_t q_add(input q_t a, input q_t b);
    q_add = q_sat(qwide_t'(a) + qwide_t'(b));
  endfunction

  function automatic q_t q_sub(input q_t a, input q_t b);
    q_sub = q_sat(qwide_t'(a) - qwide_t'(b));
  endfunction

  function automatic q_t q_mul(input q_t a, input q_t b);
    qwide_t product;
    qwide_t rounded;
    begin
      product = $signed(a) * $signed(b);
      if (product >= 0) rounded = product + 28'sd512;
      else rounded = product - 28'sd512;
      q_mul = q_sat(rounded >>> FRAC_BITS);
    end
  endfunction

  function automatic q_t q_relu(input q_t value);
    q_relu = value[13] ? Q_ZERO : value;
  endfunction

  function automatic q_t q_relu_prime(input q_t value);
    q_relu_prime = (value[13] || value == Q_ZERO) ? Q_ZERO : Q_ONE;
  endfunction

  function automatic q_t q_phi(input q_t value, input int act_kind);
    if (act_kind == 1) q_phi = q_relu(value);
    else q_phi = value;
  endfunction

  function automatic q_t q_phi_prime(input q_t value, input int act_kind);
    if (act_kind == 1) q_phi_prime = q_relu_prime(value);
    else q_phi_prime = Q_ONE;
  endfunction
endpackage

`default_nettype wire
