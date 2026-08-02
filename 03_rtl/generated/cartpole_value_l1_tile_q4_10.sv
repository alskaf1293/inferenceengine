`timescale 1ns/1ps
`default_nettype none

module cartpole_value_l1_tile_q4_10 (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     enable_i,
    input  logic                     state_reset_i,
    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,
    input  logic                     sensory_valid_i,
    input  logic [1:0]  sensory_addr_i,
    input  logic signed [13:0]       sensory_q_i,
    input  logic                     back_valid_i,
    input  logic [0:0]  back_addr_i,
    input  logic signed [13:0]       back_q_i,
    input  logic                     clamp_valid_i,
    input  logic [2:0]  clamp_addr_i,
    input  logic signed [13:0]       clamp_q_i,
    output logic                     tile_busy_o,
    output logic                     tile_tick_o,
    output logic [2:0]  active_neuron_o,
    output logic signed [13:0]       action_q_o,
    output logic                     action_valid_o,
    input  logic                     debug_read_en_i,
    input  logic [1:0]  debug_x_addr_i,
    input  logic [0:0]  debug_back_addr_i,
    input  logic [1:0]  debug_backvec_addr_i,
    output logic signed [13:0]       debug_x_q_o,
    output logic signed [13:0]       debug_back_q_o,
    output logic signed [13:0]       debug_backvec_q_o
);
  localparam logic signed [13:0] THETA_INIT [0:7][0:3] = '{'{14'sd567, -14'sd514, 14'sd46, -14'sd494}, '{14'sd223, -14'sd249, 14'sd222, -14'sd151}, '{14'sd601, -14'sd429, -14'sd432, -14'sd432}, '{14'sd651, 14'sd241, 14'sd697, -14'sd598}, '{-14'sd718, -14'sd566, -14'sd487, 14'sd293}, '{14'sd259, 14'sd602, -14'sd374, -14'sd494}, '{14'sd384, -14'sd293, 14'sd439, -14'sd172}, '{14'sd414, -14'sd563, -14'sd365, 14'sd221}};
  localparam logic signed [13:0] BIAS_INIT [0:7] = '{14'sd0, 14'sd0, 14'sd0, 14'sd0, 14'sd0, 14'sd0, 14'sd0, 14'sd0};

  pc_tile_q4_10 #(
    .K(8),
    .N(4),
    .M(2),
    .ACT_KIND(0),
    .THETA_INIT_Q(THETA_INIT),
    .BIAS_INIT_Q(BIAS_INIT)
  ) u_tile (
    .clk(clk),
    .rst_n(rst_n),
    .enable_i(enable_i),
    .state_reset_i(state_reset_i),
    .alpha_q(alpha_q),
    .gamma_q(gamma_q),
    .sensory_valid_i(sensory_valid_i),
    .sensory_addr_i(sensory_addr_i),
    .sensory_q_i(sensory_q_i),
    .back_valid_i(back_valid_i),
    .back_addr_i(back_addr_i),
    .back_q_i(back_q_i),
    .clamp_valid_i(clamp_valid_i),
    .clamp_addr_i(clamp_addr_i),
    .clamp_q_i(clamp_q_i),
    .tile_busy_o(tile_busy_o),
    .tile_tick_o(tile_tick_o),
    .active_neuron_o(active_neuron_o),
    .action_q_o(action_q_o),
    .action_valid_o(action_valid_o),
    .debug_read_en_i(debug_read_en_i),
    .debug_x_addr_i(debug_x_addr_i),
    .debug_back_addr_i(debug_back_addr_i),
    .debug_backvec_addr_i(debug_backvec_addr_i),
    .debug_x_q_o(debug_x_q_o),
    .debug_back_q_o(debug_back_q_o),
    .debug_backvec_q_o(debug_backvec_q_o)
  );
endmodule

`default_nettype wire
