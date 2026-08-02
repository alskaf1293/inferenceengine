
module tile_k2_n8_m1_area_top (
    input logic clk, rst_n, enable_i, state_reset_i,
    input logic signed [13:0] alpha_q, gamma_q,
    input logic sensory_valid_i, input logic [2:0] sensory_addr_i, input logic signed [13:0] sensory_q_i,
    input logic back_valid_i, input logic [0:0] back_addr_i, input logic signed [13:0] back_q_i,
    input logic clamp_valid_i, input logic [0:0] clamp_addr_i, input logic signed [13:0] clamp_q_i,
    output logic tile_busy_o, tile_tick_o, action_valid_o,
    output logic [0:0] active_neuron_o,
    output logic signed [13:0] action_q_o,
    output logic signed [13:0] debug_x_q_o, debug_back_q_o, debug_backvec_q_o
);
  localparam logic signed [13:0] THETA_INIT [0:1][0:7] = '{default: '{default: 14'sd0}};
  localparam logic signed [13:0] BIAS_INIT [0:1] = '{default: 14'sd0};
  pc_tile_q4_10 #(.K(2), .N(8), .M(1), .ACT_KIND(1), .THETA_INIT_Q(THETA_INIT), .BIAS_INIT_Q(BIAS_INIT)) dut (
    .clk(clk), .rst_n(rst_n), .enable_i(enable_i), .state_reset_i(state_reset_i),
    .alpha_q(alpha_q), .gamma_q(gamma_q),
    .sensory_valid_i(sensory_valid_i), .sensory_addr_i(sensory_addr_i), .sensory_q_i(sensory_q_i),
    .back_valid_i(back_valid_i), .back_addr_i(back_addr_i), .back_q_i(back_q_i),
    .clamp_valid_i(clamp_valid_i), .clamp_addr_i(clamp_addr_i), .clamp_q_i(clamp_q_i),
    .tile_busy_o(tile_busy_o), .tile_tick_o(tile_tick_o), .active_neuron_o(active_neuron_o),
    .action_q_o(action_q_o), .action_valid_o(action_valid_o),
    .debug_read_en_i(1'b1), .debug_x_addr_i(sensory_addr_i), .debug_back_addr_i(back_addr_i),
    .debug_backvec_addr_i(sensory_addr_i), .debug_x_q_o(debug_x_q_o),
    .debug_back_q_o(debug_back_q_o), .debug_backvec_q_o(debug_backvec_q_o)
  );
endmodule
