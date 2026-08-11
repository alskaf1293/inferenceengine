`default_nettype none

module pc_local_neighbor_2macro_smoke (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          state_reset_i,
    input  wire          tick_i,
    input  wire          learn_enable_i,
    input  wire [13:0]   alpha_q_i,
    input  wire [13:0]   gamma_q_i,
    input  wire          load_x_0_i,
    input  wire          load_x_1_i,
    input  wire          load_network_i,
    input  wire          load_layer_i,
    input  wire [2:0]    load_index_i,
    input  wire [13:0]   load_value_q_i,
    output wire [1:0]    tick_o,
    output wire [223:0]  final_x_flat_q_o,
    output wire [63:0]   active_edges_per_network_o,
    output wire [63:0]   logical_neurons_total_o,
    inout  wire          VPWR,
    inout  wire          VGND
);
  local_neighbor_8x8_degree4_n1_seq_q4_10 u_pair0 (
      .clk(clk),
      .learn_enable_i(learn_enable_i),
      .load_layer_i(load_layer_i),
      .load_network_i(load_network_i),
      .load_x_i(load_x_0_i),
      .rst_n(rst_n),
      .state_reset_i(state_reset_i),
      .tick_i(tick_i),
      .tick_o(tick_o[0]),
      .VPWR(VPWR),
      .VGND(VGND),
      .active_edges_per_network_o(active_edges_per_network_o[31:0]),
      .alpha_q_i(alpha_q_i),
      .final_x_flat_q_o(final_x_flat_q_o[111:0]),
      .gamma_q_i(gamma_q_i),
      .load_index_i(load_index_i),
      .load_value_q_i(load_value_q_i),
      .logical_neurons_total_o(logical_neurons_total_o[31:0])
  );

  local_neighbor_8x8_degree4_n1_seq_q4_10 u_pair1 (
      .clk(clk),
      .learn_enable_i(learn_enable_i),
      .load_layer_i(load_layer_i),
      .load_network_i(load_network_i),
      .load_x_i(load_x_1_i),
      .rst_n(rst_n),
      .state_reset_i(state_reset_i),
      .tick_i(tick_i),
      .tick_o(tick_o[1]),
      .VPWR(VPWR),
      .VGND(VGND),
      .active_edges_per_network_o(active_edges_per_network_o[63:32]),
      .alpha_q_i(alpha_q_i),
      .final_x_flat_q_o(final_x_flat_q_o[223:112]),
      .gamma_q_i(gamma_q_i),
      .load_index_i(load_index_i),
      .load_value_q_i(load_value_q_i),
      .logical_neurons_total_o(logical_neurons_total_o[63:32])
  );
endmodule

`default_nettype wire
