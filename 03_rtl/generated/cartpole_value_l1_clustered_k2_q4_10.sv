`timescale 1ns/1ps
`default_nettype none

module cartpole_value_l1_clustered_k2_q4_10 (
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
    input  logic                     output_read_en_i,
    input  logic [2:0]  output_addr_i,
    output logic signed [13:0]       output_q_o,
    output logic                     layer_busy_o,
    output logic                     layer_tick_o
);
  localparam logic signed [13:0] THETA_INIT_0 [0:1][0:3] = '{'{14'sd567, -14'sd514, 14'sd46, -14'sd494}, '{14'sd223, -14'sd249, 14'sd222, -14'sd151}};
  localparam logic signed [13:0] BIAS_INIT_0 [0:1] = '{14'sd0, 14'sd0};
  localparam logic signed [13:0] THETA_INIT_1 [0:1][0:3] = '{'{14'sd601, -14'sd429, -14'sd432, -14'sd432}, '{14'sd651, 14'sd241, 14'sd697, -14'sd598}};
  localparam logic signed [13:0] BIAS_INIT_1 [0:1] = '{14'sd0, 14'sd0};
  localparam logic signed [13:0] THETA_INIT_2 [0:1][0:3] = '{'{-14'sd718, -14'sd566, -14'sd487, 14'sd293}, '{14'sd259, 14'sd602, -14'sd374, -14'sd494}};
  localparam logic signed [13:0] BIAS_INIT_2 [0:1] = '{14'sd0, 14'sd0};
  localparam logic signed [13:0] THETA_INIT_3 [0:1][0:3] = '{'{14'sd384, -14'sd293, 14'sd439, -14'sd172}, '{14'sd414, -14'sd563, -14'sd365, 14'sd221}};
  localparam logic signed [13:0] BIAS_INIT_3 [0:1] = '{14'sd0, 14'sd0};

  logic cluster_0_busy;
  logic cluster_0_tick;
  logic [0:0] cluster_0_active;
  logic signed [13:0] cluster_0_action;
  logic cluster_0_action_valid;
  logic signed [13:0] cluster_0_debug_x;
  logic signed [13:0] cluster_0_debug_back;
  logic signed [13:0] cluster_0_debug_backvec;
  logic cluster_1_busy;
  logic cluster_1_tick;
  logic [0:0] cluster_1_active;
  logic signed [13:0] cluster_1_action;
  logic cluster_1_action_valid;
  logic signed [13:0] cluster_1_debug_x;
  logic signed [13:0] cluster_1_debug_back;
  logic signed [13:0] cluster_1_debug_backvec;
  logic cluster_2_busy;
  logic cluster_2_tick;
  logic [0:0] cluster_2_active;
  logic signed [13:0] cluster_2_action;
  logic cluster_2_action_valid;
  logic signed [13:0] cluster_2_debug_x;
  logic signed [13:0] cluster_2_debug_back;
  logic signed [13:0] cluster_2_debug_backvec;
  logic cluster_3_busy;
  logic cluster_3_tick;
  logic [0:0] cluster_3_active;
  logic signed [13:0] cluster_3_action;
  logic cluster_3_action_valid;
  logic signed [13:0] cluster_3_debug_x;
  logic signed [13:0] cluster_3_debug_back;
  logic signed [13:0] cluster_3_debug_backvec;

  assign layer_busy_o = cluster_0_busy | cluster_1_busy | cluster_2_busy | cluster_3_busy;
  assign layer_tick_o = cluster_0_tick & cluster_1_tick & cluster_2_tick & cluster_3_tick;

  always_comb begin
    output_q_o = 14'sd0;
    unique case (output_addr_i[2:1])
      2'd0: output_q_o = cluster_0_debug_x;
      2'd1: output_q_o = cluster_1_debug_x;
      2'd2: output_q_o = cluster_2_debug_x;
      2'd3: output_q_o = cluster_3_debug_x;
      default: output_q_o = 14'sd0;
    endcase
  end

  pc_tile_q4_10 #(
    .K(2),
    .N(4),
    .M(2),
    .ACT_KIND(0),
    .THETA_INIT_Q(THETA_INIT_0),
    .BIAS_INIT_Q(BIAS_INIT_0)
  ) u_cluster_0 (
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
    .clamp_valid_i(clamp_valid_i && (clamp_addr_i[2:1] == 2'd0)),
    .clamp_addr_i(clamp_addr_i[0:0]),
    .clamp_q_i(clamp_q_i),
    .tile_busy_o(cluster_0_busy),
    .tile_tick_o(cluster_0_tick),
    .active_neuron_o(cluster_0_active),
    .action_q_o(cluster_0_action),
    .action_valid_o(cluster_0_action_valid),
    .debug_read_en_i(output_read_en_i),
    .debug_x_addr_i({{1{1'b0}}, output_addr_i[0:0]}),
    .debug_back_addr_i(1'd0),
    .debug_backvec_addr_i(2'd0),
    .debug_x_q_o(cluster_0_debug_x),
    .debug_back_q_o(cluster_0_debug_back),
    .debug_backvec_q_o(cluster_0_debug_backvec)
  );

  pc_tile_q4_10 #(
    .K(2),
    .N(4),
    .M(2),
    .ACT_KIND(0),
    .THETA_INIT_Q(THETA_INIT_1),
    .BIAS_INIT_Q(BIAS_INIT_1)
  ) u_cluster_1 (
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
    .clamp_valid_i(clamp_valid_i && (clamp_addr_i[2:1] == 2'd1)),
    .clamp_addr_i(clamp_addr_i[0:0]),
    .clamp_q_i(clamp_q_i),
    .tile_busy_o(cluster_1_busy),
    .tile_tick_o(cluster_1_tick),
    .active_neuron_o(cluster_1_active),
    .action_q_o(cluster_1_action),
    .action_valid_o(cluster_1_action_valid),
    .debug_read_en_i(output_read_en_i),
    .debug_x_addr_i({{1{1'b0}}, output_addr_i[0:0]}),
    .debug_back_addr_i(1'd0),
    .debug_backvec_addr_i(2'd0),
    .debug_x_q_o(cluster_1_debug_x),
    .debug_back_q_o(cluster_1_debug_back),
    .debug_backvec_q_o(cluster_1_debug_backvec)
  );

  pc_tile_q4_10 #(
    .K(2),
    .N(4),
    .M(2),
    .ACT_KIND(0),
    .THETA_INIT_Q(THETA_INIT_2),
    .BIAS_INIT_Q(BIAS_INIT_2)
  ) u_cluster_2 (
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
    .clamp_valid_i(clamp_valid_i && (clamp_addr_i[2:1] == 2'd2)),
    .clamp_addr_i(clamp_addr_i[0:0]),
    .clamp_q_i(clamp_q_i),
    .tile_busy_o(cluster_2_busy),
    .tile_tick_o(cluster_2_tick),
    .active_neuron_o(cluster_2_active),
    .action_q_o(cluster_2_action),
    .action_valid_o(cluster_2_action_valid),
    .debug_read_en_i(output_read_en_i),
    .debug_x_addr_i({{1{1'b0}}, output_addr_i[0:0]}),
    .debug_back_addr_i(1'd0),
    .debug_backvec_addr_i(2'd0),
    .debug_x_q_o(cluster_2_debug_x),
    .debug_back_q_o(cluster_2_debug_back),
    .debug_backvec_q_o(cluster_2_debug_backvec)
  );

  pc_tile_q4_10 #(
    .K(2),
    .N(4),
    .M(2),
    .ACT_KIND(0),
    .THETA_INIT_Q(THETA_INIT_3),
    .BIAS_INIT_Q(BIAS_INIT_3)
  ) u_cluster_3 (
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
    .clamp_valid_i(clamp_valid_i && (clamp_addr_i[2:1] == 2'd3)),
    .clamp_addr_i(clamp_addr_i[0:0]),
    .clamp_q_i(clamp_q_i),
    .tile_busy_o(cluster_3_busy),
    .tile_tick_o(cluster_3_tick),
    .active_neuron_o(cluster_3_active),
    .action_q_o(cluster_3_action),
    .action_valid_o(cluster_3_action_valid),
    .debug_read_en_i(output_read_en_i),
    .debug_x_addr_i({{1{1'b0}}, output_addr_i[0:0]}),
    .debug_back_addr_i(1'd0),
    .debug_backvec_addr_i(2'd0),
    .debug_x_q_o(cluster_3_debug_x),
    .debug_back_q_o(cluster_3_debug_back),
    .debug_backvec_q_o(cluster_3_debug_backvec)
  );
endmodule

`default_nettype wire
