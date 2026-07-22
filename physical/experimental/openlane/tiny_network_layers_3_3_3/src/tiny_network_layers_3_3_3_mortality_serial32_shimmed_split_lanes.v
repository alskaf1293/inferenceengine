module tiny_network_layers_3_3_3_mortality_serial32_shimmed_split_lanes (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire x_obs_valid_i,
    input wire [1:0] x_obs_index_i,
    input wire [31:0] x_obs_data_i,
    input wire [2:0] x_set_en_vec,
    output wire busy_o,
    output wire done_o,
    output wire x_top_valid_o,
    output wire [1:0] x_top_index_o,
    output wire [31:0] x_top_data_o
);
    wire busy_l0;
    wire busy_l1;
    wire busy_l2;
    wire done_l0;
    wire done_l1;
    wire done_l2;

    wire l0_back_valid;
    wire [4:0] l0_back_index;
    wire [31:0] l0_back_data;
    wire l0_back_q_valid;
    wire [4:0] l0_back_q_index;
    wire [31:0] l0_back_q_data;

    wire l1_x_down_valid;
    wire [1:0] l1_x_down_index;
    wire [31:0] l1_x_down_data;
    wire l1_x_down_q_valid;
    wire [1:0] l1_x_down_q_index;
    wire [31:0] l1_x_down_q_data;

    wire l1_back_valid;
    wire [4:0] l1_back_index;
    wire [31:0] l1_back_data;
    wire l1_back_q_valid;
    wire [4:0] l1_back_q_index;
    wire [31:0] l1_back_q_data;

    wire l2_x_down_valid;
    wire [1:0] l2_x_down_index;
    wire [31:0] l2_x_down_data;
    wire l2_x_down_q_valid;
    wire [1:0] l2_x_down_q_index;
    wire [31:0] l2_x_down_q_data;

    assign busy_o = busy_l0 | busy_l1 | busy_l2;
    assign done_o = done_l0 & done_l1 & done_l2;
    assign x_top_valid_o = l2_x_down_q_valid;
    assign x_top_index_o = l2_x_down_q_index;
    assign x_top_data_o = l2_x_down_q_data;

    pc_layer_k3_n3_m3_mortality_serial32_shim_l0 u_layer0 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .x_set_en_vec(x_set_en_vec),
        .x_obs_valid_i(x_obs_valid_i),
        .x_obs_index_i(x_obs_index_i),
        .x_obs_data_i(x_obs_data_i),
        .x_up_valid_i(l1_x_down_q_valid),
        .x_up_index_i(l1_x_down_q_index),
        .x_up_data_i(l1_x_down_q_data),
        .busy_o(busy_l0),
        .done_o(done_l0),
        .back_valid_o(l0_back_valid),
        .back_index_o(l0_back_index),
        .back_data_o(l0_back_data)
    );

    pc_serial32_x_lane_slice u_x_lane01 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .x_valid_i(l1_x_down_valid),
        .x_index_i(l1_x_down_index),
        .x_data_i(l1_x_down_data),
        .x_valid_o(l1_x_down_q_valid),
        .x_index_o(l1_x_down_q_index),
        .x_data_o(l1_x_down_q_data)
    );

    pc_serial32_back_lane_slice u_back_lane01 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .back_valid_i(l0_back_valid),
        .back_index_i(l0_back_index),
        .back_data_i(l0_back_data),
        .back_valid_o(l0_back_q_valid),
        .back_index_o(l0_back_q_index),
        .back_data_o(l0_back_q_data)
    );

    pc_layer_k3_n3_m3_mortality_serial32_shim_l1 u_layer1 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .x_up_valid_i(l2_x_down_q_valid),
        .x_up_index_i(l2_x_down_q_index),
        .x_up_data_i(l2_x_down_q_data),
        .back_valid_i(l0_back_q_valid),
        .back_index_i(l0_back_q_index),
        .back_data_i(l0_back_q_data),
        .busy_o(busy_l1),
        .done_o(done_l1),
        .x_state_valid_o(l1_x_down_valid),
        .x_state_index_o(l1_x_down_index),
        .x_state_data_o(l1_x_down_data),
        .back_valid_o(l1_back_valid),
        .back_index_o(l1_back_index),
        .back_data_o(l1_back_data)
    );

    pc_serial32_x_lane_slice u_x_lane12 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .x_valid_i(l2_x_down_valid),
        .x_index_i(l2_x_down_index),
        .x_data_i(l2_x_down_data),
        .x_valid_o(l2_x_down_q_valid),
        .x_index_o(l2_x_down_q_index),
        .x_data_o(l2_x_down_q_data)
    );

    pc_serial32_back_lane_slice u_back_lane12 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .back_valid_i(l1_back_valid),
        .back_index_i(l1_back_index),
        .back_data_i(l1_back_data),
        .back_valid_o(l1_back_q_valid),
        .back_index_o(l1_back_q_index),
        .back_data_o(l1_back_q_data)
    );

    pc_layer_k3_n3_m3_mortality_serial32_shim_l2 u_layer2 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .back_valid_i(l1_back_q_valid),
        .back_index_i(l1_back_q_index),
        .back_data_i(l1_back_q_data),
        .busy_o(busy_l2),
        .done_o(done_l2),
        .x_state_valid_o(l2_x_down_valid),
        .x_state_index_o(l2_x_down_index),
        .x_state_data_o(l2_x_down_data)
    );
endmodule
