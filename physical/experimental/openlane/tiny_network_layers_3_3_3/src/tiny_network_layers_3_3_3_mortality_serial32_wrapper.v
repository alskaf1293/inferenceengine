module tiny_network_layers_3_3_3_mortality_serial32_wrapper (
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

    wire l0_to_l1_valid;
    wire [4:0] l0_to_l1_index;
    wire [31:0] l0_to_l1_data;
    wire l1_to_l0_valid;
    wire [1:0] l1_to_l0_index;
    wire [31:0] l1_to_l0_data;

    wire l1_to_l2_valid;
    wire [4:0] l1_to_l2_index;
    wire [31:0] l1_to_l2_data;
    wire l2_to_l1_valid;
    wire [1:0] l2_to_l1_index;
    wire [31:0] l2_to_l1_data;

    wire back_up_valid_l0;
    wire back_up_valid_l1;
    wire back_up_valid_l2;

    assign busy_o = busy_l0 | busy_l1 | busy_l2;
    assign done_o = done_l0 & done_l1 & done_l2;
    assign x_top_valid_o = l2_to_l1_valid;
    assign x_top_index_o = l2_to_l1_index;
    assign x_top_data_o = l2_to_l1_data;

    pc_layer_k3_n3_m3_mortality_serial32_wrapper u_layer0 (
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
        .x_up_valid_i(l1_to_l0_valid),
        .x_up_index_i(l1_to_l0_index),
        .x_up_data_i(l1_to_l0_data),
        .back_valid_i(1'b0),
        .back_index_i(5'b0),
        .back_data_i(32'b0),
        .busy_o(busy_l0),
        .done_o(done_l0),
        .back_up_valid_o(back_up_valid_l0),
        .x_state_valid_o(),
        .x_state_index_o(),
        .x_state_data_o(),
        .back_valid_o(l0_to_l1_valid),
        .back_index_o(l0_to_l1_index),
        .back_data_o(l0_to_l1_data)
    );

    pc_layer_k3_n3_m3_mortality_serial32_wrapper u_layer1 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .x_set_en_vec(3'b0),
        .x_obs_valid_i(1'b0),
        .x_obs_index_i(2'b0),
        .x_obs_data_i(32'b0),
        .x_up_valid_i(l2_to_l1_valid),
        .x_up_index_i(l2_to_l1_index),
        .x_up_data_i(l2_to_l1_data),
        .back_valid_i(l0_to_l1_valid),
        .back_index_i(l0_to_l1_index),
        .back_data_i(l0_to_l1_data),
        .busy_o(busy_l1),
        .done_o(done_l1),
        .back_up_valid_o(back_up_valid_l1),
        .x_state_valid_o(l1_to_l0_valid),
        .x_state_index_o(l1_to_l0_index),
        .x_state_data_o(l1_to_l0_data),
        .back_valid_o(l1_to_l2_valid),
        .back_index_o(l1_to_l2_index),
        .back_data_o(l1_to_l2_data)
    );

    pc_layer_k3_n3_m3_mortality_serial32_wrapper u_layer2 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .x_set_en_vec(3'b0),
        .x_obs_valid_i(1'b0),
        .x_obs_index_i(2'b0),
        .x_obs_data_i(32'b0),
        .x_up_valid_i(1'b0),
        .x_up_index_i(2'b0),
        .x_up_data_i(32'b0),
        .back_valid_i(l1_to_l2_valid),
        .back_index_i(l1_to_l2_index),
        .back_data_i(l1_to_l2_data),
        .busy_o(busy_l2),
        .done_o(done_l2),
        .back_up_valid_o(back_up_valid_l2),
        .x_state_valid_o(l2_to_l1_valid),
        .x_state_index_o(l2_to_l1_index),
        .x_state_data_o(l2_to_l1_data),
        .back_valid_o(),
        .back_index_o(),
        .back_data_o()
    );
endmodule
