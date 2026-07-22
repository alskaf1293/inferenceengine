module tiny_network_layers_3_3_3_mortality_serial32_parent_clean (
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
    output wire [1:0] x_top_byte_sel_o,
    output wire [7:0] x_top_byte_data_o
);
    wire busy_l0;
    wire busy_l1;
    wire busy_l2;
    wire done_l0;
    wire done_l1;
    wire done_l2;

    wire l0_back_valid;
    wire [4:0] l0_back_index;
    wire [1:0] l0_back_sel;
    wire [7:0] l0_back_data;
    wire l1_x_down_valid;
    wire [1:0] l1_x_down_index;
    wire [1:0] l1_x_down_sel;
    wire [7:0] l1_x_down_data;

    wire l1_back_valid;
    wire [4:0] l1_back_index;
    wire [1:0] l1_back_sel;
    wire [7:0] l1_back_data;
    wire l2_x_down_valid;
    wire [1:0] l2_x_down_index;
    wire [1:0] l2_x_down_sel;
    wire [7:0] l2_x_down_data;

    assign busy_o = busy_l0 | busy_l1 | busy_l2;
    assign done_o = done_l0 & done_l1 & done_l2;
    assign x_top_valid_o = l2_x_down_valid;
    assign x_top_index_o = l2_x_down_index;
    assign x_top_byte_sel_o = l2_x_down_sel;
    assign x_top_byte_data_o = l2_x_down_data;

    pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean u_layer0 (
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
        .x_up_byte_valid_i(l1_x_down_valid),
        .x_up_byte_index_i(l1_x_down_index),
        .x_up_byte_sel_i(l1_x_down_sel),
        .x_up_byte_data_i(l1_x_down_data),
        .busy_o(busy_l0),
        .done_o(done_l0),
        .back_byte_valid_o(l0_back_valid),
        .back_byte_index_o(l0_back_index),
        .back_byte_sel_o(l0_back_sel),
        .back_byte_data_o(l0_back_data)
    );

    pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean u_layer1 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .x_up_byte_valid_i(l2_x_down_valid),
        .x_up_byte_index_i(l2_x_down_index),
        .x_up_byte_sel_i(l2_x_down_sel),
        .x_up_byte_data_i(l2_x_down_data),
        .back_byte_valid_i(l0_back_valid),
        .back_byte_index_i(l0_back_index),
        .back_byte_sel_i(l0_back_sel),
        .back_byte_data_i(l0_back_data),
        .busy_o(busy_l1),
        .done_o(done_l1),
        .x_state_byte_valid_o(l1_x_down_valid),
        .x_state_byte_index_o(l1_x_down_index),
        .x_state_byte_sel_o(l1_x_down_sel),
        .x_state_byte_data_o(l1_x_down_data),
        .back_byte_valid_o(l1_back_valid),
        .back_byte_index_o(l1_back_index),
        .back_byte_sel_o(l1_back_sel),
        .back_byte_data_o(l1_back_data)
    );

    pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean u_layer2 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .back_byte_valid_i(l1_back_valid),
        .back_byte_index_i(l1_back_index),
        .back_byte_sel_i(l1_back_sel),
        .back_byte_data_i(l1_back_data),
        .busy_o(busy_l2),
        .done_o(done_l2),
        .x_state_byte_valid_o(l2_x_down_valid),
        .x_state_byte_index_o(l2_x_down_index),
        .x_state_byte_sel_o(l2_x_down_sel),
        .x_state_byte_data_o(l2_x_down_data)
    );
endmodule
