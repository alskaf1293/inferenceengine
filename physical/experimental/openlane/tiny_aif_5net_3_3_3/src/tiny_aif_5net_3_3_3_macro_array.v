module tiny_aif_5net_3_3_3_macro_array (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire [4:0] start_tick_i,
    input wire [4:0] state_reset_i,
    input wire [4:0] x_obs_valid_i,
    input wire [10-1:0] x_obs_index_flat_i,
    input wire [160-1:0] x_obs_data_flat_i,
    input wire [15-1:0] x_set_en_flat_i,
    output wire [4:0] busy_o,
    output wire [4:0] done_o,
    output wire [4:0] x_top_valid_o,
    output wire [10-1:0] x_top_index_flat_o,
    output wire [10-1:0] x_top_byte_sel_flat_o,
    output wire [40-1:0] x_top_byte_data_flat_o
);
    tiny_network_layers_3_3_3_mortality_serial32_parent_clean u_net0 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick_i[0]),
        .state_reset_i(state_reset_i[0]),
        .x_obs_valid_i(x_obs_valid_i[0]),
        .x_obs_index_i(x_obs_index_flat_i[2*0 +: 2]),
        .x_obs_data_i(x_obs_data_flat_i[32*0 +: 32]),
        .x_set_en_vec(x_set_en_flat_i[3*0 +: 3]),
        .busy_o(busy_o[0]),
        .done_o(done_o[0]),
        .x_top_valid_o(x_top_valid_o[0]),
        .x_top_index_o(x_top_index_flat_o[2*0 +: 2]),
        .x_top_byte_sel_o(x_top_byte_sel_flat_o[2*0 +: 2]),
        .x_top_byte_data_o(x_top_byte_data_flat_o[8*0 +: 8])
    );

    tiny_network_layers_3_3_3_mortality_serial32_parent_clean u_net1 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick_i[1]),
        .state_reset_i(state_reset_i[1]),
        .x_obs_valid_i(x_obs_valid_i[1]),
        .x_obs_index_i(x_obs_index_flat_i[2*1 +: 2]),
        .x_obs_data_i(x_obs_data_flat_i[32*1 +: 32]),
        .x_set_en_vec(x_set_en_flat_i[3*1 +: 3]),
        .busy_o(busy_o[1]),
        .done_o(done_o[1]),
        .x_top_valid_o(x_top_valid_o[1]),
        .x_top_index_o(x_top_index_flat_o[2*1 +: 2]),
        .x_top_byte_sel_o(x_top_byte_sel_flat_o[2*1 +: 2]),
        .x_top_byte_data_o(x_top_byte_data_flat_o[8*1 +: 8])
    );

    tiny_network_layers_3_3_3_mortality_serial32_parent_clean u_net2 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick_i[2]),
        .state_reset_i(state_reset_i[2]),
        .x_obs_valid_i(x_obs_valid_i[2]),
        .x_obs_index_i(x_obs_index_flat_i[2*2 +: 2]),
        .x_obs_data_i(x_obs_data_flat_i[32*2 +: 32]),
        .x_set_en_vec(x_set_en_flat_i[3*2 +: 3]),
        .busy_o(busy_o[2]),
        .done_o(done_o[2]),
        .x_top_valid_o(x_top_valid_o[2]),
        .x_top_index_o(x_top_index_flat_o[2*2 +: 2]),
        .x_top_byte_sel_o(x_top_byte_sel_flat_o[2*2 +: 2]),
        .x_top_byte_data_o(x_top_byte_data_flat_o[8*2 +: 8])
    );

    tiny_network_layers_3_3_3_mortality_serial32_parent_clean u_net3 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick_i[3]),
        .state_reset_i(state_reset_i[3]),
        .x_obs_valid_i(x_obs_valid_i[3]),
        .x_obs_index_i(x_obs_index_flat_i[2*3 +: 2]),
        .x_obs_data_i(x_obs_data_flat_i[32*3 +: 32]),
        .x_set_en_vec(x_set_en_flat_i[3*3 +: 3]),
        .busy_o(busy_o[3]),
        .done_o(done_o[3]),
        .x_top_valid_o(x_top_valid_o[3]),
        .x_top_index_o(x_top_index_flat_o[2*3 +: 2]),
        .x_top_byte_sel_o(x_top_byte_sel_flat_o[2*3 +: 2]),
        .x_top_byte_data_o(x_top_byte_data_flat_o[8*3 +: 8])
    );

    tiny_network_layers_3_3_3_mortality_serial32_parent_clean u_net4 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick_i[4]),
        .state_reset_i(state_reset_i[4]),
        .x_obs_valid_i(x_obs_valid_i[4]),
        .x_obs_index_i(x_obs_index_flat_i[2*4 +: 2]),
        .x_obs_data_i(x_obs_data_flat_i[32*4 +: 32]),
        .x_set_en_vec(x_set_en_flat_i[3*4 +: 3]),
        .busy_o(busy_o[4]),
        .done_o(done_o[4]),
        .x_top_valid_o(x_top_valid_o[4]),
        .x_top_index_o(x_top_index_flat_o[2*4 +: 2]),
        .x_top_byte_sel_o(x_top_byte_sel_flat_o[2*4 +: 2]),
        .x_top_byte_data_o(x_top_byte_data_flat_o[8*4 +: 8])
    );
endmodule
