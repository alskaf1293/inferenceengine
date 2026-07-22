module pc_layer_grid_k3 (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [31:0] alpha_ieee,
    input wire [31:0] gamma_ieee,
    input wire [2:0] x_set_en_vec,
    input wire [95:0] x_obs_flat,
    input wire [95:0] x_vec_ieee,
    input wire [287:0] back_from_down_flat,
    input wire [287:0] theta_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [95:0] x_state_flat,
    output wire [287:0] back_matrix_flat
);
    wire [2:0] busy_vec;
    wire [2:0] done_vec;
    wire [2:0] back_valid_vec;

    assign busy_o = |busy_vec;
    assign done_o = &done_vec;
    assign back_up_valid_o = &back_valid_vec;

    neuron_core_single_back_n3m3 u_core0 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee),
        .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[0]),
        .x_obs_ieee(x_obs_flat[31:0]),
        .x_vec_ieee(x_vec_ieee),
        .back_in_ieee(back_from_down_flat[95:0]),
        .theta_preset_ieee(theta_flat[95:0]),
        .busy_o(busy_vec[0]),
        .done_o(done_vec[0]),
        .x_i_ieee(x_state_flat[31:0]),
        .back_vec_valid_o(back_valid_vec[0]),
        .back_vec_ieee(back_matrix_flat[95:0])
    );

    neuron_core_single_back_n3m3 u_core1 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee),
        .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[1]),
        .x_obs_ieee(x_obs_flat[63:32]),
        .x_vec_ieee(x_vec_ieee),
        .back_in_ieee(back_from_down_flat[191:96]),
        .theta_preset_ieee(theta_flat[191:96]),
        .busy_o(busy_vec[1]),
        .done_o(done_vec[1]),
        .x_i_ieee(x_state_flat[63:32]),
        .back_vec_valid_o(back_valid_vec[1]),
        .back_vec_ieee(back_matrix_flat[191:96])
    );

    neuron_core_single_back_n3m3 u_core2 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee),
        .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[2]),
        .x_obs_ieee(x_obs_flat[95:64]),
        .x_vec_ieee(x_vec_ieee),
        .back_in_ieee(back_from_down_flat[287:192]),
        .theta_preset_ieee(theta_flat[287:192]),
        .busy_o(busy_vec[2]),
        .done_o(done_vec[2]),
        .x_i_ieee(x_state_flat[95:64]),
        .back_vec_valid_o(back_valid_vec[2]),
        .back_vec_ieee(back_matrix_flat[287:192])
    );
endmodule
