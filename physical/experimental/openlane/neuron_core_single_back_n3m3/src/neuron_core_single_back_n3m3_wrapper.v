module neuron_core_single_back_n3m3 (
    input wire clk,
    input wire rst_n,
    input wire [95:0] theta_preset_ieee,
    input wire start_tick,
    input wire state_reset_i,
    output wire busy_o,
    output wire done_o,
    input wire [31:0] alpha_ieee,
    input wire [31:0] gamma_ieee,
    input wire x_set_en,
    input wire [31:0] x_obs_ieee,
    input wire [95:0] x_vec_ieee,
    input wire [95:0] back_in_ieee,
    output wire [31:0] x_i_ieee,
    output wire back_vec_valid_o,
    output wire [95:0] back_vec_ieee
);
    neuron_core_single_back #(
        .N(3),
        .M(3)
    ) u_core (
        .clk(clk),
        .rst_n(rst_n),
        .theta_preset_ieee(theta_preset_ieee),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .busy_o(busy_o),
        .done_o(done_o),
        .alpha_ieee(alpha_ieee),
        .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en),
        .x_obs_ieee(x_obs_ieee),
        .x_vec_ieee(x_vec_ieee),
        .back_in_ieee(back_in_ieee),
        .x_i_ieee(x_i_ieee),
        .back_vec_valid_o(back_vec_valid_o),
        .back_vec_ieee(back_vec_ieee)
    );
endmodule
