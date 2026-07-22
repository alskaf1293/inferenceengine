module neuron_core_single_back_n3m3_mortality (
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    output wire busy_o,
    output wire done_o,
    input wire x_set_en,
    input wire [31:0] x_obs_ieee,
    input wire [95:0] x_vec_ieee,
    input wire [95:0] back_in_ieee,
    output wire [31:0] x_i_ieee,
    output wire back_vec_valid_o,
    output wire [95:0] back_vec_ieee
);
    localparam [95:0] THETA_INIT_IEEE = {
        32'hBBC49BA6, // -0.006
        32'hBBE56042, // -0.007
        32'hBC03126F  // -0.008
    };

    neuron_core_single_back #(
        .N(3),
        .M(3)
    ) u_core (
        .clk(clk),
        .rst_n(rst_n),
        .theta_preset_ieee(THETA_INIT_IEEE),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .busy_o(busy_o),
        .done_o(done_o),
        .alpha_ieee(32'h3D4CCCCD),
        .gamma_ieee(32'h3DCCCCCD),
        .x_set_en(x_set_en),
        .x_obs_ieee(x_obs_ieee),
        .x_vec_ieee(x_vec_ieee),
        .back_in_ieee(back_in_ieee),
        .x_i_ieee(x_i_ieee),
        .back_vec_valid_o(back_vec_valid_o),
        .back_vec_ieee(back_vec_ieee)
    );
endmodule

module neuron_core_single_back_n3m3_hidden_mortality (
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    output wire busy_o,
    output wire done_o,
    input wire [95:0] x_vec_ieee,
    input wire [95:0] back_in_ieee,
    output wire [31:0] x_i_ieee,
    output wire back_vec_valid_o,
    output wire [95:0] back_vec_ieee
);
    neuron_core_single_back_n3m3_mortality u_neuron (
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .busy_o(busy_o),
        .done_o(done_o),
        .x_set_en(1'b0),
        .x_obs_ieee(32'h00000000),
        .x_vec_ieee(x_vec_ieee),
        .back_in_ieee(back_in_ieee),
        .x_i_ieee(x_i_ieee),
        .back_vec_valid_o(back_vec_valid_o),
        .back_vec_ieee(back_vec_ieee)
    );
endmodule
