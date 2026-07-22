module tiny_network_2_3_2 (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [31:0] alpha_ieee,
    input wire [31:0] gamma_ieee,
    input wire [6:0] x_set_en_vec,
    input wire [223:0] x_obs_flat,
    input wire [671:0] theta_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [223:0] x_state_flat
);
    wire [6:0] busy_vec;
    wire [6:0] done_vec;
    wire [6:0] back_valid_vec;

    wire [31:0] x_l0_0;
    wire [31:0] x_l0_1;
    wire [31:0] x_l1_0;
    wire [31:0] x_l1_1;
    wire [31:0] x_l1_2;
    wire [31:0] x_l2_0;
    wire [31:0] x_l2_1;

    wire [95:0] back_l0_0;
    wire [95:0] back_l0_1;
    wire [95:0] back_l1_0;
    wire [95:0] back_l1_1;
    wire [95:0] back_l1_2;
    wire [95:0] back_l2_0;
    wire [95:0] back_l2_1;

    reg start_q;
    wire start_edge = start_tick & ~start_q;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) start_q <= 1'b0;
        else start_q <= start_tick;
    end

    reg [6:0] done_latched;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) done_latched <= 7'b0;
        else if (start_edge) done_latched <= 7'b0;
        else done_latched <= done_latched | done_vec;
    end

    reg done_all_q;
    wire done_all_now = &done_latched;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) done_all_q <= 1'b0;
        else done_all_q <= done_all_now;
    end

    reg [6:0] back_valid_latched;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) back_valid_latched <= 7'b0;
        else if (start_edge) back_valid_latched <= 7'b0;
        else back_valid_latched <= back_valid_latched | back_valid_vec;
    end

    assign busy_o = |busy_vec;
    assign done_o = done_all_now & ~done_all_q;
    assign back_up_valid_o = &back_valid_latched;

    assign x_state_flat[31:0] = x_l0_0;
    assign x_state_flat[63:32] = x_l0_1;
    assign x_state_flat[95:64] = x_l1_0;
    assign x_state_flat[127:96] = x_l1_1;
    assign x_state_flat[159:128] = x_l1_2;
    assign x_state_flat[191:160] = x_l2_0;
    assign x_state_flat[223:192] = x_l2_1;

    wire [95:0] x_up_l0 = {x_l1_2, x_l1_1, x_l1_0};
    wire [95:0] x_up_l1 = {32'h0000_0000, x_l2_1, x_l2_0};
    wire [95:0] x_up_l2 = 96'h0;

    wire [95:0] back_zero = 96'h0;
    wire [95:0] back_l1_0_in = {32'h0000_0000, back_l0_1[31:0], back_l0_0[31:0]};
    wire [95:0] back_l1_1_in = {32'h0000_0000, back_l0_1[63:32], back_l0_0[63:32]};
    wire [95:0] back_l1_2_in = {32'h0000_0000, back_l0_1[95:64], back_l0_0[95:64]};
    wire [95:0] back_l2_0_in = {back_l1_2[31:0], back_l1_1[31:0], back_l1_0[31:0]};
    wire [95:0] back_l2_1_in = {back_l1_2[63:32], back_l1_1[63:32], back_l1_0[63:32]};

    neuron_core_single_back_n3m3 u_l0_n0 (
        .VPWR(VPWR), .VGND(VGND), .clk(clk), .rst_n(rst_n),
        .start_tick(start_tick), .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee), .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[0]), .x_obs_ieee(x_obs_flat[31:0]),
        .x_vec_ieee(x_up_l0), .back_in_ieee(back_zero),
        .theta_preset_ieee(theta_flat[95:0]),
        .busy_o(busy_vec[0]), .done_o(done_vec[0]),
        .x_i_ieee(x_l0_0), .back_vec_valid_o(back_valid_vec[0]),
        .back_vec_ieee(back_l0_0)
    );

    neuron_core_single_back_n3m3 u_l0_n1 (
        .VPWR(VPWR), .VGND(VGND), .clk(clk), .rst_n(rst_n),
        .start_tick(start_tick), .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee), .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[1]), .x_obs_ieee(x_obs_flat[63:32]),
        .x_vec_ieee(x_up_l0), .back_in_ieee(back_zero),
        .theta_preset_ieee(theta_flat[191:96]),
        .busy_o(busy_vec[1]), .done_o(done_vec[1]),
        .x_i_ieee(x_l0_1), .back_vec_valid_o(back_valid_vec[1]),
        .back_vec_ieee(back_l0_1)
    );

    neuron_core_single_back_n3m3 u_l1_n0 (
        .VPWR(VPWR), .VGND(VGND), .clk(clk), .rst_n(rst_n),
        .start_tick(start_tick), .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee), .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[2]), .x_obs_ieee(x_obs_flat[95:64]),
        .x_vec_ieee(x_up_l1), .back_in_ieee(back_l1_0_in),
        .theta_preset_ieee(theta_flat[287:192]),
        .busy_o(busy_vec[2]), .done_o(done_vec[2]),
        .x_i_ieee(x_l1_0), .back_vec_valid_o(back_valid_vec[2]),
        .back_vec_ieee(back_l1_0)
    );

    neuron_core_single_back_n3m3 u_l1_n1 (
        .VPWR(VPWR), .VGND(VGND), .clk(clk), .rst_n(rst_n),
        .start_tick(start_tick), .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee), .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[3]), .x_obs_ieee(x_obs_flat[127:96]),
        .x_vec_ieee(x_up_l1), .back_in_ieee(back_l1_1_in),
        .theta_preset_ieee(theta_flat[383:288]),
        .busy_o(busy_vec[3]), .done_o(done_vec[3]),
        .x_i_ieee(x_l1_1), .back_vec_valid_o(back_valid_vec[3]),
        .back_vec_ieee(back_l1_1)
    );

    neuron_core_single_back_n3m3 u_l1_n2 (
        .VPWR(VPWR), .VGND(VGND), .clk(clk), .rst_n(rst_n),
        .start_tick(start_tick), .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee), .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[4]), .x_obs_ieee(x_obs_flat[159:128]),
        .x_vec_ieee(x_up_l1), .back_in_ieee(back_l1_2_in),
        .theta_preset_ieee(theta_flat[479:384]),
        .busy_o(busy_vec[4]), .done_o(done_vec[4]),
        .x_i_ieee(x_l1_2), .back_vec_valid_o(back_valid_vec[4]),
        .back_vec_ieee(back_l1_2)
    );

    neuron_core_single_back_n3m3 u_l2_n0 (
        .VPWR(VPWR), .VGND(VGND), .clk(clk), .rst_n(rst_n),
        .start_tick(start_tick), .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee), .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[5]), .x_obs_ieee(x_obs_flat[191:160]),
        .x_vec_ieee(x_up_l2), .back_in_ieee(back_l2_0_in),
        .theta_preset_ieee(theta_flat[575:480]),
        .busy_o(busy_vec[5]), .done_o(done_vec[5]),
        .x_i_ieee(x_l2_0), .back_vec_valid_o(back_valid_vec[5]),
        .back_vec_ieee(back_l2_0)
    );

    neuron_core_single_back_n3m3 u_l2_n1 (
        .VPWR(VPWR), .VGND(VGND), .clk(clk), .rst_n(rst_n),
        .start_tick(start_tick), .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee), .gamma_ieee(gamma_ieee),
        .x_set_en(x_set_en_vec[6]), .x_obs_ieee(x_obs_flat[223:192]),
        .x_vec_ieee(x_up_l2), .back_in_ieee(back_l2_1_in),
        .theta_preset_ieee(theta_flat[671:576]),
        .busy_o(busy_vec[6]), .done_o(done_vec[6]),
        .x_i_ieee(x_l2_1), .back_vec_valid_o(back_valid_vec[6]),
        .back_vec_ieee(back_l2_1)
    );
endmodule
