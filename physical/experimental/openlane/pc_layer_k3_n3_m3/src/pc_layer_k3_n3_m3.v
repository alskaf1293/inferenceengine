module pc_layer_k3_n3_m3 (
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
    input wire [95:0] x_up_flat,
    input wire [287:0] back_from_down_flat,
    input wire [287:0] theta_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [95:0] x_state_flat,
    output wire [287:0] back_matrix_kn_flat,
    output wire [287:0] back_matrix_nk_flat
);
    wire [2:0] busy_vec;
    wire [2:0] done_vec;
    wire [2:0] back_valid_vec;
    wire [95:0] back_vec_0;
    wire [95:0] back_vec_1;
    wire [95:0] back_vec_2;

    reg start_q;
    wire start_edge = start_tick & ~start_q;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            start_q <= 1'b0;
        end else begin
            start_q <= start_tick;
        end
    end

    reg [2:0] done_latched;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_latched <= 3'b000;
        end else if (start_edge) begin
            done_latched <= 3'b000;
        end else begin
            done_latched <= done_latched | done_vec;
        end
    end

    reg done_all_q;
    wire done_all_now = &done_latched;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_all_q <= 1'b0;
        end else begin
            done_all_q <= done_all_now;
        end
    end

    reg [2:0] back_valid_latched;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            back_valid_latched <= 3'b000;
        end else if (start_edge) begin
            back_valid_latched <= 3'b000;
        end else begin
            back_valid_latched <= back_valid_latched | back_valid_vec;
        end
    end

    assign busy_o = |busy_vec;
    assign done_o = done_all_now & ~done_all_q;
    assign back_up_valid_o = &back_valid_latched;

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
        .x_vec_ieee(x_up_flat),
        .back_in_ieee({
            back_from_down_flat[223:192],
            back_from_down_flat[127:96],
            back_from_down_flat[31:0]
        }),
        .theta_preset_ieee(theta_flat[95:0]),
        .busy_o(busy_vec[0]),
        .done_o(done_vec[0]),
        .x_i_ieee(x_state_flat[31:0]),
        .back_vec_valid_o(back_valid_vec[0]),
        .back_vec_ieee(back_vec_0)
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
        .x_vec_ieee(x_up_flat),
        .back_in_ieee({
            back_from_down_flat[255:224],
            back_from_down_flat[159:128],
            back_from_down_flat[63:32]
        }),
        .theta_preset_ieee(theta_flat[191:96]),
        .busy_o(busy_vec[1]),
        .done_o(done_vec[1]),
        .x_i_ieee(x_state_flat[63:32]),
        .back_vec_valid_o(back_valid_vec[1]),
        .back_vec_ieee(back_vec_1)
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
        .x_vec_ieee(x_up_flat),
        .back_in_ieee({
            back_from_down_flat[287:256],
            back_from_down_flat[191:160],
            back_from_down_flat[95:64]
        }),
        .theta_preset_ieee(theta_flat[287:192]),
        .busy_o(busy_vec[2]),
        .done_o(done_vec[2]),
        .x_i_ieee(x_state_flat[95:64]),
        .back_vec_valid_o(back_valid_vec[2]),
        .back_vec_ieee(back_vec_2)
    );

    assign back_matrix_kn_flat[95:0] = back_vec_0;
    assign back_matrix_kn_flat[191:96] = back_vec_1;
    assign back_matrix_kn_flat[287:192] = back_vec_2;

    assign back_matrix_nk_flat[31:0] = back_vec_0[31:0];
    assign back_matrix_nk_flat[63:32] = back_vec_1[31:0];
    assign back_matrix_nk_flat[95:64] = back_vec_2[31:0];
    assign back_matrix_nk_flat[127:96] = back_vec_0[63:32];
    assign back_matrix_nk_flat[159:128] = back_vec_1[63:32];
    assign back_matrix_nk_flat[191:160] = back_vec_2[63:32];
    assign back_matrix_nk_flat[223:192] = back_vec_0[95:64];
    assign back_matrix_nk_flat[255:224] = back_vec_1[95:64];
    assign back_matrix_nk_flat[287:256] = back_vec_2[95:64];
endmodule
