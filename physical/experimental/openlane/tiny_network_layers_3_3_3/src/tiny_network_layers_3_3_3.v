module tiny_network_layers_3_3_3 (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [31:0] alpha_ieee,
    input wire [31:0] gamma_ieee,
    input wire [8:0] x_set_en_vec,
    input wire [287:0] x_obs_flat,
    input wire [863:0] theta_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [287:0] x_state_flat
);
    wire busy_l0;
    wire busy_l1;
    wire busy_l2;
    wire done_l0;
    wire done_l1;
    wire done_l2;
    wire back_valid_l0;
    wire back_valid_l1;
    wire back_valid_l2;

    wire [95:0] x_l0;
    wire [95:0] x_l1;
    wire [95:0] x_l2;

    wire [287:0] back_kn_l0;
    wire [287:0] back_kn_l1;
    wire [287:0] back_kn_l2;
    wire [287:0] back_nk_l0;
    wire [287:0] back_nk_l1;
    wire [287:0] back_nk_l2;

    wire [95:0] x_up_l0 = x_l1;
    wire [95:0] x_up_l1 = x_l2;
    wire [95:0] x_up_l2 = 96'h0;
    wire [287:0] back_zero = 288'h0;

    reg [2:0] done_latched;
    reg [2:0] back_valid_latched;
    reg start_q;
    reg done_all_q;

    wire start_edge = start_tick & ~start_q;
    wire done_all_now = &done_latched;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            start_q <= 1'b0;
        end else begin
            start_q <= start_tick;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_latched <= 3'b000;
        end else if (start_edge) begin
            done_latched <= 3'b000;
        end else begin
            done_latched <= done_latched | {done_l2, done_l1, done_l0};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            back_valid_latched <= 3'b000;
        end else if (start_edge) begin
            back_valid_latched <= 3'b000;
        end else begin
            back_valid_latched <= back_valid_latched | {back_valid_l2, back_valid_l1, back_valid_l0};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_all_q <= 1'b0;
        end else begin
            done_all_q <= done_all_now;
        end
    end

    assign busy_o = busy_l0 | busy_l1 | busy_l2;
    assign done_o = done_all_now & ~done_all_q;
    assign back_up_valid_o = &back_valid_latched;
    assign x_state_flat = {x_l2, x_l1, x_l0};

    pc_layer_k3_n3_m3 u_layer0 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee),
        .gamma_ieee(gamma_ieee),
        .x_set_en_vec(x_set_en_vec[2:0]),
        .x_obs_flat(x_obs_flat[95:0]),
        .x_up_flat(x_up_l0),
        .back_from_down_flat(back_zero),
        .theta_flat(theta_flat[287:0]),
        .busy_o(busy_l0),
        .done_o(done_l0),
        .back_up_valid_o(back_valid_l0),
        .x_state_flat(x_l0),
        .back_matrix_kn_flat(back_kn_l0),
        .back_matrix_nk_flat(back_nk_l0)
    );

    pc_layer_k3_n3_m3 u_layer1 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee),
        .gamma_ieee(gamma_ieee),
        .x_set_en_vec(x_set_en_vec[5:3]),
        .x_obs_flat(x_obs_flat[191:96]),
        .x_up_flat(x_up_l1),
        .back_from_down_flat(back_kn_l0),
        .theta_flat(theta_flat[575:288]),
        .busy_o(busy_l1),
        .done_o(done_l1),
        .back_up_valid_o(back_valid_l1),
        .x_state_flat(x_l1),
        .back_matrix_kn_flat(back_kn_l1),
        .back_matrix_nk_flat(back_nk_l1)
    );

    pc_layer_k3_n3_m3 u_layer2 (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .alpha_ieee(alpha_ieee),
        .gamma_ieee(gamma_ieee),
        .x_set_en_vec(x_set_en_vec[8:6]),
        .x_obs_flat(x_obs_flat[287:192]),
        .x_up_flat(x_up_l2),
        .back_from_down_flat(back_kn_l1),
        .theta_flat(theta_flat[863:576]),
        .busy_o(busy_l2),
        .done_o(done_l2),
        .back_up_valid_o(back_valid_l2),
        .x_state_flat(x_l2),
        .back_matrix_kn_flat(back_kn_l2),
        .back_matrix_nk_flat(back_nk_l2)
    );
endmodule
