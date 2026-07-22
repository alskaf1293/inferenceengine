module pc_layer_k3_n3_m3_mortality_serial32_wrapper (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [2:0] x_set_en_vec,
    input wire x_obs_valid_i,
    input wire [1:0] x_obs_index_i,
    input wire [31:0] x_obs_data_i,
    input wire x_up_valid_i,
    input wire [1:0] x_up_index_i,
    input wire [31:0] x_up_data_i,
    input wire back_valid_i,
    input wire [4:0] back_index_i,
    input wire [31:0] back_data_i,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output reg x_state_valid_o,
    output reg [1:0] x_state_index_o,
    output reg [31:0] x_state_data_o,
    output reg back_valid_o,
    output reg [4:0] back_index_o,
    output reg [31:0] back_data_o
);
    reg [95:0] x_obs_flat;
    reg [95:0] x_up_flat;
    reg [287:0] back_from_down_flat;

    wire [95:0] x_state_flat;
    wire [287:0] back_matrix_kn_flat;
    wire [287:0] back_matrix_nk_flat;

    reg [1:0] x_emit_idx;
    reg [4:0] back_emit_idx;
    reg emitting_x;
    reg emitting_back;
    reg done_q;
    wire done_rise = done_o & ~done_q;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_obs_flat <= 96'b0;
            x_up_flat <= 96'b0;
            back_from_down_flat <= 288'b0;
        end else begin
            if (x_obs_valid_i && x_obs_index_i < 2'd3) begin
                x_obs_flat[x_obs_index_i * 32 +: 32] <= x_obs_data_i;
            end
            if (x_up_valid_i && x_up_index_i < 2'd3) begin
                x_up_flat[x_up_index_i * 32 +: 32] <= x_up_data_i;
            end
            if (back_valid_i && back_index_i < 5'd9) begin
                back_from_down_flat[back_index_i * 32 +: 32] <= back_data_i;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_q <= 1'b0;
        end else begin
            done_q <= done_o;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            emitting_x <= 1'b0;
            x_emit_idx <= 2'b0;
            x_state_valid_o <= 1'b0;
            x_state_index_o <= 2'b0;
            x_state_data_o <= 32'b0;
        end else begin
            x_state_valid_o <= 1'b0;
            if (done_rise) begin
                emitting_x <= 1'b1;
                x_emit_idx <= 2'b0;
            end else if (emitting_x) begin
                x_state_valid_o <= 1'b1;
                x_state_index_o <= x_emit_idx;
                x_state_data_o <= x_state_flat[x_emit_idx * 32 +: 32];
                if (x_emit_idx == 2'd2) begin
                    emitting_x <= 1'b0;
                end else begin
                    x_emit_idx <= x_emit_idx + 2'd1;
                end
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            emitting_back <= 1'b0;
            back_emit_idx <= 5'b0;
            back_valid_o <= 1'b0;
            back_index_o <= 5'b0;
            back_data_o <= 32'b0;
        end else begin
            back_valid_o <= 1'b0;
            if (done_rise) begin
                emitting_back <= 1'b1;
                back_emit_idx <= 5'b0;
            end else if (emitting_back) begin
                back_valid_o <= 1'b1;
                back_index_o <= back_emit_idx;
                back_data_o <= back_matrix_kn_flat[back_emit_idx * 32 +: 32];
                if (back_emit_idx == 5'd8) begin
                    emitting_back <= 1'b0;
                end else begin
                    back_emit_idx <= back_emit_idx + 5'd1;
                end
            end
        end
    end

    pc_layer_k3_n3_m3_mortality u_layer (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .x_set_en_vec(x_set_en_vec),
        .x_obs_flat(x_obs_flat),
        .x_up_flat(x_up_flat),
        .back_from_down_flat(back_from_down_flat),
        .busy_o(busy_o),
        .done_o(done_o),
        .back_up_valid_o(back_up_valid_o),
        .x_state_flat(x_state_flat),
        .back_matrix_kn_flat(back_matrix_kn_flat),
        .back_matrix_nk_flat(back_matrix_nk_flat)
    );
endmodule
