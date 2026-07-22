module tiny_aif_5net_3_3_3_hard_top (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_i,
    input wire state_reset_i,
    input wire [2:0] kernel_id_i,
    input wire x_obs_valid_i,
    input wire [1:0] x_obs_index_i,
    input wire [31:0] x_obs_data_i,
    input wire [2:0] x_set_en_vec_i,
    output wire busy_o,
    output wire done_o,
    output wire [2:0] kernel_id_o,
    output wire x_top_valid_o,
    output wire [1:0] x_top_index_o,
    output wire [1:0] x_top_byte_sel_o,
    output wire [7:0] x_top_byte_data_o
);
    wire [4:0] kernel_sel = {
        kernel_id_i == 3'd4,
        kernel_id_i == 3'd3,
        kernel_id_i == 3'd2,
        kernel_id_i == 3'd1,
        kernel_id_i == 3'd0
    };

    wire [4:0] busy_vec;
    wire [4:0] done_vec;
    wire [4:0] top_valid_vec;
    wire [1:0] top_index_vec [0:4];
    wire [1:0] top_byte_sel_vec [0:4];
    wire [7:0] top_byte_data_vec [0:4];

    assign busy_o = |(busy_vec & kernel_sel);
    assign done_o = |(done_vec & kernel_sel);
    assign kernel_id_o = kernel_id_i;

    assign x_top_valid_o = |(top_valid_vec & kernel_sel);
    assign x_top_index_o =
        kernel_sel[0] ? top_index_vec[0] :
        kernel_sel[1] ? top_index_vec[1] :
        kernel_sel[2] ? top_index_vec[2] :
        kernel_sel[3] ? top_index_vec[3] :
                        top_index_vec[4];
    assign x_top_byte_sel_o =
        kernel_sel[0] ? top_byte_sel_vec[0] :
        kernel_sel[1] ? top_byte_sel_vec[1] :
        kernel_sel[2] ? top_byte_sel_vec[2] :
        kernel_sel[3] ? top_byte_sel_vec[3] :
                        top_byte_sel_vec[4];
    assign x_top_byte_data_o =
        kernel_sel[0] ? top_byte_data_vec[0] :
        kernel_sel[1] ? top_byte_data_vec[1] :
        kernel_sel[2] ? top_byte_data_vec[2] :
        kernel_sel[3] ? top_byte_data_vec[3] :
                        top_byte_data_vec[4];

    genvar k;
    generate
        for (k = 0; k < 5; k = k + 1) begin : g_net
            tiny_network_layers_3_3_3_mortality_serial32_parent_clean u_net (
                .VPWR(VPWR),
                .VGND(VGND),
                .clk(clk),
                .rst_n(rst_n),
                .start_tick(start_i & kernel_sel[k]),
                .state_reset_i(state_reset_i & kernel_sel[k]),
                .x_obs_valid_i(x_obs_valid_i & kernel_sel[k]),
                .x_obs_index_i(x_obs_index_i),
                .x_obs_data_i(x_obs_data_i),
                .x_set_en_vec(x_set_en_vec_i & {3{kernel_sel[k]}}),
                .busy_o(busy_vec[k]),
                .done_o(done_vec[k]),
                .x_top_valid_o(top_valid_vec[k]),
                .x_top_index_o(top_index_vec[k]),
                .x_top_byte_sel_o(top_byte_sel_vec[k]),
                .x_top_byte_data_o(top_byte_data_vec[k])
            );
        end
    endgenerate
endmodule
