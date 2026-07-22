(* blackbox *)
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
endmodule
