(* blackbox *)
module pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean (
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
    input wire x_up_byte_valid_i,
    input wire [1:0] x_up_byte_index_i,
    input wire [1:0] x_up_byte_sel_i,
    input wire [7:0] x_up_byte_data_i,
    output wire busy_o,
    output wire done_o,
    output wire back_byte_valid_o,
    output wire [4:0] back_byte_index_o,
    output wire [1:0] back_byte_sel_o,
    output wire [7:0] back_byte_data_o
);
endmodule

(* blackbox *)
module pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire x_up_byte_valid_i,
    input wire [1:0] x_up_byte_index_i,
    input wire [1:0] x_up_byte_sel_i,
    input wire [7:0] x_up_byte_data_i,
    input wire back_byte_valid_i,
    input wire [4:0] back_byte_index_i,
    input wire [1:0] back_byte_sel_i,
    input wire [7:0] back_byte_data_i,
    output wire busy_o,
    output wire done_o,
    output wire x_state_byte_valid_o,
    output wire [1:0] x_state_byte_index_o,
    output wire [1:0] x_state_byte_sel_o,
    output wire [7:0] x_state_byte_data_o,
    output wire back_byte_valid_o,
    output wire [4:0] back_byte_index_o,
    output wire [1:0] back_byte_sel_o,
    output wire [7:0] back_byte_data_o
);
endmodule

(* blackbox *)
module pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire back_byte_valid_i,
    input wire [4:0] back_byte_index_i,
    input wire [1:0] back_byte_sel_i,
    input wire [7:0] back_byte_data_i,
    output wire busy_o,
    output wire done_o,
    output wire x_state_byte_valid_o,
    output wire [1:0] x_state_byte_index_o,
    output wire [1:0] x_state_byte_sel_o,
    output wire [7:0] x_state_byte_data_o
);
endmodule
