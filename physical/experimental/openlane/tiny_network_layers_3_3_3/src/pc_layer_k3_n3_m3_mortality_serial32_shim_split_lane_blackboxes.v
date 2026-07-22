(* blackbox *)
module pc_layer_k3_n3_m3_mortality_serial32_shim_l0 (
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
    output wire busy_o,
    output wire done_o,
    output wire back_valid_o,
    output wire [4:0] back_index_o,
    output wire [31:0] back_data_o
);
endmodule

(* blackbox *)
module pc_layer_k3_n3_m3_mortality_serial32_shim_l1 (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire x_up_valid_i,
    input wire [1:0] x_up_index_i,
    input wire [31:0] x_up_data_i,
    input wire back_valid_i,
    input wire [4:0] back_index_i,
    input wire [31:0] back_data_i,
    output wire busy_o,
    output wire done_o,
    output wire x_state_valid_o,
    output wire [1:0] x_state_index_o,
    output wire [31:0] x_state_data_o,
    output wire back_valid_o,
    output wire [4:0] back_index_o,
    output wire [31:0] back_data_o
);
endmodule

(* blackbox *)
module pc_layer_k3_n3_m3_mortality_serial32_shim_l2 (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire back_valid_i,
    input wire [4:0] back_index_i,
    input wire [31:0] back_data_i,
    output wire busy_o,
    output wire done_o,
    output wire x_state_valid_o,
    output wire [1:0] x_state_index_o,
    output wire [31:0] x_state_data_o
);
endmodule

(* blackbox *)
module pc_serial32_x_lane_slice (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire x_valid_i,
    input wire [1:0] x_index_i,
    input wire [31:0] x_data_i,
    output wire x_valid_o,
    output wire [1:0] x_index_o,
    output wire [31:0] x_data_o
);
endmodule

(* blackbox *)
module pc_serial32_back_lane_slice (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire back_valid_i,
    input wire [4:0] back_index_i,
    input wire [31:0] back_data_i,
    output wire back_valid_o,
    output wire [4:0] back_index_o,
    output wire [31:0] back_data_o
);
endmodule
