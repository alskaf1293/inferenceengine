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
