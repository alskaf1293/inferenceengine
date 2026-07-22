(* blackbox *)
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
endmodule
