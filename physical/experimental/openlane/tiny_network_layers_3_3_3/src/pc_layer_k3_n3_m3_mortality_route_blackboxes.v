(* blackbox *)
module pc_layer_k3_n3_m3_mortality_l0_route (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [2:0] x_set_en_vec,
    input wire [95:0] x_obs_flat,
    input wire [95:0] x_up_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [95:0] x_state_flat,
    output wire [287:0] back_matrix_kn_flat
);
endmodule

(* blackbox *)
module pc_layer_k3_n3_m3_mortality_l1_route (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [2:0] x_set_en_vec,
    input wire [95:0] x_obs_flat,
    input wire [95:0] x_up_flat,
    input wire [287:0] back_from_down_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [95:0] x_state_flat,
    output wire [287:0] back_matrix_kn_flat
);
endmodule

(* blackbox *)
module pc_layer_k3_n3_m3_mortality_l2_route (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [2:0] x_set_en_vec,
    input wire [95:0] x_obs_flat,
    input wire [287:0] back_from_down_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [95:0] x_state_flat
);
endmodule

(* blackbox *)
module pc_layer_k3_n3_m3_mortality_l1_min_route (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [95:0] x_up_flat,
    input wire [287:0] back_from_down_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [95:0] x_state_flat,
    output wire [287:0] back_matrix_kn_flat
);
endmodule

(* blackbox *)
module pc_layer_k3_n3_m3_mortality_l2_min_route (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire [287:0] back_from_down_flat,
    output wire busy_o,
    output wire done_o,
    output wire back_up_valid_o,
    output wire [95:0] x_state_flat
);
endmodule
