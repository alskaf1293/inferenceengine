(* blackbox *)
module neuron_core_single_back_n3m3_mortality (
    input wire VGND,
    input wire VPWR,
    output wire back_vec_valid_o,
    output wire busy_o,
    input wire clk,
    output wire done_o,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire x_set_en,
    input wire [95:0] back_in_ieee,
    output wire [95:0] back_vec_ieee,
    output wire [31:0] x_i_ieee,
    input wire [31:0] x_obs_ieee,
    input wire [95:0] x_vec_ieee
);
endmodule
