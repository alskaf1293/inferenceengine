
module lite_nosat_core_n4_m2_area_top (
    input logic clk, rst_n, start_tick, state_reset_i, x_set_en,
    input logic signed [13:0] alpha_q, gamma_q, x_obs_q,
    input logic signed [13:0] theta0, theta1, theta2, theta3,
    input logic signed [13:0] x0, x1, x2, x3,
    input logic signed [13:0] back0, back1,
    output logic busy_o, done_o, back_vec_valid_o,
    output logic signed [13:0] x_i_q,
    output logic signed [13:0] back_vec0, back_vec1, back_vec2, back_vec3
);
  logic signed [13:0] theta [4];
  logic signed [13:0] x_vec [4];
  logic signed [13:0] back_in [2];
  logic signed [13:0] back_vec [4];
  assign theta[0] = theta0; assign theta[1] = theta1; assign theta[2] = theta2; assign theta[3] = theta3;
  assign x_vec[0] = x0; assign x_vec[1] = x1; assign x_vec[2] = x2; assign x_vec[3] = x3;
  assign back_in[0] = back0; assign back_in[1] = back1;
  assign back_vec0 = back_vec[0]; assign back_vec1 = back_vec[1]; assign back_vec2 = back_vec[2]; assign back_vec3 = back_vec[3];
  neuron_core_single_back_q4_10_lite #(.N(4), .M(2), .ACT_KIND(0), .SATURATING(1'b0)) dut (
    .clk(clk), .rst_n(rst_n), .theta_preset_q(theta), .start_tick(start_tick),
    .state_reset_i(state_reset_i), .busy_o(busy_o), .done_o(done_o),
    .alpha_q(alpha_q), .gamma_q(gamma_q), .x_set_en(x_set_en), .x_obs_q(x_obs_q),
    .x_vec_q(x_vec), .back_in_q(back_in), .x_i_q(x_i_q),
    .back_vec_valid_o(back_vec_valid_o), .back_vec_q(back_vec)
  );
endmodule
