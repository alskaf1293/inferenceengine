
module core_n8_m1_area_top (
    input logic clk, rst_n, start_tick, state_reset_i, x_set_en,
    input logic signed [13:0] alpha_q, gamma_q, x_obs_q,
    input logic signed [13:0] theta0, theta1, theta2, theta3, theta4, theta5, theta6, theta7,
    input logic signed [13:0] x0, x1, x2, x3, x4, x5, x6, x7,
    input logic signed [13:0] back0,
    output logic busy_o, done_o, back_vec_valid_o,
    output logic signed [13:0] x_i_q,
    output logic signed [13:0] back_vec0, back_vec1, back_vec2, back_vec3,
    output logic signed [13:0] back_vec4, back_vec5, back_vec6, back_vec7
);
  logic signed [13:0] theta [8];
  logic signed [13:0] x_vec [8];
  logic signed [13:0] back_in [1];
  logic signed [13:0] back_vec [8];
  assign theta[0] = theta0; assign theta[1] = theta1; assign theta[2] = theta2; assign theta[3] = theta3;
  assign theta[4] = theta4; assign theta[5] = theta5; assign theta[6] = theta6; assign theta[7] = theta7;
  assign x_vec[0] = x0; assign x_vec[1] = x1; assign x_vec[2] = x2; assign x_vec[3] = x3;
  assign x_vec[4] = x4; assign x_vec[5] = x5; assign x_vec[6] = x6; assign x_vec[7] = x7;
  assign back_in[0] = back0;
  assign back_vec0 = back_vec[0]; assign back_vec1 = back_vec[1]; assign back_vec2 = back_vec[2]; assign back_vec3 = back_vec[3];
  assign back_vec4 = back_vec[4]; assign back_vec5 = back_vec[5]; assign back_vec6 = back_vec[6]; assign back_vec7 = back_vec[7];
  neuron_core_single_back_q4_10 #(.N(8), .M(1), .ACT_KIND(1)) dut (
    .clk(clk), .rst_n(rst_n), .theta_preset_q(theta), .start_tick(start_tick),
    .state_reset_i(state_reset_i), .busy_o(busy_o), .done_o(done_o),
    .alpha_q(alpha_q), .gamma_q(gamma_q), .x_set_en(x_set_en), .x_obs_q(x_obs_q),
    .x_vec_q(x_vec), .back_in_q(back_in), .x_i_q(x_i_q),
    .back_vec_valid_o(back_vec_valid_o), .back_vec_q(back_vec)
  );
endmodule
