`timescale 1ns/1ps

module tb_q4_12_neuron_smoke;
  import q4_12_pkg::*;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic start_tick = 1'b0;
  logic state_reset_i = 1'b0;
  logic busy_o;
  logic done_o;
  logic back_valid;
  logic back_seen = 1'b0;
  logic signed [15:0] theta [2];
  logic signed [15:0] x_vec [2];
  logic signed [15:0] back_in [1];
  logic signed [15:0] x_i;
  logic signed [15:0] back_vec [2];

  always #5 clk = ~clk;

  neuron_core_single_back_q4_12 #(
    .ACT_KIND(0),
    .N(2),
    .M(1),
    .X_I_INIT_Q(16'sd4)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .theta_preset_q(theta),
    .start_tick(start_tick),
    .state_reset_i(state_reset_i),
    .busy_o(busy_o),
    .done_o(done_o),
    .alpha_q(16'sd205), // round(0.05 * 4096)
    .gamma_q(16'sd410), // round(0.1 * 4096)
    .x_set_en(1'b0),
    .x_obs_q(Q_ZERO),
    .x_vec_q(x_vec),
    .back_in_q(back_in),
    .x_i_q(x_i),
    .back_vec_valid_o(back_valid),
    .back_vec_q(back_vec)
  );

  initial begin
    theta[0] = 16'sd1024;  // 0.25
    theta[1] = -16'sd1638; // -0.4
    x_vec[0] = 16'sd2048;  // 0.5
    x_vec[1] = -16'sd1024; // -0.25
    back_in[0] = Q_ZERO;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;
    repeat (2) @(posedge clk);
    @(negedge clk);
    start_tick = 1'b1;
    @(negedge clk);
    start_tick = 1'b0;

    repeat (80) begin
      @(posedge clk);
      if (back_valid) back_seen = 1'b1;
      if (done_o) begin
        if (!back_seen) $fatal(1, "back_valid was never asserted");
        $display("PASS tb_q4_12_neuron_smoke x_i=%0d back0=%0d back1=%0d", x_i, back_vec[0], back_vec[1]);
        $finish;
      end
    end
    $fatal(1, "Q4.12 neuron did not complete");
  end
endmodule
