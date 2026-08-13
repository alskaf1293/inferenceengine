`timescale 1ns/1ps
`default_nettype none

module tb_q4_10_lite_equiv;
  import q4_10_pkg::*;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic start_tick = 1'b0;
  logic state_reset_i = 1'b0;
  logic signed [13:0] theta [4];
  logic signed [13:0] x_vec [4];
  logic signed [13:0] back_in [2];
  logic signed [13:0] x_ref;
  logic signed [13:0] x_lite;
  logic signed [13:0] back_ref [4];
  logic signed [13:0] back_lite [4];
  logic busy_ref, done_ref, valid_ref;
  logic busy_lite, done_lite, valid_lite;

  always #5 clk = ~clk;

  neuron_core_single_back_q4_10 #(
    .ACT_KIND(0),
    .N(4),
    .M(2),
    .X_I_INIT_Q(14'sd20)
  ) ref_core (
    .clk(clk),
    .rst_n(rst_n),
    .theta_preset_q(theta),
    .start_tick(start_tick),
    .state_reset_i(state_reset_i),
    .busy_o(busy_ref),
    .done_o(done_ref),
    .alpha_q(14'sd51),
    .gamma_q(14'sd102),
    .x_set_en(1'b0),
    .x_obs_q(Q_ZERO),
    .x_vec_q(x_vec),
    .back_in_q(back_in),
    .x_i_q(x_ref),
    .back_vec_valid_o(valid_ref),
    .back_vec_q(back_ref)
  );

  neuron_core_single_back_q4_10_lite #(
    .ACT_KIND(0),
    .N(4),
    .M(2),
    .X_I_INIT_Q(14'sd20)
  ) lite_core (
    .clk(clk),
    .rst_n(rst_n),
    .theta_preset_q(theta),
    .start_tick(start_tick),
    .state_reset_i(state_reset_i),
    .busy_o(busy_lite),
    .done_o(done_lite),
    .alpha_q(14'sd51),
    .gamma_q(14'sd102),
    .x_set_en(1'b0),
    .x_obs_q(Q_ZERO),
    .x_vec_q(x_vec),
    .back_in_q(back_in),
    .x_i_q(x_lite),
    .back_vec_valid_o(valid_lite),
    .back_vec_q(back_lite)
  );

  initial begin
    theta[0] = 14'sd256;
    theta[1] = -14'sd128;
    theta[2] = 14'sd64;
    theta[3] = 14'sd32;
    x_vec[0] = 14'sd128;
    x_vec[1] = -14'sd64;
    x_vec[2] = 14'sd32;
    x_vec[3] = 14'sd16;
    back_in[0] = 14'sd24;
    back_in[1] = -14'sd12;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;
    repeat (2) @(posedge clk);
    @(negedge clk);
    start_tick = 1'b1;
    @(negedge clk);
    start_tick = 1'b0;

    repeat (120) begin
      @(posedge clk);
      if (done_ref || done_lite) begin
        if (!done_ref || !done_lite) $fatal(1, "done mismatch ref=%0b lite=%0b", done_ref, done_lite);
        if (x_ref !== x_lite) $fatal(1, "x mismatch ref=%0d lite=%0d", x_ref, x_lite);
        for (int i = 0; i < 4; i++) begin
          if (back_ref[i] !== back_lite[i]) $fatal(1, "back[%0d] mismatch ref=%0d lite=%0d", i, back_ref[i], back_lite[i]);
        end
        $display("PASS tb_q4_10_lite_equiv x=%0d back0=%0d", x_lite, back_lite[0]);
        $finish;
      end
    end
    $fatal(1, "lite equivalence test timed out");
  end
endmodule

`default_nettype wire
