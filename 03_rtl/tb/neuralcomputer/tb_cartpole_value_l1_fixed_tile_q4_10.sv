`timescale 1ns/1ps

module tb_cartpole_value_l1_fixed_tile_q4_10;
  import q4_10_pkg::*;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic enable = 1'b0;
  logic state_reset = 1'b0;

  logic sensory_valid = 1'b0;
  logic [1:0] sensory_addr = 2'd0;
  logic signed [13:0] sensory_q = Q_ZERO;

  logic back_valid = 1'b0;
  logic [0:0] back_addr = 1'd0;
  logic signed [13:0] back_q = Q_ZERO;

  logic clamp_valid = 1'b0;
  logic [2:0] clamp_addr = 3'd0;
  logic signed [13:0] clamp_q = Q_ZERO;

  logic tile_busy;
  logic tile_tick;
  logic [2:0] active_neuron;
  logic signed [13:0] action_q;
  logic action_valid;

  logic debug_read_en = 1'b1;
  logic [1:0] debug_x_addr = 2'd0;
  logic [0:0] debug_back_addr = 1'd0;
  logic [1:0] debug_backvec_addr = 2'd0;
  logic signed [13:0] debug_x_q;
  logic signed [13:0] debug_back_q;
  logic signed [13:0] debug_backvec_q;

  logic signed [13:0] exp_action [1:5];
  logic signed [13:0] exp_x0 [1:5];
  logic signed [13:0] exp_backvec0 [1:5];
  int ticks_seen = 0;

  always #5 clk = ~clk;

  cartpole_value_l1_fixed_tile_q4_10 dut (
    .clk(clk),
    .rst_n(rst_n),
    .enable_i(enable),
    .state_reset_i(state_reset),
    .alpha_q(14'sd51),
    .gamma_q(14'sd102),
    .sensory_valid_i(sensory_valid),
    .sensory_addr_i(sensory_addr),
    .sensory_q_i(sensory_q),
    .back_valid_i(back_valid),
    .back_addr_i(back_addr),
    .back_q_i(back_q),
    .clamp_valid_i(clamp_valid),
    .clamp_addr_i(clamp_addr),
    .clamp_q_i(clamp_q),
    .tile_busy_o(tile_busy),
    .tile_tick_o(tile_tick),
    .active_neuron_o(active_neuron),
    .action_q_o(action_q),
    .action_valid_o(action_valid),
    .debug_read_en_i(debug_read_en),
    .debug_x_addr_i(debug_x_addr),
    .debug_back_addr_i(debug_back_addr),
    .debug_backvec_addr_i(debug_backvec_addr),
    .debug_x_q_o(debug_x_q),
    .debug_back_q_o(debug_back_q),
    .debug_backvec_q_o(debug_backvec_q)
  );

  task automatic write_sensory(input logic [1:0] addr, input logic signed [13:0] value);
    begin
      @(negedge clk);
      sensory_valid = 1'b1;
      sensory_addr = addr;
      sensory_q = value;
      @(negedge clk);
      sensory_valid = 1'b0;
      sensory_q = Q_ZERO;
    end
  endtask

  task automatic write_back(input logic [0:0] addr, input logic signed [13:0] value);
    begin
      @(negedge clk);
      back_valid = 1'b1;
      back_addr = addr;
      back_q = value;
      @(negedge clk);
      back_valid = 1'b0;
      back_q = Q_ZERO;
    end
  endtask

  initial begin
    exp_action[1] = 14'sd9;
    exp_action[2] = 14'sd17;
    exp_action[3] = 14'sd24;
    exp_action[4] = 14'sd30;
    exp_action[5] = 14'sd36;

    exp_x0[1] = -14'sd7;
    exp_x0[2] = 14'sd4;
    exp_x0[3] = 14'sd13;
    exp_x0[4] = 14'sd21;
    exp_x0[5] = 14'sd28;

    exp_backvec0[1] = 14'sd530;
    exp_backvec0[2] = -14'sd86;
    exp_backvec0[3] = -14'sd48;
    exp_backvec0[4] = -14'sd20;
    exp_backvec0[5] = 14'sd5;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    write_sensory(2'd0, 14'sd256);
    write_sensory(2'd1, 14'sd128);
    write_sensory(2'd2, 14'sd384);
    write_sensory(2'd3, 14'sd512);
    write_back(1'd0, 14'sd64);
    write_back(1'd1, 14'sd32);

    @(negedge clk);
    enable = 1'b1;

    repeat (1400) begin
      @(posedge clk);
      #1;
      if (tile_tick) begin
        ticks_seen++;
        if (!action_valid) $fatal(1, "tile_tick without action_valid");
        if (action_q !== exp_action[ticks_seen]) begin
          $fatal(1, "tick %0d action mismatch got %0d expected %0d", ticks_seen, action_q, exp_action[ticks_seen]);
        end

        debug_x_addr = 2'd0;
        debug_backvec_addr = 2'd0;
        #1;
        if (debug_x_q !== exp_x0[ticks_seen]) begin
          $fatal(1, "tick %0d x0 mismatch got %0d expected %0d", ticks_seen, debug_x_q, exp_x0[ticks_seen]);
        end
        if (debug_backvec_q !== exp_backvec0[ticks_seen]) begin
          $fatal(1, "tick %0d backvec0 mismatch got %0d expected %0d", ticks_seen, debug_backvec_q, exp_backvec0[ticks_seen]);
        end

        if (ticks_seen == 5) begin
          $display("PASS tb_cartpole_value_l1_fixed_tile_q4_10 ticks=%0d action=%0d x0=%0d backvec0=%0d busy=%0b active=%0d",
                   ticks_seen, action_q, debug_x_q, debug_backvec_q, tile_busy, active_neuron);
          $finish;
        end
      end
    end

    $fatal(1, "fixed tile did not complete five dynamics ticks");
  end
endmodule
