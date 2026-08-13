`timescale 1ns/1ps

module tb_cartpole_value_l1_generic_tile_q4_10_trace;
  import q4_10_pkg::*;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic enable = 1'b0;
  logic sensory_valid = 1'b0;
  logic [1:0] sensory_addr = 2'd0;
  logic signed [13:0] sensory_q = Q_ZERO;
  logic back_valid = 1'b0;
  logic [0:0] back_addr = 1'd0;
  logic signed [13:0] back_q = Q_ZERO;
  logic tile_busy;
  logic tile_tick;
  logic [2:0] active_neuron;
  logic signed [13:0] action_q;
  logic action_valid;
  logic [1:0] debug_x_addr = 2'd0;
  logic [0:0] debug_back_addr = 1'd0;
  logic [1:0] debug_backvec_addr = 2'd0;
  logic signed [13:0] debug_x_q;
  logic signed [13:0] debug_back_q;
  logic signed [13:0] debug_backvec_q;
  int ticks_seen = 0;

  always #5 clk = ~clk;

  cartpole_value_l1_tile_q4_10 dut (
    .clk(clk),
    .rst_n(rst_n),
    .enable_i(enable),
    .state_reset_i(1'b0),
    .alpha_q(14'sd51),
    .gamma_q(14'sd102),
    .sensory_valid_i(sensory_valid),
    .sensory_addr_i(sensory_addr),
    .sensory_q_i(sensory_q),
    .back_valid_i(back_valid),
    .back_addr_i(back_addr),
    .back_q_i(back_q),
    .clamp_valid_i(1'b0),
    .clamp_addr_i(3'd0),
    .clamp_q_i(Q_ZERO),
    .tile_busy_o(tile_busy),
    .tile_tick_o(tile_tick),
    .active_neuron_o(active_neuron),
    .action_q_o(action_q),
    .action_valid_o(action_valid),
    .debug_read_en_i(1'b1),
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

    repeat (1800) begin
      @(posedge clk);
      #1;
      if (tile_tick) begin
        ticks_seen++;
        debug_x_addr = 2'd0;
        debug_backvec_addr = 2'd0;
        #1;
        $display("GENERIC_TRACE tick=%0d action=%0d x0=%0d backvec0=%0d busy=%0b active=%0d",
                 ticks_seen, action_q, debug_x_q, debug_backvec_q, tile_busy, active_neuron);
        if (ticks_seen == 5) $finish;
      end
    end
    $fatal(1, "generic tile did not complete five ticks");
  end
endmodule
