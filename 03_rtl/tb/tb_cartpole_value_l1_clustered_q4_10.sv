`timescale 1ns/1ps
`default_nettype none

module tb_cartpole_value_l1_clustered_q4_10;
  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic enable_i = 1'b0;
  logic state_reset_i = 1'b0;
  logic signed [13:0] alpha_q = 14'sd51;
  logic signed [13:0] gamma_q = 14'sd922;
  logic sensory_valid_i = 1'b0;
  logic [1:0] sensory_addr_i = 2'd0;
  logic signed [13:0] sensory_q_i = 14'sd0;
  logic back_valid_i = 1'b0;
  logic [0:0] back_addr_i = 1'd0;
  logic signed [13:0] back_q_i = 14'sd0;
  logic clamp_valid_i = 1'b0;
  logic [2:0] clamp_addr_i = 3'd0;
  logic signed [13:0] clamp_q_i = 14'sd0;
  logic output_read_en_i = 1'b0;
  logic [2:0] output_addr_i = 3'd0;
  logic signed [13:0] output_q_o;
  logic layer_busy_o;
  logic layer_tick_o;

  cartpole_value_l1_clustered_k2_q4_10 dut (
    .clk(clk),
    .rst_n(rst_n),
    .enable_i(enable_i),
    .state_reset_i(state_reset_i),
    .alpha_q(alpha_q),
    .gamma_q(gamma_q),
    .sensory_valid_i(sensory_valid_i),
    .sensory_addr_i(sensory_addr_i),
    .sensory_q_i(sensory_q_i),
    .back_valid_i(back_valid_i),
    .back_addr_i(back_addr_i),
    .back_q_i(back_q_i),
    .clamp_valid_i(clamp_valid_i),
    .clamp_addr_i(clamp_addr_i),
    .clamp_q_i(clamp_q_i),
    .output_read_en_i(output_read_en_i),
    .output_addr_i(output_addr_i),
    .output_q_o(output_q_o),
    .layer_busy_o(layer_busy_o),
    .layer_tick_o(layer_tick_o)
  );

  always #5 clk = ~clk;

  task automatic load_sensory(input logic [1:0] addr, input logic signed [13:0] value);
    begin
      @(negedge clk);
      sensory_valid_i = 1'b1;
      sensory_addr_i = addr;
      sensory_q_i = value;
      @(negedge clk);
      sensory_valid_i = 1'b0;
    end
  endtask

  task automatic load_back(input logic [0:0] addr, input logic signed [13:0] value);
    begin
      @(negedge clk);
      back_valid_i = 1'b1;
      back_addr_i = addr;
      back_q_i = value;
      @(negedge clk);
      back_valid_i = 1'b0;
    end
  endtask

  task automatic load_clamp(input logic [2:0] addr, input logic signed [13:0] value);
    begin
      @(negedge clk);
      clamp_valid_i = 1'b1;
      clamp_addr_i = addr;
      clamp_q_i = value;
      @(negedge clk);
      clamp_valid_i = 1'b0;
    end
  endtask

  initial begin
    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    load_sensory(2'd0, 14'sd128);
    load_sensory(2'd1, -14'sd64);
    load_sensory(2'd2, 14'sd32);
    load_sensory(2'd3, 14'sd16);
    load_back(1'd0, 14'sd24);
    load_back(1'd1, -14'sd12);
    load_clamp(3'd0, 14'sd100);
    load_clamp(3'd7, -14'sd50);

    @(negedge clk);
    enable_i = 1'b1;
    wait (layer_tick_o === 1'b1);
    @(negedge clk);
    enable_i = 1'b0;
    output_read_en_i = 1'b1;
    output_addr_i = 3'd0;
    @(negedge clk);
    if (output_q_o !== 14'sd100) begin
      $fatal(1, "clustered output 0 clamp mismatch: got %0d", output_q_o);
    end
    output_addr_i = 3'd7;
    @(negedge clk);
    if (output_q_o !== -14'sd50) begin
      $fatal(1, "clustered output 7 clamp mismatch: got %0d", output_q_o);
    end
    $display("PASS tb_cartpole_value_l1_clustered_q4_10 out0=%0d out7=%0d", 14'sd100, -14'sd50);
    $finish;
  end
endmodule

`default_nettype wire
