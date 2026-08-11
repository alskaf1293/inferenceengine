`timescale 1ns/1ps
`default_nettype none

module tb_local_neighbor_8x8x8x8_degree4_n1_seq_q4_10_equiv;
  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic state_reset_i = 1'b0;
  logic tick_i = 1'b0;
  logic learn_enable_i = 1'b0;
  logic signed [13:0] alpha_q_i = 14'sd102;
  logic signed [13:0] gamma_q_i = 14'sd102;
  logic load_x_i = 1'b0;
  logic [0:0] load_network_i = '0;
  logic [1:0] load_layer_i = '0;
  logic [2:0] load_index_i = '0;
  logic signed [13:0] load_value_q_i = 14'sd0;
  logic tick_o;
  logic signed [111:0] final_x_flat_q_o;
  logic [31:0] active_edges_per_network_o;
  logic [31:0] logical_neurons_total_o;

  always #5 clk = ~clk;

  local_neighbor_8x8x8x8_degree4_n1_seq_q4_10 #(.ACT_KIND(1)) dut (
    .clk(clk),
    .rst_n(rst_n),
    .state_reset_i(state_reset_i),
    .tick_i(tick_i),
    .learn_enable_i(learn_enable_i),
    .alpha_q_i(alpha_q_i),
    .gamma_q_i(gamma_q_i),
    .load_x_i(load_x_i),
    .load_network_i(load_network_i),
    .load_layer_i(load_layer_i),
    .load_index_i(load_index_i),
    .load_value_q_i(load_value_q_i),
    .tick_o(tick_o),
    .final_x_flat_q_o(final_x_flat_q_o),
    .active_edges_per_network_o(active_edges_per_network_o),
    .logical_neurons_total_o(logical_neurons_total_o)
  );

  task automatic load_x(input logic [1:0] layer, input logic [2:0] idx, input logic signed [13:0] value);
    begin
      @(negedge clk);
      load_network_i = '0;
      load_layer_i = layer;
      load_index_i = idx;
      load_value_q_i = value;
      load_x_i = 1'b1;
      @(posedge clk);
      @(negedge clk);
      load_x_i = 1'b0;
    end
  endtask

  task automatic do_tick;
    begin
      @(negedge clk);
      tick_i = 1'b1;
      @(posedge clk);
      @(negedge clk);
      tick_i = 1'b0;
      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin
        @(posedge clk);
        if (tick_o) begin
          @(negedge clk);
          #1;
          return;
        end
      end
      $fatal(1, "timeout waiting for tick_o");
      #1;
    end
  endtask

  initial begin
    repeat (2) @(posedge clk);
    rst_n = 1'b1;
    repeat (1) @(posedge clk);

    if (active_edges_per_network_o !== 32'd114) $fatal(1, "edge count mismatch");
    if (logical_neurons_total_o !== 32'd32) $fatal(1, "neuron count mismatch");
    load_x(2'd0, 3'd0, 14'sd1024);
    load_x(2'd0, 3'd1, -14'sd512);
    load_x(2'd0, 3'd2, 14'sd256);
    load_x(2'd0, 3'd3, 14'sd0);
    load_x(2'd0, 3'd4, 14'sd768);
    load_x(2'd0, 3'd5, -14'sd1024);
    load_x(2'd0, 3'd6, 14'sd128);
    load_x(2'd0, 3'd7, 14'sd512);

    do_tick;  // Python reference tick 1
    if (dut.x_state_q[0][0][0] !== 14'sd258) $fatal(1, "x mismatch tick 1 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd1024) $fatal(1, "eps mismatch tick 1 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd461) $fatal(1, "x mismatch tick 1 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd512) $fatal(1, "eps mismatch tick 1 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== -14'sd561) $fatal(1, "x mismatch tick 1 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== 14'sd256) $fatal(1, "eps mismatch tick 1 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 1 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.x_state_q[0][0][4] !== -14'sd49) $fatal(1, "x mismatch tick 1 l0 i4: got %0d", dut.x_state_q[0][0][4]);
    if (dut.eps_q[0][0][4] !== 14'sd768) $fatal(1, "eps mismatch tick 1 l0 i4: got %0d", dut.eps_q[0][0][4]);
    if (dut.x_state_q[0][0][5] !== -14'sd922) $fatal(1, "x mismatch tick 1 l0 i5: got %0d", dut.x_state_q[0][0][5]);
    if (dut.eps_q[0][0][5] !== -14'sd1024) $fatal(1, "eps mismatch tick 1 l0 i5: got %0d", dut.eps_q[0][0][5]);
    if (dut.x_state_q[0][0][6] !== -14'sd473) $fatal(1, "x mismatch tick 1 l0 i6: got %0d", dut.x_state_q[0][0][6]);
    if (dut.eps_q[0][0][6] !== 14'sd128) $fatal(1, "eps mismatch tick 1 l0 i6: got %0d", dut.eps_q[0][0][6]);
    if (dut.x_state_q[0][0][7] !== -14'sd127) $fatal(1, "x mismatch tick 1 l0 i7: got %0d", dut.x_state_q[0][0][7]);
    if (dut.eps_q[0][0][7] !== 14'sd512) $fatal(1, "eps mismatch tick 1 l0 i7: got %0d", dut.eps_q[0][0][7]);
    if (dut.x_state_q[0][1][0] !== 14'sd128) $fatal(1, "x mismatch tick 1 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== -14'sd1280) $fatal(1, "eps mismatch tick 1 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.x_state_q[0][1][1] !== 14'sd128) $fatal(1, "x mismatch tick 1 l1 i1: got %0d", dut.x_state_q[0][1][1]);
    if (dut.eps_q[0][1][1] !== -14'sd1280) $fatal(1, "eps mismatch tick 1 l1 i1: got %0d", dut.eps_q[0][1][1]);
    if (dut.x_state_q[0][1][2] !== 14'sd204) $fatal(1, "x mismatch tick 1 l1 i2: got %0d", dut.x_state_q[0][1][2]);
    if (dut.eps_q[0][1][2] !== -14'sd2048) $fatal(1, "eps mismatch tick 1 l1 i2: got %0d", dut.eps_q[0][1][2]);
    if (dut.x_state_q[0][1][3] !== 14'sd204) $fatal(1, "x mismatch tick 1 l1 i3: got %0d", dut.x_state_q[0][1][3]);
    if (dut.eps_q[0][1][3] !== -14'sd2048) $fatal(1, "eps mismatch tick 1 l1 i3: got %0d", dut.eps_q[0][1][3]);
    if (dut.x_state_q[0][1][4] !== 14'sd166) $fatal(1, "x mismatch tick 1 l1 i4: got %0d", dut.x_state_q[0][1][4]);
    if (dut.eps_q[0][1][4] !== -14'sd1664) $fatal(1, "eps mismatch tick 1 l1 i4: got %0d", dut.eps_q[0][1][4]);
    if (dut.x_state_q[0][1][5] !== 14'sd140) $fatal(1, "x mismatch tick 1 l1 i5: got %0d", dut.x_state_q[0][1][5]);
    if (dut.eps_q[0][1][5] !== -14'sd1408) $fatal(1, "eps mismatch tick 1 l1 i5: got %0d", dut.eps_q[0][1][5]);
    if (dut.x_state_q[0][1][6] !== 14'sd140) $fatal(1, "x mismatch tick 1 l1 i6: got %0d", dut.x_state_q[0][1][6]);
    if (dut.eps_q[0][1][6] !== -14'sd1408) $fatal(1, "eps mismatch tick 1 l1 i6: got %0d", dut.eps_q[0][1][6]);
    if (dut.x_state_q[0][1][7] !== 14'sd140) $fatal(1, "x mismatch tick 1 l1 i7: got %0d", dut.x_state_q[0][1][7]);
    if (dut.eps_q[0][1][7] !== -14'sd1408) $fatal(1, "eps mismatch tick 1 l1 i7: got %0d", dut.eps_q[0][1][7]);
    if (dut.x_state_q[0][2][0] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i0: got %0d", dut.x_state_q[0][2][0]);
    if (dut.eps_q[0][2][0] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i0: got %0d", dut.eps_q[0][2][0]);
    if (dut.x_state_q[0][2][1] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i1: got %0d", dut.x_state_q[0][2][1]);
    if (dut.eps_q[0][2][1] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i1: got %0d", dut.eps_q[0][2][1]);
    if (dut.x_state_q[0][2][2] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i2: got %0d", dut.x_state_q[0][2][2]);
    if (dut.eps_q[0][2][2] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i2: got %0d", dut.eps_q[0][2][2]);
    if (dut.x_state_q[0][2][3] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i3: got %0d", dut.x_state_q[0][2][3]);
    if (dut.eps_q[0][2][3] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i3: got %0d", dut.eps_q[0][2][3]);
    if (dut.x_state_q[0][2][4] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i4: got %0d", dut.x_state_q[0][2][4]);
    if (dut.eps_q[0][2][4] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i4: got %0d", dut.eps_q[0][2][4]);
    if (dut.x_state_q[0][2][5] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i5: got %0d", dut.x_state_q[0][2][5]);
    if (dut.eps_q[0][2][5] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i5: got %0d", dut.eps_q[0][2][5]);
    if (dut.x_state_q[0][2][6] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i6: got %0d", dut.x_state_q[0][2][6]);
    if (dut.eps_q[0][2][6] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i6: got %0d", dut.eps_q[0][2][6]);
    if (dut.x_state_q[0][2][7] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i7: got %0d", dut.x_state_q[0][2][7]);
    if (dut.eps_q[0][2][7] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i7: got %0d", dut.eps_q[0][2][7]);
    if (dut.x_state_q[0][3][0] !== 14'sd0) $fatal(1, "x mismatch tick 1 l3 i0: got %0d", dut.x_state_q[0][3][0]);
    if (dut.eps_q[0][3][0] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l3 i0: got %0d", dut.eps_q[0][3][0]);
    if (dut.x_state_q[0][3][1] !== 14'sd0) $fatal(1, "x mismatch tick 1 l3 i1: got %0d", dut.x_state_q[0][3][1]);
    if (dut.eps_q[0][3][1] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l3 i1: got %0d", dut.eps_q[0][3][1]);
    if (dut.x_state_q[0][3][2] !== 14'sd0) $fatal(1, "x mismatch tick 1 l3 i2: got %0d", dut.x_state_q[0][3][2]);
    if (dut.eps_q[0][3][2] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l3 i2: got %0d", dut.eps_q[0][3][2]);
    if (dut.x_state_q[0][3][3] !== 14'sd0) $fatal(1, "x mismatch tick 1 l3 i3: got %0d", dut.x_state_q[0][3][3]);
    if (dut.eps_q[0][3][3] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l3 i3: got %0d", dut.eps_q[0][3][3]);
    if (dut.x_state_q[0][3][4] !== 14'sd0) $fatal(1, "x mismatch tick 1 l3 i4: got %0d", dut.x_state_q[0][3][4]);
    if (dut.eps_q[0][3][4] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l3 i4: got %0d", dut.eps_q[0][3][4]);
    if (dut.x_state_q[0][3][5] !== 14'sd0) $fatal(1, "x mismatch tick 1 l3 i5: got %0d", dut.x_state_q[0][3][5]);
    if (dut.eps_q[0][3][5] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l3 i5: got %0d", dut.eps_q[0][3][5]);
    if (dut.x_state_q[0][3][6] !== 14'sd0) $fatal(1, "x mismatch tick 1 l3 i6: got %0d", dut.x_state_q[0][3][6]);
    if (dut.eps_q[0][3][6] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l3 i6: got %0d", dut.eps_q[0][3][6]);
    if (dut.x_state_q[0][3][7] !== 14'sd0) $fatal(1, "x mismatch tick 1 l3 i7: got %0d", dut.x_state_q[0][3][7]);
    if (dut.eps_q[0][3][7] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l3 i7: got %0d", dut.eps_q[0][3][7]);

    do_tick;  // Python reference tick 2
    if (dut.x_state_q[0][0][0] !== 14'sd194) $fatal(1, "x mismatch tick 2 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd258) $fatal(1, "eps mismatch tick 2 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd415) $fatal(1, "x mismatch tick 2 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd461) $fatal(1, "eps mismatch tick 2 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== -14'sd505) $fatal(1, "x mismatch tick 2 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== -14'sd561) $fatal(1, "eps mismatch tick 2 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 2 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.x_state_q[0][0][4] !== -14'sd44) $fatal(1, "x mismatch tick 2 l0 i4: got %0d", dut.x_state_q[0][0][4]);
    if (dut.eps_q[0][0][4] !== -14'sd49) $fatal(1, "eps mismatch tick 2 l0 i4: got %0d", dut.eps_q[0][0][4]);
    if (dut.x_state_q[0][0][5] !== -14'sd830) $fatal(1, "x mismatch tick 2 l0 i5: got %0d", dut.x_state_q[0][0][5]);
    if (dut.eps_q[0][0][5] !== -14'sd922) $fatal(1, "eps mismatch tick 2 l0 i5: got %0d", dut.eps_q[0][0][5]);
    if (dut.x_state_q[0][0][6] !== -14'sd426) $fatal(1, "x mismatch tick 2 l0 i6: got %0d", dut.x_state_q[0][0][6]);
    if (dut.eps_q[0][0][6] !== -14'sd473) $fatal(1, "eps mismatch tick 2 l0 i6: got %0d", dut.eps_q[0][0][6]);
    if (dut.x_state_q[0][0][7] !== -14'sd114) $fatal(1, "x mismatch tick 2 l0 i7: got %0d", dut.x_state_q[0][0][7]);
    if (dut.eps_q[0][0][7] !== -14'sd127) $fatal(1, "eps mismatch tick 2 l0 i7: got %0d", dut.eps_q[0][0][7]);
    if (dut.x_state_q[0][1][0] !== -14'sd172) $fatal(1, "x mismatch tick 2 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== -14'sd130) $fatal(1, "eps mismatch tick 2 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.x_state_q[0][1][1] !== -14'sd172) $fatal(1, "x mismatch tick 2 l1 i1: got %0d", dut.x_state_q[0][1][1]);
    if (dut.eps_q[0][1][1] !== -14'sd130) $fatal(1, "eps mismatch tick 2 l1 i1: got %0d", dut.eps_q[0][1][1]);
    if (dut.x_state_q[0][1][2] !== -14'sd203) $fatal(1, "x mismatch tick 2 l1 i2: got %0d", dut.x_state_q[0][1][2]);
    if (dut.eps_q[0][1][2] !== -14'sd54) $fatal(1, "eps mismatch tick 2 l1 i2: got %0d", dut.eps_q[0][1][2]);
    if (dut.x_state_q[0][1][3] !== -14'sd282) $fatal(1, "x mismatch tick 2 l1 i3: got %0d", dut.x_state_q[0][1][3]);
    if (dut.eps_q[0][1][3] !== -14'sd54) $fatal(1, "eps mismatch tick 2 l1 i3: got %0d", dut.eps_q[0][1][3]);
    if (dut.x_state_q[0][1][4] !== -14'sd326) $fatal(1, "x mismatch tick 2 l1 i4: got %0d", dut.x_state_q[0][1][4]);
    if (dut.eps_q[0][1][4] !== 14'sd166) $fatal(1, "eps mismatch tick 2 l1 i4: got %0d", dut.eps_q[0][1][4]);
    if (dut.x_state_q[0][1][5] !== -14'sd267) $fatal(1, "x mismatch tick 2 l1 i5: got %0d", dut.x_state_q[0][1][5]);
    if (dut.eps_q[0][1][5] !== 14'sd140) $fatal(1, "eps mismatch tick 2 l1 i5: got %0d", dut.eps_q[0][1][5]);
    if (dut.x_state_q[0][1][6] !== -14'sd170) $fatal(1, "x mismatch tick 2 l1 i6: got %0d", dut.x_state_q[0][1][6]);
    if (dut.eps_q[0][1][6] !== 14'sd140) $fatal(1, "eps mismatch tick 2 l1 i6: got %0d", dut.eps_q[0][1][6]);
    if (dut.x_state_q[0][1][7] !== -14'sd170) $fatal(1, "x mismatch tick 2 l1 i7: got %0d", dut.x_state_q[0][1][7]);
    if (dut.eps_q[0][1][7] !== 14'sd140) $fatal(1, "eps mismatch tick 2 l1 i7: got %0d", dut.eps_q[0][1][7]);
    if (dut.x_state_q[0][2][0] !== 14'sd66) $fatal(1, "x mismatch tick 2 l2 i0: got %0d", dut.x_state_q[0][2][0]);
    if (dut.eps_q[0][2][0] !== -14'sd664) $fatal(1, "eps mismatch tick 2 l2 i0: got %0d", dut.eps_q[0][2][0]);
    if (dut.x_state_q[0][2][1] !== 14'sd66) $fatal(1, "x mismatch tick 2 l2 i1: got %0d", dut.x_state_q[0][2][1]);
    if (dut.eps_q[0][2][1] !== -14'sd664) $fatal(1, "eps mismatch tick 2 l2 i1: got %0d", dut.eps_q[0][2][1]);
    if (dut.x_state_q[0][2][2] !== 14'sd83) $fatal(1, "x mismatch tick 2 l2 i2: got %0d", dut.x_state_q[0][2][2]);
    if (dut.eps_q[0][2][2] !== -14'sd830) $fatal(1, "eps mismatch tick 2 l2 i2: got %0d", dut.eps_q[0][2][2]);
    if (dut.x_state_q[0][2][3] !== 14'sd97) $fatal(1, "x mismatch tick 2 l2 i3: got %0d", dut.x_state_q[0][2][3]);
    if (dut.eps_q[0][2][3] !== -14'sd970) $fatal(1, "eps mismatch tick 2 l2 i3: got %0d", dut.eps_q[0][2][3]);
    if (dut.x_state_q[0][2][4] !== 14'sd99) $fatal(1, "x mismatch tick 2 l2 i4: got %0d", dut.x_state_q[0][2][4]);
    if (dut.eps_q[0][2][4] !== -14'sd994) $fatal(1, "eps mismatch tick 2 l2 i4: got %0d", dut.eps_q[0][2][4]);
    if (dut.x_state_q[0][2][5] !== 14'sd79) $fatal(1, "x mismatch tick 2 l2 i5: got %0d", dut.x_state_q[0][2][5]);
    if (dut.eps_q[0][2][5] !== -14'sd790) $fatal(1, "eps mismatch tick 2 l2 i5: got %0d", dut.eps_q[0][2][5]);
    if (dut.x_state_q[0][2][6] !== 14'sd58) $fatal(1, "x mismatch tick 2 l2 i6: got %0d", dut.x_state_q[0][2][6]);
    if (dut.eps_q[0][2][6] !== -14'sd586) $fatal(1, "eps mismatch tick 2 l2 i6: got %0d", dut.eps_q[0][2][6]);
    if (dut.x_state_q[0][2][7] !== 14'sd58) $fatal(1, "x mismatch tick 2 l2 i7: got %0d", dut.x_state_q[0][2][7]);
    if (dut.eps_q[0][2][7] !== -14'sd586) $fatal(1, "eps mismatch tick 2 l2 i7: got %0d", dut.eps_q[0][2][7]);
    if (dut.x_state_q[0][3][0] !== 14'sd0) $fatal(1, "x mismatch tick 2 l3 i0: got %0d", dut.x_state_q[0][3][0]);
    if (dut.eps_q[0][3][0] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l3 i0: got %0d", dut.eps_q[0][3][0]);
    if (dut.x_state_q[0][3][1] !== 14'sd0) $fatal(1, "x mismatch tick 2 l3 i1: got %0d", dut.x_state_q[0][3][1]);
    if (dut.eps_q[0][3][1] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l3 i1: got %0d", dut.eps_q[0][3][1]);
    if (dut.x_state_q[0][3][2] !== 14'sd0) $fatal(1, "x mismatch tick 2 l3 i2: got %0d", dut.x_state_q[0][3][2]);
    if (dut.eps_q[0][3][2] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l3 i2: got %0d", dut.eps_q[0][3][2]);
    if (dut.x_state_q[0][3][3] !== 14'sd0) $fatal(1, "x mismatch tick 2 l3 i3: got %0d", dut.x_state_q[0][3][3]);
    if (dut.eps_q[0][3][3] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l3 i3: got %0d", dut.eps_q[0][3][3]);
    if (dut.x_state_q[0][3][4] !== 14'sd0) $fatal(1, "x mismatch tick 2 l3 i4: got %0d", dut.x_state_q[0][3][4]);
    if (dut.eps_q[0][3][4] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l3 i4: got %0d", dut.eps_q[0][3][4]);
    if (dut.x_state_q[0][3][5] !== 14'sd0) $fatal(1, "x mismatch tick 2 l3 i5: got %0d", dut.x_state_q[0][3][5]);
    if (dut.eps_q[0][3][5] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l3 i5: got %0d", dut.eps_q[0][3][5]);
    if (dut.x_state_q[0][3][6] !== 14'sd0) $fatal(1, "x mismatch tick 2 l3 i6: got %0d", dut.x_state_q[0][3][6]);
    if (dut.eps_q[0][3][6] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l3 i6: got %0d", dut.eps_q[0][3][6]);
    if (dut.x_state_q[0][3][7] !== 14'sd0) $fatal(1, "x mismatch tick 2 l3 i7: got %0d", dut.x_state_q[0][3][7]);
    if (dut.eps_q[0][3][7] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l3 i7: got %0d", dut.eps_q[0][3][7]);

    do_tick;  // Python reference tick 3
    if (dut.x_state_q[0][0][0] !== 14'sd13) $fatal(1, "x mismatch tick 3 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd194) $fatal(1, "eps mismatch tick 3 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd374) $fatal(1, "x mismatch tick 3 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd415) $fatal(1, "eps mismatch tick 3 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== -14'sd455) $fatal(1, "x mismatch tick 3 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== -14'sd505) $fatal(1, "eps mismatch tick 3 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 3 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 3 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.x_state_q[0][0][4] !== -14'sd40) $fatal(1, "x mismatch tick 3 l0 i4: got %0d", dut.x_state_q[0][0][4]);
    if (dut.eps_q[0][0][4] !== -14'sd44) $fatal(1, "eps mismatch tick 3 l0 i4: got %0d", dut.eps_q[0][0][4]);
    if (dut.x_state_q[0][0][5] !== -14'sd747) $fatal(1, "x mismatch tick 3 l0 i5: got %0d", dut.x_state_q[0][0][5]);
    if (dut.eps_q[0][0][5] !== -14'sd830) $fatal(1, "eps mismatch tick 3 l0 i5: got %0d", dut.eps_q[0][0][5]);
    if (dut.x_state_q[0][0][6] !== -14'sd384) $fatal(1, "x mismatch tick 3 l0 i6: got %0d", dut.x_state_q[0][0][6]);
    if (dut.eps_q[0][0][6] !== -14'sd426) $fatal(1, "eps mismatch tick 3 l0 i6: got %0d", dut.eps_q[0][0][6]);
    if (dut.x_state_q[0][0][7] !== -14'sd103) $fatal(1, "x mismatch tick 3 l0 i7: got %0d", dut.x_state_q[0][0][7]);
    if (dut.eps_q[0][0][7] !== -14'sd114) $fatal(1, "eps mismatch tick 3 l0 i7: got %0d", dut.eps_q[0][0][7]);
    if (dut.x_state_q[0][1][0] !== -14'sd136) $fatal(1, "x mismatch tick 3 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== -14'sd366) $fatal(1, "eps mismatch tick 3 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.x_state_q[0][1][1] !== -14'sd136) $fatal(1, "x mismatch tick 3 l1 i1: got %0d", dut.x_state_q[0][1][1]);
    if (dut.eps_q[0][1][1] !== -14'sd366) $fatal(1, "eps mismatch tick 3 l1 i1: got %0d", dut.eps_q[0][1][1]);
    if (dut.x_state_q[0][1][2] !== -14'sd163) $fatal(1, "x mismatch tick 3 l1 i2: got %0d", dut.x_state_q[0][1][2]);
    if (dut.eps_q[0][1][2] !== -14'sd397) $fatal(1, "eps mismatch tick 3 l1 i2: got %0d", dut.eps_q[0][1][2]);
    if (dut.x_state_q[0][1][3] !== -14'sd235) $fatal(1, "x mismatch tick 3 l1 i3: got %0d", dut.x_state_q[0][1][3]);
    if (dut.eps_q[0][1][3] !== -14'sd476) $fatal(1, "eps mismatch tick 3 l1 i3: got %0d", dut.eps_q[0][1][3]);
    if (dut.x_state_q[0][1][4] !== -14'sd294) $fatal(1, "x mismatch tick 3 l1 i4: got %0d", dut.x_state_q[0][1][4]);
    if (dut.eps_q[0][1][4] !== -14'sd326) $fatal(1, "eps mismatch tick 3 l1 i4: got %0d", dut.eps_q[0][1][4]);
    if (dut.x_state_q[0][1][5] !== -14'sd240) $fatal(1, "x mismatch tick 3 l1 i5: got %0d", dut.x_state_q[0][1][5]);
    if (dut.eps_q[0][1][5] !== -14'sd267) $fatal(1, "eps mismatch tick 3 l1 i5: got %0d", dut.eps_q[0][1][5]);
    if (dut.x_state_q[0][1][6] !== -14'sd153) $fatal(1, "x mismatch tick 3 l1 i6: got %0d", dut.x_state_q[0][1][6]);
    if (dut.eps_q[0][1][6] !== -14'sd170) $fatal(1, "eps mismatch tick 3 l1 i6: got %0d", dut.eps_q[0][1][6]);
    if (dut.x_state_q[0][1][7] !== -14'sd153) $fatal(1, "x mismatch tick 3 l1 i7: got %0d", dut.x_state_q[0][1][7]);
    if (dut.eps_q[0][1][7] !== -14'sd170) $fatal(1, "eps mismatch tick 3 l1 i7: got %0d", dut.eps_q[0][1][7]);
    if (dut.x_state_q[0][2][0] !== -14'sd94) $fatal(1, "x mismatch tick 3 l2 i0: got %0d", dut.x_state_q[0][2][0]);
    if (dut.eps_q[0][2][0] !== 14'sd66) $fatal(1, "eps mismatch tick 3 l2 i0: got %0d", dut.eps_q[0][2][0]);
    if (dut.x_state_q[0][2][1] !== -14'sd94) $fatal(1, "x mismatch tick 3 l2 i1: got %0d", dut.x_state_q[0][2][1]);
    if (dut.eps_q[0][2][1] !== 14'sd66) $fatal(1, "eps mismatch tick 3 l2 i1: got %0d", dut.eps_q[0][2][1]);
    if (dut.x_state_q[0][2][2] !== -14'sd126) $fatal(1, "x mismatch tick 3 l2 i2: got %0d", dut.x_state_q[0][2][2]);
    if (dut.eps_q[0][2][2] !== 14'sd83) $fatal(1, "eps mismatch tick 3 l2 i2: got %0d", dut.eps_q[0][2][2]);
    if (dut.x_state_q[0][2][3] !== -14'sd152) $fatal(1, "x mismatch tick 3 l2 i3: got %0d", dut.x_state_q[0][2][3]);
    if (dut.eps_q[0][2][3] !== 14'sd97) $fatal(1, "eps mismatch tick 3 l2 i3: got %0d", dut.eps_q[0][2][3]);
    if (dut.x_state_q[0][2][4] !== -14'sd147) $fatal(1, "x mismatch tick 3 l2 i4: got %0d", dut.x_state_q[0][2][4]);
    if (dut.eps_q[0][2][4] !== 14'sd99) $fatal(1, "eps mismatch tick 3 l2 i4: got %0d", dut.eps_q[0][2][4]);
    if (dut.x_state_q[0][2][5] !== -14'sd124) $fatal(1, "x mismatch tick 3 l2 i5: got %0d", dut.x_state_q[0][2][5]);
    if (dut.eps_q[0][2][5] !== 14'sd79) $fatal(1, "eps mismatch tick 3 l2 i5: got %0d", dut.eps_q[0][2][5]);
    if (dut.x_state_q[0][2][6] !== -14'sd94) $fatal(1, "x mismatch tick 3 l2 i6: got %0d", dut.x_state_q[0][2][6]);
    if (dut.eps_q[0][2][6] !== 14'sd58) $fatal(1, "eps mismatch tick 3 l2 i6: got %0d", dut.eps_q[0][2][6]);
    if (dut.x_state_q[0][2][7] !== -14'sd94) $fatal(1, "x mismatch tick 3 l2 i7: got %0d", dut.x_state_q[0][2][7]);
    if (dut.eps_q[0][2][7] !== 14'sd58) $fatal(1, "eps mismatch tick 3 l2 i7: got %0d", dut.eps_q[0][2][7]);
    if (dut.x_state_q[0][3][0] !== 14'sd31) $fatal(1, "x mismatch tick 3 l3 i0: got %0d", dut.x_state_q[0][3][0]);
    if (dut.eps_q[0][3][0] !== -14'sd312) $fatal(1, "eps mismatch tick 3 l3 i0: got %0d", dut.eps_q[0][3][0]);
    if (dut.x_state_q[0][3][1] !== 14'sd31) $fatal(1, "x mismatch tick 3 l3 i1: got %0d", dut.x_state_q[0][3][1]);
    if (dut.eps_q[0][3][1] !== -14'sd312) $fatal(1, "eps mismatch tick 3 l3 i1: got %0d", dut.eps_q[0][3][1]);
    if (dut.x_state_q[0][3][2] !== 14'sd41) $fatal(1, "x mismatch tick 3 l3 i2: got %0d", dut.x_state_q[0][3][2]);
    if (dut.eps_q[0][3][2] !== -14'sd411) $fatal(1, "eps mismatch tick 3 l3 i2: got %0d", dut.eps_q[0][3][2]);
    if (dut.x_state_q[0][3][3] !== 14'sd49) $fatal(1, "x mismatch tick 3 l3 i3: got %0d", dut.x_state_q[0][3][3]);
    if (dut.eps_q[0][3][3] !== -14'sd490) $fatal(1, "eps mismatch tick 3 l3 i3: got %0d", dut.eps_q[0][3][3]);
    if (dut.x_state_q[0][3][4] !== 14'sd47) $fatal(1, "x mismatch tick 3 l3 i4: got %0d", dut.x_state_q[0][3][4]);
    if (dut.eps_q[0][3][4] !== -14'sd474) $fatal(1, "eps mismatch tick 3 l3 i4: got %0d", dut.eps_q[0][3][4]);
    if (dut.x_state_q[0][3][5] !== 14'sd39) $fatal(1, "x mismatch tick 3 l3 i5: got %0d", dut.x_state_q[0][3][5]);
    if (dut.eps_q[0][3][5] !== -14'sd391) $fatal(1, "eps mismatch tick 3 l3 i5: got %0d", dut.eps_q[0][3][5]);
    if (dut.x_state_q[0][3][6] !== 14'sd29) $fatal(1, "x mismatch tick 3 l3 i6: got %0d", dut.x_state_q[0][3][6]);
    if (dut.eps_q[0][3][6] !== -14'sd294) $fatal(1, "eps mismatch tick 3 l3 i6: got %0d", dut.eps_q[0][3][6]);
    if (dut.x_state_q[0][3][7] !== 14'sd29) $fatal(1, "x mismatch tick 3 l3 i7: got %0d", dut.x_state_q[0][3][7]);
    if (dut.eps_q[0][3][7] !== -14'sd294) $fatal(1, "eps mismatch tick 3 l3 i7: got %0d", dut.eps_q[0][3][7]);

    $display("PASS tb_local_neighbor_8x8x8x8_degree4_n1_seq_q4_10_equiv");
    $finish;
  end
endmodule

`default_nettype wire
