`timescale 1ns/1ps
`default_nettype none

module tb_local_neighbor_8x8_degree4_n1_seq_q4_10_learn_equiv;
  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic state_reset_i = 1'b0;
  logic tick_i = 1'b0;
  logic learn_enable_i = 1'b1;
  logic signed [13:0] alpha_q_i = 14'sd102;
  logic signed [13:0] gamma_q_i = 14'sd102;
  logic load_x_i = 1'b0;
  logic [0:0] load_network_i = '0;
  logic [0:0] load_layer_i = '0;
  logic [2:0] load_index_i = '0;
  logic signed [13:0] load_value_q_i = 14'sd0;
  logic tick_o;
  logic signed [111:0] final_x_flat_q_o;
  logic [31:0] active_edges_per_network_o;
  logic [31:0] logical_neurons_total_o;

  always #5 clk = ~clk;

  local_neighbor_8x8_degree4_n1_seq_q4_10 #(.ACT_KIND(1)) dut (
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

  task automatic load_x(input logic [0:0] layer, input logic [2:0] idx, input logic signed [13:0] value);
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

    if (active_edges_per_network_o !== 32'd38) $fatal(1, "edge count mismatch");
    if (logical_neurons_total_o !== 32'd16) $fatal(1, "neuron count mismatch");
    load_x(1'd0, 3'd0, 14'sd1024);
    load_x(1'd0, 3'd1, -14'sd512);
    load_x(1'd0, 3'd2, 14'sd256);
    load_x(1'd0, 3'd3, 14'sd0);
    load_x(1'd0, 3'd4, 14'sd768);
    load_x(1'd0, 3'd5, -14'sd1024);
    load_x(1'd0, 3'd6, 14'sd128);
    load_x(1'd0, 3'd7, 14'sd512);

    do_tick;  // Python reference tick 1
    if (dut.x_state_q[0][0][0] !== 14'sd258) $fatal(1, "x mismatch tick 1 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd1024) $fatal(1, "eps mismatch tick 1 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.bias_q[0][0][0] !== 14'sd102) $fatal(1, "bias mismatch tick 1 l0 i0: got %0d", dut.bias_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd461) $fatal(1, "x mismatch tick 1 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd512) $fatal(1, "eps mismatch tick 1 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.bias_q[0][0][1] !== -14'sd52) $fatal(1, "bias mismatch tick 1 l0 i1: got %0d", dut.bias_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== -14'sd561) $fatal(1, "x mismatch tick 1 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== 14'sd256) $fatal(1, "eps mismatch tick 1 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.bias_q[0][0][2] !== 14'sd26) $fatal(1, "bias mismatch tick 1 l0 i2: got %0d", dut.bias_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 1 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.bias_q[0][0][3] !== 14'sd0) $fatal(1, "bias mismatch tick 1 l0 i3: got %0d", dut.bias_q[0][0][3]);
    if (dut.x_state_q[0][0][4] !== -14'sd49) $fatal(1, "x mismatch tick 1 l0 i4: got %0d", dut.x_state_q[0][0][4]);
    if (dut.eps_q[0][0][4] !== 14'sd768) $fatal(1, "eps mismatch tick 1 l0 i4: got %0d", dut.eps_q[0][0][4]);
    if (dut.bias_q[0][0][4] !== 14'sd77) $fatal(1, "bias mismatch tick 1 l0 i4: got %0d", dut.bias_q[0][0][4]);
    if (dut.x_state_q[0][0][5] !== -14'sd922) $fatal(1, "x mismatch tick 1 l0 i5: got %0d", dut.x_state_q[0][0][5]);
    if (dut.eps_q[0][0][5] !== -14'sd1024) $fatal(1, "eps mismatch tick 1 l0 i5: got %0d", dut.eps_q[0][0][5]);
    if (dut.bias_q[0][0][5] !== -14'sd103) $fatal(1, "bias mismatch tick 1 l0 i5: got %0d", dut.bias_q[0][0][5]);
    if (dut.x_state_q[0][0][6] !== -14'sd473) $fatal(1, "x mismatch tick 1 l0 i6: got %0d", dut.x_state_q[0][0][6]);
    if (dut.eps_q[0][0][6] !== 14'sd128) $fatal(1, "eps mismatch tick 1 l0 i6: got %0d", dut.eps_q[0][0][6]);
    if (dut.bias_q[0][0][6] !== 14'sd13) $fatal(1, "bias mismatch tick 1 l0 i6: got %0d", dut.bias_q[0][0][6]);
    if (dut.x_state_q[0][0][7] !== -14'sd127) $fatal(1, "x mismatch tick 1 l0 i7: got %0d", dut.x_state_q[0][0][7]);
    if (dut.eps_q[0][0][7] !== 14'sd512) $fatal(1, "eps mismatch tick 1 l0 i7: got %0d", dut.eps_q[0][0][7]);
    if (dut.bias_q[0][0][7] !== 14'sd51) $fatal(1, "bias mismatch tick 1 l0 i7: got %0d", dut.bias_q[0][0][7]);
    if (dut.x_state_q[0][1][0] !== 14'sd128) $fatal(1, "x mismatch tick 1 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== -14'sd1280) $fatal(1, "eps mismatch tick 1 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.bias_q[0][1][0] !== -14'sd128) $fatal(1, "bias mismatch tick 1 l1 i0: got %0d", dut.bias_q[0][1][0]);
    if (dut.x_state_q[0][1][1] !== 14'sd128) $fatal(1, "x mismatch tick 1 l1 i1: got %0d", dut.x_state_q[0][1][1]);
    if (dut.eps_q[0][1][1] !== -14'sd1280) $fatal(1, "eps mismatch tick 1 l1 i1: got %0d", dut.eps_q[0][1][1]);
    if (dut.bias_q[0][1][1] !== -14'sd128) $fatal(1, "bias mismatch tick 1 l1 i1: got %0d", dut.bias_q[0][1][1]);
    if (dut.x_state_q[0][1][2] !== 14'sd204) $fatal(1, "x mismatch tick 1 l1 i2: got %0d", dut.x_state_q[0][1][2]);
    if (dut.eps_q[0][1][2] !== -14'sd2048) $fatal(1, "eps mismatch tick 1 l1 i2: got %0d", dut.eps_q[0][1][2]);
    if (dut.bias_q[0][1][2] !== -14'sd205) $fatal(1, "bias mismatch tick 1 l1 i2: got %0d", dut.bias_q[0][1][2]);
    if (dut.x_state_q[0][1][3] !== 14'sd204) $fatal(1, "x mismatch tick 1 l1 i3: got %0d", dut.x_state_q[0][1][3]);
    if (dut.eps_q[0][1][3] !== -14'sd2048) $fatal(1, "eps mismatch tick 1 l1 i3: got %0d", dut.eps_q[0][1][3]);
    if (dut.bias_q[0][1][3] !== -14'sd205) $fatal(1, "bias mismatch tick 1 l1 i3: got %0d", dut.bias_q[0][1][3]);
    if (dut.x_state_q[0][1][4] !== 14'sd166) $fatal(1, "x mismatch tick 1 l1 i4: got %0d", dut.x_state_q[0][1][4]);
    if (dut.eps_q[0][1][4] !== -14'sd1664) $fatal(1, "eps mismatch tick 1 l1 i4: got %0d", dut.eps_q[0][1][4]);
    if (dut.bias_q[0][1][4] !== -14'sd167) $fatal(1, "bias mismatch tick 1 l1 i4: got %0d", dut.bias_q[0][1][4]);
    if (dut.x_state_q[0][1][5] !== 14'sd140) $fatal(1, "x mismatch tick 1 l1 i5: got %0d", dut.x_state_q[0][1][5]);
    if (dut.eps_q[0][1][5] !== -14'sd1408) $fatal(1, "eps mismatch tick 1 l1 i5: got %0d", dut.eps_q[0][1][5]);
    if (dut.bias_q[0][1][5] !== -14'sd141) $fatal(1, "bias mismatch tick 1 l1 i5: got %0d", dut.bias_q[0][1][5]);
    if (dut.x_state_q[0][1][6] !== 14'sd140) $fatal(1, "x mismatch tick 1 l1 i6: got %0d", dut.x_state_q[0][1][6]);
    if (dut.eps_q[0][1][6] !== -14'sd1408) $fatal(1, "eps mismatch tick 1 l1 i6: got %0d", dut.eps_q[0][1][6]);
    if (dut.bias_q[0][1][6] !== -14'sd141) $fatal(1, "bias mismatch tick 1 l1 i6: got %0d", dut.bias_q[0][1][6]);
    if (dut.x_state_q[0][1][7] !== 14'sd140) $fatal(1, "x mismatch tick 1 l1 i7: got %0d", dut.x_state_q[0][1][7]);
    if (dut.eps_q[0][1][7] !== -14'sd1408) $fatal(1, "eps mismatch tick 1 l1 i7: got %0d", dut.eps_q[0][1][7]);
    if (dut.bias_q[0][1][7] !== -14'sd141) $fatal(1, "bias mismatch tick 1 l1 i7: got %0d", dut.bias_q[0][1][7]);
    if (dut.weight_q[0][0][0] !== 14'sd895) $fatal(1, "weight mismatch tick 1 pair0 e0: got %0d", dut.weight_q[0][0][0]);
    if (dut.weight_q[0][0][1] !== 14'sd895) $fatal(1, "weight mismatch tick 1 pair0 e1: got %0d", dut.weight_q[0][0][1]);
    if (dut.weight_q[0][0][2] !== 14'sd818) $fatal(1, "weight mismatch tick 1 pair0 e2: got %0d", dut.weight_q[0][0][2]);
    if (dut.weight_q[0][0][3] !== 14'sd818) $fatal(1, "weight mismatch tick 1 pair0 e3: got %0d", dut.weight_q[0][0][3]);
    if (dut.weight_q[0][0][4] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e4: got %0d", dut.weight_q[0][0][4]);
    if (dut.weight_q[0][0][5] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e5: got %0d", dut.weight_q[0][0][5]);
    if (dut.weight_q[0][0][6] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e6: got %0d", dut.weight_q[0][0][6]);
    if (dut.weight_q[0][0][7] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e7: got %0d", dut.weight_q[0][0][7]);
    if (dut.weight_q[0][0][8] !== 14'sd991) $fatal(1, "weight mismatch tick 1 pair0 e8: got %0d", dut.weight_q[0][0][8]);
    if (dut.weight_q[0][0][9] !== 14'sd991) $fatal(1, "weight mismatch tick 1 pair0 e9: got %0d", dut.weight_q[0][0][9]);
    if (dut.weight_q[0][0][10] !== 14'sd972) $fatal(1, "weight mismatch tick 1 pair0 e10: got %0d", dut.weight_q[0][0][10]);
    if (dut.weight_q[0][0][11] !== 14'sd972) $fatal(1, "weight mismatch tick 1 pair0 e11: got %0d", dut.weight_q[0][0][11]);
    if (dut.weight_q[0][0][12] !== 14'sd981) $fatal(1, "weight mismatch tick 1 pair0 e12: got %0d", dut.weight_q[0][0][12]);
    if (dut.weight_q[0][0][13] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e13: got %0d", dut.weight_q[0][0][13]);
    if (dut.weight_q[0][0][14] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e14: got %0d", dut.weight_q[0][0][14]);
    if (dut.weight_q[0][0][15] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e15: got %0d", dut.weight_q[0][0][15]);
    if (dut.weight_q[0][0][16] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e16: got %0d", dut.weight_q[0][0][16]);
    if (dut.weight_q[0][0][17] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e17: got %0d", dut.weight_q[0][0][17]);
    if (dut.weight_q[0][0][18] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e18: got %0d", dut.weight_q[0][0][18]);
    if (dut.weight_q[0][0][19] !== 14'sd869) $fatal(1, "weight mismatch tick 1 pair0 e19: got %0d", dut.weight_q[0][0][19]);
    if (dut.weight_q[0][0][20] !== 14'sd869) $fatal(1, "weight mismatch tick 1 pair0 e20: got %0d", dut.weight_q[0][0][20]);
    if (dut.weight_q[0][0][21] !== 14'sd898) $fatal(1, "weight mismatch tick 1 pair0 e21: got %0d", dut.weight_q[0][0][21]);
    if (dut.weight_q[0][0][22] !== 14'sd917) $fatal(1, "weight mismatch tick 1 pair0 e22: got %0d", dut.weight_q[0][0][22]);
    if (dut.weight_q[0][0][23] !== 14'sd917) $fatal(1, "weight mismatch tick 1 pair0 e23: got %0d", dut.weight_q[0][0][23]);
    if (dut.weight_q[0][0][24] !== 14'sd917) $fatal(1, "weight mismatch tick 1 pair0 e24: got %0d", dut.weight_q[0][0][24]);
    if (dut.weight_q[0][0][25] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e25: got %0d", dut.weight_q[0][0][25]);
    if (dut.weight_q[0][0][26] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e26: got %0d", dut.weight_q[0][0][26]);
    if (dut.weight_q[0][0][27] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e27: got %0d", dut.weight_q[0][0][27]);
    if (dut.weight_q[0][0][28] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e28: got %0d", dut.weight_q[0][0][28]);
    if (dut.weight_q[0][0][29] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e29: got %0d", dut.weight_q[0][0][29]);
    if (dut.weight_q[0][0][30] !== 14'sd1002) $fatal(1, "weight mismatch tick 1 pair0 e30: got %0d", dut.weight_q[0][0][30]);
    if (dut.weight_q[0][0][31] !== 14'sd1005) $fatal(1, "weight mismatch tick 1 pair0 e31: got %0d", dut.weight_q[0][0][31]);
    if (dut.weight_q[0][0][32] !== 14'sd1005) $fatal(1, "weight mismatch tick 1 pair0 e32: got %0d", dut.weight_q[0][0][32]);
    if (dut.weight_q[0][0][33] !== 14'sd1005) $fatal(1, "weight mismatch tick 1 pair0 e33: got %0d", dut.weight_q[0][0][33]);
    if (dut.weight_q[0][0][34] !== 14'sd940) $fatal(1, "weight mismatch tick 1 pair0 e34: got %0d", dut.weight_q[0][0][34]);
    if (dut.weight_q[0][0][35] !== 14'sd953) $fatal(1, "weight mismatch tick 1 pair0 e35: got %0d", dut.weight_q[0][0][35]);
    if (dut.weight_q[0][0][36] !== 14'sd953) $fatal(1, "weight mismatch tick 1 pair0 e36: got %0d", dut.weight_q[0][0][36]);
    if (dut.weight_q[0][0][37] !== 14'sd953) $fatal(1, "weight mismatch tick 1 pair0 e37: got %0d", dut.weight_q[0][0][37]);

    do_tick;  // Python reference tick 2
    if (dut.x_state_q[0][0][0] !== 14'sd280) $fatal(1, "x mismatch tick 2 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd156) $fatal(1, "eps mismatch tick 2 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.bias_q[0][0][0] !== 14'sd118) $fatal(1, "bias mismatch tick 2 l0 i0: got %0d", dut.bias_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd420) $fatal(1, "x mismatch tick 2 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd409) $fatal(1, "eps mismatch tick 2 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.bias_q[0][0][1] !== -14'sd94) $fatal(1, "bias mismatch tick 2 l0 i1: got %0d", dut.bias_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== -14'sd503) $fatal(1, "x mismatch tick 2 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== -14'sd587) $fatal(1, "eps mismatch tick 2 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.bias_q[0][0][2] !== -14'sd33) $fatal(1, "bias mismatch tick 2 l0 i2: got %0d", dut.bias_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 2 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.bias_q[0][0][3] !== 14'sd0) $fatal(1, "bias mismatch tick 2 l0 i3: got %0d", dut.bias_q[0][0][3]);
    if (dut.x_state_q[0][0][4] !== -14'sd36) $fatal(1, "x mismatch tick 2 l0 i4: got %0d", dut.x_state_q[0][0][4]);
    if (dut.eps_q[0][0][4] !== -14'sd126) $fatal(1, "eps mismatch tick 2 l0 i4: got %0d", dut.eps_q[0][0][4]);
    if (dut.bias_q[0][0][4] !== 14'sd63) $fatal(1, "bias mismatch tick 2 l0 i4: got %0d", dut.bias_q[0][0][4]);
    if (dut.x_state_q[0][0][5] !== -14'sd840) $fatal(1, "x mismatch tick 2 l0 i5: got %0d", dut.x_state_q[0][0][5]);
    if (dut.eps_q[0][0][5] !== -14'sd819) $fatal(1, "eps mismatch tick 2 l0 i5: got %0d", dut.eps_q[0][0][5]);
    if (dut.bias_q[0][0][5] !== -14'sd186) $fatal(1, "bias mismatch tick 2 l0 i5: got %0d", dut.bias_q[0][0][5]);
    if (dut.x_state_q[0][0][6] !== -14'sd425) $fatal(1, "x mismatch tick 2 l0 i6: got %0d", dut.x_state_q[0][0][6]);
    if (dut.eps_q[0][0][6] !== -14'sd486) $fatal(1, "eps mismatch tick 2 l0 i6: got %0d", dut.eps_q[0][0][6]);
    if (dut.bias_q[0][0][6] !== -14'sd36) $fatal(1, "bias mismatch tick 2 l0 i6: got %0d", dut.bias_q[0][0][6]);
    if (dut.x_state_q[0][0][7] !== -14'sd109) $fatal(1, "x mismatch tick 2 l0 i7: got %0d", dut.x_state_q[0][0][7]);
    if (dut.eps_q[0][0][7] !== -14'sd178) $fatal(1, "eps mismatch tick 2 l0 i7: got %0d", dut.eps_q[0][0][7]);
    if (dut.bias_q[0][0][7] !== 14'sd32) $fatal(1, "bias mismatch tick 2 l0 i7: got %0d", dut.bias_q[0][0][7]);
    if (dut.x_state_q[0][1][0] !== 14'sd124) $fatal(1, "x mismatch tick 2 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== 14'sd31) $fatal(1, "eps mismatch tick 2 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.bias_q[0][1][0] !== -14'sd125) $fatal(1, "bias mismatch tick 2 l1 i0: got %0d", dut.bias_q[0][1][0]);
    if (dut.x_state_q[0][1][1] !== 14'sd124) $fatal(1, "x mismatch tick 2 l1 i1: got %0d", dut.x_state_q[0][1][1]);
    if (dut.eps_q[0][1][1] !== 14'sd31) $fatal(1, "eps mismatch tick 2 l1 i1: got %0d", dut.eps_q[0][1][1]);
    if (dut.bias_q[0][1][1] !== -14'sd125) $fatal(1, "bias mismatch tick 2 l1 i1: got %0d", dut.bias_q[0][1][1]);
    if (dut.x_state_q[0][1][2] !== 14'sd183) $fatal(1, "x mismatch tick 2 l1 i2: got %0d", dut.x_state_q[0][1][2]);
    if (dut.eps_q[0][1][2] !== 14'sd203) $fatal(1, "eps mismatch tick 2 l1 i2: got %0d", dut.eps_q[0][1][2]);
    if (dut.bias_q[0][1][2] !== -14'sd185) $fatal(1, "bias mismatch tick 2 l1 i2: got %0d", dut.bias_q[0][1][2]);
    if (dut.x_state_q[0][1][3] !== 14'sd183) $fatal(1, "x mismatch tick 2 l1 i3: got %0d", dut.x_state_q[0][1][3]);
    if (dut.eps_q[0][1][3] !== 14'sd203) $fatal(1, "eps mismatch tick 2 l1 i3: got %0d", dut.eps_q[0][1][3]);
    if (dut.bias_q[0][1][3] !== -14'sd185) $fatal(1, "bias mismatch tick 2 l1 i3: got %0d", dut.bias_q[0][1][3]);
    if (dut.x_state_q[0][1][4] !== 14'sd132) $fatal(1, "x mismatch tick 2 l1 i4: got %0d", dut.x_state_q[0][1][4]);
    if (dut.eps_q[0][1][4] !== 14'sd333) $fatal(1, "eps mismatch tick 2 l1 i4: got %0d", dut.eps_q[0][1][4]);
    if (dut.bias_q[0][1][4] !== -14'sd134) $fatal(1, "bias mismatch tick 2 l1 i4: got %0d", dut.bias_q[0][1][4]);
    if (dut.x_state_q[0][1][5] !== 14'sd111) $fatal(1, "x mismatch tick 2 l1 i5: got %0d", dut.x_state_q[0][1][5]);
    if (dut.eps_q[0][1][5] !== 14'sd281) $fatal(1, "eps mismatch tick 2 l1 i5: got %0d", dut.eps_q[0][1][5]);
    if (dut.bias_q[0][1][5] !== -14'sd113) $fatal(1, "bias mismatch tick 2 l1 i5: got %0d", dut.bias_q[0][1][5]);
    if (dut.x_state_q[0][1][6] !== 14'sd111) $fatal(1, "x mismatch tick 2 l1 i6: got %0d", dut.x_state_q[0][1][6]);
    if (dut.eps_q[0][1][6] !== 14'sd281) $fatal(1, "eps mismatch tick 2 l1 i6: got %0d", dut.eps_q[0][1][6]);
    if (dut.bias_q[0][1][6] !== -14'sd113) $fatal(1, "bias mismatch tick 2 l1 i6: got %0d", dut.bias_q[0][1][6]);
    if (dut.x_state_q[0][1][7] !== 14'sd111) $fatal(1, "x mismatch tick 2 l1 i7: got %0d", dut.x_state_q[0][1][7]);
    if (dut.eps_q[0][1][7] !== 14'sd281) $fatal(1, "eps mismatch tick 2 l1 i7: got %0d", dut.eps_q[0][1][7]);
    if (dut.bias_q[0][1][7] !== -14'sd113) $fatal(1, "bias mismatch tick 2 l1 i7: got %0d", dut.bias_q[0][1][7]);
    if (dut.weight_q[0][0][0] !== 14'sd896) $fatal(1, "weight mismatch tick 2 pair0 e0: got %0d", dut.weight_q[0][0][0]);
    if (dut.weight_q[0][0][1] !== 14'sd896) $fatal(1, "weight mismatch tick 2 pair0 e1: got %0d", dut.weight_q[0][0][1]);
    if (dut.weight_q[0][0][2] !== 14'sd823) $fatal(1, "weight mismatch tick 2 pair0 e2: got %0d", dut.weight_q[0][0][2]);
    if (dut.weight_q[0][0][3] !== 14'sd823) $fatal(1, "weight mismatch tick 2 pair0 e3: got %0d", dut.weight_q[0][0][3]);
    if (dut.weight_q[0][0][4] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e4: got %0d", dut.weight_q[0][0][4]);
    if (dut.weight_q[0][0][5] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e5: got %0d", dut.weight_q[0][0][5]);
    if (dut.weight_q[0][0][6] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e6: got %0d", dut.weight_q[0][0][6]);
    if (dut.weight_q[0][0][7] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e7: got %0d", dut.weight_q[0][0][7]);
    if (dut.weight_q[0][0][8] !== 14'sd991) $fatal(1, "weight mismatch tick 2 pair0 e8: got %0d", dut.weight_q[0][0][8]);
    if (dut.weight_q[0][0][9] !== 14'sd991) $fatal(1, "weight mismatch tick 2 pair0 e9: got %0d", dut.weight_q[0][0][9]);
    if (dut.weight_q[0][0][10] !== 14'sd972) $fatal(1, "weight mismatch tick 2 pair0 e10: got %0d", dut.weight_q[0][0][10]);
    if (dut.weight_q[0][0][11] !== 14'sd972) $fatal(1, "weight mismatch tick 2 pair0 e11: got %0d", dut.weight_q[0][0][11]);
    if (dut.weight_q[0][0][12] !== 14'sd981) $fatal(1, "weight mismatch tick 2 pair0 e12: got %0d", dut.weight_q[0][0][12]);
    if (dut.weight_q[0][0][13] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e13: got %0d", dut.weight_q[0][0][13]);
    if (dut.weight_q[0][0][14] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e14: got %0d", dut.weight_q[0][0][14]);
    if (dut.weight_q[0][0][15] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e15: got %0d", dut.weight_q[0][0][15]);
    if (dut.weight_q[0][0][16] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e16: got %0d", dut.weight_q[0][0][16]);
    if (dut.weight_q[0][0][17] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e17: got %0d", dut.weight_q[0][0][17]);
    if (dut.weight_q[0][0][18] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e18: got %0d", dut.weight_q[0][0][18]);
    if (dut.weight_q[0][0][19] !== 14'sd869) $fatal(1, "weight mismatch tick 2 pair0 e19: got %0d", dut.weight_q[0][0][19]);
    if (dut.weight_q[0][0][20] !== 14'sd869) $fatal(1, "weight mismatch tick 2 pair0 e20: got %0d", dut.weight_q[0][0][20]);
    if (dut.weight_q[0][0][21] !== 14'sd898) $fatal(1, "weight mismatch tick 2 pair0 e21: got %0d", dut.weight_q[0][0][21]);
    if (dut.weight_q[0][0][22] !== 14'sd917) $fatal(1, "weight mismatch tick 2 pair0 e22: got %0d", dut.weight_q[0][0][22]);
    if (dut.weight_q[0][0][23] !== 14'sd917) $fatal(1, "weight mismatch tick 2 pair0 e23: got %0d", dut.weight_q[0][0][23]);
    if (dut.weight_q[0][0][24] !== 14'sd917) $fatal(1, "weight mismatch tick 2 pair0 e24: got %0d", dut.weight_q[0][0][24]);
    if (dut.weight_q[0][0][25] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e25: got %0d", dut.weight_q[0][0][25]);
    if (dut.weight_q[0][0][26] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e26: got %0d", dut.weight_q[0][0][26]);
    if (dut.weight_q[0][0][27] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e27: got %0d", dut.weight_q[0][0][27]);
    if (dut.weight_q[0][0][28] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e28: got %0d", dut.weight_q[0][0][28]);
    if (dut.weight_q[0][0][29] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e29: got %0d", dut.weight_q[0][0][29]);
    if (dut.weight_q[0][0][30] !== 14'sd1002) $fatal(1, "weight mismatch tick 2 pair0 e30: got %0d", dut.weight_q[0][0][30]);
    if (dut.weight_q[0][0][31] !== 14'sd1005) $fatal(1, "weight mismatch tick 2 pair0 e31: got %0d", dut.weight_q[0][0][31]);
    if (dut.weight_q[0][0][32] !== 14'sd1005) $fatal(1, "weight mismatch tick 2 pair0 e32: got %0d", dut.weight_q[0][0][32]);
    if (dut.weight_q[0][0][33] !== 14'sd1005) $fatal(1, "weight mismatch tick 2 pair0 e33: got %0d", dut.weight_q[0][0][33]);
    if (dut.weight_q[0][0][34] !== 14'sd940) $fatal(1, "weight mismatch tick 2 pair0 e34: got %0d", dut.weight_q[0][0][34]);
    if (dut.weight_q[0][0][35] !== 14'sd953) $fatal(1, "weight mismatch tick 2 pair0 e35: got %0d", dut.weight_q[0][0][35]);
    if (dut.weight_q[0][0][36] !== 14'sd953) $fatal(1, "weight mismatch tick 2 pair0 e36: got %0d", dut.weight_q[0][0][36]);
    if (dut.weight_q[0][0][37] !== 14'sd953) $fatal(1, "weight mismatch tick 2 pair0 e37: got %0d", dut.weight_q[0][0][37]);

    do_tick;  // Python reference tick 3
    if (dut.x_state_q[0][0][0] !== 14'sd288) $fatal(1, "x mismatch tick 3 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd162) $fatal(1, "eps mismatch tick 3 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.bias_q[0][0][0] !== 14'sd134) $fatal(1, "bias mismatch tick 3 l0 i0: got %0d", dut.bias_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd388) $fatal(1, "x mismatch tick 3 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd326) $fatal(1, "eps mismatch tick 3 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.bias_q[0][0][1] !== -14'sd127) $fatal(1, "bias mismatch tick 3 l0 i1: got %0d", dut.bias_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== -14'sd456) $fatal(1, "x mismatch tick 3 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== -14'sd470) $fatal(1, "eps mismatch tick 3 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.bias_q[0][0][2] !== -14'sd81) $fatal(1, "bias mismatch tick 3 l0 i2: got %0d", dut.bias_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 3 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 3 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.bias_q[0][0][3] !== 14'sd0) $fatal(1, "bias mismatch tick 3 l0 i3: got %0d", dut.bias_q[0][0][3]);
    if (dut.x_state_q[0][0][4] !== -14'sd26) $fatal(1, "x mismatch tick 3 l0 i4: got %0d", dut.x_state_q[0][0][4]);
    if (dut.eps_q[0][0][4] !== -14'sd99) $fatal(1, "eps mismatch tick 3 l0 i4: got %0d", dut.eps_q[0][0][4]);
    if (dut.bias_q[0][0][4] !== 14'sd52) $fatal(1, "bias mismatch tick 3 l0 i4: got %0d", dut.bias_q[0][0][4]);
    if (dut.x_state_q[0][0][5] !== -14'sd775) $fatal(1, "x mismatch tick 3 l0 i5: got %0d", dut.x_state_q[0][0][5]);
    if (dut.eps_q[0][0][5] !== -14'sd654) $fatal(1, "eps mismatch tick 3 l0 i5: got %0d", dut.eps_q[0][0][5]);
    if (dut.bias_q[0][0][5] !== -14'sd252) $fatal(1, "bias mismatch tick 3 l0 i5: got %0d", dut.bias_q[0][0][5]);
    if (dut.x_state_q[0][0][6] !== -14'sd386) $fatal(1, "x mismatch tick 3 l0 i6: got %0d", dut.x_state_q[0][0][6]);
    if (dut.eps_q[0][0][6] !== -14'sd389) $fatal(1, "eps mismatch tick 3 l0 i6: got %0d", dut.eps_q[0][0][6]);
    if (dut.bias_q[0][0][6] !== -14'sd76) $fatal(1, "bias mismatch tick 3 l0 i6: got %0d", dut.bias_q[0][0][6]);
    if (dut.x_state_q[0][0][7] !== -14'sd95) $fatal(1, "x mismatch tick 3 l0 i7: got %0d", dut.x_state_q[0][0][7]);
    if (dut.eps_q[0][0][7] !== -14'sd141) $fatal(1, "eps mismatch tick 3 l0 i7: got %0d", dut.eps_q[0][0][7]);
    if (dut.bias_q[0][0][7] !== 14'sd17) $fatal(1, "bias mismatch tick 3 l0 i7: got %0d", dut.bias_q[0][0][7]);
    if (dut.x_state_q[0][1][0] !== 14'sd123) $fatal(1, "x mismatch tick 3 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== 14'sd4) $fatal(1, "eps mismatch tick 3 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.bias_q[0][1][0] !== -14'sd125) $fatal(1, "bias mismatch tick 3 l1 i0: got %0d", dut.bias_q[0][1][0]);
    if (dut.x_state_q[0][1][1] !== 14'sd123) $fatal(1, "x mismatch tick 3 l1 i1: got %0d", dut.x_state_q[0][1][1]);
    if (dut.eps_q[0][1][1] !== 14'sd4) $fatal(1, "eps mismatch tick 3 l1 i1: got %0d", dut.eps_q[0][1][1]);
    if (dut.bias_q[0][1][1] !== -14'sd125) $fatal(1, "bias mismatch tick 3 l1 i1: got %0d", dut.bias_q[0][1][1]);
    if (dut.x_state_q[0][1][2] !== 14'sd168) $fatal(1, "x mismatch tick 3 l1 i2: got %0d", dut.x_state_q[0][1][2]);
    if (dut.eps_q[0][1][2] !== 14'sd143) $fatal(1, "eps mismatch tick 3 l1 i2: got %0d", dut.eps_q[0][1][2]);
    if (dut.bias_q[0][1][2] !== -14'sd171) $fatal(1, "bias mismatch tick 3 l1 i2: got %0d", dut.bias_q[0][1][2]);
    if (dut.x_state_q[0][1][3] !== 14'sd168) $fatal(1, "x mismatch tick 3 l1 i3: got %0d", dut.x_state_q[0][1][3]);
    if (dut.eps_q[0][1][3] !== 14'sd143) $fatal(1, "eps mismatch tick 3 l1 i3: got %0d", dut.eps_q[0][1][3]);
    if (dut.bias_q[0][1][3] !== -14'sd171) $fatal(1, "bias mismatch tick 3 l1 i3: got %0d", dut.bias_q[0][1][3]);
    if (dut.x_state_q[0][1][4] !== 14'sd105) $fatal(1, "x mismatch tick 3 l1 i4: got %0d", dut.x_state_q[0][1][4]);
    if (dut.eps_q[0][1][4] !== 14'sd266) $fatal(1, "eps mismatch tick 3 l1 i4: got %0d", dut.eps_q[0][1][4]);
    if (dut.bias_q[0][1][4] !== -14'sd108) $fatal(1, "bias mismatch tick 3 l1 i4: got %0d", dut.bias_q[0][1][4]);
    if (dut.x_state_q[0][1][5] !== 14'sd88) $fatal(1, "x mismatch tick 3 l1 i5: got %0d", dut.x_state_q[0][1][5]);
    if (dut.eps_q[0][1][5] !== 14'sd224) $fatal(1, "eps mismatch tick 3 l1 i5: got %0d", dut.eps_q[0][1][5]);
    if (dut.bias_q[0][1][5] !== -14'sd91) $fatal(1, "bias mismatch tick 3 l1 i5: got %0d", dut.bias_q[0][1][5]);
    if (dut.x_state_q[0][1][6] !== 14'sd88) $fatal(1, "x mismatch tick 3 l1 i6: got %0d", dut.x_state_q[0][1][6]);
    if (dut.eps_q[0][1][6] !== 14'sd224) $fatal(1, "eps mismatch tick 3 l1 i6: got %0d", dut.eps_q[0][1][6]);
    if (dut.bias_q[0][1][6] !== -14'sd91) $fatal(1, "bias mismatch tick 3 l1 i6: got %0d", dut.bias_q[0][1][6]);
    if (dut.x_state_q[0][1][7] !== 14'sd88) $fatal(1, "x mismatch tick 3 l1 i7: got %0d", dut.x_state_q[0][1][7]);
    if (dut.eps_q[0][1][7] !== 14'sd224) $fatal(1, "eps mismatch tick 3 l1 i7: got %0d", dut.eps_q[0][1][7]);
    if (dut.bias_q[0][1][7] !== -14'sd91) $fatal(1, "bias mismatch tick 3 l1 i7: got %0d", dut.bias_q[0][1][7]);
    if (dut.weight_q[0][0][0] !== 14'sd896) $fatal(1, "weight mismatch tick 3 pair0 e0: got %0d", dut.weight_q[0][0][0]);
    if (dut.weight_q[0][0][1] !== 14'sd896) $fatal(1, "weight mismatch tick 3 pair0 e1: got %0d", dut.weight_q[0][0][1]);
    if (dut.weight_q[0][0][2] !== 14'sd827) $fatal(1, "weight mismatch tick 3 pair0 e2: got %0d", dut.weight_q[0][0][2]);
    if (dut.weight_q[0][0][3] !== 14'sd827) $fatal(1, "weight mismatch tick 3 pair0 e3: got %0d", dut.weight_q[0][0][3]);
    if (dut.weight_q[0][0][4] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e4: got %0d", dut.weight_q[0][0][4]);
    if (dut.weight_q[0][0][5] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e5: got %0d", dut.weight_q[0][0][5]);
    if (dut.weight_q[0][0][6] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e6: got %0d", dut.weight_q[0][0][6]);
    if (dut.weight_q[0][0][7] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e7: got %0d", dut.weight_q[0][0][7]);
    if (dut.weight_q[0][0][8] !== 14'sd991) $fatal(1, "weight mismatch tick 3 pair0 e8: got %0d", dut.weight_q[0][0][8]);
    if (dut.weight_q[0][0][9] !== 14'sd991) $fatal(1, "weight mismatch tick 3 pair0 e9: got %0d", dut.weight_q[0][0][9]);
    if (dut.weight_q[0][0][10] !== 14'sd972) $fatal(1, "weight mismatch tick 3 pair0 e10: got %0d", dut.weight_q[0][0][10]);
    if (dut.weight_q[0][0][11] !== 14'sd972) $fatal(1, "weight mismatch tick 3 pair0 e11: got %0d", dut.weight_q[0][0][11]);
    if (dut.weight_q[0][0][12] !== 14'sd981) $fatal(1, "weight mismatch tick 3 pair0 e12: got %0d", dut.weight_q[0][0][12]);
    if (dut.weight_q[0][0][13] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e13: got %0d", dut.weight_q[0][0][13]);
    if (dut.weight_q[0][0][14] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e14: got %0d", dut.weight_q[0][0][14]);
    if (dut.weight_q[0][0][15] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e15: got %0d", dut.weight_q[0][0][15]);
    if (dut.weight_q[0][0][16] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e16: got %0d", dut.weight_q[0][0][16]);
    if (dut.weight_q[0][0][17] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e17: got %0d", dut.weight_q[0][0][17]);
    if (dut.weight_q[0][0][18] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e18: got %0d", dut.weight_q[0][0][18]);
    if (dut.weight_q[0][0][19] !== 14'sd869) $fatal(1, "weight mismatch tick 3 pair0 e19: got %0d", dut.weight_q[0][0][19]);
    if (dut.weight_q[0][0][20] !== 14'sd869) $fatal(1, "weight mismatch tick 3 pair0 e20: got %0d", dut.weight_q[0][0][20]);
    if (dut.weight_q[0][0][21] !== 14'sd898) $fatal(1, "weight mismatch tick 3 pair0 e21: got %0d", dut.weight_q[0][0][21]);
    if (dut.weight_q[0][0][22] !== 14'sd917) $fatal(1, "weight mismatch tick 3 pair0 e22: got %0d", dut.weight_q[0][0][22]);
    if (dut.weight_q[0][0][23] !== 14'sd917) $fatal(1, "weight mismatch tick 3 pair0 e23: got %0d", dut.weight_q[0][0][23]);
    if (dut.weight_q[0][0][24] !== 14'sd917) $fatal(1, "weight mismatch tick 3 pair0 e24: got %0d", dut.weight_q[0][0][24]);
    if (dut.weight_q[0][0][25] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e25: got %0d", dut.weight_q[0][0][25]);
    if (dut.weight_q[0][0][26] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e26: got %0d", dut.weight_q[0][0][26]);
    if (dut.weight_q[0][0][27] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e27: got %0d", dut.weight_q[0][0][27]);
    if (dut.weight_q[0][0][28] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e28: got %0d", dut.weight_q[0][0][28]);
    if (dut.weight_q[0][0][29] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e29: got %0d", dut.weight_q[0][0][29]);
    if (dut.weight_q[0][0][30] !== 14'sd1002) $fatal(1, "weight mismatch tick 3 pair0 e30: got %0d", dut.weight_q[0][0][30]);
    if (dut.weight_q[0][0][31] !== 14'sd1005) $fatal(1, "weight mismatch tick 3 pair0 e31: got %0d", dut.weight_q[0][0][31]);
    if (dut.weight_q[0][0][32] !== 14'sd1005) $fatal(1, "weight mismatch tick 3 pair0 e32: got %0d", dut.weight_q[0][0][32]);
    if (dut.weight_q[0][0][33] !== 14'sd1005) $fatal(1, "weight mismatch tick 3 pair0 e33: got %0d", dut.weight_q[0][0][33]);
    if (dut.weight_q[0][0][34] !== 14'sd940) $fatal(1, "weight mismatch tick 3 pair0 e34: got %0d", dut.weight_q[0][0][34]);
    if (dut.weight_q[0][0][35] !== 14'sd953) $fatal(1, "weight mismatch tick 3 pair0 e35: got %0d", dut.weight_q[0][0][35]);
    if (dut.weight_q[0][0][36] !== 14'sd953) $fatal(1, "weight mismatch tick 3 pair0 e36: got %0d", dut.weight_q[0][0][36]);
    if (dut.weight_q[0][0][37] !== 14'sd953) $fatal(1, "weight mismatch tick 3 pair0 e37: got %0d", dut.weight_q[0][0][37]);

    $display("PASS tb_local_neighbor_8x8_degree4_n1_seq_q4_10_learn_equiv");
    $finish;
  end
endmodule

`default_nettype wire
