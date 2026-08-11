`timescale 1ns/1ps
`default_nettype none

module tb_local_neighbor_one_neuron_degree4_seq_q4_10_learn_equiv;
  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic state_reset_i = 1'b0;
  logic tick_i = 1'b0;
  logic learn_enable_i = 1'b1;
  logic signed [13:0] alpha_q_i = 14'sd102;
  logic signed [13:0] gamma_q_i = 14'sd102;
  logic load_x_i = 1'b0;
  logic [0:0] load_network_i = '0;
  logic [1:0] load_layer_i = '0;
  logic [1:0] load_index_i = '0;
  logic signed [13:0] load_value_q_i = 14'sd0;
  logic tick_o;
  logic signed [55:0] final_x_flat_q_o;
  logic [31:0] active_edges_per_network_o;
  logic [31:0] logical_neurons_total_o;

  always #5 clk = ~clk;

  local_neighbor_one_neuron_degree4_seq_q4_10 #(.ACT_KIND(1)) dut (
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

  task automatic load_x(input logic [1:0] layer, input logic [1:0] idx, input logic signed [13:0] value);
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

    if (active_edges_per_network_o !== 32'd8) $fatal(1, "edge count mismatch");
    if (logical_neurons_total_o !== 32'd9) $fatal(1, "neuron count mismatch");
    load_x(2'd0, 2'd0, 14'sd1024);
    load_x(2'd0, 2'd1, -14'sd512);
    load_x(2'd0, 2'd2, 14'sd256);
    load_x(2'd0, 2'd3, 14'sd0);

    do_tick;  // Python reference tick 1
    if (dut.x_state_q[0][0][0] !== 14'sd793) $fatal(1, "x mismatch tick 1 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd1024) $fatal(1, "eps mismatch tick 1 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.bias_q[0][0][0] !== 14'sd102) $fatal(1, "bias mismatch tick 1 l0 i0: got %0d", dut.bias_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd461) $fatal(1, "x mismatch tick 1 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd512) $fatal(1, "eps mismatch tick 1 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.bias_q[0][0][1] !== -14'sd52) $fatal(1, "bias mismatch tick 1 l0 i1: got %0d", dut.bias_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== 14'sd102) $fatal(1, "x mismatch tick 1 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== 14'sd256) $fatal(1, "eps mismatch tick 1 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.bias_q[0][0][2] !== 14'sd26) $fatal(1, "bias mismatch tick 1 l0 i2: got %0d", dut.bias_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 1 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.bias_q[0][0][3] !== 14'sd0) $fatal(1, "bias mismatch tick 1 l0 i3: got %0d", dut.bias_q[0][0][3]);
    if (dut.x_state_q[0][1][0] !== 14'sd128) $fatal(1, "x mismatch tick 1 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== -14'sd1280) $fatal(1, "eps mismatch tick 1 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.bias_q[0][1][0] !== -14'sd128) $fatal(1, "bias mismatch tick 1 l1 i0: got %0d", dut.bias_q[0][1][0]);
    if (dut.x_state_q[0][2][0] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i0: got %0d", dut.x_state_q[0][2][0]);
    if (dut.eps_q[0][2][0] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i0: got %0d", dut.eps_q[0][2][0]);
    if (dut.bias_q[0][2][0] !== 14'sd0) $fatal(1, "bias mismatch tick 1 l2 i0: got %0d", dut.bias_q[0][2][0]);
    if (dut.x_state_q[0][2][1] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i1: got %0d", dut.x_state_q[0][2][1]);
    if (dut.eps_q[0][2][1] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i1: got %0d", dut.eps_q[0][2][1]);
    if (dut.bias_q[0][2][1] !== 14'sd0) $fatal(1, "bias mismatch tick 1 l2 i1: got %0d", dut.bias_q[0][2][1]);
    if (dut.x_state_q[0][2][2] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i2: got %0d", dut.x_state_q[0][2][2]);
    if (dut.eps_q[0][2][2] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i2: got %0d", dut.eps_q[0][2][2]);
    if (dut.bias_q[0][2][2] !== 14'sd0) $fatal(1, "bias mismatch tick 1 l2 i2: got %0d", dut.bias_q[0][2][2]);
    if (dut.x_state_q[0][2][3] !== 14'sd0) $fatal(1, "x mismatch tick 1 l2 i3: got %0d", dut.x_state_q[0][2][3]);
    if (dut.eps_q[0][2][3] !== 14'sd0) $fatal(1, "eps mismatch tick 1 l2 i3: got %0d", dut.eps_q[0][2][3]);
    if (dut.bias_q[0][2][3] !== 14'sd0) $fatal(1, "bias mismatch tick 1 l2 i3: got %0d", dut.bias_q[0][2][3]);
    if (dut.weight_q[0][0][0] !== 14'sd895) $fatal(1, "weight mismatch tick 1 pair0 e0: got %0d", dut.weight_q[0][0][0]);
    if (dut.weight_q[0][0][1] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e1: got %0d", dut.weight_q[0][0][1]);
    if (dut.weight_q[0][0][2] !== 14'sd991) $fatal(1, "weight mismatch tick 1 pair0 e2: got %0d", dut.weight_q[0][0][2]);
    if (dut.weight_q[0][0][3] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair0 e3: got %0d", dut.weight_q[0][0][3]);
    if (dut.weight_q[0][1][0] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair1 e0: got %0d", dut.weight_q[0][1][0]);
    if (dut.weight_q[0][1][1] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair1 e1: got %0d", dut.weight_q[0][1][1]);
    if (dut.weight_q[0][1][2] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair1 e2: got %0d", dut.weight_q[0][1][2]);
    if (dut.weight_q[0][1][3] !== 14'sd1024) $fatal(1, "weight mismatch tick 1 pair1 e3: got %0d", dut.weight_q[0][1][3]);

    do_tick;  // Python reference tick 2
    if (dut.x_state_q[0][0][0] !== 14'sd676) $fatal(1, "x mismatch tick 2 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd691) $fatal(1, "eps mismatch tick 2 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.bias_q[0][0][0] !== 14'sd171) $fatal(1, "bias mismatch tick 2 l0 i0: got %0d", dut.bias_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd420) $fatal(1, "x mismatch tick 2 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd409) $fatal(1, "eps mismatch tick 2 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.bias_q[0][0][1] !== -14'sd94) $fatal(1, "bias mismatch tick 2 l0 i1: got %0d", dut.bias_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== 14'sd42) $fatal(1, "x mismatch tick 2 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== 14'sd76) $fatal(1, "eps mismatch tick 2 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.bias_q[0][0][2] !== 14'sd34) $fatal(1, "bias mismatch tick 2 l0 i2: got %0d", dut.bias_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 2 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 2 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.bias_q[0][0][3] !== 14'sd0) $fatal(1, "bias mismatch tick 2 l0 i3: got %0d", dut.bias_q[0][0][3]);
    if (dut.x_state_q[0][1][0] !== 14'sd130) $fatal(1, "x mismatch tick 2 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== -14'sd536) $fatal(1, "eps mismatch tick 2 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.bias_q[0][1][0] !== -14'sd182) $fatal(1, "bias mismatch tick 2 l1 i0: got %0d", dut.bias_q[0][1][0]);
    if (dut.x_state_q[0][2][0] !== 14'sd13) $fatal(1, "x mismatch tick 2 l2 i0: got %0d", dut.x_state_q[0][2][0]);
    if (dut.eps_q[0][2][0] !== -14'sd128) $fatal(1, "eps mismatch tick 2 l2 i0: got %0d", dut.eps_q[0][2][0]);
    if (dut.bias_q[0][2][0] !== -14'sd14) $fatal(1, "bias mismatch tick 2 l2 i0: got %0d", dut.bias_q[0][2][0]);
    if (dut.x_state_q[0][2][1] !== 14'sd13) $fatal(1, "x mismatch tick 2 l2 i1: got %0d", dut.x_state_q[0][2][1]);
    if (dut.eps_q[0][2][1] !== -14'sd128) $fatal(1, "eps mismatch tick 2 l2 i1: got %0d", dut.eps_q[0][2][1]);
    if (dut.bias_q[0][2][1] !== -14'sd14) $fatal(1, "bias mismatch tick 2 l2 i1: got %0d", dut.bias_q[0][2][1]);
    if (dut.x_state_q[0][2][2] !== 14'sd13) $fatal(1, "x mismatch tick 2 l2 i2: got %0d", dut.x_state_q[0][2][2]);
    if (dut.eps_q[0][2][2] !== -14'sd128) $fatal(1, "eps mismatch tick 2 l2 i2: got %0d", dut.eps_q[0][2][2]);
    if (dut.bias_q[0][2][2] !== -14'sd14) $fatal(1, "bias mismatch tick 2 l2 i2: got %0d", dut.bias_q[0][2][2]);
    if (dut.x_state_q[0][2][3] !== 14'sd13) $fatal(1, "x mismatch tick 2 l2 i3: got %0d", dut.x_state_q[0][2][3]);
    if (dut.eps_q[0][2][3] !== -14'sd128) $fatal(1, "eps mismatch tick 2 l2 i3: got %0d", dut.eps_q[0][2][3]);
    if (dut.bias_q[0][2][3] !== -14'sd14) $fatal(1, "bias mismatch tick 2 l2 i3: got %0d", dut.bias_q[0][2][3]);
    if (dut.weight_q[0][0][0] !== 14'sd852) $fatal(1, "weight mismatch tick 2 pair0 e0: got %0d", dut.weight_q[0][0][0]);
    if (dut.weight_q[0][0][1] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e1: got %0d", dut.weight_q[0][0][1]);
    if (dut.weight_q[0][0][2] !== 14'sd985) $fatal(1, "weight mismatch tick 2 pair0 e2: got %0d", dut.weight_q[0][0][2]);
    if (dut.weight_q[0][0][3] !== 14'sd1024) $fatal(1, "weight mismatch tick 2 pair0 e3: got %0d", dut.weight_q[0][0][3]);
    if (dut.weight_q[0][1][0] !== 14'sd1021) $fatal(1, "weight mismatch tick 2 pair1 e0: got %0d", dut.weight_q[0][1][0]);
    if (dut.weight_q[0][1][1] !== 14'sd1021) $fatal(1, "weight mismatch tick 2 pair1 e1: got %0d", dut.weight_q[0][1][1]);
    if (dut.weight_q[0][1][2] !== 14'sd1021) $fatal(1, "weight mismatch tick 2 pair1 e2: got %0d", dut.weight_q[0][1][2]);
    if (dut.weight_q[0][1][3] !== 14'sd1021) $fatal(1, "weight mismatch tick 2 pair1 e3: got %0d", dut.weight_q[0][1][3]);

    do_tick;  // Python reference tick 3
    if (dut.x_state_q[0][0][0] !== 14'sd600) $fatal(1, "x mismatch tick 3 l0 i0: got %0d", dut.x_state_q[0][0][0]);
    if (dut.eps_q[0][0][0] !== 14'sd505) $fatal(1, "eps mismatch tick 3 l0 i0: got %0d", dut.eps_q[0][0][0]);
    if (dut.bias_q[0][0][0] !== 14'sd221) $fatal(1, "bias mismatch tick 3 l0 i0: got %0d", dut.bias_q[0][0][0]);
    if (dut.x_state_q[0][0][1] !== -14'sd388) $fatal(1, "x mismatch tick 3 l0 i1: got %0d", dut.x_state_q[0][0][1]);
    if (dut.eps_q[0][0][1] !== -14'sd326) $fatal(1, "eps mismatch tick 3 l0 i1: got %0d", dut.eps_q[0][0][1]);
    if (dut.bias_q[0][0][1] !== -14'sd127) $fatal(1, "bias mismatch tick 3 l0 i1: got %0d", dut.bias_q[0][0][1]);
    if (dut.x_state_q[0][0][2] !== 14'sd12) $fatal(1, "x mismatch tick 3 l0 i2: got %0d", dut.x_state_q[0][0][2]);
    if (dut.eps_q[0][0][2] !== 14'sd8) $fatal(1, "eps mismatch tick 3 l0 i2: got %0d", dut.eps_q[0][0][2]);
    if (dut.bias_q[0][0][2] !== 14'sd35) $fatal(1, "bias mismatch tick 3 l0 i2: got %0d", dut.bias_q[0][0][2]);
    if (dut.x_state_q[0][0][3] !== 14'sd0) $fatal(1, "x mismatch tick 3 l0 i3: got %0d", dut.x_state_q[0][0][3]);
    if (dut.eps_q[0][0][3] !== 14'sd0) $fatal(1, "eps mismatch tick 3 l0 i3: got %0d", dut.eps_q[0][0][3]);
    if (dut.bias_q[0][0][3] !== 14'sd0) $fatal(1, "bias mismatch tick 3 l0 i3: got %0d", dut.bias_q[0][0][3]);
    if (dut.x_state_q[0][1][0] !== 14'sd116) $fatal(1, "x mismatch tick 3 l1 i0: got %0d", dut.x_state_q[0][1][0]);
    if (dut.eps_q[0][1][0] !== -14'sd290) $fatal(1, "eps mismatch tick 3 l1 i0: got %0d", dut.eps_q[0][1][0]);
    if (dut.bias_q[0][1][0] !== -14'sd212) $fatal(1, "bias mismatch tick 3 l1 i0: got %0d", dut.bias_q[0][1][0]);
    if (dut.x_state_q[0][2][0] !== 14'sd23) $fatal(1, "x mismatch tick 3 l2 i0: got %0d", dut.x_state_q[0][2][0]);
    if (dut.eps_q[0][2][0] !== -14'sd103) $fatal(1, "eps mismatch tick 3 l2 i0: got %0d", dut.eps_q[0][2][0]);
    if (dut.bias_q[0][2][0] !== -14'sd25) $fatal(1, "bias mismatch tick 3 l2 i0: got %0d", dut.bias_q[0][2][0]);
    if (dut.x_state_q[0][2][1] !== 14'sd23) $fatal(1, "x mismatch tick 3 l2 i1: got %0d", dut.x_state_q[0][2][1]);
    if (dut.eps_q[0][2][1] !== -14'sd103) $fatal(1, "eps mismatch tick 3 l2 i1: got %0d", dut.eps_q[0][2][1]);
    if (dut.bias_q[0][2][1] !== -14'sd25) $fatal(1, "bias mismatch tick 3 l2 i1: got %0d", dut.bias_q[0][2][1]);
    if (dut.x_state_q[0][2][2] !== 14'sd23) $fatal(1, "x mismatch tick 3 l2 i2: got %0d", dut.x_state_q[0][2][2]);
    if (dut.eps_q[0][2][2] !== -14'sd103) $fatal(1, "eps mismatch tick 3 l2 i2: got %0d", dut.eps_q[0][2][2]);
    if (dut.bias_q[0][2][2] !== -14'sd25) $fatal(1, "bias mismatch tick 3 l2 i2: got %0d", dut.bias_q[0][2][2]);
    if (dut.x_state_q[0][2][3] !== 14'sd23) $fatal(1, "x mismatch tick 3 l2 i3: got %0d", dut.x_state_q[0][2][3]);
    if (dut.eps_q[0][2][3] !== -14'sd103) $fatal(1, "eps mismatch tick 3 l2 i3: got %0d", dut.eps_q[0][2][3]);
    if (dut.bias_q[0][2][3] !== -14'sd25) $fatal(1, "bias mismatch tick 3 l2 i3: got %0d", dut.bias_q[0][2][3]);
    if (dut.weight_q[0][0][0] !== 14'sd831) $fatal(1, "weight mismatch tick 3 pair0 e0: got %0d", dut.weight_q[0][0][0]);
    if (dut.weight_q[0][0][1] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e1: got %0d", dut.weight_q[0][0][1]);
    if (dut.weight_q[0][0][2] !== 14'sd983) $fatal(1, "weight mismatch tick 3 pair0 e2: got %0d", dut.weight_q[0][0][2]);
    if (dut.weight_q[0][0][3] !== 14'sd1024) $fatal(1, "weight mismatch tick 3 pair0 e3: got %0d", dut.weight_q[0][0][3]);
    if (dut.weight_q[0][1][0] !== 14'sd1019) $fatal(1, "weight mismatch tick 3 pair1 e0: got %0d", dut.weight_q[0][1][0]);
    if (dut.weight_q[0][1][1] !== 14'sd1019) $fatal(1, "weight mismatch tick 3 pair1 e1: got %0d", dut.weight_q[0][1][1]);
    if (dut.weight_q[0][1][2] !== 14'sd1019) $fatal(1, "weight mismatch tick 3 pair1 e2: got %0d", dut.weight_q[0][1][2]);
    if (dut.weight_q[0][1][3] !== 14'sd1019) $fatal(1, "weight mismatch tick 3 pair1 e3: got %0d", dut.weight_q[0][1][3]);

    $display("PASS tb_local_neighbor_one_neuron_degree4_seq_q4_10_learn_equiv");
    $finish;
  end
endmodule

`default_nettype wire
