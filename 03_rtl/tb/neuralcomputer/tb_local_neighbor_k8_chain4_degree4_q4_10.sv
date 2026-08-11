`timescale 1ns/1ps
`default_nettype none

module tb_local_neighbor_k8_chain4_degree4_q4_10;
  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic state_reset_i = 1'b0;
  logic tick_i = 1'b0;
  logic learn_enable_i = 1'b0;
  logic signed [13:0] alpha_q_i = 14'sd102;  // ~0.1
  logic signed [13:0] gamma_q_i = 14'sd102;  // ~0.1
  logic load_x_i = 1'b0;
  logic [2:0] load_network_i = 3'd0;
  logic [1:0] load_layer_i = 2'd0;
  logic [2:0] load_index_i = 3'd0;
  logic signed [13:0] load_value_q_i = 14'sd0;
  logic tick_o;
  logic signed [559:0] final_x_flat_q_o;
  logic [31:0] active_edges_per_network_o;
  logic [31:0] logical_neurons_total_o;

  always #5 clk = ~clk;

  local_neighbor_k8_chain4_degree4_q4_10 dut (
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

  initial begin
    repeat (2) @(posedge clk);
    rst_n = 1'b1;
    repeat (1) @(posedge clk);

    if (active_edges_per_network_o !== 32'd114) begin
      $fatal(1, "active edge count mismatch: %0d", active_edges_per_network_o);
    end
    if (logical_neurons_total_o !== 32'd160) begin
      $fatal(1, "logical neuron count mismatch: %0d", logical_neurons_total_o);
    end

    @(negedge clk);
    load_network_i = 3'd0;
    load_layer_i = 2'd0;
    load_index_i = 3'd0;
    load_value_q_i = 14'sd1024;
    load_x_i = 1'b1;
    @(posedge clk);
    @(negedge clk);
    load_x_i = 1'b0;

    #1;
    if (dut.x_state_q[0][0][0] !== 14'sd1024) begin
      $fatal(1, "load/internal x mismatch: %0d", dut.x_state_q[0][0][0]);
    end

    @(negedge clk);
    tick_i = 1'b1;
    @(posedge clk);
    @(negedge clk);
    tick_i = 1'b0;
    @(posedge clk);
    #1;

    if (tick_o !== 1'b0) begin
      $fatal(1, "tick_o should be one-cycle pulse");
    end

    #1;
    if (dut.eps_q[0][1][0] === 14'sd0) begin
      $fatal(1, "expected nonzero layer-1 prediction error after tick");
    end

    $display("PASS tb_local_neighbor_k8_chain4_degree4_q4_10");
    $finish;
  end
endmodule

`default_nettype wire
