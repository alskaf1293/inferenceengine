// ======================================================================
// tb_cartpole_online_value_ops.sv
//
// File-driven replay of CartPole online value-kernel operations. DATA rows:
//   op_index ticks alpha gamma clamp_bottom top[0:3] bottom[0:1]
//
// The testbench preserves RTL network state and weights across rows. Initial
// weights come from theta_init_pkg.sv, generated from the CartPole artifact.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_cartpole_online_value_ops #(
  parameter int K0 = 2,
  parameter int K1 = 8,
  parameter int K2 = 4,
  parameter int MAX_K = 8,
  parameter int OPS = 40
);
  `include "03_rtl/tb/common/tb_logger.sv"

  localparam int NUM_LAYERS = 3;
  localparam int K_LUT[NUM_LAYERS] = '{K0, K1, K2};
  localparam act_kind_e ACT_LUT[NUM_LAYERS] = '{ACT_RELU, ACT_LINEAR, ACT_LINEAR};

  logic clk, rst_n;
  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  function automatic [31:0] f2b(input real r);
    f2b = real_to_f32(r);
  endfunction

  function automatic real b2f(input [31:0] b);
    int unsigned u;
    u = b;
    return f32_to_real(u);
  endfunction

  logic start_tick, busy_o, done_o;
  logic [31:0] alpha_ieee, gamma_ieee;
  logic [NUM_LAYERS-1:0][MAX_K-1:0] x_set_en_all;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] x_obs_flat_all;

  pc_network_nlayer #(
    .NUM_LAYERS(NUM_LAYERS),
    .MAX_K(MAX_K),
    .K_LUT(K_LUT),
    .M0(0),
    .ACT_LUT(ACT_LUT)
  ) uut (
    .clk(clk),
    .rst_n(rst_n),
    .start_tick(start_tick),
    .state_reset_i(1'b0),
    .alpha_ieee(alpha_ieee),
    .gamma_ieee(gamma_ieee),
    .x_set_en_all(x_set_en_all),
    .x_obs_flat_all(x_obs_flat_all),
    .busy_o(busy_o),
    .done_o(done_o)
  );

  logic done_q, done_edge;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      done_q <= 1'b0;
      done_edge <= 1'b0;
    end else begin
      done_q <= done_o;
      if (done_o & ~done_q) done_edge <= 1'b1;
    end
  end

  task automatic reset_dut();
    rst_n = 1'b0;
    start_tick = 1'b0;
    alpha_ieee = f2b(0.0);
    gamma_ieee = f2b(0.1);
    x_set_en_all = '0;
    x_obs_flat_all = '0;
    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (5) @(posedge clk);
  endtask

  task automatic clear_clamps();
    x_set_en_all = '0;
    x_obs_flat_all = '0;
  endtask

  task automatic set_op(input real alpha_r, input real gamma_r,
                        input bit clamp_bottom,
                        input real top [MAX_K],
                        input real bottom [MAX_K]);
    clear_clamps();
    alpha_ieee = f2b(alpha_r);
    gamma_ieee = f2b(gamma_r);
    for (int i = 0; i < K2; i++) begin
      x_set_en_all[2][i] = 1'b1;
      x_obs_flat_all[2][32*i +: 32] = f2b(top[i]);
    end
    if (clamp_bottom) begin
      for (int i = 0; i < K0; i++) begin
        x_set_en_all[0][i] = 1'b1;
        x_obs_flat_all[0][32*i +: 32] = f2b(bottom[i]);
      end
    end
  endtask

  task automatic do_tick();
    int guard;
    guard = 0;
    done_edge = 1'b0;
    @(posedge clk) start_tick = 1'b1;
    @(posedge clk) start_tick = 1'b0;
    while (!done_edge) begin
      @(posedge clk);
      guard++;
      if (guard > 8192) $fatal(1, "[TB] tick deadlock");
    end
    @(posedge clk);
  endtask

  task automatic run_ticks(input int ticks);
    for (int t = 0; t < ticks; t++) do_tick();
  endtask

  task automatic write_row(input int op_index);
    csv_row($sformatf(
      "%0d,%0.9f,%0.9f",
      op_index,
      b2f(uut.x_state_global[0][0]),
      b2f(uut.x_state_global[0][1])
    ));
  endtask

  initial begin
    string data_path, csv_path;
    int fd, op_index, ticks, clamp_bottom_i, code;
    real alpha_r, gamma_r;
    real top [MAX_K];
    real bottom [MAX_K];

    data_path = "runs/cartpole_online_ops/value_ops.dat";
    csv_path = "runs/cartpole_online_ops/value_ops_rtl.csv";
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", csv_path));

    reset_dut();

    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);
    csv_open(csv_path, "op_index,out_0,out_1");

    for (int row = 0; row < OPS; row++) begin
      for (int i = 0; i < MAX_K; i++) begin
        top[i] = 0.0;
        bottom[i] = 0.0;
      end
      code = $fscanf(fd, "%d %d %f %f %d", op_index, ticks, alpha_r, gamma_r, clamp_bottom_i);
      if (code != 5) $fatal(1, "[TB] malformed op header row=%0d code=%0d", row, code);
      for (int i = 0; i < K2; i++) begin
        code = $fscanf(fd, "%f", top[i]);
        if (code != 1) $fatal(1, "[TB] malformed top row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < K0; i++) begin
        code = $fscanf(fd, "%f", bottom[i]);
        if (code != 1) $fatal(1, "[TB] malformed bottom row=%0d i=%0d", row, i);
      end
      set_op(alpha_r, gamma_r, clamp_bottom_i != 0, top, bottom);
      run_ticks(ticks);
      write_row(op_index);
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
