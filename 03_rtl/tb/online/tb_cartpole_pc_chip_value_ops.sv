// ======================================================================
// tb_cartpole_pc_chip_value_ops.sv
//
// File-driven replay through cartpole_pc_chip_top. DATA rows:
//   op_index ticks alpha gamma clamp_bottom top[0:3] bottom[0:1]
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_cartpole_pc_chip_value_ops #(
  parameter int HIDDEN = 8,
  parameter int OPS = 20
);
  `include "03_rtl/tb/common/tb_logger.sv"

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

  logic start_i, reset_state_i, clamp_top_i, clamp_bottom_i;
  logic busy_o, done_o;
  logic [15:0] tick_count_i;
  logic [31:0] alpha_ieee_i, gamma_ieee_i;
  logic [4*32-1:0] obs_top_flat_i;
  logic [2*32-1:0] bottom_obs_flat_i;
  logic [2*32-1:0] action_bottom_flat_o;

  cartpole_pc_chip_top #(
    .HIDDEN(HIDDEN)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .start_i(start_i),
    .reset_state_i(reset_state_i),
    .tick_count_i(tick_count_i),
    .alpha_ieee_i(alpha_ieee_i),
    .gamma_ieee_i(gamma_ieee_i),
    .clamp_top_i(clamp_top_i),
    .clamp_bottom_i(clamp_bottom_i),
    .obs_top_flat_i(obs_top_flat_i),
    .bottom_obs_flat_i(bottom_obs_flat_i),
    .busy_o(busy_o),
    .done_o(done_o),
    .action_bottom_flat_o(action_bottom_flat_o)
  );

  task automatic reset_dut();
    rst_n = 1'b0;
    start_i = 1'b0;
    reset_state_i = 1'b0;
    clamp_top_i = 1'b0;
    clamp_bottom_i = 1'b0;
    tick_count_i = '0;
    alpha_ieee_i = f2b(0.0);
    gamma_ieee_i = f2b(0.1);
    obs_top_flat_i = '0;
    bottom_obs_flat_i = '0;
    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (5) @(posedge clk);
  endtask

  task automatic set_op(
    input int ticks,
    input real alpha_r,
    input real gamma_r,
    input bit clamp_bottom,
    input real top [4],
    input real bottom [2]
  );
    tick_count_i = ticks[15:0];
    alpha_ieee_i = f2b(alpha_r);
    gamma_ieee_i = f2b(gamma_r);
    clamp_top_i = 1'b1;
    clamp_bottom_i = clamp_bottom;
    reset_state_i = 1'b0;
    for (int i = 0; i < 4; i++) begin
      obs_top_flat_i[32*i +: 32] = f2b(top[i]);
    end
    for (int i = 0; i < 2; i++) begin
      bottom_obs_flat_i[32*i +: 32] = f2b(bottom[i]);
    end
  endtask

  task automatic run_op();
    int guard;
    guard = 0;
    @(posedge clk) start_i = 1'b1;
    @(posedge clk) start_i = 1'b0;
    while (!done_o) begin
      @(posedge clk);
      guard++;
      if (guard > 65536) $fatal(1, "[TB] chip op deadlock");
    end
    @(posedge clk);
  endtask

  task automatic write_row(input int op_index);
    csv_row($sformatf(
      "%0d,%0.9f,%0.9f",
      op_index,
      b2f(action_bottom_flat_o[31:0]),
      b2f(action_bottom_flat_o[63:32])
    ));
  endtask

  initial begin
    string data_path, csv_path;
    int fd, op_index, ticks, clamp_bottom_i, code;
    real alpha_r, gamma_r;
    real top [4];
    real bottom [2];

    data_path = "runs/cartpole_online_ops/value_ops.dat";
    csv_path = "runs/cartpole_online_ops/value_ops_chip.csv";
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", csv_path));

    reset_dut();

    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);
    csv_open(csv_path, "op_index,out_0,out_1");

    for (int row = 0; row < OPS; row++) begin
      code = $fscanf(fd, "%d %d %f %f %d", op_index, ticks, alpha_r, gamma_r, clamp_bottom_i);
      if (code != 5) $fatal(1, "[TB] malformed op header row=%0d code=%0d", row, code);
      for (int i = 0; i < 4; i++) begin
        code = $fscanf(fd, "%f", top[i]);
        if (code != 1) $fatal(1, "[TB] malformed top row=%0d i=%0d", row, i);
      end
      for (int i = 0; i < 2; i++) begin
        code = $fscanf(fd, "%f", bottom[i]);
        if (code != 1) $fatal(1, "[TB] malformed bottom row=%0d i=%0d", row, i);
      end
      set_op(ticks, alpha_r, gamma_r, clamp_bottom_i != 0, top, bottom);
      run_op();
      write_row(op_index);
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
