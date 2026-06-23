// ======================================================================
// tb_kernel_query_trace4.sv
//
// Query-only 4-layer pc_network_nlayer harness for frozen runner kernels.
// See tb_kernel_query_trace3.sv for the schedule and artifact flow.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_kernel_query_trace4 #(
  parameter int K0 = 1,
  parameter int K1 = 16,
  parameter int K2 = 16,
  parameter int K3 = 23,
  parameter int MAX_K = 32,
  parameter int SAMPLES = 8,
  parameter int GTICKS = 20,
  parameter int ACT0_ID = 0,
  parameter int ACT1_ID = 1,
  parameter int ACT2_ID = 1,
  parameter int ACT3_ID = 0
);
  `include "03_rtl/tb/common/tb_logger.sv"

  localparam int NUM_LAYERS = 4;
  localparam int K_LUT[NUM_LAYERS] = '{K0, K1, K2, K3};
  localparam act_kind_e ACT0_KIND = (ACT0_ID == 1) ? ACT_RELU : ACT_LINEAR;
  localparam act_kind_e ACT1_KIND = (ACT1_ID == 1) ? ACT_RELU : ACT_LINEAR;
  localparam act_kind_e ACT2_KIND = (ACT2_ID == 1) ? ACT_RELU : ACT_LINEAR;
  localparam act_kind_e ACT3_KIND = (ACT3_ID == 1) ? ACT_RELU : ACT_LINEAR;
  localparam act_kind_e ACT_LUT[NUM_LAYERS] = '{ACT0_KIND, ACT1_KIND, ACT2_KIND, ACT3_KIND};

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
    x_set_en_all = '0;
    x_obs_flat_all = '0;
    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (5) @(posedge clk);
  endtask

  task automatic clamp_top(input real sample [MAX_K]);
    x_set_en_all = '0;
    x_obs_flat_all = '0;
    for (int i = 0; i < K3; i++) begin
      x_set_en_all[3][i] = 1'b1;
      x_obs_flat_all[3][32*i +: 32] = f2b(sample[i]);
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

  task automatic write_row(input int sample_idx);
    csv_row($sformatf(
      "%0d,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f",
      sample_idx,
      b2f(uut.x_state_global[0][0]),
      b2f(uut.x_state_global[0][1]),
      b2f(uut.x_state_global[0][2]),
      b2f(uut.x_state_global[0][3]),
      b2f(uut.x_state_global[0][4]),
      b2f(uut.x_state_global[0][5]),
      b2f(uut.x_state_global[0][6]),
      b2f(uut.x_state_global[0][7])
    ));
  endtask

  initial begin
    string data_path, out_path;
    real gamma_r;
    real sample [MAX_K];
    int fd;

    data_path = "runs/pc_kernel_bridge/kernel_inputs.txt";
    out_path = "runs/pc_kernel_bridge/kernel_rtl.csv";
    gamma_r = 0.1;
    void'($value$plusargs("DATA=%s", data_path));
    void'($value$plusargs("CSV=%s", out_path));
    void'($value$plusargs("GAMMA=%f", gamma_r));

    alpha_ieee = f2b(0.0);
    gamma_ieee = f2b(gamma_r);
    rst_n = 1'b0;
    start_tick = 1'b0;
    x_set_en_all = '0;
    x_obs_flat_all = '0;

    csv_open(out_path, "sample,x0_0,x0_1,x0_2,x0_3,x0_4,x0_5,x0_6,x0_7");
    fd = $fopen(data_path, "r");
    if (fd == 0) $fatal(1, "[TB] could not open DATA=%s", data_path);

    for (int s = 0; s < SAMPLES; s++) begin
      for (int i = 0; i < MAX_K; i++) sample[i] = 0.0;
      for (int i = 0; i < K3; i++) begin
        if ($fscanf(fd, "%f", sample[i]) != 1) $fatal(1, "[TB] bad DATA row");
      end
      reset_dut();
      clamp_top(sample);
      for (int t = 0; t < GTICKS; t++) do_tick();
      write_row(s);
    end

    $fclose(fd);
    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
