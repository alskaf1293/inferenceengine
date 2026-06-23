// ======================================================================
// tb_online_engine_trace.sv
//
// Minimal online PC engine operation trace. This is the first RTL-facing
// harness for the software OnlinePCEngine API: each operation sets rates,
// clamps top/bottom boundaries, runs one or more ticks, and logs state/error/
// weight fields after every tick.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);
import "DPI-C" function real        f32_to_real (int unsigned bits);

module tb_online_engine_trace;
  `include "03_rtl/tb/common/tb_logger.sv"

  localparam int NUM_LAYERS = 3;
  localparam int K0 = 2;
  localparam int K1 = 3;
  localparam int K2 = 2;
  localparam int MAX_K = 8;
  localparam int K_LUT[NUM_LAYERS] = '{K0, K1, K2};
  localparam act_kind_e ACT_LUT[NUM_LAYERS] = '{ACT_LINEAR, ACT_RELU, ACT_LINEAR};

  logic clk, rst_n;
  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  initial begin
    rst_n = 1'b0;
    #50 rst_n = 1'b1;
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
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] x_state_flat_all_unused;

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
    .done_o(done_o),
    .x_state_flat_all(x_state_flat_all_unused)
  );

  logic [31:0] l0_w00_ieee, l0_w01_ieee, l0_b0_ieee;
  logic [31:0] l1_w00_ieee, l1_w01_ieee, l1_b0_ieee;
  logic [31:0] l0_eps0_ieee, l1_eps0_ieee;

  hf_rec2f32 C_L0W00 (.in_rec(uut.G_LAYER[0].G_LAYER_INST_L0.L.G_NEURON[0].u_core.theta[0]), .out_ieee(l0_w00_ieee));
  hf_rec2f32 C_L0W01 (.in_rec(uut.G_LAYER[0].G_LAYER_INST_L0.L.G_NEURON[0].u_core.theta[1]), .out_ieee(l0_w01_ieee));
  hf_rec2f32 C_L0B0  (.in_rec(uut.G_LAYER[0].G_LAYER_INST_L0.L.G_NEURON[0].u_core.theta[K1]), .out_ieee(l0_b0_ieee));
  hf_rec2f32 C_L1W00 (.in_rec(uut.G_LAYER[1].G_LAYER_INST_L1.L.G_NEURON[0].u_core.theta[0]), .out_ieee(l1_w00_ieee));
  hf_rec2f32 C_L1W01 (.in_rec(uut.G_LAYER[1].G_LAYER_INST_L1.L.G_NEURON[0].u_core.theta[1]), .out_ieee(l1_w01_ieee));
  hf_rec2f32 C_L1B0  (.in_rec(uut.G_LAYER[1].G_LAYER_INST_L1.L.G_NEURON[0].u_core.theta[K2]), .out_ieee(l1_b0_ieee));
  hf_rec2f32 C_L0EPS (.in_rec(uut.G_LAYER[0].G_LAYER_INST_L0.L.G_NEURON[0].u_core.eps_i), .out_ieee(l0_eps0_ieee));
  hf_rec2f32 C_L1EPS (.in_rec(uut.G_LAYER[1].G_LAYER_INST_L1.L.G_NEURON[0].u_core.eps_i), .out_ieee(l1_eps0_ieee));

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

  task automatic clear_clamps();
    x_set_en_all = '0;
    x_obs_flat_all = '0;
  endtask

  task automatic set_op(input real top0, input real top1,
                        input real bottom0, input real bottom1,
                        input bit clamp_top, input bit clamp_bottom,
                        input real alpha_r, input real gamma_r);
    clear_clamps();
    alpha_ieee = f2b(alpha_r);
    gamma_ieee = f2b(gamma_r);
    if (clamp_top) begin
      x_set_en_all[2][0] = 1'b1;
      x_set_en_all[2][1] = 1'b1;
      x_obs_flat_all[2][32*0 +: 32] = f2b(top0);
      x_obs_flat_all[2][32*1 +: 32] = f2b(top1);
    end
    if (clamp_bottom) begin
      x_set_en_all[0][0] = 1'b1;
      x_set_en_all[0][1] = 1'b1;
      x_obs_flat_all[0][32*0 +: 32] = f2b(bottom0);
      x_obs_flat_all[0][32*1 +: 32] = f2b(bottom1);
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

  task automatic write_trace(input int tick_idx, input string op_name, input int op_tick,
                             input real alpha_r, input real gamma_r,
                             input bit clamp_top, input bit clamp_bottom,
                             input real top0, input real top1,
                             input real bottom0, input real bottom1);
    csv_row($sformatf(
      "%0d,%s,%0d,%0.9f,%0.9f,%0d,%0d,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f,%0.9f",
      tick_idx, op_name, op_tick, alpha_r, gamma_r, clamp_top, clamp_bottom,
      top0, top1, bottom0, bottom1,
      b2f(uut.x_state_global[0][0]),
      b2f(uut.x_state_global[0][1]),
      b2f(uut.x_state_global[1][0]),
      b2f(uut.x_state_global[1][1]),
      b2f(uut.x_state_global[1][2]),
      b2f(uut.x_state_global[2][0]),
      b2f(uut.x_state_global[2][1]),
      b2f(l0_eps0_ieee),
      b2f(l1_eps0_ieee),
      b2f(l0_w00_ieee),
      b2f(l0_w01_ieee),
      b2f(l0_b0_ieee),
      b2f(l1_w00_ieee),
      b2f(l1_w01_ieee),
      b2f(l1_b0_ieee)
    ));
  endtask

  task automatic run_one_tick(input int tick_idx, input string op_name, input int op_tick,
                              input real alpha_r, input real gamma_r,
                              input bit clamp_top, input bit clamp_bottom,
                              input real top0, input real top1,
                              input real bottom0, input real bottom1);
    set_op(top0, top1, bottom0, bottom1, clamp_top, clamp_bottom, alpha_r, gamma_r);
    do_tick();
    write_trace(tick_idx, op_name, op_tick, alpha_r, gamma_r, clamp_top, clamp_bottom, top0, top1, bottom0, bottom1);
  endtask

  initial begin
    string csv_path;
    int tick_idx;
    csv_path = "runs/online_engine_trace.csv";
    void'($value$plusargs("CSV=%s", csv_path));

    start_tick = 1'b0;
    alpha_ieee = f2b(0.0);
    gamma_ieee = f2b(0.1);
    clear_clamps();

    wait(rst_n);
    repeat (5) @(posedge clk);

    csv_open(csv_path, "global_tick,op,op_tick,alpha,gamma,clamp_top,clamp_bottom,top_0,top_1,bottom_0,bottom_1,out_0,out_1,l1_x_0,l1_x_1,l1_x_2,l2_x_0,l2_x_1,l0_eps_0,l1_eps_0,l0_w_0_0,l0_w_0_1,l0_b_0,l1_w_0_0,l1_w_0_1,l1_b_0");

    tick_idx = 0;
    repeat (3) begin
      tick_idx++;
      run_one_tick(tick_idx, "query_a", tick_idx, 0.0, 0.1, 1'b1, 1'b0, 0.25, -0.5, 0.0, 0.0);
    end
    repeat (3) begin
      tick_idx++;
      run_one_tick(tick_idx, "learn_a", tick_idx - 3, 0.05, 0.1, 1'b1, 1'b1, 0.25, -0.5, 0.4, -0.2);
    end
    repeat (3) begin
      tick_idx++;
      run_one_tick(tick_idx, "query_b", tick_idx - 6, 0.0, 0.1, 1'b1, 1'b0, -0.1, 0.35, 0.0, 0.0);
    end
    repeat (3) begin
      tick_idx++;
      run_one_tick(tick_idx, "learn_b", tick_idx - 9, 0.05, 0.1, 1'b1, 1'b1, -0.1, 0.35, -0.3, 0.15);
    end
    repeat (3) begin
      tick_idx++;
      run_one_tick(tick_idx, "query_after_learn", tick_idx - 12, 0.0, 0.1, 1'b1, 1'b0, 0.25, -0.5, 0.0, 0.0);
    end

    csv_close();
    $finish;
  end
endmodule

`default_nettype wire
