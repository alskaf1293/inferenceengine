// ======================================================================
// tb_neuron_fixed_equiv.sv
//
// Compares the generic neuron_core_single_back against the fixed-parameter
// mortality wrapper that removes theta/alpha/gamma macro pins.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

import "DPI-C" function int unsigned real_to_f32 (real r);

module tb_neuron_fixed_equiv;
  localparam int N = 3;
  localparam int M = 3;
  localparam int EXP = 8;
  localparam int SIG = 24;
  localparam logic [31:0] THETA_INIT [N] = '{
    32'hBC03126F, // -0.008
    32'hBBE56042, // -0.007
    32'hBBC49BA6  // -0.006
  };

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

  logic start_tick;
  logic x_set_en;
  logic [31:0] x_obs_ieee;
  logic [31:0] x_vec_ieee [N];
  logic [31:0] back_in_ieee [M];

  logic ref_busy, ref_done, ref_back_valid;
  logic [31:0] ref_x_i;
  logic [31:0] ref_back_vec [N];
  logic [31:0] theta_preset_ieee [N];

  logic fixed_busy, fixed_done, fixed_back_valid;
  logic [31:0] fixed_x_i;
  logic [31:0] fixed_back_vec [N];

  neuron_core_single_back #(
    .CLAMP_HARD(1'b0),
    .ACT_KIND(ACT_LINEAR),
    .N(N),
    .M(M),
    .EXP(EXP),
    .SIG(SIG),
    .X_I_INIT_IEEE(32'h3E99999A),
    .BIAS_INIT_IEEE(32'h3DCCCCCD),
    .BIAS_LR_SCALE_IEEE(32'h3F800000),
    .FREEZE_BIAS(1'b0)
  ) ref_dut (
    .clk(clk),
    .rst_n(rst_n),
    .theta_preset_ieee(theta_preset_ieee),
    .start_tick(start_tick),
    .state_reset_i(1'b0),
    .busy_o(ref_busy),
    .done_o(ref_done),
    .alpha_ieee(32'h3D4CCCCD),
    .gamma_ieee(32'h3DCCCCCD),
    .x_set_en(x_set_en),
    .x_obs_ieee(x_obs_ieee),
    .x_vec_ieee(x_vec_ieee),
    .back_in_ieee(back_in_ieee),
    .x_i_ieee(ref_x_i),
    .back_vec_valid_o(ref_back_valid),
    .back_vec_ieee(ref_back_vec)
  );

  neuron_core_single_back_fixed #(
    .CLAMP_HARD(1'b0),
    .ACT_KIND(ACT_LINEAR),
    .N(N),
    .M(M),
    .EXP(EXP),
    .SIG(SIG),
    .X_I_INIT_IEEE(32'h3E99999A),
    .BIAS_INIT_IEEE(32'h3DCCCCCD),
    .BIAS_LR_SCALE_IEEE(32'h3F800000),
    .FREEZE_BIAS(1'b0),
    .ALPHA_IEEE(32'h3D4CCCCD),
    .GAMMA_IEEE(32'h3DCCCCCD),
    .THETA_INIT_IEEE(THETA_INIT)
  ) fixed_dut (
    .clk(clk),
    .rst_n(rst_n),
    .start_tick(start_tick),
    .state_reset_i(1'b0),
    .busy_o(fixed_busy),
    .done_o(fixed_done),
    .x_set_en(x_set_en),
    .x_obs_ieee(x_obs_ieee),
    .x_vec_ieee(x_vec_ieee),
    .back_in_ieee(back_in_ieee),
    .x_i_ieee(fixed_x_i),
    .back_vec_valid_o(fixed_back_valid),
    .back_vec_ieee(fixed_back_vec)
  );

  logic done_q, done_edge;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      done_q <= 1'b0;
      done_edge <= 1'b0;
    end else begin
      done_q <= ref_done;
      if (ref_done & ~done_q) done_edge <= 1'b1;
    end
  end

  task automatic check_equal(input int tick_idx);
    if (ref_done !== fixed_done) $fatal(1, "done mismatch at tick %0d", tick_idx);
    if (ref_back_valid !== fixed_back_valid) $fatal(1, "back valid mismatch at tick %0d", tick_idx);
    if (ref_x_i !== fixed_x_i) $fatal(1, "x_i mismatch at tick %0d: ref=%h fixed=%h", tick_idx, ref_x_i, fixed_x_i);
    for (int i = 0; i < N; i++) begin
      if (ref_back_vec[i] !== fixed_back_vec[i]) begin
        $fatal(1, "back_vec[%0d] mismatch at tick %0d: ref=%h fixed=%h",
               i, tick_idx, ref_back_vec[i], fixed_back_vec[i]);
      end
    end
  endtask

  task automatic do_tick(input int tick_idx);
    int guard;
    guard = 0;
    done_edge = 1'b0;
    @(posedge clk) start_tick = 1'b1;
    @(posedge clk) start_tick = 1'b0;
    while (!done_edge) begin
      @(posedge clk);
      guard++;
      if (guard > 20000) $fatal(1, "tick deadlock");
    end
    check_equal(tick_idx);
    @(posedge clk);
  endtask

  initial begin
    start_tick = 1'b0;
    x_set_en = 1'b0;
    x_obs_ieee = 32'h3F19999A;
    for (int i = 0; i < N; i++) theta_preset_ieee[i] = THETA_INIT[i];
    x_vec_ieee[0] = f2b(-0.11);
    x_vec_ieee[1] = f2b(-0.10);
    x_vec_ieee[2] = f2b(-0.09);
    back_in_ieee[0] = f2b(-0.018);
    back_in_ieee[1] = f2b(-0.016);
    back_in_ieee[2] = f2b(-0.014);

    wait(rst_n);
    repeat (5) @(posedge clk);

    do_tick(1);

    x_vec_ieee[0] = f2b(0.055);
    x_vec_ieee[1] = f2b(0.050);
    x_vec_ieee[2] = f2b(0.045);
    back_in_ieee[0] = f2b(0.0045);
    back_in_ieee[1] = f2b(0.0040);
    back_in_ieee[2] = f2b(0.0035);

    do_tick(2);
    $display("PASS neuron fixed wrapper equivalence");
    $finish;
  end
endmodule

`default_nettype wire
