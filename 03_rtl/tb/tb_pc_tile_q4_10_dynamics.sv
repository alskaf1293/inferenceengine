`timescale 1ns/1ps

module tb_pc_tile_q4_10_dynamics;
  import q4_10_pkg::*;

  localparam logic signed [13:0] THETA_INIT [2][2] = '{
    '{14'sd512, -14'sd256},  // 0.50, -0.25
    '{14'sd256,  14'sd128}   // 0.25,  0.125
  };

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic enable = 1'b0;
  logic state_reset = 1'b0;

  logic sensory_valid = 1'b0;
  logic [0:0] sensory_addr = 1'b0;
  logic signed [13:0] sensory_q = Q_ZERO;

  logic back_valid = 1'b0;
  logic [0:0] back_addr = 1'b0;
  logic signed [13:0] back_q = Q_ZERO;

  logic clamp_valid = 1'b0;
  logic [0:0] clamp_addr = 1'b0;
  logic signed [13:0] clamp_q = Q_ZERO;

  logic tile_busy;
  logic tile_tick;
  logic [0:0] active_neuron;
  logic signed [13:0] action_q;
  logic action_valid;

  logic debug_read_en = 1'b1;
  logic [0:0] debug_x_addr = 1'b0;
  logic [0:0] debug_back_addr = 1'b0;
  logic [0:0] debug_backvec_addr = 1'b0;
  logic signed [13:0] debug_x_q;
  logic signed [13:0] debug_back_q;
  logic signed [13:0] debug_backvec_q;

  int ticks_seen = 0;
  logic signed [13:0] first_action = Q_ZERO;
  logic signed [13:0] last_action = Q_ZERO;
  logic signed [13:0] first_x0 = Q_ZERO;
  logic signed [13:0] last_x0 = Q_ZERO;
  logic signed [13:0] first_backvec0 = Q_ZERO;
  logic signed [13:0] last_backvec0 = Q_ZERO;

  always #5 clk = ~clk;

  pc_tile_q4_10 #(
    .K(2),
    .N(2),
    .M(1),
    .ACT_KIND(0),
    .THETA_INIT_Q(THETA_INIT)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .enable_i(enable),
    .state_reset_i(state_reset),
    .alpha_q(14'sd51),   // round(0.05 * 1024)
    .gamma_q(14'sd102),  // round(0.10 * 1024)
    .sensory_valid_i(sensory_valid),
    .sensory_addr_i(sensory_addr),
    .sensory_q_i(sensory_q),
    .back_valid_i(back_valid),
    .back_addr_i(back_addr),
    .back_q_i(back_q),
    .clamp_valid_i(clamp_valid),
    .clamp_addr_i(clamp_addr),
    .clamp_q_i(clamp_q),
    .tile_busy_o(tile_busy),
    .tile_tick_o(tile_tick),
    .active_neuron_o(active_neuron),
    .action_q_o(action_q),
    .action_valid_o(action_valid),
    .debug_read_en_i(debug_read_en),
    .debug_x_addr_i(debug_x_addr),
    .debug_back_addr_i(debug_back_addr),
    .debug_backvec_addr_i(debug_backvec_addr),
    .debug_x_q_o(debug_x_q),
    .debug_back_q_o(debug_back_q),
    .debug_backvec_q_o(debug_backvec_q)
  );

  task automatic write_sensory(input logic addr, input logic signed [13:0] value);
    begin
      @(negedge clk);
      sensory_valid = 1'b1;
      sensory_addr = addr;
      sensory_q = value;
      @(negedge clk);
      sensory_valid = 1'b0;
      sensory_q = Q_ZERO;
    end
  endtask

  task automatic write_back(input logic signed [13:0] value);
    begin
      @(negedge clk);
      back_valid = 1'b1;
      back_addr = 1'b0;
      back_q = value;
      @(negedge clk);
      back_valid = 1'b0;
      back_q = Q_ZERO;
    end
  endtask

  initial begin
    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    write_sensory(1'b0, 14'sd256);   // 0.25
    write_sensory(1'b1, -14'sd128);  // -0.125
    write_back(14'sd64);             // 0.0625

    @(negedge clk);
    enable = 1'b1;

    repeat (800) begin
      @(posedge clk);
      if (tile_tick) begin
        if (!action_valid) $fatal(1, "tile_tick without action_valid");
        ticks_seen++;

        debug_x_addr = 1'b0;
        debug_backvec_addr = 1'b0;
        @(posedge clk);

        if (ticks_seen == 1) begin
          first_action = action_q;
          first_x0 = debug_x_q;
          first_backvec0 = debug_backvec_q;
        end

        last_action = action_q;
        last_x0 = debug_x_q;
        last_backvec0 = debug_backvec_q;

        if (ticks_seen == 5) begin
          if (first_action === last_action) $fatal(1, "action did not evolve: %0d", last_action);
          if (first_x0 === last_x0) $fatal(1, "x0 did not evolve: %0d", last_x0);
          if (last_backvec0 === Q_ZERO) $fatal(1, "internal back_vec stayed zero");
          $display("PASS tb_pc_tile_q4_10_dynamics ticks=%0d action %0d->%0d x0 %0d->%0d backvec0 %0d->%0d busy=%0b active=%0d",
                   ticks_seen, first_action, last_action, first_x0, last_x0,
                   first_backvec0, last_backvec0, tile_busy, active_neuron);
          $finish;
        end
      end
    end

    $fatal(1, "tile did not complete enough autonomous dynamics ticks");
  end
endmodule
