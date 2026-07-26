// ======================================================================
// cartpole_pc_chip_top.sv
//
// Product-style CartPole PC value/controller wrapper.
// Shape is bottom-to-top 2,HIDDEN,4: four observation values in, two
// bottom action/value logits out. The datapath is the behavior-faithful
// pc_network_nlayer RTL used by the CartPole traces.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

`ifndef SYNTH_SANITY_ZERO_THETA
import theta_init_pkg::*;
`endif

module cartpole_pc_chip_top #(
  parameter int HIDDEN = 8,
  parameter int TICK_COUNT_W = 16
) (
  input  logic clk,
  input  logic rst_n,

  input  logic start_i,
  input  logic reset_state_i,
  input  logic [TICK_COUNT_W-1:0] tick_count_i,
  input  logic [31:0] alpha_ieee_i,
  input  logic [31:0] gamma_ieee_i,
  input  logic clamp_top_i,
  input  logic clamp_bottom_i,

  input  logic [4*32-1:0] obs_top_flat_i,
  input  logic [2*32-1:0] bottom_obs_flat_i,

  output logic busy_o,
  output logic done_o,
  output logic [2*32-1:0] action_bottom_flat_o
);
  localparam int NUM_LAYERS = 3;
  localparam int MAX_K = (HIDDEN > 4) ? HIDDEN : 4;
  localparam int K_LUT[NUM_LAYERS] = '{2, HIDDEN, 4};
  localparam act_kind_e ACT_LUT[NUM_LAYERS] = '{ACT_RELU, ACT_LINEAR, ACT_LINEAR};

  typedef enum logic [2:0] {
    S_IDLE,
    S_RESET_STATE,
    S_START_TICK,
    S_DROP_START,
    S_WAIT_TICK,
    S_SETTLE,
    S_DONE
  } state_e;

  state_e state_q, state_d;
  logic [TICK_COUNT_W-1:0] ticks_left_q, ticks_left_d;

  logic [31:0] alpha_q, gamma_q;
  logic clamp_top_q, clamp_bottom_q;
  logic [32*MAX_K-1:0] top_obs_padded;
  logic [32*MAX_K-1:0] bottom_obs_padded;
  logic [32*MAX_K-1:0] bottom_state_padded;
  logic [32*MAX_K-1:0] top_obs_q, bottom_obs_q;
  logic [NUM_LAYERS-1:0][MAX_K-1:0] x_set_en_all;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] x_obs_flat_all;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] x_state_flat_all;
  logic net_start_tick, net_state_reset;
  logic net_busy, net_done, net_done_q, net_done_edge;

  always_comb begin
    top_obs_padded = '0;
    bottom_obs_padded = '0;
    top_obs_padded[4*32-1:0] = obs_top_flat_i;
    bottom_obs_padded[2*32-1:0] = bottom_obs_flat_i;

    x_set_en_all = '0;
    x_obs_flat_all = '0;

    if (clamp_top_q) begin
      x_obs_flat_all[2] = top_obs_q;
      for (int i = 0; i < 4; i++) begin
        x_set_en_all[2][i] = 1'b1;
      end
    end

    if (clamp_bottom_q) begin
      x_obs_flat_all[0] = bottom_obs_q;
      for (int i = 0; i < 2; i++) begin
        x_set_en_all[0][i] = 1'b1;
      end
    end
  end

  pc_network_nlayer #(
    .NUM_LAYERS(NUM_LAYERS),
    .MAX_K(MAX_K),
    .K_LUT(K_LUT),
    .M0(0),
    .ACT_LUT(ACT_LUT),
`ifndef SYNTH_SANITY_ZERO_THETA
    .THETA_L0_PARAM(THETA_L0),
    .THETA_L1_PARAM(THETA_L1),
`endif
    .EXP(8),
    .SIG(24)
  ) u_net (
    .clk(clk),
    .rst_n(rst_n),
    .start_tick(net_start_tick),
    .state_reset_i(net_state_reset),
    .alpha_ieee(alpha_q),
    .gamma_ieee(gamma_q),
    .x_set_en_all(x_set_en_all),
    .x_obs_flat_all(x_obs_flat_all),
    .busy_o(net_busy),
    .done_o(net_done),
    .x_state_flat_all(x_state_flat_all)
  );

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      net_done_q <= 1'b0;
    end else begin
      net_done_q <= net_done;
    end
  end
  assign net_done_edge = net_done & ~net_done_q;

  always_comb begin
    state_d = state_q;
    ticks_left_d = ticks_left_q;
    net_start_tick = 1'b0;
    net_state_reset = 1'b0;
    done_o = 1'b0;

    unique case (state_q)
      S_IDLE: begin
        if (start_i) begin
          ticks_left_d = tick_count_i;
          state_d = reset_state_i ? S_RESET_STATE :
                    (tick_count_i == '0 ? S_DONE : S_START_TICK);
        end
      end

      S_RESET_STATE: begin
        net_state_reset = 1'b1;
        state_d = (ticks_left_q == '0) ? S_DONE : S_START_TICK;
      end

      S_START_TICK: begin
        net_start_tick = 1'b1;
        state_d = S_DROP_START;
      end

      S_DROP_START: begin
        state_d = S_WAIT_TICK;
      end

      S_WAIT_TICK: begin
        if (net_done_edge) begin
          ticks_left_d = ticks_left_q - {{(TICK_COUNT_W-1){1'b0}}, 1'b1};
          state_d = S_SETTLE;
        end
      end

      S_SETTLE: begin
        state_d = (ticks_left_q == '0) ? S_DONE : S_START_TICK;
      end

      S_DONE: begin
        done_o = 1'b1;
        state_d = S_IDLE;
      end

      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      ticks_left_q <= '0;
      alpha_q <= 32'h0000_0000;
      gamma_q <= 32'h0000_0000;
      clamp_top_q <= 1'b0;
      clamp_bottom_q <= 1'b0;
      top_obs_q <= '0;
      bottom_obs_q <= '0;
    end else begin
      state_q <= state_d;
      ticks_left_q <= ticks_left_d;
      if (state_q == S_IDLE && start_i) begin
        alpha_q <= alpha_ieee_i;
        gamma_q <= gamma_ieee_i;
        clamp_top_q <= clamp_top_i;
        clamp_bottom_q <= clamp_bottom_i;
        top_obs_q <= top_obs_padded;
        bottom_obs_q <= bottom_obs_padded;
      end
    end
  end

  assign busy_o = (state_q != S_IDLE) || net_busy;
  assign bottom_state_padded = x_state_flat_all[0];
  assign action_bottom_flat_o = bottom_state_padded[2*32-1:0];
endmodule

`default_nettype wire
