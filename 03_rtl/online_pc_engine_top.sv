// ======================================================================
// online_pc_engine_top.sv
//
// Command-level wrapper for pc_network_nlayer.  This is the RTL analogue of
// OnlinePCEngine.run_op(): latch one operation, run tick_count network ticks
// with stable rates/clamps/boundary vectors, then expose the bottom state.
// ======================================================================

`timescale 1ns/1ps
`default_nettype none

module online_pc_engine_top #(
  parameter int NUM_LAYERS = 3,
  parameter int MAX_K      = 8,
  parameter int K_LUT      [NUM_LAYERS] = '{2,3,2},
  parameter int M0 = 0,
  parameter act_kind_e ACT_LUT[NUM_LAYERS] = '{ACT_LINEAR, ACT_RELU, ACT_LINEAR},
  parameter logic [31:0] THETA_L0_PARAM [K_LUT[0]][K_LUT[1]] = '{default:'{default:32'h0000_0000}},
  parameter logic [31:0] THETA_L1_PARAM [K_LUT[1]][K_LUT[2]] = '{default:'{default:32'h0000_0000}},
  parameter int THETA_L2_WIDTH = 32,
  parameter logic [31:0] THETA_L2_PARAM [K_LUT[2]][THETA_L2_WIDTH] = '{default:'{default:32'h0000_0000}},
  parameter int TICK_COUNT_W = 16,
  parameter int EXP = 8,
  parameter int SIG = 24
)(
  input  logic clk,
  input  logic rst_n,

  input  logic start_i,
  input  logic [TICK_COUNT_W-1:0] tick_count_i,
  input  logic [31:0] alpha_ieee_i,
  input  logic [31:0] gamma_ieee_i,
  input  logic clamp_top_i,
  input  logic clamp_bottom_i,

  input  logic reset_state_i,

  input  logic [32*MAX_K-1:0] top_obs_flat_i,
  input  logic [32*MAX_K-1:0] bottom_obs_flat_i,

  output logic busy_o,
  output logic done_o,
  output logic [32*MAX_K-1:0] bottom_state_flat_o,
  output logic [NUM_LAYERS-1:0][32*MAX_K-1:0] x_state_flat_all_o
);
  localparam int TOP_LAYER = NUM_LAYERS - 1;

  typedef enum logic [2:0] {
    S_IDLE,
    S_RESET_STATE,
    S_START_TICK,
    S_WAIT_TICK,
    S_DONE
  } state_e;

  state_e state_q, state_d;

  logic [TICK_COUNT_W-1:0] ticks_left_q, ticks_left_d;
  logic [31:0] alpha_q, gamma_q;
  logic clamp_top_q, clamp_bottom_q;
  logic [32*MAX_K-1:0] top_obs_q, bottom_obs_q;

  logic net_start_tick;
  logic net_state_reset;
  logic net_busy, net_done;
  logic [NUM_LAYERS-1:0][MAX_K-1:0] x_set_en_all;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] x_obs_flat_all;
  logic [NUM_LAYERS-1:0][32*MAX_K-1:0] x_state_flat_all;

  always_comb begin
    x_set_en_all = '0;
    x_obs_flat_all = '0;

    if (clamp_top_q) begin
      x_obs_flat_all[TOP_LAYER] = top_obs_q;
      for (int i = 0; i < K_LUT[TOP_LAYER]; i++) begin
        x_set_en_all[TOP_LAYER][i] = 1'b1;
      end
    end

    if (clamp_bottom_q) begin
      x_obs_flat_all[0] = bottom_obs_q;
      for (int i = 0; i < K_LUT[0]; i++) begin
        x_set_en_all[0][i] = 1'b1;
      end
    end
  end

  pc_network_nlayer #(
    .NUM_LAYERS(NUM_LAYERS),
    .MAX_K(MAX_K),
    .K_LUT(K_LUT),
    .M0(M0),
    .ACT_LUT(ACT_LUT),
    .THETA_L0_PARAM(THETA_L0_PARAM),
    .THETA_L1_PARAM(THETA_L1_PARAM),
    .THETA_L2_WIDTH(THETA_L2_WIDTH),
    .THETA_L2_PARAM(THETA_L2_PARAM),
    .EXP(EXP),
    .SIG(SIG)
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

  always_comb begin
    state_d = state_q;
    ticks_left_d = ticks_left_q;
    net_start_tick = 1'b0;
    net_state_reset = 1'b0;
    done_o = 1'b0;

    unique case (state_q)
      S_IDLE: begin
        if (start_i && (tick_count_i != '0)) begin
          state_d = reset_state_i ? S_RESET_STATE : S_START_TICK;
          ticks_left_d = tick_count_i;
        end else if (start_i) begin
          state_d = reset_state_i ? S_RESET_STATE : S_DONE;
        end
      end

      S_RESET_STATE: begin
        net_state_reset = 1'b1;
        state_d = (ticks_left_q == '0) ? S_DONE : S_START_TICK;
      end

      S_START_TICK: begin
        net_start_tick = 1'b1;
        state_d = S_WAIT_TICK;
      end

      S_WAIT_TICK: begin
        if (net_done) begin
          ticks_left_d = ticks_left_q - {{(TICK_COUNT_W-1){1'b0}}, 1'b1};
          if (ticks_left_q <= {{(TICK_COUNT_W-1){1'b0}}, 1'b1}) begin
            state_d = S_DONE;
          end else begin
            state_d = S_START_TICK;
          end
        end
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
        top_obs_q <= top_obs_flat_i;
        bottom_obs_q <= bottom_obs_flat_i;
      end
    end
  end

  assign busy_o = (state_q != S_IDLE) || net_busy;
  assign bottom_state_flat_o = x_state_flat_all[0];
  assign x_state_flat_all_o = x_state_flat_all;

endmodule

`default_nettype wire
