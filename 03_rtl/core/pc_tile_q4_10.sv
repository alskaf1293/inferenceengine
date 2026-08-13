`timescale 1ns/1ps
`default_nettype none

module pc_tile_q4_10 #(
    parameter int K = 2,
    parameter int N = 2,
    parameter int M = 1,
    parameter int ACT_KIND = 1,
    parameter bit CLAMP_HARD = 1'b1,
    parameter bit USE_LITE_CORE = 1'b0,
    parameter logic signed [13:0] THETA_INIT_Q [K][N] = '{default: '{default: 14'sd0}},
    parameter logic signed [13:0] BIAS_INIT_Q [K] = '{default: 14'sd0},
    parameter int K_SAFE = (K > 1) ? K : 2,
    parameter int N_SAFE = (N > 1) ? N : 2,
    parameter int M_SAFE = (M > 1) ? M : 2,
    parameter int X_ADDR_W = (N_SAFE <= 2) ? 1 : $clog2(N_SAFE),
    parameter int B_ADDR_W = (M_SAFE <= 2) ? 1 : $clog2(M_SAFE),
    parameter int K_ADDR_W = (K_SAFE <= 2) ? 1 : $clog2(K_SAFE)
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     enable_i,
    input  logic                     state_reset_i,

    input  logic signed [13:0]       alpha_q,
    input  logic signed [13:0]       gamma_q,

    input  logic                     sensory_valid_i,
    input  logic [X_ADDR_W-1:0]      sensory_addr_i,
    input  logic signed [13:0]       sensory_q_i,

    input  logic                     back_valid_i,
    input  logic [B_ADDR_W-1:0]      back_addr_i,
    input  logic signed [13:0]       back_q_i,

    input  logic                     clamp_valid_i,
    input  logic [K_ADDR_W-1:0]      clamp_addr_i,
    input  logic signed [13:0]       clamp_q_i,

    output logic                     tile_busy_o,
    output logic                     tile_tick_o,
    output logic [K_ADDR_W-1:0]      active_neuron_o,
    output logic signed [13:0]       action_q_o,
    output logic                     action_valid_o,

    input  logic                     debug_read_en_i,
    input  logic [X_ADDR_W-1:0]      debug_x_addr_i,
    input  logic [B_ADDR_W-1:0]      debug_back_addr_i,
    input  logic [X_ADDR_W-1:0]      debug_backvec_addr_i,
    output logic signed [13:0]       debug_x_q_o,
    output logic signed [13:0]       debug_back_q_o,
    output logic signed [13:0]       debug_backvec_q_o
);
  import q4_10_pkg::*;

  typedef enum logic [1:0] {
    S_IDLE,
    S_START,
    S_WAIT
  } tile_st_e;

  tile_st_e st;
  logic [K_ADDR_W-1:0] active_idx;
  logic [K_ADDR_W-1:0] done_idx;
  logic start_pulse [K];
  logic core_busy [K];
  logic core_done [K];
  logic core_back_valid [K];
  q_t core_x_q [K];
  q_t core_back_vec_q [K][N];

  q_t theta_init_q [K][N];
  q_t x_mem_q [N];
  q_t back_mem_q [M_SAFE];
  q_t back_vec_mem_q [N];
  q_t clamp_mem_q [K];
  logic clamp_en_q [K];

  q_t x_vec_to_core [N];
  q_t back_to_core [M];

  generate
    for (genvar xi = 0; xi < N; xi++) begin : G_X_TO_CORE
      assign x_vec_to_core[xi] = x_mem_q[xi];
    end

    for (genvar bi = 0; bi < M; bi++) begin : G_BACK_TO_CORE
      assign back_to_core[bi] = back_mem_q[bi];
    end

    for (genvar ko = 0; ko < K; ko++) begin : G_THETA_INIT
      for (genvar ni = 0; ni < N; ni++) begin : G_THETA_INIT_INNER
        assign theta_init_q[ko][ni] = THETA_INIT_Q[ko][ni];
      end
    end
  endgenerate

  generate
    for (genvar k = 0; k < K; k++) begin : G_CORE
      if (USE_LITE_CORE) begin : G_LITE
        neuron_core_single_back_q4_10_lite #(
          .CLAMP_HARD(CLAMP_HARD),
          .ACT_KIND(ACT_KIND),
          .N(N),
          .M(M),
          .BIAS_INIT_Q(BIAS_INIT_Q[k])
        ) u_core (
          .clk(clk),
          .rst_n(rst_n),
          .theta_preset_q(theta_init_q[k]),
          .start_tick(start_pulse[k]),
          .state_reset_i(state_reset_i),
          .busy_o(core_busy[k]),
          .done_o(core_done[k]),
          .alpha_q(alpha_q),
          .gamma_q(gamma_q),
          .x_set_en(clamp_en_q[k]),
          .x_obs_q(clamp_mem_q[k]),
          .x_vec_q(x_vec_to_core),
          .back_in_q(back_to_core),
          .x_i_q(core_x_q[k]),
          .back_vec_valid_o(core_back_valid[k]),
          .back_vec_q(core_back_vec_q[k])
        );
      end else begin : G_ORIGINAL
        neuron_core_single_back_q4_10 #(
          .CLAMP_HARD(CLAMP_HARD),
          .ACT_KIND(ACT_KIND),
          .N(N),
          .M(M),
          .BIAS_INIT_Q(BIAS_INIT_Q[k])
        ) u_core (
          .clk(clk),
          .rst_n(rst_n),
          .theta_preset_q(theta_init_q[k]),
          .start_tick(start_pulse[k]),
          .state_reset_i(state_reset_i),
          .busy_o(core_busy[k]),
          .done_o(core_done[k]),
          .alpha_q(alpha_q),
          .gamma_q(gamma_q),
          .x_set_en(clamp_en_q[k]),
          .x_obs_q(clamp_mem_q[k]),
          .x_vec_q(x_vec_to_core),
          .back_in_q(back_to_core),
          .x_i_q(core_x_q[k]),
          .back_vec_valid_o(core_back_valid[k]),
          .back_vec_q(core_back_vec_q[k])
        );
      end
    end
  endgenerate

  assign active_neuron_o = active_idx;
  assign tile_busy_o = (st != S_IDLE);
  assign debug_x_q_o = debug_read_en_i && (debug_x_addr_i < N) ? x_mem_q[debug_x_addr_i] : Q_ZERO;
  assign debug_back_q_o = debug_read_en_i && (debug_back_addr_i < M) ? back_mem_q[debug_back_addr_i] : Q_ZERO;
  assign debug_backvec_q_o = debug_read_en_i && (debug_backvec_addr_i < N) ? back_vec_mem_q[debug_backvec_addr_i] : Q_ZERO;

  always_comb begin
    for (int k = 0; k < K; k++) start_pulse[k] = 1'b0;
    if (st == S_START) start_pulse[active_idx] = 1'b1;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE;
      active_idx <= '0;
      done_idx <= '0;
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;
      action_q_o <= Q_ZERO;
      for (int i = 0; i < N; i++) x_mem_q[i] <= Q_ZERO;
      for (int i = 0; i < N; i++) back_vec_mem_q[i] <= Q_ZERO;
      for (int i = 0; i < M_SAFE; i++) back_mem_q[i] <= Q_ZERO;
      for (int k = 0; k < K; k++) begin
        clamp_mem_q[k] <= Q_ZERO;
        clamp_en_q[k] <= 1'b0;
      end
    end else if (state_reset_i) begin
      st <= S_IDLE;
      active_idx <= '0;
      done_idx <= '0;
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;
      action_q_o <= Q_ZERO;
      for (int i = 0; i < N; i++) x_mem_q[i] <= Q_ZERO;
      for (int i = 0; i < N; i++) back_vec_mem_q[i] <= Q_ZERO;
      for (int i = 0; i < M_SAFE; i++) back_mem_q[i] <= Q_ZERO;
      for (int k = 0; k < K; k++) begin
        clamp_mem_q[k] <= Q_ZERO;
        clamp_en_q[k] <= 1'b0;
      end
    end else begin
      tile_tick_o <= 1'b0;
      action_valid_o <= 1'b0;

      if (sensory_valid_i && (sensory_addr_i < N)) x_mem_q[sensory_addr_i] <= sensory_q_i;
      if (back_valid_i && (back_addr_i < M)) back_mem_q[back_addr_i] <= back_q_i;
      if (clamp_valid_i && (clamp_addr_i < K)) begin
        clamp_mem_q[clamp_addr_i] <= clamp_q_i;
        clamp_en_q[clamp_addr_i] <= 1'b1;
      end

      unique case (st)
        S_IDLE: begin
          if (enable_i) begin
            active_idx <= '0;
            for (int i = 0; i < N; i++) back_vec_mem_q[i] <= Q_ZERO;
            st <= S_START;
          end
        end

        S_START: begin
          done_idx <= active_idx;
          st <= S_WAIT;
        end

        S_WAIT: begin
          if (core_back_valid[done_idx]) begin
            for (int i = 0; i < N; i++) begin
              back_vec_mem_q[i] <= (done_idx == '0)
                ? core_back_vec_q[done_idx][i]
                : q_add(back_vec_mem_q[i], core_back_vec_q[done_idx][i]);
            end
          end
          if (core_done[done_idx]) begin
            if (done_idx < N) x_mem_q[done_idx] <= core_x_q[done_idx];
            if (done_idx == K - 1) begin
              tile_tick_o <= 1'b1;
              action_valid_o <= 1'b1;
              action_q_o <= core_x_q[done_idx];
              st <= enable_i ? S_START : S_IDLE;
              active_idx <= '0;
            end else begin
              active_idx <= done_idx + 1'b1;
              st <= S_START;
            end
          end
        end

        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

`default_nettype wire
