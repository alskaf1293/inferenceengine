`timescale 1ns/1ps
`default_nettype none

`include "local_neighbor_k8_chain4_degree4_n1_q4_10_pkg.sv"

module local_neighbor_k8_chain4_degree4_n1_q4_10 #(
    parameter int ACT_KIND = 1
) (
    input  logic clk,
    input  logic rst_n,
    input  logic state_reset_i,
    input  logic tick_i,
    input  logic learn_enable_i,
    input  logic signed [13:0] alpha_q_i,
    input  logic signed [13:0] gamma_q_i,
    input  logic load_x_i,
    input  logic [0:0] load_network_i,
    input  logic [1:0] load_layer_i,
    input  logic [2:0] load_index_i,
    input  logic signed [13:0] load_value_q_i,
    output logic tick_o,
    output logic signed [111:0] final_x_flat_q_o,
    output logic [31:0] active_edges_per_network_o,
    output logic [31:0] logical_neurons_total_o
);
  import local_neighbor_k8_chain4_degree4_n1_q4_10_pkg::*;

  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];
  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];
  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];
  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];

  q_t mu_next   [NETWORKS][LAYERS][MAX_WIDTH];
  q_t eps_next  [NETWORKS][LAYERS][MAX_WIDTH];
  q_t back_next [NETWORKS][LAYERS][MAX_WIDTH];
  q_t x_next    [NETWORKS][LAYERS][MAX_WIDTH];
  assign active_edges_per_network_o = 32'd114;
  assign logical_neurons_total_o = 32'd32;

  generate
    for (genvar out_n = 0; out_n < NETWORKS; out_n++) begin : G_FINAL_OUT_N
      for (genvar out_i = 0; out_i < MAX_WIDTH; out_i++) begin : G_FINAL_OUT_I
        if (out_i < WIDTHS[LAYERS-1]) begin : G_ACTIVE_FINAL_OUT
          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = x_state_q[out_n][LAYERS-1][out_i];
        end else begin : G_UNUSED_FINAL_OUT
          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = Q_ZERO;
        end
      end
    end
  endgenerate

  always_comb begin
    for (int n = 0; n < NETWORKS; n++) begin
      for (int l = 0; l < LAYERS; l++) begin
        for (int i = 0; i < MAX_WIDTH; i++) begin
          mu_next[n][l][i] = bias_q[n][l][i];
          back_next[n][l][i] = Q_ZERO;
          eps_next[n][l][i] = eps_q[n][l][i];
          x_next[n][l][i] = x_state_q[n][l][i];
        end
      end

      for (int lp = 0; lp < LAYERS - 1; lp++) begin
        for (int e = 0; e < MAX_EDGES; e++) begin
          if (e < EDGE_COUNTS[lp]) begin
            mu_next[n][lp + 1][EDGES[lp][e].upper] = q_add(
              mu_next[n][lp + 1][EDGES[lp][e].upper],
              q_mul(
                weight_q[n][lp][e],
                q_phi(x_state_q[n][lp][EDGES[lp][e].lower], ACT_KIND)
              )
            );
          end
        end
      end

      for (int l = 0; l < LAYERS; l++) begin
        for (int i = 0; i < MAX_WIDTH; i++) begin
          if (i < WIDTHS[l]) eps_next[n][l][i] = q_sub(x_state_q[n][l][i], mu_next[n][l][i]);
          else eps_next[n][l][i] = Q_ZERO;
        end
      end

      for (int lp = 0; lp < LAYERS - 1; lp++) begin
        for (int e = 0; e < MAX_EDGES; e++) begin
          if (e < EDGE_COUNTS[lp]) begin
            back_next[n][lp][EDGES[lp][e].lower] = q_add(
              back_next[n][lp][EDGES[lp][e].lower],
              q_mul(weight_q[n][lp][e], eps_next[n][lp + 1][EDGES[lp][e].upper])
            );
          end
        end
      end

      for (int l = 0; l < LAYERS; l++) begin
        for (int i = 0; i < MAX_WIDTH; i++) begin
          if (i < WIDTHS[l]) begin
            x_next[n][l][i] = q_add(
              x_state_q[n][l][i],
              q_mul(
                gamma_q_i,
                q_sub(
                  q_mul(q_phi_prime(x_state_q[n][l][i], ACT_KIND), back_next[n][l][i]),
                  eps_next[n][l][i]
                )
              )
            );
          end else begin
            x_next[n][l][i] = Q_ZERO;
          end
        end
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || state_reset_i) begin
      tick_o <= 1'b0;
      for (int n = 0; n < NETWORKS; n++) begin
        for (int l = 0; l < LAYERS; l++) begin
          for (int i = 0; i < MAX_WIDTH; i++) begin
            x_state_q[n][l][i] <= 14'sd0;
            eps_q[n][l][i] <= 14'sd0;
            bias_q[n][l][i] <= 14'sd0;
          end
        end
        for (int lp = 0; lp < LAYERS - 1; lp++) begin
          for (int e = 0; e < MAX_EDGES; e++) begin
            weight_q[n][lp][e] <= (e < EDGE_COUNTS[lp]) ? Q_ONE : Q_ZERO;
          end
        end
      end
    end else begin
      tick_o <= tick_i;
      if (load_x_i &&
          (int'(load_network_i) < NETWORKS) &&
          (int'(load_layer_i) < LAYERS) &&
          (int'(load_index_i) < WIDTHS[load_layer_i])) begin
        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;
      end
      if (tick_i) begin
        for (int n = 0; n < NETWORKS; n++) begin
          for (int l = 0; l < LAYERS; l++) begin
            for (int i = 0; i < MAX_WIDTH; i++) begin
              x_state_q[n][l][i] <= x_next[n][l][i];
              eps_q[n][l][i] <= eps_next[n][l][i];
              if (learn_enable_i && (i < WIDTHS[l])) begin
                bias_q[n][l][i] <= q_add(bias_q[n][l][i], q_mul(alpha_q_i, eps_next[n][l][i]));
              end
            end
          end
          if (learn_enable_i) begin
            for (int lp = 0; lp < LAYERS - 1; lp++) begin
              for (int e = 0; e < MAX_EDGES; e++) begin
                if (e < EDGE_COUNTS[lp]) begin
                  weight_q[n][lp][e] <= q_add(
                    weight_q[n][lp][e],
                    q_mul(
                      q_mul(alpha_q_i, eps_next[n][lp + 1][EDGES[lp][e].upper]),
                      q_phi(x_state_q[n][lp][EDGES[lp][e].lower], ACT_KIND)
                    )
                  );
                end
              end
            end
          end
        end
      end
    end
  end

  // Topology sanity: every emitted edge must stay inside its layer widths.
  generate
    for (genvar lp = 0; lp < 3; lp++) begin : G_EDGE_BOUNDS
      for (genvar e = 0; e < MAX_EDGES; e++) begin : G_EDGE
        if (e < EDGE_COUNTS[lp]) begin : G_ACTIVE_EDGE
          initial begin
            assert (int'(EDGES[lp][e].lower) < WIDTHS[lp]);
            assert (int'(EDGES[lp][e].upper) < WIDTHS[lp + 1]);
          end
        end
      end
    end
  endgenerate

  // Nonlinear Q4.10 PC update logic over the generated local-neighbor EDGES.
endmodule

`default_nettype wire
