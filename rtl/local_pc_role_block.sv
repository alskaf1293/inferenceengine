`default_nettype none
/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */

// GDS-6: a small role-block skeleton made from multiple physical neuron tiles.
// Each neuron owns its replay, incoming synapses, accumulator, optimizer state,
// target copy, and transition-coupling input path through local_pc_neuron.
module local_pc_role_block #(
  parameter integer NEURONS = 2,
  parameter integer DATA_WIDTH = 16,
  parameter integer FRAC_BITS = 8,
  parameter integer ADDR_WIDTH = 6,
  parameter integer BATCH_SIZE = 64,
  parameter integer NEURON_INDEX_WIDTH = (NEURONS <= 1) ? 1 : $clog2(NEURONS)
)(
  input  logic clk,
  input  logic rst_n,
  input  logic load_i,
  input  logic [NEURON_INDEX_WIDTH-1:0] load_neuron_i,
  input  logic signed [DATA_WIDTH-1:0] load_weight_i,
  input  logic signed [DATA_WIDTH-1:0] load_eligibility_i,
  input  logic live_write_i,
  input  logic signed [NEURONS*DATA_WIDTH-1:0] live_activity_i,
  input  logic signed [NEURONS*DATA_WIDTH-1:0] live_error_i,
  input  logic recall_valid_i,
  input  logic [ADDR_WIDTH-1:0] recall_slot_i,
  input  logic update_i,
  input  logic signed [DATA_WIDTH-1:0] decay_i,
  input  logic signed [DATA_WIDTH-1:0] learning_rate_i,
  input  logic signed [DATA_WIDTH-1:0] precision_i,
  input  logic signed [DATA_WIDTH-1:0] target_rate_i,
  input  logic signed [DATA_WIDTH-1:0] transition_coupling_i,
  output logic recall_valid_o,
  output logic signed [NEURONS*DATA_WIDTH-1:0] recall_activity_o,
  output logic signed [NEURONS*DATA_WIDTH-1:0] recall_error_o,
  output logic signed [NEURONS*DATA_WIDTH-1:0] activation_sum_o,
  output logic signed [NEURONS*DATA_WIDTH-1:0] weight_o,
  output logic signed [NEURONS*DATA_WIDTH-1:0] target_weight_o,
  output logic signed [NEURONS*DATA_WIDTH-1:0] adam_m_o,
  output logic signed [NEURONS*DATA_WIDTH-1:0] adam_v_o
);
  logic [NEURONS-1:0] neuron_valid;
  logic signed [DATA_WIDTH-1:0] recall_activity [0:NEURONS-1];
  logic signed [DATA_WIDTH-1:0] recall_error [0:NEURONS-1];
  logic signed [DATA_WIDTH-1:0] activation_sum [0:NEURONS-1];
  logic signed [DATA_WIDTH-1:0] weight [0:NEURONS-1];
  logic signed [DATA_WIDTH-1:0] eligibility_unused [0:NEURONS-1];
  logic signed [DATA_WIDTH-1:0] target_weight [0:NEURONS-1];
  logic signed [DATA_WIDTH-1:0] adam_m [0:NEURONS-1];
  logic signed [DATA_WIDTH-1:0] adam_v [0:NEURONS-1];

  genvar idx;
  generate
    for (idx = 0; idx < NEURONS; idx = idx + 1) begin : GEN_NEURON_TILE
      localparam integer SRC = (idx == 0) ? (NEURONS - 1) : (idx - 1);
      local_pc_neuron #(
        .FANIN(1),
        .DATA_WIDTH(DATA_WIDTH),
        .FRAC_BITS(FRAC_BITS),
        .ADDR_WIDTH(ADDR_WIDTH),
        .BATCH_SIZE(BATCH_SIZE)
      ) tile (
        .clk(clk),
        .rst_n(rst_n),
        .load_i(load_i && (load_neuron_i == idx[NEURON_INDEX_WIDTH-1:0])),
        .load_synapse_i(1'b0),
        .load_weight_i(load_weight_i),
        .load_eligibility_i(load_eligibility_i),
        .live_write_i(live_write_i),
        .live_activity_i(live_activity_i[idx*DATA_WIDTH +: DATA_WIDTH]),
        .live_error_i(live_error_i[idx*DATA_WIDTH +: DATA_WIDTH]),
        .recall_valid_i(recall_valid_i),
        .recall_slot_i(recall_slot_i),
        .update_i(update_i),
        .pre_activity_i(recall_activity[SRC]),
        .decay_i(decay_i),
        .learning_rate_i(learning_rate_i),
        .precision_i(precision_i),
        .target_rate_i(target_rate_i),
        .transition_coupling_i(transition_coupling_i),
        .recall_valid_o(neuron_valid[idx]),
        .recall_activity_o(recall_activity[idx]),
        .recall_error_o(recall_error[idx]),
        .activation_sum_o(activation_sum[idx]),
        .weight_o(weight[idx]),
        .eligibility_o(eligibility_unused[idx]),
        .target_weight_o(target_weight[idx]),
        .adam_m_o(adam_m[idx]),
        .adam_v_o(adam_v[idx])
      );
      assign recall_activity_o[idx*DATA_WIDTH +: DATA_WIDTH] = recall_activity[idx];
      assign recall_error_o[idx*DATA_WIDTH +: DATA_WIDTH] = recall_error[idx];
      assign activation_sum_o[idx*DATA_WIDTH +: DATA_WIDTH] = activation_sum[idx];
      assign weight_o[idx*DATA_WIDTH +: DATA_WIDTH] = weight[idx];
      assign target_weight_o[idx*DATA_WIDTH +: DATA_WIDTH] = target_weight[idx];
      assign adam_m_o[idx*DATA_WIDTH +: DATA_WIDTH] = adam_m[idx];
      assign adam_v_o[idx*DATA_WIDTH +: DATA_WIDTH] = adam_v[idx];
    end
  endgenerate

  assign recall_valid_o = &neuron_valid;
endmodule

/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
`default_nettype wire
