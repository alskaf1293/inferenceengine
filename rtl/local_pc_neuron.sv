`default_nettype none
/* verilator lint_off DECLFILENAME */

// One neuron with local replay storage and owned incoming synapses.
module local_pc_neuron #(
  parameter integer FANIN = 2,
  parameter integer DATA_WIDTH = 16,
  parameter integer FRAC_BITS = 8,
  parameter integer ADDR_WIDTH = 4,
  parameter integer BATCH_SIZE = 64,
  parameter integer SYNAPSE_INDEX_WIDTH = (FANIN <= 1) ? 1 : $clog2(FANIN)
)(
  input  logic clk,
  input  logic rst_n,
  input  logic load_i,
  input  logic [SYNAPSE_INDEX_WIDTH-1:0] load_synapse_i,
  input  logic signed [DATA_WIDTH-1:0] load_weight_i,
  input  logic signed [DATA_WIDTH-1:0] load_eligibility_i,
  input  logic live_write_i,
  input  logic signed [DATA_WIDTH-1:0] live_activity_i,
  input  logic signed [DATA_WIDTH-1:0] live_error_i,
  input  logic recall_valid_i,
  input  logic [ADDR_WIDTH-1:0] recall_slot_i,
  input  logic update_i,
  input  logic signed [FANIN*DATA_WIDTH-1:0] pre_activity_i,
  input  logic signed [DATA_WIDTH-1:0] decay_i,
  input  logic signed [DATA_WIDTH-1:0] learning_rate_i,
  input  logic signed [DATA_WIDTH-1:0] precision_i,
  input  logic signed [DATA_WIDTH-1:0] target_rate_i,
  input  logic signed [DATA_WIDTH-1:0] transition_coupling_i,
  output logic recall_valid_o,
  output logic signed [DATA_WIDTH-1:0] recall_activity_o,
  output logic signed [DATA_WIDTH-1:0] recall_error_o,
  output logic signed [DATA_WIDTH-1:0] activation_sum_o,
  output logic signed [FANIN*DATA_WIDTH-1:0] weight_o,
  output logic signed [FANIN*DATA_WIDTH-1:0] eligibility_o,
  output logic signed [FANIN*DATA_WIDTH-1:0] target_weight_o,
  output logic signed [FANIN*DATA_WIDTH-1:0] adam_m_o,
  output logic signed [FANIN*DATA_WIDTH-1:0] adam_v_o
);
  localparam integer SUM_WIDTH = DATA_WIDTH + $clog2(FANIN + 1) + 1;

  logic signed [DATA_WIDTH-1:0] synapse_contribution [0:FANIN-1];
  logic signed [DATA_WIDTH-1:0] synapse_weight [0:FANIN-1];
  logic signed [DATA_WIDTH-1:0] synapse_eligibility [0:FANIN-1];
  logic signed [DATA_WIDTH-1:0] synapse_target_weight [0:FANIN-1];
  logic signed [DATA_WIDTH-1:0] synapse_adam_m [0:FANIN-1];
  logic signed [DATA_WIDTH-1:0] synapse_adam_v [0:FANIN-1];
  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [DATA_WIDTH-1:0] synapse_target_contribution [0:FANIN-1];
  /* verilator lint_on UNUSEDSIGNAL */
  logic signed [SUM_WIDTH-1:0] sum_comb;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [ADDR_WIDTH-1:0] replay_write_slot;
  logic [ADDR_WIDTH:0] replay_stored_count;
  /* verilator lint_on UNUSEDSIGNAL */

  function automatic signed [SUM_WIDTH-1:0] extend_data(input signed [DATA_WIDTH-1:0] value);
    begin
      extend_data = {{(SUM_WIDTH-DATA_WIDTH){value[DATA_WIDTH-1]}}, value};
    end
  endfunction

  function automatic signed [DATA_WIDTH-1:0] sat_sum(input signed [SUM_WIDTH-1:0] value);
    logic signed [SUM_WIDTH-1:0] max_value;
    logic signed [SUM_WIDTH-1:0] min_value;
    begin
      max_value = ({{(SUM_WIDTH-1){1'b0}}, 1'b1} <<< (DATA_WIDTH - 1)) - 1'b1;
      min_value = -({{(SUM_WIDTH-1){1'b0}}, 1'b1} <<< (DATA_WIDTH - 1));
      if (value > max_value) begin
        sat_sum = {1'b0, {(DATA_WIDTH-1){1'b1}}};
      end else if (value < min_value) begin
        sat_sum = {1'b1, {(DATA_WIDTH-1){1'b0}}};
      end else begin
        sat_sum = value[DATA_WIDTH-1:0];
      end
    end
  endfunction

  genvar idx;
  generate
    for (idx = 0; idx < FANIN; idx = idx + 1) begin : GEN_SYNAPSE
      local_pc_synapse #(
        .DATA_WIDTH(DATA_WIDTH),
        .FRAC_BITS(FRAC_BITS),
        .BATCH_SIZE(BATCH_SIZE)
      ) synapse (
        .clk(clk),
        .rst_n(rst_n),
        .load_i(load_i && (load_synapse_i == idx[SYNAPSE_INDEX_WIDTH-1:0])),
        .load_weight_i(load_weight_i),
        .load_eligibility_i(load_eligibility_i),
        .update_i(update_i),
        .pre_activity_i(pre_activity_i[idx*DATA_WIDTH +: DATA_WIDTH]),
        .post_error_i(recall_error_o),
        .decay_i(decay_i),
        .learning_rate_i(learning_rate_i),
        .precision_i(precision_i),
        .target_rate_i(target_rate_i),
        .transition_coupling_i(transition_coupling_i),
        .weight_o(synapse_weight[idx]),
        .eligibility_o(synapse_eligibility[idx]),
        .target_weight_o(synapse_target_weight[idx]),
        .adam_m_o(synapse_adam_m[idx]),
        .adam_v_o(synapse_adam_v[idx]),
        .contribution_o(synapse_contribution[idx]),
        .target_contribution_o(synapse_target_contribution[idx])
      );
      assign weight_o[idx*DATA_WIDTH +: DATA_WIDTH] = synapse_weight[idx];
      assign eligibility_o[idx*DATA_WIDTH +: DATA_WIDTH] = synapse_eligibility[idx];
      assign target_weight_o[idx*DATA_WIDTH +: DATA_WIDTH] = synapse_target_weight[idx];
      assign adam_m_o[idx*DATA_WIDTH +: DATA_WIDTH] = synapse_adam_m[idx];
      assign adam_v_o[idx*DATA_WIDTH +: DATA_WIDTH] = synapse_adam_v[idx];
    end
  endgenerate

  local_replay_neuron #(
    .ACTIVITY_WIDTH(DATA_WIDTH),
    .ERROR_WIDTH(DATA_WIDTH),
    .ADDR_WIDTH(ADDR_WIDTH)
  ) replay (
    .clk(clk),
    .rst_n(rst_n),
    .live_write_i(live_write_i),
    .live_activity_i(live_activity_i),
    .live_error_i(live_error_i),
    .recall_valid_i(recall_valid_i),
    .recall_slot_i(recall_slot_i),
    .recall_valid_o(recall_valid_o),
    .recall_activity_o(recall_activity_o),
    .recall_error_o(recall_error_o),
    .write_slot_o(replay_write_slot),
    .stored_count_o(replay_stored_count)
  );

  integer j;
  always @* begin
    sum_comb = '0;
    for (j = 0; j < FANIN; j = j + 1) begin
      sum_comb = sum_comb + extend_data(synapse_contribution[j]);
    end
    activation_sum_o = sat_sum(sum_comb);
  end
endmodule

/* verilator lint_on DECLFILENAME */
`default_nettype wire
