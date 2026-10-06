`default_nettype none
/* verilator lint_off DECLFILENAME */

// Tiny two-neuron network slice.  This is a composition test for local neurons,
// not a full five-role engine.
module local_pc_network_slice #(
  parameter integer DATA_WIDTH = 16,
  parameter integer FRAC_BITS = 8,
  parameter integer ADDR_WIDTH = 6,
  parameter integer BATCH_SIZE = 64
)(
  input  logic clk,
  input  logic rst_n,
  input  logic recall_start_i,
  input  logic load_i,
  input  logic load_neuron_i,
  input  logic signed [DATA_WIDTH-1:0] load_weight_i,
  input  logic signed [DATA_WIDTH-1:0] load_eligibility_i,
  input  logic live_write_i,
  input  logic signed [DATA_WIDTH-1:0] neuron0_activity_i,
  input  logic signed [DATA_WIDTH-1:0] neuron0_error_i,
  input  logic signed [DATA_WIDTH-1:0] neuron1_activity_i,
  input  logic signed [DATA_WIDTH-1:0] neuron1_error_i,
  input  logic update_i,
  input  logic signed [DATA_WIDTH-1:0] decay_i,
  input  logic signed [DATA_WIDTH-1:0] learning_rate_i,
  input  logic signed [DATA_WIDTH-1:0] precision_i,
  input  logic signed [DATA_WIDTH-1:0] target_rate_i,
  input  logic signed [DATA_WIDTH-1:0] transition_coupling_i,
  output logic recall_valid_o,
  output logic recall_done_o,
  output logic signed [DATA_WIDTH-1:0] neuron0_sum_o,
  output logic signed [DATA_WIDTH-1:0] neuron1_sum_o,
  output logic signed [DATA_WIDTH-1:0] neuron0_recall_activity_o,
  output logic signed [DATA_WIDTH-1:0] neuron1_recall_activity_o
);
  logic recall_valid;
  logic [ADDR_WIDTH-1:0] recall_slot;
  /* verilator lint_off UNUSEDSIGNAL */
  logic network_busy;
  logic [$clog2(BATCH_SIZE+1)-1:0] batch_index;
  logic signed [DATA_WIDTH-1:0] neuron0_recall_error;
  logic signed [DATA_WIDTH-1:0] neuron1_recall_error;
  logic signed [DATA_WIDTH-1:0] neuron0_weight;
  logic signed [DATA_WIDTH-1:0] neuron1_weight;
  logic signed [DATA_WIDTH-1:0] neuron0_eligibility;
  logic signed [DATA_WIDTH-1:0] neuron1_eligibility;
  logic signed [DATA_WIDTH-1:0] neuron0_target_weight;
  logic signed [DATA_WIDTH-1:0] neuron1_target_weight;
  logic signed [DATA_WIDTH-1:0] neuron0_adam_m;
  logic signed [DATA_WIDTH-1:0] neuron1_adam_m;
  logic signed [DATA_WIDTH-1:0] neuron0_adam_v;
  logic signed [DATA_WIDTH-1:0] neuron1_adam_v;
  /* verilator lint_on UNUSEDSIGNAL */
  logic neuron0_valid;
  logic neuron1_valid;
  logic signed [DATA_WIDTH-1:0] n0_pre_activity [0:0];
  logic signed [DATA_WIDTH-1:0] n1_pre_activity [0:0];

  assign recall_valid_o = neuron0_valid & neuron1_valid;

  local_replay_batch_controller #(
    .ADDR_WIDTH(ADDR_WIDTH),
    .LFSR_WIDTH(16),
    .BATCH_SIZE(BATCH_SIZE),
    .SEED(16'hace1)
  ) controller (
    .clk(clk),
    .rst_n(rst_n),
    .start_i(recall_start_i),
    .busy_o(network_busy),
    .valid_o(recall_valid),
    .done_o(recall_done_o),
    .slot_o(recall_slot),
    .batch_index_o(batch_index)
  );

  assign n0_pre_activity[0] = neuron1_recall_activity_o;
  assign n1_pre_activity[0] = neuron0_recall_activity_o;

  local_pc_neuron #(
    .FANIN(1),
    .DATA_WIDTH(DATA_WIDTH),
    .FRAC_BITS(FRAC_BITS),
    .ADDR_WIDTH(ADDR_WIDTH),
    .BATCH_SIZE(BATCH_SIZE)
  ) neuron0 (
    .clk(clk),
    .rst_n(rst_n),
    .load_i(load_i && !load_neuron_i),
    .load_synapse_i(1'b0),
    .load_weight_i(load_weight_i),
    .load_eligibility_i(load_eligibility_i),
    .live_write_i(live_write_i),
    .live_activity_i(neuron0_activity_i),
    .live_error_i(neuron0_error_i),
    .recall_valid_i(recall_valid),
    .recall_slot_i(recall_slot),
    .update_i(update_i),
    .pre_activity_i(n0_pre_activity[0]),
    .decay_i(decay_i),
    .learning_rate_i(learning_rate_i),
    .precision_i(precision_i),
    .target_rate_i(target_rate_i),
    .transition_coupling_i(transition_coupling_i),
    .recall_valid_o(neuron0_valid),
    .recall_activity_o(neuron0_recall_activity_o),
    .recall_error_o(neuron0_recall_error),
    .activation_sum_o(neuron0_sum_o),
    .weight_o(neuron0_weight),
    .eligibility_o(neuron0_eligibility),
    .target_weight_o(neuron0_target_weight),
    .adam_m_o(neuron0_adam_m),
    .adam_v_o(neuron0_adam_v)
  );

  local_pc_neuron #(
    .FANIN(1),
    .DATA_WIDTH(DATA_WIDTH),
    .FRAC_BITS(FRAC_BITS),
    .ADDR_WIDTH(ADDR_WIDTH),
    .BATCH_SIZE(BATCH_SIZE)
  ) neuron1 (
    .clk(clk),
    .rst_n(rst_n),
    .load_i(load_i && load_neuron_i),
    .load_synapse_i(1'b0),
    .load_weight_i(load_weight_i),
    .load_eligibility_i(load_eligibility_i),
    .live_write_i(live_write_i),
    .live_activity_i(neuron1_activity_i),
    .live_error_i(neuron1_error_i),
    .recall_valid_i(recall_valid),
    .recall_slot_i(recall_slot),
    .update_i(update_i),
    .pre_activity_i(n1_pre_activity[0]),
    .decay_i(decay_i),
    .learning_rate_i(learning_rate_i),
    .precision_i(precision_i),
    .target_rate_i(target_rate_i),
    .transition_coupling_i(transition_coupling_i),
    .recall_valid_o(neuron1_valid),
    .recall_activity_o(neuron1_recall_activity_o),
    .recall_error_o(neuron1_recall_error),
    .activation_sum_o(neuron1_sum_o),
    .weight_o(neuron1_weight),
    .eligibility_o(neuron1_eligibility),
    .target_weight_o(neuron1_target_weight),
    .adam_m_o(neuron1_adam_m),
    .adam_v_o(neuron1_adam_v)
  );
endmodule

/* verilator lint_on DECLFILENAME */
`default_nettype wire
