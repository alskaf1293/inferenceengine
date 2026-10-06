`default_nettype none
/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */

// GDS-7: five-role physical skeleton.  This composes role blocks for encoder,
// transition, decoder, policy, and value/G.  It is a skeleton: it proves role
// block composition while preserving local tile state ownership.
module local_pc_five_role_skeleton #(
  parameter integer ROLE_NEURONS = 2,
  parameter integer DATA_WIDTH = 16,
  parameter integer FRAC_BITS = 8,
  parameter integer ADDR_WIDTH = 6,
  parameter integer BATCH_SIZE = 64,
  parameter integer ROLE_BITS = ROLE_NEURONS * DATA_WIDTH
)(
  input  logic clk,
  input  logic rst_n,
  input  logic load_i,
  input  logic [2:0] load_role_i,
  input  logic load_neuron_i,
  input  logic signed [DATA_WIDTH-1:0] load_weight_i,
  input  logic signed [DATA_WIDTH-1:0] load_eligibility_i,
  input  logic live_write_i,
  input  logic signed [ROLE_BITS-1:0] live_activity_i,
  input  logic signed [ROLE_BITS-1:0] live_error_i,
  input  logic recall_valid_i,
  input  logic [ADDR_WIDTH-1:0] recall_slot_i,
  input  logic update_i,
  input  logic signed [DATA_WIDTH-1:0] decay_i,
  input  logic signed [DATA_WIDTH-1:0] learning_rate_i,
  input  logic signed [DATA_WIDTH-1:0] precision_i,
  input  logic signed [DATA_WIDTH-1:0] target_rate_i,
  input  logic signed [DATA_WIDTH-1:0] transition_coupling_i,
  output logic recall_valid_o,
  output logic signed [ROLE_BITS-1:0] policy_activity_o,
  output logic signed [ROLE_BITS-1:0] value_activity_o
);
  localparam logic [2:0] ROLE_ENCODER = 3'd0;
  localparam logic [2:0] ROLE_TRANSITION = 3'd1;
  localparam logic [2:0] ROLE_DECODER = 3'd2;
  localparam logic [2:0] ROLE_POLICY = 3'd3;
  localparam logic [2:0] ROLE_VALUE = 3'd4;

  logic [4:0] valid;
  logic signed [ROLE_BITS-1:0] enc_activity, trans_activity, dec_activity, pol_activity, val_activity;
  logic signed [ROLE_BITS-1:0] enc_error, trans_error, dec_error, pol_error, val_error;
  logic signed [ROLE_BITS-1:0] enc_sum, trans_sum, dec_sum, pol_sum, val_sum;
  logic signed [ROLE_BITS-1:0] unused_weight [0:4];
  logic signed [ROLE_BITS-1:0] unused_target [0:4];
  logic signed [ROLE_BITS-1:0] unused_m [0:4];
  logic signed [ROLE_BITS-1:0] unused_v [0:4];

  local_pc_role_block #(.NEURONS(ROLE_NEURONS), .DATA_WIDTH(DATA_WIDTH), .FRAC_BITS(FRAC_BITS), .ADDR_WIDTH(ADDR_WIDTH), .BATCH_SIZE(BATCH_SIZE)) encoder (
    .clk(clk), .rst_n(rst_n), .load_i(load_i && load_role_i == ROLE_ENCODER), .load_neuron_i(load_neuron_i), .load_weight_i(load_weight_i), .load_eligibility_i(load_eligibility_i),
    .live_write_i(live_write_i), .live_activity_i(live_activity_i), .live_error_i(live_error_i), .recall_valid_i(recall_valid_i), .recall_slot_i(recall_slot_i), .update_i(update_i),
    .decay_i(decay_i), .learning_rate_i(learning_rate_i), .precision_i(precision_i), .target_rate_i(target_rate_i), .transition_coupling_i(transition_coupling_i),
    .recall_valid_o(valid[0]), .recall_activity_o(enc_activity), .recall_error_o(enc_error), .activation_sum_o(enc_sum), .weight_o(unused_weight[0]), .target_weight_o(unused_target[0]), .adam_m_o(unused_m[0]), .adam_v_o(unused_v[0])
  );
  local_pc_role_block #(.NEURONS(ROLE_NEURONS), .DATA_WIDTH(DATA_WIDTH), .FRAC_BITS(FRAC_BITS), .ADDR_WIDTH(ADDR_WIDTH), .BATCH_SIZE(BATCH_SIZE)) transition (
    .clk(clk), .rst_n(rst_n), .load_i(load_i && load_role_i == ROLE_TRANSITION), .load_neuron_i(load_neuron_i), .load_weight_i(load_weight_i), .load_eligibility_i(load_eligibility_i),
    .live_write_i(live_write_i), .live_activity_i(live_activity_i), .live_error_i(live_error_i), .recall_valid_i(recall_valid_i), .recall_slot_i(recall_slot_i), .update_i(update_i),
    .decay_i(decay_i), .learning_rate_i(learning_rate_i), .precision_i(precision_i), .target_rate_i(target_rate_i), .transition_coupling_i(transition_coupling_i),
    .recall_valid_o(valid[1]), .recall_activity_o(trans_activity), .recall_error_o(trans_error), .activation_sum_o(trans_sum), .weight_o(unused_weight[1]), .target_weight_o(unused_target[1]), .adam_m_o(unused_m[1]), .adam_v_o(unused_v[1])
  );
  local_pc_role_block #(.NEURONS(ROLE_NEURONS), .DATA_WIDTH(DATA_WIDTH), .FRAC_BITS(FRAC_BITS), .ADDR_WIDTH(ADDR_WIDTH), .BATCH_SIZE(BATCH_SIZE)) decoder (
    .clk(clk), .rst_n(rst_n), .load_i(load_i && load_role_i == ROLE_DECODER), .load_neuron_i(load_neuron_i), .load_weight_i(load_weight_i), .load_eligibility_i(load_eligibility_i),
    .live_write_i(live_write_i), .live_activity_i(live_activity_i), .live_error_i(live_error_i), .recall_valid_i(recall_valid_i), .recall_slot_i(recall_slot_i), .update_i(update_i),
    .decay_i(decay_i), .learning_rate_i(learning_rate_i), .precision_i(precision_i), .target_rate_i(target_rate_i), .transition_coupling_i(transition_coupling_i),
    .recall_valid_o(valid[2]), .recall_activity_o(dec_activity), .recall_error_o(dec_error), .activation_sum_o(dec_sum), .weight_o(unused_weight[2]), .target_weight_o(unused_target[2]), .adam_m_o(unused_m[2]), .adam_v_o(unused_v[2])
  );
  local_pc_role_block #(.NEURONS(ROLE_NEURONS), .DATA_WIDTH(DATA_WIDTH), .FRAC_BITS(FRAC_BITS), .ADDR_WIDTH(ADDR_WIDTH), .BATCH_SIZE(BATCH_SIZE)) policy (
    .clk(clk), .rst_n(rst_n), .load_i(load_i && load_role_i == ROLE_POLICY), .load_neuron_i(load_neuron_i), .load_weight_i(load_weight_i), .load_eligibility_i(load_eligibility_i),
    .live_write_i(live_write_i), .live_activity_i(live_activity_i), .live_error_i(live_error_i), .recall_valid_i(recall_valid_i), .recall_slot_i(recall_slot_i), .update_i(update_i),
    .decay_i(decay_i), .learning_rate_i(learning_rate_i), .precision_i(precision_i), .target_rate_i(target_rate_i), .transition_coupling_i(transition_coupling_i),
    .recall_valid_o(valid[3]), .recall_activity_o(pol_activity), .recall_error_o(pol_error), .activation_sum_o(pol_sum), .weight_o(unused_weight[3]), .target_weight_o(unused_target[3]), .adam_m_o(unused_m[3]), .adam_v_o(unused_v[3])
  );
  local_pc_role_block #(.NEURONS(ROLE_NEURONS), .DATA_WIDTH(DATA_WIDTH), .FRAC_BITS(FRAC_BITS), .ADDR_WIDTH(ADDR_WIDTH), .BATCH_SIZE(BATCH_SIZE)) value (
    .clk(clk), .rst_n(rst_n), .load_i(load_i && load_role_i == ROLE_VALUE), .load_neuron_i(load_neuron_i), .load_weight_i(load_weight_i), .load_eligibility_i(load_eligibility_i),
    .live_write_i(live_write_i), .live_activity_i(live_activity_i), .live_error_i(live_error_i), .recall_valid_i(recall_valid_i), .recall_slot_i(recall_slot_i), .update_i(update_i),
    .decay_i(decay_i), .learning_rate_i(learning_rate_i), .precision_i(precision_i), .target_rate_i(target_rate_i), .transition_coupling_i(transition_coupling_i),
    .recall_valid_o(valid[4]), .recall_activity_o(val_activity), .recall_error_o(val_error), .activation_sum_o(val_sum), .weight_o(unused_weight[4]), .target_weight_o(unused_target[4]), .adam_m_o(unused_m[4]), .adam_v_o(unused_v[4])
  );

  assign recall_valid_o = &valid;
  assign policy_activity_o = pol_activity;
  assign value_activity_o = val_activity;
endmodule

/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
`default_nettype wire
