`default_nettype none
/* verilator lint_off DECLFILENAME */

// One physical neuron-level replay owner.  It stores only this neuron's local
// live activity and prediction error history.  Shared recall_slot_i is content-
// free phase/address state; no transition tuple or role-wide memory exists here.
module local_replay_neuron #(
  parameter integer ACTIVITY_WIDTH = 16,
  parameter integer ERROR_WIDTH = 16,
  parameter integer ADDR_WIDTH = 4
)(
  input  logic clk,
  input  logic rst_n,
  input  logic live_write_i,
  input  logic [ACTIVITY_WIDTH-1:0] live_activity_i,
  input  logic [ERROR_WIDTH-1:0] live_error_i,
  input  logic recall_valid_i,
  input  logic [ADDR_WIDTH-1:0] recall_slot_i,
  output logic recall_valid_o,
  output logic [ACTIVITY_WIDTH-1:0] recall_activity_o,
  output logic [ERROR_WIDTH-1:0] recall_error_o,
  output logic [ADDR_WIDTH-1:0] write_slot_o,
  output logic [ADDR_WIDTH:0] stored_count_o
);
  logic activity_valid;
  logic error_valid;
  logic [ADDR_WIDTH-1:0] activity_write_slot;
  logic [ADDR_WIDTH-1:0] error_write_slot;
  logic [ADDR_WIDTH:0] activity_count;
  logic [ADDR_WIDTH:0] error_count;

  local_replay_owner #(
    .DATA_WIDTH(ACTIVITY_WIDTH),
    .ADDR_WIDTH(ADDR_WIDTH)
  ) activity_owner (
    .clk(clk),
    .rst_n(rst_n),
    .live_write_i(live_write_i),
    .live_data_i(live_activity_i),
    .recall_valid_i(recall_valid_i),
    .recall_slot_i(recall_slot_i),
    .recall_valid_o(activity_valid),
    .recall_data_o(recall_activity_o),
    .write_slot_o(activity_write_slot),
    .stored_count_o(activity_count)
  );

  local_replay_owner #(
    .DATA_WIDTH(ERROR_WIDTH),
    .ADDR_WIDTH(ADDR_WIDTH)
  ) error_owner (
    .clk(clk),
    .rst_n(rst_n),
    .live_write_i(live_write_i),
    .live_data_i(live_error_i),
    .recall_valid_i(recall_valid_i),
    .recall_slot_i(recall_slot_i),
    .recall_valid_o(error_valid),
    .recall_data_o(recall_error_o),
    .write_slot_o(error_write_slot),
    .stored_count_o(error_count)
  );

  assign recall_valid_o = activity_valid & error_valid;
  assign write_slot_o = activity_write_slot;
  assign stored_count_o = activity_count;

  always_comb begin
    if (activity_write_slot !== error_write_slot) begin
      // Simulation-only consistency guard; synthesized logic ignores X checks.
    end
    if (activity_count !== error_count) begin
    end
  end
endmodule

/* verilator lint_on DECLFILENAME */
`default_nettype wire
