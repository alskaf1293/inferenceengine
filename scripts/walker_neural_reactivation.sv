`default_nettype none

// Canonical deployment placeholder.  The physical engine uses this stateless
// block until a compressed, locally learned recurrent implementation passes
// the architecture gate.  It prevents the audit-only transition store below
// from leaking into an ordinary engine build.
module walker_reactivation_disabled #(
  parameter integer OBSERVATION_DIM = 17,
  parameter integer ACTION_DIM = 6
)(
  input logic clk,
  input logic rst_n,
  input logic live_write_i,
  input logic signed [OBSERVATION_DIM*32-1:0] observation_i,
  input logic signed [ACTION_DIM*24-1:0] action_i,
  input logic signed [31:0] reward_q20_i,
  input logic signed [OBSERVATION_DIM*32-1:0] next_observation_i,
  input logic done_i,
  input logic reactivate_i,
  output logic valid_o,
  output logic signed [OBSERVATION_DIM*32-1:0] observation_o,
  output logic signed [ACTION_DIM*24-1:0] action_o,
  output logic signed [31:0] reward_q20_o,
  output logic signed [OBSERVATION_DIM*32-1:0] next_observation_o,
  output logic done_o
);
  always_comb begin
    valid_o = 1'b0;
    observation_o = '0;
    action_o = '0;
    reward_q20_o = '0;
    next_observation_o = '0;
    done_o = 1'b0;
  end
endmodule

// Finite-support reference circuit used to audit live/reactivated update parity.
// This allocates one phase slot per retained transition and therefore does not
// satisfy the final compressed neural-reactivation architecture guardrail.
module walker_finite_support_reactivation_reference #(
  parameter integer CAPACITY = 32,
  parameter integer OBSERVATION_DIM = 17,
  parameter integer ACTION_DIM = 6,
  parameter integer PHASE_WIDTH = $clog2(CAPACITY)
)(
  input logic clk,
  input logic rst_n,
  input logic live_write_i,
  input logic signed [OBSERVATION_DIM*32-1:0] observation_i,
  input logic signed [ACTION_DIM*24-1:0] action_i,
  input logic signed [31:0] reward_q20_i,
  input logic signed [OBSERVATION_DIM*32-1:0] next_observation_i,
  input logic done_i,
  input logic reactivate_i,
  output logic valid_o,
  output logic signed [OBSERVATION_DIM*32-1:0] observation_o,
  output logic signed [ACTION_DIM*24-1:0] action_o,
  output logic signed [31:0] reward_q20_o,
  output logic signed [OBSERVATION_DIM*32-1:0] next_observation_o,
  output logic done_o
);
  logic signed [31:0] observation_synapse [0:CAPACITY-1][0:OBSERVATION_DIM-1];
  logic signed [23:0] action_synapse [0:CAPACITY-1][0:ACTION_DIM-1];
  logic signed [31:0] reward_synapse [0:CAPACITY-1];
  logic signed [31:0] next_observation_synapse [0:CAPACITY-1][0:OBSERVATION_DIM-1];
  logic done_synapse [0:CAPACITY-1];
  logic [PHASE_WIDTH-1:0] write_phase_q, reactivation_phase_q;
  logic [PHASE_WIDTH:0] valid_phases_q;

  always_comb begin
    valid_o = valid_phases_q != 0;
    reward_q20_o = reward_synapse[reactivation_phase_q];
    done_o = done_synapse[reactivation_phase_q];
    for (integer read_index = 0; read_index < OBSERVATION_DIM; read_index = read_index + 1) begin
      observation_o[read_index*32+:32] = observation_synapse[reactivation_phase_q][read_index];
      next_observation_o[read_index*32+:32] = next_observation_synapse[reactivation_phase_q][read_index];
    end
    for (integer read_index = 0; read_index < ACTION_DIM; read_index = read_index + 1)
      action_o[read_index*24+:24] = action_synapse[reactivation_phase_q][read_index];
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      write_phase_q <= '0;
      reactivation_phase_q <= '0;
      valid_phases_q <= '0;
    end else begin
      if (live_write_i) begin
        for (integer write_index = 0; write_index < OBSERVATION_DIM; write_index = write_index + 1) begin
          observation_synapse[write_phase_q][write_index] <= observation_i[write_index*32+:32];
          next_observation_synapse[write_phase_q][write_index] <= next_observation_i[write_index*32+:32];
        end
        for (integer write_index = 0; write_index < ACTION_DIM; write_index = write_index + 1)
          action_synapse[write_phase_q][write_index] <= action_i[write_index*24+:24];
        reward_synapse[write_phase_q] <= reward_q20_i;
        done_synapse[write_phase_q] <= done_i;
        write_phase_q <= write_phase_q == CAPACITY-1 ? '0 : write_phase_q + 1'b1;
        if (valid_phases_q < CAPACITY)
          valid_phases_q <= valid_phases_q + 1'b1;
      end
      if (reactivate_i && valid_phases_q != 0)
        reactivation_phase_q <= reactivation_phase_q == valid_phases_q-1
          ? '0 : reactivation_phase_q + 1'b1;
    end
  end
endmodule

`default_nettype wire
