`default_nettype none
/* verilator lint_off DECLFILENAME */

// Content-free pseudo-random recall source.  This module owns only phase/state;
// experience content remains in the local replay owners below.
module local_replay_batch_controller #(
  parameter integer ADDR_WIDTH = 4,
  parameter integer LFSR_WIDTH = 16,
  parameter integer BATCH_SIZE = 16,
  parameter logic [LFSR_WIDTH-1:0] SEED = 16'hace1
)(
  input  logic clk,
  input  logic rst_n,
  input  logic start_i,
  output logic busy_o,
  output logic valid_o,
  output logic done_o,
  output logic [ADDR_WIDTH-1:0] slot_o,
  output logic [$clog2(BATCH_SIZE+1)-1:0] batch_index_o
);
  localparam integer COUNT_WIDTH = $clog2(BATCH_SIZE+1);
  /* verilator lint_off WIDTHTRUNC */
  localparam logic [COUNT_WIDTH-1:0] LAST_INDEX = BATCH_SIZE - 1;
  /* verilator lint_on WIDTHTRUNC */
  logic [LFSR_WIDTH-1:0] lfsr_q;
  logic [COUNT_WIDTH-1:0] count_q;
  logic feedback;
  logic [LFSR_WIDTH-1:0] next_lfsr;

  assign feedback = lfsr_q[LFSR_WIDTH-1] ^ lfsr_q[13] ^ lfsr_q[12] ^ lfsr_q[10];
  assign next_lfsr = {lfsr_q[LFSR_WIDTH-2:0], feedback};

  always_ff @(posedge clk) begin
    valid_o <= 1'b0;
    done_o <= 1'b0;
    if (!rst_n) begin
      lfsr_q <= SEED == '0 ? {{(LFSR_WIDTH-1){1'b0}}, 1'b1} : SEED;
      count_q <= '0;
      busy_o <= 1'b0;
      slot_o <= '0;
      batch_index_o <= '0;
    end else begin
      if (start_i && !busy_o) begin
        busy_o <= 1'b1;
        count_q <= '0;
      end
      if (busy_o) begin
        lfsr_q <= next_lfsr;
        slot_o <= next_lfsr[ADDR_WIDTH-1:0];
        batch_index_o <= count_q;
        valid_o <= 1'b1;
        if (count_q == LAST_INDEX) begin
          busy_o <= 1'b0;
          done_o <= 1'b1;
          count_q <= '0;
        end else begin
          count_q <= count_q + 1'b1;
        end
      end
    end
  end
endmodule

// One local owner of one stored replay field.  This may represent one physical
// neuron, neuron tile, or synapse-local owner.  It never stores or transports a
// full transition tuple.
module local_replay_owner #(
  parameter integer DATA_WIDTH = 16,
  parameter integer ADDR_WIDTH = 4
)(
  input  logic clk,
  input  logic rst_n,
  input  logic live_write_i,
  input  logic [DATA_WIDTH-1:0] live_data_i,
  input  logic recall_valid_i,
  input  logic [ADDR_WIDTH-1:0] recall_slot_i,
  output logic recall_valid_o,
  output logic [DATA_WIDTH-1:0] recall_data_o,
  output logic [ADDR_WIDTH-1:0] write_slot_o,
  output logic [ADDR_WIDTH:0] stored_count_o
);
  localparam integer CAPACITY = 1 << ADDR_WIDTH;
  logic [DATA_WIDTH-1:0] memory [0:CAPACITY-1];
  logic [ADDR_WIDTH-1:0] write_ptr_q;
  logic [ADDR_WIDTH:0] stored_count_q;

  assign write_slot_o = write_ptr_q;
  assign stored_count_o = stored_count_q;

  always_ff @(posedge clk) begin
    recall_valid_o <= 1'b0;
    if (!rst_n) begin
      write_ptr_q <= '0;
      stored_count_q <= '0;
      recall_data_o <= '0;
    end else begin
      if (live_write_i) begin
        memory[write_ptr_q] <= live_data_i;
        write_ptr_q <= write_ptr_q + 1'b1;
        if (stored_count_q != CAPACITY[ADDR_WIDTH:0]) begin
          stored_count_q <= stored_count_q + 1'b1;
        end
      end
      if (recall_valid_i) begin
        recall_data_o <= memory[recall_slot_i];
        recall_valid_o <= 1'b1;
      end
    end
  end
endmodule

/* verilator lint_on DECLFILENAME */
`default_nettype wire
