`default_nettype none
/* verilator lint_off DECLFILENAME */

// One synapse-owned predictive-coding update primitive.
// Persistent state owned here:
//   weight_q      : synaptic weight
//   eligibility_q : committed local trace from the last completed batch
//   grad_acc_q    : per-synapse minibatch accumulator
//   batch_count_q : local sample counter for BATCH_SIZE recalled samples
// Update inputs are local to the edge: pre activity, post prediction error,
// decay, and learning-rate modulatory scalar.  update_i accumulates one
// recalled-sample gradient.  The synaptic weight is changed only after the
// BATCH_SIZE-th contribution, matching fixed-weight minibatch semantics.
module local_pc_synapse #(
  parameter integer DATA_WIDTH = 16,
  parameter integer FRAC_BITS = 8,
  parameter integer BATCH_SIZE = 64,
  parameter integer BATCH_COUNT_WIDTH = (BATCH_SIZE <= 1) ? 1 : $clog2(BATCH_SIZE)
)(
  input  logic clk,
  input  logic rst_n,
  input  logic load_i,
  input  logic signed [DATA_WIDTH-1:0] load_weight_i,
  input  logic signed [DATA_WIDTH-1:0] load_eligibility_i,
  input  logic update_i,
  input  logic signed [DATA_WIDTH-1:0] pre_activity_i,
  input  logic signed [DATA_WIDTH-1:0] post_error_i,
  input  logic signed [DATA_WIDTH-1:0] decay_i,
  input  logic signed [DATA_WIDTH-1:0] learning_rate_i,
  output logic signed [DATA_WIDTH-1:0] weight_o,
  output logic signed [DATA_WIDTH-1:0] eligibility_o,
  output logic signed [DATA_WIDTH-1:0] contribution_o
);
  localparam integer WIDE_WIDTH = DATA_WIDTH * 2;
  logic signed [DATA_WIDTH-1:0] weight_q;
  logic signed [DATA_WIDTH-1:0] eligibility_q;
  logic signed [DATA_WIDTH-1:0] grad_acc_q;
  logic [BATCH_COUNT_WIDTH-1:0] batch_count_q;
  logic signed [DATA_WIDTH-1:0] gradient_q;
  logic signed [DATA_WIDTH-1:0] next_grad_acc;
  logic signed [DATA_WIDTH-1:0] grad_mean_q;
  logic signed [DATA_WIDTH-1:0] decayed_q;
  logic signed [DATA_WIDTH-1:0] next_eligibility;
  logic signed [DATA_WIDTH-1:0] weight_delta;
  logic batch_last_sample;

  function automatic signed [WIDE_WIDTH:0] extend_data(input signed [DATA_WIDTH-1:0] value);
    begin
      extend_data = {{(WIDE_WIDTH+1-DATA_WIDTH){value[DATA_WIDTH-1]}}, value};
    end
  endfunction

  function automatic signed [DATA_WIDTH-1:0] sat_data(input signed [WIDE_WIDTH:0] value);
    logic signed [WIDE_WIDTH:0] max_value;
    logic signed [WIDE_WIDTH:0] min_value;
    begin
      max_value = ({{WIDE_WIDTH{1'b0}}, 1'b1} <<< (DATA_WIDTH - 1)) - 1'b1;
      min_value = -({{WIDE_WIDTH{1'b0}}, 1'b1} <<< (DATA_WIDTH - 1));
      if (value > max_value) begin
        sat_data = {1'b0, {(DATA_WIDTH-1){1'b1}}};
      end else if (value < min_value) begin
        sat_data = {1'b1, {(DATA_WIDTH-1){1'b0}}};
      end else begin
        sat_data = value[DATA_WIDTH-1:0];
      end
    end
  endfunction

  function automatic signed [DATA_WIDTH-1:0] qmul(
    input signed [DATA_WIDTH-1:0] left,
    input signed [DATA_WIDTH-1:0] right
  );
    logic signed [WIDE_WIDTH-1:0] product;
    logic signed [WIDE_WIDTH:0] shifted;
    begin
      product = left * right;
      shifted = $signed({product[WIDE_WIDTH-1], product}) >>> FRAC_BITS;
      qmul = sat_data(shifted);
    end
  endfunction

  assign contribution_o = qmul(weight_q, pre_activity_i);
  assign gradient_q = qmul(post_error_i, pre_activity_i);
  assign next_grad_acc = sat_data(extend_data(grad_acc_q) + extend_data(gradient_q));
  assign grad_mean_q = next_grad_acc >>> BATCH_COUNT_WIDTH;
  assign decayed_q = qmul(eligibility_q, decay_i);
  assign next_eligibility = sat_data(extend_data(decayed_q) + extend_data(grad_mean_q));
  assign weight_delta = qmul(learning_rate_i, next_eligibility);
  assign batch_last_sample = (batch_count_q == BATCH_COUNT_WIDTH'(BATCH_SIZE - 1));
  assign weight_o = weight_q;
  assign eligibility_o = eligibility_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      weight_q <= '0;
      eligibility_q <= '0;
      grad_acc_q <= '0;
      batch_count_q <= '0;
    end else if (load_i) begin
      weight_q <= load_weight_i;
      eligibility_q <= load_eligibility_i;
      grad_acc_q <= '0;
      batch_count_q <= '0;
    end else if (update_i) begin
      if (batch_last_sample) begin
        eligibility_q <= next_eligibility;
        weight_q <= sat_data(extend_data(weight_q) + extend_data(weight_delta));
        grad_acc_q <= '0;
        batch_count_q <= '0;
      end else begin
        grad_acc_q <= next_grad_acc;
        batch_count_q <= batch_count_q + 1'b1;
      end
    end
  end
endmodule

/* verilator lint_on DECLFILENAME */
`default_nettype wire
