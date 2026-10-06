`default_nettype none
/* verilator lint_off DECLFILENAME */

// One synapse-owned predictive-coding update primitive.
// Persistent state owned here:
//   weight_q        : synaptic fast weight
//   target_weight_q : synaptic slow/target copy
//   eligibility_q   : committed local trace from the last completed batch
//   grad_acc_q      : per-synapse minibatch accumulator
//   adam_m_q        : per-synapse first-moment optimizer state
//   adam_v_q        : per-synapse second-moment optimizer state
//   batch_count_q   : local sample counter for BATCH_SIZE recalled samples
// update_i accumulates one recalled-sample gradient.  The fast weight, Adam
// state, target copy, and eligibility are changed only after the BATCH_SIZE-th
// contribution, matching fixed-weight minibatch semantics.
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
  input  logic signed [DATA_WIDTH-1:0] precision_i,
  input  logic signed [DATA_WIDTH-1:0] target_rate_i,
  input  logic signed [DATA_WIDTH-1:0] transition_coupling_i,
  output logic signed [DATA_WIDTH-1:0] weight_o,
  output logic signed [DATA_WIDTH-1:0] eligibility_o,
  output logic signed [DATA_WIDTH-1:0] target_weight_o,
  output logic signed [DATA_WIDTH-1:0] adam_m_o,
  output logic signed [DATA_WIDTH-1:0] adam_v_o,
  output logic signed [DATA_WIDTH-1:0] contribution_o,
  output logic signed [DATA_WIDTH-1:0] target_contribution_o
);
  localparam integer WIDE_WIDTH = DATA_WIDTH * 2;
  logic signed [DATA_WIDTH-1:0] weight_q;
  logic signed [DATA_WIDTH-1:0] target_weight_q;
  logic signed [DATA_WIDTH-1:0] eligibility_q;
  logic signed [DATA_WIDTH-1:0] grad_acc_q;
  logic signed [DATA_WIDTH-1:0] adam_m_q;
  logic signed [DATA_WIDTH-1:0] adam_v_q;
  logic [BATCH_COUNT_WIDTH-1:0] batch_count_q;
  logic signed [DATA_WIDTH-1:0] gradient_q;
  logic signed [DATA_WIDTH-1:0] coupled_gradient_q;
  logic signed [DATA_WIDTH-1:0] next_grad_acc;
  logic signed [DATA_WIDTH-1:0] grad_mean_q;
  logic signed [DATA_WIDTH-1:0] decayed_q;
  logic signed [DATA_WIDTH-1:0] next_eligibility;
  logic signed [DATA_WIDTH-1:0] grad_square_q;
  logic signed [DATA_WIDTH-1:0] next_adam_m;
  logic signed [DATA_WIDTH-1:0] next_adam_v;
  logic signed [DATA_WIDTH-1:0] adam_step_q;
  logic signed [DATA_WIDTH-1:0] effective_lr_q;
  logic signed [DATA_WIDTH-1:0] weight_delta;
  logic signed [DATA_WIDTH-1:0] target_delta;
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

  function automatic signed [DATA_WIDTH-1:0] abs_data(input signed [DATA_WIDTH-1:0] value);
    begin
      abs_data = value[DATA_WIDTH-1] ? sat_data(-extend_data(value)) : value;
    end
  endfunction

  function automatic signed [DATA_WIDTH-1:0] adam_precondition(
    input signed [DATA_WIDTH-1:0] m_value,
    input signed [DATA_WIDTH-1:0] v_value
  );
    logic signed [DATA_WIDTH-1:0] v_abs;
    begin
      v_abs = abs_data(v_value);
      if (v_abs > (16'sd64)) begin
        adam_precondition = m_value >>> 2;
      end else if (v_abs > (16'sd16)) begin
        adam_precondition = m_value >>> 1;
      end else begin
        adam_precondition = m_value;
      end
    end
  endfunction

  assign contribution_o = qmul(weight_q, pre_activity_i);
  assign target_contribution_o = qmul(target_weight_q, pre_activity_i);
  assign gradient_q = qmul(post_error_i, pre_activity_i);
  assign coupled_gradient_q = sat_data(extend_data(gradient_q) + extend_data(transition_coupling_i));
  assign next_grad_acc = sat_data(extend_data(grad_acc_q) + extend_data(coupled_gradient_q));
  assign grad_mean_q = next_grad_acc >>> BATCH_COUNT_WIDTH;
  assign decayed_q = qmul(eligibility_q, decay_i);
  assign next_eligibility = sat_data(extend_data(decayed_q) + extend_data(grad_mean_q));
  assign grad_square_q = qmul(grad_mean_q, grad_mean_q);
  // beta1 = 0.875, beta2 = 0.984375 fixed-point local Adam-equivalent update.
  assign next_adam_m = sat_data(extend_data(adam_m_q) + ((extend_data(grad_mean_q) - extend_data(adam_m_q)) >>> 3));
  assign next_adam_v = sat_data(extend_data(adam_v_q) + ((extend_data(grad_square_q) - extend_data(adam_v_q)) >>> 6));
  assign adam_step_q = adam_precondition(next_adam_m, next_adam_v);
  assign effective_lr_q = qmul(learning_rate_i, precision_i);
  assign weight_delta = qmul(effective_lr_q, adam_step_q);
  assign target_delta = qmul(target_rate_i, sat_data(extend_data(weight_q) - extend_data(target_weight_q)));
  assign batch_last_sample = (batch_count_q == BATCH_COUNT_WIDTH'(BATCH_SIZE - 1));
  assign weight_o = weight_q;
  assign eligibility_o = eligibility_q;
  assign target_weight_o = target_weight_q;
  assign adam_m_o = adam_m_q;
  assign adam_v_o = adam_v_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      weight_q <= '0;
      target_weight_q <= '0;
      eligibility_q <= '0;
      grad_acc_q <= '0;
      adam_m_q <= '0;
      adam_v_q <= '0;
      batch_count_q <= '0;
    end else if (load_i) begin
      weight_q <= load_weight_i;
      target_weight_q <= load_weight_i;
      eligibility_q <= load_eligibility_i;
      grad_acc_q <= '0;
      adam_m_q <= '0;
      adam_v_q <= '0;
      batch_count_q <= '0;
    end else if (update_i) begin
      if (batch_last_sample) begin
        eligibility_q <= next_eligibility;
        adam_m_q <= next_adam_m;
        adam_v_q <= next_adam_v;
        weight_q <= sat_data(extend_data(weight_q) + extend_data(weight_delta));
        target_weight_q <= sat_data(extend_data(target_weight_q) + extend_data(target_delta));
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
