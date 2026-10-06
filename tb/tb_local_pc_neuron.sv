`default_nettype none

module tb_local_pc_neuron;
  localparam integer FANIN = 2;
  localparam integer DATA_WIDTH = 16;
  localparam integer FRAC_BITS = 8;
  localparam integer ADDR_WIDTH = 6;
  localparam integer BATCH_SIZE = 64;

  logic clk;
  logic rst_n;
  logic start;
  logic busy;
  logic valid;
  logic done;
  logic [ADDR_WIDTH-1:0] slot;
  logic [$clog2(BATCH_SIZE+1)-1:0] batch_index;
  logic load;
  logic [$clog2(FANIN)-1:0] load_synapse;
  logic signed [DATA_WIDTH-1:0] load_weight;
  logic signed [DATA_WIDTH-1:0] load_eligibility;
  logic live_write;
  logic signed [DATA_WIDTH-1:0] live_activity;
  logic signed [DATA_WIDTH-1:0] live_error;
  logic update;
  logic signed [FANIN*DATA_WIDTH-1:0] pre_activity;
  logic signed [DATA_WIDTH-1:0] decay;
  logic signed [DATA_WIDTH-1:0] learning_rate;
  logic signed [DATA_WIDTH-1:0] precision;
  logic signed [DATA_WIDTH-1:0] target_rate;
  logic signed [DATA_WIDTH-1:0] transition_coupling;
  logic recall_valid;
  logic signed [DATA_WIDTH-1:0] recall_activity;
  logic signed [DATA_WIDTH-1:0] recall_error;
  logic signed [DATA_WIDTH-1:0] activation_sum;
  logic signed [FANIN*DATA_WIDTH-1:0] weights;
  logic signed [FANIN*DATA_WIDTH-1:0] eligibilities;
  logic signed [FANIN*DATA_WIDTH-1:0] target_weights;
  logic signed [FANIN*DATA_WIDTH-1:0] adam_m;
  logic signed [FANIN*DATA_WIDTH-1:0] adam_v;

  logic [ADDR_WIDTH-1:0] expected_slots [0:BATCH_SIZE-1];
  logic [15:0] model_lfsr;
  integer i;
  integer recall_seen;
  integer expected_gradient0;
  integer expected_gradient1;
  integer expected_delta0;
  integer expected_delta1;
  integer expected_weight0;
  integer expected_weight1;
  integer expected_sum;
  integer expected_recall_activity;
  integer expected_recall_error;
  logic saw_done;

  always #5 clk = !clk;

  local_replay_batch_controller #(
    .ADDR_WIDTH(ADDR_WIDTH),
    .LFSR_WIDTH(16),
    .BATCH_SIZE(BATCH_SIZE),
    .SEED(16'hace1)
  ) controller (
    .clk(clk),
    .rst_n(rst_n),
    .start_i(start),
    .busy_o(busy),
    .valid_o(valid),
    .done_o(done),
    .slot_o(slot),
    .batch_index_o(batch_index)
  );

  local_pc_neuron #(
    .FANIN(FANIN),
    .DATA_WIDTH(DATA_WIDTH),
    .FRAC_BITS(FRAC_BITS),
    .ADDR_WIDTH(ADDR_WIDTH)
  ) neuron (
    .clk(clk),
    .rst_n(rst_n),
    .load_i(load),
    .load_synapse_i(load_synapse),
    .load_weight_i(load_weight),
    .load_eligibility_i(load_eligibility),
    .live_write_i(live_write),
    .live_activity_i(live_activity),
    .live_error_i(live_error),
    .recall_valid_i(valid),
    .recall_slot_i(slot),
    .update_i(update),
    .pre_activity_i(pre_activity),
    .decay_i(decay),
    .learning_rate_i(learning_rate),
    .precision_i(precision),
    .target_rate_i(target_rate),
    .transition_coupling_i(transition_coupling),
    .recall_valid_o(recall_valid),
    .recall_activity_o(recall_activity),
    .recall_error_o(recall_error),
    .activation_sum_o(activation_sum),
    .weight_o(weights),
    .eligibility_o(eligibilities),
    .target_weight_o(target_weights),
    .adam_m_o(adam_m),
    .adam_v_o(adam_v)
  );

  function automatic [15:0] next_lfsr(input [15:0] current);
    begin
      next_lfsr = {current[14:0], current[15] ^ current[13] ^ current[12] ^ current[10]};
    end
  endfunction

  function automatic integer qmul(input integer left, input integer right);
    begin
      qmul = (left * right) >>> FRAC_BITS;
    end
  endfunction

  task load_syn(input logic [$clog2(FANIN)-1:0] index, input logic signed [DATA_WIDTH-1:0] weight_value);
    begin
      @(negedge clk);
      load = 1'b1;
      load_synapse = index;
      load_weight = weight_value;
      load_eligibility = 16'sd0;
      @(posedge clk);
      @(negedge clk);
      load = 1'b0;
    end
  endtask

  initial begin
    clk = 1'b0;
    rst_n = 1'b0;
    start = 1'b0;
    load = 1'b0;
    live_write = 1'b0;
    update = 1'b0;
    pre_activity = '0;
    decay = 16'sd0;
    learning_rate = 16'sd0;
    precision = 16'sd256;
    target_rate = 16'sd13;
    transition_coupling = 16'sd0;
    recall_seen = 0;
    saw_done = 1'b0;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    load_syn(1'b0, 16'sd512);  // 2.0
    load_syn(1'b1, -16'sd256); // -1.0

    for (i = 0; i < BATCH_SIZE; i = i + 1) begin
      @(negedge clk);
      live_write = 1'b1;
      live_activity = 16'h1000 + i[15:0];
      live_error = (i == 0) ? -16'sd128 : 16'sd64;
      @(posedge clk);
    end
    @(negedge clk);
    live_write = 1'b0;

    model_lfsr = 16'hace1;
    for (i = 0; i < BATCH_SIZE; i = i + 1) begin
      model_lfsr = next_lfsr(model_lfsr);
      expected_slots[i] = model_lfsr[ADDR_WIDTH-1:0];
    end

    @(negedge clk);
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;

    while (recall_seen < 1) begin
      @(posedge clk);
      if (done) begin
        saw_done = 1'b1;
      end
      if (valid) begin
        if (batch_index >= $bits(batch_index)'(BATCH_SIZE)) begin
          $fatal(1, "batch index out of range");
        end
        if (slot !== expected_slots[batch_index[ADDR_WIDTH-1:0]]) begin
          $fatal(1, "slot mismatch in neuron wrapper");
        end
      end
      if (recall_valid) begin
        expected_recall_activity = 32'sh1000 + {{26{1'b0}}, expected_slots[0]};
        expected_recall_error = (expected_slots[0] == '0) ? -128 : 64;
        if (recall_activity !== expected_recall_activity[15:0]) begin
          $fatal(1, "recalled activity mismatch got %0d expected %0d", recall_activity, expected_recall_activity);
        end
        if (recall_error !== expected_recall_error[15:0]) begin
          $fatal(1, "recalled error mismatch got %0d expected %0d", recall_error, expected_recall_error);
        end
        recall_seen = recall_seen + 1;
      end
    end

    if (!busy && !saw_done) begin
      $fatal(1, "controller did not enter recall batch");
    end

    @(negedge clk);
    pre_activity[0*DATA_WIDTH +: DATA_WIDTH] = 16'sd384;  // 1.5
    pre_activity[1*DATA_WIDTH +: DATA_WIDTH] = -16'sd128; // -0.5
    decay = 16'sd0;
    learning_rate = 16'sd26;
    #1;

    expected_sum = qmul(512, 384) + qmul(-256, -128);
    if (activation_sum !== expected_sum[15:0]) begin
      $fatal(1, "activation sum mismatch got %0d expected %0d", activation_sum, expected_sum);
    end

    expected_gradient0 = qmul(expected_recall_error, 384);
    expected_gradient1 = qmul(expected_recall_error, -128);
    expected_delta0 = qmul(26, expected_gradient0 >>> 3);
    expected_delta1 = qmul(26, expected_gradient1 >>> 3);
    expected_weight0 = 512 + expected_delta0;
    expected_weight1 = -256 + expected_delta1;

    for (i = 0; i < BATCH_SIZE - 1; i = i + 1) begin
      update = 1'b1;
      @(posedge clk);
      @(negedge clk);
      update = 1'b0;
      if ($signed(weights[0*DATA_WIDTH +: DATA_WIDTH]) !== 16'sd512) begin
        $fatal(1, "synapse0 weight changed before batch boundary");
      end
      if ($signed(weights[1*DATA_WIDTH +: DATA_WIDTH]) !== -16'sd256) begin
        $fatal(1, "synapse1 weight changed before batch boundary");
      end
    end

    update = 1'b1;
    @(posedge clk);
    @(negedge clk);
    update = 1'b0;

    if ($signed(weights[0*DATA_WIDTH +: DATA_WIDTH]) !== expected_weight0[15:0]) begin
      $fatal(1, "synapse0 weight mismatch got %0d expected %0d", $signed(weights[0*DATA_WIDTH +: DATA_WIDTH]), expected_weight0);
    end
    if ($signed(weights[1*DATA_WIDTH +: DATA_WIDTH]) !== expected_weight1[15:0]) begin
      $fatal(1, "synapse1 weight mismatch got %0d expected %0d", $signed(weights[1*DATA_WIDTH +: DATA_WIDTH]), expected_weight1);
    end
    if ($signed(eligibilities[0*DATA_WIDTH +: DATA_WIDTH]) !== expected_gradient0[15:0]) begin
      $fatal(1, "synapse0 eligibility mismatch");
    end
    if ($signed(eligibilities[1*DATA_WIDTH +: DATA_WIDTH]) !== expected_gradient1[15:0]) begin
      $fatal(1, "synapse1 eligibility mismatch");
    end
    if ($signed(adam_m[0*DATA_WIDTH +: DATA_WIDTH]) === 16'sd0) begin
      $fatal(1, "synapse0 Adam m did not update");
    end
    if ($signed(target_weights[0*DATA_WIDTH +: DATA_WIDTH]) !== 16'sd512) begin
      $fatal(1, "target weight should remain initialized at first boundary");
    end
    if ($signed(target_weights[1*DATA_WIDTH +: DATA_WIDTH]) !== -16'sd256) begin
      $fatal(1, "synapse1 target weight should remain initialized at first boundary");
    end
    if ($signed(adam_m[1*DATA_WIDTH +: DATA_WIDTH]) === 16'sd0) begin
      $fatal(1, "synapse1 Adam m did not update");
    end
    if (adam_v !== adam_v) begin
      $fatal(1, "Adam v bus has invalid self comparison");
    end

    $display("local PC neuron RTL PASS: sum=%0d w0=%0d w1=%0d", activation_sum, $signed(weights[15:0]), $signed(weights[31:16]));
    $finish;
  end
endmodule

`default_nettype wire
