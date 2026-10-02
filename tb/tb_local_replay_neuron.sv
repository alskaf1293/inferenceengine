`default_nettype none

module tb_local_replay_neuron;
  localparam integer ADDR_WIDTH = 4;
  localparam integer CAPACITY = 1 << ADDR_WIDTH;
  localparam integer BATCH_SIZE = 16;

  logic clk;
  logic rst_n;
  logic start;
  logic busy;
  logic valid;
  logic done;
  logic [ADDR_WIDTH-1:0] slot;
  logic [$clog2(BATCH_SIZE+1)-1:0] batch_index;

  logic live_write;
  logic [15:0] n0_activity, n0_error;
  logic [15:0] n1_activity, n1_error;
  logic n0_valid, n1_valid;
  logic [15:0] n0_recall_activity, n0_recall_error;
  logic [15:0] n1_recall_activity, n1_recall_error;
  logic [ADDR_WIDTH-1:0] n0_write_slot, n1_write_slot;
  logic [ADDR_WIDTH:0] n0_count, n1_count;

  logic [15:0] expected_n0_activity [0:CAPACITY-1];
  logic [15:0] expected_n0_error [0:CAPACITY-1];
  logic [15:0] expected_n1_activity [0:CAPACITY-1];
  logic [15:0] expected_n1_error [0:CAPACITY-1];
  logic [ADDR_WIDTH-1:0] expected_slots [0:BATCH_SIZE-1];
  logic [15:0] model_lfsr;
  integer i;
  integer recalled;
  integer cycles;
  logic saw_done;
  logic saw_busy;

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

  local_replay_neuron #(
    .ACTIVITY_WIDTH(16),
    .ERROR_WIDTH(16),
    .ADDR_WIDTH(ADDR_WIDTH)
  ) neuron0 (
    .clk(clk),
    .rst_n(rst_n),
    .live_write_i(live_write),
    .live_activity_i(n0_activity),
    .live_error_i(n0_error),
    .recall_valid_i(valid),
    .recall_slot_i(slot),
    .recall_valid_o(n0_valid),
    .recall_activity_o(n0_recall_activity),
    .recall_error_o(n0_recall_error),
    .write_slot_o(n0_write_slot),
    .stored_count_o(n0_count)
  );

  local_replay_neuron #(
    .ACTIVITY_WIDTH(16),
    .ERROR_WIDTH(16),
    .ADDR_WIDTH(ADDR_WIDTH)
  ) neuron1 (
    .clk(clk),
    .rst_n(rst_n),
    .live_write_i(live_write),
    .live_activity_i(n1_activity),
    .live_error_i(n1_error),
    .recall_valid_i(valid),
    .recall_slot_i(slot),
    .recall_valid_o(n1_valid),
    .recall_activity_o(n1_recall_activity),
    .recall_error_o(n1_recall_error),
    .write_slot_o(n1_write_slot),
    .stored_count_o(n1_count)
  );

  function automatic [15:0] next_lfsr(input [15:0] current);
    begin
      next_lfsr = {current[14:0], current[15] ^ current[13] ^ current[12] ^ current[10]};
    end
  endfunction

  initial begin
    clk = 1'b0;
    rst_n = 1'b0;
    start = 1'b0;
    live_write = 1'b0;
    recalled = 0;
    cycles = 0;
    saw_done = 1'b0;
    saw_busy = 1'b0;
    n0_activity = '0;
    n0_error = '0;
    n1_activity = '0;
    n1_error = '0;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    for (i = 0; i < CAPACITY; i = i + 1) begin
      @(negedge clk);
      live_write = 1'b1;
      n0_activity = 16'h1000 + i[15:0];
      n0_error = 16'h2000 + i[15:0];
      n1_activity = 16'h3000 + i[15:0];
      n1_error = 16'h4000 + i[15:0];
      expected_n0_activity[i] = n0_activity;
      expected_n0_error[i] = n0_error;
      expected_n1_activity[i] = n1_activity;
      expected_n1_error[i] = n1_error;
      @(posedge clk);
      if (n0_write_slot !== i[ADDR_WIDTH-1:0] || n1_write_slot !== i[ADDR_WIDTH-1:0]) begin
        $fatal(1, "neuron write slots diverged at write %0d", i);
      end
    end
    @(negedge clk);
    live_write = 1'b0;
    if (n0_count !== CAPACITY[ADDR_WIDTH:0] || n1_count !== CAPACITY[ADDR_WIDTH:0]) begin
      $fatal(1, "neuron stored counts wrong: %0d %0d", n0_count, n1_count);
    end

    model_lfsr = 16'hace1;
    for (i = 0; i < BATCH_SIZE; i = i + 1) begin
      model_lfsr = next_lfsr(model_lfsr);
      expected_slots[i] = model_lfsr[ADDR_WIDTH-1:0];
    end

    @(negedge clk);
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;

    while (recalled < BATCH_SIZE) begin
      @(posedge clk);
      cycles = cycles + 1;
      if (cycles > 4 * BATCH_SIZE) begin
        $fatal(1, "timed out waiting for neuron recall batch");
      end
      if (busy) begin
        saw_busy = 1'b1;
      end
      if (done) begin
        saw_done = 1'b1;
      end
      if (valid && slot !== expected_slots[batch_index[ADDR_WIDTH-1:0]]) begin
        $fatal(1, "slot mismatch at batch index %0d", batch_index);
      end
      if (n0_valid || n1_valid) begin
        if (!(n0_valid && n1_valid)) begin
          $fatal(1, "neurons did not recall in lockstep");
        end
        if (n0_recall_activity !== expected_n0_activity[expected_slots[recalled]]) begin
          $fatal(1, "neuron0 activity mismatch at recall %0d", recalled);
        end
        if (n0_recall_error !== expected_n0_error[expected_slots[recalled]]) begin
          $fatal(1, "neuron0 error mismatch at recall %0d", recalled);
        end
        if (n1_recall_activity !== expected_n1_activity[expected_slots[recalled]]) begin
          $fatal(1, "neuron1 activity mismatch at recall %0d", recalled);
        end
        if (n1_recall_error !== expected_n1_error[expected_slots[recalled]]) begin
          $fatal(1, "neuron1 error mismatch at recall %0d", recalled);
        end
        recalled = recalled + 1;
      end
    end

    if (!saw_busy || !saw_done) begin
      $fatal(1, "controller handshake missing");
    end
    $display("local replay neuron RTL PASS: recalled %0d activity/error pairs across two neurons", recalled);
    $finish;
  end
endmodule

`default_nettype wire
