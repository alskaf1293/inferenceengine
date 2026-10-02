`default_nettype none

module tb_local_replay_memory;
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
  logic [15:0] data_a;
  logic [23:0] data_b;
  logic out_valid_a, out_valid_b;
  logic [15:0] out_a;
  logic [23:0] out_b;
  logic [ADDR_WIDTH-1:0] write_slot_a, write_slot_b;
  logic [ADDR_WIDTH:0] count_a, count_b;

  logic [15:0] expected_a [0:CAPACITY-1];
  logic [23:0] expected_b [0:CAPACITY-1];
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

  local_replay_owner #(.DATA_WIDTH(16), .ADDR_WIDTH(ADDR_WIDTH)) owner_a (
    .clk(clk),
    .rst_n(rst_n),
    .live_write_i(live_write),
    .live_data_i(data_a),
    .recall_valid_i(valid),
    .recall_slot_i(slot),
    .recall_valid_o(out_valid_a),
    .recall_data_o(out_a),
    .write_slot_o(write_slot_a),
    .stored_count_o(count_a)
  );

  local_replay_owner #(.DATA_WIDTH(24), .ADDR_WIDTH(ADDR_WIDTH)) owner_b (
    .clk(clk),
    .rst_n(rst_n),
    .live_write_i(live_write),
    .live_data_i(data_b),
    .recall_valid_i(valid),
    .recall_slot_i(slot),
    .recall_valid_o(out_valid_b),
    .recall_data_o(out_b),
    .write_slot_o(write_slot_b),
    .stored_count_o(count_b)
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
    data_a = '0;
    data_b = '0;
    recalled = 0;
    cycles = 0;
    saw_done = 1'b0;
    saw_busy = 1'b0;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    for (i = 0; i < CAPACITY; i = i + 1) begin
      @(negedge clk);
      live_write = 1'b1;
      data_a = 16'h1000 + i[15:0];
      data_b = 24'hab0000 + i[23:0];
      expected_a[i] = data_a;
      expected_b[i] = data_b;
      @(posedge clk);
      if (write_slot_a !== i[ADDR_WIDTH-1:0] || write_slot_b !== i[ADDR_WIDTH-1:0]) begin
        $fatal(1, "write slots diverged at write %0d", i);
      end
    end
    @(negedge clk);
    live_write = 1'b0;
    if (count_a !== CAPACITY[ADDR_WIDTH:0] || count_b !== CAPACITY[ADDR_WIDTH:0]) begin
      $fatal(1, "stored counts wrong: %0d %0d", count_a, count_b);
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
        $fatal(1, "timed out waiting for local recall batch");
      end
      if (busy) begin
        saw_busy = 1'b1;
      end
      if (done) begin
        saw_done = 1'b1;
      end
      if (valid) begin
        if (slot !== expected_slots[batch_index[ADDR_WIDTH-1:0]]) begin
          $fatal(1, "slot mismatch at batch index %0d: got %0d expected %0d", batch_index, slot, expected_slots[batch_index[ADDR_WIDTH-1:0]]);
        end
      end
      if (out_valid_a || out_valid_b) begin
        if (!(out_valid_a && out_valid_b)) begin
          $fatal(1, "owners did not recall in lockstep");
        end
        if (out_a !== expected_a[expected_slots[recalled]]) begin
          $fatal(1, "owner A mismatch at recall %0d", recalled);
        end
        if (out_b !== expected_b[expected_slots[recalled]]) begin
          $fatal(1, "owner B mismatch at recall %0d", recalled);
        end
        recalled = recalled + 1;
      end
    end

    if (recalled != BATCH_SIZE) begin
      $fatal(1, "wrong recalled count %0d", recalled);
    end
    if (!saw_busy) begin
      $fatal(1, "controller never asserted busy");
    end
    if (!saw_done) begin
      $fatal(1, "controller never emitted done pulse");
    end
    $display("local replay RTL PASS: recalled %0d pseudo-random slots across independent local owners", recalled);
    $finish;
  end
endmodule

`default_nettype wire
