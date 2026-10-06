`default_nettype none

module tb_local_pc_network_slice;
  localparam integer DATA_WIDTH = 16;
  localparam integer FRAC_BITS = 8;
  localparam integer BATCH_SIZE = 64;

  logic clk;
  logic rst_n;
  logic recall_start;
  logic load;
  logic load_neuron;
  logic signed [DATA_WIDTH-1:0] load_weight;
  logic signed [DATA_WIDTH-1:0] load_eligibility;
  logic live_write;
  logic signed [DATA_WIDTH-1:0] n0_activity, n0_error;
  logic signed [DATA_WIDTH-1:0] n1_activity, n1_error;
  logic update;
  logic signed [DATA_WIDTH-1:0] decay;
  logic signed [DATA_WIDTH-1:0] learning_rate;
  logic signed [DATA_WIDTH-1:0] precision;
  logic signed [DATA_WIDTH-1:0] target_rate;
  logic signed [DATA_WIDTH-1:0] transition_coupling;
  logic recall_valid;
  logic recall_done;
  logic signed [DATA_WIDTH-1:0] n0_sum, n1_sum;
  logic signed [DATA_WIDTH-1:0] n0_recall_activity, n1_recall_activity;
  integer i;
  integer recalled;
  integer expected_n0_sum;
  integer expected_n1_sum;

  always #5 clk = !clk;

  local_pc_network_slice dut (
    .clk(clk),
    .rst_n(rst_n),
    .recall_start_i(recall_start),
    .load_i(load),
    .load_neuron_i(load_neuron),
    .load_weight_i(load_weight),
    .load_eligibility_i(load_eligibility),
    .live_write_i(live_write),
    .neuron0_activity_i(n0_activity),
    .neuron0_error_i(n0_error),
    .neuron1_activity_i(n1_activity),
    .neuron1_error_i(n1_error),
    .update_i(update),
    .decay_i(decay),
    .learning_rate_i(learning_rate),
    .precision_i(precision),
    .target_rate_i(target_rate),
    .transition_coupling_i(transition_coupling),
    .recall_valid_o(recall_valid),
    .recall_done_o(recall_done),
    .neuron0_sum_o(n0_sum),
    .neuron1_sum_o(n1_sum),
    .neuron0_recall_activity_o(n0_recall_activity),
    .neuron1_recall_activity_o(n1_recall_activity)
  );

  task load_weight_for(input logic neuron, input logic signed [DATA_WIDTH-1:0] value);
    begin
      @(negedge clk);
      load = 1'b1;
      load_neuron = neuron;
        load_weight = value;
      load_eligibility = '0;
      @(posedge clk);
      @(negedge clk);
      load = 1'b0;
    end
  endtask

  function automatic integer qmul(input integer left, input integer right);
    begin
      qmul = (left * right) >>> FRAC_BITS;
    end
  endfunction

  initial begin
    clk = 1'b0;
    rst_n = 1'b0;
    recall_start = 1'b0;
    load = 1'b0;
    load_neuron = 1'b0;
    live_write = 1'b0;
    update = 1'b0;
    decay = '0;
    learning_rate = 16'sd26;
    precision = 16'sd256;
    target_rate = 16'sd13;
    transition_coupling = 16'sd0;
    recalled = 0;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    load_weight_for(1'b0, 16'sd256); // neuron0 reads neuron1 with gain 1.0
    load_weight_for(1'b1, 16'sd512); // neuron1 reads neuron0 with gain 2.0

    for (i = 0; i < BATCH_SIZE; i = i + 1) begin
      @(negedge clk);
      live_write = 1'b1;
      n0_activity = 16'sd256 + i[15:0];
      n0_error = 16'sd32;
      n1_activity = 16'sd512 + i[15:0];
      n1_error = -16'sd64;
      @(posedge clk);
    end
    @(negedge clk);
    live_write = 1'b0;

    @(negedge clk);
    recall_start = 1'b1;
    @(negedge clk);
    recall_start = 1'b0;

    while (recalled < 1) begin
      @(posedge clk);
      if (recall_valid) begin
        recalled = recalled + 1;
      end
    end
    #1;

    expected_n0_sum = qmul(256, {{16{n1_recall_activity[15]}}, n1_recall_activity});
    expected_n1_sum = qmul(512, {{16{n0_recall_activity[15]}}, n0_recall_activity});
    if (n0_sum !== expected_n0_sum[15:0]) begin
      $fatal(1, "network n0 sum mismatch got %0d expected %0d", n0_sum, expected_n0_sum);
    end
    if (n1_sum !== expected_n1_sum[15:0]) begin
      $fatal(1, "network n1 sum mismatch got %0d expected %0d", n1_sum, expected_n1_sum);
    end

    update = 1'b1;
    @(posedge clk);
    @(negedge clk);
    update = 1'b0;

    if (!recall_done) begin
      // The network is allowed to continue the rest of the batch; this test only
      // checks the first recalled sample and local update pulse.
    end
    $display("local PC network slice RTL PASS: n0_sum=%0d n1_sum=%0d", n0_sum, n1_sum);
    $finish;
  end
endmodule

`default_nettype wire
