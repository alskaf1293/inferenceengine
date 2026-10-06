`default_nettype none

module tb_local_pc_synapse;
  localparam integer DATA_WIDTH = 16;
  localparam integer FRAC_BITS = 8;
  localparam integer BATCH_SIZE = 64;

  logic clk;
  logic rst_n;
  logic load;
  logic update;
  logic signed [DATA_WIDTH-1:0] load_weight;
  logic signed [DATA_WIDTH-1:0] load_eligibility;
  logic signed [DATA_WIDTH-1:0] pre_activity;
  logic signed [DATA_WIDTH-1:0] post_error;
  logic signed [DATA_WIDTH-1:0] decay;
  logic signed [DATA_WIDTH-1:0] learning_rate;
  logic signed [DATA_WIDTH-1:0] weight;
  logic signed [DATA_WIDTH-1:0] eligibility;
  logic signed [DATA_WIDTH-1:0] contribution;

  integer i;
  integer expected_gradient;
  integer expected_mean;
  integer expected_decayed;
  integer expected_eligibility;
  integer expected_delta;
  integer expected_weight;
  integer expected_contribution;

  always #5 clk = !clk;

  local_pc_synapse #(
    .DATA_WIDTH(DATA_WIDTH),
    .FRAC_BITS(FRAC_BITS),
    .BATCH_SIZE(BATCH_SIZE)
  ) synapse (
    .clk(clk),
    .rst_n(rst_n),
    .load_i(load),
    .load_weight_i(load_weight),
    .load_eligibility_i(load_eligibility),
    .update_i(update),
    .pre_activity_i(pre_activity),
    .post_error_i(post_error),
    .decay_i(decay),
    .learning_rate_i(learning_rate),
    .weight_o(weight),
    .eligibility_o(eligibility),
    .contribution_o(contribution)
  );

  function automatic integer qmul(input integer left, input integer right);
    begin
      qmul = (left * right) >>> FRAC_BITS;
    end
  endfunction

  task pulse_update;
    begin
      @(negedge clk);
      update = 1'b1;
      @(posedge clk);
      @(negedge clk);
      update = 1'b0;
    end
  endtask

  initial begin
    clk = 1'b0;
    rst_n = 1'b0;
    load = 1'b0;
    update = 1'b0;
    load_weight = '0;
    load_eligibility = '0;
    pre_activity = '0;
    post_error = '0;
    decay = '0;
    learning_rate = '0;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    @(negedge clk);
    load_weight = 16'sd512;       // 2.0 in Q8
    load_eligibility = 16'sd0;
    pre_activity = 16'sd384;      // 1.5 in Q8
    post_error = -16'sd128;       // -0.5 in Q8
    decay = 16'sd230;             // ~0.898 in Q8
    learning_rate = 16'sd26;      // ~0.102 in Q8
    load = 1'b1;
    @(posedge clk);
    @(negedge clk);
    load = 1'b0;

    expected_contribution = qmul(512, 384);
    if (contribution !== expected_contribution[15:0]) begin
      $fatal(1, "contribution mismatch got %0d expected %0d", contribution, expected_contribution);
    end

    expected_gradient = qmul(-128, 384);

    for (i = 0; i < BATCH_SIZE - 1; i = i + 1) begin
      pulse_update();
      if (weight !== 16'sd512) begin
        $fatal(1, "weight changed before batch boundary at sample %0d: got %0d", i + 1, weight);
      end
      if (eligibility !== 16'sd0) begin
        $fatal(1, "eligibility changed before batch boundary at sample %0d: got %0d", i + 1, eligibility);
      end
    end

    expected_mean = expected_gradient;
    expected_decayed = qmul(0, 230);
    expected_eligibility = expected_decayed + expected_mean;
    expected_delta = qmul(26, expected_eligibility);
    expected_weight = 512 + expected_delta;

    pulse_update();

    if (eligibility !== expected_eligibility[15:0]) begin
      $fatal(1, "eligibility mismatch got %0d expected %0d", eligibility, expected_eligibility);
    end
    if (weight !== expected_weight[15:0]) begin
      $fatal(1, "weight mismatch got %0d expected %0d", weight, expected_weight);
    end

    expected_contribution = qmul(expected_weight, 384);
    if (contribution !== expected_contribution[15:0]) begin
      $fatal(1, "updated contribution mismatch got %0d expected %0d", contribution, expected_contribution);
    end

    pulse_update();
    if (weight !== expected_weight[15:0]) begin
      $fatal(1, "weight changed immediately after accumulator clear: got %0d expected %0d", weight, expected_weight);
    end

    $display("local PC synapse RTL PASS: batch64 weight=%0d eligibility=%0d contribution=%0d", weight, eligibility, contribution);
    $finish;
  end
endmodule

`default_nettype wire
