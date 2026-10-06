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
  logic signed [DATA_WIDTH-1:0] precision;
  logic signed [DATA_WIDTH-1:0] target_rate;
  logic signed [DATA_WIDTH-1:0] transition_coupling;
  logic signed [DATA_WIDTH-1:0] weight;
  logic signed [DATA_WIDTH-1:0] eligibility;
  logic signed [DATA_WIDTH-1:0] target_weight;
  logic signed [DATA_WIDTH-1:0] adam_m;
  logic signed [DATA_WIDTH-1:0] adam_v;
  logic signed [DATA_WIDTH-1:0] contribution;
  logic signed [DATA_WIDTH-1:0] target_contribution;

  integer i;
  integer expected_gradient;
  integer expected_coupled_gradient;
  integer expected_mean;
  integer expected_square;
  integer expected_m;
  integer expected_v;
  integer expected_step;
  integer expected_delta;
  integer expected_weight;
  integer expected_eligibility;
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
    .precision_i(precision),
    .target_rate_i(target_rate),
    .transition_coupling_i(transition_coupling),
    .weight_o(weight),
    .eligibility_o(eligibility),
    .target_weight_o(target_weight),
    .adam_m_o(adam_m),
    .adam_v_o(adam_v),
    .contribution_o(contribution),
    .target_contribution_o(target_contribution)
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
    precision = '0;
    target_rate = '0;
    transition_coupling = '0;

    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    @(negedge clk);
    load_weight = 16'sd512;
    load_eligibility = 16'sd0;
    pre_activity = 16'sd384;
    post_error = -16'sd128;
    decay = 16'sd230;
    learning_rate = 16'sd26;
    precision = 16'sd256;
    target_rate = 16'sd13;
    transition_coupling = 16'sd16;
    load = 1'b1;
    @(posedge clk);
    @(negedge clk);
    load = 1'b0;

    expected_contribution = qmul(512, 384);
    if (contribution !== expected_contribution[15:0]) begin
      $fatal(1, "contribution mismatch got %0d expected %0d", contribution, expected_contribution);
    end
    if (target_weight !== 16'sd512) begin
      $fatal(1, "target weight did not initialize locally");
    end
    if (target_contribution !== expected_contribution[15:0]) begin
      $fatal(1, "target contribution mismatch got %0d expected %0d", target_contribution, expected_contribution);
    end

    expected_gradient = qmul(-128, 384);
    expected_coupled_gradient = expected_gradient + 16;

    for (i = 0; i < BATCH_SIZE - 1; i = i + 1) begin
      pulse_update();
      if (weight !== 16'sd512) $fatal(1, "weight changed before batch boundary at %0d", i + 1);
      if (target_weight !== 16'sd512) $fatal(1, "target changed before batch boundary at %0d", i + 1);
      if (adam_m !== 16'sd0 || adam_v !== 16'sd0) $fatal(1, "Adam state changed before batch boundary");
    end

    expected_mean = expected_coupled_gradient;
    expected_square = qmul(expected_mean, expected_mean);
    expected_m = expected_mean >>> 3;
    expected_v = expected_square >>> 6;
    expected_step = expected_m;
    expected_delta = qmul(26, expected_step);
    expected_weight = 512 + expected_delta;
    expected_eligibility = expected_mean;

    pulse_update();

    if (eligibility !== expected_eligibility[15:0]) $fatal(1, "eligibility mismatch got %0d expected %0d", eligibility, expected_eligibility);
    if (adam_m !== expected_m[15:0]) $fatal(1, "adam_m mismatch got %0d expected %0d", adam_m, expected_m);
    if (adam_v !== expected_v[15:0]) $fatal(1, "adam_v mismatch got %0d expected %0d", adam_v, expected_v);
    if (weight !== expected_weight[15:0]) $fatal(1, "weight mismatch got %0d expected %0d", weight, expected_weight);
    if (target_weight !== 16'sd512) $fatal(1, "target should move on next boundary because delta uses pre-update fast weight");

    for (i = 0; i < BATCH_SIZE; i = i + 1) begin
      pulse_update();
    end
    if (target_weight === 16'sd512) begin
      $fatal(1, "target slow copy did not move toward fast weight on second boundary");
    end

    $display("local PC synapse RTL PASS: gds5 weight=%0d target=%0d m=%0d v=%0d", weight, target_weight, adam_m, adam_v);
    $finish;
  end
endmodule

`default_nettype wire
