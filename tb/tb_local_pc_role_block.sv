`default_nettype none
/* verilator lint_off UNUSEDSIGNAL */
/* verilator lint_off UNUSEDPARAM */

module tb_local_pc_role_block;
  localparam integer DATA_WIDTH = 16;
  localparam integer NEURONS = 2;
  localparam integer ROLE_BITS = NEURONS * DATA_WIDTH;

  logic clk, rst_n, load, live_write, recall_valid_i, update;
  logic load_neuron;
  logic [5:0] recall_slot;
  logic signed [15:0] load_weight, load_eligibility, decay, learning_rate, precision, target_rate, transition_coupling;
  logic signed [ROLE_BITS-1:0] live_activity, live_error;
  logic recall_valid_o;
  logic signed [ROLE_BITS-1:0] recall_activity, recall_error, activation_sum, weight, target_weight, adam_m, adam_v;
  integer i;

  always #5 clk = !clk;

  local_pc_role_block dut (
    .clk(clk), .rst_n(rst_n), .load_i(load), .load_neuron_i(load_neuron), .load_weight_i(load_weight), .load_eligibility_i(load_eligibility),
    .live_write_i(live_write), .live_activity_i(live_activity), .live_error_i(live_error), .recall_valid_i(recall_valid_i), .recall_slot_i(recall_slot), .update_i(update),
    .decay_i(decay), .learning_rate_i(learning_rate), .precision_i(precision), .target_rate_i(target_rate), .transition_coupling_i(transition_coupling),
    .recall_valid_o(recall_valid_o), .recall_activity_o(recall_activity), .recall_error_o(recall_error), .activation_sum_o(activation_sum),
    .weight_o(weight), .target_weight_o(target_weight), .adam_m_o(adam_m), .adam_v_o(adam_v)
  );

  task load_one(input logic n, input logic signed [15:0] w);
    begin
      @(negedge clk); load = 1'b1; load_neuron = n; load_weight = w; load_eligibility = '0;
      @(posedge clk); @(negedge clk); load = 1'b0;
    end
  endtask

  task pulse_update;
    begin
      @(negedge clk); update = 1'b1; @(posedge clk); @(negedge clk); update = 1'b0;
    end
  endtask

  initial begin
    clk = 0; rst_n = 0; load = 0; live_write = 0; recall_valid_i = 0; update = 0; recall_slot = 0;
    load_weight = 0; load_eligibility = 0; decay = 16'sd230; learning_rate = 16'sd26; precision = 16'sd256; target_rate = 16'sd13; transition_coupling = 16'sd8;
    live_activity = 0; live_error = 0;
    repeat (3) @(posedge clk); rst_n = 1;
    load_one(1'b0, 16'sd256);
    load_one(1'b1, 16'sd512);

    for (i = 0; i < 64; i = i + 1) begin
      @(negedge clk); live_write = 1'b1; live_activity = {16'sd512 + i[15:0], 16'sd256 + i[15:0]}; live_error = {-16'sd64, 16'sd32};
      @(posedge clk);
    end
    @(negedge clk); live_write = 0; recall_slot = 6'd3; recall_valid_i = 1'b1;
    @(posedge clk); @(negedge clk); recall_valid_i = 0;
    if (!recall_valid_o) $fatal(1, "role block did not recall from both local tiles");
    if (activation_sum === '0) $fatal(1, "role block activation sums are zero");

    for (i = 0; i < 64; i = i + 1) pulse_update();
    if (adam_m === '0) $fatal(1, "role block Adam state did not update");
    if (target_weight !== {16'sd512, 16'sd256}) $fatal(1, "role target weights should initialize locally");
    $display("local PC role block RTL PASS: sum=%0d weight=%0d", $signed(activation_sum[15:0]), $signed(weight[15:0]));
    $finish;
  end
endmodule

/* verilator lint_on UNUSEDPARAM */
/* verilator lint_on UNUSEDSIGNAL */
`default_nettype wire
