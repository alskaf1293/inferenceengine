`default_nettype none
/* verilator lint_off UNUSEDSIGNAL */
/* verilator lint_off UNUSEDPARAM */

module tb_local_pc_five_role_skeleton;
  localparam integer DATA_WIDTH = 16;
  localparam integer ROLE_BITS = 32;

  logic clk, rst_n, load, live_write, recall_valid_i, update;
  logic [2:0] load_role;
  logic load_neuron;
  logic [5:0] recall_slot;
  logic signed [15:0] load_weight, load_eligibility, decay, learning_rate, precision, target_rate, transition_coupling;
  logic signed [ROLE_BITS-1:0] live_activity, live_error;
  logic recall_valid_o;
  logic signed [ROLE_BITS-1:0] policy_activity, value_activity;
  integer role, i;

  always #5 clk = !clk;

  local_pc_five_role_skeleton dut (
    .clk(clk), .rst_n(rst_n), .load_i(load), .load_role_i(load_role), .load_neuron_i(load_neuron), .load_weight_i(load_weight), .load_eligibility_i(load_eligibility),
    .live_write_i(live_write), .live_activity_i(live_activity), .live_error_i(live_error), .recall_valid_i(recall_valid_i), .recall_slot_i(recall_slot), .update_i(update),
    .decay_i(decay), .learning_rate_i(learning_rate), .precision_i(precision), .target_rate_i(target_rate), .transition_coupling_i(transition_coupling),
    .recall_valid_o(recall_valid_o), .policy_activity_o(policy_activity), .value_activity_o(value_activity)
  );

  task load_role_neuron(input integer r, input logic n, input logic signed [15:0] w);
    begin
      @(negedge clk); load = 1'b1; load_role = r[2:0]; load_neuron = n; load_weight = w; load_eligibility = '0;
      @(posedge clk); @(negedge clk); load = 1'b0;
    end
  endtask

  initial begin
    clk = 0; rst_n = 0; load = 0; live_write = 0; recall_valid_i = 0; update = 0; recall_slot = 0;
    load_role = 0; load_neuron = 0; load_weight = 0; load_eligibility = 0; decay = 16'sd230; learning_rate = 16'sd26; precision = 16'sd256; target_rate = 16'sd13; transition_coupling = 16'sd8;
    live_activity = 0; live_error = 0;
    repeat (3) @(posedge clk); rst_n = 1;
    for (role = 0; role < 5; role = role + 1) begin
      load_role_neuron(role, 1'b0, 16'sd256);
      load_role_neuron(role, 1'b1, 16'sd384);
    end
    for (i = 0; i < 64; i = i + 1) begin
      @(negedge clk); live_write = 1'b1; live_activity = {16'sd300 + i[15:0], 16'sd200 + i[15:0]}; live_error = {-16'sd20, 16'sd40};
      @(posedge clk);
    end
    @(negedge clk); live_write = 0; recall_valid_i = 1'b1; recall_slot = 6'd2;
    @(posedge clk); @(negedge clk); recall_valid_i = 0;
    if (!recall_valid_o) $fatal(1, "five-role skeleton did not produce role recalls");
    if (policy_activity === '0 || value_activity === '0) $fatal(1, "five-role skeleton outputs are zero");
    $display("local PC five role skeleton RTL PASS: policy=%0d value=%0d", $signed(policy_activity[15:0]), $signed(value_activity[15:0]));
    $finish;
  end
endmodule

/* verilator lint_on UNUSEDPARAM */
/* verilator lint_on UNUSEDSIGNAL */
`default_nettype wire
