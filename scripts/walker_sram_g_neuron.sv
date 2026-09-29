`default_nettype none

// One complete 256-input Walker G neuron.  All persistent neural state lives
// in adjacent hard SRAM; only the accumulator and controller use registers.
module walker_sram_g_neuron_q20 #(
  parameter bit RELU = 1'b1
)(
  input  logic clk, rst_n,
  input  logic load_i,
  input  logic [8:0] load_address_i,
  input  logic signed [31:0] load_input_i,
  input  logic signed [63:0] load_weight_i, load_target_i,
  input  logic signed [39:0] load_eligibility_i,
  input  logic start_i, update_i, target_forward_i,
  input  logic eligibility_zero_i, eligibility_write_i,
  input  logic signed [39:0] output_error_i,
  input  logic signed [31:0] decay_q20_i, modulation_q20_i, clip_q20_i,
  input  logic signed [63:0] clip_threshold_i,
  input  logic signed [31:0] learning_rate_q30_i, target_rate_q30_i,
  input  logic [8:0] read_address_i,
  output logic signed [63:0] read_weight_o, read_target_o,
  output logic signed [39:0] read_eligibility_o,
  output logic signed [31:0] value_o,
  output logic done_o
);
  localparam integer FANIN = 256;
  typedef enum logic [3:0] {
    IDLE, F_ISSUE, F_WAIT, F_ACCUMULATE,
    U_ISSUE, U_WAIT, U_LANE_START, U_LANE_WAIT, U_WRITE, U_WRITE_WAIT,
    FINISH
  } state_t;
  state_t state_q;
  logic [8:0] address_q;
  logic signed [63:0] accumulator_q;
  logic update_q;

  logic [8:0] memory_read_address;
  logic memory_write;
  logic [8:0] memory_write_address;
  logic [31:0] input_dout, weight_lo_dout, weight_hi_dout;
  logic [31:0] target_lo_dout, target_hi_dout;
  logic [31:0] eligibility_lo_dout, eligibility_hi_dout;
  logic [31:0] weight_lo_din, weight_hi_din, target_lo_din, target_hi_din;
  logic [31:0] eligibility_lo_din, eligibility_hi_din;
  logic signed [63:0] memory_weight, memory_target;
  logic signed [39:0] memory_eligibility;

  logic lane_start, lane_done;
  logic signed [63:0] lane_weight, lane_target;
  logic signed [39:0] lane_eligibility;
  logic signed [31:0] visible_weight, selected_input;
  logic signed [127:0] product_wide, accumulated_wide, rounded_wide;
  logic signed [127:0] gradient_wide;
  logic signed [39:0] gradient;

  function automatic signed [127:0] rshift_even(
    input signed [127:0] value, input integer shift
  );
    reg signed [127:0] magnitude, quotient, remainder, half;
    begin
      magnitude=value<0?-value:value; quotient=magnitude>>>shift;
      remainder=magnitude-(quotient<<<shift); half=128'sd1<<<(shift-1);
      if((remainder>half)||((remainder==half)&&quotient[0])) quotient=quotient+1;
      rshift_even=value<0?-quotient:quotient;
    end
  endfunction
  function automatic signed [31:0] visible(input signed [63:0] value);
    reg signed [127:0] shifted;
    begin
      shifted=rshift_even($signed({{64{value[63]}},value}),16);
      if(shifted>128'sd2147483647) visible=32'sh7fffffff;
      else if(shifted<-$signed(128'sd2147483648)) visible=32'sh80000000;
      else visible=shifted[31:0];
    end
  endfunction
  function automatic signed [39:0] sat40(input signed [127:0] value);
    begin
      if(value>128'sd549755813887) sat40=40'sh7fffffffff;
      else if(value<-$signed(128'sd549755813888)) sat40=40'sh8000000000;
      else sat40=value[39:0];
    end
  endfunction
  function automatic signed [31:0] sat32(input signed [127:0] value);
    begin
      if(value>128'sd2147483647) sat32=32'sh7fffffff;
      else if(value<-$signed(128'sd2147483648)) sat32=32'sh80000000;
      else sat32=value[31:0];
    end
  endfunction

  assign memory_weight={weight_hi_dout,weight_lo_dout};
  assign memory_target={target_hi_dout,target_lo_dout};
  assign memory_eligibility={eligibility_hi_dout[7:0],eligibility_lo_dout};
  assign visible_weight=visible(target_forward_i?memory_target:memory_weight);
  assign selected_input=(address_q==FANIN)?32'sd1048576:$signed(input_dout);
  assign product_wide=$signed({{96{visible_weight[31]}},visible_weight})*
                      $signed({{96{selected_input[31]}},selected_input});
  assign accumulated_wide=$signed({{64{accumulator_q[63]}},accumulator_q})+product_wide;
  assign rounded_wide=rshift_even(accumulated_wide,20);
  assign gradient_wide=rshift_even(
    $signed({{88{output_error_i[39]}},output_error_i})*
    $signed({{96{selected_input[31]}},selected_input}),20);
  assign gradient=sat40(gradient_wide);
  assign lane_start=(state_q==U_LANE_START);

  walker_neuron_update_lane_q20 update_lane(
    .clk,.rst_n,.start_i(lane_start),.weight_acc_i(memory_weight),
    .target_acc_i(memory_target),
    .eligibility_i(eligibility_zero_i?40'sd0:memory_eligibility),
    .gradient_i(gradient),.decay_q20_i,.modulation_q20_i,.clip_q20_i,
    .clip_threshold_i,.learning_rate_q30_i,.target_rate_q30_i,
    .done_o(lane_done),.weight_acc_o(lane_weight),.target_acc_o(lane_target),
    .eligibility_o(lane_eligibility)
  );

  always_comb begin
    memory_read_address=(state_q==IDLE)?read_address_i:address_q;
    memory_write=load_i||(state_q==U_WRITE);
    memory_write_address=load_i?load_address_i:address_q;
    weight_lo_din=load_i?load_weight_i[31:0]:lane_weight[31:0];
    weight_hi_din=load_i?load_weight_i[63:32]:lane_weight[63:32];
    target_lo_din=load_i?load_target_i[31:0]:lane_target[31:0];
    target_hi_din=load_i?load_target_i[63:32]:lane_target[63:32];
    eligibility_lo_din=load_i?load_eligibility_i[31:0]:
      (eligibility_write_i?lane_eligibility[31:0]:memory_eligibility[31:0]);
    eligibility_hi_din=load_i?{{24{load_eligibility_i[39]}},load_eligibility_i[39:32]}:
      (eligibility_write_i?{{24{lane_eligibility[39]}},lane_eligibility[39:32]}:
       {{24{memory_eligibility[39]}},memory_eligibility[39:32]});
    read_weight_o=memory_weight; read_target_o=memory_target;
    read_eligibility_o=memory_eligibility;
  end

  // Port 0 writes, port 1 supplies the synchronous local read stream.
  sky130_sram_2kbyte_1rw1r_32x512_8 #(.VERBOSE(0)) input_sram(
    .clk0(clk),.csb0(!load_i),.web0(1'b0),.wmask0(4'hf),
    .addr0(load_address_i),.din0(load_input_i),.dout0(),
    .clk1(clk),.csb1(memory_write),.addr1(memory_read_address),.dout1(input_dout));
`define STATE_SRAM(INSTANCE,DOUT,DIN) \
  sky130_sram_2kbyte_1rw1r_32x512_8 #(.VERBOSE(0)) INSTANCE( \
    .clk0(clk),.csb0(!memory_write),.web0(1'b0),.wmask0(4'hf), \
    .addr0(memory_write_address),.din0(DIN),.dout0(), \
    .clk1(clk),.csb1(memory_write),.addr1(memory_read_address),.dout1(DOUT));
  `STATE_SRAM(weight_lo_sram,weight_lo_dout,weight_lo_din)
  `STATE_SRAM(weight_hi_sram,weight_hi_dout,weight_hi_din)
  `STATE_SRAM(target_lo_sram,target_lo_dout,target_lo_din)
  `STATE_SRAM(target_hi_sram,target_hi_dout,target_hi_din)
  `STATE_SRAM(eligibility_lo_sram,eligibility_lo_dout,eligibility_lo_din)
  `STATE_SRAM(eligibility_hi_sram,eligibility_hi_dout,eligibility_hi_din)
`undef STATE_SRAM

  always_ff @(posedge clk) begin
    done_o<=1'b0;
    if(!rst_n) begin
      state_q<=IDLE; address_q<=0; accumulator_q<=0; value_o<=0; update_q<=0;
    end else case(state_q)
      IDLE: if(start_i) begin
        address_q<=0; accumulator_q<=0; update_q<=update_i; state_q<=F_ISSUE;
      end
      F_ISSUE: state_q<=F_WAIT;
      F_WAIT: state_q<=F_ACCUMULATE;
      F_ACCUMULATE: begin
        if(address_q==FANIN) begin
          value_o<=RELU&&rounded_wide<0?32'sd0:sat32(rounded_wide);
          address_q<=0; state_q<=update_q?U_ISSUE:FINISH;
        end else begin
          accumulator_q<=accumulated_wide[63:0]; address_q<=address_q+1'b1;
          state_q<=F_ISSUE;
        end
      end
      U_ISSUE: state_q<=U_WAIT;
      U_WAIT: state_q<=U_LANE_START;
      U_LANE_START: state_q<=U_LANE_WAIT;
      U_LANE_WAIT: if(lane_done) state_q<=U_WRITE;
      U_WRITE: state_q<=U_WRITE_WAIT;
      U_WRITE_WAIT: begin
        if(address_q==FANIN) state_q<=FINISH;
        else begin address_q<=address_q+1'b1; state_q<=U_ISSUE; end
      end
      FINISH: begin done_o<=1'b1; state_q<=IDLE; end
      default: state_q<=IDLE;
    endcase
  end
endmodule
`default_nettype wire
