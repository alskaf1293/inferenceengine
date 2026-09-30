`default_nettype none

module walker_neuron_owned_mac(
  input logic clk,rst_n,start_i,
  input logic signed[71:0]left_i,input logic signed[31:0]right_i,
  output logic done_o,output logic signed[103:0]product_o
);
  always_ff@(posedge clk)begin
    done_o<=0;
    if(!rst_n)product_o<=0;
    else if(start_i)begin product_o<=$signed(left_i)*$signed(right_i);done_o<=1;end
  end
endmodule

// One complete 256-input Walker G neuron.  All persistent neural state lives
// in adjacent hard SRAM; only the accumulator and controller use registers.
module walker_sram_g_neuron_q20 #(
  parameter integer FANIN = 256,
  parameter integer FRAC_BITS = 20,
  parameter bit RELU = 1'b1,
  parameter bit STORE_TARGET = 1'b1,
  parameter bit STORE_ELIGIBILITY = 1'b1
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
  typedef enum logic [4:0] {
    IDLE, F_ISSUE, F_WAIT, F_MAC_START, F_MAC_WAIT, F_ACCUMULATE,
    U_ISSUE, U_WAIT, U_GRAD_START, U_GRAD_WAIT,
    U_DECAY_START, U_DECAY_WAIT, U_MOD_START, U_MOD_WAIT,
    U_WEIGHT_START, U_WEIGHT_WAIT, U_TARGET_START, U_TARGET_WAIT,
    U_WRITE, U_WRITE_WAIT, FINISH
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

  logic mac_start,mac_done;
  logic signed[71:0]mac_left;
  logic signed[31:0]mac_right;
  logic signed[103:0]mac_product;
  logic signed[127:0]mac_rounded;
  logic signed[39:0]gradient_q,trace_q;
  logic signed[31:0]modulated_q;
  logic signed[63:0]weight_q,target_q;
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
  assign memory_target=STORE_TARGET?{target_hi_dout,target_lo_dout}:64'sd0;
  assign memory_eligibility=STORE_ELIGIBILITY?{eligibility_hi_dout[7:0],eligibility_lo_dout}:40'sd0;
  assign visible_weight=visible((STORE_TARGET&&target_forward_i)?memory_target:memory_weight);
  assign selected_input=(address_q==FANIN)?(32'sd1<<<FRAC_BITS):$signed(input_dout);
  assign product_wide=$signed({{24{mac_product[103]}},mac_product});
  assign accumulated_wide=$signed({{64{accumulator_q[63]}},accumulator_q})+product_wide;
  assign rounded_wide=rshift_even(accumulated_wide,FRAC_BITS);
  assign gradient_wide=rshift_even(product_wide,FRAC_BITS);
  assign gradient=sat40(gradient_wide);

  always_comb begin
    mac_start=0;mac_left=0;mac_right=0;
    case(state_q)
      F_MAC_START:begin mac_start=1;mac_left={{{40{visible_weight[31]}},visible_weight}};mac_right=selected_input;end
      U_GRAD_START:begin mac_start=1;mac_left={{{32{output_error_i[39]}},output_error_i}};mac_right=selected_input;end
      U_DECAY_START:begin mac_start=1;mac_left={{{32{trace_q[39]}},trace_q}};mac_right=decay_q20_i;end
      U_MOD_START:begin mac_start=1;mac_left={{{32{trace_q[39]}},trace_q}};mac_right=modulation_q20_i;end
      U_WEIGHT_START:begin mac_start=1;mac_left={{{40{modulated_q[31]}},modulated_q}};mac_right=learning_rate_q30_i;end
      U_TARGET_START:begin mac_start=1;mac_left=$signed({{8{weight_q[63]}},weight_q})-$signed({{8{target_q[63]}},target_q});mac_right=target_rate_q30_i;end
      default:begin end
    endcase
    mac_rounded=rshift_even(product_wide,20);
  end
  walker_neuron_owned_mac neuron_mac(.clk,.rst_n,.start_i(mac_start),.left_i(mac_left),.right_i(mac_right),.done_o(mac_done),.product_o(mac_product));

  always_comb begin
    memory_read_address=(state_q==IDLE)?read_address_i:address_q;
    memory_write=load_i||(state_q==U_WRITE);
    memory_write_address=load_i?load_address_i:address_q;
    weight_lo_din=load_i?load_weight_i[31:0]:weight_q[31:0];
    weight_hi_din=load_i?load_weight_i[63:32]:weight_q[63:32];
    target_lo_din=load_i?load_target_i[31:0]:target_q[31:0];
    target_hi_din=load_i?load_target_i[63:32]:target_q[63:32];
    eligibility_lo_din=load_i?load_eligibility_i[31:0]:
      (eligibility_write_i?trace_q[31:0]:memory_eligibility[31:0]);
    eligibility_hi_din=load_i?{{24{load_eligibility_i[39]}},load_eligibility_i[39:32]}:
      (eligibility_write_i?{{24{trace_q[39]}},trace_q[39:32]}:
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
  generate if(STORE_TARGET)begin:GEN_TARGET_SRAM
    `STATE_SRAM(target_lo_sram,target_lo_dout,target_lo_din)
    `STATE_SRAM(target_hi_sram,target_hi_dout,target_hi_din)
  end else begin:GEN_NO_TARGET_SRAM
    assign target_lo_dout=0;assign target_hi_dout=0;
  end endgenerate
  generate if(STORE_ELIGIBILITY)begin:GEN_ELIGIBILITY_SRAM
    `STATE_SRAM(eligibility_lo_sram,eligibility_lo_dout,eligibility_lo_din)
    `STATE_SRAM(eligibility_hi_sram,eligibility_hi_dout,eligibility_hi_din)
  end else begin:GEN_NO_ELIGIBILITY_SRAM
    assign eligibility_lo_dout=0;assign eligibility_hi_dout=0;
  end endgenerate
`undef STATE_SRAM

  always_ff @(posedge clk) begin
    done_o<=1'b0;
    if(!rst_n) begin
      state_q<=IDLE;address_q<=0;accumulator_q<=0;value_o<=0;update_q<=0;
      gradient_q<=0;trace_q<=0;modulated_q<=0;weight_q<=0;target_q<=0;
    end else case(state_q)
      IDLE: if(start_i) begin
        address_q<=0; accumulator_q<=0; update_q<=update_i; state_q<=F_ISSUE;
      end
      F_ISSUE: state_q<=F_WAIT;
      F_WAIT: state_q<=F_MAC_START;
      F_MAC_START:state_q<=F_MAC_WAIT;
      F_MAC_WAIT:if(mac_done)state_q<=F_ACCUMULATE;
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
      U_WAIT:begin
        trace_q<=eligibility_zero_i?40'sd0:memory_eligibility;
        weight_q<=memory_weight;target_q<=memory_target;state_q<=U_GRAD_START;
      end
      U_GRAD_START:state_q<=U_GRAD_WAIT;
      U_GRAD_WAIT:if(mac_done)begin gradient_q<=gradient;state_q<=U_DECAY_START;end
      U_DECAY_START:state_q<=U_DECAY_WAIT;
      U_DECAY_WAIT:if(mac_done)begin trace_q<=sat40(rshift_even(product_wide,16)+$signed({{88{gradient_q[39]}},gradient_q}));state_q<=U_MOD_START;end
      U_MOD_START:state_q<=U_MOD_WAIT;
      U_MOD_WAIT:if(mac_done)begin
        if(modulation_q20_i==0)modulated_q<=0;
        else if((trace_q<0?-$signed(trace_q):$signed(trace_q))>$signed(clip_threshold_i))modulated_q<=(trace_q[39]^modulation_q20_i[31])?-$signed(clip_q20_i):$signed(clip_q20_i);
        else if(mac_rounded>$signed(clip_q20_i))modulated_q<=$signed(clip_q20_i);
        else if(mac_rounded<-$signed(clip_q20_i))modulated_q<=-$signed(clip_q20_i);
        else modulated_q<=mac_rounded[31:0];
        state_q<=U_WEIGHT_START;
      end
      U_WEIGHT_START:state_q<=U_WEIGHT_WAIT;
      U_WEIGHT_WAIT:if(mac_done)begin weight_q<=weight_q-rshift_even(product_wide,14);state_q<=U_TARGET_START;end
      U_TARGET_START:state_q<=U_TARGET_WAIT;
      U_TARGET_WAIT:if(mac_done)begin target_q<=target_q+rshift_even(product_wide,30);state_q<=U_WRITE;end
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

// Compile-time specializations used as independently hardened physical macros.
// Every wrapper owns one complete core; no arithmetic is shared between neurons.
`define WALKER_SRAM_NEURON_WRAPPER(NAME, FANIN_VALUE, FRAC_VALUE, RELU_VALUE, TARGET_VALUE, ELIGIBILITY_VALUE) \
module NAME( \
  input logic clk,rst_n,load_i,input logic[8:0]load_address_i, \
  input logic signed[31:0]load_input_i, \
  input logic signed[63:0]load_weight_i,load_target_i, \
  input logic signed[39:0]load_eligibility_i, \
  input logic start_i,update_i,target_forward_i,eligibility_zero_i,eligibility_write_i, \
  input logic signed[39:0]output_error_i, \
  input logic signed[31:0]decay_q20_i,modulation_q20_i,clip_q20_i, \
  input logic signed[63:0]clip_threshold_i, \
  input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i, \
  input logic[8:0]read_address_i, \
  output logic signed[63:0]read_weight_o,read_target_o, \
  output logic signed[39:0]read_eligibility_o, \
  output logic signed[31:0]value_o,output logic done_o); \
  walker_sram_g_neuron_q20 #(.FANIN(FANIN_VALUE),.FRAC_BITS(FRAC_VALUE),.RELU(RELU_VALUE), \
    .STORE_TARGET(TARGET_VALUE),.STORE_ELIGIBILITY(ELIGIBILITY_VALUE)) core(.*); \
endmodule

`WALKER_SRAM_NEURON_WRAPPER(walker_transition_q20_f23_relu_weight,23,20,1'b1,1'b0,1'b0)
`WALKER_SRAM_NEURON_WRAPPER(walker_transition_q20_f256_relu_weight,256,20,1'b1,1'b0,1'b0)
`WALKER_SRAM_NEURON_WRAPPER(walker_transition_q20_f256_linear_weight,256,20,1'b0,1'b0,1'b0)
`WALKER_SRAM_NEURON_WRAPPER(walker_policy_q16_f17_relu_weight_eligibility,17,16,1'b1,1'b0,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_policy_q16_f256_relu_weight_eligibility,256,16,1'b1,1'b0,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_g_q20_f23_relu_weight_target_eligibility,23,20,1'b1,1'b1,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_g_q20_f256_linear_weight_target_eligibility,256,20,1'b0,1'b1,1'b1)

`undef WALKER_SRAM_NEURON_WRAPPER
`default_nettype wire
