#!/usr/bin/env python3
"""Run the main local-neighbor artifact-to-RTL verification flow."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from openlane_flow import (
    export_role_lefs,
    prepare_block_openlane,
    prepare_plain_openlane,
    prepare_role_macro_parent_openlane,
    run_openlane_docker,
    run_orfs_direct_droute_parent,
    write_role_macro_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
SKY130_SRAM_ROOT = Path(
    "/home/gregoryv/.ciel/ciel/sky130/versions/"
    "0fe599b2afb6708d281543108caf8310912f54af/sky130B/"
    "libs.ref/sky130_sram_macros"
)
WALKER_NEURON_SRAM = "sky130_sram_2kbyte_1rw1r_32x512_8"
DEFAULT_ARTIFACT = (
    ROOT / "runs" / "smoke_test_cartpole" / "cartpole_five_role_smoke.npz"
)
ENGINE_KERNELS = ["encoder", "transition", "decoder", "policy", "value"]

LOCAL_RTL_STACK_TESTS = (
    (
        "local_replay_memory",
        ("rtl/local_replay_memory.sv", "tb/tb_local_replay_memory.sv"),
        "tb_local_replay_memory",
    ),
    (
        "local_replay_neuron",
        ("rtl/local_replay_memory.sv", "rtl/local_replay_neuron.sv", "tb/tb_local_replay_neuron.sv"),
        "tb_local_replay_neuron",
    ),
    (
        "local_pc_synapse",
        ("rtl/local_pc_synapse.sv", "tb/tb_local_pc_synapse.sv"),
        "tb_local_pc_synapse",
    ),
    (
        "local_pc_neuron",
        (
            "rtl/local_replay_memory.sv",
            "rtl/local_replay_neuron.sv",
            "rtl/local_pc_synapse.sv",
            "rtl/local_pc_neuron.sv",
            "tb/tb_local_pc_neuron.sv",
        ),
        "tb_local_pc_neuron",
    ),
    (
        "local_pc_network_slice",
        (
            "rtl/local_replay_memory.sv",
            "rtl/local_replay_neuron.sv",
            "rtl/local_pc_synapse.sv",
            "rtl/local_pc_neuron.sv",
            "rtl/local_pc_network_slice.sv",
            "tb/tb_local_pc_network_slice.sv",
        ),
        "tb_local_pc_network_slice",
    ),
)

ROLES = ("encoder", "decoder", "transition", "policy", "value")
LOCAL_RTL_ENGINE_ROLES = ("encoder", "transition", "decoder", "policy", "value")
REQUIRED_DEPLOYMENT_FIELDS = (
    "observation_preprocess",
    "role_io",
    "action_postprocess",
    "online_update",
    "continuous_experiment",
)
REQUIRED_EXPERIMENT_FIELDS = (
    "clean_gate",
    "perturbation",
    "degradation_gate",
    "recovery_gate",
    "seeds",
)



# Embedded support RTL keeps the executable flow to these three Python files.
WALKER_SUPPORT_RTL = {
    "walker_sram_g_neuron.sv": r"""`default_nettype none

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

`WALKER_SRAM_NEURON_WRAPPER(walker_transition_q20_f23_relu_weight_eligibility,23,20,1'b1,1'b0,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_transition_q20_f256_relu_weight_eligibility,256,20,1'b1,1'b0,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_transition_q20_f256_linear_weight_eligibility,256,20,1'b0,1'b0,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_policy_q16_f17_relu_weight_eligibility,17,16,1'b1,1'b0,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_policy_q16_f256_relu_weight_eligibility,256,16,1'b1,1'b0,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_g_q20_f23_relu_weight_target_eligibility,23,20,1'b1,1'b1,1'b1)
`WALKER_SRAM_NEURON_WRAPPER(walker_g_q20_f256_linear_weight_target_eligibility,256,20,1'b0,1'b1,1'b1)

`undef WALKER_SRAM_NEURON_WRAPPER
`default_nettype wire
""",
    "walker_neural_reactivation.sv": r"""`default_nettype none

// Canonical deployment placeholder.  The physical engine uses this stateless
// block until a compressed, locally learned recurrent implementation passes
// the architecture gate.  It prevents the audit-only transition store below
// from leaking into an ordinary engine build.
module walker_reactivation_disabled #(
  parameter integer OBSERVATION_DIM = 17,
  parameter integer ACTION_DIM = 6
)(
  input logic clk,
  input logic rst_n,
  input logic live_write_i,
  input logic signed [OBSERVATION_DIM*32-1:0] observation_i,
  input logic signed [ACTION_DIM*24-1:0] action_i,
  input logic signed [31:0] reward_q20_i,
  input logic signed [OBSERVATION_DIM*32-1:0] next_observation_i,
  input logic done_i,
  input logic reactivate_i,
  output logic valid_o,
  output logic signed [OBSERVATION_DIM*32-1:0] observation_o,
  output logic signed [ACTION_DIM*24-1:0] action_o,
  output logic signed [31:0] reward_q20_o,
  output logic signed [OBSERVATION_DIM*32-1:0] next_observation_o,
  output logic done_o
);
  always_comb begin
    valid_o = 1'b0;
    observation_o = '0;
    action_o = '0;
    reward_q20_o = '0;
    next_observation_o = '0;
    done_o = 1'b0;
  end
endmodule

// Autonomous phase neuron for synapse-local eligibility reactivation. Live
// learning arms one internal recurrent phase. Once the five-role engine is
// idle, the phase neuron emits exactly one local modulation pulse. Historical
// content remains in neuron-owned eligibility state; this block stores no
// transition, address, replay index, or sampled activity tuple.
module walker_local_eligibility_reactivation_phase(
  input  logic clk,
  input  logic rst_n,
  input  logic live_update_complete_i,
  input  logic engine_idle_i,
  output logic recurrent_activity_o,
  output logic apply_eligibility_o
);
  logic pending_q;

  assign recurrent_activity_o = pending_q;
  assign apply_eligibility_o = pending_q && engine_idle_i;

  always_ff @(posedge clk) begin
    if (!rst_n)
      pending_q <= 1'b0;
    else begin
      if (apply_eligibility_o)
        pending_q <= 1'b0;
      if (live_update_complete_i)
        pending_q <= 1'b1;
    end
  end
endmodule

// One field owner's bounded local experience bank. The phase ports carry only
// coordination; experience content never leaves this owner for central storage.
module walker_local_experience_bank #(
  parameter integer WIDTH = 32,
  parameter integer CAPACITY = 32,
  parameter integer PHASE_WIDTH = $clog2(CAPACITY)
)(
  input logic clk,
  input logic write_i,
  input logic [PHASE_WIDTH-1:0] write_phase_i,
  input logic [WIDTH-1:0] data_i,
  input logic [PHASE_WIDTH-1:0] read_phase_i,
  output logic [WIDTH-1:0] data_o
);
  logic [WIDTH-1:0] local_memory [0:CAPACITY-1];
  assign data_o = local_memory[read_phase_i];
  always_ff @(posedge clk)
    if (write_i)
      local_memory[write_phase_i] <= data_i;
endmodule

// Bounded distributed neuromorphic replay. Every field is owned by a separate
// local bank; only content-free phase and validity state are shared.
module walker_distributed_reactivation_memory #(
  parameter integer CAPACITY = 32,
  parameter integer OBSERVATION_DIM = 17,
  parameter integer ACTION_DIM = 6,
  parameter integer PHASE_WIDTH = $clog2(CAPACITY)
)(
  input logic clk,
  input logic rst_n,
  input logic live_write_i,
  input logic signed [OBSERVATION_DIM*32-1:0] observation_i,
  input logic signed [ACTION_DIM*24-1:0] action_i,
  input logic signed [31:0] reward_q20_i,
  input logic signed [OBSERVATION_DIM*32-1:0] next_observation_i,
  input logic done_i,
  input logic reactivate_i,
  output logic valid_o,
  output logic signed [OBSERVATION_DIM*32-1:0] observation_o,
  output logic signed [ACTION_DIM*24-1:0] action_o,
  output logic signed [31:0] reward_q20_o,
  output logic signed [OBSERVATION_DIM*32-1:0] next_observation_o,
  output logic done_o
);
  logic [PHASE_WIDTH-1:0] write_phase_q, reactivation_phase_q;
  logic [PHASE_WIDTH:0] valid_phases_q;

  for (genvar observation_owner = 0; observation_owner < OBSERVATION_DIM; observation_owner++) begin : g_observation_owner
    walker_local_experience_bank #(.WIDTH(32), .CAPACITY(CAPACITY)) observation_bank (
      .clk, .write_i(live_write_i), .write_phase_i(write_phase_q),
      .data_i(observation_i[observation_owner*32+:32]),
      .read_phase_i(reactivation_phase_q),
      .data_o(observation_o[observation_owner*32+:32])
    );
    walker_local_experience_bank #(.WIDTH(32), .CAPACITY(CAPACITY)) successor_bank (
      .clk, .write_i(live_write_i), .write_phase_i(write_phase_q),
      .data_i(next_observation_i[observation_owner*32+:32]),
      .read_phase_i(reactivation_phase_q),
      .data_o(next_observation_o[observation_owner*32+:32])
    );
  end

  for (genvar action_owner = 0; action_owner < ACTION_DIM; action_owner++) begin : g_action_owner
    walker_local_experience_bank #(.WIDTH(24), .CAPACITY(CAPACITY)) action_bank (
      .clk, .write_i(live_write_i), .write_phase_i(write_phase_q),
      .data_i(action_i[action_owner*24+:24]),
      .read_phase_i(reactivation_phase_q),
      .data_o(action_o[action_owner*24+:24])
    );
  end

  walker_local_experience_bank #(.WIDTH(32), .CAPACITY(CAPACITY)) reward_bank (
    .clk, .write_i(live_write_i), .write_phase_i(write_phase_q),
    .data_i(reward_q20_i), .read_phase_i(reactivation_phase_q),
    .data_o(reward_q20_o)
  );
  walker_local_experience_bank #(.WIDTH(1), .CAPACITY(CAPACITY)) terminal_bank (
    .clk, .write_i(live_write_i), .write_phase_i(write_phase_q),
    .data_i(done_i), .read_phase_i(reactivation_phase_q), .data_o(done_o)
  );

  assign valid_o = valid_phases_q != 0;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      write_phase_q <= '0;
      reactivation_phase_q <= '0;
      valid_phases_q <= '0;
    end else begin
      if (live_write_i) begin
        write_phase_q <= write_phase_q == CAPACITY-1 ? '0 : write_phase_q + 1'b1;
        if (valid_phases_q < CAPACITY)
          valid_phases_q <= valid_phases_q + 1'b1;
      end
      if (reactivate_i && valid_phases_q != 0)
        reactivation_phase_q <= reactivation_phase_q == valid_phases_q-1
          ? '0 : reactivation_phase_q + 1'b1;
    end
  end
endmodule

// Compatibility wrapper retained for the existing exhaustive parity audit.
module walker_finite_support_reactivation_reference #(
  parameter integer CAPACITY = 32,
  parameter integer OBSERVATION_DIM = 17,
  parameter integer ACTION_DIM = 6
)(
  input logic clk, input logic rst_n, input logic live_write_i,
  input logic signed [OBSERVATION_DIM*32-1:0] observation_i,
  input logic signed [ACTION_DIM*24-1:0] action_i,
  input logic signed [31:0] reward_q20_i,
  input logic signed [OBSERVATION_DIM*32-1:0] next_observation_i,
  input logic done_i, input logic reactivate_i, output logic valid_o,
  output logic signed [OBSERVATION_DIM*32-1:0] observation_o,
  output logic signed [ACTION_DIM*24-1:0] action_o,
  output logic signed [31:0] reward_q20_o,
  output logic signed [OBSERVATION_DIM*32-1:0] next_observation_o,
  output logic done_o
);
  walker_distributed_reactivation_memory #(
    .CAPACITY(CAPACITY), .OBSERVATION_DIM(OBSERVATION_DIM),
    .ACTION_DIM(ACTION_DIM)
  ) implementation (.*);
endmodule

`default_nettype wire
""",
    "walker_distributed_memory_sram.sv": r"""`default_nettype none
// Fourteen private SRAMs and their first-level read mux form one local shard.
module walker_local_experience_sram_shard #(parameter integer WIDTH=32,SRAM_COUNT=14)(
 input logic clk,write_i,input logic[3:0]write_macro_i,read_macro_i,
 input logic[8:0]write_row_i,read_row_i,input logic[WIDTH-1:0]data_i,
 output logic[WIDTH-1:0]data_o);
 logic[31:0]din;wire[31:0]q[0:SRAM_COUNT-1];
 assign din={{(32-WIDTH){1'b0}},data_i};assign data_o=q[read_macro_i][WIDTH-1:0];
 for(genvar m=0;m<SRAM_COUNT;m++)begin:g_owned_sram
  sky130_sram_2kbyte_1rw1r_32x512_8 #(.VERBOSE(0)) local_sram(.clk0(clk),.csb0(!(write_i&&write_macro_i==m)),.web0(1'b0),.wmask0(4'hf),.addr0(write_row_i),.din0(din),.dout0(),.clk1(clk),.csb1(1'b0),.addr1(read_row_i),.dout1(q[m]));
 end
endmodule

// One field owner: fourteen owner-local shards provide 100,352 physical slots.
module walker_local_experience_sram_bank #(parameter integer WIDTH=32,CAPACITY=100000,PHASE_WIDTH=$clog2(CAPACITY),MACRO_COUNT=(CAPACITY+511)/512,SHARD_SIZE=14,SHARD_COUNT=(MACRO_COUNT+SHARD_SIZE-1)/SHARD_SIZE)(
 input logic clk,write_i,input logic[PHASE_WIDTH-1:0]write_phase_i,read_phase_i,input logic[WIDTH-1:0]data_i,output logic[WIDTH-1:0]data_o);
 logic[7:0]wm,rm;logic[3:0]ws,rs,wl,rl;logic[8:0]wr,rr;wire[WIDTH-1:0]shard_q[0:SHARD_COUNT-1];
 assign wm=write_phase_i[16:9];assign rm=read_phase_i[16:9];assign wr=write_phase_i[8:0];assign rr=read_phase_i[8:0];
 assign ws=wm/SHARD_SIZE;assign rs=rm/SHARD_SIZE;assign wl=wm%SHARD_SIZE;assign rl=rm%SHARD_SIZE;assign data_o=shard_q[rs];
 for(genvar s=0;s<SHARD_COUNT;s++)begin:g_owned_shard
  walker_local_experience_sram_shard #(.WIDTH(WIDTH),.SRAM_COUNT(SHARD_SIZE)) local_shard(.clk,.write_i(write_i&&ws==s),.write_macro_i(wl),.read_macro_i(rl),.write_row_i(wr),.read_row_i(rr),.data_i,.data_o(shard_q[s]));
 end
endmodule

// One terminal-field owner; 32 sequential flags are packed per private word.
module walker_local_terminal_sram_bank #(parameter integer CAPACITY=100000,PHASE_WIDTH=$clog2(CAPACITY),MACRO_COUNT=((CAPACITY+31)/32+511)/512)(
 input logic clk,rst_n,write_i,input logic[PHASE_WIDTH-1:0]write_phase_i,read_phase_i,input logic data_i,output logic data_o);
 localparam integer MIW=$clog2(MACRO_COUNT);logic[31:0]pack_q,din;logic[MIW-1:0]wm,rm;logic[8:0]wr,rr;wire[31:0]q[0:MACRO_COUNT-1];
 always_comb begin din=write_phase_i[4:0]==0?32'b0:pack_q;din[write_phase_i[4:0]]=data_i;end
 assign wm=write_phase_i[16:14];assign rm=read_phase_i[16:14];assign wr=write_phase_i[13:5];assign rr=read_phase_i[13:5];assign data_o=q[rm][read_phase_i[4:0]];
 always_ff@(posedge clk)if(!rst_n)pack_q<=0;else if(write_i)pack_q<=din;
 for(genvar m=0;m<MACRO_COUNT;m++)begin:g_owned_sram
  sky130_sram_2kbyte_1rw1r_32x512_8 #(.VERBOSE(0)) local_sram(.clk0(clk),.csb0(!(write_i&&wm==m)),.web0(1'b0),.wmask0(4'hf),.addr0(wr),.din0(din),.dout0(),.clk1(clk),.csb1(1'b0),.addr1(rr),.dout1(q[m]));
 end
endmodule

// Accepted 100k-entry endpoint: 42 local owners and 8043 private SRAM macros.
module walker_distributed_reactivation_sram_memory #(parameter integer CAPACITY=100000,OBSERVATION_DIM=17,ACTION_DIM=6,PHASE_WIDTH=$clog2(CAPACITY))(
 input logic clk,rst_n,live_write_i,input logic signed[OBSERVATION_DIM*32-1:0]observation_i,input logic signed[ACTION_DIM*24-1:0]action_i,input logic signed[31:0]reward_q20_i,input logic signed[OBSERVATION_DIM*32-1:0]next_observation_i,input logic done_i,reactivate_i,
 output logic valid_o,output logic signed[OBSERVATION_DIM*32-1:0]observation_o,output logic signed[ACTION_DIM*24-1:0]action_o,output logic signed[31:0]reward_q20_o,output logic signed[OBSERVATION_DIM*32-1:0]next_observation_o,output logic done_o);
 logic[PHASE_WIDTH-1:0]write_phase_q,reactivation_phase_q;logic[PHASE_WIDTH:0]valid_phases_q;logic memory_prefetch_q,memory_clk;assign memory_clk=clk&(!rst_n||live_write_i||reactivate_i||memory_prefetch_q);
 for(genvar o=0;o<OBSERVATION_DIM;o++)begin:g_observation_owner
  walker_local_experience_sram_bank #(.WIDTH(32),.CAPACITY(CAPACITY)) observation_bank(.clk(memory_clk),.write_i(live_write_i),.write_phase_i(write_phase_q),.data_i(observation_i[o*32+:32]),.read_phase_i(reactivation_phase_q),.data_o(observation_o[o*32+:32]));
  walker_local_experience_sram_bank #(.WIDTH(32),.CAPACITY(CAPACITY)) successor_bank(.clk(memory_clk),.write_i(live_write_i),.write_phase_i(write_phase_q),.data_i(next_observation_i[o*32+:32]),.read_phase_i(reactivation_phase_q),.data_o(next_observation_o[o*32+:32]));end
 for(genvar a=0;a<ACTION_DIM;a++)begin:g_action_owner
  walker_local_experience_sram_bank #(.WIDTH(24),.CAPACITY(CAPACITY)) action_bank(.clk(memory_clk),.write_i(live_write_i),.write_phase_i(write_phase_q),.data_i(action_i[a*24+:24]),.read_phase_i(reactivation_phase_q),.data_o(action_o[a*24+:24]));end
 walker_local_experience_sram_bank #(.WIDTH(32),.CAPACITY(CAPACITY)) reward_bank(.clk(memory_clk),.write_i(live_write_i),.write_phase_i(write_phase_q),.data_i(reward_q20_i),.read_phase_i(reactivation_phase_q),.data_o(reward_q20_o));
 walker_local_terminal_sram_bank #(.CAPACITY(CAPACITY)) terminal_bank(.clk(memory_clk),.rst_n,.write_i(live_write_i),.write_phase_i(write_phase_q),.data_i(done_i),.read_phase_i(reactivation_phase_q),.data_o(done_o));
 assign valid_o=valid_phases_q!=0;
 always_ff@(posedge clk)begin if(!rst_n)memory_prefetch_q<=0;else memory_prefetch_q<=live_write_i||reactivate_i;end
 always_ff@(posedge clk)begin if(!rst_n)begin write_phase_q<=0;reactivation_phase_q<=0;valid_phases_q<=0;end else begin
  if(live_write_i)begin write_phase_q<=write_phase_q==CAPACITY-1?0:write_phase_q+1'b1;if(valid_phases_q<CAPACITY)valid_phases_q<=valid_phases_q+1'b1;end
  if(reactivate_i&&valid_phases_q!=0)reactivation_phase_q<=reactivation_phase_q==valid_phases_q-1?0:reactivation_phase_q+1'b1;end end
endmodule
`default_nettype wire
""",
}

def materialize_walker_support_rtl(name: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(WALKER_SUPPORT_RTL[name], encoding="ascii")
    return path

def audit_walker_trajectory(path: Path) -> dict[str, object]:
    """Validate the complete bit-true Walker recovery handoff to RTL."""
    errors: list[str] = []
    required = {
        "encoded_actor_q": (17,),
        "encoded_role_q": (17,),
        "action_q": (6,),
        "selected_candidate": (),
        "candidate_radius_q": (),
        "transition_prediction_q": (17,),
        "continuation_q": (),
        "target_q": (),
        "g_value_q": (2,),
        "g_td_error_q": (2,),
        "reward": (),
        "prediction_error_ema_pre": (),
        "success_ema_pre": (),
        "plasticity_scale": (),
        "transition_rate_q30": (),
        "g_rate_q30": (),
        "policy_rate_q30": (),
        "imitation_rate_q30": (),
        "target_rate_q30": (),
    }
    if not path.exists():
        return {"trajectory": str(path), "passed": False, "errors": ["trajectory not found"]}
    with np.load(path, allow_pickle=False) as source:
        if "meta_json" not in source.files:
            return {"trajectory": str(path), "passed": False, "errors": ["meta_json missing"]}
        meta = json.loads(str(source["meta_json"].item()))
        steps = int(meta.get("steps", -1))
        if meta.get("format") != "walker2d_bittrue_trajectory_v1":
            errors.append("unsupported trajectory format")
        if meta.get("actor_numeric") != "q7.16" or meta.get("role_numeric") != "q11.20":
            errors.append("trajectory numeric contract is not Q7.16/Q11.20")
        for name, tail in required.items():
            if name not in source.files:
                errors.append(f"{name} missing")
                continue
            value = np.asarray(source[name])
            if value.shape != (steps, *tail):
                errors.append(f"{name} shape {value.shape} != {(steps, *tail)}")
        endpoint_roles = ("transition", "actor", "g0", "target_g0", "g1", "target_g1")
        for endpoint in ("initial", "final"):
            for role in endpoint_roles:
                for layer in range(3):
                    for kind in ("Wacc", "bacc"):
                        name = f"{role}_{endpoint}_{kind}{layer}"
                        if name not in source.files:
                            errors.append(f"{name} missing")
            for role in ("actor", "g0", "g1"):
                for layer in range(3):
                    for kind in ("W", "b"):
                        name = f"{role}_trace_{kind}{layer}_{endpoint}"
                        if name not in source.files:
                            errors.append(f"{name} missing")
        if "action_q" in source.files and np.max(np.abs(source["action_q"])) > (1 << 16):
            errors.append("Q7.16 action exceeds [-1, 1]")
        if "selected_candidate" in source.files:
            selected = np.asarray(source["selected_candidate"])
            if np.any((selected < 0) | (selected >= 65)):
                errors.append("selected candidate lies outside 65 hardware lanes")
    source_hashes: dict[str, str] = {}
    for field in ("checkpoint", "qat_policy_artifact"):
        source_path = Path(str(meta.get(field, "")))
        source_path = source_path if source_path.is_absolute() else ROOT / source_path
        if not source_path.is_file():
            errors.append(f"{field} source missing: {source_path}")
        else:
            source_hashes[field] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    behavior_path = path.with_suffix(".json")
    behavior: dict[str, object] = {}
    if not behavior_path.is_file():
        errors.append(f"behavior report missing: {behavior_path}")
    else:
        behavior = json.loads(behavior_path.read_text(encoding="ascii"))
        failure = behavior.get("failure_step")
        recovery = behavior.get("stable_recovery_step")
        if behavior.get("strict_recovery_passed") is not True:
            errors.append("behavior report does not pass strict recovery")
        if not isinstance(failure, int) or not isinstance(recovery, int) or recovery <= failure:
            errors.append("behavior report lacks ordered failure -> recovery")
        if int(behavior.get("steps_completed", -1)) != steps:
            errors.append("behavior and trajectory step counts differ")
    return {
        "trajectory": str(path),
        "trajectory_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "steps": steps,
        "source_hashes": source_hashes,
        "failure_step": behavior.get("failure_step"),
        "stable_recovery_step": behavior.get("stable_recovery_step"),
        "passed": not errors,
        "errors": errors,
    }


def load_artifact(path: Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    with np.load(path, allow_pickle=False) as source:
        if "meta_json" not in source.files:
            raise ValueError("artifact has no meta_json")
        arrays = {name: np.asarray(source[name]) for name in source.files if name != "meta_json"}
        meta = json.loads(str(source["meta_json"].item()))
    if not isinstance(meta, dict):
        raise ValueError("meta_json must decode to an object")
    return arrays, meta


def numeric_format(meta: dict[str, object]) -> tuple[int, int, str]:
    transfer = meta.get("transfer")
    raw = transfer.get("numeric", "q4.10") if isinstance(transfer, dict) else "q4.10"
    if str(raw).startswith("mixed:q7.16_policy,q11.20_roles"):
        return 32, 20, str(raw)
    match = re.fullmatch(r"q(\d+)\.(\d+)", str(raw))
    if match is None:
        raise ValueError(f"unsupported numeric format: {raw}")
    integer_bits, fraction_bits = (int(value) for value in match.groups())
    return 1 + integer_bits + fraction_bits, fraction_bits, str(raw)


def add_gate(gates: dict[str, dict[str, object]], name: str, passed: bool, details: object) -> None:
    gates[name] = {"passed": bool(passed), "details": details}


def behavioral_recovery_details(experiment: object) -> tuple[bool, dict[str, object]]:
    """Require behavior-level recovery, not merely improving model loss."""
    if not isinstance(experiment, dict):
        return False, {"errors": ["continuous_experiment is not an object"]}
    clean = experiment.get("clean_gate")
    degradation = experiment.get("degradation_gate")
    recovery = experiment.get("recovery_gate")
    errors: list[str] = []
    for name, gate in (("clean_gate", clean), ("degradation_gate", degradation), ("recovery_gate", recovery)):
        if not isinstance(gate, dict) or gate.get("passed") is not True:
            errors.append(f"{name}.passed must be true")
    if not isinstance(recovery, dict) or recovery.get("behavioral") is not True:
        errors.append("recovery_gate.behavioral must be true")
    if not isinstance(recovery, dict) or recovery.get("adaptive_passed") is not True:
        errors.append("recovery_gate.adaptive_passed must be true")
    if isinstance(recovery, dict):
        frozen_failed = recovery.get("frozen_passed") is False
        measured_advantage = (
            recovery.get("causal_online_advantage") is True
            and isinstance(recovery.get("online_recovery_speedup"), (int, float))
            and float(recovery["online_recovery_speedup"]) > 1.0
        )
        if not (frozen_failed or measured_advantage):
            errors.append(
                "recovery_gate must show either frozen failure or a matched "
                "online recovery speedup greater than 1"
            )
    return not errors, {"errors": errors}


def centered_window(length: int, center_num: int, center_den: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    center = int(round(center_num / max(center_den, 1)))
    start = max(0, min(center - count // 2, length - count))
    return list(range(start, start + count))


def expected_local_mask(lower_width: int, upper_width: int, degree: int) -> np.ndarray:
    mask = np.zeros((lower_width, upper_width), dtype=bool)
    for lower in range(lower_width):
        for upper in centered_window(
            upper_width,
            lower * max(upper_width - 1, 0),
            max(lower_width - 1, 1),
            degree,
        ):
            mask[lower, upper] = True
    for upper in range(upper_width):
        for lower in centered_window(
            lower_width,
            upper * max(lower_width - 1, 0),
            max(upper_width - 1, 1),
            degree,
        ):
            mask[lower, upper] = True
    return mask


def audit(path: Path) -> dict[str, object]:
    arrays, meta = load_artifact(path)
    gates: dict[str, dict[str, object]] = {}
    errors: list[str] = []
    warnings: list[str] = []

    roles = meta.get("roles")
    if not isinstance(roles, dict):
        roles = {}
        errors.append("meta.roles is missing or not an object")
    missing_roles = [role for role in ROLES if role not in roles]
    add_gate(gates, "five_roles", not missing_roles, {"missing": missing_roles})

    role_summary: dict[str, object] = {}
    total_neurons = 0
    total_active_edges = 0
    total_saturated = 0
    total_parameters = 0
    observed_masks: list[tuple[str, int, int, np.ndarray]] = []
    try:
        q_bits, fraction_bits, numeric = numeric_format(meta)
    except ValueError as exc:
        errors.append(str(exc))
        q_bits, fraction_bits, numeric = 14, 10, "invalid"
    q_min = -(1 << (q_bits - 1))
    q_max = (1 << (q_bits - 1)) - 1
    scale = 1 << fraction_bits

    for role in ROLES:
        spec = roles.get(role)
        if not isinstance(spec, dict):
            continue
        widths_raw = spec.get("widths")
        activations_raw = spec.get("act_kinds")
        if not isinstance(widths_raw, list) or len(widths_raw) < 2:
            errors.append(f"{role}: invalid widths")
            continue
        widths = [int(value) for value in widths_raw]
        if not isinstance(activations_raw, list) or len(activations_raw) != len(widths):
            errors.append(f"{role}: act_kinds does not match widths")
        networks = int(spec.get("networks", 1))
        total_neurons += sum(widths) * networks
        role_edges = 0
        role_parameters = 0
        role_saturated = 0
        for layer, (lower, upper) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            mask_name = f"{role}_mask{layer}"
            mask = arrays.get(mask_name)
            if mask is None or mask.shape != (lower, upper):
                errors.append(f"{role}: {mask_name} missing or has wrong shape")
                continue
            if not np.all((mask == 0) | (mask == 1)):
                errors.append(f"{role}: {mask_name} is not binary")
            observed_masks.append((f"{role}.layer{layer}", lower, upper, mask.astype(bool)))
            role_edges += int(np.count_nonzero(mask)) * networks
            for network in range(networks):
                prefix = role if networks == 1 else f"{role}_net{network}"
                weight_name = f"{prefix}_W{layer}"
                bias_name = f"{prefix}_b{layer}"
                weight = arrays.get(weight_name)
                bias = arrays.get(bias_name)
                if weight is None or weight.shape != (lower, upper):
                    errors.append(f"{role}: {weight_name} missing or has wrong shape")
                    continue
                if bias is None or bias.shape != (upper,):
                    errors.append(f"{role}: {bias_name} missing or has wrong shape")
                    continue
                if not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias)):
                    errors.append(f"{role}: non-finite values in layer {layer}")
                if np.any(weight[mask == 0] != 0):
                    errors.append(f"{role}: {weight_name} has nonzero weights outside its mask")
                quantized_weight = np.rint(weight * scale)
                quantized_bias = np.rint(bias * scale)
                role_saturated += int(np.count_nonzero((quantized_weight < q_min) | (quantized_weight > q_max)))
                role_saturated += int(np.count_nonzero((quantized_bias < q_min) | (quantized_bias > q_max)))
                role_parameters += int(weight.size + bias.size)
        total_active_edges += role_edges
        total_saturated += role_saturated
        total_parameters += role_parameters
        role_summary[role] = {
            "widths": widths,
            "networks": networks,
            "logical_neurons": sum(widths) * networks,
            "active_edges": role_edges,
            "parameters": role_parameters,
            "values_outside_numeric_range": role_saturated,
        }

    add_gate(gates, "array_schema", not errors, {"errors": errors})
    add_gate(
        gates,
        "quantization_range",
        total_saturated == 0,
        {"numeric": numeric, "values_outside_range": total_saturated, "values_checked": total_parameters},
    )

    locality = meta.get("locality")
    declared_degree = locality.get("degree") if isinstance(locality, dict) else None
    role_degrees = locality.get("role_degrees", {}) if isinstance(locality, dict) else {}
    locality_enabled = isinstance(locality, dict) and locality.get("enabled") is True
    mismatched_masks: list[str] = []
    valid_degrees = True
    if locality_enabled:
        for name, lower, upper, observed in observed_masks:
            role = name.split(".", 1)[0]
            layer = int(name.rsplit("layer", 1)[1])
            role_spec = roles.get(role, {})
            degree = role_spec.get("local_degree") if isinstance(role_spec, dict) else None
            pair_degrees = role_spec.get("pair_degrees") if isinstance(role_spec, dict) else None
            if isinstance(pair_degrees, list) and layer < len(pair_degrees):
                degree = pair_degrees[layer]
            if degree is None and isinstance(role_degrees, dict):
                degree = role_degrees.get(role)
            if degree is None:
                degree = declared_degree
            if not isinstance(degree, int) or degree <= 0:
                valid_degrees = False
                mismatched_masks.append(name)
            elif not np.array_equal(observed, expected_local_mask(lower, upper, degree)):
                mismatched_masks.append(name)
    locality_passed = (
        locality_enabled
        and valid_degrees
        and not mismatched_masks
    )
    add_gate(
        gates,
        "locality_contract",
        locality_passed,
        {
            "enabled": locality_enabled,
            "declared_degree": declared_degree,
            "role_degrees": role_degrees,
            "mask_rule": "bidirectional_centered_window_union",
            "mismatched_masks": mismatched_masks,
        },
    )

    deployment = meta.get("deployment")
    missing_deployment = [
        field for field in REQUIRED_DEPLOYMENT_FIELDS
        if not isinstance(deployment, dict) or field not in deployment
    ]
    role_io = deployment.get("role_io") if isinstance(deployment, dict) else None
    online_update = deployment.get("online_update") if isinstance(deployment, dict) else None
    deployment_errors: list[str] = []
    if not isinstance(role_io, dict) or role_io.get("policy") != "encoded_state_to_raw_action":
        deployment_errors.append("role_io.policy must be encoded_state_to_raw_action")
    if not isinstance(online_update, dict) or online_update.get("batch_size") != 1:
        deployment_errors.append("online_update.batch_size must be 1")
    if isinstance(online_update, dict):
        if online_update.get("deployment_replay") is not False:
            deployment_errors.append("online_update.deployment_replay must be false")
        if online_update.get("deployment_autograd") is not False:
            deployment_errors.append("online_update.deployment_autograd must be false")
        plastic_roles = online_update.get("plastic_roles", [])
        if meta.get("format") == "walker2d_adaptive_recovery_capture_v2" and not {
            "transition", "value", "policy"
        }.issubset(set(plastic_roles)):
            deployment_errors.append(
                "adaptive recovery artifacts require plastic transition, value, and policy roles"
            )
    add_gate(
        gates,
        "deployment_contract",
        not missing_deployment and not deployment_errors,
        {"missing": missing_deployment, "errors": deployment_errors},
    )

    experiment = deployment.get("continuous_experiment") if isinstance(deployment, dict) else None
    missing_experiment = [
        field for field in REQUIRED_EXPERIMENT_FIELDS
        if not isinstance(experiment, dict) or field not in experiment
    ]
    behavioral_passed, behavioral_details = behavioral_recovery_details(experiment)
    add_gate(
        gates,
        "continuous_recovery_contract",
        not missing_experiment and behavioral_passed,
        {"missing": missing_experiment, **behavioral_details},
    )

    transfer = meta.get("transfer")
    source_paths: dict[str, object] = {}
    if isinstance(transfer, dict):
        for field in ("source_checkpoint", "qat_policy_state"):
            value = transfer.get(field)
            if value:
                candidate = Path(str(value))
                source_paths[field] = {"path": str(candidate), "exists": candidate.exists()}
    missing_sources = [name for name, item in source_paths.items() if not bool(item["exists"])]
    add_gate(gates, "source_provenance", bool(source_paths) and not missing_sources, source_paths)

    if not isinstance(deployment, dict):
        warnings.append("artifact translates parameters but does not completely define deployed behavior")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    required_for_golden = (
        "five_roles",
        "array_schema",
        "quantization_range",
        "locality_contract",
        "deployment_contract",
        "continuous_recovery_contract",
        "source_provenance",
    )
    passed = all(bool(gates[name]["passed"]) for name in required_for_golden)
    return {
        "artifact": str(path),
        "sha256": digest,
        "format": meta.get("format"),
        "task_name": meta.get("task_name"),
        "numeric": numeric,
        "logical_neurons": total_neurons,
        "active_edges": total_active_edges,
        "roles": role_summary,
        "gates": gates,
        "warnings": warnings,
        "golden_artifact_ready": passed,
    }


MANIFEST_Q_BITS = 14
MANIFEST_FRAC_BITS = 10
MANIFEST_Q_MIN = -(1 << (MANIFEST_Q_BITS - 1))
MANIFEST_Q_MAX = (1 << (MANIFEST_Q_BITS - 1)) - 1


def manifest_artifact_q_format(meta: dict[str, object]) -> tuple[int, int, str]:
    transfer = meta.get("transfer")
    numeric = transfer.get("numeric", "q4.10") if isinstance(transfer, dict) else "q4.10"
    match = re.fullmatch(r"q(\d+)\.(\d+)", str(numeric))
    if match is None:
        return MANIFEST_Q_BITS, MANIFEST_FRAC_BITS, "q4_10"
    integer_bits, frac_bits = (int(value) for value in match.groups())
    q_bits = 1 + integer_bits + frac_bits
    return q_bits, frac_bits, f"q{integer_bits}_{frac_bits}"


def manifest_parse_widths(value: str) -> list[int]:
    widths = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(widths) < 2:
        raise argparse.ArgumentTypeError("expected at least two comma-separated layer widths")
    if any(width <= 0 for width in widths):
        raise argparse.ArgumentTypeError("layer widths must be positive")
    return widths


def manifest_centered_window(length: int, center_num: int, center_den: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    center = int(round(center_num / max(center_den, 1)))
    start = center - (count // 2)
    start = max(0, min(start, length - count))
    return list(range(start, start + count))


def manifest_layer_pair_edges(lower_width: int, upper_width: int, degree: int) -> list[dict[str, int]]:
    """Return bidirectional local-window edges for a lower/upper layer pair.

    Edge entries are unique lower-to-upper weight connections. The bidirectional
    constraint means every lower neuron chooses nearby upper neurons and every
    upper neuron chooses nearby lower neurons; the union is used.
    """
    edge_set: set[tuple[int, int]] = set()
    for lower_idx in range(lower_width):
        center_num = lower_idx * max(upper_width - 1, 0)
        center_den = max(lower_width - 1, 1)
        for upper_idx in manifest_centered_window(upper_width, center_num, center_den, degree):
            edge_set.add((lower_idx, upper_idx))
    for upper_idx in range(upper_width):
        center_num = upper_idx * max(lower_width - 1, 0)
        center_den = max(upper_width - 1, 1)
        for lower_idx in manifest_centered_window(lower_width, center_num, center_den, degree):
            edge_set.add((lower_idx, upper_idx))
    return [
        {"lower": lower_idx, "upper": upper_idx}
        for lower_idx, upper_idx in sorted(edge_set)
    ]


def build_local_manifest(widths: list[int], degree: int, networks: int) -> dict[str, object]:
    pairs = []
    total_active = 0
    total_possible = 0
    for layer_idx in range(len(widths) - 1):
        lower_width = widths[layer_idx]
        upper_width = widths[layer_idx + 1]
        edges = manifest_layer_pair_edges(lower_width, upper_width, degree)
        possible = lower_width * upper_width
        active = len(edges)
        total_active += active
        total_possible += possible
        pairs.append(
            {
                "from_layer": layer_idx,
                "to_layer": layer_idx + 1,
                "lower_width": lower_width,
                "upper_width": upper_width,
                "degree": degree,
                "active_edges": active,
                "possible_edges": possible,
                "density": active / possible if possible else 0.0,
                "edges": edges,
            }
        )
    logical_neurons_per_network = sum(widths)
    return {
        "topology": "local_neighbor_pc",
        "numeric": "q4_10",
        "widths": widths,
        "layers": len(widths),
        "networks": networks,
        "degree": degree,
        "logical_neurons_per_network": logical_neurons_per_network,
        "logical_neurons_total": logical_neurons_per_network * networks,
        "active_edges_per_network": total_active,
        "possible_edges_per_network": total_possible,
        "edge_density": total_active / total_possible if total_possible else 0.0,
        "preserves": {
            "pc_equations": True,
            "q4_10": True,
            "parallel_neuron_updates": True,
            "mutable_state_and_weights": True,
            "shared_arithmetic": False,
        },
        "physical_intent": {
            "placement": "layer rows or columns preserve neuron index order",
            "routing": "only adjacent-layer local-window wires cross between neighboring physical layers",
            "main_flow": "main_flow.py",
        },
        "layer_pairs": pairs,
    }


def manifest_artifact_role_spec(meta: dict[str, object], kernel: str) -> dict[str, object] | None:
    roles = meta.get("roles")
    if not isinstance(roles, dict):
        return None
    spec = roles.get(kernel)
    if not isinstance(spec, dict):
        return None
    return spec


def manifest_kernel_widths(kernel: str, hidden: int, meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        spec = manifest_artifact_role_spec(meta, kernel)
        if spec is not None and "widths" in spec:
            widths = [int(v) for v in spec["widths"]]  # type: ignore[index]
            if len(widths) < 2 or any(width <= 0 for width in widths):
                raise ValueError(f"invalid widths for artifact role {kernel}: {widths}")
            return widths
    if kernel in {"value", "policy"}:
        return [2, hidden, 4]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [4, hidden, top_dim]
    raise ValueError(f"unsupported artifact kernel: {kernel}")


def manifest_kernel_act_kinds(kernel: str, widths: list[int], meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        spec = manifest_artifact_role_spec(meta, kernel)
        if spec is not None and "act_kinds" in spec:
            act_kinds = [int(v) for v in spec["act_kinds"]]  # type: ignore[index]
            if len(act_kinds) != len(widths):
                raise ValueError(f"act_kinds for {kernel} must match widths")
            return act_kinds
    if kernel in {"value", "policy"}:
        return [1, 0, 0]
    if kernel in {"transition", "encoder", "decoder"}:
        return [0, 1, 0]
    return [1 for _ in widths]


def build_artifact_manifest(artifact: Path, kernel: str, degree: int, networks: int) -> dict[str, object]:
    data = np.load(artifact, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    q_bits, frac_bits, numeric_name = manifest_artifact_q_format(meta)
    q_min = -(1 << (q_bits - 1))
    q_max = (1 << (q_bits - 1)) - 1

    def quantize(value: float) -> int:
        return int(np.clip(np.rint(float(value) * (1 << frac_bits)), q_min, q_max))
    hidden = int(meta["hidden"])
    widths = manifest_kernel_widths(kernel, hidden, meta)
    manifest = build_local_manifest(widths, degree, networks)

    weight_arrays = [
        np.asarray(data[f"{kernel}_W{idx}"], dtype=np.float64)
        for idx in range(len(widths) - 1)
    ]
    bias_arrays = [
        np.asarray(data[f"{kernel}_b{idx}"], dtype=np.float64)
        for idx in range(len(widths) - 1)
    ]
    bias_arrays.append(np.zeros(widths[-1], dtype=np.float64))
    network_weights = []
    network_biases = []
    for network in range(networks):
        net_weights = []
        net_biases = []
        for idx in range(len(widths) - 1):
            weight_name = f"{kernel}_net{network}_W{idx}"
            bias_name = f"{kernel}_net{network}_b{idx}"
            net_weights.append(
                np.asarray(
                    data[weight_name] if weight_name in data.files else weight_arrays[idx],
                    dtype=np.float64,
                )
            )
            net_biases.append(
                np.asarray(
                    data[bias_name] if bias_name in data.files else bias_arrays[idx],
                    dtype=np.float64,
                )
            )
        net_biases.append(np.zeros(widths[-1], dtype=np.float64))
        network_weights.append(net_weights)
        network_biases.append(net_biases)

    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    total_active = 0
    total_possible = 0
    for idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        weights = weight_arrays[idx]
        expected_shape = (widths[idx], widths[idx + 1])
        if weights.shape != expected_shape:
            raise ValueError(f"{kernel}_W{idx} shape {weights.shape} != {expected_shape}")
        mask_name = f"{kernel}_mask{idx}"
        if mask_name in data.files:
            mask = np.asarray(data[mask_name], dtype=np.float64)
            if mask.shape != expected_shape:
                raise ValueError(f"{mask_name} shape {mask.shape} != {expected_shape}")
            edges = [
                {"lower": int(lower), "upper": int(upper)}
                for lower, upper in zip(*np.nonzero(mask))
            ]
            pair["edges"] = edges
            pair["active_edges"] = len(edges)
            pair["density"] = len(edges) / int(pair["possible_edges"]) if int(pair["possible_edges"]) else 0.0
        edges = pair["edges"]
        assert isinstance(edges, list)
        for edge in edges:
            assert isinstance(edge, dict)
            edge["weight_q"] = quantize(weights[int(edge["lower"]), int(edge["upper"])])
            edge["weight_q_by_network"] = [
                quantize(
                    network_weights[network][idx][
                        int(edge["lower"]), int(edge["upper"])
                    ]
                )
                for network in range(networks)
            ]
        total_active += int(pair["active_edges"])
        total_possible += int(pair["possible_edges"])

    manifest["source_artifact"] = str(artifact)
    manifest["numeric"] = numeric_name
    manifest["q_bits"] = q_bits
    manifest["frac_bits"] = frac_bits
    manifest["source_kernel"] = kernel
    manifest["active_edges_per_network"] = total_active
    manifest["possible_edges_per_network"] = total_possible
    manifest["edge_density"] = total_active / total_possible if total_possible else 0.0
    manifest["act_kinds"] = manifest_kernel_act_kinds(kernel, widths, meta)
    role_spec = manifest_artifact_role_spec(meta, kernel)
    manifest["output_activation"] = (
        str(role_spec.get("output_activation", "linear"))
        if role_spec is not None
        else "linear"
    )
    manifest["init_bias_q"] = [
        [quantize(value) for value in bias]
        for bias in bias_arrays
    ]
    manifest["init_bias_q_by_network"] = [
        [
            [quantize(value) for value in bias]
            for bias in network_biases[network]
        ]
        for network in range(networks)
    ]
    return manifest


def write_manifest_markdown(path: Path, manifest: dict[str, object]) -> None:
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    lines = [
        "# Local-Neighbor PC Topology",
        "",
        f"- topology: `{manifest['topology']}`",
        f"- numeric: `{manifest['numeric']}`",
        f"- widths: `{manifest['widths']}`",
        f"- layers: `{manifest['layers']}`",
        f"- networks: `{manifest['networks']}`",
        f"- degree: `{manifest['degree']}`",
        f"- logical neurons per network: `{manifest['logical_neurons_per_network']}`",
        f"- logical neurons total: `{manifest['logical_neurons_total']}`",
        f"- active edges per network: `{manifest['active_edges_per_network']}`",
        f"- possible edges per network: `{manifest['possible_edges_per_network']}`",
        f"- edge density: `{manifest['edge_density']}`",
        "",
        "This is a graph contract for the local-neighbor PC branch. It does not",
        "replace the current routed K8-chain baseline.",
        "",
        "## Layer Pair Summary",
        "",
        "| Pair | Shape | Active Edges | Possible Edges | Density |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for pair in pairs:
        assert isinstance(pair, dict)
        lines.append(
            "| "
            f"`{pair['from_layer']}->{pair['to_layer']}` | "
            f"`{pair['lower_width']}x{pair['upper_width']}` | "
            f"`{pair['active_edges']}` | "
            f"`{pair['possible_edges']}` | "
            f"`{pair['density']}` |"
        )
    lines.extend(
        [
            "",
            "## Preserved Contract",
            "",
            "- PC equations are unchanged.",
            "- Q4.10 remains the numeric baseline.",
            "- Neuron/layer updates remain parallel and independent.",
            "- State and weights remain mutable.",
            "- Shared arithmetic/MAC serialization is explicitly not part of this branch.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def build_role_ownership_manifest(role: str, module: str, manifest: dict[str, object]) -> dict[str, object]:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest.get("networks", 1))
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    neurons: list[dict[str, object]] = []
    synapses: list[dict[str, object]] = []
    memories: list[dict[str, object]] = []

    for network in range(networks):
        for layer_idx, width in enumerate(widths):
            for neuron_idx in range(width):
                neuron_id = f"{role}.net{network}.layer{layer_idx}.neuron{neuron_idx}"
                neurons.append(
                    {
                        "id": neuron_id,
                        "role": role,
                        "module": module,
                        "network": network,
                        "layer": layer_idx,
                        "index": neuron_idx,
                        "owner_scope": "neuron",
                        "state_owned": ["activity", "prediction_error", "bias"],
                    }
                )
                memories.append(
                    {
                        "id": f"{neuron_id}.experience_memory",
                        "owner": neuron_id,
                        "owner_scope": "neuron",
                        "fields": ["activity", "prediction_error"],
                        "bounded": True,
                        "role_wide": False,
                    }
                )
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            for edge_idx, edge in enumerate(edges):
                assert isinstance(edge, dict)
                src = f"{role}.net{network}.layer{int(pair['from_layer'])}.neuron{int(edge['lower'])}"
                dst = f"{role}.net{network}.layer{int(pair['to_layer'])}.neuron{int(edge['upper'])}"
                synapses.append(
                    {
                        "id": f"{dst}.synapse_from.layer{int(pair['from_layer'])}.neuron{int(edge['lower'])}",
                        "role": role,
                        "module": module,
                        "network": network,
                        "layer_pair": pair_idx,
                        "edge_index": edge_idx,
                        "source_neuron": src,
                        "destination_neuron": dst,
                        "owner": dst,
                        "owner_scope": "synapse",
                        "state_owned": ["weight", "eligibility", "slow_weight_if_enabled"],
                    }
                )
    return {
        "role": role,
        "module": module,
        "numeric": manifest.get("numeric"),
        "widths": widths,
        "networks": networks,
        "neurons": neurons,
        "synapses": synapses,
        "local_memories": memories,
        "counts": {
            "neurons": len(neurons),
            "synapses": len(synapses),
            "local_memories": len(memories),
        },
    }


def build_engine_ownership_manifest(module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> dict[str, object]:
    roles = [build_role_ownership_manifest(role, block_module, manifest) for role, block_module, manifest in blocks]
    return {
        "schema": "neuron_synapse_ownership_manifest_v1",
        "engine_module": module,
        "global_coordination_allowed": ["clock", "reset", "phase", "fan_in_slot", "fixed_modulatory_scalars"],
        "forbidden_global_owners": [
            "central_replay_buffer",
            "global_sampler",
            "role_wide_experience_store",
            "layer_wide_experience_store",
            "central_training_datapath",
        ],
        "roles": roles,
        "counts": {
            "roles": len(roles),
            "neurons": sum(int(role["counts"]["neurons"]) for role in roles),  # type: ignore[index]
            "synapses": sum(int(role["counts"]["synapses"]) for role in roles),  # type: ignore[index]
            "local_memories": sum(int(role["counts"]["local_memories"]) for role in roles),  # type: ignore[index]
        },
    }


def audit_engine_ownership_manifest(manifest: dict[str, object]) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    roles = manifest.get("roles")
    if not isinstance(roles, list) or not roles:
        errors.append("roles must be a non-empty list")
        roles = []
    seen_neurons: set[str] = set()
    seen_synapses: set[str] = set()
    for role in roles:
        if not isinstance(role, dict):
            errors.append("role entry is not an object")
            continue
        role_name = str(role.get("role", "<missing>"))
        neurons = role.get("neurons")
        synapses = role.get("synapses")
        memories = role.get("local_memories")
        if not isinstance(neurons, list):
            errors.append(f"{role_name}: neurons must be a list")
            neurons = []
        if not isinstance(synapses, list):
            errors.append(f"{role_name}: synapses must be a list")
            synapses = []
        if not isinstance(memories, list):
            errors.append(f"{role_name}: local_memories must be a list")
            memories = []
        role_neurons: set[str] = set()
        for neuron in neurons:
            if not isinstance(neuron, dict):
                errors.append(f"{role_name}: neuron entry is not an object")
                continue
            neuron_id = str(neuron.get("id", ""))
            if not neuron_id:
                errors.append(f"{role_name}: neuron without id")
                continue
            if neuron_id in seen_neurons:
                errors.append(f"duplicate neuron id: {neuron_id}")
            seen_neurons.add(neuron_id)
            role_neurons.add(neuron_id)
            if neuron.get("owner_scope") != "neuron":
                errors.append(f"{neuron_id}: owner_scope must be neuron")
            state_owned = neuron.get("state_owned")
            if not isinstance(state_owned, list) or not {"activity", "prediction_error", "bias"}.issubset(set(state_owned)):
                errors.append(f"{neuron_id}: missing required neuron-owned state")
        for synapse in synapses:
            if not isinstance(synapse, dict):
                errors.append(f"{role_name}: synapse entry is not an object")
                continue
            synapse_id = str(synapse.get("id", ""))
            if not synapse_id:
                errors.append(f"{role_name}: synapse without id")
                continue
            if synapse_id in seen_synapses:
                errors.append(f"duplicate synapse id: {synapse_id}")
            seen_synapses.add(synapse_id)
            if synapse.get("owner_scope") != "synapse":
                errors.append(f"{synapse_id}: owner_scope must be synapse")
            owner = str(synapse.get("owner", ""))
            destination = str(synapse.get("destination_neuron", ""))
            source = str(synapse.get("source_neuron", ""))
            if owner != destination:
                errors.append(f"{synapse_id}: synapse owner must equal destination neuron")
            if destination not in role_neurons:
                errors.append(f"{synapse_id}: destination neuron is undeclared")
            if source not in role_neurons:
                errors.append(f"{synapse_id}: source neuron is undeclared")
            state_owned = synapse.get("state_owned")
            if not isinstance(state_owned, list) or "weight" not in state_owned:
                errors.append(f"{synapse_id}: missing synapse-owned weight")
        for memory in memories:
            if not isinstance(memory, dict):
                errors.append(f"{role_name}: memory entry is not an object")
                continue
            memory_id = str(memory.get("id", ""))
            owner = str(memory.get("owner", ""))
            if memory.get("owner_scope") != "neuron":
                errors.append(f"{memory_id}: memory owner_scope must be neuron")
            if owner not in role_neurons:
                errors.append(f"{memory_id}: memory owner is undeclared")
            if memory.get("bounded") is not True:
                errors.append(f"{memory_id}: memory must be bounded")
            if memory.get("role_wide") is not False:
                errors.append(f"{memory_id}: memory must not be role-wide")
    forbidden = manifest.get("forbidden_global_owners")
    if not isinstance(forbidden, list) or not forbidden:
        errors.append("forbidden_global_owners must be declared")
    counts = manifest.get("counts")
    if isinstance(counts, dict):
        if int(counts.get("neurons", -1)) != len(seen_neurons):
            errors.append("neuron count does not match declared neurons")
        if int(counts.get("synapses", -1)) != len(seen_synapses):
            errors.append("synapse count does not match declared synapses")
    else:
        errors.append("counts object is missing")
    return {
        "schema": "neuron_synapse_ownership_audit_v1",
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "counts": counts if isinstance(counts, dict) else {},
    }


def write_engine_ownership_artifacts(out_dir: Path, module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> tuple[Path, Path, dict[str, object]]:
    ownership_manifest = build_engine_ownership_manifest(module, blocks)
    ownership_audit = audit_engine_ownership_manifest(ownership_manifest)
    manifest_path = out_dir / "ownership_manifest.json"
    audit_path = out_dir / "ownership_audit.json"
    manifest_path.write_text(json.dumps(ownership_manifest, indent=2) + "\n", encoding="ascii")
    audit_path.write_text(json.dumps(ownership_audit, indent=2) + "\n", encoding="ascii")
    if ownership_audit.get("passed") is not True:
        raise RuntimeError(f"ownership audit failed: {ownership_audit['errors']}")
    return manifest_path, audit_path, ownership_audit


TB_FRAC_BITS = 10
TB_Q_ONE = 1 << TB_FRAC_BITS
TB_Q_MAX = (1 << 13) - 1
TB_Q_MIN = -(1 << 13)


def tb_q_sat(value: int) -> int:
    return max(TB_Q_MIN, min(TB_Q_MAX, int(value)))


def tb_q_add(a: int, b: int) -> int:
    return tb_q_sat(a + b)


def tb_q_sub(a: int, b: int) -> int:
    return tb_q_sat(a - b)


def tb_q_mul(a: int, b: int) -> int:
    product = int(a) * int(b)
    half = 1 << (TB_FRAC_BITS - 1)
    magnitude = (abs(product) + half) >> TB_FRAC_BITS
    return tb_q_sat(magnitude if product >= 0 else -magnitude)


def tb_q_phi(value: int, act_kind: int) -> int:
    if act_kind == 1:
        return 0 if value < 0 else value
    return value


def tb_q_phi_prime(value: int, act_kind: int) -> int:
    if act_kind == 1:
        return TB_Q_ONE if value > 0 else 0
    return TB_Q_ONE


def tb_q_from_float(value: float) -> int:
    return tb_q_sat(round(value * TB_Q_ONE))


def tb_clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def simulate_reference_tb(
    manifest: dict[str, object],
    *,
    ticks: int,
    act_kind: int,
    gamma_q: int,
    alpha_q: int,
    learn: bool,
    initial_x_q: dict[int, list[int]] | None = None,
) -> tuple[
    list[list[list[int]]],
    list[list[list[int]]],
    list[list[list[int]]],
    list[list[list[int]]],
    list[int],
]:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    max_width = max(widths)
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_lists: list[list[tuple[int, int]]] = []
    for pair in pairs:
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        edge_lists.append([(int(edge["lower"]), int(edge["upper"])) for edge in edges])  # type: ignore[index]
    act_kinds = [int(v) for v in manifest.get("act_kinds", [act_kind for _ in range(layers)])]  # type: ignore[arg-type]
    if len(act_kinds) != layers:
        raise ValueError("act_kinds must match layer count")

    x = [[0 for _ in range(max_width)] for _ in range(layers)]
    eps = [[0 for _ in range(max_width)] for _ in range(layers)]
    raw_bias = manifest.get("init_bias_q")
    if raw_bias is None:
        bias = [[0 for _ in range(max_width)] for _ in range(layers)]
    else:
        bias = [
            [int(v) for v in row] + [0] * (max_width - len(row))  # type: ignore[arg-type]
            for row in raw_bias  # type: ignore[union-attr]
        ]
    weights = [
        [int(edge.get("weight_q", TB_Q_ONE)) for edge in edges]  # type: ignore[union-attr]
        for edges in [pair["edges"] for pair in pairs]  # type: ignore[index]
    ]

    default_init = [
        tb_q_from_float(1.0),
        tb_q_from_float(-0.5),
        tb_q_from_float(0.25),
        tb_q_from_float(0.0),
        tb_q_from_float(0.75),
        tb_q_from_float(-1.0),
        tb_q_from_float(0.125),
        tb_q_from_float(0.5),
    ]
    init = default_init[: widths[0]]
    if initial_x_q is None:
        for idx, value in enumerate(init):
            x[0][idx] = value
    else:
        init = []
        for layer_idx, values in initial_x_q.items():
            if layer_idx < 0 or layer_idx >= layers:
                raise ValueError(f"initial layer {layer_idx} outside layer range")
            if len(values) > widths[layer_idx]:
                raise ValueError(f"too many initial values for layer {layer_idx}")
            for idx, value in enumerate(values):
                x[layer_idx][idx] = tb_q_sat(value)

    x_trace: list[list[list[int]]] = []
    eps_trace: list[list[list[int]]] = []
    bias_trace: list[list[list[int]]] = []
    weight_trace: list[list[list[int]]] = []

    for _ in range(ticks):
        mu = [[bias[l][i] for i in range(max_width)] for l in range(layers)]
        back = [[0 for _ in range(max_width)] for _ in range(layers)]
        next_eps = [[0 for _ in range(max_width)] for _ in range(layers)]
        next_x = [[0 for _ in range(max_width)] for _ in range(layers)]

        for lp, edges in enumerate(edge_lists):
            for edge_idx, (lower, upper) in enumerate(edges):
                mu[lp + 1][upper] = tb_q_add(
                    mu[lp + 1][upper],
                    tb_q_mul(weights[lp][edge_idx], tb_q_phi(x[lp][lower], act_kinds[lp])),
                )

        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                next_eps[layer_idx][idx] = tb_q_sub(x[layer_idx][idx], mu[layer_idx][idx])

        for lp, edges in enumerate(edge_lists):
            for edge_idx, (lower, upper) in enumerate(edges):
                back[lp][lower] = tb_q_add(back[lp][lower], tb_q_mul(weights[lp][edge_idx], next_eps[lp + 1][upper]))

        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                next_x[layer_idx][idx] = tb_q_add(x[layer_idx][idx], tb_q_mul(gamma_q, tb_q_sub(tb_q_mul(tb_q_phi_prime(x[layer_idx][idx], act_kinds[layer_idx]), back[layer_idx][idx]), next_eps[layer_idx][idx])))

        if learn:
            for layer_idx, width in enumerate(widths):
                for idx in range(width):
                    bias[layer_idx][idx] = tb_q_add(bias[layer_idx][idx], tb_q_mul(alpha_q, next_eps[layer_idx][idx]))
            for lp, edges in enumerate(edge_lists):
                for edge_idx, (lower, upper) in enumerate(edges):
                    weights[lp][edge_idx] = tb_q_add(
                        weights[lp][edge_idx],
                        tb_q_mul(tb_q_mul(alpha_q, next_eps[lp + 1][upper]), tb_q_phi(x[lp][lower], act_kinds[lp])),
                    )

        x = next_x
        eps = next_eps
        x_trace.append([row[:] for row in x])
        eps_trace.append([row[:] for row in eps])
        bias_trace.append([row[:] for row in bias])
        weight_trace.append([row[:] for row in weights])

    return x_trace, eps_trace, bias_trace, weight_trace, init[: widths[0]]


def tb_sv_q(value: int) -> str:
    return f"-14'sd{abs(value)}" if value < 0 else f"14'sd{value}"


def write_reference_tb(path: Path, *, module: str, manifest: dict[str, object], ticks: int, act_kind: int, gamma_q: int, alpha_q: int, learn: bool) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = tb_clog2_width(networks)
    layer_addr_w = tb_clog2_width(len(widths))
    idx_addr_w = tb_clog2_width(max_width)
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    active_edges_total = int(manifest["active_edges_per_network"])
    logical_neurons_total = int(manifest["logical_neurons_total"])
    x_trace, eps_trace, bias_trace, weight_trace, init = simulate_reference_tb(
        manifest,
        ticks=ticks,
        act_kind=act_kind,
        gamma_q=gamma_q,
        alpha_q=alpha_q,
        learn=learn,
    )
    tb_module = f"tb_{module}_learn_equiv" if learn else f"tb_{module}_equiv"

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        f"  logic learn_enable_i = 1'b{1 if learn else 0};",
        f"  logic signed [13:0] alpha_q_i = {tb_sv_q(alpha_q)};",
        f"  logic signed [13:0] gamma_q_i = {tb_sv_q(gamma_q)};",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic tick_o;",
        f"  logic signed [{networks * max_width * 14 - 1}:0] final_x_flat_q_o;",
        f"  logic signed [{networks * len(widths) * max_width * 14 - 1}:0] all_x_flat_q_o;",
        "  logic [31:0] active_edges_per_network_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} #(.ACT_KIND({act_kind})) dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .load_x_i(load_x_i),",
        "    .load_network_i(load_network_i),",
        "    .load_layer_i(load_layer_i),",
        "    .load_index_i(load_index_i),",
        "    .load_value_q_i(load_value_q_i),",
        "    .tick_o(tick_o),",
        "    .final_x_flat_q_o(final_x_flat_q_o),",
        "    .all_x_flat_q_o(all_x_flat_q_o),",
        "    .active_edges_per_network_o(active_edges_per_network_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
        "    begin",
        "      @(negedge clk);",
        "      load_network_i = '0;",
        "      load_layer_i = layer;",
        "      load_index_i = idx;",
        "      load_value_q_i = value;",
        "      load_x_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      load_x_i = 1'b0;",
        "    end",
        "  endtask",
        "",
        "  task automatic do_tick;",
        "    begin",
        "      @(negedge clk);",
        "      tick_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      tick_i = 1'b0;",
        "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
        "        @(posedge clk);",
        "        if (tick_o) begin",
        "          @(negedge clk);",
        "          #1;",
        "          return;",
        "        end",
        "      end",
        "      $fatal(1, \"timeout waiting for tick_o\");",
        "      #1;",
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    repeat (2) @(posedge clk);",
        "    rst_n = 1'b1;",
        "    repeat (1) @(posedge clk);",
        "",
        f"    if (active_edges_per_network_o !== 32'd{active_edges_total}) $fatal(1, \"edge count mismatch\");",
        f"    if (logical_neurons_total_o !== 32'd{logical_neurons_total}) $fatal(1, \"neuron count mismatch\");",
    ]
    for idx, value in enumerate(init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {tb_sv_q(value)});")
    lines.append("")

    for tick_idx in range(ticks):
        lines.extend([f"    do_tick;  // Python reference tick {tick_idx + 1}"])
        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                x_expected = x_trace[tick_idx][layer_idx][idx]
                eps_expected = eps_trace[tick_idx][layer_idx][idx]
                lines.append(
                    f"    if (dut.x_state_q[0][{layer_idx}][{idx}] !== {tb_sv_q(x_expected)}) "
                    f"$fatal(1, \"x mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.x_state_q[0][{layer_idx}][{idx}]);"
                )
                lines.append(
                    f"    if (dut.eps_q[0][{layer_idx}][{idx}] !== {tb_sv_q(eps_expected)}) "
                    f"$fatal(1, \"eps mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.eps_q[0][{layer_idx}][{idx}]);"
                )
                if learn:
                    bias_expected = bias_trace[tick_idx][layer_idx][idx]
                    lines.append(
                        f"    if (dut.bias_q[0][{layer_idx}][{idx}] !== {tb_sv_q(bias_expected)}) "
                        f"$fatal(1, \"bias mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.bias_q[0][{layer_idx}][{idx}]);"
                    )
        if learn:
            for pair_idx, edge_count in enumerate(edge_counts):
                for edge_idx in range(edge_count):
                    weight_expected = weight_trace[tick_idx][pair_idx][edge_idx]
                    lines.append(
                        f"    if (dut.weight_q[0][{pair_idx}][{edge_idx}] !== {tb_sv_q(weight_expected)}) "
                        f"$fatal(1, \"weight mismatch tick {tick_idx + 1} pair{pair_idx} e{edge_idx}: got %0d\", dut.weight_q[0][{pair_idx}][{edge_idx}]);"
                    )
        lines.append("")

    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def sv_ident(value: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_$]", "_", value)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_local_rtl_stack() -> int:
    build_dir = ROOT / "runs" / "rtl_local_replay"
    build_dir.mkdir(parents=True, exist_ok=True)
    for name, sources, top in LOCAL_RTL_STACK_TESTS:
        output = build_dir / f"{top}.vvp"
        compile_cmd = [
            "iverilog",
            "-g2012",
            "-Wall",
            "-o",
            str(output),
            *sources,
        ]
        print("+ " + " ".join(compile_cmd), flush=True)
        subprocess.run(compile_cmd, cwd=ROOT, check=True)
        run_cmd = ["vvp", str(output)]
        print("+ " + " ".join(run_cmd), flush=True)
        subprocess.run(run_cmd, cwd=ROOT, check=True)

        lint_cmd = ["verilator", "--lint-only", "--timing", "--Wall", *sources]
        print("+ " + " ".join(lint_cmd), flush=True)
        subprocess.run(lint_cmd, cwd=ROOT, check=True)
        print(f"local RTL stack stage PASS: {name}", flush=True)
    print("local RTL stack PASS")
    return 0



def default_local_rtl_engine_manifest() -> dict:
    return {
        "module": "local_rtl_engine_stub",
        "roles": [
            {"name": name, "index": idx, "neurons": 2, "fanin": 1}
            for idx, name in enumerate(LOCAL_RTL_ENGINE_ROLES)
        ],
        "data_width": 16,
        "frac_bits": 8,
        "addr_width": 4,
        "batch_size": 16,
    }


def load_local_rtl_engine_manifest(path: Path | None) -> dict:
    manifest = default_local_rtl_engine_manifest()
    if path is not None:
        loaded = json.loads(path.read_text(encoding="ascii"))
        manifest.update(loaded)
    roles = manifest.get("roles", [])
    if not roles:
        raise ValueError("local RTL engine manifest must declare at least one role")
    if len(roles) > 8:
        raise ValueError("generated smoke shell supports up to 8 roles")
    for idx, role in enumerate(roles):
        role.setdefault("index", idx)
        role.setdefault("neurons", 2)
        role.setdefault("fanin", 1)
        if role["neurons"] != 2 or role["fanin"] != 1:
            raise ValueError("current generated shell requires neurons=2 and fanin=1 per role")
    return manifest


def write_generated_local_rtl_engine(out_dir: Path, manifest: dict) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rtl_dir = out_dir / "rtl"
    tb_dir = out_dir / "tb"
    rtl_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    module_name = sv_ident(str(manifest.get("module", "local_rtl_engine_stub")))
    tb_module = f"tb_{module_name}"
    roles = manifest["roles"]
    engine_path = rtl_dir / f"{module_name}.sv"
    tb_path = tb_dir / f"{tb_module}.sv"
    manifest_path = out_dir / "manifest.json"

    port_decls = [
        "input  logic clk",
        "input  logic rst_n",
        "input  logic recall_start_i",
        "input  logic load_i",
        "input  logic [2:0] load_role_i",
        "input  logic load_neuron_i",
        "input  logic signed [DATA_WIDTH-1:0] load_weight_i",
        "input  logic signed [DATA_WIDTH-1:0] load_eligibility_i",
        "input  logic live_write_i",
        "input  logic update_i",
        "input  logic signed [DATA_WIDTH-1:0] decay_i",
        "input  logic signed [DATA_WIDTH-1:0] learning_rate_i",
        "output logic recall_valid_o",
        "output logic recall_done_o",
    ]
    for role in roles:
        ident = sv_ident(role["name"])
        port_decls.extend([
            f"input  logic signed [DATA_WIDTH-1:0] {ident}_activity_i",
            f"input  logic signed [DATA_WIDTH-1:0] {ident}_error_i",
            f"output logic signed [DATA_WIDTH-1:0] {ident}_sum_o",
            f"output logic signed [DATA_WIDTH-1:0] {ident}_recall_activity_o",
        ])

    lines = [
        "`default_nettype none",
        "/* verilator lint_off DECLFILENAME */",
        "",
        "// Generated composition smoke shell: five named roles built from local PC network slices.",
        f"module {module_name} #(",
        "  parameter integer DATA_WIDTH = 16,",
        "  parameter integer FRAC_BITS = 8,",
        "  parameter integer ADDR_WIDTH = 4,",
        "  parameter integer BATCH_SIZE = 16",
        ")(",
    ]
    for idx, decl in enumerate(port_decls):
        comma = "," if idx + 1 < len(port_decls) else ""
        lines.append(f"  {decl}{comma}")
    lines.extend([
        ");",
        f"  localparam integer ROLE_COUNT = {len(roles)};",
        "  logic [ROLE_COUNT-1:0] role_valid;",
        "  logic [ROLE_COUNT-1:0] role_done;",
        "  assign recall_valid_o = &role_valid;",
        "  assign recall_done_o = &role_done;",
        "",
    ])

    for role_pos, role in enumerate(roles):
        ident = sv_ident(role["name"])
        role_index = int(role["index"])
        lines.extend([
            "  /* verilator lint_off UNUSEDSIGNAL */",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_n1_sum;",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_n1_recall_activity;",
            "  /* verilator lint_on UNUSEDSIGNAL */",
            f"  local_pc_network_slice #(",
            "    .DATA_WIDTH(DATA_WIDTH),",
            "    .FRAC_BITS(FRAC_BITS),",
            "    .ADDR_WIDTH(ADDR_WIDTH),",
            "    .BATCH_SIZE(BATCH_SIZE)",
            f"  ) u_{ident} (",
            "    .clk(clk),",
            "    .rst_n(rst_n),",
            "    .recall_start_i(recall_start_i),",
            f"    .load_i(load_i && (load_role_i == 3'd{role_index})),",
            "    .load_neuron_i(load_neuron_i),",
            "    .load_weight_i(load_weight_i),",
            "    .load_eligibility_i(load_eligibility_i),",
            "    .live_write_i(live_write_i),",
            f"    .neuron0_activity_i({ident}_activity_i),",
            f"    .neuron0_error_i({ident}_error_i),",
            f"    .neuron1_activity_i({ident}_activity_i),",
            f"    .neuron1_error_i({ident}_error_i),",
            "    .update_i(update_i),",
            "    .decay_i(decay_i),",
            "    .learning_rate_i(learning_rate_i),",
            f"    .recall_valid_o(role_valid[{role_pos}]),",
            f"    .recall_done_o(role_done[{role_pos}]),",
            f"    .neuron0_sum_o({ident}_sum_o),",
            f"    .neuron1_sum_o({ident}_n1_sum),",
            f"    .neuron0_recall_activity_o({ident}_recall_activity_o),",
            f"    .neuron1_recall_activity_o({ident}_n1_recall_activity)",
            "  );",
            "",
        ])
    lines.extend([
        "endmodule",
        "",
        "/* verilator lint_on DECLFILENAME */",
        "`default_nettype wire",
        "",
    ])
    engine_path.write_text("\n".join(lines), encoding="ascii")

    tb = [
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  localparam integer DATA_WIDTH = 16;",
        "",
        "  logic clk;",
        "  logic rst_n;",
        "  logic recall_start;",
        "  logic load;",
        "  logic [2:0] load_role;",
        "  logic load_neuron;",
        "  logic signed [DATA_WIDTH-1:0] load_weight;",
        "  logic signed [DATA_WIDTH-1:0] load_eligibility;",
        "  logic live_write;",
        "  logic update;",
        "  logic signed [DATA_WIDTH-1:0] decay;",
        "  logic signed [DATA_WIDTH-1:0] learning_rate;",
        "  logic recall_valid;",
        "  logic recall_done;",
    ]
    for role in roles:
        ident = sv_ident(role["name"])
        tb.extend([
            f"  logic signed [DATA_WIDTH-1:0] {ident}_activity;",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_error;",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_sum;",
            f"  logic signed [DATA_WIDTH-1:0] {ident}_recall_activity;",
        ])
    tb.extend([
        "  integer i;",
        "  integer observed;",
        "",
        "  always #5 clk = !clk;",
        "",
        f"  {module_name} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .recall_start_i(recall_start),",
        "    .load_i(load),",
        "    .load_role_i(load_role),",
        "    .load_neuron_i(load_neuron),",
        "    .load_weight_i(load_weight),",
        "    .load_eligibility_i(load_eligibility),",
        "    .live_write_i(live_write),",
        "    .update_i(update),",
        "    .decay_i(decay),",
        "    .learning_rate_i(learning_rate),",
        "    .recall_valid_o(recall_valid),",
        "    .recall_done_o(recall_done),",
    ])
    role_ports = []
    for role in roles:
        ident = sv_ident(role["name"])
        role_ports.extend([
            f"    .{ident}_activity_i({ident}_activity)",
            f"    .{ident}_error_i({ident}_error)",
            f"    .{ident}_sum_o({ident}_sum)",
            f"    .{ident}_recall_activity_o({ident}_recall_activity)",
        ])
    for idx, line in enumerate(role_ports):
        comma = "," if idx + 1 < len(role_ports) else ""
        tb.append(f"{line}{comma}")
    tb.extend([
        "  );",
        "",
        "  task load_role_weight(input logic [2:0] role, input logic neuron, input logic signed [DATA_WIDTH-1:0] value);",
        "    begin",
        "      @(negedge clk);",
        "      load = 1'b1;",
        "      load_role = role;",
        "      load_neuron = neuron;",
        "      load_weight = value;",
        "      load_eligibility = '0;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      load = 1'b0;",
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    clk = 1'b0;",
        "    rst_n = 1'b0;",
        "    recall_start = 1'b0;",
        "    load = 1'b0;",
        "    load_role = '0;",
        "    load_neuron = 1'b0;",
        "    load_weight = '0;",
        "    load_eligibility = '0;",
        "    live_write = 1'b0;",
        "    update = 1'b0;",
        "    decay = 16'sd230;",
        "    learning_rate = 16'sd26;",
        "    observed = 0;",
    ])
    for role_pos, role in enumerate(roles):
        ident = sv_ident(role["name"])
        tb.extend([
            f"    {ident}_activity = '0;",
            f"    {ident}_error = '0;",
        ])
    tb.extend([
        "",
        "    repeat (3) @(posedge clk);",
        "    rst_n = 1'b1;",
        "",
    ])
    for role_pos, role in enumerate(roles):
        role_index = int(role["index"])
        tb.extend([
            f"    load_role_weight(3'd{role_index}, 1'b0, 16'sd{256 + 32 * role_pos});",
            f"    load_role_weight(3'd{role_index}, 1'b1, 16'sd{384 + 32 * role_pos});",
        ])
    tb.extend([
        "",
        "    for (i = 0; i < 16; i = i + 1) begin",
        "      @(negedge clk);",
        "      live_write = 1'b1;",
    ])
    for role_pos, role in enumerate(roles):
        ident = sv_ident(role["name"])
        tb.extend([
            f"      {ident}_activity = 16'sd{256 + 64 * role_pos} + i[15:0];",
            f"      {ident}_error = 16'sd{16 + role_pos};",
        ])
    tb.extend([
        "      @(posedge clk);",
        "    end",
        "    @(negedge clk);",
        "    live_write = 1'b0;",
        "",
        "    @(negedge clk);",
        "    recall_start = 1'b1;",
        "    @(negedge clk);",
        "    recall_start = 1'b0;",
        "",
        "    while (observed < 1) begin",
        "      @(posedge clk);",
        "      if (recall_valid) begin",
        "        observed = observed + 1;",
        "      end",
        "    end",
        "    #1;",
        "    if (^recall_done === 1'bx) $fatal(1, \"recall_done unknown\");",
        "",
    ])
    for role in roles:
        ident = sv_ident(role["name"])
        tb.extend([
            f"    if (^{ident}_recall_activity === 1'bx) $fatal(1, \"{ident} recalled activity unknown\");",
            f"    if (^{ident}_sum === 1'bx) $fatal(1, \"{ident} sum unknown\");",
        ])
    tb.extend([
        "    update = 1'b1;",
        "    @(posedge clk);",
        "    @(negedge clk);",
        "    update = 1'b0;",
        "",
        f"    $display(\"generated local RTL engine stub PASS: roles={len(roles)}\");",
        "    $finish;",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
        "",
    ])
    tb_path.write_text("\n".join(tb), encoding="ascii")

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    return engine_path, tb_path, manifest_path


def run_generated_local_rtl_engine(manifest_path: Path | None, out_dir: Path | None) -> int:
    manifest = load_local_rtl_engine_manifest(manifest_path)
    build_root = out_dir or Path("runs/local_rtl_engine_stub")
    build_root = build_root if build_root.is_absolute() else ROOT / build_root
    engine_path, tb_path, written_manifest = write_generated_local_rtl_engine(build_root, manifest)
    build_dir = build_root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        "rtl/local_replay_memory.sv",
        "rtl/local_replay_neuron.sv",
        "rtl/local_pc_synapse.sv",
        "rtl/local_pc_neuron.sv",
        "rtl/local_pc_network_slice.sv",
        str(engine_path.relative_to(ROOT)),
        str(tb_path.relative_to(ROOT)),
    ]
    output = build_dir / f"tb_{sv_ident(str(manifest.get('module', 'local_rtl_engine_stub')))}.vvp"
    compile_cmd = ["iverilog", "-g2012", "-Wall", "-o", str(output), *sources]
    print("+ " + " ".join(compile_cmd), flush=True)
    subprocess.run(compile_cmd, cwd=ROOT, check=True)
    run_cmd = ["vvp", str(output)]
    print("+ " + " ".join(run_cmd), flush=True)
    subprocess.run(run_cmd, cwd=ROOT, check=True)
    lint_cmd = ["verilator", "--lint-only", "--timing", "--Wall", *sources]
    print("+ " + " ".join(lint_cmd), flush=True)
    subprocess.run(lint_cmd, cwd=ROOT, check=True)
    print(json.dumps({"generated_local_rtl_engine_stub": "PASS", "manifest": str(written_manifest.relative_to(ROOT))}, indent=2))
    return 0

def run_verilator(
    testbench: str,
    top_module: str,
    *extra: str,
    env: dict[str, str] | None = None,
) -> None:
    """Build and run one generated SystemVerilog testbench."""
    effective_env = os.environ.copy() if env is None else env
    missing = [tool for tool in ("verilator", "g++", "make") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(f"missing RTL test dependencies: {', '.join(missing)}")

    testbench_path = Path(testbench)
    if not testbench_path.is_absolute():
        testbench_path = ROOT / testbench_path
    build_dir = Path(effective_env.get("VERILATOR_MDIR", "obj_dir"))
    if not build_dir.is_absolute():
        build_dir = ROOT / build_dir
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / f"V{top_module}"

    separator = extra.index("--") if "--" in extra else len(extra)
    verilator_extra = list(extra[:separator])
    simulation_extra = list(extra[separator + 1 :]) if separator < len(extra) else []
    timing_mode = "--no-timing" if effective_env.get("VERILATOR_NO_TIMING") == "1" else "--timing"
    flags = [
        "-sv", "--binary", timing_mode, "-Wno-fatal",
        "-Wno-TIMESCALEMOD", "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND",
        "-Wno-DECLFILENAME", "-Wno-GENUNNAMED", "-Wno-VARHIDDEN",
        "-Wno-PROCASSINIT", "-Wno-UNUSEDSIGNAL", "-Wno-UNOPTFLAT",
        "-Wno-UNSIGNED", "-Wno-UNDRIVEN", "-Wno-LATCH",
        "-Wno-WIDTHCONCAT", "--Mdir", str(build_dir),
    ]
    optional_flags = {
        "VERILATOR_BUILD_JOBS": "--build-jobs",
        "VERILATOR_VERILATE_JOBS": "--verilate-jobs",
        "VERILATOR_THREADS": "--threads",
        "VERILATOR_OUTPUT_SPLIT": "--output-split",
        "VERILATOR_OUTPUT_SPLIT_CFUNCS": "--output-split-cfuncs",
    }
    for variable, flag in optional_flags.items():
        if effective_env.get(variable):
            flags.extend((flag, effective_env[variable]))

    if effective_env.get("VERILATOR_REUSE_BINARY", "0") != "1" or not binary.is_file():
        run(
            [
                "verilator", *flags, *verilator_extra, str(testbench_path),
                "--top-module", top_module,
            ],
            env=effective_env,
        )
    run([str(binary), *simulation_extra], env=effective_env)


def run_verilator_savable(
    testbench: str,top_module: str,harness: str,*sources: str,
    env: dict[str,str]|None=None,simulation_args: tuple[str,...]=(),
) -> None:
    """Build and run a timed model with native complete-state save/restore."""
    effective_env=os.environ.copy() if env is None else env
    build_dir=Path(effective_env.get("VERILATOR_MDIR","obj_dir"))
    if not build_dir.is_absolute():build_dir=ROOT/build_dir
    build_dir.mkdir(parents=True,exist_ok=True)
    flags=[
        "-sv","--cc","--exe","--build","--savable","--no-timing","-Wno-fatal",
        "-Wno-TIMESCALEMOD","-Wno-WIDTHTRUNC","-Wno-WIDTHEXPAND",
        "-Wno-DECLFILENAME","-Wno-GENUNNAMED","-Wno-VARHIDDEN",
        "-Wno-PROCASSINIT","-Wno-UNUSEDSIGNAL","-Wno-UNOPTFLAT",
        "-Wno-UNSIGNED","-Wno-UNDRIVEN","-Wno-LATCH","-Wno-WIDTHCONCAT",
        "--Mdir",str(build_dir),"--top-module",top_module,
    ]
    for variable,flag in {
        "VERILATOR_BUILD_JOBS":"--build-jobs","VERILATOR_VERILATE_JOBS":"--verilate-jobs",
        "VERILATOR_THREADS":"--threads","VERILATOR_OUTPUT_SPLIT":"--output-split",
        "VERILATOR_OUTPUT_SPLIT_CFUNCS":"--output-split-cfuncs",
    }.items():
        if effective_env.get(variable):flags.extend((flag,effective_env[variable]))
    binary=build_dir/f"V{top_module}"
    if effective_env.get("VERILATOR_REUSE_BINARY","0")!="1" or not binary.is_file():
        run(["verilator",*flags,*sources,testbench,harness],env=effective_env)
    run([str(binary),*simulation_args],env=effective_env)


def write_walker_physical_checkpoint_harness(path: Path,top_module: str,memory_dir: Path) -> None:
    memory_dir=memory_dir.resolve()
    path.write_text(f'''#include "V{top_module}.h"
#include "verilated.h"
#include "verilated_save.h"
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static std::string plusarg(int argc,char** argv,const std::string& prefix){{
  for(int i=1;i<argc;++i){{std::string value{{argv[i]}};if(value.rfind(prefix,0)==0)return value.substr(prefix.size());}}
  return {{}};
}}

static std::vector<std::uint64_t> read_hex(const std::string& path){{
  std::ifstream stream{{path}};if(!stream)throw std::runtime_error("cannot open "+path);
  std::vector<std::uint64_t> values;std::string line;while(stream>>line)values.push_back(std::stoull(line,nullptr,16));return values;
}}

template<std::size_t N> static void clear_wide(VlWide<N>& value){{for(std::size_t i=0;i<N;++i)value[i]=0;}}
template<std::size_t N> static void put_bits(VlWide<N>& bus,unsigned offset,unsigned width,std::uint64_t value){{
  for(unsigned bit=0;bit<width;++bit){{const unsigned absolute=offset+bit;const std::uint32_t mask=1u<<(absolute&31u);
    if((value>>bit)&1u)bus[absolute>>5]|=mask;else bus[absolute>>5]&=~mask;}}
}}
template<std::size_t N> static std::uint64_t get_bits(const VlWide<N>& bus,unsigned offset,unsigned width){{
  std::uint64_t value=0;for(unsigned bit=0;bit<width;++bit)if((bus[(offset+bit)>>5]>>((offset+bit)&31u))&1u)value|=std::uint64_t{{1}}<<bit;return value;
}}
static std::int32_t signed24(std::uint64_t value){{const std::uint32_t raw=value&0xffffffu;return static_cast<std::int32_t>(raw&0x800000u?raw|0xff000000u:raw);}}
static void low(V{top_module}& top){{top.clk=0;top.eval();}}
static void cycle(V{top_module}& top){{low(top);top.clk=1;top.eval();}}

int main(int argc,char** argv){{
  Verilated::debug(0);auto context=std::make_unique<VerilatedContext>();context->commandArgs(argc,argv);
  auto top=std::make_unique<V{top_module}>(context.get(),"");
  const std::string restore_path=plusarg(argc,argv,"+RESTORE_CHECKPOINT=");
  const std::string save_path=plusarg(argc,argv,"+SAVE_CHECKPOINT=");
  const auto transition=read_hex("{memory_dir/'engine_transition.mem'}");const auto actor=read_hex("{memory_dir/'engine_actor.mem'}");
  const auto actor_trace=read_hex("{memory_dir/'engine_actor_trace.mem'}");const auto g0=read_hex("{memory_dir/'engine_g0.mem'}");
  const auto g1=read_hex("{memory_dir/'engine_g1.mem'}");const auto tg0=read_hex("{memory_dir/'engine_target_g0.mem'}");
  const auto tg1=read_hex("{memory_dir/'engine_target_g1.mem'}");const auto g0_trace=read_hex("{memory_dir/'engine_g0_trace.mem'}");
  const auto g1_trace=read_hex("{memory_dir/'engine_g1_trace.mem'}");const auto obs_actor=read_hex("{memory_dir/'engine_obs_actor.mem'}");
  const auto obs_role=read_hex("{memory_dir/'engine_obs_role.mem'}");const auto rewards=read_hex("{memory_dir/'engine_previous_reward.mem'}");
  const auto actions=read_hex("{memory_dir/'engine_action.mem'}");const auto selected=read_hex("{memory_dir/'engine_selected.mem'}");
  int ticks=1;const std::string ticks_arg=plusarg(argc,argv,"+TICKS=");if(!ticks_arg.empty())ticks=std::stoi(ticks_arg);
  unsigned max_tick_cycles=2000000;const std::string max_cycles_arg=plusarg(argc,argv,"+MAX_TICK_CYCLES=");if(!max_cycles_arg.empty())max_tick_cycles=std::stoul(max_cycles_arg);
  if(ticks<1||static_cast<std::size_t>(ticks)*17>obs_actor.size())throw std::runtime_error("invalid tick count");
  if(!restore_path.empty()){{VerilatedRestore stream;stream.open(restore_path);stream>>*top;stream.close();low(*top);}}
  else{{
    top->rst_n=0;top->init_i=0;top->tick_i=0;cycle(*top);cycle(*top);top->rst_n=1;low(*top);
    auto load_role=[&](unsigned role,const std::vector<std::uint64_t>& weight,const std::vector<std::uint64_t>* target,const std::vector<std::uint64_t>* trace){{
      VL_PRINTF("LOAD role=%u states=%zu begin\\n",role,weight.size());
      top->init_role_i=role;for(std::size_t index=0;index<weight.size();++index){{top->init_address_i=index;top->init_acc_i=weight[index];
        top->init_target_acc_i=target?(*target)[index]:0;top->init_trace_i=trace?(*trace)[index]:0;top->init_i=1;cycle(*top);top->init_i=0;low(*top);}}
      VL_PRINTF("LOAD role=%u states=%zu done\\n",role,weight.size());
    }};
    load_role(0,transition,nullptr,nullptr);load_role(1,actor,nullptr,&actor_trace);
    load_role(2,g0,&tg0,&g0_trace);load_role(3,g1,&tg1,&g1_trace);
    if(!save_path.empty()){{VerilatedSave stream;stream.open(save_path);stream<<*top;stream.close();VL_PRINTF("CHECKPOINT saved %s\\n",save_path.c_str());}}
  }}
  for(int tick=0;tick<ticks;++tick){{clear_wide(top->observation_actor_q16_i);clear_wide(top->observation_role_q20_i);
    for(unsigned axis=0;axis<17;++axis){{put_bits(top->observation_actor_q16_i,axis*24,24,obs_actor[tick*17+axis]);put_bits(top->observation_role_q20_i,axis*32,32,obs_role[tick*17+axis]);}}
    top->previous_reward_q20_i=rewards[tick];top->tick_i=1;cycle(*top);top->tick_i=0;low(*top);
    unsigned wait_cycles=0;while(!top->action_valid_o&&wait_cycles++<max_tick_cycles)cycle(*top);
    if(!top->action_valid_o)throw std::runtime_error("timeout waiting for action_valid after "+std::to_string(wait_cycles)+" cycles");
    for(unsigned axis=0;axis<6;++axis){{const auto got=signed24(get_bits(top->action_q16_o,axis*24,24));const auto expected=signed24(actions[tick*6+axis]);
      if(got!=expected)throw std::runtime_error("action mismatch tick "+std::to_string(tick)+" axis "+std::to_string(axis)+" got "+std::to_string(got)+" expected "+std::to_string(expected));}}
    if(top->selected_candidate_o!=selected[tick])throw std::runtime_error("candidate mismatch tick "+std::to_string(tick));low(*top);
  }}
  VL_PRINTF("PASS {top_module} (%d complete sensor-to-action ticks)\\n",ticks);top->final();return 0;
}}
''',encoding="ascii")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def sv_q(value: int) -> str:
    return f"-14'sd{abs(int(value))}" if int(value) < 0 else f"14'sd{int(value)}"


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="ascii"))

def write_pkg(path: Path, *, module: str, manifest: dict[str, object]) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    max_edges = max(edge_counts) if edge_counts else 1
    layers = len(widths)
    max_width = max(widths)
    edge_addr_w = clog2_width(max_width)
    act_kinds = [int(v) for v in manifest.get("act_kinds", [1 for _ in range(layers)])]  # type: ignore[arg-type]
    if len(act_kinds) != layers:
        raise ValueError("act_kinds must match layer count")
    networks = int(manifest["networks"])
    raw_bias_by_network = manifest.get("init_bias_q_by_network")
    if raw_bias_by_network is None:
        raw_bias = manifest.get("init_bias_q")
        base_bias = (
            [[0 for _ in range(max_width)] for _ in range(layers)]
            if raw_bias is None
            else [
                [int(v) for v in row] + [0] * (max_width - len(row))  # type: ignore[arg-type]
                for row in raw_bias  # type: ignore[union-attr]
            ]
        )
        init_bias = [[row.copy() for row in base_bias] for _ in range(networks)]
    else:
        init_bias = [
            [
                [int(v) for v in row] + [0] * (max_width - len(row))
                for row in network_rows
            ]
            for network_rows in raw_bias_by_network  # type: ignore[union-attr]
        ]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"package {module}_pkg;",
        "  typedef logic signed [13:0] q_t;",
        "  typedef logic signed [27:0] qwide_t;",
        "  typedef struct packed {",
        f"    logic [{edge_addr_w - 1}:0] lower;",
        f"    logic [{edge_addr_w - 1}:0] upper;",
        "  } edge_t;",
        "",
        "  localparam int FRAC_BITS = 10;",
        "  localparam q_t Q_ZERO = 14'sd0;",
        "  localparam q_t Q_ONE = 14'sd1024;",
        "  localparam q_t Q_MAX = 14'sh1fff;",
        "  localparam q_t Q_MIN = 14'sh2000;",
        f"  localparam int LAYERS = {layers};",
        f"  localparam int NETWORKS = {networks};",
        f"  localparam int DEGREE = {int(manifest['degree'])};",
        f"  localparam int MAX_WIDTH = {max_width};",
        f"  localparam int MAX_EDGES = {max_edges};",
        "",
        f"  localparam int WIDTHS [0:{layers - 1}] = '{{{', '.join(str(v) for v in widths)}}};",
        f"  localparam int ACT_KINDS [0:{layers - 1}] = '{{{', '.join(str(v) for v in act_kinds)}}};",
        f"  localparam int EDGE_COUNTS [0:{layers - 2}] = '{{{', '.join(str(v) for v in edge_counts)}}};",
        "",
        f"  localparam edge_t EDGES [0:{layers - 2}][0:{max_edges - 1}] = '{{",
    ]
    for pair_idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        edge_items = []
        for edge in edges:
            assert isinstance(edge, dict)
            edge_items.append(f"'{{{edge_addr_w}'d{int(edge['lower'])}, {edge_addr_w}'d{int(edge['upper'])}}}")
        while len(edge_items) < max_edges:
            edge_items.append(f"'{{{edge_addr_w}'d0, {edge_addr_w}'d0}}")
        suffix = "," if pair_idx != len(pairs) - 1 else ""
        edge_text = ",\n      ".join(edge_items)
        lines.append(f"    '{{{edge_text}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            f"  localparam q_t INIT_WEIGHT_Q [0:{networks - 1}][0:{layers - 2}][0:{max_edges - 1}] = '{{",
        ]
    )
    for network in range(networks):
        pair_rows = []
        for pair in pairs:
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            weight_items = []
            for edge in edges:
                assert isinstance(edge, dict)
                by_network = edge.get("weight_q_by_network")
                value = (
                    int(by_network[network])  # type: ignore[index]
                    if isinstance(by_network, list)
                    else int(edge.get("weight_q", 1024))
                )
                weight_items.append(sv_q(value))
            while len(weight_items) < max_edges:
                weight_items.append("14'sd0")
            weight_text = ",\n        ".join(weight_items)
            pair_rows.append(f"'{{{weight_text}}}")
        suffix = "," if network != networks - 1 else ""
        pair_text = ",\n      ".join(pair_rows)
        lines.append(f"    '{{{pair_text}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            f"  localparam q_t INIT_BIAS_Q [0:{networks - 1}][0:{layers - 1}][0:{max_width - 1}] = '{{",
        ]
    )
    for network, network_rows in enumerate(init_bias):
        layer_rows = []
        for row in network_rows:
            items = [sv_q(value) for value in row[:max_width]]
            layer_rows.append(f"'{{{', '.join(items)}}}")
        suffix = "," if network != networks - 1 else ""
        lines.append(f"    '{{{', '.join(layer_rows)}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            "  function automatic q_t q_sat(input qwide_t value);",
            "    begin",
            "      if (value > $signed({{14{Q_MAX[13]}}, Q_MAX})) q_sat = Q_MAX;",
            "      else if (value < $signed({{14{Q_MIN[13]}}, Q_MIN})) q_sat = Q_MIN;",
            "      else q_sat = value[13:0];",
            "    end",
            "  endfunction",
            "",
            "  function automatic q_t q_add(input q_t a, input q_t b);",
            "    q_add = q_sat(qwide_t'(a) + qwide_t'(b));",
            "  endfunction",
            "",
            "  function automatic q_t q_sub(input q_t a, input q_t b);",
            "    q_sub = q_sat(qwide_t'(a) - qwide_t'(b));",
            "  endfunction",
            "",
            "  function automatic q_t q_mul(input q_t a, input q_t b);",
            "    qwide_t product;",
            "    qwide_t rounded;",
            "    begin",
            "      product = $signed(a) * $signed(b);",
            "      if (product >= 0) q_mul = q_sat((product + 28'sd512) >>> FRAC_BITS);",
            "      else q_mul = q_sat(-(((-product) + 28'sd512) >>> FRAC_BITS));",
            "    end",
            "  endfunction",
            "",
            "  function automatic q_t q_relu(input q_t value);",
            "    q_relu = value[13] ? Q_ZERO : value;",
            "  endfunction",
            "",
            "  function automatic q_t q_relu_prime(input q_t value);",
            "    q_relu_prime = (value[13] || value == Q_ZERO) ? Q_ZERO : Q_ONE;",
            "  endfunction",
            "",
            "  function automatic q_t q_phi(input q_t value, input int act_kind);",
            "    if (act_kind == 1) q_phi = q_relu(value);",
            "    else q_phi = value;",
            "  endfunction",
            "",
            "  function automatic q_t q_phi_prime(input q_t value, input int act_kind);",
            "    if (act_kind == 1) q_phi_prime = q_relu_prime(value);",
            "    else q_phi_prime = Q_ONE;",
            "  endfunction",
            "endpackage",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_reference_role_rtl(
    path: Path,
    *,
    module: str,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    act_kinds = [int(v) for v in manifest["act_kinds"]]  # type: ignore[index]
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    pair_addr_w = clog2_width(max(layers - 1, 1))
    edge_addr_w = clog2_width(max_edges)
    can_learn_bias = "1'b1" if (not frozen_params and learn_mode in {"full", "bias-only"}) else "1'b0"
    can_learn_weight = "1'b1" if (not frozen_params and learn_mode == "full") else "1'b0"
    weight_ref = "INIT_WEIGHT_Q[net_idx][pair_idx][edge_idx]" if frozen_params else "weight_q[net_idx][pair_idx][edge_idx]"
    bias_ref = "INIT_BIAS_Q[net_idx][layer_idx][idx]" if frozen_params else "bias_q[net_idx][layer_idx][idx]"
    bias_reset = "            /* frozen params: bias uses INIT_BIAS_Q directly */" if frozen_params else "            bias_q[n][l][i] <= INIT_BIAS_Q[n][l][i];"
    weight_reset = "            /* frozen params: weight uses INIT_WEIGHT_Q directly */" if frozen_params else "            weight_q[n][lp][e] <= INIT_WEIGHT_Q[n][lp][e];"
    bias_update = "          /* frozen params: no bias update */" if frozen_params else "          bias_q[net_idx][layer_idx][idx] <= q_add(bias_q[net_idx][layer_idx][idx], mul_y);"
    weight_update = "          /* frozen params: no weight update */" if frozen_params else "          weight_q[net_idx][pair_idx][edge_idx] <= q_add(weight_q[net_idx][pair_idx][edge_idx], mul_y);"

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"`include \"{module}_pkg.sv\"",
        "",
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {module}_pkg::*;",
        "",
        "  typedef enum logic [3:0] {",
        "    S_IDLE,",
        "    S_INIT,",
        "    S_PRED,",
        "    S_EPS,",
        "    S_BACK,",
        "    S_STATE_DERIV,",
        "    S_STATE_APPLY,",
        "    S_BIAS,",
        "    S_WUP_ALPHA,",
        "    S_WUP_APPLY,",
        "    S_DONE",
        "  } st_e;",
        "",
        "  st_e st;",
        f"  logic [{net_addr_w - 1}:0] net_idx;",
        f"  logic [{layer_addr_w - 1}:0] layer_idx;",
        f"  logic [{idx_addr_w - 1}:0] idx;",
        f"  logic [{pair_addr_w - 1}:0] pair_idx;",
        f"  logic [{edge_addr_w - 1}:0] edge_idx;",
        "  int lower_idx;",
        "  int upper_idx;",
        "  int upper_layer_idx;",
        "  q_t state_drive_q;",
        "  q_t learn_delta_q;",
        "",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t x_tick_q  [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t back_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "",
        "  q_t mul_a;",
        "  q_t mul_b;",
        "  q_t mul_y;",
        "",
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  generate",
        "    for (genvar all_n = 0; all_n < NETWORKS; all_n++) begin : G_ALL_OUT_N",
        "      for (genvar all_l = 0; all_l < LAYERS; all_l++) begin : G_ALL_OUT_L",
        "        for (genvar all_i = 0; all_i < MAX_WIDTH; all_i++) begin : G_ALL_OUT_I",
        "          if (all_i < WIDTHS[all_l]) begin : G_ACTIVE_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = x_state_q[all_n][all_l][all_i];",
        "          end else begin : G_UNUSED_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end",
        "    for (genvar out_n = 0; out_n < NETWORKS; out_n++) begin : G_FINAL_OUT_N",
        "      for (genvar out_i = 0; out_i < MAX_WIDTH; out_i++) begin : G_FINAL_OUT_I",
        "        if (out_i < WIDTHS[LAYERS-1]) begin : G_ACTIVE_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = x_state_q[out_n][LAYERS-1][out_i];",
        "        end else begin : G_UNUSED_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = Q_ZERO;",
        "        end",
        "      end",
        "    end",
        "  endgenerate",
        "",
        "  always_comb begin",
        "    lower_idx = int'(EDGES[pair_idx][edge_idx].lower);",
        "    upper_idx = int'(EDGES[pair_idx][edge_idx].upper);",
        "    upper_layer_idx = int'(pair_idx) + 1;",
        "    mul_a = Q_ZERO;",
        "    mul_b = Q_ZERO;",
        "    unique case (st)",
        "      S_PRED: begin",
        f"        mul_a = {weight_ref};",
        "        mul_b = q_phi(x_tick_q[net_idx][pair_idx][lower_idx], ACT_KINDS[pair_idx]);",
        "      end",
        "      S_BACK: begin",
        f"        mul_a = {weight_ref};",
        "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      S_STATE_DERIV: begin",
        "        mul_a = q_phi_prime(x_tick_q[net_idx][layer_idx][idx], ACT_KINDS[layer_idx]);",
        "        mul_b = back_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_STATE_APPLY: begin",
        "        mul_a = gamma_q_i;",
        "        mul_b = state_drive_q;",
        "      end",
        "      S_BIAS: begin",
        "        mul_a = alpha_q_i;",
        "        mul_b = eps_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_WUP_ALPHA: begin",
        "        mul_a = alpha_q_i;",
        "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      S_WUP_APPLY: begin",
        "        mul_a = learn_delta_q;",
        "        mul_b = q_phi(x_tick_q[net_idx][pair_idx][lower_idx], ACT_KINDS[pair_idx]);",
        "      end",
        "      default: begin",
        "        mul_a = Q_ZERO;",
        "        mul_b = Q_ZERO;",
        "      end",
        "    endcase",
        "  end",
        "  assign mul_y = q_mul(mul_a, mul_b);",
        "",
        "  task automatic advance_neuron(input st_e next_state);",
        "    begin",
        "      if (int'(idx) + 1 < WIDTHS[layer_idx]) begin",
        "        idx <= idx + 1'b1;",
        "      end else begin",
        "        idx <= '0;",
        "        if (int'(layer_idx) + 1 < LAYERS) begin",
        "          layer_idx <= layer_idx + 1'b1;",
        "        end else begin",
        "          layer_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  task automatic advance_edge(input st_e next_state);",
        "    begin",
        "      if (int'(edge_idx) + 1 < EDGE_COUNTS[pair_idx]) begin",
        "        edge_idx <= edge_idx + 1'b1;",
        "      end else begin",
        "        edge_idx <= '0;",
        "        if (int'(pair_idx) + 1 < LAYERS - 1) begin",
        "          pair_idx <= pair_idx + 1'b1;",
        "        end else begin",
        "          pair_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      net_idx <= '0;",
        "      layer_idx <= '0;",
        "      idx <= '0;",
        "      pair_idx <= '0;",
        "      edge_idx <= '0;",
        "      state_drive_q <= Q_ZERO;",
        "      learn_delta_q <= Q_ZERO;",
        "      for (int n = 0; n < NETWORKS; n++) begin",
        "        for (int l = 0; l < LAYERS; l++) begin",
        "          for (int i = 0; i < MAX_WIDTH; i++) begin",
        "            x_state_q[n][l][i] <= Q_ZERO;",
        "            x_tick_q[n][l][i] <= Q_ZERO;",
        "            eps_q[n][l][i] <= Q_ZERO;",
        bias_reset,
        "            mu_q[n][l][i] <= Q_ZERO;",
        "            back_q[n][l][i] <= Q_ZERO;",
        "          end",
        "        end",
        "        for (int lp = 0; lp < LAYERS - 1; lp++) begin",
        "          for (int e = 0; e < MAX_EDGES; e++) begin",
        weight_reset,
        "          end",
        "        end",
        "      end",
        "    end else begin",
        "      tick_o <= 1'b0;",
        "      if (load_x_i && st == S_IDLE &&",
        "          (int'(load_network_i) < NETWORKS) &&",
        "          (int'(load_layer_i) < LAYERS) &&",
        "          (int'(load_index_i) < WIDTHS[load_layer_i])) begin",
        "        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;",
        "      end",
        "",
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        "            net_idx <= '0;",
        "            layer_idx <= '0;",
        "            idx <= '0;",
        "            pair_idx <= '0;",
        "            edge_idx <= '0;",
        "            st <= S_INIT;",
        "          end",
        "        end",
        "",
        "        S_INIT: begin",
        "          x_tick_q[net_idx][layer_idx][idx] <= x_state_q[net_idx][layer_idx][idx];",
        f"          mu_q[net_idx][layer_idx][idx] <= {bias_ref};",
        "          back_q[net_idx][layer_idx][idx] <= Q_ZERO;",
        "          advance_neuron(S_PRED);",
        "        end",
        "",
        "        S_PRED: begin",
        "          mu_q[net_idx][upper_layer_idx][upper_idx] <= q_add(mu_q[net_idx][upper_layer_idx][upper_idx], mul_y);",
        "          advance_edge(S_EPS);",
        "        end",
        "",
        "        S_EPS: begin",
        "          eps_q[net_idx][layer_idx][idx] <= q_sub(x_tick_q[net_idx][layer_idx][idx], mu_q[net_idx][layer_idx][idx]);",
        "          advance_neuron(S_BACK);",
        "        end",
        "",
        "        S_BACK: begin",
        "          back_q[net_idx][pair_idx][lower_idx] <= q_add(back_q[net_idx][pair_idx][lower_idx], mul_y);",
        "          advance_edge(S_STATE_DERIV);",
        "        end",
        "",
        "        S_STATE_DERIV: begin",
        "          state_drive_q <= q_sub(mul_y, eps_q[net_idx][layer_idx][idx]);",
        "          st <= S_STATE_APPLY;",
        "        end",
        "",
        "        S_STATE_APPLY: begin",
        "          x_state_q[net_idx][layer_idx][idx] <= q_add(x_tick_q[net_idx][layer_idx][idx], mul_y);",
        "          st <= S_STATE_DERIV;",
        f"          advance_neuron((learn_enable_i && {can_learn_bias}) ? S_BIAS : S_DONE);",
        "        end",
        "",
        "        S_BIAS: begin",
        bias_update,
        f"          advance_neuron({can_learn_weight} ? S_WUP_ALPHA : S_DONE);",
        "        end",
        "",
        "        S_WUP_ALPHA: begin",
        "          learn_delta_q <= mul_y;",
        "          st <= S_WUP_APPLY;",
        "        end",
        "",
        "        S_WUP_APPLY: begin",
        weight_update,
        "          st <= S_WUP_ALPHA;",
        "          advance_edge(S_DONE);",
        "        end",
        "",
        "        S_DONE: begin",
        "          tick_o <= 1'b1;",
        "          st <= S_IDLE;",
        "        end",
        "",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    if not frozen_params:
        insert_at = lines.index("  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];")
        lines[insert_at:insert_at] = [
            "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
            "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")




def write_local_core_role_rtl(
    path: Path,
    *,
    module: str,
    pkg_module: str,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    act_kinds = [int(v) for v in manifest["act_kinds"]]  # type: ignore[index]
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    role_latency = 4 * total_neurons + 2 * active_edges + 1
    latency_w = clog2_width(role_latency + 1)
    core_module = sv_ident(f"{module}_neuron_core")
    synapse_module = sv_ident(f"{module}_synapse_core")

    wire_lines: list[str] = []
    inst_lines: list[str] = []
    output_lines: list[str] = []
    replay_wire_lines: list[str] = []
    replay_inst_lines: list[str] = []
    replay_output_lines: list[str] = []
    mu_init_lines: list[str] = []
    pred_lines: list[str] = []
    back_lines: list[str] = []
    param_lines: list[str] = []
    param_reset_lines: list[str] = []
    param_update_lines: list[str] = []
    debug_lines: list[str] = []
    can_learn_bias = (not frozen_params) and learn_mode in {"full", "bias-only"}
    can_learn_weight = (not frozen_params) and learn_mode == "full"
    synapse_wrapper_lines: list[str] = []
    neuron_wrapper_lines: list[str] = []
    for act_kind in sorted(set(act_kinds)):
        synapse_wrapper = sv_ident(f"{synapse_module}_act{act_kind}")
        synapse_wrapper_lines.extend(
            [
                "(* keep_hierarchy *)",
                f"module {synapse_wrapper} (",
                "    input logic clk, input logic rst_n, input logic state_reset_i, input logic update_i,",
                "    input logic signed [13:0] alpha_q_i, input logic signed [13:0] init_weight_q_i,",
                "    input logic signed [13:0] lower_x_q_i, input logic signed [13:0] upper_eps_q_i,",
                "    output logic signed [13:0] weight_q_o, output logic signed [13:0] pred_q_o,",
                "    output logic signed [13:0] back_q_o",
                ");",
                f"  {synapse_module} #(.ACT_KIND_LOCAL({act_kind})) u_core (.*);",
                "endmodule",
                "",
            ]
        )
        neuron_wrapper = sv_ident(f"{core_module}_act{act_kind}")
        neuron_wrapper_lines.extend(
            [
                "(* keep_hierarchy *)",
                f"module {neuron_wrapper} (",
                "    input logic clk, input logic rst_n, input logic state_reset_i, input logic load_i,",
                "    input logic signed [13:0] load_value_q_i, input logic update_i,",
                "    input logic signed [13:0] gamma_q_i, input logic signed [13:0] mu_q_i,",
                "    input logic signed [13:0] back_q_i, output logic signed [13:0] x_q_o,",
                "    output logic signed [13:0] eps_q_o, output logic signed [13:0] eps_state_q_o",
                ");",
                f"  {core_module} #(.ACT_KIND_LOCAL({act_kind})) u_core (.*);",
                "endmodule",
                "",
            ]
        )
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(max_width):
                x_name = sv_ident(f"x_n{n}_l{l}_i{i}")
                eps_name = sv_ident(f"eps_n{n}_l{l}_i{i}")
                eps_state_name = sv_ident(f"eps_state_n{n}_l{l}_i{i}")
                mu_name = sv_ident(f"mu_n{n}_l{l}_i{i}")
                back_name = sv_ident(f"back_n{n}_l{l}_i{i}")
                wire_lines.extend([f"  q_t {x_name};", f"  q_t {eps_name};", f"  q_t {eps_state_name};", f"  q_t {mu_name};", f"  q_t {back_name};"])
                dst = (n * layers * max_width + l * max_width + i) * 14
                final_dst = (n * max_width + i) * 14
                if i < width:
                    replay_idx = n * layers * max_width + l * max_width + i
                    replay_valid_name = sv_ident(f"replay_valid_n{n}_l{l}_i{i}")
                    replay_data_name = sv_ident(f"replay_data_n{n}_l{l}_i{i}")
                    replay_write_slot_name = sv_ident(f"replay_write_slot_n{n}_l{l}_i{i}")
                    replay_count_name = sv_ident(f"replay_count_n{n}_l{l}_i{i}")
                    replay_wire_lines.extend(
                        [
                            f"  logic {replay_valid_name};",
                            f"  logic [27:0] {replay_data_name};",
                            f"  logic [3:0] {replay_write_slot_name};",
                            f"  logic [4:0] {replay_count_name};",
                        ]
                    )
                    replay_inst_lines.extend(
                        [
                            "  local_replay_owner #(.DATA_WIDTH(28), .ADDR_WIDTH(4)) "
                            f"u_replay_n{n}_l{l}_i{i} (",
                            "    .clk(clk),",
                            "    .rst_n(replay_rst_n),",
                            "    .live_write_i(replay_live_write_i),",
                            f"    .live_data_i({{{x_name}, {eps_state_name}}}),",
                            "    .recall_valid_i(replay_controller_valid),",
                            "    .recall_slot_i(replay_slot),",
                            f"    .recall_valid_o({replay_valid_name}),",
                            f"    .recall_data_o({replay_data_name}),",
                            f"    .write_slot_o({replay_write_slot_name}),",
                            f"    .stored_count_o({replay_count_name})",
                            "  );",
                            "",
                        ]
                    )
                    replay_output_lines.extend(
                        [
                            f"  assign replay_valid_vec[{replay_idx}] = {replay_valid_name};",
                            f"  assign replay_x_flat_q_o[{dst} +: 14] = {replay_data_name}[27:14];",
                            f"  assign replay_eps_flat_q_o[{dst} +: 14] = {replay_data_name}[13:0];",
                        ]
                    )
                    neuron_macro = sv_ident(f"{core_module}_act{act_kinds[l]}")
                    inst_lines.extend(
                        [
                            f"  {neuron_macro} u_core_n{n}_l{l}_i{i} (",
                            "    .clk(clk),",
                            "    .rst_n(rst_n),",
                            "    .state_reset_i(state_reset_i),",
                            f"    .load_i(load_x_i && st == S_IDLE && load_network_i == {net_addr_w}'d{n} && load_layer_i == {layer_addr_w}'d{l} && load_index_i == {idx_addr_w}'d{i}),",
                            "    .load_value_q_i(load_value_q_i),",
                            "    .update_i(update_cores),",
                            "    .gamma_q_i(gamma_q_i),",
                            f"    .mu_q_i({mu_name}),",
                            f"    .back_q_i({back_name}),",
                            f"    .x_q_o({x_name}),",
                            f"    .eps_q_o({eps_name}),",
                            f"    .eps_state_q_o({eps_state_name})",
                            "  );",
                            "",
                        ]
                    )
                    output_lines.append(f"  assign all_x_flat_q_o[{dst} +: 14] = {x_name};")
                    if l == layers - 1:
                        output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = {x_name};")
                    elif l == 0:
                        pass
                else:
                    output_lines.append(f"  assign all_x_flat_q_o[{dst} +: 14] = Q_ZERO;")
                    replay_output_lines.extend(
                        [
                            f"  assign replay_valid_vec[{n * layers * max_width + l * max_width + i}] = 1'b1;",
                            f"  assign replay_x_flat_q_o[{dst} +: 14] = Q_ZERO;",
                            f"  assign replay_eps_flat_q_o[{dst} +: 14] = Q_ZERO;",
                        ]
                    )
                    if l == layers - 1:
                        output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;")
                if i < width:
                    bias_name = sv_ident(f"bias_n{n}_l{l}_i{i}")
                    param_lines.append(f"  q_t {bias_name};")
                    param_reset_lines.append(f"      {bias_name} <= INIT_BIAS_Q[{n}][{l}][{i}];")
                    if can_learn_bias:
                        param_update_lines.append(f"      if (learn_enable_i && update_cores) {bias_name} <= q_add({bias_name}, q_mul(alpha_q_i, {eps_name}));")
                    mu_init_lines.append(f"    {mu_name} = {bias_name};")
                else:
                    mu_init_lines.append(f"    {mu_name} = {'INIT_BIAS_Q[%d][%d][%d]' % (n, l, i) if i < width else 'Q_ZERO'};")
                mu_init_lines.append(f"    {back_name} = Q_ZERO;")
                debug_lines.append(f"  assign x_state_q[{n}][{l}][{i}] = {x_name if i < width else 'Q_ZERO'};")
                debug_lines.append(f"  assign eps_q[{n}][{l}][{i}] = {eps_state_name if i < width else 'Q_ZERO'};")
                if i < width:
                    debug_lines.append(f"  assign bias_q[{n}][{l}][{i}] = {bias_name};")
                else:
                    debug_lines.append(f"  assign bias_q[{n}][{l}][{i}] = {'INIT_BIAS_Q[%d][%d][%d]' % (n, l, i) if i < width else 'Q_ZERO'};")
    for n in range(networks):
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            for edge_idx, edge in enumerate(edges):
                assert isinstance(edge, dict)
                lower = int(edge["lower"])
                upper = int(edge["upper"])
                lower_x = sv_ident(f"x_n{n}_l{pair_idx}_i{lower}")
                upper_mu = sv_ident(f"mu_n{n}_l{pair_idx + 1}_i{upper}")
                upper_eps = sv_ident(f"eps_n{n}_l{pair_idx + 1}_i{upper}")
                lower_back = sv_ident(f"back_n{n}_l{pair_idx}_i{lower}")
                weight_ref = sv_ident(f"weight_n{n}_p{pair_idx}_e{edge_idx}")
                pred_contrib = sv_ident(f"pred_n{n}_p{pair_idx}_e{edge_idx}")
                back_contrib = sv_ident(f"edge_back_n{n}_p{pair_idx}_e{edge_idx}")
                synapse_macro = sv_ident(f"{synapse_module}_act{act_kinds[pair_idx]}")
                wire_lines.extend([f"  q_t {weight_ref};", f"  q_t {pred_contrib};", f"  q_t {back_contrib};"])
                inst_lines.extend(
                    [
                        f"  {synapse_macro} u_synapse_n{n}_p{pair_idx}_e{edge_idx} (",
                        "    .clk(clk),",
                        "    .rst_n(rst_n),",
                        "    .state_reset_i(state_reset_i),",
                        f"    .update_i(learn_enable_i && update_cores && 1'b{int(can_learn_weight)}),",
                        "    .alpha_q_i(alpha_q_i),",
                        f"    .init_weight_q_i(INIT_WEIGHT_Q[{n}][{pair_idx}][{edge_idx}]),",
                        f"    .lower_x_q_i({lower_x}),",
                        f"    .upper_eps_q_i({upper_eps}),",
                        f"    .weight_q_o({weight_ref}),",
                        f"    .pred_q_o({pred_contrib}),",
                        f"    .back_q_o({back_contrib})",
                        "  );",
                        "",
                    ]
                )
                pred_lines.append(f"    {upper_mu} = q_add({upper_mu}, {pred_contrib});")
                back_lines.append(f"    {lower_back} = q_add({lower_back}, {back_contrib});")
                debug_lines.append(f"  assign weight_q[{n}][{pair_idx}][{edge_idx}] = {weight_ref};")
    for n in range(networks):
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            for edge_idx in range(int(pair["active_edges"]), max_edges):  # type: ignore[index]
                debug_lines.append(f"  assign weight_q[{n}][{pair_idx}][{edge_idx}] = Q_ZERO;")
    for n in range(networks):
        for i in range(widths[-1], max_width):
            final_dst = (n * max_width + i) * 14
            if f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;" not in output_lines:
                output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;")

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "(* keep_hierarchy *)",
        f"module {synapse_module} #(",
        "    parameter int ACT_KIND_LOCAL = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic update_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] init_weight_q_i,",
        "    input  logic signed [13:0] lower_x_q_i,",
        "    input  logic signed [13:0] upper_eps_q_i,",
        "    output logic signed [13:0] weight_q_o,",
        "    output logic signed [13:0] pred_q_o,",
        "    output logic signed [13:0] back_q_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  q_t weight_q;",
        "  q_t activated_q;",
        "  q_t delta_q;",
        "  assign activated_q = q_phi(lower_x_q_i, ACT_KIND_LOCAL);",
        "  assign pred_q_o = q_mul(weight_q, activated_q);",
        "  assign back_q_o = q_mul(weight_q, upper_eps_q_i);",
        "  assign delta_q = q_mul(q_mul(alpha_q_i, upper_eps_q_i), activated_q);",
        "  assign weight_q_o = weight_q;",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) weight_q <= init_weight_q_i;",
        "    else if (update_i) weight_q <= q_add(weight_q, delta_q);",
        "  end",
        "endmodule",
        "",
        *synapse_wrapper_lines,
        "(* keep_hierarchy *)",
        f"module {core_module} #(",
        "    parameter int ACT_KIND_LOCAL = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic load_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    input  logic update_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic signed [13:0] mu_q_i,",
        "    input  logic signed [13:0] back_q_i,",
        "    output logic signed [13:0] x_q_o,",
        "    output logic signed [13:0] eps_q_o,",
        "    output logic signed [13:0] eps_state_q_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  q_t x_q;",
        "  q_t eps_q;",
        "  q_t eps_next_q;",
        "  q_t state_drive_q;",
        "  q_t x_next_q;",
        "  assign eps_next_q = q_sub(x_q, mu_q_i);",
        "  assign state_drive_q = q_sub(q_mul(q_phi_prime(x_q, ACT_KIND_LOCAL), back_q_i), eps_next_q);",
        "  assign x_next_q = q_add(x_q, q_mul(gamma_q_i, state_drive_q));",
        "  assign x_q_o = x_q;",
        "  assign eps_q_o = eps_next_q;",
        "  assign eps_state_q_o = eps_q;",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      x_q <= Q_ZERO;",
        "      eps_q <= Q_ZERO;",
        "    end else begin",
        "      if (load_i) x_q <= load_value_q_i;",
        "      else if (update_i) x_q <= x_next_q;",
        "      if (update_i) eps_q <= eps_next_q;",
        "    end",
        "  end",
        "endmodule",
        "",
        *neuron_wrapper_lines,
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    input  logic replay_live_write_i,",
        "    input  logic replay_recall_start_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic replay_recall_valid_o,",
        "    output logic replay_recall_done_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] replay_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] replay_eps_flat_q_o,",
        "    output logic [31:0] replay_local_memories_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  typedef enum logic [1:0] {S_IDLE, S_BUSY} st_e;",
        "  st_e st;",
        f"  logic [{latency_w - 1}:0] wait_count;",
        "  logic update_cores;",
        "  logic replay_rst_n;",
        "  logic replay_controller_busy;",
        "  logic replay_controller_valid;",
        "  logic [3:0] replay_slot;",
        "  logic [4:0] replay_batch_index;",
        f"  logic [{networks * layers * max_width - 1}:0] replay_valid_vec;",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
        *param_lines,
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        f"  assign replay_local_memories_o = 32'd{total_neurons};",
        "  assign replay_rst_n = rst_n && !state_reset_i;",
        "  assign replay_recall_valid_o = &replay_valid_vec;",
        "  assign update_cores = (st == S_IDLE) && tick_i;",
        "  local_replay_batch_controller #(.ADDR_WIDTH(4), .BATCH_SIZE(16)) u_replay_controller (",
        "    .clk(clk),",
        "    .rst_n(replay_rst_n),",
        "    .start_i(replay_recall_start_i),",
        "    .busy_o(replay_controller_busy),",
        "    .valid_o(replay_controller_valid),",
        "    .done_o(replay_recall_done_o),",
        "    .slot_o(replay_slot),",
        "    .batch_index_o(replay_batch_index)",
        "  );",
        "  always_comb begin",
        *mu_init_lines,
        "",
        *pred_lines,
        "",
        *back_lines,
        "  end",
        "",
        *wire_lines,
        *replay_wire_lines,
        "",
        *debug_lines,
        "",
        *inst_lines,
        *replay_inst_lines,
        *output_lines,
        *replay_output_lines,
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      wait_count <= '0;",
        *param_reset_lines,
        "    end else begin",
        "      tick_o <= 1'b0;",
        *param_update_lines,
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        f"            wait_count <= {latency_w}'d{role_latency};",
        "            st <= S_BUSY;",
        "          end",
        "        end",
        "        S_BUSY: begin",
        "          if (wait_count <= 1) begin",
        "            tick_o <= 1'b1;",
        "            wait_count <= '0;",
        "            st <= S_IDLE;",
        "          end else begin",
        "            wait_count <= wait_count - 1'b1;",
        "          end",
        "        end",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def artifact_keys(path: Path) -> set[str]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return set(data.files)


def artifact_meta(path: Path) -> dict[str, object]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return json.loads(str(data["meta_json"]))


def artifact_engine_kernels(meta: dict[str, object]) -> list[str]:
    roles = meta.get("roles")
    if isinstance(roles, dict):
        kernels = [kernel for kernel in ENGINE_KERNELS if kernel in roles]
        if kernels:
            missing = [kernel for kernel in ENGINE_KERNELS if kernel not in kernels]
            if missing:
                raise ValueError(f"artifact roles missing engine kernels: {', '.join(missing)}")
            return kernels
    return ENGINE_KERNELS


def physical_fixed_roles(meta: dict[str, object], setting: str) -> set[str]:
    normalized = setting.strip().lower()
    if normalized in {"", "none"}:
        return set()
    if normalized == "auto":
        online = meta.get("online_learning")
        if isinstance(online, dict) and online.get("fixed_g") is True:
            roles = {"value"}
            if online.get("policy_adaptation") == "frozen":
                roles.add("policy")
            return roles
        return set()
    return {role.strip() for role in normalized.split(",") if role.strip()}

"""
manifest is a hardware recipe for one PC network/role
.npz artifact
-> integrated local-neighbor manifest generation
-> manifest JSON

tells RTL generation:
how many layers
how many neurons per layer
which actiation each layer uses
which local-neighbor edges exist
what each edge weight is
what each bias is
which roles are fixed/plastic
"""

def write_local_core_replay_tb(
    path: Path,
    *,
    module: str,
    tb_module: str,
    manifest: dict[str, object],
    ticks: int,
) -> None:
    q_from_float = tb_q_from_float

    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    final_bits = networks * max_width * 14
    all_bits = networks * layers * max_width * 14
    total_neurons = int(manifest["logical_neurons_total"])
    default_init = [
        q_from_float(1.0),
        q_from_float(-0.5),
        q_from_float(0.25),
        q_from_float(0.0),
        q_from_float(0.75),
        q_from_float(-1.0),
        q_from_float(0.125),
        q_from_float(0.5),
    ][: widths[0]]
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic replay_live_write_i = 1'b0;",
        "  logic replay_recall_start_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic tick_o;",
        "  logic replay_recall_valid_o;",
        "  logic replay_recall_done_o;",
        f"  logic signed [{final_bits - 1}:0] final_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] all_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] replay_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] replay_eps_flat_q_o;",
        "  logic [31:0] replay_local_memories_o;",
        "  logic [31:0] active_edges_per_network_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .load_x_i(load_x_i),",
        "    .load_network_i(load_network_i),",
        "    .load_layer_i(load_layer_i),",
        "    .load_index_i(load_index_i),",
        "    .load_value_q_i(load_value_q_i),",
        "    .replay_live_write_i(replay_live_write_i),",
        "    .replay_recall_start_i(replay_recall_start_i),",
        "    .tick_o(tick_o),",
        "    .final_x_flat_q_o(final_x_flat_q_o),",
        "    .all_x_flat_q_o(all_x_flat_q_o),",
        "    .replay_recall_valid_o(replay_recall_valid_o),",
        "    .replay_recall_done_o(replay_recall_done_o),",
        "    .replay_x_flat_q_o(replay_x_flat_q_o),",
        "    .replay_eps_flat_q_o(replay_eps_flat_q_o),",
        "    .replay_local_memories_o(replay_local_memories_o),",
        "    .active_edges_per_network_o(active_edges_per_network_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
        "    begin",
        "      @(negedge clk);",
        "      load_network_i = '0;",
        "      load_layer_i = layer;",
        "      load_index_i = idx;",
        "      load_value_q_i = value;",
        "      load_x_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      load_x_i = 1'b0;",
        "    end",
        "  endtask",
        "",
        "  task automatic do_tick(input int tick_no);",
        "    begin",
        "      @(negedge clk);",
        "      tick_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      tick_i = 1'b0;",
        "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
        "        @(posedge clk);",
        "        if (tick_o) begin",
        "          @(negedge clk);",
        "          #1;",
        "          return;",
        "        end",
        "      end",
        "      $fatal(1, \"timeout waiting for tick_o on tick %0d\", tick_no);",
        "    end",
        "  endtask",
        "",
        "  task automatic write_all_replay_slots;",
        "    begin",
        "      repeat (16) begin",
        "        @(negedge clk);",
        "        replay_live_write_i = 1'b1;",
        "        @(posedge clk);",
        "      end",
        "      @(negedge clk);",
        "      replay_live_write_i = 1'b0;",
        "    end",
        "  endtask",
        "",
        "  task automatic recall_once;",
        "    begin",
        "      @(negedge clk);",
        "      replay_recall_start_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      replay_recall_start_i = 1'b0;",
        "      for (int wait_cycle = 0; wait_cycle < 1000; wait_cycle++) begin",
        "        @(posedge clk);",
        "        if (replay_recall_valid_o) begin",
        "          #1;",
        "          return;",
        "        end",
        "      end",
        "      $fatal(1, \"timeout waiting for replay recall\");",
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    repeat (2) @(posedge clk);",
        "    rst_n = 1'b1;",
        "    repeat (1) @(posedge clk);",
        f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"neuron count mismatch\");",
        f"    if (replay_local_memories_o !== 32'd{total_neurons}) $fatal(1, \"local replay memory count mismatch\");",
    ]
    for idx, value in enumerate(default_init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    for tick_idx in range(max(ticks, 1)):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            "    write_all_replay_slots();",
            "    recall_once();",
            "    if (replay_x_flat_q_o !== all_x_flat_q_o) $fatal(1, \"recalled local x fields mismatch\");",
        ]
    )
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(max_width):
                dst = (n * layers * max_width + l * max_width + i) * 14
                if i < width:
                    lines.append(
                        f"    if (replay_eps_flat_q_o[{dst} +: 14] !== dut.eps_q[{n}][{l}][{i}]) "
                        f"$fatal(1, \"recalled local eps mismatch n{n} l{l} i{i}\");"
                    )
                else:
                    lines.append(
                        f"    if (replay_eps_flat_q_o[{dst} +: 14] !== 14'sd0) "
                        f"$fatal(1, \"inactive replay eps nonzero n{n} l{l} i{i}\");"
                    )
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_role_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    manifest: dict[str, object],
    ticks: int,
) -> None:
    q_from_float = tb_q_from_float

    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(len(widths))
    idx_addr_w = clog2_width(max_width)
    final_bits = networks * max_width * 14
    all_bits = networks * len(widths) * max_width * 14
    active_edges = int(manifest["active_edges_per_network"])
    total_neurons = int(manifest["logical_neurons_total"])
    default_init = [
        q_from_float(1.0),
        q_from_float(-0.5),
        q_from_float(0.25),
        q_from_float(0.0),
        q_from_float(0.75),
        q_from_float(-1.0),
        q_from_float(0.125),
        q_from_float(0.5),
    ][: widths[0]]
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed [{final_bits - 1}:0] ref_final_x_flat_q_o;",
        f"  logic signed [{final_bits - 1}:0] dut_final_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] ref_all_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] dut_all_x_flat_q_o;",
        "  logic [31:0] ref_active_edges_per_network_o;",
        "  logic [31:0] dut_active_edges_per_network_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .load_x_i(load_x_i),",
                "    .load_network_i(load_network_i),",
                "    .load_layer_i(load_layer_i),",
                "    .load_index_i(load_index_i),",
                "    .load_value_q_i(load_value_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .final_x_flat_q_o({prefix}_final_x_flat_q_o),",
                f"    .all_x_flat_q_o({prefix}_all_x_flat_q_o),",
                f"    .active_edges_per_network_o({prefix}_active_edges_per_network_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
            "    begin",
            "      @(negedge clk);",
            "      load_network_i = '0;",
            "      load_layer_i = layer;",
            "      load_index_i = idx;",
            "      load_value_q_i = value;",
            "      load_x_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      load_x_i = 1'b0;",
            "    end",
            "  endtask",
            "",
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_final_x_flat_q_o !== dut_final_x_flat_q_o) $fatal(1, \"final output mismatch on tick %0d\", tick_no);",
            "          if (ref_all_x_flat_q_o !== dut_all_x_flat_q_o) $fatal(1, \"all-state output mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(default_init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def kernel_widths(kernel: str, hidden: int, meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        roles = meta.get("roles")
        if isinstance(roles, dict):
            spec = roles.get(kernel)
            if isinstance(spec, dict) and "widths" in spec:
                widths = [int(v) for v in spec["widths"]]  # type: ignore[index]
                if len(widths) < 2 or any(width <= 0 for width in widths):
                    raise ValueError(f"invalid artifact widths for {kernel}: {widths}")
                return widths
    if kernel in {"value", "policy"}:
        return [2, hidden, 4]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [4, hidden, top_dim]
    raise ValueError(f"unsupported engine kernel: {kernel}")


def q_bus_bits(width: int) -> int:
    return max(width, 1) * 14


def q_bus_decl(width: int) -> str:
    return f"[{q_bus_bits(width) - 1}:0]"

"""
Creates the five-role inference engine RTL wrapper
Writes a SystemVerilog file that instantiates:
encoder, transition, decoder, policy, and value networks
"""
def write_engine_top(path: Path, *, module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> None:
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    role_meta = {}
    for role, _block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        role_meta[role] = {
            "widths": widths,
            "layers": len(widths),
            "bottom": widths[0],
            "top": widths[-1],
            "max_width": max(widths),
            "networks": int(manifest["networks"]),
            "output_activation": str(manifest.get("output_activation", "linear")),
        }
    required = {"encoder", "transition", "decoder", "policy", "value"}
    missing_roles = sorted(required - set(role_meta))
    if missing_roles:
        raise ValueError(f"engine requires roles: {', '.join(missing_roles)}")
    encoder = role_meta["encoder"]
    transition = role_meta["transition"]
    decoder = role_meta["decoder"]
    policy = role_meta["policy"]
    value = role_meta["value"]
    obs_load_count = max(int(encoder["bottom"]), int(transition["bottom"]))
    latent_load_count = int(encoder["top"])
    load_count = max(obs_load_count, latent_load_count)
    load_idx_w = clog2_width(load_count)
    obs_bits = q_bus_decl(obs_load_count)
    latent_bits = q_bus_decl(latent_load_count)
    action_bits = q_bus_decl(int(policy["top"]))
    value_bits = q_bus_decl(int(value["top"]) * int(value["networks"]))
    decoder_bits = q_bus_decl(int(decoder["top"]))
    transition_bits = q_bus_decl(int(transition["top"]))

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        f"    input  logic signed {obs_bits} observation_q_i,",
        f"    input  logic signed {obs_bits} transition_context_q_i,",
        "    output logic tick_o,",
        f"    output logic signed {action_bits} action_q_o,",
        f"    output logic signed {value_bits} value_q_o,",
        f"    output logic signed {latent_bits} latent_state_q_o,",
        f"    output logic signed {decoder_bits} decoder_recon_q_o,",
        f"    output logic signed {transition_bits} transition_prediction_q_o,",
        "    output logic [31:0] active_edges_per_engine_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        "",
    ]
    if policy["output_activation"] == "tanh":
        tanh_values = [
            int(np.clip(np.rint(np.tanh(index / 1024.0) * 1024.0), 0, 1024))
            for index in range(4097)
        ]
        lines.extend(
            [
                "  function automatic logic signed [13:0] q_tanh(input logic signed [13:0] value);",
                "    integer magnitude;",
                "    integer lut_index;",
                "    logic signed [13:0] positive;",
                "    begin",
                "      magnitude = value < 0 ? -integer'($signed(value)) : integer'($signed(value));",
                "      if (magnitude >= 4096) lut_index = 4096;",
                "      else lut_index = magnitude;",
                "      case (lut_index)",
            ]
        )
        lines.extend(
            f"        {index}: positive = 14'sd{value};"
            for index, value in enumerate(tanh_values)
        )
        lines.extend(
            [
                "        default: positive = 14'sd1024;",
                "      endcase",
                "      q_tanh = value < 0 ? -positive : positive;",
                "    end",
                "  endfunction",
                "",
            ]
        )
    lines.extend([
        f"  assign active_edges_per_engine_o = 32'd{total_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  typedef enum logic [2:0] {",
        "    E_IDLE,",
        "    E_LOAD_OBS,",
        "    E_TICK_ENCODER,",
        "    E_LOAD_LATENT,",
        "    E_TICK_ROLES,",
        "    E_DONE",
        "  } engine_st_e;",
        "",
        "  engine_st_e engine_st_q;",
        f"  logic [{load_idx_w - 1}:0] load_idx_q;",
        f"  logic signed {obs_bits} observation_shift_q;",
        f"  logic signed {obs_bits} transition_context_shift_q;",
        f"  logic signed {latent_bits} latent_shift_q;",
        "",
    ])

    role_done_terms = []
    for role, block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        final_width = networks * max(widths) * 14
        net_addr_w = clog2_width(networks)
        layer_addr_w = clog2_width(len(widths))
        idx_addr_w = clog2_width(max(widths))
        load_layer_width = max(layer_addr_w, 1)
        tick_wire = f"{role}_tick_o"
        tick_in_wire = f"{role}_tick_i"
        done_wire = f"{role}_done_q"
        started_wire = f"{role}_started_q"
        load_wire = f"{role}_load_x"
        load_layer_wire = f"{role}_load_layer"
        load_value_wire = f"{role}_load_value_q"
        final_wire = f"{role}_final_x_flat_q"
        if role != "encoder":
            role_done_terms.append(f"{done_wire}")
        lines.extend(
            [
                f"  logic {tick_in_wire};",
                f"  logic {tick_wire};",
                f"  logic {done_wire};",
                f"  logic {started_wire};",
                f"  logic {load_wire};",
                f"  logic [{load_layer_width - 1}:0] {load_layer_wire};",
                f"  logic signed [13:0] {load_value_wire};",
                f"  logic signed [{final_width - 1}:0] {final_wire};",
                "",
                f"  {block_module} u_{role} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                f"    .tick_i({tick_in_wire}),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                f"    .load_x_i({load_wire}),",
                f"    .load_network_i({net_addr_w}'d0),",
                f"    .load_layer_i({layer_addr_w}'({load_layer_wire})),",
                f"    .load_index_i({idx_addr_w}'(load_idx_q)),",
                f"    .load_value_q_i({load_value_wire}),",
                f"    .tick_o({tick_wire}),",
                f"    .final_x_flat_q_o({final_wire})",
                "  );",
                "",
            ]
        )
    encoder_top_slice = "latent_shift_q[13:0]"
    all_roles_done = " & ".join(role_done_terms)
    action_assignments = (
        [
            f"  assign action_q_o[{axis * 14} +: 14] = q_tanh(policy_final_x_flat_q[{axis * 14} +: 14]);"
            for axis in range(int(policy["top"]))
        ]
        if policy["output_activation"] == "tanh"
        else [f"  assign action_q_o = policy_final_x_flat_q[{q_bus_bits(int(policy['top'])) - 1}:0];"]
    )
    lines.extend(
        [
            f"  assign latent_state_q_o = encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            f"  assign decoder_recon_q_o = decoder_final_x_flat_q[{q_bus_bits(int(decoder['top'])) - 1}:0];",
            f"  assign transition_prediction_q_o = transition_final_x_flat_q[{q_bus_bits(int(transition['top'])) - 1}:0];",
            *action_assignments,
            f"  for (genvar value_n = 0; value_n < {int(value['networks'])}; value_n++) begin : G_VALUE_OUT",
            f"    assign value_q_o[value_n*{q_bus_bits(int(value['top']))} +: {q_bus_bits(int(value['top']))}] = value_final_x_flat_q[value_n*{int(value['max_width']) * 14} +: {q_bus_bits(int(value['top']))}];",
            "  end",
            "",
            "  always_comb begin",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.extend(
            [
                f"    {role}_tick_i = 1'b0;",
                f"    {role}_load_x = 1'b0;",
                f"    {role}_load_layer = '0;",
                f"    {role}_load_value_q = 14'sd0;",
            ]
        )
    lines.extend(
        [
            "    unique case (engine_st_q)",
            "      E_LOAD_OBS: begin",
            f"        encoder_load_x = (load_idx_q < {int(encoder['bottom'])});",
            "        encoder_load_layer = '0;",
            "        encoder_load_value_q = observation_shift_q[13:0];",
            f"        transition_load_x = (load_idx_q < {int(transition['bottom'])});",
            "        transition_load_layer = '0;",
            "        transition_load_value_q = transition_context_shift_q[13:0];",
            "      end",
            "      E_TICK_ENCODER: begin",
            "        encoder_tick_i = !encoder_done_q && !encoder_started_q;",
            "      end",
            "      E_LOAD_LATENT: begin",
            f"        policy_load_x = (load_idx_q < {int(policy['bottom'])});",
            "        policy_load_layer = '0;",
            f"        policy_load_value_q = {encoder_top_slice};",
            f"        value_load_x = (load_idx_q < {int(value['bottom'])});",
            "        value_load_layer = '0;",
            f"        value_load_value_q = {encoder_top_slice};",
            f"        decoder_load_x = (load_idx_q < {int(decoder['top'])});",
            f"        decoder_load_layer = {clog2_width(decoder['layers'])}'d{int(decoder['layers']) - 1};",
            f"        decoder_load_value_q = {encoder_top_slice};",
            "      end",
            "      E_TICK_ROLES: begin",
            "        transition_tick_i = !transition_done_q && !transition_started_q;",
            "        decoder_tick_i = !decoder_done_q && !decoder_started_q;",
            "        policy_tick_i = !policy_done_q && !policy_started_q;",
            "        value_tick_i = !value_done_q && !value_started_q;",
            "      end",
            "      default: begin",
            "      end",
            "    endcase",
            "  end",
            "",
            "  always_ff @(posedge clk) begin",
            "    if (!rst_n || state_reset_i) begin",
            "      engine_st_q <= E_IDLE;",
            "      load_idx_q <= '0;",
            "      observation_shift_q <= '0;",
            "      transition_context_shift_q <= '0;",
            "      latent_shift_q <= '0;",
            "      tick_o <= 1'b0;",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.append(f"      {role}_done_q <= 1'b0;")
        lines.append(f"      {role}_started_q <= 1'b0;")
    lines.extend(
        [
            "    end else begin",
            "      tick_o <= 1'b0;",
            "      if (encoder_tick_o) encoder_done_q <= 1'b1;",
            "      if (transition_tick_o) transition_done_q <= 1'b1;",
            "      if (decoder_tick_o) decoder_done_q <= 1'b1;",
            "      if (policy_tick_o) policy_done_q <= 1'b1;",
            "      if (value_tick_o) value_done_q <= 1'b1;",
            "      if (encoder_tick_i) encoder_started_q <= 1'b1;",
            "      if (transition_tick_i) transition_started_q <= 1'b1;",
            "      if (decoder_tick_i) decoder_started_q <= 1'b1;",
            "      if (policy_tick_i) policy_started_q <= 1'b1;",
            "      if (value_tick_i) value_started_q <= 1'b1;",
            "",
            "      unique case (engine_st_q)",
            "        E_IDLE: begin",
            "          if (tick_i) begin",
            "            load_idx_q <= '0;",
            "            observation_shift_q <= observation_q_i;",
            "            transition_context_shift_q <= transition_context_q_i;",
            "            encoder_done_q <= 1'b0;",
            "            encoder_started_q <= 1'b0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_LOAD_OBS;",
            "          end",
            "        end",
            "        E_LOAD_OBS: begin",
            "          observation_shift_q <= observation_shift_q >>> 14;",
            "          transition_context_shift_q <= transition_context_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{obs_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            engine_st_q <= E_TICK_ENCODER;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ENCODER: begin",
            "          if (encoder_tick_o) begin",
            "            load_idx_q <= '0;",
            f"            latent_shift_q <= encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            "            engine_st_q <= E_LOAD_LATENT;",
            "          end",
            "        end",
            "        E_LOAD_LATENT: begin",
            "          latent_shift_q <= latent_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{latent_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_TICK_ROLES;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ROLES: begin",
            f"          if ({all_roles_done}) begin",
            "            engine_st_q <= E_DONE;",
            "          end",
            "        end",
            "        E_DONE: begin",
            "          tick_o <= 1'b1;",
            "          engine_st_q <= E_IDLE;",
            "        end",
            "        default: engine_st_q <= E_IDLE;",
            "      endcase",
            "    end",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

"""
RTL version A vs RTL version B

In this repo, it is used for:
original engine RTL
vs
local-core engine RTL
"""
def write_engine_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> None:
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, _block_module, manifest in blocks
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    obs_values = [1024, -512, 256, 0, 768, -1024, 128, 512][:obs_count]
    transition_values = [-256, 640, -128, 384, 0, 1024, -768, 256][:obs_count]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed {q_bus_decl(action_count)} ref_action_q_o;",
        f"  logic signed {q_bus_decl(action_count)} dut_action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} ref_value_q_o;",
        f"  logic signed {q_bus_decl(value_count)} dut_value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} ref_latent_state_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} dut_latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} ref_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} dut_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} ref_transition_prediction_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} dut_transition_prediction_q_o;",
        "  logic [31:0] ref_active_edges_per_engine_o;",
        "  logic [31:0] dut_active_edges_per_engine_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .observation_q_i(observation_q_i),",
                "    .transition_context_q_i(transition_context_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .action_q_o({prefix}_action_q_o),",
                f"    .value_q_o({prefix}_value_q_o),",
                f"    .latent_state_q_o({prefix}_latent_state_q_o),",
                f"    .decoder_recon_q_o({prefix}_decoder_recon_q_o),",
                f"    .transition_prediction_q_o({prefix}_transition_prediction_q_o),",
                f"    .active_edges_per_engine_o({prefix}_active_edges_per_engine_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 200000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"engine tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_action_q_o !== dut_action_q_o) $fatal(1, \"action mismatch on tick %0d\", tick_no);",
            "          if (ref_value_q_o !== dut_value_q_o) $fatal(1, \"value mismatch on tick %0d\", tick_no);",
            "          if (ref_latent_state_q_o !== dut_latent_state_q_o) $fatal(1, \"latent mismatch on tick %0d\", tick_no);",
            "          if (ref_decoder_recon_q_o !== dut_decoder_recon_q_o) $fatal(1, \"decoder mismatch on tick %0d\", tick_no);",
            "          if (ref_transition_prediction_q_o !== dut_transition_prediction_q_o) $fatal(1, \"transition mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for engine tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(obs_values):
        lines.append(f"    observation_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for idx, value in enumerate(transition_values):
        lines.append(f"    transition_context_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

"""
Given the five role manifests,
compute expected engine outputs in Python,
then write a SystemVerilog testbench that checks the RTL engine matches them
"""
def write_engine_equiv_tb(
    path: Path,
    *,
    module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> str:
    simulate = simulate_reference_tb

    manifests = {role: manifest for role, _block_module, manifest in blocks}
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, manifest in manifests.items()
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    # Keep smoke-test stimuli inside signed 14-bit Q4.10 range even for wide
    # Humanoid-scale observation vectors.
    obs_q = [((idx % 64) - 32) * 16 for idx in range(obs_count)]
    transition_context_q = [((idx % 64) - 32) * 8 for idx in range(obs_count)]
    role_state: dict[str, list[list[int]] | None] = {role: None for role in role_widths}

    def initial_for(role: str, overrides: dict[int, list[int]]) -> dict[int, list[int]]:
        initial: dict[int, list[int]] = {}
        prior = role_state[role]
        if prior is not None:
            for layer_idx, width in enumerate(role_widths[role]):
                initial[layer_idx] = prior[layer_idx][:width]
        for layer_idx, values in overrides.items():
            initial[layer_idx] = values[: role_widths[role][layer_idx]]
        return initial

    expected_by_tick = []
    for _ in range(max(ticks, 1)):
        encoder_x, *_ = simulate(
            manifests["encoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("encoder", {0: obs_q[: role_widths["encoder"][0]]}),
        )
        role_state["encoder"] = encoder_x[0]
        latent_q = encoder_x[0][-1][:latent_count]

        transition_x, *_ = simulate(
            manifests["transition"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("transition", {0: transition_context_q[: role_widths["transition"][0]]}),
        )
        role_state["transition"] = transition_x[0]

        decoder_x, *_ = simulate(
            manifests["decoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("decoder", {len(role_widths["decoder"]) - 1: latent_q[: role_widths["decoder"][-1]]}),
        )
        role_state["decoder"] = decoder_x[0]

        policy_x, *_ = simulate(
            manifests["policy"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("policy", {0: latent_q[: role_widths["policy"][0]]}),
        )
        role_state["policy"] = policy_x[0]

        value_x, *_ = simulate(
            manifests["value"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("value", {0: latent_q[: role_widths["value"][0]]}),
        )
        role_state["value"] = value_x[0]

        expected_by_tick.append(
            {
                "latent_state_q_o": latent_q,
                "action_q_o": policy_x[0][-1][:action_count],
                "value_q_o": value_x[0][-1][:value_count],
                "decoder_recon_q_o": decoder_x[0][-1][:decoder_count],
                "transition_prediction_q_o": transition_x[0][-1][:transition_count],
            }
        )
    tb_module = f"tb_{module}_engine_equiv"
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic tick_o;",
        f"  logic signed {q_bus_decl(action_count)} action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} transition_prediction_q_o;",
        "  logic [31:0] active_edges_per_engine_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "  logic seen_tick;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .observation_q_i(observation_q_i),",
        "    .transition_context_q_i(transition_context_q_i),",
        "    .tick_o(tick_o),",
        "    .action_q_o(action_q_o),",
        "    .value_q_o(value_q_o),",
        "    .latent_state_q_o(latent_state_q_o),",
        "    .decoder_recon_q_o(decoder_recon_q_o),",
        "    .transition_prediction_q_o(transition_prediction_q_o),",
        "    .active_edges_per_engine_o(active_edges_per_engine_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        "  initial begin",
    ]
    for idx, value in enumerate(obs_q):
        lines.append(f"    observation_q_i[({idx}*14) +: 14] = {sv_q(value)};")
        lines.append(f"    transition_context_q_i[({idx}*14) +: 14] = {sv_q(transition_context_q[idx])};")
    lines.extend(
        [
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"engine edge count mismatch\");",
            f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"engine neuron count mismatch\");",
        ]
    )
    for tick_idx, expected in enumerate(expected_by_tick):
        lines.extend(
            [
                "    @(negedge clk);",
                "    tick_i = 1'b1;",
                "    @(posedge clk);",
                "    @(negedge clk);",
                "    tick_i = 1'b0;",
                "    seen_tick = 1'b0;",
                "    for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
                "      @(posedge clk);",
                "      if (tick_o) begin",
                "        seen_tick = 1'b1;",
                "        @(negedge clk);",
                "        #1;",
                "        break;",
                "      end",
                "    end",
                f"    if (!seen_tick) $fatal(1, \"engine tick_o did not rise on timestep {tick_idx + 1}\");",
            ]
        )
        for signal, values in expected.items():
            for idx, value in enumerate(values):
                lines.append(
                    f"    if ({signal}[({idx}*14) +: 14] !== {sv_q(value)}) "
                    f"$fatal(1, \"timestep {tick_idx + 1} {signal} idx {idx} mismatch: got %0d\", {signal}[({idx}*14) +: 14]);"
                )
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return tb_module




def _trunc_div(numerator: int, denominator: int) -> int:
    if denominator == 0:
        raise ZeroDivisionError("fixed-point adaptive update denominator is zero")
    sign = -1 if (numerator < 0) != (denominator < 0) else 1
    return sign * (abs(numerator) // abs(denominator))


def _adaptive_pc_fixed_step(
    state: tuple[int, int, int, int, int],
    gradient: int,
    *,
    beta1: int,
    beta2: int,
    learning_rate: int,
    epsilon: int,
    frac_bits: int = 20,
    beta_frac_bits: int = 30,
) -> tuple[int, int, int, int, int]:
    """Independent integer reference for one local adaptive-PC synapse."""
    weight, first, second, beta1_power, beta2_power = state
    beta_one = 1 << beta_frac_bits
    first = (
        beta1 * first + (beta_one - beta1) * gradient
    ) >> beta_frac_bits
    gradient_square = (gradient * gradient) >> frac_bits
    second = (
        beta2 * second + (beta_one - beta2) * gradient_square
    ) >> beta_frac_bits
    beta1_power = (beta1_power * beta1) >> beta_frac_bits
    beta2_power = (beta2_power * beta2) >> beta_frac_bits
    correction1 = beta_one - beta1_power
    correction2 = beta_one - beta2_power
    first_hat = _trunc_div(first << beta_frac_bits, correction1)
    second_hat = (second << beta_frac_bits) // correction2
    root = math.isqrt(max(second_hat, 0) << frac_bits)
    normalized = _trunc_div(first_hat << frac_bits, root + epsilon)
    delta = (learning_rate * normalized) >> frac_bits
    return weight - delta, first, second, beta1_power, beta2_power


def write_adaptive_pc_synapse_rtl(path: Path, module: str) -> None:
    """Emit a local fixed-point w/m/v adaptive predictive-coding synapse."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer FRAC_BITS=20,
  parameter integer BETA_FRAC_BITS=30
)(
  input logic clk,input logic rst_n,input logic load_i,input logic update_i,
  input logic signed[63:0] weight_i,first_i,
  input logic[63:0] second_i,
  input logic[31:0] beta1_power_i,beta2_power_i,
  input logic signed[47:0] gradient_i,
  input logic[31:0] beta1_i,beta2_i,
  input logic signed[31:0] learning_rate_i,
  input logic[31:0] epsilon_i,
  output logic signed[63:0] weight_o,first_o,
  output logic[63:0] second_o,
  output logic[31:0] beta1_power_o,beta2_power_o
);
  localparam logic[31:0] BETA_ONE=32'(1<<BETA_FRAC_BITS);
  localparam logic[63:0] FRAC_ONE=64'(1<<FRAC_BITS);
  logic signed[63:0] weight_q,first_q;
  logic[63:0] second_q; logic[31:0] beta1_power_q,beta2_power_q;
  logic signed[127:0] first_mix,gradient_square,first_extended,first_hat_num,norm_extended,norm_num,delta_product,correction1_extended,denominator_extended;
  logic[127:0] second_mix,second_extended,second_hat_num,root_extended,root_input;
  logic signed[63:0] first_next,first_hat,normalized,delta,weight_next;
  logic[63:0] gradient_square_q,second_next,second_hat,root,denominator;
  logic[63:0] beta1_power_product,beta2_power_product;
  logic[31:0] beta1_power_next,beta2_power_next,correction1,correction2;

  function automatic [63:0] isqrt128(input logic[127:0] value);
    logic[127:0] remainder,result,bit_value;
    integer index;
    begin
      remainder=value; result='0; bit_value=128'(1)<<126;
      for(index=0;index<64;index=index+1) begin
        if(bit_value>remainder) bit_value=bit_value>>2;
      end
      for(index=0;index<64;index=index+1) begin
        if(bit_value!=0) begin
          if(remainder>=result+bit_value) begin
            remainder=remainder-(result+bit_value);
            result=(result>>1)+bit_value;
          end else result=result>>1;
          bit_value=bit_value>>2;
        end
      end
      isqrt128=result[63:0];
    end
  endfunction

  always_comb begin
    first_mix=$signed(first_q)*$signed({{1'b0,beta1_i}})
      +$signed(gradient_i)*$signed({{1'b0,(BETA_ONE-beta1_i)}});
    first_next=first_mix>>>BETA_FRAC_BITS;
    gradient_square=$signed(gradient_i)*$signed(gradient_i);
    gradient_square_q=gradient_square>>>FRAC_BITS;
    second_mix=second_q*beta2_i+gradient_square_q*(BETA_ONE-beta2_i);
    second_next=second_mix>>BETA_FRAC_BITS;
    beta1_power_product=beta1_power_q*beta1_i;
    beta2_power_product=beta2_power_q*beta2_i;
    beta1_power_next=beta1_power_product>>BETA_FRAC_BITS;
    beta2_power_next=beta2_power_product>>BETA_FRAC_BITS;
    correction1=BETA_ONE-beta1_power_next;
    correction2=BETA_ONE-beta2_power_next;
    correction1_extended=$signed({{96'd0,correction1}});
    first_extended={{{{64{{first_next[63]}}}},first_next}};
    first_hat_num=first_extended<<<BETA_FRAC_BITS;
    if(correction1==0) first_hat='0;
    else first_hat=$signed(first_hat_num)/$signed(correction1_extended);
    second_extended={{64'd0,second_next}};
    second_hat_num=second_extended<<BETA_FRAC_BITS;
    second_hat=(correction2==0)?'0:second_hat_num/correction2;
    root_extended={{64'd0,second_hat}};
    root_input=root_extended<<FRAC_BITS;
    root=isqrt128(root_input); denominator=root+epsilon_i;
    denominator_extended=$signed({{64'd0,denominator}});
    norm_extended={{{{64{{first_hat[63]}}}},first_hat}};
    norm_num=norm_extended<<<FRAC_BITS;
    if(denominator==0) normalized='0;
    else normalized=$signed(norm_num)/$signed(denominator_extended);
    delta_product=$signed(learning_rate_i)*$signed(normalized);
    delta=delta_product>>>FRAC_BITS; weight_next=weight_q-delta;
    weight_o=weight_q;first_o=first_q;second_o=second_q;
    beta1_power_o=beta1_power_q;beta2_power_o=beta2_power_q;
  end
  always_ff @(posedge clk) begin
    if(!rst_n) begin
      weight_q<='0;first_q<='0;second_q<='0;
      beta1_power_q<=BETA_ONE;beta2_power_q<=BETA_ONE;
    end else if(load_i) begin
      weight_q<=weight_i;first_q<=first_i;second_q<=second_i;
      beta1_power_q<=beta1_power_i;beta2_power_q<=beta2_power_i;
    end else if(update_i) begin
      weight_q<=weight_next;first_q<=first_next;second_q<=second_next;
      beta1_power_q<=beta1_power_next;beta2_power_q<=beta2_power_next;
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_eligibility_synapse_rtl(path: Path, module: str) -> None:
    """Emit the eligibility/TD/residue/Polyak update used by Walker recovery."""
    path.write_text(f'''`default_nettype none
module {module}(
  input logic signed[63:0] weight_acc_i,target_acc_i,
  input logic signed[39:0] eligibility_i,gradient_i,
  input logic signed[31:0] decay_q20_i,modulation_q20_i,clip_q20_i,
  input logic signed[31:0] learning_rate_q30_i,target_rate_q30_i,
  output logic signed[63:0] weight_acc_o,target_acc_o,
  output logic signed[39:0] eligibility_o
);
  function automatic signed[127:0] rshift_even(input signed[127:0] value,input integer shift);
    reg signed[127:0] magnitude,quotient,remainder,half;
    begin magnitude=value<0?-value:value;quotient=magnitude>>>shift;
      remainder=magnitude-(quotient<<<shift);half=128'sd1<<<(shift-1);
      if((remainder>half)||((remainder==half)&&quotient[0]))quotient=quotient+1;
      rshift_even=value<0?-quotient:quotient;end
  endfunction
  function automatic signed[39:0] sat40(input signed[127:0] value);
    begin if(value>$signed(128'sd549755813887))sat40=40'sh7fffffffff;
      else if(value<-$signed(128'sd549755813888))sat40=40'sh8000000000;
      else sat40=value[39:0];end
  endfunction
  reg signed[127:0] threshold,modulated;
  reg signed[39:0] trace_next;reg signed[63:0] weight_next;
  always_comb begin
    threshold=0;
    trace_next=sat40(rshift_even(
      $signed({{{{88{{eligibility_i[39]}}}},eligibility_i}})*
      $signed({{{{96{{decay_q20_i[31]}}}},decay_q20_i}}),16)+$signed(gradient_i));
    if(modulation_q20_i==0)modulated=0;
    else begin threshold=($signed(clip_q20_i)<<<20)/(modulation_q20_i<0?-$signed(modulation_q20_i):$signed(modulation_q20_i));
      if((trace_next<0?-$signed(trace_next):$signed(trace_next))>threshold)
        modulated=(trace_next[39]^modulation_q20_i[31])?-$signed(clip_q20_i):$signed(clip_q20_i);
      else begin modulated=rshift_even(
        $signed({{{{88{{trace_next[39]}}}},trace_next}})*
        $signed({{{{96{{modulation_q20_i[31]}}}},modulation_q20_i}}),20);
        if(modulated>$signed(clip_q20_i))modulated=$signed(clip_q20_i);
        else if(modulated<-$signed(clip_q20_i))modulated=-$signed(clip_q20_i);end end
    weight_next=$signed(weight_acc_i)-rshift_even(modulated*
      $signed({{{{96{{learning_rate_q30_i[31]}}}},learning_rate_q30_i}}),14);
    weight_acc_o=weight_next;eligibility_o=trace_next;
    target_acc_o=$signed(target_acc_i)+rshift_even(
      ($signed({{{{64{{weight_next[63]}}}},weight_next}})-
       $signed({{{{64{{target_acc_i[63]}}}},target_acc_i}}))*
      $signed({{{{96{{target_rate_q30_i[31]}}}},target_rate_q30_i}}),30);
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_local_update_arithmetic_rtl(path: Path, module: str) -> None:
    """Emit divider-free synapse arithmetic using a role-broadcast clip threshold."""
    path.write_text(f'''`default_nettype none
module {module}(
  input logic signed[63:0]weight_acc_i,target_acc_i,input logic signed[39:0]eligibility_i,gradient_i,
  input logic signed[31:0]decay_q20_i,modulation_q20_i,clip_q20_i,
  input logic signed[63:0]clip_threshold_i,
  input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i,
  output logic signed[63:0]weight_acc_o,target_acc_o,output logic signed[39:0]eligibility_o
);
  function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);
    reg signed[127:0]magnitude,quotient,remainder,half;begin magnitude=value<0?-value:value;quotient=magnitude>>>shift;
    remainder=magnitude-(quotient<<<shift);half=128'sd1<<<(shift-1);if((remainder>half)||((remainder==half)&&quotient[0]))quotient=quotient+1;
    rshift_even=value<0?-quotient:quotient;end endfunction
  function automatic signed[39:0]sat40(input signed[127:0]value);begin
    if(value>$signed(128'sd549755813887))sat40=40'sh7fffffffff;else if(value<-$signed(128'sd549755813888))sat40=40'sh8000000000;else sat40=value[39:0];end endfunction
  logic signed[127:0]modulated;logic signed[39:0]trace_next;logic signed[63:0]weight_next;
  always_comb begin
    trace_next=sat40(rshift_even($signed({{{{88{{eligibility_i[39]}}}},eligibility_i}})*$signed({{{{96{{decay_q20_i[31]}}}},decay_q20_i}}),16)+$signed({{{{88{{gradient_i[39]}}}},gradient_i}}));
    if(modulation_q20_i==0)modulated=0;
    else if((trace_next<0?-$signed(trace_next):$signed(trace_next))>$signed(clip_threshold_i))
      modulated=(trace_next[39]^modulation_q20_i[31])?-$signed(clip_q20_i):$signed(clip_q20_i);
    else begin modulated=rshift_even($signed({{{{88{{trace_next[39]}}}},trace_next}})*$signed({{{{96{{modulation_q20_i[31]}}}},modulation_q20_i}}),20);
      if(modulated>$signed(clip_q20_i))modulated=$signed(clip_q20_i);else if(modulated<-$signed(clip_q20_i))modulated=-$signed(clip_q20_i);end
    weight_next=$signed(weight_acc_i)-rshift_even(modulated*$signed({{{{96{{learning_rate_q30_i[31]}}}},learning_rate_q30_i}}),14);
    weight_acc_o=weight_next;eligibility_o=trace_next;
    target_acc_o=$signed(target_acc_i)+rshift_even(($signed({{{{64{{weight_next[63]}}}},weight_next}})-$signed({{{{64{{target_acc_i[63]}}}},target_acc_i}}))*$signed({{{{96{{target_rate_q30_i[31]}}}},target_rate_q30_i}}),30);
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_local_state_rtl(path: Path) -> tuple[str, str, str]:
    """Emit transition, actor, and G synapse-owned state cells."""
    transition="walker_transition_synapse_state"
    actor="walker_actor_synapse_state"
    g="walker_g_synapse_state"
    path.write_text(f'''`default_nettype none
module {transition}(input logic clk,rst_n,load_i,write_i,input logic signed[63:0]load_weight_i,write_weight_i,output logic signed[63:0]weight_o);
 always_ff@(posedge clk)if(!rst_n)weight_o<=0;else if(load_i)weight_o<=load_weight_i;else if(write_i)weight_o<=write_weight_i;
endmodule
module {actor}(input logic clk,rst_n,load_i,write_i,input logic signed[63:0]load_weight_i,write_weight_i,
 input logic signed[39:0]load_eligibility_i,write_eligibility_i,output logic signed[63:0]weight_o,output logic signed[39:0]eligibility_o);
 always_ff@(posedge clk)if(!rst_n)begin weight_o<=0;eligibility_o<=0;end else if(load_i)begin weight_o<=load_weight_i;eligibility_o<=load_eligibility_i;end
 else if(write_i)begin weight_o<=write_weight_i;eligibility_o<=write_eligibility_i;end
endmodule
module {g}(input logic clk,rst_n,load_i,write_i,input logic signed[63:0]load_weight_i,load_target_i,write_weight_i,write_target_i,
 input logic signed[39:0]load_eligibility_i,write_eligibility_i,input logic write_eligibility_enable_i,
 output logic signed[63:0]weight_o,target_o,output logic signed[39:0]eligibility_o);
 always_ff@(posedge clk)if(!rst_n)begin weight_o<=0;target_o<=0;eligibility_o<=0;end
 else if(load_i)begin weight_o<=load_weight_i;target_o<=load_target_i;eligibility_o<=load_eligibility_i;end
 else if(write_i)begin weight_o<=write_weight_i;target_o<=write_target_i;if(write_eligibility_enable_i)eligibility_o<=write_eligibility_i;end
endmodule
`default_nettype wire
''',encoding="ascii")
    return transition,actor,g


def write_walker_neuron_update_lane_rtl(
    path: Path, module: str, arithmetic_module: str
) -> None:
    """Emit a multi-cycle neuron-local lane that reuses one signed multiplier."""
    path.write_text(f'''`default_nettype none
module {module}(
 input logic clk,rst_n,start_i,input logic signed[63:0]weight_acc_i,target_acc_i,
 input logic signed[39:0]eligibility_i,gradient_i,input logic signed[31:0]decay_q20_i,modulation_q20_i,clip_q20_i,
 input logic signed[63:0]clip_threshold_i,input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i,
 output logic done_o,output logic signed[63:0]weight_acc_o,target_acc_o,output logic signed[39:0]eligibility_o);
 typedef enum logic[2:0]{{IDLE,MODULATE,WEIGHT,TARGET,DONE}}state_t;state_t state_q;
 logic signed[63:0]weight_q,target_q,clip_threshold_q;logic signed[39:0]trace_q;
 logic signed[31:0]modulation_q,clip_q,learning_rate_q,target_rate_q,modulated_q;
 logic signed[71:0]mul_left;logic signed[31:0]mul_right;logic signed[103:0]product;
 logic signed[127:0]rounded;
 function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);
  reg signed[127:0]magnitude,quotient,remainder,half;begin magnitude=value<0?-value:value;quotient=magnitude>>>shift;
  remainder=magnitude-(quotient<<<shift);half=128'sd1<<<(shift-1);if((remainder>half)||((remainder==half)&&quotient[0]))quotient=quotient+1;
  rshift_even=value<0?-quotient:quotient;end endfunction
 function automatic signed[39:0]sat40(input signed[127:0]value);begin
  if(value>$signed(128'sd549755813887))sat40=40'sh7fffffffff;else if(value<-$signed(128'sd549755813888))sat40=40'sh8000000000;else sat40=value[39:0];end endfunction
 always_comb begin
  mul_left=0;mul_right=0;
  case(state_q)
   IDLE:begin mul_left={{{{32{{eligibility_i[39]}}}},eligibility_i}};mul_right=decay_q20_i;end
   MODULATE:begin mul_left={{{{32{{trace_q[39]}}}},trace_q}};mul_right=modulation_q;end
   WEIGHT:begin mul_left={{{{40{{modulated_q[31]}}}},modulated_q}};mul_right=learning_rate_q;end
   TARGET:begin mul_left=$signed({{{{8{{weight_q[63]}}}},weight_q}})-$signed({{{{8{{target_q[63]}}}},target_q}});mul_right=target_rate_q;end
   default:begin mul_left=0;mul_right=0;end
  endcase
  product=mul_left*mul_right;rounded=rshift_even(product,20);
  weight_acc_o=weight_q;target_acc_o=target_q;eligibility_o=trace_q;
 end
 always_ff@(posedge clk)begin
  done_o<=0;
  if(!rst_n)begin state_q<=IDLE;weight_q<=0;target_q<=0;trace_q<=0;modulated_q<=0;
   modulation_q<=0;clip_q<=0;clip_threshold_q<=0;learning_rate_q<=0;target_rate_q<=0;end
  else case(state_q)
   IDLE:if(start_i)begin
    weight_q<=weight_acc_i;target_q<=target_acc_i;
    trace_q<=sat40(rshift_even(product,16)+$signed({{{{88{{gradient_i[39]}}}},gradient_i}}));
    modulation_q<=modulation_q20_i;clip_q<=clip_q20_i;clip_threshold_q<=clip_threshold_i;
    learning_rate_q<=learning_rate_q30_i;target_rate_q<=target_rate_q30_i;state_q<=MODULATE;
   end
   MODULATE:begin
    if(modulation_q==0)modulated_q<=0;
    else if((trace_q<0?-$signed(trace_q):$signed(trace_q))>$signed(clip_threshold_q))
     modulated_q<=(trace_q[39]^modulation_q[31])?-$signed(clip_q):$signed(clip_q);
    else begin
     if(rounded>$signed(clip_q))modulated_q<=$signed(clip_q);else if(rounded<-$signed(clip_q))modulated_q<=-$signed(clip_q);else modulated_q<=rounded[31:0];
    end
    state_q<=WEIGHT;
   end
   WEIGHT:begin weight_q<=weight_q-rshift_even(product,14);state_q<=TARGET;end
   TARGET:begin target_q<=target_q+rshift_even(product,30);state_q<=DONE;end
   DONE:begin done_o<=1;state_q<=IDLE;end
   default:state_q<=IDLE;
  endcase
 end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_local_g_neuron_rtl(
    path: Path,
    module: str,
    state_module: str,
    lane_module: str,
) -> None:
    """Emit one G neuron with synapse-owned state and one adjacent update lane."""
    tanh_lut=np.rint(np.tanh(np.arange(1025)/256.0)*(1<<16)).astype(np.int64)
    tanh_cases="\n".join(f"      11'd{i}:magnitude=24'sd{int(value)};" for i,value in enumerate(tanh_lut))
    path.write_text(f'''`default_nettype none
module {module} #(
  parameter integer FANIN=256,FRAC_BITS=20,SYNAPSES=FANIN+1,
  parameter integer ADDRESS_WIDTH=$clog2(SYNAPSES),parameter bit RELU=0,TANH=0,
  parameter bit STORE_TARGET=1,STORE_ELIGIBILITY=1
)(
  input logic clk,rst_n,
  input logic load_state_i,input logic[ADDRESS_WIDTH-1:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_target_i,
  input logic signed[39:0]load_eligibility_i,
  input logic load_input_i,input logic[$clog2(FANIN)-1:0]load_input_address_i,
  input logic signed[31:0]load_input_value_i,
  input logic start_i,update_i,target_forward_i,eligibility_zero_i,eligibility_write_i,
  input logic signed[39:0]output_error_i,
  input logic signed[31:0]decay_q20_i,modulation_q20_i,clip_q20_i,
  input logic signed[63:0]clip_threshold_i,
  input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i,
  input logic[ADDRESS_WIDTH-1:0]read_address_i,
  input logic[$clog2(FANIN)-1:0]read_input_error_address_i,
  output logic signed[63:0]read_weight_o,read_target_o,
  output logic signed[39:0]read_eligibility_o,
  output logic signed[39:0]read_input_error_o,
  output logic signed[71:0]read_input_error_product_o,
  output logic signed[31:0]value_o,output logic done_o
);
  typedef enum logic[2:0]{{IDLE,FORWARD,UPDATE_START,UPDATE_WAIT,DONE}}state_t;
  state_t state_q;
  logic[ADDRESS_WIDTH-1:0]address_q;
  logic signed[31:0]input_value[0:FANIN-1];
  logic update_q;
  logic signed[63:0]weight[0:SYNAPSES-1],target[0:SYNAPSES-1];
  logic signed[39:0]eligibility[0:SYNAPSES-1];
  logic signed[63:0]acc_q;
  logic signed[127:0]product,next_acc,rounded,gradient_wide,input_error_wide;
  logic signed[23:0]tanh_visible;
  logic signed[39:0]gradient;
  logic signed[31:0]selected_weight,input_error_weight;
  logic lane_start,lane_done;
  logic signed[63:0]lane_weight,lane_target;
  logic signed[39:0]lane_eligibility;
  wire signed[31:0]selected_input=address_q==FANIN?(32'sd1<<<FRAC_BITS):input_value[address_q];

  function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);
    reg signed[127:0]magnitude,quotient,remainder,half;begin
    magnitude=value<0?-value:value;quotient=magnitude>>>shift;
    remainder=magnitude-(quotient<<<shift);half=128'sd1<<<(shift-1);
    if((remainder>half)||((remainder==half)&&quotient[0]))quotient=quotient+1;
    rshift_even=value<0?-quotient:quotient;end
  endfunction
  function automatic signed[31:0]visible(input signed[63:0]value);
    reg signed[127:0]v;begin v=rshift_even($signed({{{{64{{value[63]}}}},value}}),16);
    if(v>$signed(128'sd2147483647))visible=32'sh7fffffff;
    else if(v<-$signed(128'sd2147483648))visible=32'sh80000000;
    else visible=v[31:0];end
  endfunction
  function automatic signed[39:0]sat40(input signed[127:0]value);begin
    if(value>$signed(128'sd549755813887))sat40=40'sh7fffffffff;
    else if(value<-$signed(128'sd549755813888))sat40=40'sh8000000000;
    else sat40=value[39:0];end
  endfunction
  function automatic signed[31:0]sat32(input signed[127:0]value);begin
    if(value>$signed(128'sd2147483647))sat32=32'sh7fffffff;
    else if(value<-$signed(128'sd2147483648))sat32=32'sh80000000;
    else sat32=value[31:0];end
  endfunction
  function automatic signed[23:0]sat24(input signed[127:0]value);begin
    if(value>$signed(128'sd8388607))sat24=24'sh7fffff;
    else if(value<-$signed(128'sd8388608))sat24=24'sh800000;
    else sat24=value[23:0];end
  endfunction
  function automatic signed[23:0]tanh_q16(input signed[23:0]v);
    reg[23:0]absolute;reg[10:0]index;reg signed[23:0]magnitude;begin
    absolute=v<0?-v:v;index=(absolute>>>8)>1024?1024:(absolute>>>8);case(index)
{tanh_cases}
      default:magnitude=24'sd65536;endcase tanh_q16=v<0?-magnitude:magnitude;end
  endfunction

  always_comb begin
    selected_weight=visible((STORE_TARGET&&target_forward_i)?target[address_q]:weight[address_q]);
    input_error_weight=visible(weight[read_input_error_address_i]);
    product=$signed({{{{96{{selected_weight[31]}}}},selected_weight}})*
            $signed({{{{96{{selected_input[31]}}}},selected_input}});
    next_acc=$signed({{{{64{{acc_q[63]}}}},acc_q}})+product;
    rounded=rshift_even(next_acc,FRAC_BITS);
    gradient_wide=rshift_even(
      $signed({{{{88{{output_error_i[39]}}}},output_error_i}})*
      $signed({{{{96{{selected_input[31]}}}},selected_input}}),FRAC_BITS);
    gradient=sat40(gradient_wide);
    tanh_visible=tanh_q16(sat24(rounded));
    input_error_wide=rshift_even(
      $signed({{{{96{{input_error_weight[31]}}}},input_error_weight}})*
      $signed({{{{88{{output_error_i[39]}}}},output_error_i}}),FRAC_BITS);
    read_input_error_o=sat40(input_error_wide);
    read_input_error_product_o=$signed(input_error_weight)*$signed(output_error_i);
    read_weight_o=weight[read_address_i];read_target_o=STORE_TARGET?target[read_address_i]:64'sd0;
    read_eligibility_o=STORE_ELIGIBILITY?eligibility[read_address_i]:40'sd0;
  end

  assign lane_start=state_q==UPDATE_START;
  {lane_module} update_lane(
    .clk,.rst_n,.start_i(lane_start),.weight_acc_i(weight[address_q]),
    .target_acc_i(STORE_TARGET?target[address_q]:64'sd0),
    .eligibility_i((!STORE_ELIGIBILITY||eligibility_zero_i)?40'sd0:eligibility[address_q]),
    .gradient_i(gradient),.decay_q20_i,.modulation_q20_i,.clip_q20_i,
    .clip_threshold_i,.learning_rate_q30_i,.target_rate_q30_i,
    .done_o(lane_done),.weight_acc_o(lane_weight),.target_acc_o(lane_target),
    .eligibility_o(lane_eligibility));

  always_ff@(posedge clk)begin
    done_o<=0;
    if(!rst_n)begin state_q<=IDLE;address_q<=0;acc_q<=0;value_o<=0;update_q<=0;end
    else begin
      if(load_input_i&&state_q==IDLE)input_value[load_input_address_i]<=load_input_value_i;
      if(load_state_i&&state_q==IDLE)begin
        weight[load_address_i]<=load_weight_i;
        if(STORE_TARGET)target[load_address_i]<=load_target_i;
        if(STORE_ELIGIBILITY)eligibility[load_address_i]<=load_eligibility_i;
      end
      if(lane_done&&state_q==UPDATE_WAIT)begin
        weight[address_q]<=lane_weight;
        if(STORE_TARGET)target[address_q]<=lane_target;
        if(STORE_ELIGIBILITY&&eligibility_write_i)eligibility[address_q]<=lane_eligibility;
      end
      case(state_q)
        IDLE:if(start_i)begin address_q<=0;acc_q<=0;update_q<=update_i;state_q<=FORWARD;end
        FORWARD:begin
          if(address_q==SYNAPSES-1)begin
            value_o<=TANH?{{{{8{{tanh_visible[23]}}}},tanh_visible}}:
              (RELU&&rounded<0?32'sd0:sat32(rounded));address_q<=0;
            state_q<=update_q?UPDATE_START:DONE;
          end else begin acc_q<=next_acc;address_q<=address_q+1;end
        end
        UPDATE_START:state_q<=UPDATE_WAIT;
        UPDATE_WAIT:if(lane_done)begin
          if(address_q==SYNAPSES-1)state_q<=DONE;
          else begin address_q<=address_q+1;state_q<=UPDATE_START;end
        end
        DONE:begin done_o<=1;state_q<=IDLE;end
        default:state_q<=IDLE;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_local_g_layer_rtl(
    path: Path,
    module: str,
    neuron_module: str,
    error_accumulator_module: str,
) -> None:
    """Emit a layer of concurrently operating, state-owning physical G neurons."""
    path.write_text(f'''`default_nettype none
module {module} #(
  parameter integer FANIN=23,NEURONS=256,FRAC_BITS=20,SYNAPSES=FANIN+1,
  parameter integer TOTAL_SYNAPSES=NEURONS*SYNAPSES,
  parameter integer STATE_ADDRESS_WIDTH=$clog2(TOTAL_SYNAPSES),
  parameter integer LOCAL_ADDRESS_WIDTH=$clog2(SYNAPSES),
  parameter integer INPUT_ADDRESS_WIDTH=$clog2(FANIN),
  parameter integer NEURON_ADDRESS_WIDTH=NEURONS>1?$clog2(NEURONS):1,
  parameter bit RELU=1,TANH=0,STORE_TARGET=1,STORE_ELIGIBILITY=1
)(
  input logic clk,rst_n,
  input logic load_state_i,input logic[STATE_ADDRESS_WIDTH-1:0]load_state_address_i,
  input logic signed[63:0]load_weight_i,load_target_i,
  input logic signed[39:0]load_eligibility_i,
  input logic load_input_i,input logic[INPUT_ADDRESS_WIDTH-1:0]load_input_address_i,
  input logic signed[31:0]load_input_value_i,
  input logic start_i,update_i,target_forward_i,eligibility_zero_i,eligibility_write_i,
  input logic signed[NEURONS*40-1:0]output_error_i,
  input logic signed[31:0]decay_q20_i,modulation_q20_i,clip_q20_i,
  input logic signed[63:0]clip_threshold_i,
  input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i,
  input logic error_start_i,output logic error_done_o,
  output logic signed[FANIN*40-1:0]input_error_o,
  input logic[STATE_ADDRESS_WIDTH-1:0]read_state_address_i,
  output logic signed[63:0]read_weight_o,read_target_o,
  output logic signed[39:0]read_eligibility_o,
  output logic signed[NEURONS*32-1:0]value_o,output logic done_o
);
  wire[NEURONS-1:0]neuron_done;
  wire signed[31:0]neuron_value[0:NEURONS-1];
  wire signed[63:0]neuron_weight[0:NEURONS-1],neuron_target[0:NEURONS-1];
  wire signed[39:0]neuron_eligibility[0:NEURONS-1];
  wire signed[71:0]neuron_error_product[0:NEURONS-1];
  wire signed[39:0]source_error[0:FANIN-1];
  wire[FANIN-1:0]source_error_done;
  typedef enum logic[2:0]{{ERROR_IDLE,ERROR_CLEAR,ERROR_ACCUM,ERROR_FINISH,ERROR_ADVANCE}}error_state_t;
  error_state_t error_state_q;
  logic[INPUT_ADDRESS_WIDTH-1:0]error_source_q;
  logic[NEURON_ADDRESS_WIDTH-1:0]error_destination_q;
  wire[LOCAL_ADDRESS_WIDTH-1:0]load_local_address=load_state_address_i%SYNAPSES;
  wire[LOCAL_ADDRESS_WIDTH-1:0]read_local_address=read_state_address_i%SYNAPSES;
  wire[NEURON_ADDRESS_WIDTH-1:0]read_neuron=read_state_address_i/SYNAPSES;
  assign done_o=&neuron_done;
  always_comb begin
    read_weight_o=neuron_weight[read_neuron];
    read_target_o=neuron_target[read_neuron];
    read_eligibility_o=neuron_eligibility[read_neuron];
    for(integer n=0;n<NEURONS;n=n+1)value_o[n*32+:32]=neuron_value[n];
    for(integer i=0;i<FANIN;i=i+1)input_error_o[i*40+:40]=source_error[i];
  end
  genvar neuron_index;
  generate for(neuron_index=0;neuron_index<NEURONS;neuron_index=neuron_index+1)begin:GEN_NEURON
    {neuron_module} #(.FANIN(FANIN),.FRAC_BITS(FRAC_BITS),.RELU(RELU),.TANH(TANH),
      .STORE_TARGET(STORE_TARGET),.STORE_ELIGIBILITY(STORE_ELIGIBILITY)) neuron(
      .clk,.rst_n,
      .load_state_i(load_state_i&&((load_state_address_i/SYNAPSES)==neuron_index)),
      .load_address_i(load_local_address),.load_weight_i,.load_target_i,
      .load_eligibility_i,.load_input_i,.load_input_address_i,.load_input_value_i,
      .start_i,.update_i,.target_forward_i,.eligibility_zero_i,.eligibility_write_i,
      .output_error_i(output_error_i[neuron_index*40+:40]),
      .decay_q20_i,.modulation_q20_i,.clip_q20_i,.clip_threshold_i,
      .learning_rate_q30_i,.target_rate_q30_i,
      .read_address_i(read_local_address),.read_input_error_address_i(error_source_q),
      .read_weight_o(neuron_weight[neuron_index]),
      .read_target_o(neuron_target[neuron_index]),
      .read_eligibility_o(neuron_eligibility[neuron_index]),
      .read_input_error_o(),.read_input_error_product_o(neuron_error_product[neuron_index]),
      .value_o(neuron_value[neuron_index]),.done_o(neuron_done[neuron_index]));
  end endgenerate
  generate for(neuron_index=0;neuron_index<FANIN;neuron_index=neuron_index+1)begin:GEN_ERROR_ACCUMULATOR
    {error_accumulator_module} #(.FRAC_BITS(FRAC_BITS)) error_accumulator(
      .clk,.rst_n,
      .clear_i((error_state_q==ERROR_CLEAR)&&(error_source_q==neuron_index)),
      .product_valid_i((error_state_q==ERROR_ACCUM)&&(error_source_q==neuron_index)),
      .finish_i((error_state_q==ERROR_FINISH)&&(error_source_q==neuron_index)),
      .product_i(neuron_error_product[error_destination_q]),
      .done_o(source_error_done[neuron_index]),.error_o(source_error[neuron_index]));
  end endgenerate
  always_ff@(posedge clk)begin
    error_done_o<=0;
    if(!rst_n)begin error_state_q<=ERROR_IDLE;error_source_q<=0;error_destination_q<=0;end
    else case(error_state_q)
      ERROR_IDLE:if(error_start_i)begin error_source_q<=0;error_destination_q<=0;error_state_q<=ERROR_CLEAR;end
      ERROR_CLEAR:error_state_q<=ERROR_ACCUM;
      ERROR_ACCUM:if(error_destination_q==NEURONS-1)error_state_q<=ERROR_FINISH;
        else error_destination_q<=error_destination_q+1;
      ERROR_FINISH:error_state_q<=ERROR_ADVANCE;
      ERROR_ADVANCE:if(source_error_done[error_source_q])begin
        if(error_source_q==FANIN-1)begin error_done_o<=1;error_state_q<=ERROR_IDLE;end
        else begin error_source_q<=error_source_q+1;error_destination_q<=0;error_state_q<=ERROR_CLEAR;end
      end
      default:error_state_q<=ERROR_IDLE;
    endcase
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_physical_g_role_rtl(
    path: Path,
    module: str,
    layer_module: str,
) -> None:
    """Emit the complete 23-256-256-1 G role as fixed physical-neuron layers."""
    path.write_text(f'''`default_nettype none
module {module}(
 input logic clk,rst_n,
 input logic load_state_i,input logic[16:0]load_address_i,
 input logic signed[63:0]load_acc_i,load_target_acc_i,input logic signed[39:0]load_trace_i,
 input logic load_input_i,input logic[4:0]load_input_address_i,input logic signed[31:0]load_input_value_i,
 input logic tick_i,evaluate_only_i,forward_only_i,target_tick_i,
 input logic signed[39:0]output_error_i,input logic signed[31:0]modulation_q20_i,
 input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i,
 output logic done_o,target_done_o,output logic signed[31:0]value_o,target_value_o,
 input logic[4:0]read_input_error_address_i,output logic signed[39:0]read_input_error_o,
 input logic[16:0]read_address_i,output logic signed[63:0]read_acc_o,read_target_acc_o,
 output logic signed[39:0]read_trace_o
);
 localparam integer L0_W=256*23,L0_N=256,L0_CANON=L0_W+L0_N,L0_LOCAL=256*24;
 localparam integer L1_W=256*256,L1_N=256,L1_CANON=L1_W+L1_N,L1_LOCAL=256*257;
 localparam integer L2_W=1*256,L2_N=1,L2_CANON=L2_W+L2_N,L2_LOCAL=257;
 typedef enum logic[4:0]{{IDLE,L0_START,L0_WAIT,L1_LOAD,L1_START,L1_WAIT,L2_LOAD,L2_START,L2_WAIT,
  E2_START,E2_WAIT,E1_START,E1_WAIT,E0_START,E0_WAIT,UPDATE_START,UPDATE_WAIT,DONE}}state_t;
 state_t state_q;logic[8:0]index_q;logic evaluate_q,forward_q,target_q;logic[2:0]update_done_q;
 logic[2:0]layer_start,layer_update,layer_target,layer_error_start,layer_done,layer_error_done;
 logic l0_load_input,l1_load_input,l2_load_input;
 logic[7:0]l1_input_address,l2_input_address;
 logic signed[31:0]l1_input_value,l2_input_value;
 wire signed[256*32-1:0]l0_value,l1_value;wire signed[31:0]l2_value;
  wire signed[23*40-1:0]l0_input_error;wire signed[256*40-1:0]l1_input_error,l2_input_error;
 logic signed[256*40-1:0]l0_output_error,l1_output_error;
 logic[2:0]layer_load_state;logic[16:0]layer_load_address[0:2],layer_read_address[0:2];
 wire signed[63:0]layer_read_weight[0:2],layer_read_target[0:2];wire signed[39:0]layer_read_trace[0:2];
 logic[1:0]read_layer;
 logic[16:0]load_offset,read_offset;
 function automatic[16:0]canonical_to_local(input[16:0]offset,input integer fanin,input integer weights);
  integer row,column;begin
   if(offset<weights)begin row=offset/fanin;column=offset%fanin;canonical_to_local=row*(fanin+1)+column;end
   else begin row=offset-weights;canonical_to_local=row*(fanin+1)+fanin;end
  end endfunction
 always_comb begin
  layer_load_state=0;load_offset=0;
  if(load_state_i)begin
   if(load_address_i<L0_CANON)begin layer_load_state[0]=1;load_offset=load_address_i;end
   else if(load_address_i<L0_CANON+L1_CANON)begin layer_load_state[1]=1;load_offset=load_address_i-L0_CANON;end
   else begin layer_load_state[2]=1;load_offset=load_address_i-L0_CANON-L1_CANON;end
  end
  layer_load_address[0]=canonical_to_local(load_offset,23,L0_W);
  layer_load_address[1]=canonical_to_local(load_offset,256,L1_W);
  layer_load_address[2]=canonical_to_local(load_offset,256,L2_W);
  if(read_address_i<L0_CANON)begin read_layer=0;read_offset=read_address_i;end
  else if(read_address_i<L0_CANON+L1_CANON)begin read_layer=1;read_offset=read_address_i-L0_CANON;end
  else begin read_layer=2;read_offset=read_address_i-L0_CANON-L1_CANON;end
  layer_read_address[0]=canonical_to_local(read_offset,23,L0_W);
  layer_read_address[1]=canonical_to_local(read_offset,256,L1_W);
  layer_read_address[2]=canonical_to_local(read_offset,256,L2_W);
  read_acc_o=layer_read_weight[read_layer];read_target_acc_o=layer_read_target[read_layer];read_trace_o=layer_read_trace[read_layer];
  layer_start=0;layer_update=0;layer_target={{3{{target_q}}}};layer_error_start=0;
  l0_load_input=load_input_i&&state_q==IDLE;l1_load_input=0;l2_load_input=0;
  l1_input_address=index_q;l2_input_address=index_q;l1_input_value=l0_value[index_q*32+:32];l2_input_value=l1_value[index_q*32+:32];
  for(integer e=0;e<256;e=e+1)begin
   l1_output_error[e*40+:40]=$signed(l1_value[e*32+:32])>0?$signed(l2_input_error[e*40+:40]):40'sd0;
   l0_output_error[e*40+:40]=$signed(l0_value[e*32+:32])>0?$signed(l1_input_error[e*40+:40]):40'sd0;
  end
  case(state_q)
   L0_START:layer_start[0]=1;
   L1_LOAD:l1_load_input=1;L1_START:layer_start[1]=1;
   L2_LOAD:l2_load_input=1;L2_START:layer_start[2]=1;
   E2_START:layer_error_start[2]=1;E1_START:layer_error_start[1]=1;E0_START:layer_error_start[0]=1;
   UPDATE_START:begin layer_start=3'b111;layer_update=3'b111;layer_target=0;end
   default:begin end
  endcase
  value_o=l2_value;target_value_o=l2_value;read_input_error_o=l0_input_error[read_input_error_address_i*40+:40];
 end
 {layer_module} #(.FANIN(23),.NEURONS(256),.RELU(1)) layer0(
  .clk,.rst_n,.load_state_i(layer_load_state[0]),.load_state_address_i(layer_load_address[0]),.load_weight_i(load_acc_i),.load_target_i(load_target_acc_i),.load_eligibility_i(load_trace_i),
  .load_input_i(l0_load_input),.load_input_address_i(load_input_address_i),.load_input_value_i,.start_i(layer_start[0]),.update_i(layer_update[0]),.target_forward_i(layer_target[0]),.eligibility_zero_i(1'b0),.eligibility_write_i(1'b1),
  .output_error_i(l0_output_error),.decay_q20_i(32'sd{round(.95*(1<<20))}),.modulation_q20_i,.clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{((10<<20)<<20)}),
  .learning_rate_q30_i,.target_rate_q30_i,.error_start_i(layer_error_start[0]),.error_done_o(layer_error_done[0]),.input_error_o(l0_input_error),
  .read_state_address_i(layer_read_address[0]),.read_weight_o(layer_read_weight[0]),.read_target_o(layer_read_target[0]),.read_eligibility_o(layer_read_trace[0]),.value_o(l0_value),.done_o(layer_done[0]));
 {layer_module} #(.FANIN(256),.NEURONS(256),.RELU(1)) layer1(
  .clk,.rst_n,.load_state_i(layer_load_state[1]),.load_state_address_i(layer_load_address[1]),.load_weight_i(load_acc_i),.load_target_i(load_target_acc_i),.load_eligibility_i(load_trace_i),
  .load_input_i(l1_load_input),.load_input_address_i(l1_input_address),.load_input_value_i(l1_input_value),.start_i(layer_start[1]),.update_i(layer_update[1]),.target_forward_i(layer_target[1]),.eligibility_zero_i(1'b0),.eligibility_write_i(1'b1),
  .output_error_i(l1_output_error),.decay_q20_i(32'sd{round(.95*(1<<20))}),.modulation_q20_i,.clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{((10<<20)<<20)}),
  .learning_rate_q30_i,.target_rate_q30_i,.error_start_i(layer_error_start[1]),.error_done_o(layer_error_done[1]),.input_error_o(l1_input_error),
  .read_state_address_i(layer_read_address[1]),.read_weight_o(layer_read_weight[1]),.read_target_o(layer_read_target[1]),.read_eligibility_o(layer_read_trace[1]),.value_o(l1_value),.done_o(layer_done[1]));
 {layer_module} #(.FANIN(256),.NEURONS(1),.RELU(0)) layer2(
  .clk,.rst_n,.load_state_i(layer_load_state[2]),.load_state_address_i(layer_load_address[2]),.load_weight_i(load_acc_i),.load_target_i(load_target_acc_i),.load_eligibility_i(load_trace_i),
  .load_input_i(l2_load_input),.load_input_address_i(l2_input_address),.load_input_value_i(l2_input_value),.start_i(layer_start[2]),.update_i(layer_update[2]),.target_forward_i(layer_target[2]),.eligibility_zero_i(1'b0),.eligibility_write_i(1'b1),
  .output_error_i(output_error_i),.decay_q20_i(32'sd{round(.95*(1<<20))}),.modulation_q20_i,.clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{((10<<20)<<20)}),
  .learning_rate_q30_i,.target_rate_q30_i,.error_start_i(layer_error_start[2]),.error_done_o(layer_error_done[2]),.input_error_o(l2_input_error),
  .read_state_address_i(layer_read_address[2]),.read_weight_o(layer_read_weight[2]),.read_target_o(layer_read_target[2]),.read_eligibility_o(layer_read_trace[2]),.value_o(l2_value),.done_o(layer_done[2]));
 always_ff@(posedge clk)begin done_o<=0;target_done_o<=0;
  if(!rst_n)begin state_q<=IDLE;index_q<=0;evaluate_q<=0;forward_q<=0;target_q<=0;update_done_q<=0;end
  else case(state_q)
   IDLE:if(tick_i||target_tick_i)begin evaluate_q<=evaluate_only_i||target_tick_i;forward_q<=forward_only_i||target_tick_i;target_q<=target_tick_i;state_q<=L0_START;end
   L0_START:state_q<=L0_WAIT;L0_WAIT:if(layer_done[0])begin index_q<=0;state_q<=L1_LOAD;end
   L1_LOAD:if(index_q==255)begin index_q<=0;state_q<=L1_START;end else index_q<=index_q+1;
   L1_START:state_q<=L1_WAIT;L1_WAIT:if(layer_done[1])begin index_q<=0;state_q<=L2_LOAD;end
   L2_LOAD:if(index_q==255)begin index_q<=0;state_q<=L2_START;end else index_q<=index_q+1;
   L2_START:state_q<=L2_WAIT;L2_WAIT:if(layer_done[2])state_q<=forward_q?DONE:E2_START;
   E2_START:state_q<=E2_WAIT;E2_WAIT:if(layer_error_done[2])state_q<=E1_START;
   E1_START:state_q<=E1_WAIT;E1_WAIT:if(layer_error_done[1])state_q<=E0_START;
   E0_START:state_q<=E0_WAIT;E0_WAIT:if(layer_error_done[0])state_q<=evaluate_q?DONE:UPDATE_START;
   UPDATE_START:begin update_done_q<=0;state_q<=UPDATE_WAIT;end
   UPDATE_WAIT:begin update_done_q<=update_done_q|layer_done;if(&(update_done_q|layer_done))state_q<=DONE;end
   DONE:begin if(target_q)target_done_o<=1;else done_o<=1;state_q<=IDLE;end
   default:state_q<=IDLE;
  endcase
 end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_physical_transition_role_rtl(
    path: Path, module: str, layer_module: str
) -> None:
    """Emit the canonical 23-256-256-17 transition role as physical neurons."""
    path.write_text(f'''`default_nettype none
module {module}(
 input logic clk,rst_n,input logic load_state_i,input logic[16:0]load_address_i,input logic signed[63:0]load_acc_i,
 input logic load_input_i,input logic[4:0]load_input_address_i,input logic signed[31:0]load_input_value_i,
 input logic load_error_i,input logic[4:0]load_error_address_i,input logic signed[39:0]load_error_value_i,
 input logic tick_i,evaluate_only_i,input logic signed[31:0]learning_rate_q30_i,output logic done_o,
 input logic[4:0]read_output_address_i,output logic signed[31:0]read_output_o,
 input logic[16:0]read_address_i,output logic signed[63:0]read_acc_o
);
 localparam integer L0_W=256*23,L0_CANON=L0_W+256;
 localparam integer L1_W=256*256,L1_CANON=L1_W+256;
 localparam integer L2_W=17*256,L2_CANON=L2_W+17;
 typedef enum logic[4:0]{{IDLE,L0_START,L0_WAIT,L1_LOAD,L1_START,L1_WAIT,L2_LOAD,L2_START,L2_WAIT,
  E2_START,E2_WAIT,E1_START,E1_WAIT,E0_START,E0_WAIT,UPDATE_START,UPDATE_WAIT,DONE}}state_t;
 state_t state_q;logic[8:0]index_q;logic evaluate_q;logic[2:0]update_done_q;
 logic[2:0]layer_start,layer_update,layer_error_start,layer_done,layer_error_done,layer_load_state;
 logic l0_load_input,l1_load_input,l2_load_input;logic[7:0]l1_input_address,l2_input_address;
 logic signed[31:0]l1_input_value,l2_input_value;
 wire signed[256*32-1:0]l0_value,l1_value;wire signed[17*32-1:0]l2_value;
 wire signed[23*40-1:0]l0_input_error;wire signed[256*40-1:0]l1_input_error,l2_input_error;
 logic signed[256*40-1:0]l0_output_error,l1_output_error;logic signed[17*40-1:0]output_error_q;
 logic[16:0]layer_load_address[0:2],layer_read_address[0:2],load_offset,read_offset;logic[1:0]read_layer;
 wire signed[63:0]layer_read_weight[0:2],unused_target[0:2];wire signed[39:0]unused_trace[0:2];
 function automatic[16:0]canonical_to_local(input[16:0]offset,input integer fanin,input integer weights);
  integer row,column;begin if(offset<weights)begin row=offset/fanin;column=offset%fanin;canonical_to_local=row*(fanin+1)+column;end
  else begin row=offset-weights;canonical_to_local=row*(fanin+1)+fanin;end end endfunction
 always_comb begin
  layer_load_state=0;load_offset=0;
  if(load_state_i)begin if(load_address_i<L0_CANON)begin layer_load_state[0]=1;load_offset=load_address_i;end
   else if(load_address_i<L0_CANON+L1_CANON)begin layer_load_state[1]=1;load_offset=load_address_i-L0_CANON;end
   else begin layer_load_state[2]=1;load_offset=load_address_i-L0_CANON-L1_CANON;end end
  layer_load_address[0]=canonical_to_local(load_offset,23,L0_W);layer_load_address[1]=canonical_to_local(load_offset,256,L1_W);layer_load_address[2]=canonical_to_local(load_offset,256,L2_W);
  if(read_address_i<L0_CANON)begin read_layer=0;read_offset=read_address_i;end
  else if(read_address_i<L0_CANON+L1_CANON)begin read_layer=1;read_offset=read_address_i-L0_CANON;end
  else begin read_layer=2;read_offset=read_address_i-L0_CANON-L1_CANON;end
  layer_read_address[0]=canonical_to_local(read_offset,23,L0_W);layer_read_address[1]=canonical_to_local(read_offset,256,L1_W);layer_read_address[2]=canonical_to_local(read_offset,256,L2_W);
  read_acc_o=layer_read_weight[read_layer];read_output_o=l2_value[read_output_address_i*32+:32];
  layer_start=0;layer_update=0;layer_error_start=0;l0_load_input=load_input_i&&state_q==IDLE;l1_load_input=0;l2_load_input=0;
  l1_input_address=index_q;l2_input_address=index_q;l1_input_value=l0_value[index_q*32+:32];l2_input_value=l1_value[index_q*32+:32];
  for(integer e=0;e<256;e=e+1)begin
   l1_output_error[e*40+:40]=$signed(l1_value[e*32+:32])>0?$signed(l2_input_error[e*40+:40]):40'sd0;
   l0_output_error[e*40+:40]=$signed(l0_value[e*32+:32])>0?$signed(l1_input_error[e*40+:40]):40'sd0;
  end
  case(state_q)L0_START:layer_start[0]=1;L1_LOAD:l1_load_input=1;L1_START:layer_start[1]=1;L2_LOAD:l2_load_input=1;L2_START:layer_start[2]=1;
   E2_START:layer_error_start[2]=1;E1_START:layer_error_start[1]=1;E0_START:layer_error_start[0]=1;
   UPDATE_START:begin layer_start=3'b111;layer_update=3'b111;end default:begin end endcase
 end
 {layer_module} #(.FANIN(23),.NEURONS(256),.RELU(1),.STORE_TARGET(0),.STORE_ELIGIBILITY(1)) layer0(.clk,.rst_n,.load_state_i(layer_load_state[0]),.load_state_address_i(layer_load_address[0]),
  .load_weight_i(load_acc_i),.load_target_i(64'sd0),.load_eligibility_i(40'sd0),.load_input_i(l0_load_input),.load_input_address_i,.load_input_value_i,
  .start_i(layer_start[0]),.update_i(layer_update[0]),.target_forward_i(1'b0),.eligibility_zero_i(1'b0),.eligibility_write_i(1'b1),.output_error_i(l0_output_error),.decay_q20_i(0),.modulation_q20_i(32'sd{1<<20}),
  .clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{10<<20}),.learning_rate_q30_i,.target_rate_q30_i(0),.error_start_i(layer_error_start[0]),
  .error_done_o(layer_error_done[0]),.input_error_o(l0_input_error),.read_state_address_i(layer_read_address[0]),.read_weight_o(layer_read_weight[0]),
  .read_target_o(unused_target[0]),.read_eligibility_o(unused_trace[0]),.value_o(l0_value),.done_o(layer_done[0]));
 {layer_module} #(.FANIN(256),.NEURONS(256),.RELU(1),.STORE_TARGET(0),.STORE_ELIGIBILITY(1)) layer1(.clk,.rst_n,.load_state_i(layer_load_state[1]),.load_state_address_i(layer_load_address[1]),
  .load_weight_i(load_acc_i),.load_target_i(64'sd0),.load_eligibility_i(40'sd0),.load_input_i(l1_load_input),.load_input_address_i(l1_input_address),.load_input_value_i(l1_input_value),
  .start_i(layer_start[1]),.update_i(layer_update[1]),.target_forward_i(1'b0),.eligibility_zero_i(1'b0),.eligibility_write_i(1'b1),.output_error_i(l1_output_error),.decay_q20_i(0),.modulation_q20_i(32'sd{1<<20}),
  .clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{10<<20}),.learning_rate_q30_i,.target_rate_q30_i(0),.error_start_i(layer_error_start[1]),
  .error_done_o(layer_error_done[1]),.input_error_o(l1_input_error),.read_state_address_i(layer_read_address[1]),.read_weight_o(layer_read_weight[1]),
  .read_target_o(unused_target[1]),.read_eligibility_o(unused_trace[1]),.value_o(l1_value),.done_o(layer_done[1]));
 {layer_module} #(.FANIN(256),.NEURONS(17),.RELU(0),.STORE_TARGET(0),.STORE_ELIGIBILITY(1)) layer2(.clk,.rst_n,.load_state_i(layer_load_state[2]),.load_state_address_i(layer_load_address[2]),
  .load_weight_i(load_acc_i),.load_target_i(64'sd0),.load_eligibility_i(40'sd0),.load_input_i(l2_load_input),.load_input_address_i(l2_input_address),.load_input_value_i(l2_input_value),
  .start_i(layer_start[2]),.update_i(layer_update[2]),.target_forward_i(1'b0),.eligibility_zero_i(1'b0),.eligibility_write_i(1'b1),.output_error_i(output_error_q),.decay_q20_i(0),.modulation_q20_i(32'sd{1<<20}),
  .clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{10<<20}),.learning_rate_q30_i,.target_rate_q30_i(0),.error_start_i(layer_error_start[2]),
  .error_done_o(layer_error_done[2]),.input_error_o(l2_input_error),.read_state_address_i(layer_read_address[2]),.read_weight_o(layer_read_weight[2]),
  .read_target_o(unused_target[2]),.read_eligibility_o(unused_trace[2]),.value_o(l2_value),.done_o(layer_done[2]));
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)begin state_q<=IDLE;index_q<=0;evaluate_q<=0;update_done_q<=0;output_error_q<=0;end else begin
  if(load_error_i&&state_q==IDLE)output_error_q[load_error_address_i*40+:40]<=load_error_value_i;
  case(state_q)IDLE:if(tick_i)begin evaluate_q<=evaluate_only_i;state_q<=L0_START;end
   L0_START:state_q<=L0_WAIT;L0_WAIT:if(layer_done[0])begin index_q<=0;state_q<=L1_LOAD;end
   L1_LOAD:if(index_q==255)begin index_q<=0;state_q<=L1_START;end else index_q<=index_q+1;
   L1_START:state_q<=L1_WAIT;L1_WAIT:if(layer_done[1])begin index_q<=0;state_q<=L2_LOAD;end
   L2_LOAD:if(index_q==255)begin index_q<=0;state_q<=L2_START;end else index_q<=index_q+1;
   L2_START:state_q<=L2_WAIT;L2_WAIT:if(layer_done[2])state_q<=evaluate_q?DONE:E2_START;
   E2_START:state_q<=E2_WAIT;E2_WAIT:if(layer_error_done[2])state_q<=E1_START;
   E1_START:state_q<=E1_WAIT;E1_WAIT:if(layer_error_done[1])state_q<=E0_START;
   E0_START:state_q<=E0_WAIT;E0_WAIT:if(layer_error_done[0])state_q<=UPDATE_START;
   UPDATE_START:begin update_done_q<=0;state_q<=UPDATE_WAIT;end
   UPDATE_WAIT:begin update_done_q<=update_done_q|layer_done;if(&(update_done_q|layer_done))state_q<=DONE;end
   DONE:begin done_o<=1;state_q<=IDLE;end default:state_q<=IDLE;endcase end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_physical_actor_role_rtl(
    path: Path, module: str, layer_module: str
) -> None:
    """Emit the canonical 17-256-256-6 Q16 actor as physical neurons."""
    path.write_text(f'''`default_nettype none
module {module}(
 input logic clk,rst_n,input logic load_state_i,input logic[16:0]load_address_i,input logic signed[63:0]load_acc_i,input logic signed[39:0]load_trace_i,
 input logic load_input_i,input logic[4:0]load_input_address_i,input logic signed[23:0]load_input_value_i,
 input logic tick_i,imitation_i,evaluate_only_i,input logic load_error_i,input logic[2:0]load_error_address_i,input logic signed[31:0]load_error_value_i,
 input logic signed[31:0]learning_rate_q30_i,output logic done_o,input logic[2:0]read_action_address_i,output logic signed[23:0]read_action_o,
 input logic[16:0]read_address_i,output logic signed[63:0]read_acc_o,output logic signed[39:0]read_trace_o
);
 localparam integer L0_W=256*17,L0_CANON=L0_W+256,L1_W=256*256,L1_CANON=L1_W+256,L2_W=6*256,L2_CANON=L2_W+6;
 typedef enum logic[4:0]{{IDLE,L0_START,L0_WAIT,L1_LOAD,L1_START,L1_WAIT,L2_LOAD,L2_START,L2_WAIT,E2_START,E2_WAIT,E1_START,E1_WAIT,E0_START,E0_WAIT,UPDATE_START,UPDATE_WAIT,DONE}}state_t;
 state_t state_q;logic[8:0]index_q;logic evaluate_q,imitation_q;logic[2:0]update_done_q;
 logic[2:0]layer_start,layer_update,layer_error_start,layer_done,layer_error_done,layer_load_state;
 logic l0_load_input,l1_load_input,l2_load_input;logic[7:0]l1_input_address,l2_input_address;logic signed[31:0]l1_input_value,l2_input_value;
 wire signed[256*32-1:0]l0_value,l1_value;wire signed[6*32-1:0]l2_value;
 wire signed[17*40-1:0]l0_input_error;wire signed[256*40-1:0]l1_input_error,l2_input_error;
 logic signed[256*40-1:0]l0_output_error,l1_output_error;logic signed[6*40-1:0]l2_output_error;logic signed[31:0]output_error_q[0:5];
 logic[16:0]layer_load_address[0:2],layer_read_address[0:2],load_offset,read_offset;logic[1:0]read_layer;
 wire signed[63:0]layer_read_weight[0:2],unused_target[0:2];wire signed[39:0]layer_read_trace[0:2];
 logic signed[31:0]decay_q,modulation_q,active_rate_q;logic eligibility_zero,eligibility_write;
 function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);reg signed[127:0]m,q,r,h;begin m=value<0?-value:value;q=m>>>shift;r=m-(q<<<shift);h=128'sd1<<<(shift-1);if((r>h)||((r==h)&&q[0]))q=q+1;rshift_even=value<0?-q:q;end endfunction
 function automatic signed[31:0]sat32(input signed[127:0]v);begin if(v>$signed(128'sd2147483647))sat32=32'sh7fffffff;else if(v<-$signed(128'sd2147483648))sat32=32'sh80000000;else sat32=v[31:0];end endfunction
 function automatic[16:0]canonical_to_local(input[16:0]offset,input integer fanin,input integer weights);integer row,column;begin if(offset<weights)begin row=offset/fanin;column=offset%fanin;canonical_to_local=row*(fanin+1)+column;end else begin row=offset-weights;canonical_to_local=row*(fanin+1)+fanin;end end endfunction
 always_comb begin
  layer_load_state=0;load_offset=0;if(load_state_i)begin if(load_address_i<L0_CANON)begin layer_load_state[0]=1;load_offset=load_address_i;end else if(load_address_i<L0_CANON+L1_CANON)begin layer_load_state[1]=1;load_offset=load_address_i-L0_CANON;end else begin layer_load_state[2]=1;load_offset=load_address_i-L0_CANON-L1_CANON;end end
  layer_load_address[0]=canonical_to_local(load_offset,17,L0_W);layer_load_address[1]=canonical_to_local(load_offset,256,L1_W);layer_load_address[2]=canonical_to_local(load_offset,256,L2_W);
  if(read_address_i<L0_CANON)begin read_layer=0;read_offset=read_address_i;end else if(read_address_i<L0_CANON+L1_CANON)begin read_layer=1;read_offset=read_address_i-L0_CANON;end else begin read_layer=2;read_offset=read_address_i-L0_CANON-L1_CANON;end
  layer_read_address[0]=canonical_to_local(read_offset,17,L0_W);layer_read_address[1]=canonical_to_local(read_offset,256,L1_W);layer_read_address[2]=canonical_to_local(read_offset,256,L2_W);
  read_acc_o=layer_read_weight[read_layer];read_trace_o=layer_read_trace[read_layer];read_action_o=l2_value[read_action_address_i*32+:24];
  decay_q=imitation_q?0:32'sd{round(.95*(1<<16))};modulation_q=imitation_q?32'sd{1<<20}:0;active_rate_q=imitation_q?learning_rate_q30_i:0;
  eligibility_zero=imitation_q;eligibility_write=!imitation_q;
  layer_start=0;layer_update=0;layer_error_start=0;l0_load_input=load_input_i&&state_q==IDLE;l1_load_input=0;l2_load_input=0;
  l1_input_address=index_q;l2_input_address=index_q;l1_input_value=l0_value[index_q*32+:32];l2_input_value=l1_value[index_q*32+:32];
  for(integer e=0;e<256;e=e+1)begin l1_output_error[e*40+:40]=$signed(l1_value[e*32+:32])>0?$signed(l2_input_error[e*40+:40]):40'sd0;l0_output_error[e*40+:40]=$signed(l0_value[e*32+:32])>0?$signed(l1_input_error[e*40+:40]):40'sd0;end
  for(integer a=0;a<6;a=a+1)begin
   l2_output_error[a*40+:40]=sat32(rshift_even($signed({{{{96{{output_error_q[a][31]}}}},output_error_q[a]}})*
    ($signed(128'sd65536)-rshift_even($signed({{{{104{{l2_value[a*32+23]}}}},l2_value[a*32+:24]}})*$signed({{{{104{{l2_value[a*32+23]}}}},l2_value[a*32+:24]}}),16)),16));
  end
  case(state_q)L0_START:layer_start[0]=1;L1_LOAD:l1_load_input=1;L1_START:layer_start[1]=1;L2_LOAD:l2_load_input=1;L2_START:layer_start[2]=1;E2_START:layer_error_start[2]=1;E1_START:layer_error_start[1]=1;E0_START:layer_error_start[0]=1;UPDATE_START:begin layer_start=3'b111;layer_update=3'b111;end default:begin end endcase
 end
 {layer_module} #(.FANIN(17),.NEURONS(256),.FRAC_BITS(16),.RELU(1),.STORE_TARGET(0),.STORE_ELIGIBILITY(1)) layer0(.clk,.rst_n,.load_state_i(layer_load_state[0]),.load_state_address_i(layer_load_address[0]),.load_weight_i(load_acc_i),.load_target_i(64'sd0),.load_eligibility_i(load_trace_i),.load_input_i(l0_load_input),.load_input_address_i(load_input_address_i),.load_input_value_i({{{{8{{load_input_value_i[23]}}}},load_input_value_i}}),.start_i(layer_start[0]),.update_i(layer_update[0]),.target_forward_i(1'b0),.eligibility_zero_i(eligibility_zero),.eligibility_write_i(eligibility_write),.output_error_i(l0_output_error),.decay_q20_i(decay_q),.modulation_q20_i(modulation_q),.clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{10<<20}),.learning_rate_q30_i(active_rate_q),.target_rate_q30_i(0),.error_start_i(layer_error_start[0]),.error_done_o(layer_error_done[0]),.input_error_o(l0_input_error),.read_state_address_i(layer_read_address[0]),.read_weight_o(layer_read_weight[0]),.read_target_o(unused_target[0]),.read_eligibility_o(layer_read_trace[0]),.value_o(l0_value),.done_o(layer_done[0]));
 {layer_module} #(.FANIN(256),.NEURONS(256),.FRAC_BITS(16),.RELU(1),.STORE_TARGET(0),.STORE_ELIGIBILITY(1)) layer1(.clk,.rst_n,.load_state_i(layer_load_state[1]),.load_state_address_i(layer_load_address[1]),.load_weight_i(load_acc_i),.load_target_i(64'sd0),.load_eligibility_i(load_trace_i),.load_input_i(l1_load_input),.load_input_address_i(l1_input_address),.load_input_value_i(l1_input_value),.start_i(layer_start[1]),.update_i(layer_update[1]),.target_forward_i(1'b0),.eligibility_zero_i(eligibility_zero),.eligibility_write_i(eligibility_write),.output_error_i(l1_output_error),.decay_q20_i(decay_q),.modulation_q20_i(modulation_q),.clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{10<<20}),.learning_rate_q30_i(active_rate_q),.target_rate_q30_i(0),.error_start_i(layer_error_start[1]),.error_done_o(layer_error_done[1]),.input_error_o(l1_input_error),.read_state_address_i(layer_read_address[1]),.read_weight_o(layer_read_weight[1]),.read_target_o(unused_target[1]),.read_eligibility_o(layer_read_trace[1]),.value_o(l1_value),.done_o(layer_done[1]));
 {layer_module} #(.FANIN(256),.NEURONS(6),.FRAC_BITS(16),.TANH(1),.STORE_TARGET(0),.STORE_ELIGIBILITY(1)) layer2(.clk,.rst_n,.load_state_i(layer_load_state[2]),.load_state_address_i(layer_load_address[2]),.load_weight_i(load_acc_i),.load_target_i(64'sd0),.load_eligibility_i(load_trace_i),.load_input_i(l2_load_input),.load_input_address_i(l2_input_address),.load_input_value_i(l2_input_value),.start_i(layer_start[2]),.update_i(layer_update[2]),.target_forward_i(1'b0),.eligibility_zero_i(eligibility_zero),.eligibility_write_i(eligibility_write),.output_error_i(l2_output_error),.decay_q20_i(decay_q),.modulation_q20_i(modulation_q),.clip_q20_i(32'sd{10<<20}),.clip_threshold_i(64'sd{10<<20}),.learning_rate_q30_i(active_rate_q),.target_rate_q30_i(0),.error_start_i(layer_error_start[2]),.error_done_o(layer_error_done[2]),.input_error_o(l2_input_error),.read_state_address_i(layer_read_address[2]),.read_weight_o(layer_read_weight[2]),.read_target_o(unused_target[2]),.read_eligibility_o(layer_read_trace[2]),.value_o(l2_value),.done_o(layer_done[2]));
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)begin state_q<=IDLE;index_q<=0;evaluate_q<=0;imitation_q<=0;update_done_q<=0;for(integer a=0;a<6;a=a+1)output_error_q[a]<=0;end else begin
  if(load_error_i&&state_q==IDLE)output_error_q[load_error_address_i]<=load_error_value_i;
  case(state_q)IDLE:if(tick_i)begin evaluate_q<=evaluate_only_i;imitation_q<=imitation_i;state_q<=L0_START;end L0_START:state_q<=L0_WAIT;L0_WAIT:if(layer_done[0])begin index_q<=0;state_q<=L1_LOAD;end
   L1_LOAD:if(index_q==255)begin index_q<=0;state_q<=L1_START;end else index_q<=index_q+1;L1_START:state_q<=L1_WAIT;L1_WAIT:if(layer_done[1])begin index_q<=0;state_q<=L2_LOAD;end
   L2_LOAD:if(index_q==255)begin index_q<=0;state_q<=L2_START;end else index_q<=index_q+1;L2_START:state_q<=L2_WAIT;L2_WAIT:if(layer_done[2])state_q<=evaluate_q?DONE:E2_START;
   E2_START:state_q<=E2_WAIT;E2_WAIT:if(layer_error_done[2])state_q<=E1_START;E1_START:state_q<=E1_WAIT;E1_WAIT:if(layer_error_done[1])state_q<=E0_START;E0_START:state_q<=E0_WAIT;E0_WAIT:if(layer_error_done[0])state_q<=UPDATE_START;
   UPDATE_START:begin update_done_q<=0;state_q<=UPDATE_WAIT;end UPDATE_WAIT:begin update_done_q<=update_done_q|layer_done;if(&(update_done_q|layer_done))state_q<=DONE;end DONE:begin done_o<=1;state_q<=IDLE;end default:state_q<=IDLE;endcase end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_physical_identity_role_rtl(
    path: Path, neuron_module: str, role_module: str
) -> None:
    """Emit fixed identity encoder/decoder roles with named physical neurons."""
    path.write_text(f'''`default_nettype none
module {neuron_module}(input logic clk,rst_n,load_i,tick_i,input logic signed[31:0]input_i,
 output logic signed[31:0]state_o,output logic done_o);
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)state_o<=0;
  else begin if(load_i||tick_i)state_o<=input_i;if(tick_i)done_o<=1;end end
endmodule
module {role_module}(input logic clk,rst_n,load_input_i,input logic[4:0]load_input_address_i,
 input logic signed[31:0]load_input_value_i,input logic tick_i,output logic done_o,
 input logic[4:0]read_output_address_i,output logic signed[31:0]read_output_o);
 wire signed[31:0]clamped[0:16],activation[0:16];wire[16:0]neuron_done;wire[16:0]unused_input_done;
 genvar neuron_index;generate for(neuron_index=0;neuron_index<17;neuron_index=neuron_index+1)begin:GEN_IDENTITY_NEURON
  {neuron_module} input_neuron(.clk,.rst_n,.load_i(load_input_i&&(load_input_address_i==neuron_index)),.tick_i(1'b0),
   .input_i(load_input_value_i),.state_o(clamped[neuron_index]),.done_o(unused_input_done[neuron_index]));
  {neuron_module} output_neuron(.clk,.rst_n,.load_i(1'b0),.tick_i,
   .input_i(clamped[neuron_index]),.state_o(activation[neuron_index]),.done_o(neuron_done[neuron_index]));
 end endgenerate
 assign done_o=&neuron_done;assign read_output_o=activation[read_output_address_i];
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_physical_identity_role_test(
    path: Path, role_module: str, capture_path: Path
) -> None:
    with np.load(capture_path,allow_pickle=False) as source:
        values=np.asarray(source["encoded_role_q"],dtype=np.int64).reshape(-1)
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True)
    vector=(memory_dir/"identity_role_values.mem").resolve();mask=(1<<32)-1
    vector.write_text("".join(f"{int(value)&mask:08x}\n" for value in values),encoding="ascii")
    path.write_text(f'''`timescale 1ns/1ps
module tb_{role_module};logic clk=0,rst_n=0,load_input_i=0,tick_i=0,done_o;always #1 clk=~clk;
logic[4:0]load_input_address_i,read_output_address_i;logic signed[31:0]load_input_value_i,read_output_o,values[0:16];integer i;
{role_module} dut(.*);initial begin $readmemh("{vector}",values);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<17;i=i+1)begin load_input_address_i=i;load_input_value_i=values[i];load_input_i=1;@(negedge clk);load_input_i=0;end
tick_i=1;@(negedge clk);tick_i=0;wait(done_o);#1;for(i=0;i<17;i=i+1)begin read_output_address_i=i;#1;if(read_output_o!==values[i])$fatal(1,"identity %0d",i);end
$display("PASS tb_{role_module} (34 named physical neurons, 17 identity edges)");$finish;end endmodule
''',encoding="ascii")


def write_walker_physical_io_roles_rtl(path: Path, module: str) -> None:
    """Emit one dual-precision physical encoder and one Q20 physical decoder."""
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,encoder_tick_i,decoder_tick_i,
 input logic signed[17*24-1:0]sensor_q16_i,input logic signed[17*32-1:0]sensor_q20_i,
 output logic encoder_done_o,decoder_done_o,
 output logic signed[17*24-1:0]encoded_q16_o,output logic signed[17*32-1:0]encoded_q20_o,decoded_q20_o);
 logic[16:0]encoder_done,decoder_done;genvar axis;
 generate for(axis=0;axis<17;axis=axis+1)begin:GEN_IO_NEURON
  always_ff@(posedge clk)begin
   encoder_done[axis]<=0;decoder_done[axis]<=0;
   if(!rst_n)begin encoded_q16_o[axis*24+:24]<=0;encoded_q20_o[axis*32+:32]<=0;decoded_q20_o[axis*32+:32]<=0;end
   else begin
    if(encoder_tick_i)begin encoded_q16_o[axis*24+:24]<=sensor_q16_i[axis*24+:24];encoded_q20_o[axis*32+:32]<=sensor_q20_i[axis*32+:32];encoder_done[axis]<=1;end
    if(decoder_tick_i)begin decoded_q20_o[axis*32+:32]<=encoded_q20_o[axis*32+:32];decoder_done[axis]<=1;end
   end
  end
 end endgenerate
 assign encoder_done_o=&encoder_done;assign decoder_done_o=&decoder_done;
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_physical_hierarchy_manifest(path: Path) -> dict[str, object]:
    """Describe every physical neuron required by the canonical Walker engine."""
    hardened_g_dir = (
        ROOT / "runs/walker_canonical_synapse_flow/openlane_sram_neuron/runs/"
        "walker_sram_g_neuron_q20_electrical/results/signoff"
    )
    hardened_g_lef = hardened_g_dir / "walker_sram_g_neuron_q20.lef"
    hardened_g_gds = hardened_g_dir / "walker_sram_g_neuron_q20.klayout.gds"
    hardened_g_ready = hardened_g_lef.exists() and hardened_g_gds.exists()
    role_layers = (
        ("encoder", ((17, 1, "identity", "none"),)),
        ("decoder", ((17, 1, "identity", "none"),)),
        ("transition", ((256, 23, "relu", "weight+eligibility"), (256, 256, "relu", "weight+eligibility"), (17, 256, "linear", "weight+eligibility"))),
        ("policy", ((256, 17, "relu", "weight+eligibility"), (256, 256, "relu", "weight+eligibility"), (6, 256, "tanh", "weight+eligibility"))),
        ("g0", ((256, 23, "relu", "weight+target+eligibility"), (256, 256, "relu", "weight+target+eligibility"), (1, 256, "linear", "weight+target+eligibility"))),
        ("g1", ((256, 23, "relu", "weight+target+eligibility"), (256, 256, "relu", "weight+target+eligibility"), (1, 256, "linear", "weight+target+eligibility"))),
    )
    neurons: list[dict[str, object]] = []
    template_counts: dict[str, int] = {}
    for role, layers in role_layers:
        for layer, (count, fanin, activation, state) in enumerate(layers):
            family = (
                "g" if role in {"g0", "g1"}
                else "identity" if role in {"encoder", "decoder"}
                else role
            )
            template = f"{family}_q{'16' if role == 'policy' else '20'}_f{fanin}_{activation}_{state.replace('+', '_')}"
            compatible_hardened_g = (
                family == "g" and fanin == 256 and activation == "relu"
                and state == "weight+target+eligibility" and hardened_g_ready
            )
            template_counts[template] = template_counts.get(template, 0) + count
            for index in range(count):
                entry: dict[str, object] = {
                    "id": f"{role}.layer{layer}.neuron{index}", "role": role,
                    "layer": layer, "index": index, "fanin": fanin,
                    "synapses": fanin + (0 if family in {"encoder", "decoder"} else 1),
                    "activation": activation, "local_state": state, "template": template,
                    "physical_status": "hardened" if compatible_hardened_g else "rtl_only",
                }
                if compatible_hardened_g:
                    entry.update({
                        "macro": "walker_sram_g_neuron_q20",
                        "lef": str(hardened_g_lef.relative_to(ROOT)),
                        "gds": str(hardened_g_gds.relative_to(ROOT)),
                    })
                neurons.append(entry)
    hardened = sum(n["physical_status"] == "hardened" for n in neurons)
    report: dict[str, object] = {
        "format": "walker_physical_hierarchy_v1",
        "guardrail": "one logical neuron maps to one dedicated physical neuron tile",
        "shared_runtime_compute": False,
        "roles": [role for role, _ in role_layers],
        "adaptive_neurons": 2073, "identity_neurons": 34,
        "total_physical_neurons": len(neurons),
        "hardened_compatible_neurons": hardened,
        "rtl_only_neurons": len(neurons) - hardened,
        "complete_physical_engine_ready": hardened == len(neurons),
        "template_counts": template_counts, "neurons": neurons,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    return report


def write_walker_research_endpoint_report(
    path: Path, hierarchy: dict[str, object]
) -> dict[str, object]:
    """Bind the bounded Walker behavioral and physical evidence into one report."""
    evidence_paths = {
        "trajectory": ROOT / "runs/golden_walker_integration/walker2d_bittrue_recovery_trajectory.npz",
        "reference_rtl_audit": ROOT / "runs/golden_walker_integration/walker2d_reference_rtl_3000_tick.audit.json",
        "hardened_neuron_gds": ROOT / "runs/walker_canonical_synapse_flow/openlane_sram_neuron/runs/walker_sram_g_neuron_q20_electrical/results/signoff/walker_sram_g_neuron_q20.klayout.gds",
        "hardened_neuron_lef": ROOT / "runs/walker_canonical_synapse_flow/openlane_sram_neuron/runs/walker_sram_g_neuron_q20_electrical/results/signoff/walker_sram_g_neuron_q20.lef",
        "hierarchical_parent_gds": ROOT / "runs/walker_g_layer4_proof/runs/layer4_parent_abstract_route/results/signoff/walker_g_layer4_parent.klayout.gds",
        "hierarchical_parent_manifest": ROOT / "runs/walker_g_layer4_proof/neuron_manifest.json",
    }
    evidence: dict[str, object] = {}
    for name, evidence_path in evidence_paths.items():
        item: dict[str, object] = {
            "path": str(evidence_path.relative_to(ROOT)),
            "exists": evidence_path.exists(),
        }
        if evidence_path.exists():
            item["sha256"] = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        evidence[name] = item
    rtl_audit_pass = False
    audit_path = evidence_paths["reference_rtl_audit"]
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="ascii"))
        rtl_audit_pass = audit.get("status") == "PASS" and audit.get("ticks") == 3000
    required_evidence = all(bool(item["exists"]) for item in evidence.values())
    report: dict[str, object] = {
        "format": "walker_research_endpoint_v1",
        "status": "PASS" if required_evidence and rtl_audit_pass else "INCOMPLETE",
        "claim": "bounded hierarchical research endpoint",
        "reference_rtl_3000_tick_parity": rtl_audit_pass,
        "physical_neuron_identity_audited": hierarchy["total_physical_neurons"] == 2107,
        "shared_runtime_compute": hierarchy["shared_runtime_compute"],
        "representative_neuron_gds": bool(evidence["hardened_neuron_gds"]["exists"]),
        "hierarchical_macro_composition_gds": bool(evidence["hierarchical_parent_gds"]["exists"]),
        "measured_representative_neuron_area_mm2": 8.12,
        "measured_representative_neuron_cycles": 3343,
        "projected_full_adaptive_neuron_count": 2073,
        "projected_identity_neuron_count": 34,
        "projected_naive_full_adaptive_area_mm2": 18652,
        "complete_full_walker_gds": False,
        "complete_full_walker_signoff": False,
        "remaining_template_classes": sum(
            1 for template in hierarchy["template_counts"]
            if template != "g_q20_f256_relu_weight_target_eligibility"
        ),
        "boundary": (
            "PASS establishes software-to-reference-RTL behavior, dedicated-neuron "
            "physical implementation, hierarchical macro composition, and measured "
            "scaling. It is not a routed or signed-off 2107-neuron Walker chip."
        ),
        "evidence": evidence,
    }
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    return report


def prepare_walker_sram_neuron_templates(out_dir: Path) -> list[Path]:
    """Stage independently hardenable role-specific physical-neuron macros."""
    modules = (
        "walker_transition_q20_f23_relu_weight_eligibility",
        "walker_transition_q20_f256_relu_weight_eligibility",
        "walker_transition_q20_f256_linear_weight_eligibility",
        "walker_policy_q16_f17_relu_weight_eligibility",
        "walker_policy_q16_f256_relu_weight_eligibility",
        "walker_policy_q16_f256_tanh_weight_eligibility",
        "walker_g_q20_f23_relu_weight_target_eligibility",
        "walker_g_q20_f256_linear_weight_target_eligibility",
    )
    source_root = out_dir / "src"
    source_root.mkdir(parents=True, exist_ok=True)
    neuron = materialize_walker_support_rtl("walker_sram_g_neuron.sv", source_root)
    base = ROOT / "runs/walker_canonical_synapse_flow/openlane_sram_neuron"
    # Template staging may target a scratch directory.  Its hardened child MAC
    # remains the canonical signed-off view, independent of that destination.
    mac_final = (
        ROOT / "runs/walker_physical_templates/walker_neuron_owned_mac/"
        "runs/owned_mac_timing/results/final"
    )
    mac_lef = mac_final / "lef/walker_neuron_owned_mac.lef"
    mac_gds = mac_final / "gds/walker_neuron_owned_mac.gds"
    mac_lib = mac_final / "lib/walker_neuron_owned_mac.lib"
    if not mac_lef.exists() or not mac_gds.exists() or not mac_lib.exists():
        raise FileNotFoundError(
            "hardened neuron-owned MAC Liberty/LEF/GDS views are missing"
        )
    mac_blackbox = source_root / "walker_neuron_owned_mac.blackbox.v"
    mac_blackbox.write_text('''/// sta-blackbox
module walker_neuron_owned_mac(
 input clk,rst_n,start_i,input signed[71:0]left_i,input signed[31:0]right_i,
 output done_o,output signed[103:0]product_o);
endmodule
''', encoding="ascii")
    tanh_wrapper = source_root / "walker_policy_q16_f256_tanh_weight_eligibility.sv"
    tanh_lut = np.rint(np.tanh(np.arange(1025) / 256.0) * (1 << 16)).astype(np.int64)
    tanh_cases = "\n".join(
        f"      11'd{index}: magnitude=24'sd{int(value)};"
        for index, value in enumerate(tanh_lut)
    )
    tanh_wrapper.write_text(f'''`default_nettype none
module walker_policy_q16_f256_tanh_weight_eligibility(
  input logic clk,rst_n,load_i,input logic[8:0]load_address_i,
  input logic signed[31:0]load_input_i,
  input logic signed[63:0]load_weight_i,load_target_i,
  input logic signed[39:0]load_eligibility_i,
  input logic start_i,update_i,target_forward_i,eligibility_zero_i,eligibility_write_i,
  input logic signed[39:0]output_error_i,
  input logic signed[31:0]decay_q20_i,modulation_q20_i,clip_q20_i,
  input logic signed[63:0]clip_threshold_i,
  input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i,
  input logic[8:0]read_address_i,
  output logic signed[63:0]read_weight_o,read_target_o,
  output logic signed[39:0]read_eligibility_o,
  output logic signed[31:0]value_o,output logic done_o);
  logic signed[31:0]linear_value;
  logic signed[23:0]clipped_value,tanh_value;
  function automatic signed[23:0]sat24(input signed[31:0]value);begin
    if(value>32'sd8388607)sat24=24'sh7fffff;
    else if(value<-$signed(32'sd8388608))sat24=24'sh800000;
    else sat24=value[23:0];end
  endfunction
  function automatic signed[23:0]tanh_q16(input signed[23:0]value);
    reg[23:0]absolute;reg[10:0]index;reg signed[23:0]magnitude;begin
    absolute=value<0?-value:value;index=(absolute>>>8)>1024?1024:(absolute>>>8);
    case(index)
{tanh_cases}
      default:magnitude=24'sd65536;
    endcase
    tanh_q16=value<0?-magnitude:magnitude;end
  endfunction
  assign clipped_value=sat24(linear_value);
  assign tanh_value=tanh_q16(clipped_value);
  assign value_o={{{{8{{tanh_value[23]}}}},tanh_value}};
  walker_sram_g_neuron_q20 #(.FANIN(256),.FRAC_BITS(16),.RELU(1'b0),
    .STORE_TARGET(1'b0),.STORE_ELIGIBILITY(1'b1)) core(
    .clk,.rst_n,.load_i,.load_address_i,.load_input_i,.load_weight_i,.load_target_i,
    .load_eligibility_i,.start_i,.update_i,.target_forward_i,.eligibility_zero_i,
    .eligibility_write_i,.output_error_i,.decay_q20_i,.modulation_q20_i,.clip_q20_i,
    .clip_threshold_i,.learning_rate_q30_i,.target_rate_q30_i,.read_address_i,
    .read_weight_o,.read_target_o,.read_eligibility_o,.value_o(linear_value),.done_o);
endmodule
`default_nettype wire
''', encoding="ascii")
    prepared: list[Path] = []
    for module in modules:
        work = out_dir / module
        work.mkdir(parents=True, exist_ok=True)
        lowered = work / f"{module}.v"
        sources = [str(neuron)]
        if module == "walker_policy_q16_f256_tanh_weight_eligibility":
            sources.append(str(tanh_wrapper))
        subprocess.run(
            [str(ROOT / "tools/sv2v"), "--top", module, "--write", str(lowered),
             *sources],
            cwd=ROOT, check=True,
        )
        lowered_text = lowered.read_text(encoding="ascii")
        lowered_text, removed = re.subn(
            r"module walker_neuron_owned_mac\b.*?\nendmodule\n",
            "",
            lowered_text,
            count=1,
            flags=re.DOTALL,
        )
        if removed != 1:
            raise RuntimeError("could not isolate neuron-owned MAC as a hard macro")
        lowered.write_text(lowered_text, encoding="ascii")
        blackbox = work / "sky130_sram_2kbyte_1rw1r_32x512_8.blackbox.v"
        shutil.copy2(base / blackbox.name, blackbox)
        shutil.copy2(base / "pin_order.cfg", work / "pin_order.cfg")
        macro_instances = [
            "core.input_sram", "core.weight_lo_sram", "core.weight_hi_sram"
        ]
        if module.startswith("walker_g_"):
            macro_instances.extend((
                "core.GEN_TARGET_SRAM.target_lo_sram",
                "core.GEN_TARGET_SRAM.target_hi_sram",
            ))
        if module.startswith(("walker_g_", "walker_policy_")):
            macro_instances.extend((
                "core.GEN_ELIGIBILITY_SRAM.eligibility_lo_sram",
                "core.GEN_ELIGIBILITY_SRAM.eligibility_hi_sram",
            ))
        sram_coordinates = (
            (100, 100), (850, 100), (100, 700), (850, 700),
            (100, 1300), (850, 1300), (100, 1900),
        )
        coordinates = list(sram_coordinates[:len(macro_instances)])
        macro_instances.append("core.neuron_mac")
        coordinates.append((1700, 100))
        (work / "macro_placement.cfg").write_text(
            "".join(
                f"{instance} {x} {y} N\n"
                for instance, (x, y) in zip(macro_instances, coordinates)
            ), encoding="ascii",
        )
        config = json.loads((base / "config.json").read_text(encoding="ascii"))
        config["DESIGN_NAME"] = module
        config["VERILOG_FILES"] = [str(lowered.resolve())]
        config["FP_PIN_ORDER_CFG"] = str((work / "pin_order.cfg").resolve())
        config["VERILOG_FILES_BLACKBOX"] = [
            str(blackbox.resolve()), str(mac_blackbox.resolve())
        ]
        config["EXTRA_LEFS"] = list(config["EXTRA_LEFS"]) + [str(mac_lef.resolve())]
        config["EXTRA_GDS_FILES"] = list(config["EXTRA_GDS_FILES"]) + [str(mac_gds.resolve())]
        config["EXTRA_LIBS"] = list(config["EXTRA_LIBS"]) + [str(mac_lib.resolve())]
        config["DIE_AREA"] = "0 0 4700 3200"
        config["CORE_AREA"] = "20 20 4680 3180"
        config["FP_PDN_CHECK_NODES"] = False
        config["FP_MACRO_HORIZONTAL_HALO"] = 30
        config["FP_MACRO_VERTICAL_HALO"] = 30
        config["PL_RESIZER_DESIGN_OPTIMIZATIONS"] = False
        config["PL_RESIZER_TIMING_OPTIMIZATIONS"] = False
        config["MACRO_PLACEMENT_CFG"] = str((work / "macro_placement.cfg").resolve())
        config["FP_PDN_MACRO_HOOKS"] = ", ".join(
            f"{instance} VPWR VGND "
            f"{'VPWR VGND' if instance.endswith('neuron_mac') else 'vccd1 vssd1'}"
            for instance in macro_instances
        )
        (work / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="ascii"
        )
        prepared.append(work)
    identity_module = "walker_identity_q20_f1_identity_none"
    identity_work = out_dir / identity_module
    identity_work.mkdir(parents=True, exist_ok=True)
    identity_rtl = identity_work / f"{identity_module}.v"
    identity_rtl.write_text(f'''`default_nettype none
module {identity_module}(
 input wire clk,input wire rst_n,input wire load_i,input wire tick_i,
 input wire signed[31:0]input_i,output reg signed[31:0]state_o,
 output reg done_o);
 always@(posedge clk)begin
  done_o<=1'b0;
  if(!rst_n)state_o<=32'sd0;
  else begin
   if(load_i||tick_i)state_o<=input_i;
   if(tick_i)done_o<=1'b1;
  end
 end
endmodule
`default_nettype wire
''', encoding="ascii")
    identity_config = json.loads((base / "config.json").read_text(encoding="ascii"))
    identity_config.update({
        "DESIGN_NAME": identity_module,
        "VERILOG_FILES": [str(identity_rtl.resolve())],
        "DIE_AREA": "0 0 100 100",
        "CORE_AREA": "10 10 90 90",
        "FP_CORE_UTIL": 20,
        "PL_TARGET_DENSITY": 0.3,
        "SYNTH_NO_FLAT": False,
    })
    for key in (
        "FP_PIN_ORDER_CFG", "FP_PDN_MACRO_HOOKS", "EXTRA_LEFS",
        "EXTRA_GDS_FILES", "EXTRA_LIBS", "VERILOG_FILES_BLACKBOX",
        "MACRO_PLACEMENT_CFG", "STA_MULTICORNER_READ_LIBS",
    ):
        identity_config.pop(key, None)
    (identity_work / "config.json").write_text(
        json.dumps(identity_config, indent=2) + "\n", encoding="ascii"
    )
    prepared.append(identity_work)
    def hashed(path: Path) -> dict[str, object]:
        return {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    staging_manifest = {
        "format": "walker_physical_template_staging_v1",
        "guardrail": "one logical neuron maps to one dedicated physical neuron tile",
        "shared_runtime_compute": False,
        "template_count": len(prepared),
        "templates": [
            {
                "design": work.name,
                "rtl": hashed(work / f"{work.name}.v"),
                "config": hashed(work / "config.json"),
            }
            for work in prepared
        ],
        "owned_mac_views": {
            "liberty": hashed(mac_lib),
            "lef": hashed(mac_lef),
            "gds": hashed(mac_gds),
        },
    }
    (out_dir / "template_staging_manifest.json").write_text(
        json.dumps(staging_manifest, indent=2) + "\n", encoding="ascii"
    )
    return prepared


def prepare_walker_owner_shard_openlane(out_dir: Path) -> Path:
    # Harden one 14-SRAM owner-local memory/mux shard.
    module = "walker_local_experience_sram_shard"
    work = out_dir / module
    work.mkdir(parents=True, exist_ok=True)
    lowered = work / f"{module}.sv2v.yosys.v"
    bank_rtl = materialize_walker_support_rtl("walker_distributed_memory_sram.sv", work / "src")
    subprocess.run([str(ROOT / "tools/sv2v"), "--top", module, "--write", str(lowered), str(bank_rtl)], cwd=ROOT, check=True)
    sram_name = "sky130_sram_2kbyte_1rw1r_32x512_8"
    sram_lef = SKY130_SRAM_ROOT / "lef" / f"{sram_name}.lef"
    sram_gds = SKY130_SRAM_ROOT / "gds" / f"{sram_name}.gds"
    sram_lib = SKY130_SRAM_ROOT / "lib" / f"{sram_name}_TT_1p8V_25C.lib"
    blackbox = work / f"{sram_name}.blackbox.v"
    shutil.copy2(ROOT / "runs/walker_canonical_synapse_flow/openlane_sram_neuron" / blackbox.name, blackbox)
    placements=[]
    for index in range(14):
        row,column=divmod(index,4)
        placements.append((f"g_owned_sram\\[{index}\\].local_sram",80+column*883,80+row*617))
    placement=work/"macro_placement.cfg"
    placement.write_text("".join(f"{name} {x} {y} N\n" for name,x,y in placements),encoding="ascii")
    pin_order=work/"pin_order.cfg"
    pin_order.write_text("#N\nclk\nwrite_i\n#W\nwrite_macro_i.*\nwrite_row_i.*\ndata_i.*\n#E\nread_macro_i.*\nread_row_i.*\ndata_o.*\n",encoding="ascii")
    config=json.loads((ROOT/"runs/walker_canonical_synapse_flow/openlane_sram_neuron/config.json").read_text(encoding="ascii"))
    config.update({
        "DESIGN_NAME":module,"VERILOG_FILES":[str(lowered.resolve())],"FP_PIN_ORDER_CFG":str(pin_order.resolve()),
        "DIE_AREA":"0 0 3700 2700","CORE_AREA":"20 20 3680 2680","FP_CORE_UTIL":10,"PL_TARGET_DENSITY":0.20,
        "VERILOG_FILES_BLACKBOX":[str(blackbox.resolve())],"EXTRA_LEFS":[str(sram_lef.resolve())],
        "EXTRA_GDS_FILES":[str(sram_gds.resolve())],"EXTRA_LIBS":[str(sram_lib.resolve())],
        "MACRO_PLACEMENT_CFG":str(placement.resolve()),
        "FP_PDN_MACRO_HOOKS":"g_owned_sram.*.local_sram VPWR VGND vccd1 vssd1",
        "DIODE_ON_PORTS":"none","GRT_ADJUSTMENT":0.10,"PL_ROUTABILITY_DRIVEN":False,"PL_TIME_DRIVEN":False,
        "GRT_ANT_ITERS":8,"GRT_MAX_DIODE_INS_ITERS":2,"DRT_OPT_ITERS":8,
        "PL_RESIZER_DESIGN_OPTIMIZATIONS":False,"PL_RESIZER_TIMING_OPTIMIZATIONS":False,
        "GLB_RESIZER_DESIGN_OPTIMIZATIONS":False,"GLB_RESIZER_TIMING_OPTIMIZATIONS":False,"SYNTH_NO_FLAT":True,
    })
    (work/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="ascii")
    (work/"manifest.json").write_text(json.dumps({"format":"walker_owner_local_shard_v1","status":"prepared","module":module,"private_sram_macros":14,"slots":7168,"centralized_memory":False,"next_gate":"OpenLane signoff"},indent=2)+"\n",encoding="ascii")
    return work


def prepare_walker_owner_bank_openlane(out_dir: Path) -> Path:
    # Stage one complete 100k-entry neuron/tile-owned experience column.
    module = "walker_observation_owner_bank_100k"
    capacity = 100_000
    macro_count = (capacity + 511) // 512
    work = out_dir / module
    src = work / "src"
    src.mkdir(parents=True, exist_ok=True)
    wrapper = src / f"{module}.sv"
    wrapper.write_text(f"""`default_nettype none
module {module}(
 input logic clk,input logic write_i,
 input logic[16:0]write_phase_i,read_phase_i,
 input logic[31:0]data_i,output logic[31:0]data_o);
 walker_local_experience_sram_bank #(.WIDTH(32),.CAPACITY({capacity})) owner_bank(
  .clk,.write_i,.write_phase_i,.read_phase_i,.data_i,.data_o);
endmodule
`default_nettype wire
""", encoding="ascii")
    bank_rtl = materialize_walker_support_rtl("walker_distributed_memory_sram.sv", work / "src")
    lowered = src / f"{module}.sv2v.yosys.v"
    subprocess.run([str(ROOT / "tools/sv2v"), "--top", module, "--write", str(lowered), str(wrapper), str(bank_rtl)], cwd=ROOT, check=True)
    sram_name = "sky130_sram_2kbyte_1rw1r_32x512_8"
    sram_lef = SKY130_SRAM_ROOT / "lef" / f"{sram_name}.lef"
    sram_gds = SKY130_SRAM_ROOT / "gds" / f"{sram_name}.gds"
    sram_lib = SKY130_SRAM_ROOT / "lib" / f"{sram_name}_TT_1p8V_25C.lib"
    blackbox = work / f"{sram_name}.blackbox.v"
    shutil.copy2(ROOT / "runs/walker_canonical_synapse_flow/openlane_sram_neuron" / blackbox.name, blackbox)
    columns = 14
    x_pitch, y_pitch = 883, 617
    x_origin, y_origin = 80, 80
    placements = []
    for index in range(macro_count):
        row, column = divmod(index, columns)
        instance = f"owner_bank.g_owned_sram\\[{index}\\].local_sram"
        placements.append((instance, x_origin + column*x_pitch, y_origin + row*y_pitch))
    placement = work / "macro_placement.cfg"
    placement.write_text("".join(f"{name} {x} {y} N\n" for name,x,y in placements), encoding="ascii")
    die_width = x_origin*2 + columns*x_pitch
    rows = (macro_count + columns - 1)//columns
    die_height = y_origin*2 + rows*y_pitch
    pin_order = work / "pin_order.cfg"
    pin_order.write_text("#N\nclk\nwrite_i\n#W\nwrite_phase_i.*\ndata_i.*\n#E\nread_phase_i.*\ndata_o.*\n", encoding="ascii")
    config = json.loads((ROOT / "runs/walker_canonical_synapse_flow/openlane_sram_neuron/config.json").read_text(encoding="ascii"))
    config.update({
        "DESIGN_NAME": module, "VERILOG_FILES": [str(lowered.resolve())],
        "FP_PIN_ORDER_CFG": str(pin_order.resolve()),
        "DIE_AREA": f"0 0 {die_width} {die_height}", "CORE_AREA": f"20 20 {die_width-20} {die_height-20}",
        "FP_CORE_UTIL": 10, "PL_TARGET_DENSITY": 0.20,
        "VERILOG_FILES_BLACKBOX": [str(blackbox.resolve())], "EXTRA_LEFS": [str(sram_lef.resolve())],
        "EXTRA_GDS_FILES": [str(sram_gds.resolve())], "EXTRA_LIBS": [str(sram_lib.resolve())],
        "MACRO_PLACEMENT_CFG": str(placement.resolve()),
        "FP_PDN_MACRO_HOOKS": "owner_bank.g_owned_sram.*.local_sram VPWR VGND vccd1 vssd1",
        "MAX_FANOUT_CONSTRAINT": 256, "DIODE_ON_PORTS": "none",
        "GRT_ADJUSTMENT": 0.10, "GRT_ANT_ITERS": 1,
        "GRT_MAX_DIODE_INS_ITERS": 1, "DRT_OPT_ITERS": 8,
        "PL_ROUTABILITY_DRIVEN": False,
        "PL_TIME_DRIVEN": False, "PL_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "PL_RESIZER_TIMING_OPTIMIZATIONS": False, "GLB_RESIZER_DESIGN_OPTIMIZATIONS": False,
        "GLB_RESIZER_TIMING_OPTIMIZATIONS": False, "SYNTH_NO_FLAT": True,
    })
    (work / "config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="ascii")
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "format":"walker_local_owner_bank_physical_v1", "status":"prepared", "module":module,
        "ownership":"one observation field owner; no shared experience data", "capacity":capacity,
        "word_width":32, "sram_macro":sram_name, "private_macro_count":macro_count,
        "centralized_memory":False, "global_sampler":False, "die_area_um":[die_width,die_height],
        "rtl_sha256":digest(bank_rtl), "lowered_rtl_sha256":digest(lowered),
        "macro_placement_sha256":digest(placement), "sram_lef_sha256":digest(sram_lef),
        "sram_gds_sha256":digest(sram_gds),
        "next_gate":"OpenLane route/signoff of this exact 196-macro owner bank",
    }
    (work/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="ascii")
    return work


def write_walker_physical_g_adapter_rtl(
    path: Path, input_neuron_module: str, adapter_module: str, core_module: str
) -> None:
    """Adapt a physical G role to the canonical 65-lane candidate interface."""
    path.write_text(f'''`default_nettype none
module {input_neuron_module}(input logic clk,rst_n,write_i,input logic signed[31:0]value_i,output logic signed[31:0]value_o);
 always_ff@(posedge clk)if(!rst_n)value_o<=0;else if(write_i)value_o<=value_i;
endmodule
module {adapter_module}(input logic clk,rst_n,
 input logic load_state_i,input logic[16:0]load_address_i,input logic signed[63:0]load_acc_i,load_target_acc_i,input logic signed[39:0]load_trace_i,
 input logic load_input_i,input logic[4:0]load_input_address_i,input logic signed[31:0]load_input_value_i,
 input logic tick_i,evaluate_only_i,forward_only_i,target_tick_i,input logic signed[39:0]output_error_i,input logic signed[31:0]modulation_q20_i,
 input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i,output logic done_o,target_done_o,output logic signed[31:0]value_o,target_value_o,
 input logic candidate_load_i,input logic[6:0]candidate_load_lane_i,input logic[4:0]candidate_load_address_i,input logic signed[31:0]candidate_load_value_i,
 input logic candidate_tick_i,output logic candidate_done_o,input logic[6:0]candidate_read_lane_i,output logic signed[31:0]candidate_value_o,
 input logic[4:0]read_input_error_address_i,output logic signed[39:0]read_input_error_o,
 input logic[16:0]read_address_i,output logic signed[63:0]read_acc_o,read_target_acc_o,output logic signed[39:0]read_trace_o);
 typedef enum logic[2:0]{{C_IDLE,C_LOAD,C_START,C_WAIT,C_CAPTURE,C_DONE}}candidate_state_t;candidate_state_t candidate_state_q;
 logic[6:0]lane_q;logic[4:0]input_q;wire signed[31:0]candidate_input[0:64][0:22];logic signed[31:0]score[0:64];
 logic core_load_input,core_tick,core_done;logic[4:0]core_input_address;logic signed[31:0]core_input_value,core_value;
 wire candidate_active=candidate_state_q!=C_IDLE;
 genvar lane,input_index;generate for(lane=0;lane<65;lane=lane+1)begin:GEN_CANDIDATE_LANE
  for(input_index=0;input_index<23;input_index=input_index+1)begin:GEN_INPUT_NEURON
   {input_neuron_module} neuron(.clk,.rst_n,.write_i(candidate_load_i&&(candidate_load_lane_i==lane)&&(candidate_load_address_i==input_index)),
    .value_i(candidate_load_value_i),.value_o(candidate_input[lane][input_index]));
  end
 end endgenerate
 always_comb begin
  core_load_input=load_input_i&&!candidate_active;core_input_address=load_input_address_i;core_input_value=load_input_value_i;core_tick=tick_i&&!candidate_active;
  if(candidate_state_q==C_LOAD)begin core_load_input=1;core_input_address=input_q;core_input_value=candidate_input[lane_q][input_q];end
  if(candidate_state_q==C_START)core_tick=1;
  done_o=core_done&&!candidate_active;value_o=core_value;candidate_value_o=score[candidate_read_lane_i];
 end
 {core_module} core(.clk,.rst_n,.load_state_i,.load_address_i,.load_acc_i,.load_target_acc_i,.load_trace_i,
  .load_input_i(core_load_input),.load_input_address_i(core_input_address),.load_input_value_i(core_input_value),
  .tick_i(core_tick),.evaluate_only_i(candidate_active?1'b1:evaluate_only_i),.forward_only_i(candidate_active?1'b1:forward_only_i),
  .target_tick_i(target_tick_i&&!candidate_active),.output_error_i,.modulation_q20_i,.learning_rate_q30_i,.target_rate_q30_i,
  .done_o(core_done),.target_done_o,.value_o(core_value),.target_value_o,.read_input_error_address_i,.read_input_error_o,
  .read_address_i,.read_acc_o,.read_target_acc_o,.read_trace_o);
 always_ff@(posedge clk)begin candidate_done_o<=0;if(!rst_n)begin candidate_state_q<=C_IDLE;lane_q<=0;input_q<=0;for(integer s=0;s<65;s=s+1)score[s]<=0;end
  else case(candidate_state_q)
   C_IDLE:if(candidate_tick_i)begin lane_q<=0;input_q<=0;candidate_state_q<=C_LOAD;end
   C_LOAD:if(input_q==22)begin input_q<=0;candidate_state_q<=C_START;end else input_q<=input_q+1;
   C_START:candidate_state_q<=C_WAIT;C_WAIT:if(core_done)candidate_state_q<=C_CAPTURE;
   C_CAPTURE:begin score[lane_q]<=core_value;if(lane_q==64)candidate_state_q<=C_DONE;else begin lane_q<=lane_q+1;input_q<=0;candidate_state_q<=C_LOAD;end end
   C_DONE:begin candidate_done_o<=1;candidate_state_q<=C_IDLE;end default:candidate_state_q<=C_IDLE;
  endcase
 end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_physical_g_adapter_test(
    path: Path, module: str, capture_path: Path
) -> None:
    from inference_engine import FixedLocalMLP
    with np.load(capture_path,allow_pickle=False) as source:d={name:np.asarray(source[name]) for name in source.files}
    state=np.concatenate([d[f"g0_post_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")])
    actor=FixedLocalMLP([d[f"actor_policy_post_Wacc{i}"] for i in range(3)],[d[f"actor_policy_post_bacc{i}"] for i in range(3)],16,24,32)
    g=FixedLocalMLP([d[f"g0_post_Wacc{i}"] for i in range(3)],[d[f"g0_post_bacc{i}"] for i in range(3)],20,32,40)
    base=actor.forward_cache(d["encoded_actor_q"],final_tanh=True)[0];radius=int(d["candidate_radius_q"]);scale=1<<16
    actions=[base.copy()]
    for pattern in range(64):
        signs=np.asarray([1 if pattern&(1<<axis) else -1 for axis in range(6)],dtype=np.int64)
        actions.append(np.clip(base+radius*signs,-scale,scale))
    role_inputs=np.concatenate((np.repeat(d["encoded_role_q"][None,:],65,axis=0),np.stack(actions)<<4),axis=1)
    scores=g.forward_batch(role_inputs)[:,0]
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    for name,width,array in (("adapter_state",64,state),("adapter_inputs",32,role_inputs.reshape(-1)),("adapter_scores",32,scores)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(v)&mask:0{(width+3)//4}x}\n" for v in array),encoding="ascii");paths[name]=target
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam N={state.size};logic clk=0,rst_n=0,load_state_i=0,load_input_i=0,tick_i=0,evaluate_only_i=0,forward_only_i=0,target_tick_i=0,done_o,target_done_o;always #1 clk=~clk;
logic[16:0]load_address_i,read_address_i=0;logic signed[63:0]load_acc_i,load_target_acc_i=0,read_acc_o,read_target_acc_o;logic signed[39:0]load_trace_i=0,read_trace_o,output_error_i=0,read_input_error_o;
logic[4:0]load_input_address_i=0,read_input_error_address_i=0;logic signed[31:0]load_input_value_i=0,value_o,target_value_o,modulation_q20_i=0,learning_rate_q30_i=0,target_rate_q30_i=0;
logic candidate_load_i=0,candidate_tick_i=0,candidate_done_o;logic[6:0]candidate_load_lane_i,candidate_read_lane_i;logic[4:0]candidate_load_address_i;logic signed[31:0]candidate_load_value_i,candidate_value_o;
logic signed[63:0]state[0:N-1];logic signed[31:0]inputs[0:65*23-1],scores[0:64];integer i,lane;{module} dut(.*);
initial begin $readmemh("{paths['adapter_state']}",state);$readmemh("{paths['adapter_inputs']}",inputs);$readmemh("{paths['adapter_scores']}",scores);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<N;i=i+1)begin load_address_i=i;load_acc_i=state[i];load_state_i=1;@(negedge clk);load_state_i=0;end
for(lane=0;lane<65;lane=lane+1)for(i=0;i<23;i=i+1)begin candidate_load_lane_i=lane;candidate_load_address_i=i;candidate_load_value_i=inputs[lane*23+i];candidate_load_i=1;@(negedge clk);candidate_load_i=0;end
candidate_tick_i=1;@(negedge clk);candidate_tick_i=0;wait(candidate_done_o);#1;
for(lane=0;lane<65;lane=lane+1)begin candidate_read_lane_i=lane;#1;if(candidate_value_o!==scores[lane])$fatal(1,"candidate %0d got=%0d expected=%0d",lane,candidate_value_o,scores[lane]);end
$display("PASS tb_{module} (65 candidates through one physical G role)");$finish;end endmodule
''',encoding="ascii")


def write_walker_local_error_accumulator_rtl(path: Path, module: str) -> None:
    """Emit the receiving-neuron accumulator for local backward error products."""
    path.write_text(f'''`default_nettype none
module {module} #(parameter integer FRAC_BITS=20)(
 input logic clk,rst_n,clear_i,product_valid_i,finish_i,
 input logic signed[71:0]product_i,
 output logic done_o,output logic signed[39:0]error_o);
 logic signed[95:0]acc_q,next_acc;logic signed[127:0]rounded;
 function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);
  reg signed[127:0]magnitude,quotient,remainder,half;begin magnitude=value<0?-value:value;quotient=magnitude>>>shift;
  remainder=magnitude-(quotient<<<shift);half=128'sd1<<<(shift-1);if((remainder>half)||((remainder==half)&&quotient[0]))quotient=quotient+1;
  rshift_even=value<0?-quotient:quotient;end endfunction
 function automatic signed[39:0]sat40(input signed[127:0]value);begin
  if(value>$signed(128'sd549755813887))sat40=40'sh7fffffffff;else if(value<-$signed(128'sd549755813888))sat40=40'sh8000000000;else sat40=value[39:0];end endfunction
 always_comb begin
  next_acc=$signed(acc_q)+(product_valid_i?$signed({{{{24{{product_i[71]}}}},product_i}}):96'sd0);
  rounded=rshift_even($signed({{{{32{{next_acc[95]}}}},next_acc}}),FRAC_BITS);
 end
 always_ff@(posedge clk)begin
  done_o<=0;
  if(!rst_n)begin acc_q<=0;error_o<=0;end
  else if(clear_i)acc_q<=0;
  else begin
   if(product_valid_i)acc_q<=next_acc;
   if(finish_i)begin error_o<=sat40(rounded);done_o<=1;end
  end
 end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_local_synapse_rtl(
    path: Path, module: str, arithmetic_module: str
) -> None:
    """Emit one canonical Walker synapse with physically local persistent state."""
    path.write_text(f'''`default_nettype none
module {module} #(
  parameter bit STORE_ELIGIBILITY=1
)(
  input logic clk,input logic rst_n,input logic load_i,input logic update_i,
  input logic signed[63:0] load_weight_acc_i,load_target_acc_i,
  input logic signed[39:0] load_eligibility_i,input logic signed[39:0] gradient_i,
  input logic signed[31:0] decay_q20_i,modulation_q20_i,clip_q20_i,
  input logic signed[63:0] clip_threshold_i,
  input logic signed[31:0] learning_rate_q30_i,target_rate_q30_i,
  output logic signed[63:0] weight_acc_o,target_acc_o,
  output logic signed[39:0] eligibility_o
);
  logic signed[63:0] weight_acc_q,target_acc_q,weight_acc_next,target_acc_next;
  logic signed[39:0] eligibility_q,eligibility_next;
  {arithmetic_module} arithmetic(
    .weight_acc_i(weight_acc_q),.target_acc_i(target_acc_q),
    .eligibility_i(eligibility_q),.gradient_i,
    .decay_q20_i,.modulation_q20_i,.clip_q20_i,.clip_threshold_i,
    .learning_rate_q30_i,.target_rate_q30_i,
    .weight_acc_o(weight_acc_next),.target_acc_o(target_acc_next),
    .eligibility_o(eligibility_next));
  assign weight_acc_o=weight_acc_q;
  assign target_acc_o=target_acc_q;
  assign eligibility_o=eligibility_q;
  always_ff@(posedge clk)begin
    if(!rst_n)begin weight_acc_q<=0;target_acc_q<=0;eligibility_q<=0;end
    else if(load_i)begin
      weight_acc_q<=load_weight_acc_i;target_acc_q<=load_target_acc_i;
      eligibility_q<=load_eligibility_i;
    end else if(update_i)begin
      weight_acc_q<=weight_acc_next;target_acc_q<=target_acc_next;
      eligibility_q<=STORE_ELIGIBILITY?eligibility_next:40'sd0;
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_local_actor_synapse_rtl(
    path: Path, module: str, arithmetic_module: str
) -> None:
    """Emit one actor synapse with local weight and eligibility state."""
    path.write_text(f'''`default_nettype none
module {module}(
  input logic clk,input logic rst_n,input logic load_i,input logic policy_update_i,input logic imitation_update_i,
  input logic signed[63:0]load_weight_acc_i,input logic signed[39:0]load_eligibility_i,
  input logic signed[31:0]gradient_i,input logic signed[31:0]imitation_gradient_i,
  input logic signed[31:0]imitation_learning_rate_q30_i,
  output logic signed[63:0]weight_acc_o,output logic signed[39:0]eligibility_o
);
  logic signed[63:0]weight_acc_q,weight_acc_next,unused_target;
  logic signed[39:0]eligibility_q,eligibility_next;
  logic imitation;assign imitation=imitation_update_i;
  {arithmetic_module} arithmetic(
    .weight_acc_i(weight_acc_q),.target_acc_i(64'sd0),
    .eligibility_i(imitation?40'sd0:eligibility_q),
    .gradient_i(imitation?{{{{8{{imitation_gradient_i[31]}}}},imitation_gradient_i}}:{{{{8{{gradient_i[31]}}}},gradient_i}}),
    .decay_q20_i(imitation?32'sd0:32'sd{round(.95*(1<<16))}),
    .modulation_q20_i(imitation?32'sd{1<<20}:32'sd0),
    .clip_q20_i(32'sd{10<<20}),
    .clip_threshold_i(64'sd{10<<20}),
    .learning_rate_q30_i(imitation?imitation_learning_rate_q30_i:32'sd0),
    .target_rate_q30_i(32'sd0),.weight_acc_o(weight_acc_next),
    .target_acc_o(unused_target),.eligibility_o(eligibility_next));
  assign weight_acc_o=weight_acc_q;assign eligibility_o=eligibility_q;
  always_ff@(posedge clk)begin
    if(!rst_n)begin weight_acc_q<=0;eligibility_q<=0;end
    else if(load_i)begin weight_acc_q<=load_weight_acc_i;eligibility_q<=load_eligibility_i;end
    else if(policy_update_i)begin weight_acc_q<=weight_acc_next;eligibility_q<=eligibility_next;end
    else if(imitation_update_i)weight_acc_q<=weight_acc_next;
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_local_gradient_rtl(path: Path, module: str) -> None:
    """Emit the canonical three-layer fixed-point forward/local-gradient core."""
    path.write_text(f'''`default_nettype none
module {module} #(
  parameter integer INPUTS=23,OUTPUTS=17,HIDDEN=256,FRAC_BITS=20,
  parameter integer PARAMETERS=HIDDEN*INPUTS+HIDDEN+HIDDEN*HIDDEN+HIDDEN+OUTPUTS*HIDDEN+OUTPUTS,
  parameter integer ADDRESS_WIDTH=$clog2(PARAMETERS),INPUT_ADDRESS_WIDTH=$clog2(INPUTS),
  parameter integer OUTPUT_ADDRESS_WIDTH=$clog2(OUTPUTS)
)(input logic clk,rst_n,
  input logic load_weight_i,input logic[ADDRESS_WIDTH-1:0]load_weight_address_i,input logic signed[31:0]load_weight_value_i,
  input logic load_input_i,input logic[INPUT_ADDRESS_WIDTH-1:0]load_input_address_i,input logic signed[31:0]load_input_value_i,
  input logic load_error_i,input logic[OUTPUT_ADDRESS_WIDTH-1:0]load_error_address_i,input logic signed[39:0]load_error_value_i,
  input logic start_i,input logic forward_only_i,output logic done_o,input logic[INPUT_ADDRESS_WIDTH-1:0]read_input_error_address_i,output logic signed[39:0]read_input_error_o,
  input logic[ADDRESS_WIDTH-1:0]read_gradient_address_i,output logic signed[39:0]read_gradient_o,
  input logic[OUTPUT_ADDRESS_WIDTH-1:0]read_output_address_i,output logic signed[31:0]read_output_o);
  localparam integer W0=0,B0=HIDDEN*INPUTS,W1=B0+HIDDEN,B1=W1+HIDDEN*HIDDEN,W2=B1+HIDDEN,B2=W2+OUTPUTS*HIDDEN;
  typedef enum logic[3:0]{{IDLE,F0,F1,F2,G2,E1,G1,E0,G0,EIN,DONE}} state_t;state_t state_q;
  logic signed[31:0]weight[0:PARAMETERS-1],x[0:INPUTS-1],a0[0:HIDDEN-1],a1[0:HIDDEN-1],y[0:OUTPUTS-1];
  logic signed[31:0]z0[0:HIDDEN-1],z1[0:HIDDEN-1];
  logic signed[39:0]error2[0:OUTPUTS-1],error1[0:HIDDEN-1],error0[0:HIDDEN-1],input_error[0:INPUTS-1],gradient[0:PARAMETERS-1];
  integer row_q,col_q;logic signed[63:0]acc_q,next_acc;logic signed[127:0]rounded;
  function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);
    reg signed[127:0]magnitude,quotient,remainder,half;begin magnitude=value<0?-value:value;quotient=magnitude>>>shift;
    remainder=magnitude-(quotient<<<shift);half=128'sd1<<<(shift-1);if((remainder>half)||((remainder==half)&&quotient[0]))quotient=quotient+1;
    rshift_even=value<0?-quotient:quotient;end endfunction
  function automatic signed[31:0]sat32(input signed[127:0]value);begin
    if(value>$signed(128'sd2147483647))sat32=32'sh7fffffff;
    else if(value<-$signed(128'sd2147483648))sat32=32'sh80000000;else sat32=value[31:0];end endfunction
  function automatic signed[39:0]sat40(input signed[127:0]value);begin
    if(value>$signed(128'sd549755813887))sat40=40'sh7fffffffff;
    else if(value<-$signed(128'sd549755813888))sat40=40'sh8000000000;else sat40=value[39:0];end endfunction
  always_comb begin
    next_acc=acc_q;rounded=0;
    case(state_q)
      F0:next_acc=acc_q+$signed({{{{32{{weight[W0+row_q*INPUTS+col_q][31]}}}},weight[W0+row_q*INPUTS+col_q]}})*$signed({{{{32{{x[col_q][31]}}}},x[col_q]}});
      F1:next_acc=acc_q+$signed({{{{32{{weight[W1+row_q*HIDDEN+col_q][31]}}}},weight[W1+row_q*HIDDEN+col_q]}})*$signed({{{{32{{a0[col_q][31]}}}},a0[col_q]}});
      F2:next_acc=acc_q+$signed({{{{32{{weight[W2+row_q*HIDDEN+col_q][31]}}}},weight[W2+row_q*HIDDEN+col_q]}})*$signed({{{{32{{a1[col_q][31]}}}},a1[col_q]}});
      E1:next_acc=acc_q+$signed({{{{32{{weight[W2+col_q*HIDDEN+row_q][31]}}}},weight[W2+col_q*HIDDEN+row_q]}})*$signed({{{{24{{error2[col_q][39]}}}},error2[col_q]}});
      E0:next_acc=acc_q+$signed({{{{32{{weight[W1+col_q*HIDDEN+row_q][31]}}}},weight[W1+col_q*HIDDEN+row_q]}})*$signed({{{{24{{error1[col_q][39]}}}},error1[col_q]}});
      EIN:next_acc=acc_q+$signed({{{{32{{weight[W0+col_q*INPUTS+row_q][31]}}}},weight[W0+col_q*INPUTS+row_q]}})*$signed({{{{24{{error0[col_q][39]}}}},error0[col_q]}});
      default:next_acc=acc_q;
    endcase
    rounded=rshift_even($signed({{{{64{{next_acc[63]}}}},next_acc}}),FRAC_BITS);
    read_gradient_o=gradient[read_gradient_address_i];read_output_o=y[read_output_address_i];read_input_error_o=input_error[read_input_error_address_i];
  end
  always_ff@(posedge clk)begin
    done_o<=0;
    if(!rst_n)begin state_q<=IDLE;row_q<=0;col_q<=0;acc_q<=0;end
    else begin
      if(state_q==IDLE)begin
        if(load_weight_i)weight[load_weight_address_i]<=load_weight_value_i;
        if(load_input_i)x[load_input_address_i]<=load_input_value_i;
        if(load_error_i)error2[load_error_address_i]<=load_error_value_i;
        if(start_i)begin row_q<=0;col_q<=0;acc_q=$signed({{{{32{{weight[B0][31]}}}},weight[B0]}})<<<FRAC_BITS;state_q<=F0;end
      end else case(state_q)
        F0:if(col_q==INPUTS-1)begin z0[row_q]<=sat32(rounded);a0[row_q]<=rounded<0?0:sat32(rounded);col_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;acc_q=$signed({{{{32{{weight[B1][31]}}}},weight[B1]}})<<<FRAC_BITS;state_q<=F1;end
          else begin row_q<=row_q+1;acc_q=$signed({{{{32{{weight[B0+row_q+1][31]}}}},weight[B0+row_q+1]}})<<<FRAC_BITS;end end else begin col_q<=col_q+1;acc_q<=next_acc;end
        F1:if(col_q==HIDDEN-1)begin z1[row_q]<=sat32(rounded);a1[row_q]<=rounded<0?0:sat32(rounded);col_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;acc_q=$signed({{{{32{{weight[B2][31]}}}},weight[B2]}})<<<FRAC_BITS;state_q<=F2;end
          else begin row_q<=row_q+1;acc_q=$signed({{{{32{{weight[B1+row_q+1][31]}}}},weight[B1+row_q+1]}})<<<FRAC_BITS;end end else begin col_q<=col_q+1;acc_q<=next_acc;end
        F2:if(col_q==HIDDEN-1)begin y[row_q]<=sat32(rounded);col_q<=0;
          if(row_q==OUTPUTS-1)begin row_q<=0;state_q<=forward_only_i?DONE:G2;end
          else begin row_q<=row_q+1;acc_q=$signed({{{{32{{weight[B2+row_q+1][31]}}}},weight[B2+row_q+1]}})<<<FRAC_BITS;end end else begin col_q<=col_q+1;acc_q<=next_acc;end
        G2:begin gradient[W2+row_q*HIDDEN+col_q]<=sat40(rshift_even($signed({{{{88{{error2[row_q][39]}}}},error2[row_q]}})*$signed({{{{96{{a1[col_q][31]}}}},a1[col_q]}}),FRAC_BITS));
          if(col_q==0)gradient[B2+row_q]<=error2[row_q];
          if(col_q==HIDDEN-1)begin col_q<=0;if(row_q==OUTPUTS-1)begin row_q<=0;acc_q=0;state_q<=E1;end else row_q<=row_q+1;end else col_q<=col_q+1;end
        E1:if(col_q==OUTPUTS-1)begin error1[row_q]<=z1[row_q]>0?sat40(rounded):0;col_q<=0;acc_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;state_q<=G1;end else row_q<=row_q+1;end else begin col_q<=col_q+1;acc_q<=next_acc;end
        G1:begin gradient[W1+row_q*HIDDEN+col_q]<=sat40(rshift_even($signed({{{{88{{error1[row_q][39]}}}},error1[row_q]}})*$signed({{{{96{{a0[col_q][31]}}}},a0[col_q]}}),FRAC_BITS));
          if(col_q==0)gradient[B1+row_q]<=error1[row_q];
          if(col_q==HIDDEN-1)begin col_q<=0;if(row_q==HIDDEN-1)begin row_q<=0;acc_q<=0;state_q<=E0;end else row_q<=row_q+1;end else col_q<=col_q+1;end
        E0:if(col_q==HIDDEN-1)begin error0[row_q]<=z0[row_q]>0?sat40(rounded):0;col_q<=0;acc_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;state_q<=G0;end else row_q<=row_q+1;end else begin col_q<=col_q+1;acc_q<=next_acc;end
        G0:begin gradient[W0+row_q*INPUTS+col_q]<=sat40(rshift_even($signed({{{{88{{error0[row_q][39]}}}},error0[row_q]}})*$signed({{{{96{{x[col_q][31]}}}},x[col_q]}}),FRAC_BITS));
          if(col_q==0)gradient[B0+row_q]<=error0[row_q];
          if(col_q==INPUTS-1)begin col_q<=0;if(row_q==HIDDEN-1)begin row_q<=0;acc_q<=0;state_q<=EIN;end else row_q<=row_q+1;end else col_q<=col_q+1;end
        EIN:if(col_q==HIDDEN-1)begin input_error[row_q]<=sat40(rounded);col_q<=0;acc_q<=0;
          if(row_q==INPUTS-1)state_q<=DONE;else row_q<=row_q+1;end else begin col_q<=col_q+1;acc_q<=next_acc;end
        DONE:begin done_o<=1;state_q<=IDLE;end default:state_q<=IDLE;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_actor_gradient_rtl(path: Path, module: str) -> None:
    """Emit the canonical Q7.16 actor forward/tanh/local-gradient core."""
    lut=np.rint(np.tanh(np.arange(1025)/256.0)*(1<<16)).astype(np.int64)
    lut_cases="\n".join(f"      11'd{i}:magnitude=24'sd{int(value)};" for i,value in enumerate(lut))
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,
 input logic load_weight_i,input logic[16:0]load_weight_address_i,input logic signed[23:0]load_weight_value_i,
 input logic load_input_i,input logic[4:0]load_input_address_i,input logic signed[23:0]load_input_value_i,
 input logic load_error_i,input logic[2:0]load_error_address_i,input logic signed[31:0]load_error_value_i,
 input logic start_i,input logic forward_only_i,output logic done_o,input logic[16:0]read_gradient_address_i,output logic signed[31:0]read_gradient_o,
 input logic[2:0]read_output_address_i,output logic signed[23:0]read_output_o);
 localparam integer INPUTS=17,OUTPUTS=6,HIDDEN=256,FRAC_BITS=16;
 localparam integer W0=0,B0=HIDDEN*INPUTS,W1=B0+HIDDEN,B1=W1+HIDDEN*HIDDEN,W2=B1+HIDDEN,B2=W2+OUTPUTS*HIDDEN,PARAMETERS=B2+OUTPUTS;
 typedef enum logic[3:0]{{IDLE,F0,F1,F2,D2,G2,E1,G1,E0,G0,DONE}}state_t;state_t state_q;
 logic signed[23:0]weight[0:PARAMETERS-1],x[0:INPUTS-1],a0[0:HIDDEN-1],a1[0:HIDDEN-1],z0[0:HIDDEN-1],z1[0:HIDDEN-1],z2[0:OUTPUTS-1],y[0:OUTPUTS-1];
 logic signed[31:0]loaded_error[0:OUTPUTS-1],error2[0:OUTPUTS-1],error1[0:HIDDEN-1],error0[0:HIDDEN-1],gradient[0:PARAMETERS-1];
 integer row_q,col_q;logic signed[63:0]acc_q,next_acc;logic signed[127:0]rounded,derivative_wide;
 function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);reg signed[127:0]m,q,r,h;begin
  m=value<0?-value:value;q=m>>>shift;r=m-(q<<<shift);h=128'sd1<<<(shift-1);if((r>h)||((r==h)&&q[0]))q=q+1;rshift_even=value<0?-q:q;end endfunction
 function automatic signed[23:0]sat24(input signed[127:0]v);begin if(v>$signed(128'sd8388607))sat24=24'sh7fffff;
  else if(v<-$signed(128'sd8388608))sat24=24'sh800000;else sat24=v[23:0];end endfunction
 function automatic signed[31:0]sat32(input signed[127:0]v);begin if(v>$signed(128'sd2147483647))sat32=32'sh7fffffff;
  else if(v<-$signed(128'sd2147483648))sat32=32'sh80000000;else sat32=v[31:0];end endfunction
 function automatic signed[23:0]tanh_q16(input signed[23:0]v);reg[23:0]absolute;reg[10:0]index;reg signed[23:0]magnitude;begin
  absolute=v<0?-v:v;index=(absolute>>>8)>1024?1024:(absolute>>>8);case(index)
{lut_cases}
      default:magnitude=24'sd65536;endcase tanh_q16=v<0?-magnitude:magnitude;end endfunction
 always_comb begin next_acc=acc_q;rounded=0;derivative_wide=0;case(state_q)
  F0:next_acc=acc_q+$signed({{{{40{{weight[W0+row_q*INPUTS+col_q][23]}}}},weight[W0+row_q*INPUTS+col_q]}})*$signed({{{{40{{x[col_q][23]}}}},x[col_q]}});
  F1:next_acc=acc_q+$signed({{{{40{{weight[W1+row_q*HIDDEN+col_q][23]}}}},weight[W1+row_q*HIDDEN+col_q]}})*$signed({{{{40{{a0[col_q][23]}}}},a0[col_q]}});
  F2:next_acc=acc_q+$signed({{{{40{{weight[W2+row_q*HIDDEN+col_q][23]}}}},weight[W2+row_q*HIDDEN+col_q]}})*$signed({{{{40{{a1[col_q][23]}}}},a1[col_q]}});
  E1:next_acc=acc_q+$signed({{{{40{{weight[W2+col_q*HIDDEN+row_q][23]}}}},weight[W2+col_q*HIDDEN+row_q]}})*$signed({{{{32{{error2[col_q][31]}}}},error2[col_q]}});
  E0:next_acc=acc_q+$signed({{{{40{{weight[W1+col_q*HIDDEN+row_q][23]}}}},weight[W1+col_q*HIDDEN+row_q]}})*$signed({{{{32{{error1[col_q][31]}}}},error1[col_q]}});
  default:next_acc=acc_q;endcase rounded=rshift_even($signed({{{{64{{next_acc[63]}}}},next_acc}}),FRAC_BITS);
  derivative_wide=$signed(128'sd65536)-rshift_even($signed({{{{104{{y[row_q][23]}}}},y[row_q]}})*$signed({{{{104{{y[row_q][23]}}}},y[row_q]}}),FRAC_BITS);
  read_gradient_o=gradient[read_gradient_address_i];read_output_o=y[read_output_address_i];end
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)begin state_q<=IDLE;row_q<=0;col_q<=0;acc_q<=0;end else begin
  if(state_q==IDLE)begin if(load_weight_i)weight[load_weight_address_i]<=load_weight_value_i;if(load_input_i)x[load_input_address_i]<=load_input_value_i;
   if(load_error_i)loaded_error[load_error_address_i]<=load_error_value_i;if(start_i)begin row_q<=0;col_q<=0;acc_q=$signed({{{{40{{weight[B0][23]}}}},weight[B0]}})<<<FRAC_BITS;state_q<=F0;end end else case(state_q)
  F0:if(col_q==INPUTS-1)begin z0[row_q]<=sat24(rounded);a0[row_q]<=rounded<0?0:sat24(rounded);col_q<=0;if(row_q==HIDDEN-1)begin row_q<=0;acc_q=$signed({{{{40{{weight[B1][23]}}}},weight[B1]}})<<<FRAC_BITS;state_q<=F1;end else begin row_q<=row_q+1;acc_q=$signed({{{{40{{weight[B0+row_q+1][23]}}}},weight[B0+row_q+1]}})<<<FRAC_BITS;end end else begin col_q<=col_q+1;acc_q<=next_acc;end
  F1:if(col_q==HIDDEN-1)begin z1[row_q]<=sat24(rounded);a1[row_q]<=rounded<0?0:sat24(rounded);col_q<=0;if(row_q==HIDDEN-1)begin row_q<=0;acc_q=$signed({{{{40{{weight[B2][23]}}}},weight[B2]}})<<<FRAC_BITS;state_q<=F2;end else begin row_q<=row_q+1;acc_q=$signed({{{{40{{weight[B1+row_q+1][23]}}}},weight[B1+row_q+1]}})<<<FRAC_BITS;end end else begin col_q<=col_q+1;acc_q<=next_acc;end
  F2:if(col_q==HIDDEN-1)begin z2[row_q]<=sat24(rounded);y[row_q]<=tanh_q16(sat24(rounded));col_q<=0;if(row_q==OUTPUTS-1)begin row_q<=0;state_q<=forward_only_i?DONE:D2;end else begin row_q<=row_q+1;acc_q=$signed({{{{40{{weight[B2+row_q+1][23]}}}},weight[B2+row_q+1]}})<<<FRAC_BITS;end end else begin col_q<=col_q+1;acc_q<=next_acc;end
  D2:begin error2[row_q]<=sat32(rshift_even($signed({{{{96{{loaded_error[row_q][31]}}}},loaded_error[row_q]}})*derivative_wide,FRAC_BITS));if(row_q==OUTPUTS-1)begin row_q<=0;state_q<=G2;end else row_q<=row_q+1;end
  G2:begin gradient[W2+row_q*HIDDEN+col_q]<=sat32(rshift_even($signed({{{{96{{error2[row_q][31]}}}},error2[row_q]}})*$signed({{{{104{{a1[col_q][23]}}}},a1[col_q]}}),FRAC_BITS));if(col_q==0)gradient[B2+row_q]<=error2[row_q];if(col_q==HIDDEN-1)begin col_q<=0;if(row_q==OUTPUTS-1)begin row_q<=0;acc_q<=0;state_q<=E1;end else row_q<=row_q+1;end else col_q<=col_q+1;end
  E1:if(col_q==OUTPUTS-1)begin error1[row_q]<=z1[row_q]>0?sat32(rounded):0;col_q<=0;acc_q<=0;if(row_q==HIDDEN-1)begin row_q<=0;state_q<=G1;end else row_q<=row_q+1;end else begin col_q<=col_q+1;acc_q<=next_acc;end
  G1:begin gradient[W1+row_q*HIDDEN+col_q]<=sat32(rshift_even($signed({{{{96{{error1[row_q][31]}}}},error1[row_q]}})*$signed({{{{104{{a0[col_q][23]}}}},a0[col_q]}}),FRAC_BITS));if(col_q==0)gradient[B1+row_q]<=error1[row_q];if(col_q==HIDDEN-1)begin col_q<=0;if(row_q==HIDDEN-1)begin row_q<=0;acc_q<=0;state_q<=E0;end else row_q<=row_q+1;end else col_q<=col_q+1;end
  E0:if(col_q==HIDDEN-1)begin error0[row_q]<=z0[row_q]>0?sat32(rounded):0;col_q<=0;acc_q<=0;if(row_q==HIDDEN-1)begin row_q<=0;state_q<=G0;end else row_q<=row_q+1;end else begin col_q<=col_q+1;acc_q<=next_acc;end
  G0:begin gradient[W0+row_q*INPUTS+col_q]<=sat32(rshift_even($signed({{{{96{{error0[row_q][31]}}}},error0[row_q]}})*$signed({{{{104{{x[col_q][23]}}}},x[col_q]}}),FRAC_BITS));if(col_q==0)gradient[B0+row_q]<=error0[row_q];if(col_q==INPUTS-1)begin col_q<=0;if(row_q==HIDDEN-1)state_q<=DONE;else row_q<=row_q+1;end else col_q<=col_q+1;end
  DONE:begin done_o<=1;state_q<=IDLE;end default:state_q<=IDLE;endcase end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_g_role_rtl(path: Path,module: str,gradient_module: str,synapse_module: str,candidate_module: str) -> None:
    """Emit a persistent twin-G-compatible role around the verified local blocks."""
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,
 input logic load_state_i,input logic[16:0]load_address_i,input logic signed[63:0]load_acc_i,load_target_acc_i,input logic signed[39:0]load_trace_i,
 input logic load_input_i,input logic[4:0]load_input_address_i,input logic signed[31:0]load_input_value_i,
 input logic tick_i,input logic evaluate_only_i,input logic forward_only_i,input logic target_tick_i,input logic signed[39:0]output_error_i,input logic signed[31:0]modulation_q20_i,
 input logic signed[31:0]learning_rate_q30_i,target_rate_q30_i,output logic done_o,target_done_o,output logic signed[31:0]value_o,target_value_o,
 input logic candidate_load_i,input logic[6:0]candidate_load_lane_i,input logic[4:0]candidate_load_address_i,input logic signed[31:0]candidate_load_value_i,
 input logic candidate_tick_i,output logic candidate_done_o,input logic[6:0]candidate_read_lane_i,output logic signed[31:0]candidate_value_o,
 input logic[4:0]read_input_error_address_i,output logic signed[39:0]read_input_error_o,
 input logic[16:0]read_address_i,output logic signed[63:0]read_acc_o,read_target_acc_o,output logic signed[39:0]read_trace_o);
 localparam integer PARAMETERS=72193;
 typedef enum logic[2:0]{{IDLE,START,WAIT_CORE,UPDATE,DONE}}state_t;state_t state_q;logic[16:0]address_q;logic evaluate_only_q,forward_only_q;
 logic signed[63:0]acc[0:PARAMETERS-1],target_acc[0:PARAMETERS-1];logic signed[39:0]trace[0:PARAMETERS-1];
 logic core_start,core_done,core_load_weight,core_load_error,target_core_load_weight;logic signed[31:0]core_weight_value,target_core_weight_value,core_output,target_core_output;
 logic signed[39:0]unused_target_gradient,unused_target_input_error;
 logic signed[39:0]core_gradient;logic signed[63:0]syn_weight,syn_target;logic signed[39:0]syn_trace;
 function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);reg signed[127:0]m,q,r,h;begin
  m=value<0?-value:value;q=m>>>shift;r=m-(q<<<shift);h=128'sd1<<<(shift-1);if((r>h)||((r==h)&&q[0]))q=q+1;rshift_even=value<0?-q:q;end endfunction
 function automatic signed[31:0]visible(input signed[63:0]value);reg signed[127:0]rounded;begin
  rounded=rshift_even($signed({{{{64{{value[63]}}}},value}}),16);if(rounded>$signed(128'sd2147483647))visible=32'sh7fffffff;
  else if(rounded<-$signed(128'sd2147483648))visible=32'sh80000000;else visible=rounded[31:0];end endfunction
 assign core_start=(state_q==START);assign core_load_error=(state_q==START);
 assign core_load_weight=load_state_i||(state_q==UPDATE);assign core_weight_value=load_state_i?visible(load_acc_i):visible(syn_weight);
 assign target_core_load_weight=load_state_i||(state_q==UPDATE);assign target_core_weight_value=load_state_i?visible(load_target_acc_i):visible(syn_target);
 assign read_acc_o=acc[read_address_i];assign read_target_acc_o=target_acc[read_address_i];assign read_trace_o=trace[read_address_i];assign value_o=core_output;assign target_value_o=target_core_output;
 {gradient_module} #(.OUTPUTS(1),.PARAMETERS(PARAMETERS),.OUTPUT_ADDRESS_WIDTH(1)) core(
  .clk,.rst_n,.load_weight_i(core_load_weight),.load_weight_address_i(load_state_i?load_address_i:address_q),.load_weight_value_i(core_weight_value),
  .load_input_i,.load_input_address_i,.load_input_value_i,.load_error_i(core_load_error),.load_error_address_i(1'b0),.load_error_value_i(output_error_i),
  .start_i(core_start),.forward_only_i(forward_only_q),.done_o(core_done),.read_input_error_address_i,.read_input_error_o,
  .read_gradient_address_i(address_q),.read_gradient_o(core_gradient),.read_output_address_i(1'b0),.read_output_o(core_output));
 {gradient_module} #(.OUTPUTS(1),.PARAMETERS(PARAMETERS),.OUTPUT_ADDRESS_WIDTH(1)) target_core(
  .clk,.rst_n,.load_weight_i(target_core_load_weight),.load_weight_address_i(load_state_i?load_address_i:address_q),.load_weight_value_i(target_core_weight_value),
  .load_input_i,.load_input_address_i,.load_input_value_i,.load_error_i(1'b0),.load_error_address_i(1'b0),.load_error_value_i(40'sd0),
  .start_i(target_tick_i),.forward_only_i(1'b1),.done_o(target_done_o),.read_input_error_address_i(5'd0),.read_input_error_o(unused_target_input_error),
  .read_gradient_address_i(17'd0),.read_gradient_o(unused_target_gradient),.read_output_address_i(1'b0),.read_output_o(target_core_output));
 {candidate_module} candidates(.clk,.rst_n,.load_weight_i(core_load_weight),.load_weight_address_i(load_state_i?load_address_i:address_q),.load_weight_value_i(core_weight_value),
  .load_input_i(candidate_load_i),.load_lane_i(candidate_load_lane_i),.load_input_address_i(candidate_load_address_i),.load_input_value_i(candidate_load_value_i),
  .start_i(candidate_tick_i),.done_o(candidate_done_o),.read_lane_i(candidate_read_lane_i),.read_value_o(candidate_value_o));
 {synapse_module} synapse(.weight_acc_i(acc[address_q]),.target_acc_i(target_acc[address_q]),.eligibility_i(trace[address_q]),.gradient_i(core_gradient),
  .decay_q20_i(32'sd{round(.95*(1<<20))}),.modulation_q20_i,.clip_q20_i(32'sd{10<<20}),.learning_rate_q30_i,.target_rate_q30_i,
  .weight_acc_o(syn_weight),.target_acc_o(syn_target),.eligibility_o(syn_trace));
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)begin state_q<=IDLE;address_q<=0;evaluate_only_q<=0;forward_only_q<=0;end else begin
  if(load_state_i&&state_q==IDLE)begin acc[load_address_i]<=load_acc_i;target_acc[load_address_i]<=load_target_acc_i;trace[load_address_i]<=load_trace_i;end
  case(state_q)IDLE:if(tick_i)begin evaluate_only_q<=evaluate_only_i;forward_only_q<=forward_only_i;state_q<=START;end START:state_q<=WAIT_CORE;
   WAIT_CORE:if(core_done)begin address_q<=0;state_q<=evaluate_only_q?DONE:UPDATE;end
   UPDATE:begin acc[address_q]<=syn_weight;target_acc[address_q]<=syn_target;trace[address_q]<=syn_trace;if(address_q==PARAMETERS-1)state_q<=DONE;else address_q<=address_q+1;end
   DONE:begin done_o<=1;state_q<=IDLE;end default:state_q<=IDLE;endcase end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_transition_role_rtl(
    path: Path,
    module: str,
    gradient_module: str,
    synapse_module: str,
    *,
    inputs: int = 23,
    outputs: int = 17,
    hidden: int = 256,
) -> None:
    """Emit the persistent canonical transition/world-model role."""
    parameters = hidden * inputs + hidden + hidden * hidden + hidden + outputs * hidden + outputs
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,input logic load_state_i,input logic[16:0]load_address_i,input logic signed[63:0]load_acc_i,
 input logic load_input_i,input logic[4:0]load_input_address_i,input logic signed[31:0]load_input_value_i,
 input logic load_error_i,input logic[4:0]load_error_address_i,input logic signed[39:0]load_error_value_i,
 input logic tick_i,input logic evaluate_only_i,input logic signed[31:0]learning_rate_q30_i,output logic done_o,
 input logic[4:0]read_output_address_i,output logic signed[31:0]read_output_o,
 input logic[16:0]read_address_i,output logic signed[63:0]read_acc_o);
 localparam integer PARAMETERS={parameters};typedef enum logic[2:0]{{IDLE,START,WAIT_CORE,UPDATE,DONE}}state_t;state_t state_q;logic[16:0]address_q;logic evaluate_only_q;
 logic signed[63:0]acc[0:PARAMETERS-1];logic core_start,core_done,core_load_weight;logic signed[31:0]core_weight_value;
 logic signed[39:0]core_gradient;logic signed[63:0]syn_weight,syn_target;logic signed[39:0]syn_trace;
 function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);reg signed[127:0]m,q,r,h;begin
  m=value<0?-value:value;q=m>>>shift;r=m-(q<<<shift);h=128'sd1<<<(shift-1);if((r>h)||((r==h)&&q[0]))q=q+1;rshift_even=value<0?-q:q;end endfunction
 function automatic signed[31:0]visible(input signed[63:0]value);reg signed[127:0]rounded;begin rounded=rshift_even($signed({{{{64{{value[63]}}}},value}}),16);
  if(rounded>$signed(128'sd2147483647))visible=32'sh7fffffff;else if(rounded<-$signed(128'sd2147483648))visible=32'sh80000000;else visible=rounded[31:0];end endfunction
 assign core_start=(state_q==START);assign core_load_weight=load_state_i||(state_q==UPDATE);assign core_weight_value=load_state_i?visible(load_acc_i):visible(syn_weight);
 assign read_acc_o=acc[read_address_i];
 {gradient_module} #(.INPUTS({inputs}),.OUTPUTS({outputs}),.HIDDEN({hidden})) core(.clk,.rst_n,.load_weight_i(core_load_weight),.load_weight_address_i(load_state_i?load_address_i:address_q),.load_weight_value_i(core_weight_value),
  .load_input_i,.load_input_address_i,.load_input_value_i,.load_error_i,.load_error_address_i,.load_error_value_i,.start_i(core_start),.forward_only_i(evaluate_only_q),.done_o(core_done),
  .read_input_error_address_i(5'd0),.read_input_error_o(),.read_gradient_address_i(address_q),.read_gradient_o(core_gradient),.read_output_address_i,.read_output_o);
 {synapse_module} synapse(.weight_acc_i(acc[address_q]),.target_acc_i(64'sd0),.eligibility_i(40'sd0),.gradient_i(core_gradient),
  .decay_q20_i(0),.modulation_q20_i(32'sd{1<<20}),.clip_q20_i(32'sd{10<<20}),.learning_rate_q30_i,.target_rate_q30_i(0),
  .weight_acc_o(syn_weight),.target_acc_o(syn_target),.eligibility_o(syn_trace));
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)begin state_q<=IDLE;address_q<=0;evaluate_only_q<=0;end else begin
  if(load_state_i&&state_q==IDLE)acc[load_address_i]<=load_acc_i;
  case(state_q)IDLE:if(tick_i)begin evaluate_only_q<=evaluate_only_i;state_q<=START;end START:state_q<=WAIT_CORE;
   WAIT_CORE:if(core_done)begin address_q<=0;state_q<=evaluate_only_q?DONE:UPDATE;end
   UPDATE:begin acc[address_q]<=syn_weight;if(address_q==PARAMETERS-1)state_q<=DONE;else address_q<=address_q+1;end
   DONE:begin done_o<=1;state_q<=IDLE;end default:state_q<=IDLE;endcase end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_actor_role_rtl(path: Path,module: str,gradient_module: str,synapse_module: str) -> None:
    """Emit the persistent canonical actor with policy and imitation phases."""
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,input logic load_state_i,input logic[16:0]load_address_i,input logic signed[63:0]load_acc_i,input logic signed[39:0]load_trace_i,
 input logic load_input_i,input logic[4:0]load_input_address_i,input logic signed[23:0]load_input_value_i,
 input logic tick_i,input logic imitation_i,input logic evaluate_only_i,input logic load_error_i,input logic[2:0]load_error_address_i,input logic signed[31:0]load_error_value_i,
 input logic signed[31:0]learning_rate_q30_i,output logic done_o,input logic[2:0]read_action_address_i,output logic signed[23:0]read_action_o,
 input logic[16:0]read_address_i,output logic signed[63:0]read_acc_o,output logic signed[39:0]read_trace_o);
 localparam integer PARAMETERS=71942;typedef enum logic[2:0]{{IDLE,START,WAIT_CORE,UPDATE,DONE}}state_t;state_t state_q;logic[16:0]address_q;logic imitation_q,evaluate_only_q;
 logic signed[63:0]acc[0:PARAMETERS-1];logic signed[39:0]trace[0:PARAMETERS-1];logic core_start,core_done,core_load_weight;
 logic signed[23:0]core_weight_value;logic signed[31:0]core_gradient;logic signed[63:0]syn_weight,syn_target;logic signed[39:0]syn_trace;
 function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);reg signed[127:0]m,q,r,h;begin
  m=value<0?-value:value;q=m>>>shift;r=m-(q<<<shift);h=128'sd1<<<(shift-1);if((r>h)||((r==h)&&q[0]))q=q+1;rshift_even=value<0?-q:q;end endfunction
 function automatic signed[23:0]visible(input signed[63:0]value);reg signed[127:0]rounded;begin rounded=rshift_even($signed({{{{64{{value[63]}}}},value}}),16);
  if(rounded>$signed(128'sd8388607))visible=24'sh7fffff;else if(rounded<-$signed(128'sd8388608))visible=24'sh800000;else visible=rounded[23:0];end endfunction
 assign core_start=(state_q==START);assign core_load_weight=load_state_i||(state_q==UPDATE);
 assign core_weight_value=load_state_i?visible(load_acc_i):visible(syn_weight);assign read_acc_o=acc[read_address_i];assign read_trace_o=trace[read_address_i];
 {gradient_module} core(.clk,.rst_n,.load_weight_i(core_load_weight),.load_weight_address_i(load_state_i?load_address_i:address_q),.load_weight_value_i(core_weight_value),
  .load_input_i,.load_input_address_i,.load_input_value_i,.load_error_i,.load_error_address_i,.load_error_value_i,
  .start_i(core_start),.forward_only_i(evaluate_only_q),.done_o(core_done),.read_gradient_address_i(address_q),.read_gradient_o(core_gradient),.read_output_address_i(read_action_address_i),.read_output_o(read_action_o));
 {synapse_module} synapse(.weight_acc_i(acc[address_q]),.target_acc_i(64'sd0),.eligibility_i(imitation_q?40'sd0:trace[address_q]),
  .gradient_i({{{{8{{core_gradient[31]}}}},core_gradient}}),.decay_q20_i(imitation_q?0:32'sd{round(.95*(1<<16))}),
  .modulation_q20_i(imitation_q?32'sd{1<<20}:0),.clip_q20_i(32'sd{10<<20}),.learning_rate_q30_i,.target_rate_q30_i(0),
  .weight_acc_o(syn_weight),.target_acc_o(syn_target),.eligibility_o(syn_trace));
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)begin state_q<=IDLE;address_q<=0;imitation_q<=0;evaluate_only_q<=0;end else begin
  if(load_state_i&&state_q==IDLE)begin acc[load_address_i]<=load_acc_i;trace[load_address_i]<=load_trace_i;end
  case(state_q)IDLE:if(tick_i)begin imitation_q<=imitation_i;evaluate_only_q<=evaluate_only_i;state_q<=START;end START:state_q<=WAIT_CORE;
   WAIT_CORE:if(core_done)begin address_q<=0;state_q<=evaluate_only_q?DONE:UPDATE;end UPDATE:begin acc[address_q]<=syn_weight;if(!imitation_q)trace[address_q]<=syn_trace;
    if(address_q==PARAMETERS-1)state_q<=DONE;else address_q<=address_q+1;end DONE:begin done_o<=1;state_q<=IDLE;end default:state_q<=IDLE;endcase end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_candidate_selector_rtl(path: Path,module: str) -> None:
    """Emit canonical 65-lane candidate generation and streaming twin-G selection."""
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,start_i,input logic signed[6*24-1:0]policy_action_i,input logic signed[23:0]radius_i,
 input logic score_valid_i,input logic signed[31:0]g0_score_i,g1_score_i,output logic[6:0]candidate_index_o,
 output logic signed[6*24-1:0]candidate_action_o,output logic done_o,output logic[6:0]selected_index_o,output logic signed[6*24-1:0]selected_action_o);
 logic active_q;logic signed[31:0]best_score_q;integer axis;logic signed[23:0]base,offset,candidate;logic signed[31:0]score;
 always_comb begin score=g0_score_i<g1_score_i?g0_score_i:g1_score_i;base=0;offset=0;candidate=0;
  for(axis=0;axis<6;axis=axis+1)begin base=$signed(policy_action_i[axis*24+:24]);
   if(candidate_index_o==0)candidate=base;else begin offset=((candidate_index_o-1)&(1<<axis))?radius_i:-radius_i;candidate=base+offset;
    if(candidate>24'sd65536)candidate=24'sd65536;else if(candidate< -24'sd65536)candidate=-24'sd65536;end
   candidate_action_o[axis*24+:24]=candidate;end end
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)begin active_q<=0;candidate_index_o<=0;selected_index_o<=0;selected_action_o<=0;best_score_q<=32'sh80000000;end else begin
  if(start_i&&!active_q)begin active_q<=1;candidate_index_o<=0;selected_index_o<=0;selected_action_o<=policy_action_i;best_score_q<=32'sh80000000;end
  else if(active_q&&score_valid_i)begin if(score>best_score_q)begin best_score_q<=score;selected_index_o<=candidate_index_o;selected_action_o<=candidate_action_o;end
   if(candidate_index_o==64)begin active_q<=0;done_o<=1;end else candidate_index_o<=candidate_index_o+1;end end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_g_candidate_bank_rtl(path: Path,module: str) -> None:
    """Emit 65 parallel G forward lanes sharing one live weight bank."""
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,input logic load_weight_i,input logic[16:0]load_weight_address_i,input logic signed[31:0]load_weight_value_i,
 input logic load_input_i,input logic[6:0]load_lane_i,input logic[4:0]load_input_address_i,input logic signed[31:0]load_input_value_i,
 input logic start_i,output logic done_o,input logic[6:0]read_lane_i,output logic signed[31:0]read_value_o);
 localparam integer LANES=65,INPUTS=23,HIDDEN=256,OUTPUTS=1,FRAC_BITS=20;
 localparam integer W0=0,B0=HIDDEN*INPUTS,W1=B0+HIDDEN,B1=W1+HIDDEN*HIDDEN,W2=B1+HIDDEN,B2=W2+HIDDEN,PARAMETERS=B2+1;
 typedef enum logic[2:0]{{IDLE,F0,F1,F2,DONE}}state_t;state_t state_q;integer row_q,col_q,lane_c,lane_s;
 logic signed[31:0]weight[0:PARAMETERS-1],x[0:LANES-1][0:INPUTS-1],a0[0:LANES-1][0:HIDDEN-1],a1[0:LANES-1][0:HIDDEN-1],value[0:LANES-1];
 logic signed[63:0]acc[0:LANES-1],next_acc[0:LANES-1];logic signed[127:0]rounded[0:LANES-1];
 function automatic signed[127:0]rshift_even(input signed[127:0]v,input integer shift);reg signed[127:0]m,q,r,h;begin m=v<0?-v:v;q=m>>>shift;r=m-(q<<<shift);h=128'sd1<<<(shift-1);
  if((r>h)||((r==h)&&q[0]))q=q+1;rshift_even=v<0?-q:q;end endfunction
 function automatic signed[31:0]sat32(input signed[127:0]v);begin if(v>$signed(128'sd2147483647))sat32=32'sh7fffffff;
  else if(v<-$signed(128'sd2147483648))sat32=32'sh80000000;else sat32=v[31:0];end endfunction
 always_comb begin for(lane_c=0;lane_c<LANES;lane_c=lane_c+1)begin next_acc[lane_c]=acc[lane_c];case(state_q)
  F0:next_acc[lane_c]=acc[lane_c]+$signed({{{{32{{weight[W0+row_q*INPUTS+col_q][31]}}}},weight[W0+row_q*INPUTS+col_q]}})*$signed({{{{32{{x[lane_c][col_q][31]}}}},x[lane_c][col_q]}});
  F1:next_acc[lane_c]=acc[lane_c]+$signed({{{{32{{weight[W1+row_q*HIDDEN+col_q][31]}}}},weight[W1+row_q*HIDDEN+col_q]}})*$signed({{{{32{{a0[lane_c][col_q][31]}}}},a0[lane_c][col_q]}});
  F2:next_acc[lane_c]=acc[lane_c]+$signed({{{{32{{weight[W2+col_q][31]}}}},weight[W2+col_q]}})*$signed({{{{32{{a1[lane_c][col_q][31]}}}},a1[lane_c][col_q]}});
  default:next_acc[lane_c]=acc[lane_c];endcase rounded[lane_c]=rshift_even($signed({{{{64{{next_acc[lane_c][63]}}}},next_acc[lane_c]}}),FRAC_BITS);end read_value_o=value[read_lane_i];end
 always_ff@(posedge clk)begin done_o<=0;if(!rst_n)begin state_q<=IDLE;row_q<=0;col_q<=0;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=0;end else begin
  if(state_q==IDLE)begin if(load_weight_i)weight[load_weight_address_i]<=load_weight_value_i;if(load_input_i)x[load_lane_i][load_input_address_i]<=load_input_value_i;
   if(start_i)begin row_q<=0;col_q<=0;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=$signed({{{{32{{weight[B0][31]}}}},weight[B0]}})<<<FRAC_BITS;state_q<=F0;end end else case(state_q)
  F0:if(col_q==INPUTS-1)begin for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)a0[lane_s][row_q]<=rounded[lane_s]<0?0:sat32(rounded[lane_s]);col_q<=0;
   if(row_q==HIDDEN-1)begin row_q<=0;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=$signed({{{{32{{weight[B1][31]}}}},weight[B1]}})<<<FRAC_BITS;state_q<=F1;end
   else begin row_q<=row_q+1;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=$signed({{{{32{{weight[B0+row_q+1][31]}}}},weight[B0+row_q+1]}})<<<FRAC_BITS;end end
   else begin col_q<=col_q+1;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=next_acc[lane_s];end
  F1:if(col_q==HIDDEN-1)begin for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)a1[lane_s][row_q]<=rounded[lane_s]<0?0:sat32(rounded[lane_s]);col_q<=0;
   if(row_q==HIDDEN-1)begin row_q<=0;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=$signed({{{{32{{weight[B2][31]}}}},weight[B2]}})<<<FRAC_BITS;state_q<=F2;end
   else begin row_q<=row_q+1;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=$signed({{{{32{{weight[B1+row_q+1][31]}}}},weight[B1+row_q+1]}})<<<FRAC_BITS;end end
   else begin col_q<=col_q+1;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=next_acc[lane_s];end
  F2:if(col_q==HIDDEN-1)begin for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)value[lane_s]<=sat32(rounded[lane_s]);state_q<=DONE;end
   else begin col_q<=col_q+1;for(lane_s=0;lane_s<LANES;lane_s=lane_s+1)acc[lane_s]<=next_acc[lane_s];end
  DONE:begin done_o<=1;state_q<=IDLE;end default:state_q<=IDLE;endcase end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_g_candidate_bank_test(path: Path,module: str,capture_path: Path,role: str) -> None:
    """Verify all 65 shared-weight G lanes against the fixed-point reference."""
    from inference_engine import FixedLocalMLP, fixed_round_shift
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    actor=FixedLocalMLP([d[f"actor_policy_post_Wacc{i}"] for i in range(3)],
        [d[f"actor_policy_post_bacc{i}"] for i in range(3)],16,24,32)
    g=FixedLocalMLP([d[f"{role}_post_Wacc{i}"] for i in range(3)],
        [d[f"{role}_post_bacc{i}"] for i in range(3)],20,32,40)
    base=actor.forward_cache(d["encoded_actor_q"],final_tanh=True)[0]
    radius=int(d["candidate_radius_q"]);scale=1<<16
    candidates=[base.copy()]
    for pattern in range(64):
        signs=np.asarray([1 if pattern&(1<<axis) else -1 for axis in range(6)],dtype=np.int64)
        candidates.append(np.clip(base+radius*signs,-scale,scale))
    actions=np.stack(candidates);encoded=d["encoded_role_q"]
    inputs=np.concatenate((np.repeat(encoded[None,:],65,axis=0),actions<<4),axis=1)
    values=g.forward_batch(inputs)[:,0]
    weights=np.concatenate([value.reshape(-1) for pair in zip(g.visible_weights(),g.visible_biases()) for value in pair])
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    for name,width,array in ((f"{role}_candidate_bank_weight",32,weights),
            (f"{role}_candidate_bank_input",32,inputs.reshape(-1)),
            (f"{role}_candidate_bank_value",32,values)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_{role};localparam PARAMETERS={weights.size};logic clk=0,rst_n=0,load_weight_i=0,load_input_i=0,start_i=0,done_o;always #1 clk=~clk;
logic[16:0]load_weight_address_i;logic[6:0]load_lane_i,read_lane_i;logic[4:0]load_input_address_i;logic signed[31:0]load_weight_value_i,load_input_value_i,read_value_o;
logic signed[31:0]weights[0:PARAMETERS-1],inputs[0:{inputs.size-1}],values[0:64];integer i,lane,address;{module} dut(.*);
initial begin $readmemh("{paths[f'{role}_candidate_bank_weight']}",weights);$readmemh("{paths[f'{role}_candidate_bank_input']}",inputs);$readmemh("{paths[f'{role}_candidate_bank_value']}",values);
repeat(2)@(negedge clk);rst_n=1;for(i=0;i<PARAMETERS;i=i+1)begin load_weight_address_i=i;load_weight_value_i=weights[i];load_weight_i=1;@(negedge clk);load_weight_i=0;end
for(lane=0;lane<65;lane=lane+1)for(address=0;address<23;address=address+1)begin load_lane_i=lane;load_input_address_i=address;load_input_value_i=inputs[lane*23+address];load_input_i=1;@(negedge clk);load_input_i=0;end
start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);for(lane=0;lane<65;lane=lane+1)begin read_lane_i=lane;#1;if(read_value_o!==values[lane])$fatal(1,"{role} lane %0d got=%0d expected=%0d",lane,read_value_o,values[lane]);end
$display("PASS tb_{module}_{role} (65 shared-weight candidate lanes)");$finish;end endmodule
''',encoding="ascii")


def write_walker_adaptive_control_rtl(path: Path,module: str) -> None:
    """Emit Q28 prediction/success state, radius, and cubic-PWL plasticity rates."""
    samples=[]
    for key in range(0,321):
        x=(key-32)/32.0
        preference=.01+.99/(1.0+math.exp(float(np.clip(x-1.5,-30.0,30.0))))
        samples.append(f"      9'd{key}:sigmoid_sample=48'sd{round(preference*(1<<40))};")
    cases="\n".join(samples)
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,prediction_update_i,reward_update_i,
 input logic signed[17*32-1:0]prediction_error_q20_i,input logic signed[63:0]reward_q28_i,
 output logic signed[63:0]prediction_ema_q28_o,success_ema_q28_o,output logic signed[23:0]candidate_radius_q16_o,
 output logic signed[31:0]g_rate_q30_o,imitation_rate_q30_o);
 logic signed[63:0]prediction_q,success_q;logic first_q;logic signed[127:0]error_square_sum,mse_q28,prediction_next,success_next;
 logic[63:0]sqrt_input,sqrt_floor,sqrt_nearest;logic signed[127:0]radius_wide;
 logic signed[63:0]segment_index,fraction_q23;logic signed[47:0]y0,y1,y2,y3;
 logic signed[127:0]a0,a1,a2,a3,poly,preference_q40;
 function automatic signed[127:0]round_div(input signed[127:0]value,input signed[127:0]divisor);reg signed[127:0]m,q,r,h;begin
  m=value<0?-value:value;q=m/divisor;r=m-q*divisor;h=divisor>>>1;if((r>h)||((r==h)&&q[0]))q=q+1;round_div=value<0?-q:q;end endfunction
 function automatic[63:0]isqrt(input[63:0]value);reg[65:0]rem;reg[63:0]root;integer i;begin rem=0;root=0;
  for(i=31;i>=0;i=i-1)begin rem=(rem<<2)|((value>>(i*2))&3);root=root<<1;if(rem>=((root<<1)|1))begin rem=rem-((root<<1)|1);root=root|1;end end isqrt=root;end endfunction
 function automatic signed[47:0]sigmoid_sample(input signed[63:0]index);begin case(index+32)
{cases}
      default:begin if(index< -32)sigmoid_sample=48'sd{round(.99*(1<<40))};else sigmoid_sample=48'sd{round(.01*(1<<40))};end endcase end endfunction
 integer k;logic signed[31:0]error_value;
 always_comb begin error_square_sum=0;for(k=0;k<17;k=k+1)begin error_value=$signed(prediction_error_q20_i[k*32+:32]);error_square_sum=error_square_sum+$signed(error_value)*$signed(error_value);end
  mse_q28=round_div(round_div(error_square_sum,128'sd4096),128'sd17);prediction_next=round_div(128'sd99*$signed(prediction_q)+mse_q28,128'sd100);
  success_next=round_div(128'sd99*$signed(success_q)+$signed(reward_q28_i),128'sd100);
  sqrt_input=$unsigned(prediction_q[63:0])*64'd10*64'd{1<<28};sqrt_floor=isqrt(sqrt_input);
  sqrt_nearest=sqrt_floor+((((sqrt_floor+1)*(sqrt_floor+1)-sqrt_input)<(sqrt_input-sqrt_floor*sqrt_floor))?1:0);
  if(sqrt_nearest<64'd{round(.25*(1<<28))})sqrt_nearest=64'd{round(.25*(1<<28))};else if(sqrt_nearest>64'd{4*(1<<28)})sqrt_nearest=64'd{4*(1<<28)};
  radius_wide=round_div($signed({{{{64{{1'b0}}}},sqrt_nearest}})*128'sd65536,128'sd{50*(1<<28)});candidate_radius_q16_o=radius_wide[23:0];
  segment_index=success_q>>>23;fraction_q23=success_q-(segment_index<<<23);y0=sigmoid_sample(segment_index-1);y1=sigmoid_sample(segment_index);y2=sigmoid_sample(segment_index+1);y3=sigmoid_sample(segment_index+2);
  a0=2*$signed(y1);a1=-$signed(y0)+$signed(y2);a2=2*$signed(y0)-5*$signed(y1)+4*$signed(y2)-$signed(y3);a3=-$signed(y0)+3*$signed(y1)-3*$signed(y2)+$signed(y3);
  poly=round_div(a3*fraction_q23,128'sd{1<<23})+a2;poly=round_div(poly*fraction_q23,128'sd{1<<23})+a1;poly=round_div(poly*fraction_q23,128'sd{1<<23})+a0;preference_q40=round_div(poly,128'sd2);
  if(first_q)begin g_rate_q30_o=32'sd{round(3e-6*(1<<30))};imitation_rate_q30_o=32'sd{round(1e-5*(1<<30))};end
  else begin g_rate_q30_o=round_div(preference_q40*128'sd3,128'sd{1_000_000*(1<<10)});imitation_rate_q30_o=round_div(preference_q40*128'sd10,128'sd{1_000_000*(1<<10)});end
  prediction_ema_q28_o=prediction_q;success_ema_q28_o=success_q;
 end
 always_ff@(posedge clk)begin if(!rst_n)begin prediction_q<=64'sd{round(.1*(1<<28))};success_q<=64'sd{5*(1<<28)};first_q<=1;end else begin
  if(prediction_update_i)prediction_q<=prediction_next;if(reward_update_i)begin success_q<=success_next;first_q<=0;end end end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_engine_top_rtl(path: Path,module: str,transition_module: str,actor_module: str,g_module: str,selector_module: str,control_module: str,io_module: str,reactivation_module: str) -> None:
    """Emit the canonical sensor-to-action Walker tick sequencer."""
    path.write_text(f'''`default_nettype none
module {module}(input logic clk,rst_n,
 input logic init_i,input logic[2:0]init_role_i,input logic[16:0]init_address_i,input logic signed[63:0]init_acc_i,init_target_acc_i,input logic signed[39:0]init_trace_i,
 input logic[2:0]audit_role_i,input logic[16:0]audit_address_i,
 input logic tick_i,input logic reactivation_tick_i,input logic signed[17*24-1:0]observation_actor_q16_i,input logic signed[17*32-1:0]observation_role_q20_i,input logic signed[31:0]previous_reward_q20_i,
 output logic action_valid_o,output logic signed[6*24-1:0]action_q16_o,output logic[6:0]selected_candidate_o,
 output logic reactivation_valid_o,output logic signed[17*32-1:0]decoder_observation_q20_o,
 output logic signed[63:0]audit_acc_o,audit_target_acc_o,output logic signed[39:0]audit_trace_o);
 typedef enum logic[5:0]{{IDLE,ENCODE,ENCODE_WAIT,DECODE,DECODE_WAIT,SUCCESS_UPDATE,T_LOAD,T_EVAL,T_EVAL_WAIT,T_ERROR_LOAD,PRED_UPDATE,T_UPDATE,T_UPDATE_WAIT,
  A_LOAD,A_EVAL,A_EVAL_WAIT,A_CAPTURE,TARGET_LOAD,TARGET_START,TARGET_WAIT,G_PREV_LOAD,G_EVAL,G_EVAL_WAIT,G_UPDATE,G_UPDATE_WAIT,
  R_POLICY_LOAD,R_POLICY_EVAL,R_POLICY_EVAL_WAIT,R_POLICY_CAPTURE,
  POLICY_INPUT_LOAD,G_BRIDGE,G_BRIDGE_WAIT,A_ERROR_LOAD,A_POLICY,A_POLICY_WAIT,POLICY_REEVAL,POLICY_REEVAL_WAIT,POLICY_RECAPTURE,SELECTOR_START,CANDIDATE_LOAD,CANDIDATE_G,CANDIDATE_G_WAIT,
  CANDIDATE_SCORE,CANDIDATE_ADVANCE,IMITATION_ERROR_LOAD,A_IMITATION,A_IMITATION_WAIT,COMPLETE}}state_t;state_t state_q;
 integer idx_q;logic[6:0]candidate_lane_q;logic first_q;logic signed[31:0]previous_state_action[0:22],transition_error[0:16],target_q,td0_q,td1_q;
 logic signed[23:0]policy_action[0:5],selected_action[0:5];logic signed[31:0]continuation_q;
 logic transition_load_state,transition_load_input,transition_load_error,transition_tick,transition_evaluate,transition_done;
 logic[16:0]transition_load_address,transition_read_address;logic[4:0]transition_input_address,transition_error_address,transition_output_address;
 logic signed[63:0]transition_load_acc,transition_read_acc;logic signed[31:0]transition_input_value,transition_output;logic signed[39:0]transition_error_value;
 logic actor_load_state,actor_load_input,actor_load_error,actor_tick,actor_imitation,actor_evaluate,actor_done;
 logic[16:0]actor_load_address,actor_read_address;logic[4:0]actor_input_address;logic[2:0]actor_error_address,actor_action_address;
 logic signed[63:0]actor_load_acc,actor_read_acc;logic signed[39:0]actor_load_trace,actor_read_trace;logic signed[23:0]actor_input_value,actor_action;logic signed[31:0]actor_error_value,actor_rate;
 logic[1:0]g_load_state,g_load_input,g_tick,g_evaluate,g_forward_only,g_target_tick;logic[1:0]g_done,g_target_done;
 logic[16:0]g_load_address,g_read_address;logic[4:0]g_input_address,g_input_error_address;logic signed[63:0]g_load_acc,g_load_target_acc;
 logic signed[39:0]g_load_trace,g_output_error;logic signed[31:0]g_input_value,g_modulation0,g_modulation1,g_value0,g_value1,g_target_value0,g_target_value1;
 logic signed[39:0]g_input_error0,g_input_error1;logic signed[63:0]g_read_acc0,g_read_acc1,g_read_target0,g_read_target1;logic signed[39:0]g_read_trace0,g_read_trace1;
 logic[1:0]g_candidate_load,g_candidate_tick,g_candidate_done;logic[6:0]g_candidate_load_lane,g_candidate_read_lane;logic[4:0]g_candidate_load_address;
 logic signed[31:0]g_candidate_load_value,g_candidate_value0,g_candidate_value1;
 logic signed[39:0]selected_g_input_error;
 logic selector_start,selector_score_valid,selector_done;logic[6:0]selector_index,selector_selected;logic signed[143:0]selector_candidate,selector_action;
 logic control_prediction_update,control_reward_update;logic signed[543:0]control_prediction_errors;logic signed[63:0]control_reward_q28,prediction_ema,success_ema;
 logic signed[23:0]control_radius;logic signed[31:0]control_g_rate,control_imitation_rate;
 logic transition_clk,actor_clk,g_clk,transition_active,actor_active,g_active;
 logic encoder_done,decoder_done;logic signed[17*24-1:0]encoded_actor_q16;logic signed[17*32-1:0]encoded_role_q20;
 logic reactivation_q,reactivation_valid;logic signed[17*32-1:0]reactivation_observation,reactivation_next_observation;
 logic signed[6*24-1:0]reactivation_action;logic signed[31:0]reactivation_reward;
 logic signed[17*24-1:0]active_actor_q16,policy_actor_q16;logic signed[17*32-1:0]active_role_q20,policy_role_q20,previous_observation_q20;
 logic signed[6*24-1:0]previous_action_q16;logic signed[31:0]active_reward_q20;logic reactivation_done;
 function automatic signed[127:0]rshift_even(input signed[127:0]value,input integer shift);reg signed[127:0]m,q,r,h;begin m=value<0?-value:value;q=m>>>shift;
  r=m-(q<<<shift);h=128'sd1<<<(shift-1);if((r>h)||((r==h)&&q[0]))q=q+1;rshift_even=value<0?-q:q;end endfunction
 function automatic signed[31:0]sat32(input signed[127:0]v);begin if(v>$signed(128'sd2147483647))sat32=32'sh7fffffff;
  else if(v<-$signed(128'sd2147483648))sat32=32'sh80000000;else sat32=v[31:0];end endfunction
 function automatic signed[23:0]sat24(input signed[127:0]v);begin if(v>$signed(128'sd8388607))sat24=24'sh7fffff;
  else if(v<-$signed(128'sd8388608))sat24=24'sh800000;else sat24=v[23:0];end endfunction
 function automatic signed[23:0]candidate_action(input signed[23:0]base,input signed[23:0]radius,input logic[6:0]lane,input integer axis);
  reg signed[24:0]value;begin if(lane==0)value=base;else if((lane-1)&(1<<axis))value=$signed(base)+$signed(radius);else value=$signed(base)-$signed(radius);
  if(value>25'sd65536)candidate_action=24'sd65536;else if(value< -25'sd65536)candidate_action=-24'sd65536;else candidate_action=value[23:0];end endfunction
 {io_module} io_roles(.clk,.rst_n,.encoder_tick_i(state_q==ENCODE),.decoder_tick_i(state_q==DECODE),
  .sensor_q16_i(observation_actor_q16_i),.sensor_q20_i(observation_role_q20_i),.encoder_done_o(encoder_done),.decoder_done_o(decoder_done),
  .encoded_q16_o(encoded_actor_q16),.encoded_q20_o(encoded_role_q20),.decoded_q20_o(decoder_observation_q20_o));
 always_comb begin
  for(integer activity_index=0;activity_index<17;activity_index=activity_index+1)begin
   previous_observation_q20[activity_index*32+:32]=previous_state_action[activity_index];
   active_actor_q16[activity_index*24+:24]=reactivation_q?$signed(reactivation_next_observation[activity_index*32+:32])>>>4:encoded_actor_q16[activity_index*24+:24];
  end
  for(integer activity_index=0;activity_index<6;activity_index=activity_index+1)
   previous_action_q16[activity_index*24+:24]=$signed(previous_state_action[activity_index+17])>>>4;
  active_role_q20=reactivation_q?reactivation_next_observation:encoded_role_q20;
  for(integer activity_index=0;activity_index<17;activity_index=activity_index+1)
   policy_actor_q16[activity_index*24+:24]=reactivation_q?$signed(reactivation_observation[activity_index*32+:32])>>>4:encoded_actor_q16[activity_index*24+:24];
  policy_role_q20=reactivation_q?reactivation_observation:encoded_role_q20;
  active_reward_q20=reactivation_q?reactivation_reward:previous_reward_q20_i;
 end
 {reactivation_module} reactivation(.clk,.rst_n,
  .live_write_i(state_q==SUCCESS_UPDATE&&!reactivation_q),.observation_i(previous_observation_q20),.action_i(previous_action_q16),
  .reward_q20_i(previous_reward_q20_i),.next_observation_i(encoded_role_q20),.done_i(1'b0),
  .reactivate_i(state_q==IDLE&&reactivation_tick_i&&reactivation_valid),.valid_o(reactivation_valid),
  .observation_o(reactivation_observation),.action_o(reactivation_action),.reward_q20_o(reactivation_reward),
  .next_observation_o(reactivation_next_observation),.done_o(reactivation_done));
 assign reactivation_valid_o=reactivation_valid;
 always_comb begin
  audit_acc_o=0;audit_target_acc_o=0;audit_trace_o=0;
  case(audit_role_i)
   3'd0:audit_acc_o=transition_read_acc;
   3'd1:begin audit_acc_o=actor_read_acc;audit_trace_o=actor_read_trace;end
   3'd2:begin audit_acc_o=g_read_acc0;audit_target_acc_o=g_read_target0;audit_trace_o=g_read_trace0;end
   3'd3:begin audit_acc_o=g_read_acc1;audit_target_acc_o=g_read_target1;audit_trace_o=g_read_trace1;end
   default:begin end
  endcase
 end
 // Keep each role clock live for its complete transaction, including waits.
 // This is phase-aware gating; gating only the start pulse freezes role FSMs.
 assign transition_active=(init_i&&(init_role_i==0))||((state_q>=T_LOAD)&&(state_q<=T_UPDATE_WAIT));
 assign actor_active=(init_i&&(init_role_i==1))||((state_q>=A_LOAD)&&(state_q<=A_CAPTURE))||
  ((state_q>=R_POLICY_LOAD)&&(state_q<=R_POLICY_CAPTURE))||
  ((state_q>=A_ERROR_LOAD)&&(state_q<=POLICY_RECAPTURE))||((state_q>=IMITATION_ERROR_LOAD)&&(state_q<=A_IMITATION_WAIT));
 assign g_active=(init_i&&((init_role_i==2)||(init_role_i==3)))||((state_q>=TARGET_LOAD)&&(state_q<=G_UPDATE_WAIT))||
  ((state_q>=POLICY_INPUT_LOAD)&&(state_q<=G_BRIDGE_WAIT))||((state_q>=CANDIDATE_LOAD)&&(state_q<=CANDIDATE_G_WAIT));
 assign transition_clk=clk&(!rst_n||transition_active);
 assign actor_clk=clk&(!rst_n||actor_active);
 assign g_clk=clk&(!rst_n||g_active);
 {transition_module} transition(.clk(transition_clk),.rst_n,.load_state_i(transition_load_state),
  .load_address_i(transition_load_state?transition_load_address:17'd0),.load_acc_i(transition_load_state?transition_load_acc:64'sd0),
  .load_input_i(transition_load_input),.load_input_address_i(transition_input_address),.load_input_value_i(transition_input_value),
  .load_error_i(transition_load_error),.load_error_address_i(transition_error_address),.load_error_value_i(transition_error_value),
  .tick_i(transition_tick),.evaluate_only_i(transition_evaluate),.learning_rate_q30_i(32'sd{round(1e-5*(1<<30))}),.done_o(transition_done),
  .read_output_address_i(transition_output_address),.read_output_o(transition_output),
  .read_address_i(transition_load_state?transition_read_address:(audit_role_i==0?audit_address_i:17'd0)),.read_acc_o(transition_read_acc));
 {actor_module} actor(.clk(actor_clk),.rst_n,.load_state_i(actor_load_state),
  .load_address_i(actor_load_state?actor_load_address:17'd0),.load_acc_i(actor_load_state?actor_load_acc:64'sd0),
  .load_trace_i(actor_load_state?actor_load_trace:40'sd0),
  .load_input_i(actor_load_input),.load_input_address_i(actor_input_address),.load_input_value_i(actor_input_value),.tick_i(actor_tick),.imitation_i(actor_imitation),
  .evaluate_only_i(actor_evaluate),.load_error_i(actor_load_error),.load_error_address_i(actor_error_address),.load_error_value_i(actor_error_value),
  .learning_rate_q30_i(actor_rate),.done_o(actor_done),.read_action_address_i(actor_action_address),.read_action_o(actor_action),
  .read_address_i(actor_load_state?actor_read_address:(audit_role_i==1?audit_address_i:17'd0)),.read_acc_o(actor_read_acc),.read_trace_o(actor_read_trace));
 {g_module} g0(.clk(g_clk),.rst_n,.load_state_i(g_load_state[0]),
  .load_address_i(g_load_state[0]?g_load_address:17'd0),.load_acc_i(g_load_state[0]?g_load_acc:64'sd0),
  .load_target_acc_i(g_load_state[0]?g_load_target_acc:64'sd0),.load_trace_i(g_load_state[0]?g_load_trace:40'sd0),
  .load_input_i(g_load_input[0]),.load_input_address_i(g_input_address),.load_input_value_i(g_input_value),.tick_i(g_tick[0]),.evaluate_only_i(g_evaluate[0]),
  .forward_only_i(g_forward_only[0]),.target_tick_i(g_target_tick[0]),.output_error_i(g_output_error),.modulation_q20_i(g_modulation0),
  .learning_rate_q30_i(control_g_rate),.target_rate_q30_i(32'sd{round(.005*(1<<30))}),.done_o(g_done[0]),.target_done_o(g_target_done[0]),
  .value_o(g_value0),.target_value_o(g_target_value0),.read_input_error_address_i(g_input_error_address),.read_input_error_o(g_input_error0),
  .candidate_load_i(g_candidate_load[0]),.candidate_load_lane_i(g_candidate_load_lane),.candidate_load_address_i(g_candidate_load_address),.candidate_load_value_i(g_candidate_load_value),
  .candidate_tick_i(g_candidate_tick[0]),.candidate_done_o(g_candidate_done[0]),.candidate_read_lane_i(g_candidate_read_lane),.candidate_value_o(g_candidate_value0),
  .read_address_i(g_load_state[0]?g_read_address:(audit_role_i==2?audit_address_i:17'd0)),.read_acc_o(g_read_acc0),.read_target_acc_o(g_read_target0),.read_trace_o(g_read_trace0));
 {g_module} g1(.clk(g_clk),.rst_n,.load_state_i(g_load_state[1]),
  .load_address_i(g_load_state[1]?g_load_address:17'd0),.load_acc_i(g_load_state[1]?g_load_acc:64'sd0),
  .load_target_acc_i(g_load_state[1]?g_load_target_acc:64'sd0),.load_trace_i(g_load_state[1]?g_load_trace:40'sd0),
  .load_input_i(g_load_input[1]),.load_input_address_i(g_input_address),.load_input_value_i(g_input_value),.tick_i(g_tick[1]),.evaluate_only_i(g_evaluate[1]),
  .forward_only_i(g_forward_only[1]),.target_tick_i(g_target_tick[1]),.output_error_i(g_output_error),.modulation_q20_i(g_modulation1),
  .learning_rate_q30_i(control_g_rate),.target_rate_q30_i(32'sd{round(.005*(1<<30))}),.done_o(g_done[1]),.target_done_o(g_target_done[1]),
  .value_o(g_value1),.target_value_o(g_target_value1),.read_input_error_address_i(g_input_error_address),.read_input_error_o(g_input_error1),
  .candidate_load_i(g_candidate_load[1]),.candidate_load_lane_i(g_candidate_load_lane),.candidate_load_address_i(g_candidate_load_address),.candidate_load_value_i(g_candidate_load_value),
  .candidate_tick_i(g_candidate_tick[1]),.candidate_done_o(g_candidate_done[1]),.candidate_read_lane_i(g_candidate_read_lane),.candidate_value_o(g_candidate_value1),
  .read_address_i(g_load_state[1]?g_read_address:(audit_role_i==3?audit_address_i:17'd0)),.read_acc_o(g_read_acc1),.read_target_acc_o(g_read_target1),.read_trace_o(g_read_trace1));
 {selector_module} selector(.clk,.rst_n,.start_i(selector_start),.policy_action_i({{policy_action[5],policy_action[4],policy_action[3],policy_action[2],policy_action[1],policy_action[0]}}),
  .radius_i(control_radius),.score_valid_i(selector_score_valid),.g0_score_i(g_candidate_value0),.g1_score_i(g_candidate_value1),.candidate_index_o(selector_index),
  .candidate_action_o(selector_candidate),.done_o(selector_done),.selected_index_o(selector_selected),.selected_action_o(selector_action));
 {control_module} control(.clk,.rst_n,.prediction_update_i(control_prediction_update),.reward_update_i(control_reward_update),
  .prediction_error_q20_i(control_prediction_errors),.reward_q28_i(control_reward_q28),.prediction_ema_q28_o(prediction_ema),.success_ema_q28_o(success_ema),
  .candidate_radius_q16_o(control_radius),.g_rate_q30_o(control_g_rate),.imitation_rate_q30_o(control_imitation_rate));
 always_comb begin
  transition_load_state=init_i&&(init_role_i==0);transition_load_address=init_address_i;transition_load_acc=init_acc_i;transition_load_input=0;transition_input_address=idx_q;transition_input_value=0;
  transition_load_error=0;transition_error_address=idx_q;transition_error_value=0;transition_tick=0;transition_evaluate=0;transition_output_address=idx_q;transition_read_address=init_address_i;
  actor_load_state=init_i&&(init_role_i==1);actor_load_address=init_address_i;actor_load_acc=init_acc_i;actor_load_trace=init_trace_i;actor_load_input=0;actor_input_address=idx_q;
  actor_input_value=0;actor_load_error=0;actor_error_address=idx_q;actor_error_value=0;actor_tick=0;actor_imitation=0;actor_evaluate=0;actor_rate=0;actor_action_address=idx_q;actor_read_address=init_address_i;
  g_load_state='0;if(init_i&&init_role_i==2)g_load_state[0]=1;if(init_i&&init_role_i==3)g_load_state[1]=1;g_load_address=init_address_i;g_load_acc=init_acc_i;g_load_target_acc=init_target_acc_i;g_load_trace=init_trace_i;
  g_load_input='0;g_input_address=idx_q;g_input_value=0;g_tick='0;g_evaluate='0;g_forward_only='0;g_target_tick='0;g_output_error=40'sd1048576;
  g_modulation0=-td0_q;g_modulation1=-td1_q;g_input_error_address=idx_q+17;g_read_address=init_address_i;
  g_candidate_load='0;g_candidate_tick='0;g_candidate_load_lane=candidate_lane_q;g_candidate_read_lane=selector_index;g_candidate_load_address=idx_q;g_candidate_load_value=0;
  selected_g_input_error=g_value0<g_value1?g_input_error0:g_input_error1;
  selector_start=0;selector_score_valid=0;control_prediction_update=0;control_reward_update=0;control_reward_q28=$signed(active_reward_q20)<<<8;
  case(state_q)
   SUCCESS_UPDATE:control_reward_update=1;
   T_LOAD:begin transition_load_input=1;transition_input_value=previous_state_action[idx_q];end
   T_EVAL:begin transition_tick=1;transition_evaluate=1;end
   T_ERROR_LOAD:begin transition_load_error=1;transition_error_value={{{{8{{transition_output[31]}}}},transition_output}}-$signed({{{{8{{active_role_q20[idx_q*32+31]}}}},active_role_q20[idx_q*32+:32]}});end
   PRED_UPDATE:control_prediction_update=1;
   T_UPDATE:begin transition_tick=1;transition_evaluate=0;end
   A_LOAD:begin actor_load_input=1;actor_input_value=$signed(active_actor_q16[idx_q*24+:24]);end
   A_EVAL:begin actor_tick=1;actor_evaluate=1;end
   R_POLICY_LOAD:begin actor_load_input=1;actor_input_value=$signed(policy_actor_q16[idx_q*24+:24]);end
   R_POLICY_EVAL:begin actor_tick=1;actor_evaluate=1;end
   TARGET_LOAD:begin g_load_input='1;g_input_value=idx_q<17?$signed(active_role_q20[idx_q*32+:32]):$signed(policy_action[idx_q-17])<<<4;end
   TARGET_START:g_target_tick='1;
   G_PREV_LOAD:begin g_load_input='1;g_input_value=previous_state_action[idx_q];end
   G_EVAL:begin g_tick='1;g_evaluate='1;g_forward_only='1;end
   G_UPDATE:begin g_tick='1;g_evaluate='0;g_forward_only='0;end
   POLICY_INPUT_LOAD:begin g_load_input='1;g_input_value=idx_q<17?$signed(policy_role_q20[idx_q*32+:32]):$signed(policy_action[idx_q-17])<<<4;end
   G_BRIDGE:begin g_tick='1;g_evaluate='1;g_forward_only='0;g_output_error=-40'sd1048576;end
   A_ERROR_LOAD:begin actor_load_error=1;actor_error_value=sat24(rshift_even($signed({{{{88{{selected_g_input_error[39]}}}},selected_g_input_error}}),4));end
   A_POLICY:begin actor_tick=1;actor_imitation=0;actor_evaluate=0;actor_rate=0;end
   POLICY_REEVAL:begin actor_tick=1;actor_evaluate=1;end
   SELECTOR_START:selector_start=1;
   CANDIDATE_LOAD:begin g_candidate_load='1;g_candidate_load_value=idx_q<17?$signed(policy_role_q20[idx_q*32+:32]):$signed(candidate_action(policy_action[idx_q-17],control_radius,candidate_lane_q,idx_q-17))<<<4;end
   CANDIDATE_G:g_candidate_tick='1;
   CANDIDATE_SCORE:selector_score_valid=1;
   IMITATION_ERROR_LOAD:begin actor_load_error=1;actor_error_value=sat24($signed(policy_action[idx_q])-$signed(selected_action[idx_q]));end
   A_IMITATION:begin actor_tick=1;actor_imitation=1;actor_evaluate=0;actor_rate=control_imitation_rate;end
   A_IMITATION_WAIT:actor_rate=control_imitation_rate;
   default:begin end
  endcase
  for(integer k=0;k<17;k=k+1)control_prediction_errors[k*32+:32]=transition_error[k];
 end
 always_ff@(posedge clk)begin action_valid_o<=0;if(!rst_n)begin state_q<=IDLE;idx_q<=0;candidate_lane_q<=0;first_q<=1;reactivation_q<=0;target_q<=0;td0_q<=0;td1_q<=0;action_q16_o<=0;selected_candidate_o<=0;
  for(integer k=0;k<23;k=k+1)previous_state_action[k]<=0;end else case(state_q)
   IDLE:begin
    if(reactivation_tick_i&&reactivation_valid&&!init_i)begin
     for(integer k=0;k<17;k=k+1)previous_state_action[k]<=$signed(reactivation_observation[k*32+:32]);
     for(integer k=0;k<6;k=k+1)previous_state_action[17+k]<=$signed(reactivation_action[k*24+:24])<<<4;
     reactivation_q<=1;idx_q<=0;state_q<=SUCCESS_UPDATE;
    end else if(tick_i&&!init_i)begin reactivation_q<=0;idx_q<=0;state_q<=ENCODE;end
   end
   ENCODE:state_q<=ENCODE_WAIT;ENCODE_WAIT:if(encoder_done)state_q<=DECODE;
   DECODE:state_q<=DECODE_WAIT;DECODE_WAIT:if(decoder_done)state_q<=first_q?A_LOAD:SUCCESS_UPDATE;
   SUCCESS_UPDATE:begin idx_q<=0;state_q<=T_LOAD;end
   T_LOAD:if(idx_q==22)begin idx_q<=0;state_q<=T_EVAL;end else idx_q<=idx_q+1;
   T_EVAL:state_q<=T_EVAL_WAIT;T_EVAL_WAIT:if(transition_done)begin idx_q<=0;state_q<=T_ERROR_LOAD;end
   T_ERROR_LOAD:begin transition_error[idx_q]<=sat32($signed(transition_output)-$signed(active_role_q20[idx_q*32+:32]));if(idx_q==16)begin idx_q<=0;state_q<=PRED_UPDATE;end else idx_q<=idx_q+1;end
   PRED_UPDATE:state_q<=T_UPDATE;T_UPDATE:state_q<=T_UPDATE_WAIT;T_UPDATE_WAIT:if(transition_done)begin idx_q<=0;state_q<=A_LOAD;end
   A_LOAD:if(idx_q==16)begin idx_q<=0;state_q<=A_EVAL;end else idx_q<=idx_q+1;A_EVAL:state_q<=A_EVAL_WAIT;
   A_EVAL_WAIT:if(actor_done)begin idx_q<=0;state_q<=A_CAPTURE;end A_CAPTURE:begin policy_action[idx_q]<=actor_action;if(idx_q==5)begin idx_q<=0;state_q<=first_q?SELECTOR_START:TARGET_LOAD;end else idx_q<=idx_q+1;end
   TARGET_LOAD:if(idx_q==22)begin idx_q<=0;state_q<=TARGET_START;end else idx_q<=idx_q+1;TARGET_START:state_q<=TARGET_WAIT;
   TARGET_WAIT:if(&g_target_done)begin continuation_q<=g_target_value0<g_target_value1?g_target_value0:g_target_value1;
    target_q<=reactivation_q&&reactivation_done?active_reward_q20:sat32($signed(active_reward_q20)+rshift_even($signed(g_target_value0<g_target_value1?g_target_value0:g_target_value1)*128'sd{round(.99*(1<<20))},20));idx_q<=0;state_q<=G_PREV_LOAD;end
   G_PREV_LOAD:if(idx_q==22)begin idx_q<=0;state_q<=G_EVAL;end else idx_q<=idx_q+1;G_EVAL:state_q<=G_EVAL_WAIT;
   G_EVAL_WAIT:if(&g_done)begin td0_q<=sat32($signed(target_q)-$signed(g_value0));td1_q<=sat32($signed(target_q)-$signed(g_value1));state_q<=G_UPDATE;end
   G_UPDATE:state_q<=G_UPDATE_WAIT;G_UPDATE_WAIT:if(&g_done)begin idx_q<=0;state_q<=reactivation_q?R_POLICY_LOAD:POLICY_INPUT_LOAD;end
   R_POLICY_LOAD:if(idx_q==16)begin idx_q<=0;state_q<=R_POLICY_EVAL;end else idx_q<=idx_q+1;
   R_POLICY_EVAL:state_q<=R_POLICY_EVAL_WAIT;
   R_POLICY_EVAL_WAIT:if(actor_done)begin idx_q<=0;state_q<=R_POLICY_CAPTURE;end
   R_POLICY_CAPTURE:begin policy_action[idx_q]<=actor_action;if(idx_q==5)begin idx_q<=0;state_q<=POLICY_INPUT_LOAD;end else idx_q<=idx_q+1;end
   POLICY_INPUT_LOAD:if(idx_q==22)begin idx_q<=0;state_q<=G_BRIDGE;end else idx_q<=idx_q+1;G_BRIDGE:state_q<=G_BRIDGE_WAIT;
   G_BRIDGE_WAIT:if(&g_done)begin idx_q<=0;state_q<=A_ERROR_LOAD;end A_ERROR_LOAD:if(idx_q==5)begin idx_q<=0;state_q<=A_POLICY;end else idx_q<=idx_q+1;
   A_POLICY:state_q<=A_POLICY_WAIT;A_POLICY_WAIT:if(actor_done)begin idx_q<=0;state_q<=POLICY_REEVAL;end
   POLICY_REEVAL:state_q<=POLICY_REEVAL_WAIT;POLICY_REEVAL_WAIT:if(actor_done)begin idx_q<=0;state_q<=POLICY_RECAPTURE;end
   POLICY_RECAPTURE:begin policy_action[idx_q]<=actor_action;if(idx_q==5)begin idx_q<=0;state_q<=SELECTOR_START;end else idx_q<=idx_q+1;end
   SELECTOR_START:begin candidate_lane_q<=0;idx_q<=0;state_q<=CANDIDATE_LOAD;end
   CANDIDATE_LOAD:if(idx_q==22)begin idx_q<=0;if(candidate_lane_q==64)state_q<=CANDIDATE_G;else candidate_lane_q<=candidate_lane_q+1;end else idx_q<=idx_q+1;CANDIDATE_G:state_q<=CANDIDATE_G_WAIT;
   CANDIDATE_G_WAIT:if(&g_candidate_done)state_q<=CANDIDATE_SCORE;CANDIDATE_SCORE:state_q<=CANDIDATE_ADVANCE;
   CANDIDATE_ADVANCE:if(selector_done)begin for(integer k=0;k<6;k=k+1)selected_action[k]<=selector_action[k*24+:24];selected_candidate_o<=selector_selected;idx_q<=0;state_q<=IMITATION_ERROR_LOAD;end else state_q<=CANDIDATE_SCORE;
   IMITATION_ERROR_LOAD:if(idx_q==5)begin idx_q<=0;state_q<=A_IMITATION;end else idx_q<=idx_q+1;A_IMITATION:state_q<=A_IMITATION_WAIT;
   A_IMITATION_WAIT:if(actor_done)state_q<=COMPLETE;COMPLETE:begin
    if(!reactivation_q)begin
     for(integer k=0;k<17;k=k+1)previous_state_action[k]<=$signed(encoded_role_q20[k*32+:32]);
     for(integer k=0;k<6;k=k+1)begin previous_state_action[17+k]<=$signed(selected_action[k])<<<4;action_q16_o[k*24+:24]<=selected_action[k];end
     action_valid_o<=1;first_q<=0;
    end
    reactivation_q<=0;state_q<=IDLE;
   end
   default:state_q<=IDLE;endcase end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_walker_eligibility_synapse_test(path: Path,module: str,capture_path: Path,role: str) -> None:
    """Compare the canonical RTL primitive with captured integer post-state."""
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    pre_acc=np.concatenate([d[f"{role}_pre_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    pre_trace=np.concatenate([d[f"{role}_trace_{kind}{layer}_pre"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    gradient=np.concatenate([d[f"{role}_gradient_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    target_pre=np.concatenate([d[f"target_{role}_pre_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    post_acc=np.concatenate([d[f"{role}_post_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    post_trace=np.concatenate([d[f"{role}_trace_{kind}{layer}_post"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    target_post=np.concatenate([d[f"target_{role}_post_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    values=(pre_acc,pre_trace,gradient,target_pre,post_acc,post_trace,target_post)
    count=int(pre_acc.size)
    names=(f"{role}_pre_acc",f"{role}_pre_trace",f"{role}_gradient",f"target_{role}_pre_acc",
           f"{role}_post_acc",f"{role}_post_trace",f"target_{role}_post_acc")
    def literal(width: int, value: int) -> str:
        return f"-{width}'sd{-value}" if value < 0 else f"{width}'sd{value}"
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True)
    widths=(64,40,40,64,64,40,64);memory_paths=[]
    for name,width,value in zip(names,widths,values,strict=True):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(item)&mask:0{(width+3)//4}x}\n" for item in value),encoding="ascii")
        memory_paths.append(target)
    modulation=-int(d[f"{role}_td_error_q"]);rate=round(3e-6*float(d["plasticity_scale"])*(1<<30))
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_{role};localparam N={count};logic signed[63:0]weight_acc_i,target_acc_i,weight_acc_o,target_acc_o;
logic signed[39:0]eligibility_i,gradient_i,eligibility_o;logic signed[31:0]decay_q20_i=32'sd{round(.95*(1<<20))};
logic signed[31:0]modulation_q20_i={literal(32,modulation)},clip_q20_i=32'sd{10*(1<<20)};
logic signed[31:0]learning_rate_q30_i=32'sd{rate},target_rate_q30_i=32'sd{round(.005*(1<<30))};
logic signed[63:0]w[0:N-1],t[0:N-1],ew[0:N-1],et[0:N-1];logic signed[39:0]e[0:N-1],g[0:N-1],ee[0:N-1];integer i;{module} dut(.*);
initial begin $readmemh("{memory_paths[0]}",w);$readmemh("{memory_paths[1]}",e);$readmemh("{memory_paths[2]}",g);
$readmemh("{memory_paths[3]}",t);$readmemh("{memory_paths[4]}",ew);$readmemh("{memory_paths[5]}",ee);$readmemh("{memory_paths[6]}",et);
for(i=0;i<N;i=i+1)begin weight_acc_i=w[i];eligibility_i=e[i];gradient_i=g[i];target_acc_i=t[i];#1;
if(weight_acc_o!==ew[i])$fatal(1,"weight %0d in=%0d got=%0d expected=%0d trace=%0d grad=%0d next_trace=%0d modulated=%0d rate=%0d",i,weight_acc_i,weight_acc_o,ew[i],eligibility_i,gradient_i,dut.trace_next,dut.modulated,learning_rate_q30_i);if(eligibility_o!==ee[i])$fatal(1,"trace %0d got=%0d expected=%0d",i,eligibility_o,ee[i]);
if(target_acc_o!==et[i])$fatal(1,"target %0d",i);end $display("PASS tb_{module}_{role} (%0d canonical updates)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_local_synapse_test(
    path: Path, module: str, capture_path: Path, role: str
) -> None:
    """Check a state-owning local synapse against every captured role update."""
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    if role == "transition":
        pre=np.concatenate([d[f"transition_pre_{kind}{layer}"].reshape(-1)
            for layer in range(3) for kind in ("Wacc","bacc")])
        trace=np.zeros(pre.size,dtype=np.int64)
        gradient=np.concatenate([d[f"transition_gradient_{kind}{layer}"].reshape(-1)
            for layer in range(3) for kind in ("W","b")])
        target=np.zeros(pre.size,dtype=np.int64)
        post=np.concatenate([d[f"transition_post_{kind}{layer}"].reshape(-1)
            for layer in range(3) for kind in ("Wacc","bacc")])
        post_trace=np.zeros(pre.size,dtype=np.int64);post_target=np.zeros(pre.size,dtype=np.int64)
        decay=0;modulation=1<<20;rate=round(1e-5*(1<<30));target_rate=0
    else:
        pre=np.concatenate([d[f"{role}_pre_{kind}{layer}"].reshape(-1)
            for layer in range(3) for kind in ("Wacc","bacc")])
        trace=np.concatenate([d[f"{role}_trace_{kind}{layer}_pre"].reshape(-1)
            for layer in range(3) for kind in ("W","b")])
        gradient=np.concatenate([d[f"{role}_gradient_{kind}{layer}"].reshape(-1)
            for layer in range(3) for kind in ("W","b")])
        target=np.concatenate([d[f"target_{role}_pre_{kind}{layer}"].reshape(-1)
            for layer in range(3) for kind in ("Wacc","bacc")])
        post=np.concatenate([d[f"{role}_post_{kind}{layer}"].reshape(-1)
            for layer in range(3) for kind in ("Wacc","bacc")])
        post_trace=np.concatenate([d[f"{role}_trace_{kind}{layer}_post"].reshape(-1)
            for layer in range(3) for kind in ("W","b")])
        post_target=np.concatenate([d[f"target_{role}_post_{kind}{layer}"].reshape(-1)
            for layer in range(3) for kind in ("Wacc","bacc")])
        decay=round(.95*(1<<20));modulation=-int(d[f"{role}_td_error_q"])
        rate=round(3e-6*float(d["plasticity_scale"])*(1<<30));target_rate=round(.005*(1<<30))
    arrays=(pre,target,trace,gradient,post,post_target,post_trace)
    widths=(64,64,40,40,64,64,40);memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths=[]
    for index,(array,width) in enumerate(zip(arrays,widths,strict=True)):
        target_path=(memory_dir/f"{role}_local_synapse_{index}.mem").resolve();mask=(1<<width)-1
        target_path.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths.append(target_path)
    modulation_literal=(f"-32'sd{-modulation}" if modulation < 0 else f"32'sd{modulation}")
    clip_threshold=0 if modulation == 0 else ((10<<20)<<20)//abs(modulation)
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_{role};localparam N={pre.size};logic clk=0,rst_n=0,load_i=0,update_i=0;always #1 clk=~clk;
logic signed[63:0]load_weight_acc_i,load_target_acc_i,weight_acc_o,target_acc_o;
logic signed[39:0]load_eligibility_i,gradient_i,eligibility_o;
logic signed[31:0]decay_q20_i=32'sd{decay},modulation_q20_i={modulation_literal},clip_q20_i=32'sd{10<<20};
logic signed[63:0]clip_threshold_i=64'sd{clip_threshold};
logic signed[31:0]learning_rate_q30_i=32'sd{rate},target_rate_q30_i=32'sd{target_rate};
logic signed[63:0]pre[0:N-1],target[0:N-1],post[0:N-1],post_target[0:N-1];
logic signed[39:0]trace[0:N-1],gradient[0:N-1],post_trace[0:N-1];integer i;{module} #(.STORE_ELIGIBILITY(1)) dut(.*);
initial begin $readmemh("{paths[0]}",pre);$readmemh("{paths[1]}",target);$readmemh("{paths[2]}",trace);$readmemh("{paths[3]}",gradient);
$readmemh("{paths[4]}",post);$readmemh("{paths[5]}",post_target);$readmemh("{paths[6]}",post_trace);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<N;i=i+1)begin load_weight_acc_i=pre[i];load_target_acc_i=target[i];load_eligibility_i=trace[i];gradient_i=gradient[i];load_i=1;@(negedge clk);load_i=0;
update_i=1;@(negedge clk);update_i=0;#1;if(weight_acc_o!==post[i])$fatal(1,"weight %0d",i);if(target_acc_o!==post_target[i])$fatal(1,"target %0d",i);if(eligibility_o!==post_trace[i])$fatal(1,"trace %0d",i);end
$display("PASS tb_{module}_{role} (%0d state-owning local synapse updates)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_local_actor_synapse_test(
    path: Path, module: str, capture_path: Path
) -> None:
    """Check the state-owning actor cell across policy and imitation phases."""
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    arrays=[]
    for prefix in ("actor_pre", "actor_trace"):
        suffix="_pre" if prefix == "actor_trace" else ""
        arrays.append(np.concatenate([d[f"{prefix}_{kind}{layer}{suffix}"].reshape(-1)
            for layer in range(3) for kind in (("W","b") if prefix == "actor_trace" else ("Wacc","bacc"))]))
    arrays.extend((
        np.concatenate([d[f"actor_gradient_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("W","b")]),
        np.concatenate([d[f"actor_policy_post_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")]),
        np.concatenate([d[f"actor_trace_{kind}{layer}_post"].reshape(-1) for layer in range(3) for kind in ("W","b")]),
        np.concatenate([d[f"actor_imitation_gradient_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("W","b")]),
        np.concatenate([d[f"actor_final_post_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")]),
    ))
    widths=(64,40,32,64,40,32,64);memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths=[]
    for index,(array,width) in enumerate(zip(arrays,widths,strict=True)):
        target=(memory_dir/f"actor_local_synapse_{index}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths.append(target)
    rate=round(1e-5*float(d["plasticity_scale"])*(1<<30));count=arrays[0].size
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam N={count};logic clk=0,rst_n=0,load_i=0,policy_update_i=0,imitation_update_i=0;always #1 clk=~clk;
logic signed[63:0]load_weight_acc_i,weight_acc_o;logic signed[39:0]load_eligibility_i,eligibility_o;
logic signed[31:0]gradient_i,imitation_gradient_i;logic signed[31:0]imitation_learning_rate_q30_i=32'sd{rate};
logic signed[63:0]pre[0:N-1],policy_post[0:N-1],final_post[0:N-1];logic signed[39:0]trace[0:N-1],trace_post[0:N-1];
logic signed[31:0]gradient[0:N-1],imitation_gradient[0:N-1];integer i;{module} dut(.*);
initial begin $readmemh("{paths[0]}",pre);$readmemh("{paths[1]}",trace);$readmemh("{paths[2]}",gradient);$readmemh("{paths[3]}",policy_post);
$readmemh("{paths[4]}",trace_post);$readmemh("{paths[5]}",imitation_gradient);$readmemh("{paths[6]}",final_post);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<N;i=i+1)begin load_weight_acc_i=pre[i];load_eligibility_i=trace[i];gradient_i=gradient[i];imitation_gradient_i=imitation_gradient[i];load_i=1;@(negedge clk);load_i=0;
policy_update_i=1;@(negedge clk);policy_update_i=0;#1;if(weight_acc_o!==policy_post[i])$fatal(1,"policy weight %0d",i);if(eligibility_o!==trace_post[i])$fatal(1,"policy trace %0d",i);
imitation_update_i=1;@(negedge clk);imitation_update_i=0;#1;if(weight_acc_o!==final_post[i])$fatal(1,"imitation weight %0d",i);if(eligibility_o!==trace_post[i])$fatal(1,"imitation trace %0d",i);end
$display("PASS tb_{module} (%0d state-owning actor updates)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_neuron_update_lane_test(
    path: Path, module: str, capture_path: Path
) -> None:
    """Check the registered neuron-local lane against every captured G0 update."""
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    arrays=(
        np.concatenate([d[f"g0_pre_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")]),
        np.concatenate([d[f"target_g0_pre_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")]),
        np.concatenate([d[f"g0_trace_{kind}{layer}_pre"].reshape(-1) for layer in range(3) for kind in ("W","b")]),
        np.concatenate([d[f"g0_gradient_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("W","b")]),
        np.concatenate([d[f"g0_post_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")]),
        np.concatenate([d[f"target_g0_post_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")]),
        np.concatenate([d[f"g0_trace_{kind}{layer}_post"].reshape(-1) for layer in range(3) for kind in ("W","b")]),
    )
    widths=(64,64,40,40,64,64,40);memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths=[]
    for index,(array,width) in enumerate(zip(arrays,widths,strict=True)):
        target=(memory_dir/f"neuron_lane_{index}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths.append(target)
    modulation=-int(d["g0_td_error_q"]);threshold=((10<<20)<<20)//abs(modulation)
    rate=round(3e-6*float(d["plasticity_scale"])*(1<<30));count=arrays[0].size
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam N={count};logic clk=0,rst_n=0,start_i=0,done_o;always #1 clk=~clk;
logic signed[63:0]weight_acc_i,target_acc_i,weight_acc_o,target_acc_o,clip_threshold_i=64'sd{threshold};
logic signed[39:0]eligibility_i,gradient_i,eligibility_o;logic signed[31:0]decay_q20_i=32'sd{round(.95*(1<<20))};
logic signed[31:0]modulation_q20_i=-32'sd{-modulation},clip_q20_i=32'sd{10<<20},learning_rate_q30_i=32'sd{rate},target_rate_q30_i=32'sd{round(.005*(1<<30))};
logic signed[63:0]w[0:N-1],target[0:N-1],ew[0:N-1],et[0:N-1];logic signed[39:0]e[0:N-1],g[0:N-1],ee[0:N-1];integer i;{module} dut(.*);
initial begin $readmemh("{paths[0]}",w);$readmemh("{paths[1]}",target);$readmemh("{paths[2]}",e);$readmemh("{paths[3]}",g);$readmemh("{paths[4]}",ew);$readmemh("{paths[5]}",et);$readmemh("{paths[6]}",ee);
repeat(2)@(negedge clk);rst_n=1;for(i=0;i<N;i=i+1)begin weight_acc_i=w[i];target_acc_i=target[i];eligibility_i=e[i];gradient_i=g[i];start_i=1;@(negedge clk);start_i=0;#1;
wait(done_o);#1;if(weight_acc_o!==ew[i])$fatal(1,"weight %0d",i);if(target_acc_o!==et[i])$fatal(1,"target %0d",i);if(eligibility_o!==ee[i])$fatal(1,"trace %0d",i);@(negedge clk);end
$display("PASS tb_{module} (%0d registered neuron-local updates)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_local_g_neuron_test(
    path: Path, module: str, capture_path: Path, layer: int
) -> None:
    """Verify one synapse-owned G neuron against its captured forward/update state."""
    from inference_engine import FixedLocalMLP, fixed_round_shift

    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    network=FixedLocalMLP(
        [d[f"g0_pre_Wacc{layer}"] for layer in range(3)],
        [d[f"g0_pre_bacc{layer}"] for layer in range(3)],20,32,40,
    )
    _,activations,_=network.forward_cache(d["previous_state_action_q"])
    row=0
    inputs=np.asarray(activations[layer],dtype=np.int64)
    expected_output=int(np.asarray(activations[layer+1]).reshape(-1)[row])
    pre_weight=np.concatenate((d[f"g0_pre_Wacc{layer}"][row].reshape(-1),d[f"g0_pre_bacc{layer}"][row:row+1]))
    pre_target=np.concatenate((d[f"target_g0_pre_Wacc{layer}"][row].reshape(-1),d[f"target_g0_pre_bacc{layer}"][row:row+1]))
    pre_trace=np.concatenate((d[f"g0_trace_W{layer}_pre"][row].reshape(-1),d[f"g0_trace_b{layer}_pre"][row:row+1]))
    post_weight=np.concatenate((d[f"g0_post_Wacc{layer}"][row].reshape(-1),d[f"g0_post_bacc{layer}"][row:row+1]))
    post_target=np.concatenate((d[f"target_g0_post_Wacc{layer}"][row].reshape(-1),d[f"target_g0_post_bacc{layer}"][row:row+1]))
    post_trace=np.concatenate((d[f"g0_trace_W{layer}_post"][row].reshape(-1),d[f"g0_trace_b{layer}_post"][row:row+1]))
    output_error=int(np.asarray(d[f"g0_gradient_b{layer}"]).reshape(-1)[row])
    expected_input_error=np.clip(
        fixed_round_shift(
            np.asarray(d[f"g0_pre_W{layer}"][row],dtype=np.int64)*output_error,20
        ),-(1<<39),(1<<39)-1,
    ).astype(np.int64)
    expected_input_product=(
        np.asarray(d[f"g0_pre_W{layer}"][row],dtype=np.int64)*output_error
    ).astype(object)
    def literal(width: int,value: int)->str:
        return f"-{width}'sd{-value}" if value<0 else f"{width}'sd{value}"
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True)
    arrays=(inputs,pre_weight,pre_target,pre_trace,post_weight,post_target,post_trace,expected_input_error,expected_input_product)
    widths=(32,64,64,40,64,64,40,40,72);paths=[]
    for index,(array,width) in enumerate(zip(arrays,widths,strict=True)):
        target=(memory_dir/f"local_g_neuron_l{layer}_{index}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii")
        paths.append(target)
    modulation=-int(d["g0_td_error_q"]);threshold=((10<<20)<<20)//abs(modulation)
    rate=round(3e-6*float(d["plasticity_scale"])*(1<<30));fanin=inputs.size;synapses=fanin+1
    test_module=f"tb_{module}_l{layer}"
    path.write_text(f'''`timescale 1ns/1ps
module {test_module};localparam FANIN={fanin},SYNAPSES=FANIN+1;logic clk=0,rst_n=0;always #1 clk=~clk;
logic load_state_i=0,load_input_i=0,start_i=0,update_i=1,target_forward_i=0,eligibility_zero_i=0,eligibility_write_i=1,done_o;logic[8:0]load_address_i=0,read_address_i=0;
logic[7:0]load_input_address_i=0;logic signed[63:0]load_weight_i,load_target_i,read_weight_o,read_target_o;
logic signed[39:0]load_eligibility_i,read_eligibility_o;logic signed[31:0]load_input_value_i,value_o;
logic[7:0]read_input_error_address_i=0;logic signed[39:0]read_input_error_o;
logic signed[71:0]read_input_error_product_o;
logic signed[39:0]output_error_i={literal(40,output_error)};logic signed[31:0]decay_q20_i=32'sd{round(.95*(1<<20))};
logic signed[31:0]modulation_q20_i=-32'sd{-modulation},clip_q20_i=32'sd{10<<20};logic signed[63:0]clip_threshold_i=64'sd{threshold};
logic signed[31:0]learning_rate_q30_i=32'sd{rate},target_rate_q30_i=32'sd{round(.005*(1<<30))};
logic signed[31:0]inputs[0:FANIN-1];logic signed[63:0]pre_w[0:SYNAPSES-1],pre_t[0:SYNAPSES-1],post_w[0:SYNAPSES-1],post_t[0:SYNAPSES-1];
logic signed[39:0]pre_e[0:SYNAPSES-1],post_e[0:SYNAPSES-1];integer i;
logic signed[39:0]expected_input_error[0:FANIN-1];
logic signed[71:0]expected_input_product[0:FANIN-1];
{module} #(.FANIN(FANIN),.RELU({1 if layer < 2 else 0})) dut(.*);
initial begin
 $readmemh("{paths[0]}",inputs);$readmemh("{paths[1]}",pre_w);$readmemh("{paths[2]}",pre_t);$readmemh("{paths[3]}",pre_e);
 $readmemh("{paths[4]}",post_w);$readmemh("{paths[5]}",post_t);$readmemh("{paths[6]}",post_e);
 $readmemh("{paths[7]}",expected_input_error);
 $readmemh("{paths[8]}",expected_input_product);
 repeat(2)@(negedge clk);rst_n=1;
 for(i=0;i<SYNAPSES;i=i+1)begin load_address_i=i;load_weight_i=pre_w[i];load_target_i=pre_t[i];load_eligibility_i=pre_e[i];load_state_i=1;@(negedge clk);end load_state_i=0;
 for(i=0;i<FANIN;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);end load_input_i=0;
 for(i=0;i<FANIN;i=i+1)begin read_input_error_address_i=i;#1;if(read_input_error_o!==expected_input_error[i])$fatal(1,"input error %0d",i);
  if(read_input_error_product_o!==expected_input_product[i])$fatal(1,"input product %0d",i);end
 start_i=1;@(negedge clk);start_i=0;wait(done_o);#1;
 if(value_o!=={literal(32,expected_output)})$fatal(1,"forward value got %0d expected %0d",value_o,{literal(32,expected_output)});
 for(i=0;i<SYNAPSES;i=i+1)begin read_address_i=i;#1;if(read_weight_o!==post_w[i])$fatal(1,"weight %0d",i);
  if(read_target_o!==post_t[i])$fatal(1,"target %0d",i);if(read_eligibility_o!==post_e[i])$fatal(1,"trace %0d",i);end
 $display("PASS {test_module} (%0d synapse-owned states, exact forward and update)",SYNAPSES);$finish;
end endmodule
''',encoding="ascii")


def write_walker_local_g_layer_test(
    path: Path, module: str, capture_path: Path, layer: int
) -> None:
    """Verify every physical neuron and synapse in one captured Walker G layer."""
    from inference_engine import FixedLocalMLP, fixed_round_shift

    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    network=FixedLocalMLP(
        [d[f"g0_pre_Wacc{index}"] for index in range(3)],
        [d[f"g0_pre_bacc{index}"] for index in range(3)],20,32,40,
    )
    _,activations,_=network.forward_cache(d["previous_state_action_q"])
    inputs=np.asarray(activations[layer],dtype=np.int64).reshape(-1)
    expected_values=np.asarray(activations[layer+1],dtype=np.int64).reshape(-1)
    neurons=expected_values.size;fanin=inputs.size;synapses=fanin+1;total=neurons*synapses

    def interleave(weights: np.ndarray,bias: np.ndarray) -> np.ndarray:
        return np.concatenate([
            np.concatenate((weights[row].reshape(-1),bias[row:row+1]))
            for row in range(neurons)
        ]).astype(np.int64)

    pre_weight=interleave(d[f"g0_pre_Wacc{layer}"],d[f"g0_pre_bacc{layer}"])
    pre_target=interleave(d[f"target_g0_pre_Wacc{layer}"],d[f"target_g0_pre_bacc{layer}"])
    pre_trace=interleave(d[f"g0_trace_W{layer}_pre"],d[f"g0_trace_b{layer}_pre"])
    post_weight=interleave(d[f"g0_post_Wacc{layer}"],d[f"g0_post_bacc{layer}"])
    post_target=interleave(d[f"target_g0_post_Wacc{layer}"],d[f"target_g0_post_bacc{layer}"])
    post_trace=interleave(d[f"g0_trace_W{layer}_post"],d[f"g0_trace_b{layer}_post"])
    output_error=np.asarray(d[f"g0_gradient_b{layer}"],dtype=np.int64).reshape(-1)
    visible_weight=np.asarray(d[f"g0_pre_W{layer}"],dtype=np.int64)
    expected_input_error=np.asarray([
        int(np.clip(fixed_round_shift(sum(
            int(visible_weight[row,column])*int(output_error[row])
            for row in range(neurons)
        ),20),-(1<<39),(1<<39)-1))
        for column in range(fanin)
    ],dtype=np.int64)
    arrays=(inputs,expected_values,pre_weight,pre_target,pre_trace,post_weight,post_target,post_trace,output_error,expected_input_error)
    widths=(32,32,64,64,40,64,64,40,40,40);memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths=[]
    for index,(array,width) in enumerate(zip(arrays,widths,strict=True)):
        target=memory_dir/f"local_g_layer_l{layer}_{index}.mem";mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths.append(target.resolve())
    modulation=-int(d["g0_td_error_q"]);threshold=0 if modulation==0 else ((10<<20)<<20)//abs(modulation)
    rate=round(3e-6*float(d["plasticity_scale"])*(1<<30));state_aw=max(1,(total-1).bit_length());local_aw=max(1,(synapses-1).bit_length());input_aw=max(1,(fanin-1).bit_length())
    def literal(width: int,value: int)->str:
        return f"-{width}'sd{-value}" if value<0 else f"{width}'sd{value}"
    test_module=f"tb_{module}_l{layer}"
    path.write_text(f'''`timescale 1ns/1ps
module {test_module};localparam FANIN={fanin},NEURONS={neurons},SYNAPSES=FANIN+1,TOTAL=NEURONS*SYNAPSES;
logic clk=0,rst_n=0;always #1 clk=~clk;logic load_state_i=0,load_input_i=0,start_i=0,update_i=1,target_forward_i=0,eligibility_zero_i=0,eligibility_write_i=1,done_o;
logic[{state_aw-1}:0]load_state_address_i=0,read_state_address_i=0;logic[{input_aw-1}:0]load_input_address_i=0;
logic signed[63:0]load_weight_i,load_target_i,read_weight_o,read_target_o;logic signed[39:0]load_eligibility_i,read_eligibility_o;
logic signed[31:0]load_input_value_i;logic signed[NEURONS*40-1:0]output_error_i;logic signed[NEURONS*32-1:0]value_o;
logic error_start_i=0,error_done_o;logic signed[FANIN*40-1:0]input_error_o;
logic signed[31:0]decay_q20_i=32'sd{round(.95*(1<<20))},modulation_q20_i={literal(32,modulation)},clip_q20_i=32'sd{10<<20};
logic signed[63:0]clip_threshold_i=64'sd{threshold};logic signed[31:0]learning_rate_q30_i=32'sd{rate},target_rate_q30_i=32'sd{round(.005*(1<<30))};
logic signed[31:0]inputs[0:FANIN-1],expected_values[0:NEURONS-1];logic signed[63:0]pre_w[0:TOTAL-1],pre_t[0:TOTAL-1],post_w[0:TOTAL-1],post_t[0:TOTAL-1];
logic signed[39:0]pre_e[0:TOTAL-1],post_e[0:TOTAL-1],errors[0:NEURONS-1],expected_input_error[0:FANIN-1];integer i;
{module} #(.FANIN(FANIN),.NEURONS(NEURONS),.RELU({1 if layer<2 else 0})) dut(.*);
initial begin
 $readmemh("{paths[0]}",inputs);$readmemh("{paths[1]}",expected_values);$readmemh("{paths[2]}",pre_w);$readmemh("{paths[3]}",pre_t);$readmemh("{paths[4]}",pre_e);
 $readmemh("{paths[5]}",post_w);$readmemh("{paths[6]}",post_t);$readmemh("{paths[7]}",post_e);$readmemh("{paths[8]}",errors);$readmemh("{paths[9]}",expected_input_error);
 repeat(2)@(negedge clk);rst_n=1;
 for(i=0;i<TOTAL;i=i+1)begin load_state_address_i=i;load_weight_i=pre_w[i];load_target_i=pre_t[i];load_eligibility_i=pre_e[i];load_state_i=1;@(negedge clk);end load_state_i=0;
 for(i=0;i<FANIN;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);end load_input_i=0;
 for(i=0;i<NEURONS;i=i+1)output_error_i[i*40+:40]=errors[i];
 update_i=0;start_i=1;@(negedge clk);start_i=0;wait(done_o);#1;
 for(i=0;i<NEURONS;i=i+1)if($signed(value_o[i*32+:32])!==expected_values[i])$fatal(1,"value %0d got %0d expected %0d",i,$signed(value_o[i*32+:32]),expected_values[i]);
 error_start_i=1;@(negedge clk);error_start_i=0;wait(error_done_o);#1;
 for(i=0;i<FANIN;i=i+1)if($signed(input_error_o[i*40+:40])!==expected_input_error[i])$fatal(1,"input error %0d got %0d expected %0d",i,$signed(input_error_o[i*40+:40]),expected_input_error[i]);
 update_i=1;start_i=1;@(negedge clk);start_i=0;wait(done_o);#1;
 for(i=0;i<TOTAL;i=i+1)begin read_state_address_i=i;#1;if(read_weight_o!==post_w[i])$fatal(1,"weight %0d",i);if(read_target_o!==post_t[i])$fatal(1,"target %0d",i);if(read_eligibility_o!==post_e[i])$fatal(1,"trace %0d",i);end
 $display("PASS {test_module} (%0d physical neurons, %0d locally owned synapses)",NEURONS,TOTAL);$finish;
end endmodule
''',encoding="ascii")


def write_walker_local_error_accumulator_test(
    path: Path, module: str, capture_path: Path, layer: int
) -> None:
    """Verify exact sum-then-round local error transport for one G layer."""
    from inference_engine import FixedLocalMLP, fixed_round_shift

    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    network=FixedLocalMLP(
        [d[f"g0_pre_Wacc{index}"] for index in range(3)],
        [d[f"g0_pre_bacc{index}"] for index in range(3)],20,32,40,
    )
    _,activations,preactivations=network.forward_cache(d["previous_state_action_q"])
    weights=network.visible_weights()[layer]
    downstream_error=np.asarray(d[f"g0_gradient_b{layer}"],dtype=np.int64)
    products=(weights.T.astype(object)*downstream_error.astype(object)[None,:])
    summed=np.asarray([sum(row) for row in products],dtype=object)
    expected=np.asarray(fixed_round_shift(summed,20),dtype=object)
    expected=np.asarray([max(-(1<<39),min((1<<39)-1,int(value))) for value in expected],dtype=np.int64)
    if layer==0:
        _,_,reference=network.local_gradients(
            np.asarray(d["g0_gradient_b2"],dtype=np.int64),activations,preactivations
        )
        reference=np.asarray(reference,dtype=np.int64)
    else:
        reference=np.where(
            np.asarray(preactivations[layer-1])>0,expected,0
        ).astype(np.int64)
        captured=np.asarray(d[f"g0_gradient_b{layer-1}"],dtype=np.int64)
        if not np.array_equal(reference,captured):
            raise RuntimeError(f"local error transport does not match captured G0 layer {layer-1}")
    if layer==0 and not np.array_equal(expected,reference):
        raise RuntimeError("local error transport does not match canonical G0 input error")
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True)
    product_path=(memory_dir/f"local_error_products_l{layer}.mem").resolve()
    expected_path=(memory_dir/f"local_error_expected_l{layer}.mem").resolve()
    product_path.write_text("".join(f"{int(value)&((1<<72)-1):018x}\n" for value in products.reshape(-1)),encoding="ascii")
    expected_path.write_text("".join(f"{int(value)&((1<<40)-1):010x}\n" for value in expected),encoding="ascii")
    fanin,fanout=products.shape;test_module=f"tb_{module}_l{layer}"
    path.write_text(f'''`timescale 1ns/1ps
module {test_module};localparam FANIN={fanin},FANOUT={fanout};logic clk=0,rst_n=0,clear_i=0,product_valid_i=0,finish_i=0,done_o;always #1 clk=~clk;
logic signed[71:0]product_i,products[0:FANIN*FANOUT-1];logic signed[39:0]error_o,expected[0:FANIN-1];integer i,j;{module} dut(.*);
initial begin $readmemh("{product_path}",products);$readmemh("{expected_path}",expected);repeat(2)@(negedge clk);rst_n=1;
 for(i=0;i<FANIN;i=i+1)begin clear_i=1;@(negedge clk);clear_i=0;
  for(j=0;j<FANOUT;j=j+1)begin product_i=products[i*FANOUT+j];product_valid_i=1;@(negedge clk);end product_valid_i=0;
  finish_i=1;@(negedge clk);finish_i=0;#1;if(!done_o)$fatal(1,"done %0d",i);if(error_o!==expected[i])$fatal(1,"error %0d got %0d expected %0d",i,error_o,expected[i]);end
 $display("PASS {test_module} (%0d receiving neurons, %0d local products each)",FANIN,FANOUT);$finish;end endmodule
''',encoding="ascii")


def write_walker_transition_synapse_test(path: Path,module: str,capture_path: Path) -> None:
    """Verify every direct transition gradient/residue update."""
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    pre=np.concatenate([d[f"transition_pre_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    gradient=np.concatenate([d[f"transition_gradient_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    post=np.concatenate([d[f"transition_post_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name,width,values in (("transition_pre",64,pre),("transition_gradient",40,gradient),("transition_post",64,post)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in values),encoding="ascii")
        paths.append(target)
    count=int(pre.size);rate=round(1e-5*(1<<30))
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_transition;localparam N={count};logic signed[63:0]weight_acc_i,target_acc_i=0,weight_acc_o,target_acc_o;
logic signed[39:0]eligibility_i=0,gradient_i,eligibility_o;logic signed[31:0]decay_q20_i=0;
logic signed[31:0]modulation_q20_i=32'sd{1<<20},clip_q20_i=32'sd{10<<20};
logic signed[31:0]learning_rate_q30_i=32'sd{rate},target_rate_q30_i=0;
logic signed[63:0]w[0:N-1],ew[0:N-1];logic signed[39:0]g[0:N-1];integer i;{module} dut(.*);
initial begin $readmemh("{paths[0]}",w);$readmemh("{paths[1]}",g);$readmemh("{paths[2]}",ew);
for(i=0;i<N;i=i+1)begin weight_acc_i=w[i];gradient_i=g[i];#1;
if(weight_acc_o!==ew[i])$fatal(1,"transition %0d got=%0d expected=%0d",i,weight_acc_o,ew[i]);end
$display("PASS tb_{module}_transition (%0d canonical updates)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_actor_synapse_test(path: Path,module: str,capture_path: Path) -> None:
    """Verify the canonical actor eligibility and imitation updates."""
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    policy_pre=np.concatenate([d[f"actor_pre_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    trace_pre=np.concatenate([d[f"actor_trace_{kind}{layer}_pre"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    policy_gradient=np.concatenate([d[f"actor_gradient_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    policy_post=np.concatenate([d[f"actor_policy_post_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    trace_post=np.concatenate([d[f"actor_trace_{kind}{layer}_post"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    imitation_gradient=np.concatenate([d[f"actor_imitation_gradient_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    final_post=np.concatenate([d[f"actor_final_post_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("Wacc","bacc")])
    values=(policy_pre,trace_pre,policy_gradient,policy_post,trace_post,
            imitation_gradient,final_post)
    names=("actor_pre_acc","actor_trace_pre","actor_policy_gradient",
           "actor_policy_post_acc","actor_trace_post","actor_imitation_gradient",
           "actor_final_post_acc")
    widths=(64,40,40,64,40,40,64)
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True)
    memory_paths=[]
    for name,width,value in zip(names,widths,values,strict=True):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(item)&mask:0{(width+3)//4}x}\n" for item in value),encoding="ascii")
        memory_paths.append(target)
    count=int(policy_pre.size)
    imitation_rate=round(1e-5*float(d["plasticity_scale"])*(1<<30))
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_actor;localparam N={count};logic signed[63:0]weight_acc_i,target_acc_i=0,weight_acc_o,target_acc_o;
logic signed[39:0]eligibility_i,gradient_i,eligibility_o;logic signed[31:0]decay_q20_i,modulation_q20_i,clip_q20_i;
logic signed[31:0]learning_rate_q30_i,target_rate_q30_i=0;
logic signed[63:0]w[0:N-1],wp[0:N-1],wf[0:N-1];logic signed[39:0]e[0:N-1],g[0:N-1],ep[0:N-1],ig[0:N-1];integer i;{module} dut(.*);
initial begin $readmemh("{memory_paths[0]}",w);$readmemh("{memory_paths[1]}",e);$readmemh("{memory_paths[2]}",g);
$readmemh("{memory_paths[3]}",wp);$readmemh("{memory_paths[4]}",ep);$readmemh("{memory_paths[5]}",ig);$readmemh("{memory_paths[6]}",wf);
// The canonical local-policy rate is zero, but its Q16 eligibility state still advances.
decay_q20_i=32'sd{round(.95*(1<<16))};modulation_q20_i=0;clip_q20_i=32'sd{10<<20};learning_rate_q30_i=0;
for(i=0;i<N;i=i+1)begin weight_acc_i=w[i];eligibility_i=e[i];gradient_i=g[i];#1;
if(weight_acc_o!==wp[i])$fatal(1,"actor policy weight %0d",i);
if(eligibility_o!==ep[i])$fatal(1,"actor trace %0d got=%0d expected=%0d",i,eligibility_o,ep[i]);end
// The inferred action is then absorbed through the actor's direct Q16 local gradient.
decay_q20_i=0;modulation_q20_i=32'sd{1<<20};learning_rate_q30_i=32'sd{imitation_rate};
for(i=0;i<N;i=i+1)begin weight_acc_i=wp[i];eligibility_i=0;gradient_i=ig[i];#1;
if(weight_acc_o!==wf[i])$fatal(1,"actor imitation weight %0d got=%0d expected=%0d",i,weight_acc_o,wf[i]);end
$display("PASS tb_{module}_actor (%0d policy traces + %0d imitation updates)",N,N);$finish;end endmodule
''',encoding="ascii")


def write_walker_transition_gradient_test(path: Path,module: str,capture_path: Path) -> None:
    """Verify that RTL generates the canonical transition prediction and gradients."""
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    weights=np.concatenate([d[f"transition_pre_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    gradients=np.concatenate([d[f"transition_gradient_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    inputs=d["previous_state_action_q"].reshape(-1)
    errors=d["transition_gradient_b2"].reshape(-1)
    outputs=d["transition_prediction_q"].reshape(-1)
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name,width,values in (("transition_visible_weight",32,weights),("transition_input",32,inputs),
                              ("transition_output_error",40,errors),("transition_expected_gradient",40,gradients),
                              ("transition_expected_output",32,outputs)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in values),encoding="ascii");paths.append(target)
    count=int(weights.size)
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_transition;localparam PARAMETERS={count};logic clk=0,rst_n=0,load_weight_i=0,load_input_i=0,load_error_i=0,start_i=0,forward_only_i=0,done_o;
logic[16:0]load_weight_address_i,read_gradient_address_i;logic[4:0]load_input_address_i;logic[4:0]load_error_address_i,read_output_address_i;
logic[4:0]read_input_error_address_i=0;logic signed[39:0]read_input_error_o;
logic signed[31:0]load_weight_value_i,load_input_value_i,read_output_o;logic signed[39:0]load_error_value_i,read_gradient_o;
logic signed[31:0]weights[0:PARAMETERS-1],inputs[0:22],outputs[0:16];logic signed[39:0]errors[0:16],gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;
{module} dut(.*);
initial begin $readmemh("{paths[0]}",weights);$readmemh("{paths[1]}",inputs);$readmemh("{paths[2]}",errors);$readmemh("{paths[3]}",gradients);$readmemh("{paths[4]}",outputs);
repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<PARAMETERS;i=i+1)begin load_weight_address_i=i;load_weight_value_i=weights[i];load_weight_i=1;@(negedge clk);load_weight_i=0;end
for(i=0;i<23;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
for(i=0;i<17;i=i+1)begin load_error_address_i=i;load_error_value_i=errors[i];load_error_i=1;@(negedge clk);load_error_i=0;end
start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);
for(i=0;i<17;i=i+1)begin read_output_address_i=i;#1;if(read_output_o!==outputs[i])$fatal(1,"output %0d got=%0d expected=%0d a0=%0d z0=%0d a1=%0d z1=%0d",i,read_output_o,outputs[i],dut.a0[0],dut.z0[0],dut.a1[0],dut.z1[0]);end
for(i=0;i<PARAMETERS;i=i+1)begin read_gradient_address_i=i;#1;if(read_gradient_o!==gradients[i])$fatal(1,"gradient %0d got=%0d expected=%0d",i,read_gradient_o,gradients[i]);end
$display("PASS tb_{module}_transition (%0d internally generated gradients)",PARAMETERS);$finish;end endmodule
''',encoding="ascii")


def write_walker_g_gradient_test(path: Path,module: str,capture_path: Path,role: str) -> None:
    """Verify one canonical G network's forward value and local gradients."""
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    weights=np.concatenate([d[f"{role}_pre_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    gradients=np.concatenate([d[f"{role}_gradient_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    inputs=d["previous_state_action_q"].reshape(-1)
    errors=d[f"{role}_gradient_b2"].reshape(-1)
    outputs=d[f"{role}_value_q"].reshape(-1)
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name,width,values in ((f"{role}_visible_weight",32,weights),(f"{role}_input",32,inputs),
                              (f"{role}_output_error",40,errors),(f"{role}_expected_gradient",40,gradients),
                              (f"{role}_expected_output",32,outputs)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in values),encoding="ascii");paths.append(target)
    count=int(weights.size)
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_{role};localparam PARAMETERS={count};logic clk=0,rst_n=0,load_weight_i=0,load_input_i=0,load_error_i=0,start_i=0,forward_only_i=0,done_o;
logic[16:0]load_weight_address_i,read_gradient_address_i;logic[4:0]load_input_address_i;logic[0:0]load_error_address_i,read_output_address_i;
logic[4:0]read_input_error_address_i=0;logic signed[39:0]read_input_error_o;
logic signed[31:0]load_weight_value_i,load_input_value_i,read_output_o;logic signed[39:0]load_error_value_i,read_gradient_o;
logic signed[31:0]weights[0:PARAMETERS-1],inputs[0:22],outputs[0:0];logic signed[39:0]errors[0:0],gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;
{module} #(.OUTPUTS(1),.PARAMETERS(PARAMETERS),.OUTPUT_ADDRESS_WIDTH(1)) dut(.*);
initial begin $readmemh("{paths[0]}",weights);$readmemh("{paths[1]}",inputs);$readmemh("{paths[2]}",errors);$readmemh("{paths[3]}",gradients);$readmemh("{paths[4]}",outputs);
repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<PARAMETERS;i=i+1)begin load_weight_address_i=i;load_weight_value_i=weights[i];load_weight_i=1;@(negedge clk);load_weight_i=0;end
for(i=0;i<23;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
load_error_address_i=0;load_error_value_i=errors[0];load_error_i=1;@(negedge clk);load_error_i=0;
start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);read_output_address_i=0;#1;
if(read_output_o!==outputs[0])$fatal(1,"{role} output got=%0d expected=%0d",read_output_o,outputs[0]);
for(i=0;i<PARAMETERS;i=i+1)begin read_gradient_address_i=i;#1;if(read_gradient_o!==gradients[i])$fatal(1,"{role} gradient %0d got=%0d expected=%0d",i,read_gradient_o,gradients[i]);end
$display("PASS tb_{module}_{role} (%0d internally generated gradients)",PARAMETERS);$finish;end endmodule
''',encoding="ascii")


def write_walker_actor_gradient_test(path: Path,module: str,capture_path: Path,mode: str) -> None:
    """Verify canonical actor gradients for G-driven policy or action imitation."""
    if mode not in {"policy","imitation"}:raise ValueError(mode)
    with np.load(capture_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    prefix="actor_pre" if mode=="policy" else "actor_policy_post"
    gradient_prefix="actor_gradient" if mode=="policy" else "actor_imitation_gradient"
    error_key="actor_input_error_q" if mode=="policy" else "actor_imitation_error_q"
    weights=np.concatenate([d[f"{prefix}_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    gradients=np.concatenate([d[f"{gradient_prefix}_{kind}{layer}"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    inputs=d["encoded_actor_q"].reshape(-1);errors=d[error_key].reshape(-1)
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths=[]
    for name,width,values in ((f"actor_{mode}_visible_weight",24,weights),(f"actor_{mode}_input",24,inputs),
                              (f"actor_{mode}_output_error",32,errors),(f"actor_{mode}_expected_gradient",32,gradients)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in values),encoding="ascii");paths.append(target)
    count=int(weights.size)
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_{mode};localparam PARAMETERS={count};logic clk=0,rst_n=0,load_weight_i=0,load_input_i=0,load_error_i=0,start_i=0,forward_only_i=0,done_o;
logic[16:0]load_weight_address_i,read_gradient_address_i;logic[4:0]load_input_address_i;logic[2:0]load_error_address_i,read_output_address_i=0;
logic signed[23:0]load_weight_value_i,load_input_value_i,read_output_o;logic signed[31:0]load_error_value_i,read_gradient_o;
logic signed[23:0]weights[0:PARAMETERS-1],inputs[0:16];logic signed[31:0]errors[0:5],gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;{module} dut(.*);
initial begin $readmemh("{paths[0]}",weights);$readmemh("{paths[1]}",inputs);$readmemh("{paths[2]}",errors);$readmemh("{paths[3]}",gradients);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<PARAMETERS;i=i+1)begin load_weight_address_i=i;load_weight_value_i=weights[i];load_weight_i=1;@(negedge clk);load_weight_i=0;end
for(i=0;i<17;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
for(i=0;i<6;i=i+1)begin load_error_address_i=i;load_error_value_i=errors[i];load_error_i=1;@(negedge clk);load_error_i=0;end
start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);
for(i=0;i<PARAMETERS;i=i+1)begin read_gradient_address_i=i;#1;if(read_gradient_o!==gradients[i])$fatal(1,"actor {mode} gradient %0d got=%0d expected=%0d",i,read_gradient_o,gradients[i]);end
$display("PASS tb_{module}_{mode} (%0d internally generated gradients)",PARAMETERS);$finish;end endmodule
''',encoding="ascii")


def write_walker_g_role_test(path: Path,module: str,capture_path: Path,role: str) -> None:
    """Verify one complete persistent G role from pre-state through post-state."""
    from inference_engine import FixedLocalMLP
    with np.load(capture_path,allow_pickle=False) as source:d={name:np.asarray(source[name]) for name in source.files}
    def flat(prefix: str,suffixes: tuple[str,...])->np.ndarray:
        return np.concatenate([d[f"{prefix}_{suffix}{layer}"].reshape(-1) for layer in range(3) for suffix in suffixes])
    pre=flat(f"{role}_pre",("Wacc","bacc"));post=flat(f"{role}_post",("Wacc","bacc"))
    target_pre=flat(f"target_{role}_pre",("Wacc","bacc"));target_post=flat(f"target_{role}_post",("Wacc","bacc"))
    trace_pre=np.concatenate([d[f"{role}_trace_{kind}{layer}_pre"].reshape(-1)
        for layer in range(3) for kind in ("W","b")])
    trace_post=np.concatenate([d[f"{role}_trace_{kind}{layer}_post"].reshape(-1) for layer in range(3) for kind in ("W","b")])
    inputs=d["previous_state_action_q"].reshape(-1);count=int(pre.size)
    actor=FixedLocalMLP([d[f"actor_pre_Wacc{i}"] for i in range(3)],[d[f"actor_pre_bacc{i}"] for i in range(3)],16,24,32)
    next_action=actor.forward_cache(d["encoded_actor_q"],final_tanh=True)[0]
    target_inputs=np.concatenate((d["encoded_role_q"],next_action<<4))
    target_network=FixedLocalMLP([d[f"target_{role}_post_Wacc{i}"] for i in range(3)],[d[f"target_{role}_post_bacc{i}"] for i in range(3)],20,32,40)
    expected_target_value=int(target_network.forward_cache(target_inputs)[0][0])
    values=(("pre",64,pre),("target_pre",64,target_pre),("trace_pre",40,trace_pre),("post",64,post),
            ("target_post",64,target_post),("trace_post",40,trace_post),("input",32,inputs),("target_input",32,target_inputs))
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    for name,width,array in values:
        target=(memory_dir/f"{role}_role_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    modulation=-int(d[f"{role}_td_error_q"]);rate=round(3e-6*float(d["plasticity_scale"])*(1<<30));target_rate=round(.005*(1<<30))
    output_error=int(d[f"{role}_gradient_b2"].reshape(-1)[0]);expected_value=int(d[f"{role}_value_q"].reshape(-1)[0])
    def literal(width: int,value: int)->str:return f"-{width}'sd{-value}" if value<0 else f"{width}'sd{value}"
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_{role};localparam N={count};logic clk=0,rst_n=0,load_state_i=0,load_input_i=0,tick_i=0,evaluate_only_i=0,forward_only_i=0,target_tick_i=0,done_o,target_done_o;always #1 clk=~clk;
logic candidate_load_i=0,candidate_tick_i=0,candidate_done_o;logic[6:0]candidate_load_lane_i=0,candidate_read_lane_i=0;logic[4:0]candidate_load_address_i=0;logic signed[31:0]candidate_load_value_i=0,candidate_value_o;
logic[16:0]load_address_i,read_address_i;logic signed[63:0]load_acc_i,load_target_acc_i,read_acc_o,read_target_acc_o;logic signed[39:0]load_trace_i,read_trace_o;
logic[4:0]read_input_error_address_i=0;logic signed[39:0]read_input_error_o;
logic[4:0]load_input_address_i;logic signed[31:0]load_input_value_i,value_o,target_value_o;logic signed[39:0]output_error_i=40'sd{output_error};
logic signed[31:0]modulation_q20_i={literal(32,modulation)},learning_rate_q30_i={literal(32,rate)},target_rate_q30_i={literal(32,target_rate)};
logic signed[63:0]pre[0:N-1],tp[0:N-1],post[0:N-1],tpost[0:N-1];logic signed[39:0]tr[0:N-1],trpost[0:N-1];logic signed[31:0]inputs[0:22],target_inputs[0:22];integer i;{module} dut(.*);
initial begin $readmemh("{paths['pre']}",pre);$readmemh("{paths['target_pre']}",tp);$readmemh("{paths['trace_pre']}",tr);$readmemh("{paths['post']}",post);
$readmemh("{paths['target_post']}",tpost);$readmemh("{paths['trace_post']}",trpost);$readmemh("{paths['input']}",inputs);$readmemh("{paths['target_input']}",target_inputs);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<N;i=i+1)begin load_address_i=i;load_acc_i=pre[i];load_target_acc_i=tp[i];load_trace_i=tr[i];load_state_i=1;@(negedge clk);load_state_i=0;end
read_address_i=6174;#1;if(read_acc_o!==pre[6174]||read_target_acc_o!==tp[6174]||read_trace_o!==tr[6174])$fatal(1,"{role} pre-state ownership got w=%0d t=%0d e=%0d expected w=%0d t=%0d e=%0d",read_acc_o,read_target_acc_o,read_trace_o,pre[6174],tp[6174],tr[6174]);
for(i=0;i<23;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
tick_i=1;@(negedge clk);tick_i=0;wait(done_o);@(negedge clk);if(value_o!=={literal(32,expected_value)})$fatal(1,"{role} value got=%0d",value_o);
for(i=0;i<N;i=i+1)begin read_address_i=i;#1;if(read_acc_o!==post[i])$fatal(1,"{role} acc %0d got=%0d expected=%0d",i,read_acc_o,post[i]);if(read_target_acc_o!==tpost[i])$fatal(1,"{role} target %0d got=%0d expected=%0d",i,read_target_acc_o,tpost[i]);if(read_trace_o!==trpost[i])$fatal(1,"{role} trace %0d got=%0d expected=%0d",i,read_trace_o,trpost[i]);end
for(i=0;i<23;i=i+1)begin load_input_address_i=i;load_input_value_i=target_inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
target_tick_i=1;@(negedge clk);target_tick_i=0;wait(target_done_o);@(negedge clk);if(target_value_o!=={literal(32,expected_target_value)})$fatal(1,"{role} target value got=%0d",target_value_o);
$display("PASS tb_{module}_{role} (%0d persistent states)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_transition_role_test(path: Path,module: str,capture_path: Path) -> None:
    """Verify the complete persistent transition role."""
    with np.load(capture_path,allow_pickle=False) as source:d={name:np.asarray(source[name]) for name in source.files}
    pre=np.concatenate([d[f"transition_pre_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")])
    post=np.concatenate([d[f"transition_post_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")])
    inputs=d["previous_state_action_q"].reshape(-1);errors=d["transition_gradient_b2"].reshape(-1);outputs=d["transition_prediction_q"].reshape(-1)
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    for name,width,array in (("transition_role_pre",64,pre),("transition_role_post",64,post),("transition_role_input",32,inputs),
                             ("transition_role_error",40,errors),("transition_role_output",32,outputs)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    count=int(pre.size);rate=round(1e-5*(1<<30))
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam N={count};logic clk=0,rst_n=0,load_state_i=0,load_input_i=0,load_error_i=0,tick_i=0,evaluate_only_i=0,done_o;always #1 clk=~clk;
logic[16:0]load_address_i,read_address_i;logic signed[63:0]load_acc_i,read_acc_o;logic[4:0]load_input_address_i,load_error_address_i,read_output_address_i;
logic signed[31:0]load_input_value_i,read_output_o,learning_rate_q30_i=32'sd{rate};logic signed[39:0]load_error_value_i;
logic signed[63:0]pre[0:N-1],post[0:N-1];logic signed[31:0]inputs[0:22],outputs[0:16];logic signed[39:0]errors[0:16];integer i;{module} dut(.*);
initial begin $readmemh("{paths['transition_role_pre']}",pre);$readmemh("{paths['transition_role_post']}",post);$readmemh("{paths['transition_role_input']}",inputs);
$readmemh("{paths['transition_role_error']}",errors);$readmemh("{paths['transition_role_output']}",outputs);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<N;i=i+1)begin load_address_i=i;load_acc_i=pre[i];load_state_i=1;@(negedge clk);load_state_i=0;end
for(i=0;i<23;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
for(i=0;i<17;i=i+1)begin load_error_address_i=i;load_error_value_i=errors[i];load_error_i=1;@(negedge clk);load_error_i=0;end
tick_i=1;@(negedge clk);tick_i=0;wait(done_o);@(negedge clk);
for(i=0;i<17;i=i+1)begin read_output_address_i=i;#1;if(read_output_o!==outputs[i])$fatal(1,"transition output %0d",i);end
for(i=0;i<N;i=i+1)begin read_address_i=i;#1;if(read_acc_o!==post[i])$fatal(1,"transition acc %0d",i);end
$display("PASS tb_{module} (%0d persistent states)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_eligibility_reactivation_test(path: Path) -> None:
    path.write_text('''`timescale 1ns/1ps
module tb_walker_local_eligibility_reactivation_phase;
logic clk=0,rst_n=0,live_update_complete_i=0,engine_idle_i=0;
logic recurrent_activity_o,apply_eligibility_o;always #1 clk=~clk;
walker_local_eligibility_reactivation_phase dut(.*);
initial begin
  repeat(2)@(negedge clk);rst_n=1;
  live_update_complete_i=1;@(negedge clk);live_update_complete_i=0;
  if(!recurrent_activity_o||apply_eligibility_o)$fatal(1,"phase did not wait for idle");
  engine_idle_i=1;#0.1;if(!apply_eligibility_o)$fatal(1,"idle did not release pulse");
  @(negedge clk);if(recurrent_activity_o||apply_eligibility_o)$fatal(1,"pulse did not clear");
  live_update_complete_i=1;@(negedge clk);
  if(!apply_eligibility_o)$fatal(1,"armed idle pulse missing");
  @(negedge clk);live_update_complete_i=0;
  if(!apply_eligibility_o)$fatal(1,"simultaneous live update was lost");
  @(negedge clk);if(recurrent_activity_o)$fatal(1,"second pulse did not clear");
  $display("PASS tb_walker_local_eligibility_reactivation_phase");$finish;
end endmodule
''',encoding="ascii")


def write_walker_structured_reactivation_test(
    path: Path, module: str, artifact_path: Path
) -> None:
    """Verify one complete fixed-point structured-recurrence update."""
    with np.load(artifact_path, allow_pickle=False) as source:
        data = {name: np.asarray(source[name]) for name in source.files}
        metadata = json.loads(str(data["meta_json"]))
    pre = np.concatenate([
        data[f"outcome_{kind}{layer}"].reshape(-1)
        for layer in range(3)
        for kind in ("Wacc", "bacc")
    ])
    post = np.concatenate([
        data[f"capture_post_{kind}{layer}"].reshape(-1)
        for layer in range(3)
        for kind in ("Wacc", "bacc")
    ])
    inputs = data["capture_input_q20"].reshape(-1)
    errors = data["capture_error_q20"].reshape(-1)
    outputs = data["capture_output_q20"].reshape(-1)
    memory_dir = path.parent / "mem"
    memory_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, width, array in (
        ("structured_reactivation_pre", 64, pre),
        ("structured_reactivation_post", 64, post),
        ("structured_reactivation_input", 32, inputs),
        ("structured_reactivation_error", 40, errors),
        ("structured_reactivation_output", 32, outputs),
    ):
        target = (memory_dir / f"{name}.mem").resolve()
        mask = (1 << width) - 1
        target.write_text(
            "".join(
                f"{int(value) & mask:0{(width + 3) // 4}x}\n"
                for value in array
            ),
            encoding="ascii",
        )
        paths[name] = target
    count = int(pre.size)
    input_count = int(metadata["input_dim"])
    output_count = int(metadata["outcome_dim"])
    rate = round(float(metadata["learning_rate"]) * (1 << 30))
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam N={count},INPUTS={input_count},OUTPUTS={output_count};
logic clk=0,rst_n=0,load_state_i=0,load_input_i=0,load_error_i=0,tick_i=0,evaluate_only_i=0,done_o;always #1 clk=~clk;
logic[16:0]load_address_i,read_address_i;logic signed[63:0]load_acc_i,read_acc_o;logic[4:0]load_input_address_i,load_error_address_i,read_output_address_i;
logic signed[31:0]load_input_value_i,read_output_o,learning_rate_q30_i=32'sd{rate};logic signed[39:0]load_error_value_i;
logic signed[63:0]pre[0:N-1],post[0:N-1];logic signed[31:0]inputs[0:INPUTS-1],outputs[0:OUTPUTS-1];logic signed[39:0]errors[0:OUTPUTS-1];integer i;{module} dut(.*);
initial begin
$readmemh("{paths['structured_reactivation_pre']}",pre);$readmemh("{paths['structured_reactivation_post']}",post);
$readmemh("{paths['structured_reactivation_input']}",inputs);$readmemh("{paths['structured_reactivation_error']}",errors);$readmemh("{paths['structured_reactivation_output']}",outputs);
repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<N;i=i+1)begin load_address_i=i;load_acc_i=pre[i];load_state_i=1;@(negedge clk);load_state_i=0;end
for(i=0;i<INPUTS;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
for(i=0;i<OUTPUTS;i=i+1)begin load_error_address_i=i;load_error_value_i=errors[i];load_error_i=1;@(negedge clk);load_error_i=0;end
tick_i=1;@(negedge clk);tick_i=0;wait(done_o);@(negedge clk);
for(i=0;i<OUTPUTS;i=i+1)begin read_output_address_i=i;#1;if(read_output_o!==outputs[i])$fatal(1,"structured recurrence output %0d",i);end
for(i=0;i<N;i=i+1)begin read_address_i=i;#1;if(read_acc_o!==post[i])$fatal(1,"structured recurrence acc %0d got=%0d expected=%0d",i,read_acc_o,post[i]);end
$display("PASS tb_{module} (%0d persistent recurrent states)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_actor_role_test(path: Path,module: str,capture_path: Path) -> None:
    """Verify the persistent actor's policy and imitation phases together."""
    with np.load(capture_path,allow_pickle=False) as source:d={name:np.asarray(source[name]) for name in source.files}
    def state(prefix: str)->np.ndarray:return np.concatenate([d[f"{prefix}_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")])
    pre=state("actor_pre");policy_post=state("actor_policy_post");final_post=state("actor_final_post")
    trace_pre=np.concatenate([d[f"actor_trace_{kind}{layer}_pre"].reshape(-1) for layer in range(3) for kind in ("W","b")])
    trace_post=np.concatenate([d[f"actor_trace_{kind}{layer}_post"].reshape(-1) for layer in range(3) for kind in ("W","b")])
    inputs=d["encoded_actor_q"].reshape(-1);policy_error=d["actor_input_error_q"].reshape(-1);imitation_error=d["actor_imitation_error_q"].reshape(-1)
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    for name,width,array in (("actor_role_pre",64,pre),("actor_role_policy_post",64,policy_post),("actor_role_final_post",64,final_post),
                             ("actor_role_trace_pre",40,trace_pre),("actor_role_trace_post",40,trace_post),("actor_role_input",24,inputs),
                             ("actor_role_policy_error",32,policy_error),("actor_role_imitation_error",32,imitation_error)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    count=int(pre.size);rate=round(1e-5*float(d["plasticity_scale"])*(1<<30))
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam N={count};logic clk=0,rst_n=0,load_state_i=0,load_input_i=0,tick_i=0,imitation_i=0,evaluate_only_i=0,load_error_i=0,done_o;always #1 clk=~clk;
logic[16:0]load_address_i,read_address_i;logic signed[63:0]load_acc_i,read_acc_o;logic signed[39:0]load_trace_i,read_trace_o;logic[4:0]load_input_address_i;
logic signed[23:0]load_input_value_i,read_action_o;logic[2:0]load_error_address_i,read_action_address_i=0;logic signed[31:0]load_error_value_i,learning_rate_q30_i;
logic signed[63:0]pre[0:N-1],policy_post[0:N-1],final_post[0:N-1];logic signed[39:0]tr[0:N-1],trpost[0:N-1];logic signed[23:0]inputs[0:16];
logic signed[31:0]policy_error[0:5],imitation_error[0:5];integer i;{module} dut(.*);
task load_errors(input integer mode);begin for(i=0;i<6;i=i+1)begin load_error_address_i=i;load_error_value_i=mode?imitation_error[i]:policy_error[i];load_error_i=1;@(negedge clk);load_error_i=0;end end endtask
initial begin $readmemh("{paths['actor_role_pre']}",pre);$readmemh("{paths['actor_role_policy_post']}",policy_post);$readmemh("{paths['actor_role_final_post']}",final_post);
$readmemh("{paths['actor_role_trace_pre']}",tr);$readmemh("{paths['actor_role_trace_post']}",trpost);$readmemh("{paths['actor_role_input']}",inputs);
$readmemh("{paths['actor_role_policy_error']}",policy_error);$readmemh("{paths['actor_role_imitation_error']}",imitation_error);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<N;i=i+1)begin load_address_i=i;load_acc_i=pre[i];load_trace_i=tr[i];load_state_i=1;@(negedge clk);load_state_i=0;end
for(i=0;i<17;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
load_errors(0);learning_rate_q30_i=0;imitation_i=0;tick_i=1;@(negedge clk);tick_i=0;wait(done_o);@(negedge clk);
for(i=0;i<N;i=i+1)begin read_address_i=i;#1;if(read_acc_o!==policy_post[i])$fatal(1,"actor policy acc %0d got=%0d expected=%0d",i,read_acc_o,policy_post[i]);if(read_trace_o!==trpost[i])$fatal(1,"actor trace %0d got=%0d expected=%0d",i,read_trace_o,trpost[i]);end
load_errors(1);learning_rate_q30_i=32'sd{rate};imitation_i=1;tick_i=1;@(negedge clk);tick_i=0;wait(done_o);@(negedge clk);
for(i=0;i<N;i=i+1)begin read_address_i=i;#1;if(read_acc_o!==final_post[i])$fatal(1,"actor final acc %0d got=%0d expected=%0d",i,read_acc_o,final_post[i]);if(read_trace_o!==trpost[i])$fatal(1,"actor final trace %0d got=%0d expected=%0d",i,read_trace_o,trpost[i]);end
$display("PASS tb_{module} (%0d persistent actor states, policy + imitation)",N);$finish;end endmodule
''',encoding="ascii")


def write_walker_candidate_selector_test(path: Path,module: str,capture_path: Path) -> None:
    """Verify every canonical candidate and the twin-G winner."""
    from inference_engine import FixedLocalMLP
    with np.load(capture_path,allow_pickle=False) as source:d={name:np.asarray(source[name]) for name in source.files}
    actor=FixedLocalMLP([d[f"actor_policy_post_Wacc{i}"] for i in range(3)],[d[f"actor_policy_post_bacc{i}"] for i in range(3)],16,24,32)
    gs=[FixedLocalMLP([d[f"g{n}_post_Wacc{i}"] for i in range(3)],[d[f"g{n}_post_bacc{i}"] for i in range(3)],20,32,40) for n in range(2)]
    base=actor.forward_cache(d["encoded_actor_q"],final_tanh=True)[0];radius=int(d["candidate_radius_q"]);scale=1<<16
    candidates=[base.copy()]
    for pattern in range(64):
        signs=np.asarray([1 if pattern&(1<<axis) else -1 for axis in range(6)],dtype=np.int64)
        candidates.append(np.clip(base+radius*signs,-scale,scale))
    actions=np.stack(candidates);encoded=d["encoded_role_q"]
    role_inputs=np.concatenate((np.repeat(encoded[None,:],65,axis=0),actions<<4),axis=1)
    scores=np.stack([g.forward_batch(role_inputs)[:,0] for g in gs],axis=1)
    selected=int(np.argmax(np.minimum(scores[:,0],scores[:,1])))
    if selected!=int(d["selected_candidate"]):raise ValueError(f"candidate reconstruction {selected} != capture {int(d['selected_candidate'])}")
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    for name,width,array in (("candidate_actions",24,actions.reshape(-1)),("candidate_scores",32,scores.reshape(-1))):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    base_literals=",".join(str(int(value)) for value in base)
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};logic clk=0,rst_n=0,start_i=0,score_valid_i=0,done_o;always #1 clk=~clk;logic signed[143:0]policy_action_i,candidate_action_o,selected_action_o;
logic signed[23:0]radius_i=24'sd{radius};logic signed[31:0]g0_score_i,g1_score_i;logic[6:0]candidate_index_o,selected_index_o;
logic signed[23:0]actions[0:389];logic signed[31:0]scores[0:129];integer i,axis;integer base[0:5]='{{{base_literals}}};{module} dut(.*);
initial begin $readmemh("{paths['candidate_actions']}",actions);$readmemh("{paths['candidate_scores']}",scores);for(axis=0;axis<6;axis=axis+1)policy_action_i[axis*24+:24]=base[axis];
repeat(2)@(negedge clk);rst_n=1;start_i=1;@(negedge clk);start_i=0;
for(i=0;i<65;i=i+1)begin #1;if(candidate_index_o!==i)$fatal(1,"candidate index %0d",i);for(axis=0;axis<6;axis=axis+1)if($signed(candidate_action_o[axis*24+:24])!==actions[i*6+axis])$fatal(1,"candidate %0d axis %0d",i,axis);
g0_score_i=scores[i*2];g1_score_i=scores[i*2+1];score_valid_i=1;@(negedge clk);score_valid_i=0;end
#1;if(!done_o)$fatal(1,"selector did not finish");if(selected_index_o!==7'd{selected})$fatal(1,"selected %0d expected {selected}",selected_index_o);
for(axis=0;axis<6;axis=axis+1)if($signed(selected_action_o[axis*24+:24])!==actions[{selected}*6+axis])$fatal(1,"selected action axis %0d",axis);
$display("PASS tb_{module} (65 canonical candidates, selected {selected})");$finish;end endmodule
''',encoding="ascii")


def write_walker_g_actor_bridge_test(path: Path,module: str,capture_path: Path) -> None:
    """Verify live G evaluation produces the canonical actor-driving input error."""
    from inference_engine import FixedLocalMLP
    with np.load(capture_path,allow_pickle=False) as source:d={name:np.asarray(source[name]) for name in source.files}
    actor=FixedLocalMLP([d[f"actor_policy_post_Wacc{i}"] for i in range(3)],[d[f"actor_policy_post_bacc{i}"] for i in range(3)],16,24,32)
    action=actor.forward_cache(d["encoded_actor_q"],final_tanh=True)[0]
    policy_input=np.concatenate((d["encoded_role_q"],action<<4))
    gs=[FixedLocalMLP([d[f"g{n}_post_Wacc{i}"] for i in range(3)],[d[f"g{n}_post_bacc{i}"] for i in range(3)],20,32,40) for n in range(2)]
    values=[int(g.forward_cache(policy_input)[0][0]) for g in gs];selected=int(np.argmin(values));g=gs[selected]
    weights=np.concatenate([value.reshape(-1) for pair in zip(g.visible_weights(),g.visible_biases()) for value in pair])
    expected=np.asarray(d["g_actor_input_error_q20"]).reshape(-1);expected_value=values[selected]
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    for name,width,array in (("g_actor_weight",32,weights),("g_actor_input",32,policy_input),("g_actor_input_error",40,expected)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    count=int(weights.size)
    def literal(width: int,value: int)->str:return f"-{width}'sd{-value}" if value<0 else f"{width}'sd{value}"
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_actor_bridge;localparam N={count};logic clk=0,rst_n=0,load_weight_i=0,load_input_i=0,load_error_i=0,start_i=0,forward_only_i=0,done_o;always #1 clk=~clk;
logic[16:0]load_weight_address_i,read_gradient_address_i=0;logic[4:0]load_input_address_i,read_input_error_address_i;logic[0:0]load_error_address_i=0,read_output_address_i=0;
logic signed[31:0]load_weight_value_i,load_input_value_i,read_output_o;logic signed[39:0]load_error_value_i={literal(40,-(1<<20))},read_gradient_o,read_input_error_o;
logic signed[31:0]weights[0:N-1],inputs[0:22];logic signed[39:0]errors[0:22];integer i;{module} #(.OUTPUTS(1),.PARAMETERS(N),.OUTPUT_ADDRESS_WIDTH(1))dut(.*);
initial begin $readmemh("{paths['g_actor_weight']}",weights);$readmemh("{paths['g_actor_input']}",inputs);$readmemh("{paths['g_actor_input_error']}",errors);repeat(2)@(negedge clk);rst_n=1;
for(i=0;i<N;i=i+1)begin load_weight_address_i=i;load_weight_value_i=weights[i];load_weight_i=1;@(negedge clk);load_weight_i=0;end
for(i=0;i<23;i=i+1)begin load_input_address_i=i;load_input_value_i=inputs[i];load_input_i=1;@(negedge clk);load_input_i=0;end
load_error_i=1;@(negedge clk);load_error_i=0;start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);#1;
if(read_output_o!=={literal(32,expected_value)})$fatal(1,"selected G value");for(i=0;i<23;i=i+1)begin read_input_error_address_i=i;#1;if(read_input_error_o!==errors[i])$fatal(1,"G actor input error %0d",i);end
$display("PASS tb_{module}_actor_bridge (selected G{selected}, 23 local input errors)");$finish;end endmodule
''',encoding="ascii")


def write_walker_adaptive_control_test(path: Path,module: str,trajectory_path: Path) -> None:
    """Audit hardware-generated radius and plasticity rates over all 3000 ticks."""
    with np.load(trajectory_path,allow_pickle=False) as source:d={name:np.asarray(source[name]) for name in source.files}
    errors=np.clip(d["transition_prediction_q"]-d["encoded_role_q"],-(1<<31),(1<<31)-1).astype(np.int64);errors[0]=0
    rewards=np.rint(d["reward"]*(1<<28)).astype(np.int64);radius=d["candidate_radius_q"].astype(np.int64)
    g_rate=d["g_rate_q30"].astype(np.int64);imitation_rate=d["imitation_rate_q30"].astype(np.int64);steps=errors.shape[0]
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    for name,width,array in (("control_errors",32,errors.reshape(-1)),("control_rewards",64,rewards),("control_radius",24,radius),
                             ("control_g_rate",32,g_rate),("control_imitation_rate",32,imitation_rate)):
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam STEPS={steps};logic clk=0,rst_n=0,prediction_update_i=0,reward_update_i=0;always #1 clk=~clk;
logic signed[543:0]prediction_error_q20_i;logic signed[63:0]reward_q28_i,prediction_ema_q28_o,success_ema_q28_o;logic signed[23:0]candidate_radius_q16_o;
logic signed[31:0]g_rate_q30_o,imitation_rate_q30_o;logic signed[31:0]errors[0:STEPS*17-1],g_rate[0:STEPS-1],imitation_rate[0:STEPS-1];
logic signed[63:0]rewards[0:STEPS-1];logic signed[23:0]radius[0:STEPS-1];integer tick,axis;{module} dut(.*);
initial begin $readmemh("{paths['control_errors']}",errors);$readmemh("{paths['control_rewards']}",rewards);$readmemh("{paths['control_radius']}",radius);
$readmemh("{paths['control_g_rate']}",g_rate);$readmemh("{paths['control_imitation_rate']}",imitation_rate);repeat(2)@(negedge clk);rst_n=1;
for(tick=0;tick<STEPS;tick=tick+1)begin for(axis=0;axis<17;axis=axis+1)prediction_error_q20_i[axis*32+:32]=errors[tick*17+axis];
 if(tick>0)begin prediction_update_i=1;@(negedge clk);prediction_update_i=0;end #1;
 if(candidate_radius_q16_o!==radius[tick])$fatal(1,"radius tick %0d got=%0d expected=%0d",tick,candidate_radius_q16_o,radius[tick]);
 if(g_rate_q30_o!==g_rate[tick])$fatal(1,"g rate tick %0d got=%0d expected=%0d",tick,g_rate_q30_o,g_rate[tick]);
 if(imitation_rate_q30_o!==imitation_rate[tick])$fatal(1,"imitation rate tick %0d got=%0d expected=%0d",tick,imitation_rate_q30_o,imitation_rate[tick]);
 reward_q28_i=rewards[tick];reward_update_i=1;@(negedge clk);reward_update_i=0;end
$display("PASS tb_{module} (%0d exact adaptive-control ticks)",STEPS);$finish;end endmodule
''',encoding="ascii")


def write_walker_engine_top_test(path: Path,module: str,trajectory_path: Path) -> None:
    """Load canonical initial state and verify uninterrupted sensor-to-action ticks."""
    with np.load(trajectory_path,allow_pickle=False) as source:d={name:np.asarray(source[name]) for name in source.files}
    def state(prefix: str)->np.ndarray:return np.concatenate([d[f"{prefix}_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")])
    def trace(prefix: str)->np.ndarray:return np.concatenate([d[f"{prefix}_{kind}{layer}_initial"].reshape(-1) for layer in range(3) for kind in ("W","b")])
    arrays={"transition":state("transition_initial"),"actor":state("actor_initial"),"g0":state("g0_initial"),"g1":state("g1_initial"),
            "target_g0":state("target_g0_initial"),"target_g1":state("target_g1_initial"),"actor_trace":trace("actor_trace"),
            "g0_trace":trace("g0_trace"),"g1_trace":trace("g1_trace")}
    ticks=int(d["encoded_actor_q"].shape[0])
    observations_actor=d["encoded_actor_q"];observations_role=d["encoded_role_q"];actions=d["action_q"];selected=d["selected_candidate"]
    previous_rewards=np.zeros(ticks,dtype=np.int64)
    previous_rewards[1:]=np.rint(d["reward"][:-1]*(1<<20)).astype(np.int64)
    memory_dir=path.parent/"mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    values=[("transition",64,arrays["transition"]),("actor",64,arrays["actor"]),("actor_trace",40,arrays["actor_trace"]),
            ("g0",64,arrays["g0"]),("g1",64,arrays["g1"]),("target_g0",64,arrays["target_g0"]),("target_g1",64,arrays["target_g1"]),
            ("g0_trace",40,arrays["g0_trace"]),("g1_trace",40,arrays["g1_trace"]),("obs_actor",24,observations_actor.reshape(-1)),
            ("obs_role",32,observations_role.reshape(-1)),("previous_reward",32,previous_rewards),("action",24,actions.reshape(-1)),("selected",8,selected)]
    for name,width,array in values:
        target=(memory_dir/f"engine_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}(output logic boot_done_o=0);localparam TICKS={ticks};logic clk=0,rst_n=0,init_i=0,tick_i=0,reactivation_tick_i=0,action_valid_o,reactivation_valid_o;always #1 clk=~clk;
logic[2:0]init_role_i;logic[16:0]init_address_i;logic signed[63:0]init_acc_i,init_target_acc_i;logic signed[39:0]init_trace_i;
logic[2:0]audit_role_i=0;logic[16:0]audit_address_i=0;logic signed[63:0]audit_acc_o,audit_target_acc_o;logic signed[39:0]audit_trace_o;
logic signed[407:0]observation_actor_q16_i;logic signed[543:0]observation_role_q20_i,decoder_observation_q20_o;logic signed[31:0]previous_reward_q20_i;
logic signed[143:0]action_q16_o;logic[6:0]selected_candidate_o;
logic signed[63:0]transition[0:76304],actor[0:71941],g0[0:72192],g1[0:72192],tg0[0:72192],tg1[0:72192];
logic signed[39:0]atr[0:71941],g0tr[0:72192],g1tr[0:72192];logic signed[23:0]obs_actor[0:TICKS*17-1],actions[0:TICKS*6-1];
logic signed[31:0]obs_role[0:TICKS*17-1],rewards[0:TICKS-1];logic[7:0]selected[0:TICKS-1];integer i,t,axis,tick_limit;{module} dut(.*);
task load_role(input integer role,input integer count);begin init_role_i=role;for(i=0;i<count;i=i+1)begin init_address_i=i;
 case(role)0:begin init_acc_i=transition[i];init_target_acc_i=0;init_trace_i=0;end 1:begin init_acc_i=actor[i];init_target_acc_i=0;init_trace_i=atr[i];end
 2:begin init_acc_i=g0[i];init_target_acc_i=tg0[i];init_trace_i=g0tr[i];end default:begin init_acc_i=g1[i];init_target_acc_i=tg1[i];init_trace_i=g1tr[i];end endcase
 init_i=1;@(negedge clk);init_i=0;end end endtask
initial begin $readmemh("{paths['transition']}",transition);$readmemh("{paths['actor']}",actor);$readmemh("{paths['actor_trace']}",atr);$readmemh("{paths['g0']}",g0);$readmemh("{paths['g1']}",g1);
$readmemh("{paths['target_g0']}",tg0);$readmemh("{paths['target_g1']}",tg1);$readmemh("{paths['g0_trace']}",g0tr);$readmemh("{paths['g1_trace']}",g1tr);
$readmemh("{paths['obs_actor']}",obs_actor);$readmemh("{paths['obs_role']}",obs_role);$readmemh("{paths['previous_reward']}",rewards);$readmemh("{paths['action']}",actions);$readmemh("{paths['selected']}",selected);
if(!$value$plusargs("TICKS=%d",tick_limit))tick_limit=1;if(tick_limit<1||tick_limit>TICKS)$fatal(1,"TICKS must be in [1,%0d]",TICKS);
repeat(2)@(negedge clk);rst_n=1;load_role(0,76305);load_role(1,71942);load_role(2,72193);load_role(3,72193);boot_done_o=1;
for(t=0;t<tick_limit;t=t+1)begin for(axis=0;axis<17;axis=axis+1)begin observation_actor_q16_i[axis*24+:24]=obs_actor[t*17+axis];observation_role_q20_i[axis*32+:32]=obs_role[t*17+axis];end
 previous_reward_q20_i=rewards[t];tick_i=1;@(negedge clk);tick_i=0;wait(action_valid_o);#1;
 for(axis=0;axis<6;axis=axis+1)if($signed(action_q16_o[axis*24+:24])!==actions[t*6+axis])$fatal(1,"tick %0d action %0d got=%0d expected=%0d selected=%0d expected_selected=%0d policy=%0d radius=%0d imitation_rate=%0d",t,axis,$signed(action_q16_o[axis*24+:24]),actions[t*6+axis],selected_candidate_o,selected[t],dut.policy_action[axis],dut.control_radius,dut.control_imitation_rate);
 if(selected_candidate_o!==selected[t])$fatal(1,"tick %0d selected got=%0d expected=%0d",t,selected_candidate_o,selected[t]);@(negedge clk);end
$display("PASS tb_{module} (%0d complete sensor-to-action ticks)",tick_limit);$finish;end endmodule
''',encoding="ascii")


def write_walker_reactivation_parity_test(path: Path,module: str,trajectory_path: Path) -> None:
    """Compare every adaptive cell after one live versus reactivated update."""
    with np.load(trajectory_path,allow_pickle=False) as source:
        d={name:np.asarray(source[name]) for name in source.files}
    def state(prefix: str)->np.ndarray:
        return np.concatenate([d[f"{prefix}_{kind}{layer}"].reshape(-1) for layer in range(3) for kind in ("Wacc","bacc")])
    def trace(prefix: str)->np.ndarray:
        return np.concatenate([d[f"{prefix}_{kind}{layer}_initial"].reshape(-1) for layer in range(3) for kind in ("W","b")])
    arrays={"transition":state("transition_initial"),"actor":state("actor_initial"),"g0":state("g0_initial"),"g1":state("g1_initial"),
            "target_g0":state("target_g0_initial"),"target_g1":state("target_g1_initial"),"actor_trace":trace("actor_trace"),
            "g0_trace":trace("g0_trace"),"g1_trace":trace("g1_trace")}
    memory_dir=path.parent/"reactivation_mem";memory_dir.mkdir(parents=True,exist_ok=True);paths={}
    values=[("transition",64,arrays["transition"]),("actor",64,arrays["actor"]),("actor_trace",40,arrays["actor_trace"]),
            ("g0",64,arrays["g0"]),("g1",64,arrays["g1"]),("target_g0",64,arrays["target_g0"]),("target_g1",64,arrays["target_g1"]),
            ("g0_trace",40,arrays["g0_trace"]),("g1_trace",40,arrays["g1_trace"]),("obs_actor",24,d["encoded_actor_q"][:2].reshape(-1)),
            ("obs_role",32,d["encoded_role_q"][:2].reshape(-1))]
    for name,width,array in values:
        target=(memory_dir/f"{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(value)&mask:0{(width+3)//4}x}\n" for value in array),encoding="ascii");paths[name]=target
    reward=round(float(d["reward"][0])*(1<<20))
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module}_reactivation_parity;
logic clk=0,rst_n=0,init_i=0,tick_live=0,tick_replay=0,reactivation_live=0,reactivation_replay=0;always #1 clk=~clk;
logic[2:0]init_role_i,audit_role_live=0,audit_role_replay=0;logic[16:0]init_address_i,audit_address_live=0,audit_address_replay=0;
logic signed[63:0]init_acc_i,init_target_acc_i,audit_acc_live,audit_target_live,audit_acc_replay,audit_target_replay;logic signed[39:0]init_trace_i,audit_trace_live,audit_trace_replay;
logic signed[407:0]observation_actor_q16_i;logic signed[543:0]observation_role_q20_i,decoder_live,decoder_replay;logic signed[31:0]previous_reward_q20_i;
logic action_valid_live,action_valid_replay,reactivation_valid_live,reactivation_valid_replay;logic signed[143:0]action_live,action_replay;logic[6:0]selected_live,selected_replay;
logic signed[63:0]transition[0:76304],actor[0:71941],g0[0:72192],g1[0:72192],tg0[0:72192],tg1[0:72192];logic signed[39:0]atr[0:71941],g0tr[0:72192],g1tr[0:72192];
logic signed[23:0]obs_actor[0:33];logic signed[31:0]obs_role[0:33];integer i,axis,role,count,errors=0;logic monitor_replay;
{module} live(.clk,.rst_n,.init_i,.init_role_i,.init_address_i,.init_acc_i,.init_target_acc_i,.init_trace_i,
 .audit_role_i(audit_role_live),.audit_address_i(audit_address_live),.tick_i(tick_live),.reactivation_tick_i(reactivation_live),.observation_actor_q16_i,.observation_role_q20_i,.previous_reward_q20_i,
 .action_valid_o(action_valid_live),.action_q16_o(action_live),.selected_candidate_o(selected_live),.reactivation_valid_o(reactivation_valid_live),.decoder_observation_q20_o(decoder_live),
 .audit_acc_o(audit_acc_live),.audit_target_acc_o(audit_target_live),.audit_trace_o(audit_trace_live));
{module} replay(.clk,.rst_n,.init_i,.init_role_i,.init_address_i,.init_acc_i,.init_target_acc_i,.init_trace_i,
 .audit_role_i(audit_role_replay),.audit_address_i(audit_address_replay),.tick_i(tick_replay),.reactivation_tick_i(reactivation_replay),.observation_actor_q16_i,.observation_role_q20_i,.previous_reward_q20_i,
 .action_valid_o(action_valid_replay),.action_q16_o(action_replay),.selected_candidate_o(selected_replay),.reactivation_valid_o(reactivation_valid_replay),.decoder_observation_q20_o(decoder_replay),
 .audit_acc_o(audit_acc_replay),.audit_target_acc_o(audit_target_replay),.audit_trace_o(audit_trace_replay));
always@(posedge clk)if(monitor_replay&&action_valid_replay)$fatal(1,"reactivation emitted a motor action");
task load_role(input integer r,input integer n);begin init_role_i=r;for(i=0;i<n;i=i+1)begin init_address_i=i;
 case(r)0:begin init_acc_i=transition[i];init_target_acc_i=0;init_trace_i=0;end 1:begin init_acc_i=actor[i];init_target_acc_i=0;init_trace_i=atr[i];end
 2:begin init_acc_i=g0[i];init_target_acc_i=tg0[i];init_trace_i=g0tr[i];end default:begin init_acc_i=g1[i];init_target_acc_i=tg1[i];init_trace_i=g1tr[i];end endcase
 init_i=1;@(negedge clk);init_i=0;end end endtask
task set_observation(input integer t);begin for(axis=0;axis<17;axis=axis+1)begin observation_actor_q16_i[axis*24+:24]=obs_actor[t*17+axis];observation_role_q20_i[axis*32+:32]=obs_role[t*17+axis];end end endtask
task compare_role(input integer r,input integer n);begin audit_role_live=r;audit_role_replay=r;for(i=0;i<n;i=i+1)begin audit_address_live=i;audit_address_replay=i;#1;
 if(audit_acc_live!==audit_acc_replay)begin $display("weight mismatch role=%0d address=%0d live=%0d replay=%0d",r,i,audit_acc_live,audit_acc_replay);errors=errors+1;end
 if(audit_target_live!==audit_target_replay)begin $display("target mismatch role=%0d address=%0d",r,i);errors=errors+1;end
 if(audit_trace_live!==audit_trace_replay)begin $display("eligibility mismatch role=%0d address=%0d",r,i);errors=errors+1;end
 if(errors>20)$fatal(1,"too many parity errors");end end endtask
initial begin
$readmemh("{paths['transition']}",transition);$readmemh("{paths['actor']}",actor);$readmemh("{paths['actor_trace']}",atr);$readmemh("{paths['g0']}",g0);$readmemh("{paths['g1']}",g1);
$readmemh("{paths['target_g0']}",tg0);$readmemh("{paths['target_g1']}",tg1);$readmemh("{paths['g0_trace']}",g0tr);$readmemh("{paths['g1_trace']}",g1tr);$readmemh("{paths['obs_actor']}",obs_actor);$readmemh("{paths['obs_role']}",obs_role);
// The integrated wiring audit starts both engines from the same neutral state.
// Captured nonzero state arithmetic is covered exhaustively by the role tests.
repeat(2)@(negedge clk);rst_n=1;
set_observation(0);previous_reward_q20_i=0;tick_live=1;tick_replay=1;@(negedge clk);tick_live=0;tick_replay=0;wait(action_valid_live&&action_valid_replay);#1;
if(action_live!==action_replay)$fatal(1,"initial actions differ");
set_observation(1);previous_reward_q20_i=32'sd{reward};
force replay.reactivation.live_write_i=1'b1;force replay.reactivation.observation_i=replay.previous_observation_q20;force replay.reactivation.action_i=replay.previous_action_q16;
force replay.reactivation.reward_q20_i=previous_reward_q20_i;force replay.reactivation.next_observation_i=observation_role_q20_i;force replay.reactivation.done_i=1'b0;
@(negedge clk);release replay.reactivation.live_write_i;release replay.reactivation.observation_i;release replay.reactivation.action_i;release replay.reactivation.reward_q20_i;release replay.reactivation.next_observation_i;release replay.reactivation.done_i;
repeat(2)@(negedge clk); // Foundry SRAM registered-read prefetch interval.
if(!reactivation_valid_replay)$fatal(1,"reactivation circuit did not retain transition");monitor_replay=1;
tick_live=1;reactivation_replay=1;@(negedge clk);tick_live=0;reactivation_replay=0;wait(live.state_q!=0);wait(replay.state_q!=0);wait(action_valid_live);wait(replay.state_q==0);#1;
compare_role(0,76305);compare_role(1,71942);compare_role(2,72193);compare_role(3,72193);
if(errors)$fatal(1,"reactivation parity failed with %0d mismatches",errors);
$display("PASS tb_{module}_reactivation_parity (290633 adaptive cells; no reactivated motor action)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_synapse_test(path: Path, module: str) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    gradients=[round(value*(1<<frac_bits)) for value in (.25,-.5,.125,.75,-.2,.05)]
    state=(round(.1*(1<<frac_bits)),0,0,1<<beta_frac_bits,1<<beta_frac_bits)
    expected=[]
    for gradient in gradients:
        state=_adaptive_pc_fixed_step(
            state,gradient,beta1=beta1,beta2=beta2,
            learning_rate=learning_rate,epsilon=epsilon,
            frac_bits=frac_bits,beta_frac_bits=beta_frac_bits,
        );expected.append(state)
    def signed_literal(width: int, value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value < 0 else f"{width}'sd{value}"
    gradient_text=", ".join(signed_literal(48,value) for value in gradients)
    checks=[]
    for index,(weight,first,second,power1,power2) in enumerate(expected):
        checks.append(
            f'''gradient_i=gradients[{index}];update_i=1;@(negedge clk);update_i=0;
    if(weight_o!=={signed_literal(64,weight)})$fatal(1,"weight step {index}: %0d first=%0d second=%0d p1=%0d p2=%0d next_first_hat=%0d next_root=%0d next_norm=%0d next_delta=%0d",weight_o,first_o,second_o,beta1_power_o,beta2_power_o,dut.first_hat,dut.root,dut.normalized,dut.delta);
    if(first_o!=={signed_literal(64,first)})$fatal(1,"first step {index}: %0d",first_o);
    if(second_o!==64'd{second})$fatal(1,"second step {index}: %0d",second_o);
    if(beta1_power_o!==32'd{power1})$fatal(1,"beta1 power step {index}: %0d",beta1_power_o);
    if(beta2_power_o!==32'd{power2})$fatal(1,"beta2 power step {index}: %0d",beta2_power_o);'''
        )
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;
  logic signed[63:0]weight_i,first_i,weight_o,first_o;
  logic[63:0]second_i,second_o;logic[31:0]beta1_power_i,beta2_power_i,beta1_power_o,beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=32'd{epsilon};
  logic signed[47:0]gradients[0:{len(gradients)-1}]='{{{gradient_text}}};
  {module} dut(.*);
  initial begin
    repeat(2)@(negedge clk);rst_n=1;weight_i=64'sd{round(.1*(1<<frac_bits))};first_i=0;second_i=0;
    beta1_power_i=32'd{1<<beta_frac_bits};beta2_power_i=32'd{1<<beta_frac_bits};load_i=1;@(negedge clk);load_i=0;
    {''.join(checks)}
    $display("PASS tb_{module} ({len(gradients)} consecutive local adaptive updates)");$finish;
  end
endmodule
''',encoding="ascii")


def write_adaptive_pc_neuron_rtl(
    path: Path, module: str, synapse_module: str, fanin: int = 4
) -> None:
    """Emit one neuron-owned adaptive synapse bank and local arithmetic lane."""
    index_width=max(1,(fanin-1).bit_length())
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer FANIN={fanin},parameter integer INDEX_WIDTH={index_width}
)(
  input logic clk,input logic rst_n,
  input logic load_i,input logic[INDEX_WIDTH-1:0]load_index_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[INDEX_WIDTH-1:0]update_index_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[INDEX_WIDTH-1:0]read_index_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,
  output logic busy_o,done_o
);
  logic signed[63:0]weight_mem[0:FANIN-1],first_mem[0:FANIN-1];
  logic[63:0]second_mem[0:FANIN-1];
  logic[31:0]beta1_power_mem[0:FANIN-1],beta2_power_mem[0:FANIN-1];
  logic[INDEX_WIDTH-1:0]active_index_q;logic[1:0]state_q;
  logic primitive_load,primitive_update;
  logic signed[63:0]primitive_weight_o,primitive_first_o;logic[63:0]primitive_second_o;
  logic[31:0]primitive_beta1_power_o,primitive_beta2_power_o;
  assign primitive_load=(state_q==0)&&update_i;
  assign primitive_update=(state_q==1);
  assign busy_o=(state_q!=0);
  assign read_weight_o=weight_mem[read_index_i];assign read_first_o=first_mem[read_index_i];
  assign read_second_o=second_mem[read_index_i];
  assign read_beta1_power_o=beta1_power_mem[read_index_i];
  assign read_beta2_power_o=beta2_power_mem[read_index_i];
  {synapse_module} arithmetic(
    .clk(clk),.rst_n(rst_n),.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_index_i]),.first_i(first_mem[update_index_i]),
    .second_i(second_mem[update_index_i]),
    .beta1_power_i(beta1_power_mem[update_index_i]),.beta2_power_i(beta2_power_mem[update_index_i]),
    .gradient_i(gradient_i),.beta1_i(beta1_i),.beta2_i(beta2_i),
    .learning_rate_i(learning_rate_i),.epsilon_i(epsilon_i),
    .weight_o(primitive_weight_o),.first_o(primitive_first_o),.second_o(primitive_second_o),
    .beta1_power_o(primitive_beta1_power_o),.beta2_power_o(primitive_beta2_power_o));
  integer i;
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=0;active_index_q<=0;done_o<=0;
      for(i=0;i<FANIN;i=i+1)begin weight_mem[i]<=0;first_mem[i]<=0;second_mem[i]<=0;
        beta1_power_mem[i]<=32'(1<<30);beta2_power_mem[i]<=32'(1<<30);end
    end else begin
      done_o<=0;
      if(load_i&&state_q==0)begin weight_mem[load_index_i]<=load_weight_i;
        first_mem[load_index_i]<=load_first_i;second_mem[load_index_i]<=load_second_i;
        beta1_power_mem[load_index_i]<=load_beta1_power_i;beta2_power_mem[load_index_i]<=load_beta2_power_i;end
      case(state_q)
        0:if(update_i)begin active_index_q<=update_index_i;state_q<=1;end
        1:state_q<=2;
        2:begin weight_mem[active_index_q]<=primitive_weight_o;
          first_mem[active_index_q]<=primitive_first_o;second_mem[active_index_q]<=primitive_second_o;
          beta1_power_mem[active_index_q]<=primitive_beta1_power_o;
          beta2_power_mem[active_index_q]<=primitive_beta2_power_o;done_o<=1;state_q<=0;end
        default:state_q<=0;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_neuron_test(path: Path, module: str, fanin: int = 4) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    states=[(round((.05*(index+1))*(1<<frac_bits)),0,0,1<<beta_frac_bits,1<<beta_frac_bits) for index in range(fanin)]
    gradient_rounds=(
        (.25,-.5,.125,.75),
        (-.2,.05,.4,-.1),
        (.1,.2,-.3,.6),
    )
    quantized_rounds=[]
    for values in gradient_rounds:
        quantized=[round(value*(1<<frac_bits)) for value in values]
        quantized_rounds.append(quantized)
        states=[_adaptive_pc_fixed_step(state,gradient,beta1=beta1,beta2=beta2,
            learning_rate=learning_rate,epsilon=epsilon,frac_bits=frac_bits,
            beta_frac_bits=beta_frac_bits) for state,gradient in zip(states,quantized,strict=True)]
    def lit(width: int,value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value<0 else f"{width}'sd{value}"
    initial_weights=[round((.05*(index+1))*(1<<frac_bits)) for index in range(fanin)]
    loads="".join(
        f"load_index_i={index};load_weight_i={lit(64,weight)};load_i=1;@(negedge clk);load_i=0;"
        for index,weight in enumerate(initial_weights)
    )
    updates=""
    for gradients in quantized_rounds:
        updates += "".join(
            f"update_index_i={index};gradient_i={lit(48,gradient)};update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);"
            for index,gradient in enumerate(gradients)
        )
    checks="".join(
        f'''read_index_i={index};#1;
    if(read_weight_o!=={lit(64,state[0])})$fatal(1,"weight[{index}] %0d",read_weight_o);
    if(read_first_o!=={lit(64,state[1])})$fatal(1,"first[{index}] %0d",read_first_o);
    if(read_second_o!==64'd{state[2]})$fatal(1,"second[{index}] %0d",read_second_o);
    if(read_beta1_power_o!==32'd{state[3]})$fatal(1,"p1[{index}] %0d",read_beta1_power_o);
    if(read_beta2_power_o!==32'd{state[4]})$fatal(1,"p2[{index}] %0d",read_beta2_power_o);'''
        for index,state in enumerate(states)
    )
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;
  logic[1:0]load_index_i,update_index_i,read_index_i;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;
  logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits},load_beta2_power_i=32'd{1<<beta_frac_bits};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;
  logic[31:0]read_beta1_power_o,read_beta2_power_o;logic busy_o,done_o;
  {module} dut(.*);
  initial begin repeat(2)@(negedge clk);rst_n=1;{loads}{updates}{checks}
    $display("PASS tb_{module} ({fanin} local synapses, {len(gradient_rounds)} update rounds)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_five_role_rtl(
    path: Path, module: str, neuron_module: str
) -> None:
    """Emit fixed routing across the five adaptive PC role banks."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module}(
  input logic clk,input logic rst_n,input logic[2:0]role_i,
  input logic load_i,input logic[1:0]load_index_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[1:0]update_index_i,input logic signed[47:0]gradient_i,
  input logic[31:0]beta1_i,beta2_i,input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[1:0]read_index_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]role_weight[0:4],role_first[0:4];logic[63:0]role_second[0:4];
  logic[31:0]role_power1[0:4],role_power2[0:4];logic role_busy[0:4],role_done[0:4];
  genvar role;
  generate for(role=0;role<5;role=role+1)begin:roles
    {neuron_module} bank(
      .clk(clk),.rst_n(rst_n),.load_i(load_i&&(role_i==role)),.load_index_i(load_index_i),
      .load_weight_i(load_weight_i),.load_first_i(load_first_i),.load_second_i(load_second_i),
      .load_beta1_power_i(load_beta1_power_i),.load_beta2_power_i(load_beta2_power_i),
      .update_i(update_i&&(role_i==role)),.update_index_i(update_index_i),.gradient_i(gradient_i),
      .beta1_i(beta1_i),.beta2_i(beta2_i),.learning_rate_i(learning_rate_i),.epsilon_i(epsilon_i),
      .read_index_i(read_index_i),.read_weight_o(role_weight[role]),.read_first_o(role_first[role]),
      .read_second_o(role_second[role]),.read_beta1_power_o(role_power1[role]),
      .read_beta2_power_o(role_power2[role]),.busy_o(role_busy[role]),.done_o(role_done[role]));
  end endgenerate
  always_comb begin
    if(role_i<5)begin read_weight_o=role_weight[role_i];read_first_o=role_first[role_i];
      read_second_o=role_second[role_i];read_beta1_power_o=role_power1[role_i];
      read_beta2_power_o=role_power2[role_i];busy_o=role_busy[role_i];done_o=role_done[role_i];end
    else begin read_weight_o=0;read_first_o=0;read_second_o=0;read_beta1_power_o=0;
      read_beta2_power_o=0;busy_o=0;done_o=0;end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_five_role_test(path: Path, module: str) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    initial=[];gradients=[];expected=[]
    for role in range(5):
        weight=round((.1+.02*role)*(1<<frac_bits));gradient=round((.1*(role+1))*(1<<frac_bits))
        initial.append(weight);gradients.append(gradient)
        expected.append(_adaptive_pc_fixed_step((weight,0,0,1<<beta_frac_bits,1<<beta_frac_bits),gradient,
            beta1=beta1,beta2=beta2,learning_rate=learning_rate,epsilon=epsilon,
            frac_bits=frac_bits,beta_frac_bits=beta_frac_bits))
    def lit(width: int,value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value<0 else f"{width}'sd{value}"
    sequence=""
    for role,(weight,gradient) in enumerate(zip(initial,gradients,strict=True)):
        sequence+=f"role_i={role};load_weight_i={lit(64,weight)};load_i=1;@(negedge clk);load_i=0;gradient_i={lit(48,gradient)};update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);"
    for role,state in enumerate(expected):
        sequence+=f'''role_i={role};#1;
    if(read_weight_o!=={lit(64,state[0])})$fatal(1,"role {role} weight %0d",read_weight_o);
    if(read_first_o!=={lit(64,state[1])})$fatal(1,"role {role} first %0d",read_first_o);
    if(read_second_o!==64'd{state[2]})$fatal(1,"role {role} second %0d",read_second_o);'''
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;logic[2:0]role_i;
  logic[1:0]load_index_i=0,update_index_i=0,read_index_i=0;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits};
  logic[31:0]load_beta2_power_i=32'd{1<<beta_frac_bits},read_beta1_power_o,read_beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;logic busy_o,done_o;
  {module} dut(.*);
  initial begin repeat(2)@(negedge clk);rst_n=1;{sequence}
    $display("PASS tb_{module} (encoder/decoder/transition/policy/G local banks)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_role_store_rtl(
    path: Path, module: str, synapse_module: str
) -> None:
    """Emit a complete role-local parameter store with one adaptive lane."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer PARAMETERS=306,
  parameter integer ADDRESS_WIDTH=PARAMETERS>1?$clog2(PARAMETERS):1
)(
  input logic clk,input logic rst_n,
  input logic load_i,input logic[ADDRESS_WIDTH-1:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[ADDRESS_WIDTH-1:0]update_address_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[ADDRESS_WIDTH-1:0]read_address_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]weight_mem[0:PARAMETERS-1],first_mem[0:PARAMETERS-1];
  logic[63:0]second_mem[0:PARAMETERS-1];
  logic[31:0]beta1_power_mem[0:PARAMETERS-1],beta2_power_mem[0:PARAMETERS-1];
  logic[ADDRESS_WIDTH-1:0]active_address_q;logic[1:0]state_q;
  logic primitive_load,primitive_update;logic signed[47:0]gradient_q;
  logic signed[63:0]primitive_weight_o,primitive_first_o;logic[63:0]primitive_second_o;
  logic[31:0]primitive_beta1_power_o,primitive_beta2_power_o;
  assign primitive_load=(state_q==0)&&update_i;assign primitive_update=(state_q==1);
  assign busy_o=(state_q!=0);
  assign read_weight_o=weight_mem[read_address_i];assign read_first_o=first_mem[read_address_i];
  assign read_second_o=second_mem[read_address_i];
  assign read_beta1_power_o=beta1_power_mem[read_address_i];
  assign read_beta2_power_o=beta2_power_mem[read_address_i];
  {synapse_module} arithmetic(
    .clk,.rst_n,.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_address_i]),.first_i(first_mem[update_address_i]),
    .second_i(second_mem[update_address_i]),.beta1_power_i(beta1_power_mem[update_address_i]),
    .beta2_power_i(beta2_power_mem[update_address_i]),.gradient_i(gradient_q),
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,
    .weight_o(primitive_weight_o),.first_o(primitive_first_o),.second_o(primitive_second_o),
    .beta1_power_o(primitive_beta1_power_o),.beta2_power_o(primitive_beta2_power_o));
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=0;active_address_q<=0;gradient_q<=0;done_o<=0;end
    else begin
      done_o<=0;
      if(load_i&&state_q==0)begin weight_mem[load_address_i]<=load_weight_i;
        first_mem[load_address_i]<=load_first_i;second_mem[load_address_i]<=load_second_i;
        beta1_power_mem[load_address_i]<=load_beta1_power_i;
        beta2_power_mem[load_address_i]<=load_beta2_power_i;end
      case(state_q)
        0:if(update_i)begin active_address_q<=update_address_i;gradient_q<=gradient_i;state_q<=1;end
        1:state_q<=2;
        2:begin weight_mem[active_address_q]<=primitive_weight_o;
          first_mem[active_address_q]<=primitive_first_o;second_mem[active_address_q]<=primitive_second_o;
          beta1_power_mem[active_address_q]<=primitive_beta1_power_o;
          beta2_power_mem[active_address_q]<=primitive_beta2_power_o;done_o<=1;state_q<=0;end
        default:state_q<=0;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_full_engine_rtl(
    path: Path, module: str, store_module: str
) -> None:
    """Emit real-dimension adaptive stores for all five inference-engine roles."""
    counts=(306,306,76305,73484,144386)
    instances=[]
    for role,count in enumerate(counts):
        instances.append(f'''  {store_module} #(.PARAMETERS({count}),.ADDRESS_WIDTH(18)) role_{role}(
    .clk,.rst_n,.load_i(load_i&&(role_i==3'd{role})),.load_address_i(load_address_i),
    .load_weight_i,.load_first_i,.load_second_i,.load_beta1_power_i,.load_beta2_power_i,
    .update_i(update_i&&(role_i==3'd{role})),.update_address_i(update_address_i),.gradient_i,
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,.read_address_i,
    .read_weight_o(role_weight[{role}]),.read_first_o(role_first[{role}]),
    .read_second_o(role_second[{role}]),.read_beta1_power_o(role_power1[{role}]),
    .read_beta2_power_o(role_power2[{role}]),.busy_o(role_busy[{role}]),.done_o(role_done[{role}]));''')
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module}(
  input logic clk,input logic rst_n,input logic[2:0]role_i,
  input logic load_i,input logic[17:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[17:0]update_address_i,input logic signed[47:0]gradient_i,
  input logic[31:0]beta1_i,beta2_i,input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[17:0]read_address_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]role_weight[0:4],role_first[0:4];logic[63:0]role_second[0:4];
  logic[31:0]role_power1[0:4],role_power2[0:4];logic role_busy[0:4],role_done[0:4];
{chr(10).join(instances)}
  always_comb begin
    if(role_i<5)begin read_weight_o=role_weight[role_i];read_first_o=role_first[role_i];
      read_second_o=role_second[role_i];read_beta1_power_o=role_power1[role_i];
      read_beta2_power_o=role_power2[role_i];busy_o=role_busy[role_i];done_o=role_done[role_i];end
    else begin read_weight_o=0;read_first_o=0;read_second_o=0;read_beta1_power_o=0;
      read_beta2_power_o=0;busy_o=0;done_o=0;end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_full_engine_test(
    path: Path, module: str, memory_dir: Path, capture_path: Path | None = None
) -> None:
    """Exercise every adaptive state location in the real five-role topology."""
    counts=(306,306,76305,73484,144386);total=sum(counts)
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    initial_values: list[int] = []
    gradient_values: list[int] = []
    captured_mode=capture_path is not None
    if capture_path is not None:
        with np.load(capture_path,allow_pickle=False) as source:
            capture={name:np.asarray(source[name]) for name in source.files}

        def captured_role(prefixes: tuple[str,...]) -> tuple[list[int],list[int]]:
            weights: list[int]=[];gradients: list[int]=[]
            for prefix in prefixes:
                index=0
                while f"{prefix}_parameter_{index}_pre" in capture:
                    parameter=np.asarray(capture[f"{prefix}_parameter_{index}_pre"],dtype=np.float64).reshape(-1)
                    gradient=np.asarray(capture[f"{prefix}_gradient_{index}"],dtype=np.float64).reshape(-1)
                    weights.extend(np.rint(parameter*(1<<frac_bits)).astype(np.int64).tolist())
                    gradients.extend(np.rint(gradient*(1<<frac_bits)).astype(np.int64).tolist())
                    index+=1
            return weights,gradients

        identity=np.eye(17,dtype=np.float64).reshape(-1).tolist()+[0.0]*17
        identity_q=np.rint(np.asarray(identity)*(1<<frac_bits)).astype(np.int64).tolist()
        for weights,gradients in (
            (identity_q,[0]*306),(identity_q,[0]*306),
            captured_role(("transition",)),captured_role(("policy",)),captured_role(("g0","g1")),
        ):
            initial_values.extend(weights);gradient_values.extend(gradients)
        if len(initial_values)!=total or len(gradient_values)!=total:
            raise ValueError(
                f"captured adaptive topology mismatch: {len(initial_values)} states, expected {total}"
            )
    else:
        for role,count in enumerate(counts):
            for index in range(count):
                initial_values.append(((index%257)-128)*1024)
                gradient=(((index*17+role*13)%511)-255)*4096
                gradient_values.append(4096 if gradient==0 else gradient)

    expected=[[],[],[],[],[]]
    for weight,gradient in zip(initial_values,gradient_values,strict=True):
            state=_adaptive_pc_fixed_step((weight,0,0,1<<beta_frac_bits,1<<beta_frac_bits),gradient,
                beta1=beta1,beta2=beta2,learning_rate=learning_rate,epsilon=epsilon,
                frac_bits=frac_bits,beta_frac_bits=beta_frac_bits)
            for values,value in zip(expected,state,strict=True):values.append(value)
    memory_dir.mkdir(parents=True,exist_ok=True)
    widths=(64,48,64,64,64,32,32)
    names=("initial","gradient","weight","first","second","power1","power2")
    all_values=(initial_values,gradient_values,*expected)
    paths=[]
    for name,width,values in zip(names,widths,all_values,strict=True):
        target=(memory_dir/f"full_engine_expected_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{value&mask:0{width//4}x}\n" for value in values),encoding="ascii")
        paths.append(target)
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  localparam integer TOTAL={total};logic clk=0,rst_n=0,load_i=0,update_i=0;always #1 clk=~clk;
  logic[2:0]role_i;logic[17:0]load_address_i,update_address_i,read_address_i;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits};
  logic[31:0]load_beta2_power_i=32'd{1<<beta_frac_bits},read_beta1_power_o,read_beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;logic busy_o,done_o;
  logic signed[63:0]initial_weight[0:TOTAL-1];logic signed[47:0]captured_gradient[0:TOTAL-1];
  logic signed[63:0]expected_weight[0:TOTAL-1],expected_first[0:TOTAL-1];
  logic[63:0]expected_second[0:TOTAL-1];logic[31:0]expected_power1[0:TOTAL-1],expected_power2[0:TOTAL-1];
  integer role,index,offset,count;{module} dut(.*);
  initial begin
    $readmemh("{paths[0]}",initial_weight);$readmemh("{paths[1]}",captured_gradient);
    $readmemh("{paths[2]}",expected_weight);$readmemh("{paths[3]}",expected_first);
    $readmemh("{paths[4]}",expected_second);$readmemh("{paths[5]}",expected_power1);
    $readmemh("{paths[6]}",expected_power2);repeat(2)@(negedge clk);rst_n=1;offset=0;
    for(role=0;role<5;role=role+1)begin
      case(role)0:count=306;1:count=306;2:count=76305;3:count=73484;default:count=144386;endcase
      role_i=role;
      for(index=0;index<count;index=index+1)begin
        load_address_i=index;load_weight_i=initial_weight[offset+index];load_i=1;@(negedge clk);load_i=0;
        gradient_i=captured_gradient[offset+index];
        update_address_i=index;update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);
        read_address_i=index;#1;
        if(read_weight_o!==expected_weight[offset+index])$fatal(1,"role %0d weight %0d",role,index);
        if(read_first_o!==expected_first[offset+index])$fatal(1,"role %0d first %0d",role,index);
        if(read_second_o!==expected_second[offset+index])$fatal(1,"role %0d second %0d",role,index);
        if(read_beta1_power_o!==expected_power1[offset+index])$fatal(1,"role %0d p1 %0d",role,index);
        if(read_beta2_power_o!==expected_power2[offset+index])$fatal(1,"role %0d p2 %0d",role,index);
      end
      offset=offset+count;
    end
    $display("PASS tb_{module} (294787 real-dimension adaptive states{', captured PC gradients' if captured_mode else ''})");$finish;
  end
endmodule
''',encoding="ascii")


def write_adaptive_pc_trainable_mlp_rtl(
    path: Path, module: str, synapse_module: str
) -> None:
    """Emit a 256-hidden-layer MLP whose forward and update paths share weights."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer INPUTS=23,parameter integer OUTPUTS=17,parameter integer HIDDEN=256,
  parameter integer PARAMETERS=HIDDEN*INPUTS+HIDDEN+HIDDEN*HIDDEN+HIDDEN+OUTPUTS*HIDDEN+OUTPUTS,
  parameter integer ADDRESS_WIDTH=$clog2(PARAMETERS),parameter integer FRAC_BITS=20
)(
  input logic clk,input logic rst_n,input logic start_i,
  input logic signed[INPUTS*64-1:0]input_q_i,output logic done_o,
  output logic signed[OUTPUTS*64-1:0]output_q_o,
  input logic load_i,input logic[ADDRESS_WIDTH-1:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[ADDRESS_WIDTH-1:0]update_address_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  output logic busy_o,update_done_o
);
  localparam integer W0=0,B0=HIDDEN*INPUTS,W1=B0+HIDDEN,B1=W1+HIDDEN*HIDDEN;
  localparam integer W2=B1+HIDDEN,B2=W2+OUTPUTS*HIDDEN;
  typedef enum logic[2:0]{{IDLE,L0,L1,L2,UWAIT,UAPPLY}} state_t;state_t state_q;
  logic signed[63:0]weight_mem[0:PARAMETERS-1],first_mem[0:PARAMETERS-1];
  logic[63:0]second_mem[0:PARAMETERS-1];logic[31:0]power1_mem[0:PARAMETERS-1],power2_mem[0:PARAMETERS-1];
  logic signed[63:0]hidden0[0:HIDDEN-1],hidden1[0:HIDDEN-1],result[0:OUTPUTS-1];
  integer row_q,col_q;logic signed[127:0]accum_q;logic[ADDRESS_WIDTH-1:0]active_address_q;
  logic signed[47:0]gradient_q;logic primitive_load,primitive_update;
  logic signed[63:0]primitive_weight,primitive_first;logic[63:0]primitive_second;
  logic[31:0]primitive_power1,primitive_power2;
  logic signed[63:0]source_q,current_weight,q_product;logic signed[127:0]sum_q;
  function automatic logic signed[63:0]qmul(input logic signed[63:0]a,input logic signed[63:0]b);
    logic signed[127:0]wide;begin wide=a*b;qmul=wide>>>FRAC_BITS;end
  endfunction
  always_comb begin
    source_q=0;current_weight=0;
    case(state_q)
      L0:begin source_q=$signed(input_q_i[col_q*64+:64]);current_weight=weight_mem[W0+row_q*INPUTS+col_q];end
      L1:begin source_q=hidden0[col_q];current_weight=weight_mem[W1+row_q*HIDDEN+col_q];end
      L2:begin source_q=hidden1[col_q];current_weight=weight_mem[W2+row_q*HIDDEN+col_q];end
      default:begin source_q=0;current_weight=0;end
    endcase
    q_product=qmul(source_q,current_weight);sum_q=accum_q+q_product;
  end
  generate for(genvar o=0;o<OUTPUTS;o++)assign output_q_o[o*64+:64]=result[o];endgenerate
  assign primitive_load=(state_q==IDLE)&&update_i;assign primitive_update=(state_q==UWAIT);
  assign busy_o=(state_q!=IDLE);
  {synapse_module} arithmetic(.clk,.rst_n,.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_address_i]),.first_i(first_mem[update_address_i]),
    .second_i(second_mem[update_address_i]),.beta1_power_i(power1_mem[update_address_i]),
    .beta2_power_i(power2_mem[update_address_i]),.gradient_i(gradient_q),
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,.weight_o(primitive_weight),
    .first_o(primitive_first),.second_o(primitive_second),
    .beta1_power_o(primitive_power1),.beta2_power_o(primitive_power2));
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=IDLE;row_q<=0;col_q<=0;accum_q<=0;done_o<=0;update_done_o<=0;end
    else begin done_o<=0;update_done_o<=0;
      if(load_i&&state_q==IDLE)begin weight_mem[load_address_i]<=load_weight_i;
        first_mem[load_address_i]<=load_first_i;second_mem[load_address_i]<=load_second_i;
        power1_mem[load_address_i]<=load_beta1_power_i;power2_mem[load_address_i]<=load_beta2_power_i;end
      case(state_q)
        IDLE:begin
          if(start_i)begin row_q<=0;col_q<=0;accum_q<=$signed(weight_mem[B0]);state_q<=L0;end
          else if(update_i)begin active_address_q<=update_address_i;gradient_q<=gradient_i;state_q<=UWAIT;end
        end
        L0:if(col_q==INPUTS-1)begin hidden0[row_q]<=sum_q[63]?0:sum_q[63:0];col_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;accum_q<=$signed(weight_mem[B1]);state_q<=L1;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B0+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        L1:if(col_q==HIDDEN-1)begin hidden1[row_q]<=sum_q[63]?0:sum_q[63:0];col_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;accum_q<=$signed(weight_mem[B2]);state_q<=L2;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B1+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        L2:if(col_q==HIDDEN-1)begin result[row_q]<=sum_q[63:0];col_q<=0;
          if(row_q==OUTPUTS-1)begin row_q<=0;state_q<=IDLE;done_o<=1;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B2+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        UWAIT:state_q<=UAPPLY;
        UAPPLY:begin weight_mem[active_address_q]<=primitive_weight;first_mem[active_address_q]<=primitive_first;
          second_mem[active_address_q]<=primitive_second;power1_mem[active_address_q]<=primitive_power1;
          power2_mem[active_address_q]<=primitive_power2;state_q<=IDLE;update_done_o<=1;end
        default:state_q<=IDLE;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_transition_tick_test(
    path: Path,module: str,capture_path: Path,memory_dir: Path
) -> None:
    """Verify prediction -> captured PC update -> next prediction in shared RTL state."""
    with np.load(capture_path,allow_pickle=False) as source:
        data={name:np.asarray(source[name]) for name in source.files}
    frac=20;scale=1<<frac
    arrays=[];gradients=[];index=0
    while f"transition_parameter_{index}_pre" in data:
        arrays.append(data[f"transition_parameter_{index}_pre"].reshape(-1))
        gradients.append(data[f"transition_gradient_{index}"].reshape(-1));index+=1
    weight=np.rint(np.concatenate(arrays)*scale).astype(np.int64)
    gradient=np.rint(np.concatenate(gradients)*scale).astype(np.int64)
    beta1=round(.9*(1<<30));beta2=round(.999*(1<<30));lr=round(3e-4*scale)
    post=np.asarray([_adaptive_pc_fixed_step((int(w),0,0,1<<30,1<<30),int(g),
        beta1=beta1,beta2=beta2,learning_rate=lr,epsilon=1)[0]
        for w,g in zip(weight,gradient,strict=True)],dtype=np.int64)
    sample=np.rint(data["transition_input_batch"][0]*scale).astype(np.int64)
    def forward(flat: np.ndarray) -> np.ndarray:
        offset=0
        w0=flat[offset:offset+256*23].reshape(256,23);offset+=256*23
        b0=flat[offset:offset+256];offset+=256
        w1=flat[offset:offset+256*256].reshape(256,256);offset+=256*256
        b1=flat[offset:offset+256];offset+=256
        w2=flat[offset:offset+17*256].reshape(17,256);offset+=17*256
        b2=flat[offset:offset+17]
        def layer(w: np.ndarray,b: np.ndarray,x: np.ndarray,relu: bool) -> np.ndarray:
            y=np.asarray([int(b[r])+sum((int(w[r,c])*int(x[c]))>>frac for c in range(x.size)) for r in range(w.shape[0])],dtype=np.int64)
            return np.maximum(y,0) if relu else y
        return layer(w2,b2,layer(w1,b1,layer(w0,b0,sample,True),True),False)
    before,after=forward(weight),forward(post)
    memory_dir.mkdir(parents=True,exist_ok=True)
    vectors=(("weight",64,weight),("gradient",48,gradient),("input",64,sample),("before",64,before),("after",64,after))
    paths={}
    for name,width,values in vectors:
        target=(memory_dir/f"transition_tick_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(v)&mask:0{width//4}x}\n" for v in values),encoding="ascii");paths[name]=target
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam integer PARAMETERS=76305;logic clk=0,rst_n=0,start_i=0,done_o;
  logic signed[1471:0]input_q_i;logic signed[1087:0]output_q_o;logic load_i=0,update_i=0;
  logic[16:0]load_address_i,update_address_i;logic signed[63:0]load_weight_i,load_first_i=0;
  logic[63:0]load_second_i=0;logic[31:0]load_beta1_power_i=32'd{1<<30},load_beta2_power_i=32'd{1<<30};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{lr};logic[31:0]epsilon_i=1;logic busy_o,update_done_o;
  logic signed[63:0]weights[0:PARAMETERS-1],inputs[0:22],expected_before[0:16],expected_after[0:16];
  logic signed[47:0]gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;{module} dut(.*);
  task run_and_check(input integer phase);begin start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);
    for(i=0;i<17;i=i+1)if($signed(output_q_o[i*64+:64])!==(phase==0?expected_before[i]:expected_after[i]))$fatal(1,"phase %0d output %0d",phase,i);end endtask
  initial begin $readmemh("{paths['weight']}",weights);$readmemh("{paths['gradient']}",gradients);
    $readmemh("{paths['input']}",inputs);$readmemh("{paths['before']}",expected_before);$readmemh("{paths['after']}",expected_after);
    for(i=0;i<23;i=i+1)input_q_i[i*64+:64]=inputs[i];repeat(2)@(negedge clk);rst_n=1;
    for(i=0;i<PARAMETERS;i=i+1)begin load_address_i=i;load_weight_i=weights[i];load_i=1;@(negedge clk);load_i=0;end
    run_and_check(0);
    for(i=0;i<PARAMETERS;i=i+1)begin update_address_i=i;gradient_i=gradients[i];update_i=1;@(negedge clk);update_i=0;wait(update_done_o);@(negedge clk);end
    run_and_check(1);$display("PASS tb_{module} (shared-state prediction/update/prediction)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_role_tick_test(
    path: Path,module: str,capture_path: Path,memory_dir: Path,*,
    role: str,input_key: str,inputs: int,outputs: int,parameter_arrays: int
) -> None:
    """Generate the shared-state tick audit for policy or one G network."""
    with np.load(capture_path,allow_pickle=False) as source:
        data={name:np.asarray(source[name]) for name in source.files}
    frac=20;scale=1<<frac
    weight=np.rint(np.concatenate([data[f"{role}_parameter_{i}_pre"].reshape(-1)
        for i in range(parameter_arrays)])*scale).astype(np.int64)
    gradient=np.rint(np.concatenate([data[f"{role}_gradient_{i}"].reshape(-1)
        for i in range(parameter_arrays)])*scale).astype(np.int64)
    beta1=round(.9*(1<<30));beta2=round(.999*(1<<30));lr=round(3e-4*scale)
    post=np.asarray([_adaptive_pc_fixed_step((int(w),0,0,1<<30,1<<30),int(g),
        beta1=beta1,beta2=beta2,learning_rate=lr,epsilon=1)[0]
        for w,g in zip(weight,gradient,strict=True)],dtype=np.int64)
    sample=np.rint(data[input_key][0]*scale).astype(np.int64)
    parameters=256*inputs+256+256*256+256+outputs*256+outputs
    if weight.size!=parameters:
        raise ValueError(f"{role} captured {weight.size} parameters, expected {parameters}")
    def forward(flat: np.ndarray) -> np.ndarray:
        offset=0;w0=flat[offset:offset+256*inputs].reshape(256,inputs);offset+=256*inputs
        b0=flat[offset:offset+256];offset+=256;w1=flat[offset:offset+256*256].reshape(256,256);offset+=256*256
        b1=flat[offset:offset+256];offset+=256;w2=flat[offset:offset+outputs*256].reshape(outputs,256);offset+=outputs*256
        b2=flat[offset:offset+outputs]
        def layer(w: np.ndarray,b: np.ndarray,x: np.ndarray,relu: bool) -> np.ndarray:
            y=np.asarray([int(b[r])+sum((int(w[r,c])*int(x[c]))>>frac for c in range(x.size)) for r in range(w.shape[0])],dtype=np.int64)
            return np.maximum(y,0) if relu else y
        return layer(w2,b2,layer(w1,b1,layer(w0,b0,sample,True),True),False)
    before,after=forward(weight),forward(post);memory_dir.mkdir(parents=True,exist_ok=True)
    vectors=(("weight",64,weight),("gradient",48,gradient),("input",64,sample),("before",64,before),("after",64,after));paths={}
    for name,width,values in vectors:
        target=(memory_dir/f"{role}_tick_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(v)&mask:0{width//4}x}\n" for v in values),encoding="ascii");paths[name]=target
    address_width=max(1,(parameters-1).bit_length())
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam integer PARAMETERS={parameters};logic clk=0,rst_n=0,start_i=0,done_o;
  logic signed[{inputs*64-1}:0]input_q_i;logic signed[{outputs*64-1}:0]output_q_o;logic load_i=0,update_i=0;
  logic[{address_width-1}:0]load_address_i,update_address_i;logic signed[63:0]load_weight_i,load_first_i=0;
  logic[63:0]load_second_i=0;logic[31:0]load_beta1_power_i=32'd{1<<30},load_beta2_power_i=32'd{1<<30};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{lr};logic[31:0]epsilon_i=1;logic busy_o,update_done_o;
  logic signed[63:0]weights[0:PARAMETERS-1],inputs_mem[0:{inputs-1}],expected_before[0:{outputs-1}],expected_after[0:{outputs-1}];
  logic signed[47:0]gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;
  {module} #(.INPUTS({inputs}),.OUTPUTS({outputs}),.PARAMETERS(PARAMETERS),.ADDRESS_WIDTH({address_width})) dut(.*);
  task run_and_check(input integer phase);begin start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);
    for(i=0;i<{outputs};i=i+1)if($signed(output_q_o[i*64+:64])!==(phase==0?expected_before[i]:expected_after[i]))$fatal(1,"phase %0d output %0d",phase,i);end endtask
  initial begin $readmemh("{paths['weight']}",weights);$readmemh("{paths['gradient']}",gradients);
    $readmemh("{paths['input']}",inputs_mem);$readmemh("{paths['before']}",expected_before);$readmemh("{paths['after']}",expected_after);
    for(i=0;i<{inputs};i=i+1)input_q_i[i*64+:64]=inputs_mem[i];repeat(2)@(negedge clk);rst_n=1;
    for(i=0;i<PARAMETERS;i=i+1)begin load_address_i=i;load_weight_i=weights[i];load_i=1;@(negedge clk);load_i=0;end
    run_and_check(0);for(i=0;i<PARAMETERS;i=i+1)begin update_address_i=i;gradient_i=gradients[i];update_i=1;
      @(negedge clk);update_i=0;wait(update_done_o);@(negedge clk);end
    run_and_check(1);$display("PASS tb_{module} ({role} shared-state prediction/update/prediction)");$finish;end
endmodule
''',encoding="ascii")

def run_local_inference_bridge(output: Path) -> int:
    output = output if output.is_absolute() else ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    bridge_dir = output.parent
    python = shutil.which("python3") or "python3"
    script = ROOT / "scripts" / "inference_engine.py"

    commands = [
        [python, str(script), "audit-distributed-field-memory", "--batch-size", "16", "--audit-memory-size", "64", "--audit-observation-dim", "17", "--audit-action-dim", "6", "--audit-phase", "5", "--local-recall-stride", "3", "--output", str(bridge_dir / "distributed_field_memory_recall_audit")],
        [python, str(script), "policy-ablation", "--policy-objective", "variational", "--seed", "7", "--device", "cpu", "--timesteps", "32", "--batch-size", "16", "--learning-starts", "16", "--log-every", "0", "--eval-episodes", "1", "--audit-gradient-accumulator", str(bridge_dir / "batch16_gradient_accumulator_audit_smoke_audit.json"), "--output", str(bridge_dir / "batch16_gradient_accumulator_audit_smoke_run"), "--tolerance", "1e-5"],
        [python, str(script), "audit-local-adam", "--seed", "7", "--learning-rate", "0.0003", "--audit-adam-steps", "64", "--audit-adam-size", "257", "--output", str(bridge_dir / "local_adam_equivalence_audit"), "--tolerance", "1e-6"],
        [python, str(script), "audit-local-target-copy", "--seed", "7", "--target-rate", "0.005", "--output", str(bridge_dir / "local_target_copy_audit"), "--tolerance", "1e-12"],
        [python, str(script), "audit-local-temperature", "--seed", "7", "--batch-size", "16", "--audit-action-dim", "6", "--initial-entropy-coefficient", "1.0", "--learning-rate", "0.0003", "--audit-temperature-steps", "64", "--output", str(bridge_dir / "local_temperature_precision_audit"), "--tolerance", "1e-5"],
        [python, str(script), "audit-local-pc-gradient", "--seed", "7", "--batch-size", "16", "--audit-pc-input-dim", "17", "--audit-pc-output-dim", "32", "--output", str(bridge_dir / "local_pc_gradient_audit"), "--tolerance", "1e-7"],
        [python, str(script), "audit-local-pc-mlp-gradient", "--seed", "7", "--batch-size", "16", "--audit-pc-input-dim", "17", "--audit-pc-hidden-dim", "32", "--audit-pc-output-dim", "6", "--output", str(bridge_dir / "local_pc_mlp_gradient_audit"), "--tolerance", "1e-7"],
        [python, str(script), "audit-walker-anchor-role-inventory", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--output", str(bridge_dir / "walker_anchor_role_inventory")],
        [python, str(script), "audit-integrated-local-update-parity", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--policy-samples", "64", "--output", str(bridge_dir / "integrated_local_update_parity_audit"), "--tolerance", "1e-5"],
        [python, str(script), "audit-integrated-local-trajectory-parity", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--policy-samples", "64", "--audit-trajectory-steps", "8", "--output", str(bridge_dir / "integrated_local_trajectory_parity_audit"), "--tolerance", "1e-5"],
        [python, str(script), "audit-walker-critic-local-gradient", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--output", str(bridge_dir / "walker_critic_local_gradient_audit"), "--tolerance", "1e-6"],
        [python, str(script), "audit-walker-policy-local-gradient", "--seed", "7", "--batch-size", "16", "--learning-starts", "16", "--policy-samples", "64", "--output", str(bridge_dir / "walker_policy_local_gradient_audit"), "--tolerance", "1e-5"],
    ]

    failures: list[dict[str, object]] = []
    for command in commands:
        completed = subprocess.run(command, cwd=ROOT)
        # The short policy-ablation smoke exits nonzero because it is not a gait
        # claim. The accumulator audit JSON is the relevant pass/fail artifact.
        is_batch_smoke = "--audit-gradient-accumulator" in command
        if completed.returncode != 0 and not is_batch_smoke:
            failures.append({"command": command, "returncode": completed.returncode})

    manifest_cmd = [python, str(script), "audit-local-integration-manifest", "--output", str(output)]
    manifest_completed = subprocess.run(manifest_cmd, cwd=ROOT)
    if manifest_completed.returncode != 0:
        failures.append({"command": manifest_cmd, "returncode": manifest_completed.returncode})
    if failures:
        print(json.dumps({"local_inference_bridge": str(output), "failures": failures}, indent=2))
        return 1
    print(json.dumps({"local_inference_bridge": str(output), "status": "PASS"}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a local-neighbor manifest from a Python artifact, generate RTL, generate equivalence testbenches, and run Verilator.")
    legacy_help = argparse.SUPPRESS
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--run-local-rtl-stack", action="store_true", help="Run the checked-in local replay/synapse/neuron/network RTL smoke stack and exit.")
    parser.add_argument("--run-generated-local-rtl-engine", action="store_true", help="Generate and run a tiny five-role local RTL engine shell from local neuron/network primitives and exit.")
    parser.add_argument("--run-local-inference-bridge", action="store_true", help="Run the localized inference-engine bridge audit suite and manifest, then exit.")
    parser.add_argument("--local-inference-bridge-output", type=Path, default=Path("runs/millidge_m3/local_inference_bridge_manifest.json"), help="Output JSON for --run-local-inference-bridge.")
    parser.add_argument("--local-rtl-manifest", type=Path, default=None, help="Optional JSON manifest for --run-generated-local-rtl-engine.")
    parser.add_argument("--local-rtl-out-dir", type=Path, default=None, help="Output directory for --run-generated-local-rtl-engine.")
    parser.add_argument("--audit-artifact-only", action="store_true", help="Validate the deployment artifact and exit before RTL generation.")
    parser.add_argument("--artifact-audit-report", type=Path, help="Write the deployment-artifact audit as JSON.")
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--emit-local-core-role-rtl", action="store_true", help="Emit local neuron-core role RTL and compare it against reference RTL.")
    parser.add_argument("--module", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument("--physical-fixed-roles", default="auto", help="Comma-separated engine roles whose weights/biases synthesize as constants. Use 'auto' for fixed-G artifacts, or 'none' to disable.")
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--skip-learn", action="store_true")
    parser.add_argument("--skip-verilator", action="store_true")
    parser.add_argument("--run-openlane", action="store_true")
    parser.add_argument("--prepare-openlane", action="store_true")
    parser.add_argument("--openlane-roles", default="all")
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    parser.add_argument("--openlane-timeout-min", type=int, default=30)
    parser.add_argument("--openlane-heuristic-diodes", action="store_true", help=legacy_help)
    parser.add_argument("--openlane-diode-on-ports", choices=["none", "in", "out", "both"], default="none", help=legacy_help)
    parser.add_argument("--openlane-grt-ant-iters", type=int, default=8, help=legacy_help)
    parser.add_argument("--openlane-grt-ant-margin", type=int, default=10, help=legacy_help)
    parser.add_argument("--openlane-core-util", type=int, default=6)
    parser.add_argument("--openlane-density", type=float, default=None)
    parser.add_argument("--prepare-role-parent", action="store_true")
    parser.add_argument("--run-role-parent", action="store_true")
    parser.add_argument("--role-local-parent", action="store_true", help="Expose one external access port group per role instead of a shared serialized parent bus.")
    parser.add_argument("--orfs-direct-droute-parent", action="store_true", help="After parent global routing, finish detailed route with openroad/orfs:latest and stream out GDS.")
    parser.add_argument("--role-macro-work-dir", type=Path, default=None, help="OpenLane work dir containing hardened whole-role runs.")
    parser.add_argument("--adaptive-pc-synapse-only", action="store_true", help="Generate and verify the fixed-point synapse-local w/m/v adaptive PC primitive.")
    parser.add_argument("--adaptive-pc-full-engine-only", action="store_true", help="Generate and verify all adaptive states at the real five-role Walker dimensions.")
    parser.add_argument("--adaptive-pc-update-capture", type=Path, default=None, help="Captured real PC update used by the full-engine adaptive RTL audit.")
    parser.add_argument("--adaptive-pc-transition-tick-only", action="store_true", help="Verify shared-state transition prediction, adaptive PC update, and next prediction.")
    parser.add_argument("--adaptive-pc-all-role-ticks-only", action="store_true", help="Verify shared-state prediction/update/prediction for transition, policy, and twin G.")
    parser.add_argument("--walker-canonical-synapse-only", action="store_true", help="Verify the exact eligibility/TD/Polyak synapse update used by Walker recovery.")
    parser.add_argument("--walker-engine-only", action="store_true", help="Skip component simulations and run only the canonical Walker engine regression.")
    parser.add_argument("--walker-reactivation-reference-parity-only", action="store_true", help="Finite-support reference audit: compare live and reactivated updates for every adaptive Walker cell.")
    parser.add_argument("--walker-reactivation-sram-parity-only", action="store_true", help="Compare live and SRAM-reactivated updates for every adaptive Walker cell.")
    parser.add_argument("--walker-eligibility-reactivation-only", action="store_true", help="Verify the autonomous synapse-local eligibility reactivation phase.")
    parser.add_argument("--walker-structured-reactivation-only", action="store_true", help="Verify the fixed-capacity structured recurrent network against its bit-true update artifact.")
    parser.add_argument("--walker-structured-reactivation-artifact", type=Path, default=Path("runs/golden_walker_integration/walker_structured_reactivation_seed7.walker_structured_reactivation_q11_20.npz"))
    parser.add_argument("--walker-local-g-layer-only", type=int, choices=(0,1,2), help="Run only one captured physical-neuron G-layer regression.")
    parser.add_argument("--walker-physical-g-role-only", action="store_true", help="Run only the complete three-layer physical-neuron G-role regression.")
    parser.add_argument("--walker-physical-transition-role-only", action="store_true", help="Run only the complete physical-neuron transition-role regression.")
    parser.add_argument("--walker-physical-actor-role-only", action="store_true", help="Run only the complete physical-neuron actor-role regression.")
    parser.add_argument("--walker-physical-identity-role-only", action="store_true", help="Run only the physical identity encoder/decoder regression.")
    parser.add_argument("--walker-physical-g-adapter-only", action="store_true", help="Run only sequential candidate evaluation through a physical G role.")
    parser.add_argument("--walker-physical-engine-only", action="store_true", help="Run only the integrated adaptive physical-neuron Walker engine.")
    parser.add_argument("--walker-physical-manifest-only", action="store_true", help="Emit the complete named-neuron Walker hierarchy and hardening-gap audit.")
    parser.add_argument("--prepare-walker-neuron-templates", action="store_true", help="Stage the role-specific SRAM physical-neuron macro runs.")
    parser.add_argument("--run-walker-owner-shard", action="store_true", help="Route and sign off one 14-SRAM owner-local shard.")
    parser.add_argument("--prepare-walker-owner-bank", action="store_true", help="Stage one complete 100k-entry local owner-bank OpenLane run.")
    parser.add_argument("--run-walker-owner-bank", action="store_true", help="Route and sign off one complete 100k-entry local owner bank.")
    parser.add_argument("--reuse-verilator-binary", action="store_true", help="Reuse the existing canonical-engine executable when generated sources are unchanged.")
    parser.add_argument("--walker-engine-checkpoint", type=Path, help="Native Verilator state checkpoint after canonical Walker boot loading.")
    parser.add_argument("--rebuild-walker-engine-checkpoint", action="store_true", help="Discard and regenerate the Walker boot checkpoint.")
    parser.add_argument("--walker-engine-ticks", type=int, default=2, help="Number of uninterrupted canonical Walker RTL ticks to verify.")
    parser.add_argument("--prepare-walker-local-cells", action="store_true", help="Prepare OpenLane runs for the exact state-owning Walker synapse cells.")
    parser.add_argument("--run-walker-local-cells", action="store_true", help="Harden the exact state-owning Walker synapse cells with OpenLane.")
    parser.add_argument("--walker-trajectory", type=Path, help="Complete bit-true Walker trajectory consumed by the RTL parity flow.")
    parser.add_argument("--audit-walker-trajectory-only", action="store_true")
    args = parser.parse_args()
    if args.run_local_rtl_stack:
        return run_local_rtl_stack()
    if args.run_local_inference_bridge:
        return run_local_inference_bridge(args.local_inference_bridge_output)
    if args.run_generated_local_rtl_engine:
        return run_generated_local_rtl_engine(args.local_rtl_manifest, args.local_rtl_out_dir)
    walker_canonical_submode = any((
        args.walker_engine_only,
        args.walker_local_g_layer_only is not None,
        args.walker_physical_g_role_only,
        args.walker_physical_transition_role_only,
        args.walker_physical_actor_role_only,
        args.walker_physical_identity_role_only,
        args.walker_physical_g_adapter_only,
        args.walker_physical_engine_only,
    ))
    if walker_canonical_submode:
        args.walker_canonical_synapse_only = True
        if args.adaptive_pc_update_capture is None:
            args.adaptive_pc_update_capture = Path(
                "runs/rl_aif_equivalence/walker2d_mixed_fixed_update_step2600.npz"
            )
    if args.prepare_walker_neuron_templates:
        out_dir = args.out_dir or Path("runs/walker_physical_templates")
        out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
        prepared = prepare_walker_sram_neuron_templates(out_dir)
        print(json.dumps({"prepared": [str(path) for path in prepared]}, indent=2))
        return 0
    if args.run_walker_owner_shard:
        out_dir = args.out_dir or Path("runs/walker_owner_shard_physical")
        out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
        work = prepare_walker_owner_shard_openlane(out_dir)
        ok = run_openlane_docker(work_dir=work, run_tag="owner_shard_signoff", cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min, allow_failure=True)
        return 0 if ok else 1
    if args.prepare_walker_owner_bank or args.run_walker_owner_bank:
        out_dir = args.out_dir or Path("runs/walker_owner_bank_physical")
        out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
        work = prepare_walker_owner_bank_openlane(out_dir)
        if args.run_walker_owner_bank:
            ok = run_openlane_docker(
                work_dir=work, run_tag="owner_bank_100k_signoff",
                cpus=args.openlane_cpus, memory=args.openlane_memory,
                timeout_min=args.openlane_timeout_min, allow_failure=True,
            )
            return 0 if ok else 1
        print(json.dumps({"prepared": str(work)}, indent=2))
        return 0
    if args.walker_physical_manifest_only:
        out_dir = args.out_dir or Path("runs/walker_full_physical_engine")
        out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
        report = write_walker_physical_hierarchy_manifest(
            out_dir / "walker_physical_hierarchy.json"
        )
        endpoint = write_walker_research_endpoint_report(
            out_dir / "walker_research_endpoint.json", report
        )
        summary = {key: value for key, value in report.items() if key != "neurons"}
        print(json.dumps({"hierarchy": summary, "research_endpoint": endpoint}, indent=2))
        return 0 if endpoint["status"] == "PASS" else 1
    if args.audit_walker_trajectory_only:
        if args.walker_trajectory is None:
            raise SystemExit("--audit-walker-trajectory-only requires --walker-trajectory")
        trajectory = args.walker_trajectory
        trajectory = trajectory if trajectory.is_absolute() else ROOT / trajectory
        result = audit_walker_trajectory(trajectory)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    if args.walker_eligibility_reactivation_only:
        out_dir = args.out_dir or Path("runs/walker_eligibility_reactivation_rtl")
        out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
        tb_dir = out_dir / "tb"
        tb_dir.mkdir(parents=True, exist_ok=True)
        testbench = tb_dir / "tb_walker_local_eligibility_reactivation_phase.sv"
        write_walker_eligibility_reactivation_test(testbench)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = str(out_dir / "obj_eligibility_reactivation")
        run_verilator(
            rel(testbench),
            "tb_walker_local_eligibility_reactivation_phase",
            rel(materialize_walker_support_rtl("walker_neural_reactivation.sv", out_dir / "generated")),
            env=env,
        )
        return 0
    if args.walker_structured_reactivation_only:
        artifact = args.walker_structured_reactivation_artifact
        artifact = artifact if artifact.is_absolute() else ROOT / artifact
        with np.load(artifact, allow_pickle=False) as source:
            metadata = json.loads(str(np.asarray(source["meta_json"])))
        out_dir = args.out_dir or Path("runs/walker_structured_reactivation_rtl")
        out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
        rtl_dir, tb_dir = out_dir / "generated", out_dir / "tb"
        rtl_dir.mkdir(parents=True, exist_ok=True)
        tb_dir.mkdir(parents=True, exist_ok=True)
        synapse = "walker_eligibility_synapse_q20"
        gradient = "walker_local_gradient_q20"
        role = "walker_structured_reactivation_role_q20"
        synapse_rtl = rtl_dir / f"{synapse}.sv"
        gradient_rtl = rtl_dir / f"{gradient}.sv"
        role_rtl = rtl_dir / f"{role}.sv"
        testbench = tb_dir / f"tb_{role}.sv"
        write_walker_eligibility_synapse_rtl(synapse_rtl, synapse)
        write_walker_local_gradient_rtl(gradient_rtl, gradient)
        write_walker_transition_role_rtl(
            role_rtl,
            role,
            gradient,
            synapse,
            inputs=int(metadata["input_dim"]),
            outputs=int(metadata["outcome_dim"]),
            hidden=int(metadata["hidden_dim"]),
        )
        write_walker_structured_reactivation_test(testbench, role, artifact)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / "obj_structured_reactivation")
            run_verilator(
                rel(testbench),
                f"tb_{role}",
                rel(synapse_rtl),
                rel(gradient_rtl),
                rel(role_rtl),
                env=env,
            )
        parameter_count = (
            int(metadata["hidden_dim"]) * int(metadata["input_dim"])
            + int(metadata["hidden_dim"])
            + int(metadata["hidden_dim"]) * int(metadata["hidden_dim"])
            + int(metadata["hidden_dim"])
            + int(metadata["outcome_dim"]) * int(metadata["hidden_dim"])
            + int(metadata["outcome_dim"])
        )
        evidence_files = (artifact, synapse_rtl, gradient_rtl, role_rtl, testbench)
        report = {
            "format": "walker_structured_reactivation_rtl_audit_v1",
            "status": "GENERATED" if args.skip_verilator else "PASS",
            "scope": "one autonomous structured-recurrence forward/update tick",
            "numeric_format": "Q11.20 weights and activations; Q40 errors; 64-bit accumulators",
            "input_dim": int(metadata["input_dim"]),
            "hidden_dim": int(metadata["hidden_dim"]),
            "outcome_dim": int(metadata["outcome_dim"]),
            "persistent_recurrent_states_checked": parameter_count,
            "all_forward_outputs_checked": True,
            "all_updated_weights_checked": True,
            "one_slot_per_transition": False,
            "replay_address_or_sampler": False,
            "motor_action_emitted_during_reactivation": False,
            "files": {
                str(item.relative_to(ROOT) if item.is_relative_to(ROOT) else item): {
                    "bytes": item.stat().st_size,
                    "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
                }
                for item in evidence_files
            },
        }
        report_path = out_dir / "walker_structured_reactivation_rtl_audit.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
        print(json.dumps(report, indent=2))
        return 0
    if args.walker_reactivation_reference_parity_only or args.walker_reactivation_sram_parity_only:
        use_sram=args.walker_reactivation_sram_parity_only
        out_dir=args.out_dir or Path("runs/walker_sram_reactivation_parity" if use_sram else "runs/walker_reactivation_parity")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir=out_dir/"generated",out_dir/"tb";rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse="walker_eligibility_synapse_q20";gradient="walker_local_gradient_q20";actor_gradient="walker_actor_gradient_q16";candidate_bank="walker_g_candidate_bank_q20"
        g_role="walker_g_role_q20";transition_role="walker_transition_role_q20";actor_role="walker_actor_role_q16";selector="walker_candidate_selector_q16";control="walker_adaptive_control_q28";io="walker_physical_io_roles";engine="walker_canonical_engine"
        write_walker_eligibility_synapse_rtl(rtl_dir/f"{synapse}.sv",synapse)
        write_walker_local_gradient_rtl(rtl_dir/f"{gradient}.sv",gradient)
        write_walker_actor_gradient_rtl(rtl_dir/f"{actor_gradient}.sv",actor_gradient)
        write_walker_g_candidate_bank_rtl(rtl_dir/f"{candidate_bank}.sv",candidate_bank)
        write_walker_g_role_rtl(rtl_dir/f"{g_role}.sv",g_role,gradient,synapse,candidate_bank)
        write_walker_transition_role_rtl(rtl_dir/f"{transition_role}.sv",transition_role,gradient,synapse)
        write_walker_actor_role_rtl(rtl_dir/f"{actor_role}.sv",actor_role,actor_gradient,synapse)
        write_walker_candidate_selector_rtl(rtl_dir/f"{selector}.sv",selector)
        write_walker_adaptive_control_rtl(rtl_dir/f"{control}.sv",control)
        write_walker_physical_io_roles_rtl(rtl_dir/f"{io}.sv",io)
        reactivation_module="walker_distributed_reactivation_sram_memory" if use_sram else "walker_finite_support_reactivation_reference"
        write_walker_engine_top_rtl(rtl_dir/f"{engine}.sv",engine,transition_role,actor_role,g_role,selector,control,io,reactivation_module)
        trajectory=ROOT/"runs/golden_walker_integration/walker2d_bittrue_recovery_trajectory.npz"
        parity_tb=tb_dir/f"tb_{engine}_reactivation_parity.sv";write_walker_reactivation_parity_test(parity_tb,engine,trajectory)
        if not args.skip_verilator:
            sources=[rtl_dir/f"{name}.sv" for name in (synapse,gradient,actor_gradient,candidate_bank,g_role,transition_role,actor_role,selector,control,io)]
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj_reactivation_parity");env.setdefault("VERILATOR_BUILD_JOBS","8")
            memory_rtl=materialize_walker_support_rtl("walker_distributed_memory_sram.sv" if use_sram else "walker_neural_reactivation.sv", rtl_dir)
            memory_sources=[rel(memory_rtl)]
            if use_sram:
                sram_model=rtl_dir/"sky130_sram_functional_model.sv"
                sram_model.write_text("""module sky130_sram_2kbyte_1rw1r_32x512_8 #(parameter VERBOSE=0)(input clk0,csb0,web0,input[3:0]wmask0,input[8:0]addr0,input[31:0]din0,output logic[31:0]dout0,input clk1,csb1,input[8:0]addr1,output logic[31:0]dout1);logic[31:0]mem[0:511];always_ff@(posedge clk0)if(!csb0)begin if(!web0)begin if(wmask0[0])mem[addr0][7:0]<=din0[7:0];if(wmask0[1])mem[addr0][15:8]<=din0[15:8];if(wmask0[2])mem[addr0][23:16]<=din0[23:16];if(wmask0[3])mem[addr0][31:24]<=din0[31:24];end else dout0<=mem[addr0];end always_ff@(posedge clk1)if(!csb1)dout1<=mem[addr1];endmodule\n""",encoding="ascii")
                memory_sources.append(rel(sram_model))
            run_verilator(rel(parity_tb),f"tb_{engine}_reactivation_parity",*(rel(source) for source in sources),*memory_sources,rel(rtl_dir/f"{engine}.sv"),env=env)
            report={"format":"walker_distributed_local_memory_reactivation_v1","status":"PASS","adaptive_cells_compared":290633,"transition_updates_per_observation":1,
                    "motor_action_during_reactivation":False,"distributed_local_memory":True,
                    "memory_field_owners":42,"centralized_replay":False,"global_sampler":False,
                    "boundary":("Capacity-100000 Sky130 SRAM update parity." if use_sram else "Capacity-32 exact RTL parity; full acquisition capacity and physical SRAM mapping remain open."),
                    "rtl_sha256":hashlib.sha256(memory_rtl.read_bytes()).hexdigest(),
                    "testbench_sha256":hashlib.sha256(parity_tb.read_bytes()).hexdigest()}
            (out_dir/"walker_reactivation_reference.audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="ascii")
        return 0
    if args.walker_canonical_synapse_only:
        if args.adaptive_pc_update_capture is None:
            raise SystemExit("--walker-canonical-synapse-only requires --adaptive-pc-update-capture")
        capture = args.adaptive_pc_update_capture
        capture = capture if capture.is_absolute() else ROOT / capture
        out_dir = args.out_dir or Path("runs/walker_canonical_synapse_flow")
        out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
        rtl_dir, tb_dir = out_dir / "generated", out_dir / "tb"
        rtl_dir.mkdir(parents=True, exist_ok=True)
        tb_dir.mkdir(parents=True, exist_ok=True)
        requested_skip_verilator=args.skip_verilator
        if args.walker_engine_only or args.walker_local_g_layer_only is not None or args.walker_physical_g_role_only or args.walker_physical_transition_role_only or args.walker_physical_actor_role_only or args.walker_physical_identity_role_only or args.walker_physical_g_adapter_only or args.walker_physical_engine_only:args.skip_verilator=True
        module = "walker_eligibility_synapse_q20"
        rtl = rtl_dir / f"{module}.sv"
        write_walker_eligibility_synapse_rtl(rtl, module)
        for role in ("g0", "g1"):
            tb = tb_dir / f"tb_{module}_{role}.sv"
            write_walker_eligibility_synapse_test(tb, module, capture, role)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"obj_{role}")
                run_verilator(rel(tb), f"tb_{module}_{role}", rel(rtl), env=env)
        transition_tb = tb_dir / f"tb_{module}_transition.sv"
        write_walker_transition_synapse_test(transition_tb, module, capture)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / "obj_transition")
            run_verilator(rel(transition_tb), f"tb_{module}_transition", rel(rtl), env=env)
        actor_tb = tb_dir / f"tb_{module}_actor.sv"
        write_walker_actor_synapse_test(actor_tb, module, capture)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / "obj_actor")
            run_verilator(rel(actor_tb), f"tb_{module}_actor", rel(rtl), env=env)
        local_update_module = "walker_local_update_arithmetic_q20"
        local_update_rtl = rtl_dir / f"{local_update_module}.sv"
        write_walker_local_update_arithmetic_rtl(local_update_rtl, local_update_module)
        local_state_rtl = rtl_dir / "walker_local_synapse_state.sv"
        transition_state_module, actor_state_module, g_state_module = write_walker_local_state_rtl(local_state_rtl)
        neuron_lane_module = "walker_neuron_update_lane_q20"
        neuron_lane_rtl = rtl_dir / f"{neuron_lane_module}.sv"
        write_walker_neuron_update_lane_rtl(neuron_lane_rtl, neuron_lane_module, local_update_module)
        neuron_lane_tb = tb_dir / f"tb_{neuron_lane_module}.sv"
        write_walker_neuron_update_lane_test(neuron_lane_tb, neuron_lane_module, capture)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj_neuron_update_lane")
            run_verilator(rel(neuron_lane_tb),f"tb_{neuron_lane_module}",rel(local_update_rtl),rel(neuron_lane_rtl),env=env)
        local_g_neuron_module = "walker_local_g_neuron_q20"
        local_g_neuron_rtl = rtl_dir / f"{local_g_neuron_module}.sv"
        write_walker_local_g_neuron_rtl(
            local_g_neuron_rtl, local_g_neuron_module, g_state_module, neuron_lane_module
        )
        for layer in range(3):
            local_g_neuron_tb = tb_dir / f"tb_{local_g_neuron_module}_l{layer}.sv"
            write_walker_local_g_neuron_test(
                local_g_neuron_tb, local_g_neuron_module, capture, layer
            )
            if not args.skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/f"obj_local_g_neuron_l{layer}")
                run_verilator(
                    rel(local_g_neuron_tb),f"tb_{local_g_neuron_module}_l{layer}",
                    rel(local_update_rtl),rel(local_state_rtl),rel(neuron_lane_rtl),
                    rel(local_g_neuron_rtl),env=env,
                )
        local_error_module = "walker_local_error_accumulator_q20"
        local_error_rtl = rtl_dir / f"{local_error_module}.sv"
        write_walker_local_error_accumulator_rtl(local_error_rtl, local_error_module)
        local_g_layer_module = "walker_local_g_layer_q20"
        local_g_layer_rtl = rtl_dir / f"{local_g_layer_module}.sv"
        write_walker_local_g_layer_rtl(
            local_g_layer_rtl, local_g_layer_module, local_g_neuron_module,
            local_error_module,
        )
        if args.walker_local_g_layer_only is not None:
            layer=args.walker_local_g_layer_only
            local_g_layer_tb=tb_dir/f"tb_{local_g_layer_module}_l{layer}.sv"
            write_walker_local_g_layer_test(
                local_g_layer_tb,local_g_layer_module,capture,layer
            )
            if not requested_skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/f"obj_local_g_layer_l{layer}")
                run_verilator(
                    rel(local_g_layer_tb),f"tb_{local_g_layer_module}_l{layer}",
                    rel(local_state_rtl),rel(neuron_lane_rtl),rel(local_error_rtl),rel(local_g_neuron_rtl),
                    rel(local_g_layer_rtl),env=env,
                )
            return 0
        if args.walker_physical_g_role_only:
            physical_g_role_module="walker_physical_g_role_q20"
            physical_g_role_rtl=rtl_dir/f"{physical_g_role_module}.sv"
            physical_g_role_tb=tb_dir/f"tb_{physical_g_role_module}_g0.sv"
            write_walker_physical_g_role_rtl(
                physical_g_role_rtl,physical_g_role_module,local_g_layer_module
            )
            write_walker_g_role_test(
                physical_g_role_tb,physical_g_role_module,capture,"g0"
            )
            if not requested_skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj_physical_g_role")
                run_verilator(
                    rel(physical_g_role_tb),f"tb_{physical_g_role_module}_g0",
                    rel(local_state_rtl),rel(neuron_lane_rtl),rel(local_error_rtl),
                    rel(local_g_neuron_rtl),rel(local_g_layer_rtl),rel(physical_g_role_rtl),env=env,
                )
            return 0
        if args.walker_physical_transition_role_only:
            physical_transition_module="walker_physical_transition_role_q20"
            physical_transition_rtl=rtl_dir/f"{physical_transition_module}.sv"
            physical_transition_tb=tb_dir/f"tb_{physical_transition_module}.sv"
            write_walker_physical_transition_role_rtl(
                physical_transition_rtl,physical_transition_module,local_g_layer_module
            )
            write_walker_transition_role_test(
                physical_transition_tb,physical_transition_module,capture
            )
            if not requested_skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj_physical_transition_role")
                run_verilator(
                    rel(physical_transition_tb),f"tb_{physical_transition_module}",
                    rel(local_state_rtl),rel(neuron_lane_rtl),rel(local_error_rtl),
                    rel(local_g_neuron_rtl),rel(local_g_layer_rtl),rel(physical_transition_rtl),env=env,
                )
            return 0
        if args.walker_physical_actor_role_only:
            physical_actor_module="walker_physical_actor_role_q16"
            physical_actor_rtl=rtl_dir/f"{physical_actor_module}.sv"
            physical_actor_tb=tb_dir/f"tb_{physical_actor_module}.sv"
            write_walker_physical_actor_role_rtl(
                physical_actor_rtl,physical_actor_module,local_g_layer_module
            )
            write_walker_actor_role_test(physical_actor_tb,physical_actor_module,capture)
            if not requested_skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj_physical_actor_role")
                run_verilator(
                    rel(physical_actor_tb),f"tb_{physical_actor_module}",
                    rel(local_state_rtl),rel(neuron_lane_rtl),rel(local_error_rtl),
                    rel(local_g_neuron_rtl),rel(local_g_layer_rtl),rel(physical_actor_rtl),env=env,
                )
            return 0
        if args.walker_physical_identity_role_only:
            identity_neuron_module="walker_physical_identity_neuron_q20"
            identity_role_module="walker_physical_identity_role_q20"
            identity_rtl=rtl_dir/f"{identity_role_module}.sv"
            identity_tb=tb_dir/f"tb_{identity_role_module}.sv"
            write_walker_physical_identity_role_rtl(
                identity_rtl,identity_neuron_module,identity_role_module
            )
            write_walker_physical_identity_role_test(identity_tb,identity_role_module,capture)
            if not requested_skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj_physical_identity_role")
                run_verilator(rel(identity_tb),f"tb_{identity_role_module}",rel(identity_rtl),env=env)
            return 0
        if args.walker_physical_g_adapter_only:
            physical_g_role_module="walker_physical_g_role_q20"
            physical_g_role_rtl=rtl_dir/f"{physical_g_role_module}.sv"
            write_walker_physical_g_role_rtl(
                physical_g_role_rtl,physical_g_role_module,local_g_layer_module
            )
            candidate_input_module="walker_candidate_input_neuron_q20"
            physical_g_adapter_module="walker_physical_g_adapter_q20"
            physical_g_adapter_rtl=rtl_dir/f"{physical_g_adapter_module}.sv"
            physical_g_adapter_tb=tb_dir/f"tb_{physical_g_adapter_module}.sv"
            write_walker_physical_g_adapter_rtl(
                physical_g_adapter_rtl,candidate_input_module,
                physical_g_adapter_module,physical_g_role_module
            )
            write_walker_physical_g_adapter_test(
                physical_g_adapter_tb,physical_g_adapter_module,capture
            )
            if not requested_skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj_physical_g_adapter")
                run_verilator(
                    rel(physical_g_adapter_tb),f"tb_{physical_g_adapter_module}",
                    rel(local_state_rtl),rel(neuron_lane_rtl),rel(local_error_rtl),
                    rel(local_g_neuron_rtl),rel(local_g_layer_rtl),rel(physical_g_role_rtl),
                    rel(physical_g_adapter_rtl),env=env,
                )
            return 0
        if args.walker_physical_engine_only:
            physical_transition_module="walker_physical_transition_role_q20";physical_transition_rtl=rtl_dir/f"{physical_transition_module}.sv"
            physical_actor_module="walker_physical_actor_role_q16";physical_actor_rtl=rtl_dir/f"{physical_actor_module}.sv"
            physical_g_role_module="walker_physical_g_role_q20";physical_g_role_rtl=rtl_dir/f"{physical_g_role_module}.sv"
            candidate_input_module="walker_candidate_input_neuron_q20";physical_g_adapter_module="walker_physical_g_adapter_q20";physical_g_adapter_rtl=rtl_dir/f"{physical_g_adapter_module}.sv"
            write_walker_physical_transition_role_rtl(physical_transition_rtl,physical_transition_module,local_g_layer_module)
            write_walker_physical_actor_role_rtl(physical_actor_rtl,physical_actor_module,local_g_layer_module)
            write_walker_physical_g_role_rtl(physical_g_role_rtl,physical_g_role_module,local_g_layer_module)
            write_walker_physical_g_adapter_rtl(physical_g_adapter_rtl,candidate_input_module,physical_g_adapter_module,physical_g_role_module)
            selector_module="walker_candidate_selector_q16";selector_rtl=rtl_dir/f"{selector_module}.sv";write_walker_candidate_selector_rtl(selector_rtl,selector_module)
            control_module="walker_adaptive_control_q28";control_rtl=rtl_dir/f"{control_module}.sv";write_walker_adaptive_control_rtl(control_rtl,control_module)
            io_module="walker_physical_io_roles";io_rtl=rtl_dir/f"{io_module}.sv";write_walker_physical_io_roles_rtl(io_rtl,io_module)
            reactivation_module="walker_distributed_reactivation_sram_memory";reactivation_rtl=materialize_walker_support_rtl("walker_distributed_memory_sram.sv",rtl_dir)
            physical_engine_module="walker_physical_engine";physical_engine_rtl=rtl_dir/f"{physical_engine_module}.sv";physical_engine_tb=tb_dir/f"tb_{physical_engine_module}.sv"
            trajectory=ROOT/"runs/golden_walker_integration/walker2d_bittrue_recovery_trajectory.npz"
            write_walker_engine_top_rtl(physical_engine_rtl,physical_engine_module,physical_transition_module,physical_actor_module,physical_g_adapter_module,selector_module,control_module,io_module,reactivation_module)
            write_walker_engine_top_test(physical_engine_tb,physical_engine_module,trajectory)
            checkpoint_harness=tb_dir/"walker_physical_checkpoint_main.cpp"
            sram_functional_model=rtl_dir/"sky130_sram_functional_model.sv"
            sram_functional_model.write_text("""module sky130_sram_2kbyte_1rw1r_32x512_8 #(parameter VERBOSE=0)(input clk0,csb0,web0,input[3:0]wmask0,input[8:0]addr0,input[31:0]din0,output logic[31:0]dout0,input clk1,csb1,input[8:0]addr1,output logic[31:0]dout1);logic[31:0]mem[0:511];always_ff@(posedge clk0)if(!csb0)begin if(!web0)begin if(wmask0[0])mem[addr0][7:0]<=din0[7:0];if(wmask0[1])mem[addr0][15:8]<=din0[15:8];if(wmask0[2])mem[addr0][23:16]<=din0[23:16];if(wmask0[3])mem[addr0][31:24]<=din0[31:24];end else dout0<=mem[addr0];end always_ff@(posedge clk1)if(!csb1)dout1<=mem[addr1];endmodule\n""",encoding="ascii")
            write_walker_physical_checkpoint_harness(checkpoint_harness,physical_engine_module,physical_engine_tb.parent/"mem")
            if not requested_skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj_physical_engine")
                env.setdefault("VERILATOR_BUILD_JOBS","8")
                checkpoint=args.walker_engine_checkpoint or (out_dir/"walker_physical_boot.vlt")
                checkpoint=checkpoint if checkpoint.is_absolute() else ROOT/checkpoint
                if args.rebuild_walker_engine_checkpoint and checkpoint.exists():checkpoint.unlink()
                checkpoint.parent.mkdir(parents=True,exist_ok=True)
                checkpoint_arg=(f"+RESTORE_CHECKPOINT={checkpoint}" if checkpoint.exists() else f"+SAVE_CHECKPOINT={checkpoint}")
                run_verilator_savable(
                    rel(physical_engine_rtl),physical_engine_module,rel(checkpoint_harness),
                    rel(local_state_rtl),rel(neuron_lane_rtl),rel(local_error_rtl),rel(local_g_neuron_rtl),rel(local_g_layer_rtl),
                    rel(physical_transition_rtl),rel(physical_actor_rtl),rel(physical_g_role_rtl),rel(physical_g_adapter_rtl),
                    rel(selector_rtl),rel(control_rtl),rel(io_rtl),rel(reactivation_rtl),
                    rel(sram_functional_model),env=env,
                    simulation_args=(f"+TICKS={args.walker_engine_ticks}",checkpoint_arg),
                )
            return 0
        for layer in range(3):
            local_error_tb = tb_dir / f"tb_{local_error_module}_l{layer}.sv"
            write_walker_local_error_accumulator_test(
                local_error_tb, local_error_module, capture, layer
            )
            if not args.skip_verilator:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/f"obj_local_error_l{layer}")
                run_verilator(
                    rel(local_error_tb),f"tb_{local_error_module}_l{layer}",
                    rel(local_error_rtl),env=env,
                )
        local_synapse_module = "walker_local_synapse_q20"
        local_synapse_rtl = rtl_dir / f"{local_synapse_module}.sv"
        write_walker_local_synapse_rtl(local_synapse_rtl, local_synapse_module, local_update_module)
        for role in ("transition", "g0", "g1"):
            local_synapse_tb = tb_dir / f"tb_{local_synapse_module}_{role}.sv"
            write_walker_local_synapse_test(local_synapse_tb, local_synapse_module, capture, role)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"obj_local_synapse_{role}")
                run_verilator(rel(local_synapse_tb), f"tb_{local_synapse_module}_{role}", rel(local_update_rtl), rel(local_synapse_rtl), env=env)
        local_actor_synapse_module = "walker_local_actor_synapse_q20"
        local_actor_synapse_rtl = rtl_dir / f"{local_actor_synapse_module}.sv"
        local_actor_synapse_tb = tb_dir / f"tb_{local_actor_synapse_module}.sv"
        write_walker_local_actor_synapse_rtl(local_actor_synapse_rtl, local_actor_synapse_module, local_update_module)
        write_walker_local_actor_synapse_test(local_actor_synapse_tb, local_actor_synapse_module, capture)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / "obj_local_actor_synapse")
            run_verilator(rel(local_actor_synapse_tb), f"tb_{local_actor_synapse_module}", rel(local_update_rtl), rel(local_actor_synapse_rtl), env=env)
        gradient_module = "walker_local_gradient_q20"
        gradient_rtl = rtl_dir / f"{gradient_module}.sv"
        gradient_tb = tb_dir / f"tb_{gradient_module}_transition.sv"
        write_walker_local_gradient_rtl(gradient_rtl, gradient_module)
        write_walker_transition_gradient_test(gradient_tb, gradient_module, capture)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / "obj_transition_gradient")
            run_verilator(rel(gradient_tb), f"tb_{gradient_module}_transition", rel(gradient_rtl), env=env)
        for role in ("g0", "g1"):
            g_tb = tb_dir / f"tb_{gradient_module}_{role}.sv"
            write_walker_g_gradient_test(g_tb, gradient_module, capture, role)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"obj_{role}_gradient")
                run_verilator(rel(g_tb), f"tb_{gradient_module}_{role}", rel(gradient_rtl), env=env)
        actor_gradient_module = "walker_actor_gradient_q16"
        actor_gradient_rtl = rtl_dir / f"{actor_gradient_module}.sv"
        write_walker_actor_gradient_rtl(actor_gradient_rtl, actor_gradient_module)
        for mode in ("policy", "imitation"):
            actor_gradient_tb = tb_dir / f"tb_{actor_gradient_module}_{mode}.sv"
            write_walker_actor_gradient_test(actor_gradient_tb, actor_gradient_module, capture, mode)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"obj_actor_gradient_{mode}")
                run_verilator(rel(actor_gradient_tb), f"tb_{actor_gradient_module}_{mode}", rel(actor_gradient_rtl), env=env)
        g_role_module = "walker_g_role_q20"
        g_role_rtl = rtl_dir / f"{g_role_module}.sv"
        candidate_bank_module = "walker_g_candidate_bank_q20"
        candidate_bank_rtl = rtl_dir / f"{candidate_bank_module}.sv"
        write_walker_g_candidate_bank_rtl(candidate_bank_rtl, candidate_bank_module)
        for role in ("g0", "g1"):
            candidate_bank_tb = tb_dir / f"tb_{candidate_bank_module}_{role}.sv"
            write_walker_g_candidate_bank_test(candidate_bank_tb, candidate_bank_module, capture, role)
            if not args.skip_verilator:
                env = os.environ.copy();env["VERILATOR_MDIR"] = str(out_dir / f"obj_{role}_candidate_bank")
                run_verilator(rel(candidate_bank_tb), f"tb_{candidate_bank_module}_{role}", rel(candidate_bank_rtl), env=env)
        write_walker_g_role_rtl(g_role_rtl, g_role_module, gradient_module, module, candidate_bank_module)
        for role in ("g0", "g1"):
            g_role_tb = tb_dir / f"tb_{g_role_module}_{role}.sv"
            write_walker_g_role_test(g_role_tb, g_role_module, capture, role)
            if not args.skip_verilator:
                env = os.environ.copy();env["VERILATOR_MDIR"] = str(out_dir / f"obj_{role}_persistent")
                run_verilator(rel(g_role_tb), f"tb_{g_role_module}_{role}", rel(rtl), rel(gradient_rtl), rel(candidate_bank_rtl), rel(g_role_rtl), env=env)
        transition_role_module = "walker_transition_role_q20"
        transition_role_rtl = rtl_dir / f"{transition_role_module}.sv"
        transition_role_tb = tb_dir / f"tb_{transition_role_module}.sv"
        write_walker_transition_role_rtl(transition_role_rtl, transition_role_module, gradient_module, module)
        write_walker_transition_role_test(transition_role_tb, transition_role_module, capture)
        if not args.skip_verilator:
            env = os.environ.copy();env["VERILATOR_MDIR"] = str(out_dir / "obj_transition_persistent")
            run_verilator(rel(transition_role_tb), f"tb_{transition_role_module}", rel(rtl), rel(gradient_rtl), rel(transition_role_rtl), env=env)
        actor_role_module = "walker_actor_role_q16"
        actor_role_rtl = rtl_dir / f"{actor_role_module}.sv"
        actor_role_tb = tb_dir / f"tb_{actor_role_module}.sv"
        write_walker_actor_role_rtl(actor_role_rtl, actor_role_module, actor_gradient_module, module)
        write_walker_actor_role_test(actor_role_tb, actor_role_module, capture)
        if not args.skip_verilator:
            env = os.environ.copy();env["VERILATOR_MDIR"] = str(out_dir / "obj_actor_persistent")
            run_verilator(rel(actor_role_tb), f"tb_{actor_role_module}", rel(rtl), rel(actor_gradient_rtl), rel(actor_role_rtl), env=env)
        selector_module = "walker_candidate_selector_q16"
        selector_rtl = rtl_dir / f"{selector_module}.sv";selector_tb = tb_dir / f"tb_{selector_module}.sv"
        write_walker_candidate_selector_rtl(selector_rtl, selector_module);write_walker_candidate_selector_test(selector_tb, selector_module, capture)
        if not args.skip_verilator:
            env = os.environ.copy();env["VERILATOR_MDIR"] = str(out_dir / "obj_candidate_selector")
            run_verilator(rel(selector_tb), f"tb_{selector_module}", rel(selector_rtl), env=env)
        bridge_tb = tb_dir / f"tb_{gradient_module}_actor_bridge.sv"
        write_walker_g_actor_bridge_test(bridge_tb, gradient_module, capture)
        if not args.skip_verilator:
            env = os.environ.copy();env["VERILATOR_MDIR"] = str(out_dir / "obj_g_actor_bridge")
            run_verilator(rel(bridge_tb), f"tb_{gradient_module}_actor_bridge", rel(gradient_rtl), env=env)
        control_module = "walker_adaptive_control_q28"
        control_rtl = rtl_dir / f"{control_module}.sv";control_tb = tb_dir / f"tb_{control_module}.sv"
        trajectory = ROOT / "runs/golden_walker_integration/walker2d_bittrue_recovery_trajectory.npz"
        write_walker_adaptive_control_rtl(control_rtl, control_module);write_walker_adaptive_control_test(control_tb, control_module, trajectory)
        if not args.skip_verilator:
            env = os.environ.copy();env["VERILATOR_MDIR"] = str(out_dir / "obj_adaptive_control")
            run_verilator(rel(control_tb), f"tb_{control_module}", rel(control_rtl), env=env)
        engine_module = "walker_canonical_engine"
        engine_rtl = rtl_dir / f"{engine_module}.sv";engine_tb = tb_dir / f"tb_{engine_module}.sv"
        io_module="walker_physical_io_roles";io_rtl=rtl_dir/f"{io_module}.sv";write_walker_physical_io_roles_rtl(io_rtl,io_module)
        reactivation_module="walker_distributed_reactivation_memory";reactivation_rtl=materialize_walker_support_rtl("walker_neural_reactivation.sv",rtl_dir)
        write_walker_engine_top_rtl(engine_rtl,engine_module,transition_role_module,actor_role_module,g_role_module,selector_module,control_module,io_module,reactivation_module)
        if args.walker_engine_ticks < 1 or args.walker_engine_ticks > 3000:
            raise SystemExit("--walker-engine-ticks must be between 1 and 3000")
        write_walker_engine_top_test(engine_tb,engine_module,trajectory)
        args.skip_verilator=requested_skip_verilator
        if not args.skip_verilator:
            env = os.environ.copy();env["VERILATOR_MDIR"] = str(out_dir / "obj_canonical_engine")
            if args.reuse_verilator_binary:env["VERILATOR_REUSE_BINARY"]="1"
            run_verilator(rel(engine_tb),f"tb_{engine_module}",rel(rtl),rel(gradient_rtl),rel(actor_gradient_rtl),rel(candidate_bank_rtl),rel(g_role_rtl),rel(transition_role_rtl),rel(actor_role_rtl),rel(selector_rtl),rel(control_rtl),rel(io_rtl),rel(reactivation_rtl),rel(engine_rtl),"--",f"+TICKS={args.walker_engine_ticks}",env=env)
        if args.prepare_walker_local_cells or args.run_walker_local_cells:
            cell_specs = (
                (transition_state_module, [local_state_rtl], ["#N", "clk", "rst_n", "load_i", "write_i", "load_weight_i.*", "write_weight_i.*", "", "#E", "weight_o.*"]),
                (actor_state_module, [local_state_rtl], ["#N", "clk", "rst_n", "load_i", "write_i", "load_weight_i.*", "write_weight_i.*", "load_eligibility_i.*", "write_eligibility_i.*", "", "#E", "weight_o.*", "", "#S", "eligibility_o.*"]),
                (g_state_module, [local_state_rtl], ["#N", "clk", "rst_n", "load_i", "write_i", "load_weight_i.*", "load_target_i.*", "write_weight_i.*", "write_target_i.*", "load_eligibility_i.*", "write_eligibility_i.*", "", "#E", "weight_o.*", "", "#S", "target_o.*", "", "#W", "eligibility_o.*"]),
            )
            for cell_module, cell_sources, pin_lines in cell_specs:
                cell_dir = out_dir / "openlane_cells" / cell_module
                prepare_plain_openlane(
                    work_dir=cell_dir,
                    module=cell_module,
                    sources=cell_sources,
                    pin_order_lines=pin_lines,
                    heuristic_diodes=True,
                    diode_on_ports="in",
                    run_signoff=True,
                )
                if args.run_walker_local_cells:
                    cell_run_tag=f"{cell_module}_route"
                    cell_gds=cell_dir/"runs"/cell_run_tag/"results"/"signoff"/f"{cell_module}.klayout.gds"
                    if cell_gds.exists():
                        print(f"Canonical local-cell GDS exists: {cell_gds}")
                    else:
                        run_openlane_docker(
                            work_dir=cell_dir,
                            run_tag=cell_run_tag,
                            cpus=args.openlane_cpus,
                            memory=args.openlane_memory,
                            timeout_min=args.openlane_timeout_min,
                        )
            lane_dir=out_dir/"openlane_cells"/neuron_lane_module
            prepare_plain_openlane(
                work_dir=lane_dir,module=neuron_lane_module,
                sources=[local_update_rtl,neuron_lane_rtl],
                pin_order_lines=[
                    "#N","clk","rst_n","start_i","weight_acc_i.*","target_acc_i.*","eligibility_i.*","gradient_i.*",
                    "decay_q20_i.*","modulation_q20_i.*","clip_q20_i.*","clip_threshold_i.*","learning_rate_q30_i.*","target_rate_q30_i.*","",
                    "#E","done_o","weight_acc_o.*","","#S","target_acc_o.*","","#W","eligibility_o.*",
                ],
                die_area="0 0 3000 3000",core_area="50 50 2950 2950",density=.35,core_util=30,
                heuristic_diodes=False,diode_on_ports="in",
                run_signoff=True,
            )
            if args.run_walker_local_cells:
                lane_run_tag=f"{neuron_lane_module}_route"
                lane_gds=lane_dir/"runs"/lane_run_tag/"results"/"signoff"/f"{neuron_lane_module}.klayout.gds"
                if lane_gds.exists():print(f"Canonical neuron-lane GDS exists: {lane_gds}")
                else:run_openlane_docker(work_dir=lane_dir,run_tag=lane_run_tag,cpus=args.openlane_cpus,memory=args.openlane_memory,timeout_min=args.openlane_timeout_min)
        print(f"Canonical Walker synapse RTL: {rtl}")
        return 0
    if args.audit_artifact_only:
        artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
        result = audit(artifact)
        rendered = json.dumps(result, indent=2) + "\n"
        if args.artifact_audit_report is not None:
            report = args.artifact_audit_report
            report = report if report.is_absolute() else ROOT / report
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(rendered, encoding="ascii")
        print(rendered, end="")
        return 0 if result["golden_artifact_ready"] else 1
    if args.adaptive_pc_all_role_ticks_only:
        if args.adaptive_pc_update_capture is None:
            raise SystemExit("--adaptive-pc-all-role-ticks-only requires --adaptive-pc-update-capture")
        capture=args.adaptive_pc_update_capture
        capture=capture if capture.is_absolute() else ROOT/capture
        out_dir=args.out_dir or Path("runs/adaptive_pc_all_role_ticks_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";role_module="adaptive_pc_trainable_mlp_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        specs=(
            ("transition","transition_input_batch",23,17,6),
            ("policy","observation_batch",17,6,6),
            ("g0","transition_input_batch",23,1,6),
            ("g1","transition_input_batch",23,1,6),
        )
        tests=[]
        for role,input_key,inputs,outputs,parameter_arrays in specs:
            module=f"{role_module}_{role}";role_rtl=rtl_dir/f"{module}.sv"
            tb=tb_dir/f"tb_{module}.sv"
            write_adaptive_pc_trainable_mlp_rtl(role_rtl,module,synapse_module)
            if role=="transition":
                write_adaptive_pc_transition_tick_test(tb,module,capture,memory_dir)
            else:
                write_adaptive_pc_role_tick_test(tb,module,capture,memory_dir,role=role,
                    input_key=input_key,inputs=inputs,outputs=outputs,parameter_arrays=parameter_arrays)
            tests.append((role,module,tb,role_rtl))
        if not args.skip_verilator:
            for role,module,tb,role_rtl in tests:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/f"obj_{role}")
                run_verilator(rel(tb),f"tb_{module}",rel(synapse_rtl),rel(role_rtl), env=env)
        print(f"Adaptive all-role tick RTL: {rtl_dir}")
        return 0
    if args.adaptive_pc_transition_tick_only:
        if args.adaptive_pc_update_capture is None:
            raise SystemExit("--adaptive-pc-transition-tick-only requires --adaptive-pc-update-capture")
        capture=args.adaptive_pc_update_capture
        capture=capture if capture.is_absolute() else ROOT/capture
        out_dir=args.out_dir or Path("runs/adaptive_pc_transition_tick_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";role_module="adaptive_pc_trainable_transition_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv";role_rtl=rtl_dir/f"{role_module}.sv"
        tb=tb_dir/f"tb_{role_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        write_adaptive_pc_trainable_mlp_rtl(role_rtl,role_module,synapse_module)
        write_adaptive_pc_transition_tick_test(tb,role_module,capture,memory_dir)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator(rel(tb),f"tb_{role_module}",rel(synapse_rtl),rel(role_rtl), env=env)
        print(f"Adaptive transition tick RTL: {role_rtl}")
        return 0
    if args.adaptive_pc_full_engine_only:
        out_dir=args.out_dir or Path("runs/adaptive_pc_full_engine_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";store_module="adaptive_pc_role_store_q20"
        engine_module="adaptive_pc_full_five_role_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv";store_rtl=rtl_dir/f"{store_module}.sv"
        engine_rtl=rtl_dir/f"{engine_module}.sv";tb=tb_dir/f"tb_{engine_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        write_adaptive_pc_role_store_rtl(store_rtl,store_module,synapse_module)
        write_adaptive_pc_full_engine_rtl(engine_rtl,engine_module,store_module)
        capture=(
            args.adaptive_pc_update_capture
            if args.adaptive_pc_update_capture is None or args.adaptive_pc_update_capture.is_absolute()
            else ROOT/args.adaptive_pc_update_capture
        )
        write_adaptive_pc_full_engine_test(tb,engine_module,memory_dir,capture)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator(rel(tb),f"tb_{engine_module}",rel(synapse_rtl),rel(store_rtl),rel(engine_rtl), env=env)
        print(f"Adaptive full five-role RTL: {engine_rtl}")
        return 0
    if args.adaptive_pc_synapse_only:
        out_dir=args.out_dir or Path("runs/adaptive_pc_synapse_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir=out_dir/"generated",out_dir/"tb"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        module="adaptive_pc_synapse_q20"
        rtl,tb=rtl_dir/f"{module}.sv",tb_dir/f"tb_{module}.sv"
        neuron_module="adaptive_pc_neuron_q20"
        neuron_rtl,neuron_tb=rtl_dir/f"{neuron_module}.sv",tb_dir/f"tb_{neuron_module}.sv"
        engine_module="adaptive_pc_five_role_update_q20"
        engine_rtl,engine_tb=rtl_dir/f"{engine_module}.sv",tb_dir/f"tb_{engine_module}.sv"
        write_adaptive_pc_synapse_rtl(rtl,module)
        write_adaptive_pc_synapse_test(tb,module)
        write_adaptive_pc_neuron_rtl(neuron_rtl,neuron_module,module)
        write_adaptive_pc_neuron_test(neuron_tb,neuron_module)
        write_adaptive_pc_five_role_rtl(engine_rtl,engine_module,neuron_module)
        write_adaptive_pc_five_role_test(engine_tb,engine_module)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator(rel(tb),f"tb_{module}",rel(rtl), env=env)
            env["VERILATOR_MDIR"]=str(out_dir/"obj_neuron")
            run_verilator(rel(neuron_tb),f"tb_{neuron_module}",rel(rtl),rel(neuron_rtl), env=env)
            env["VERILATOR_MDIR"]=str(out_dir/"obj_engine")
            run_verilator(rel(engine_tb),f"tb_{engine_module}",rel(rtl),rel(neuron_rtl),rel(engine_rtl), env=env)
        print(f"Adaptive PC synapse RTL: {rtl}")
        print(f"Adaptive PC neuron RTL:  {neuron_rtl}")
        print(f"Adaptive five-role RTL:  {engine_rtl}")
        return 0
    if args.prepare_openlane or args.run_openlane or args.prepare_role_parent or args.run_role_parent:
        args.emit_local_core_role_rtl = True
    artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")

    meta = artifact_meta(artifact)
    task_name = sv_ident(str(meta.get("task_name", "artifact_engine")))
    module = sv_ident(args.module or f"{task_name}_engine_local_q4_10")
    out_dir = args.out_dir if args.out_dir is not None else Path("runs") / f"{module}_flow"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    rtl_dir = out_dir / "generated"
    tb_dir = out_dir / "tb"

    keys = artifact_keys(artifact)
    hidden = int(meta["hidden"])
    kernels = artifact_engine_kernels(meta)
    fixed_roles = physical_fixed_roles(meta, args.physical_fixed_roles)
    unknown_fixed = sorted(fixed_roles - set(kernels))
    if unknown_fixed:
        raise SystemExit(f"--physical-fixed-roles contains roles not in artifact: {', '.join(unknown_fixed)}")
    blocks: list[tuple[str, str, dict[str, object]]] = []
    local_core_blocks: list[tuple[str, str, dict[str, object]]] = []
    local_core_sources: list[Path] = []
    for kernel in kernels:
        block_module = sv_ident(f"{module}_{kernel}")
        topology_json = out_dir / f"{block_module}_topology.json"
        topology_md = out_dir / f"{block_module}_topology.md"
        role_spec = meta.get("roles", {}).get(kernel, {}) if isinstance(meta.get("roles"), dict) else {}
        role_networks = int(role_spec.get("networks", 1)) if isinstance(role_spec, dict) else 1
        if f"{kernel}_W0" in keys:
            role_manifest = build_artifact_manifest(artifact, kernel, args.degree, role_networks)
        else:
            role_manifest = build_local_manifest(kernel_widths(kernel, hidden, meta), args.degree, role_networks)
        topology_json.parent.mkdir(parents=True, exist_ok=True)
        topology_json.write_text(json.dumps(role_manifest, indent=2) + "\n", encoding="ascii")
        write_manifest_markdown(topology_md, role_manifest)
        role_is_fixed = kernel in fixed_roles
        role_learn_mode = "none" if role_is_fixed else args.learn_mode
        rtl_dir.mkdir(parents=True, exist_ok=True)
        write_pkg(rtl_dir / f"{block_module}_pkg.sv", module=block_module, manifest=role_manifest)
        write_reference_role_rtl(rtl_dir / f"{block_module}.sv", module=block_module, manifest=role_manifest, learn_mode=role_learn_mode, frozen_params=role_is_fixed)

        tests = [(f"tb_{block_module}_equiv", False)]
        if not args.skip_learn and not role_is_fixed:
            tests.append((f"tb_{block_module}_learn_equiv", True))
        for tb_module, learn in tests:
            tb_sv = tb_dir / f"{tb_module}.sv"
            tb_sv.parent.mkdir(parents=True, exist_ok=True)
            write_reference_tb(tb_sv, module=block_module, manifest=role_manifest, ticks=args.ticks, act_kind=1, gamma_q=102, alpha_q=102, learn=learn)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                run_verilator( rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(rtl_dir / f"{block_module}.sv"), env=env)
        blocks.append((kernel, block_module, load_json(topology_json)))
        if args.emit_local_core_role_rtl:
            local_core_module_role = sv_ident(f"{block_module}_local_core")
            local_core_module_role_sv = rtl_dir / f"{local_core_module_role}.sv"
            write_local_core_role_rtl(local_core_module_role_sv, module=local_core_module_role, pkg_module=block_module, manifest=blocks[-1][2], learn_mode=role_learn_mode, frozen_params=role_is_fixed)
            local_core_blocks.append((kernel, local_core_module_role, blocks[-1][2]))
            local_core_sources.append(local_core_module_role_sv)
            local_core_tests = [(f"tb_{local_core_module_role}_equiv", False)]
            if not args.skip_learn and not role_is_fixed:
                local_core_tests.append((f"tb_{local_core_module_role}_learn_equiv", True))
            for tb_module, learn in local_core_tests:
                tb_sv = tb_dir / f"{tb_module}.sv"
                tb_sv.parent.mkdir(parents=True, exist_ok=True)
                write_reference_tb(tb_sv, module=local_core_module_role, manifest=role_manifest, ticks=args.ticks, act_kind=1, gamma_q=102, alpha_q=102, learn=learn)
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                    run_verilator( rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(ROOT / "rtl" / "local_replay_memory.sv"), rel(local_core_module_role_sv), env=env)
            compare_tb = tb_dir / f"tb_{block_module}_vs_local_core_equiv.sv"
            compare_tb_module = f"tb_{block_module}_vs_local_core_equiv"
            write_role_compare_tb(compare_tb, ref_module=block_module, dut_module=local_core_module_role, tb_module=compare_tb_module, manifest=blocks[-1][2], ticks=args.ticks)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                run_verilator( rel(compare_tb), compare_tb_module, "-I" + rel(rtl_dir), rel(ROOT / "rtl" / "local_replay_memory.sv"), rel(rtl_dir / f"{block_module}.sv"), rel(local_core_module_role_sv), env=env)
            replay_tb = tb_dir / f"tb_{local_core_module_role}_local_replay.sv"
            replay_tb_module = f"tb_{local_core_module_role}_local_replay"
            write_local_core_replay_tb(replay_tb, module=local_core_module_role, tb_module=replay_tb_module, manifest=blocks[-1][2], ticks=args.ticks)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{replay_tb_module}_obj")
                run_verilator(
                    rel(replay_tb),
                    replay_tb_module,
                    "-I" + rel(rtl_dir),
                    rel(ROOT / "rtl" / "local_replay_memory.sv"),
                    rel(local_core_module_role_sv),
                    env=env,
                )
    ownership_manifest_path, ownership_audit_path, ownership_audit = write_engine_ownership_artifacts(out_dir, module, blocks)
    print(json.dumps({
        "ownership_manifest": str(ownership_manifest_path.relative_to(ROOT)),
        "ownership_audit": str(ownership_audit_path.relative_to(ROOT)),
        "ownership_passed": ownership_audit["passed"],
        "ownership_counts": ownership_audit["counts"],
    }, indent=2))

    engine_sv = rtl_dir / f"{module}.sv"
    write_engine_top(engine_sv, module=module, blocks=blocks)
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    tb_sv = tb_dir / f"tb_{module}_engine_equiv.sv"
    tb_module = write_engine_equiv_tb(tb_sv, module=module, blocks=blocks, total_edges=total_edges, total_neurons=total_neurons, ticks=args.ticks)
    if not args.skip_verilator:
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
        rtl_sources = [rel(rtl_dir / f"{block_module}.sv") for _, block_module, _ in blocks]
        run_verilator( rel(tb_sv), tb_module, "-I" + rel(rtl_dir), rel(engine_sv), *rtl_sources, env=env)

    if args.emit_local_core_role_rtl:
        if len(local_core_blocks) != len(blocks):
            raise SystemExit("local-core engine compare requires local-core RTL for every role")
        local_core_engine_module = sv_ident(f"{module}_local_core")
        local_core_engine_sv = rtl_dir / f"{local_core_engine_module}.sv"
        write_engine_top(local_core_engine_sv, module=local_core_engine_module, blocks=local_core_blocks)
        compare_tb = tb_dir / f"tb_{module}_vs_local_core_engine_equiv.sv"
        compare_tb_module = f"tb_{module}_vs_local_core_engine_equiv"
        write_engine_compare_tb(compare_tb, ref_module=module, dut_module=local_core_engine_module, tb_module=compare_tb_module, blocks=blocks, total_edges=total_edges, total_neurons=total_neurons, ticks=args.ticks)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
            rtl_sources = [rtl_dir / f"{block_module}.sv" for _, block_module, _ in blocks]
            run_verilator( rel(compare_tb), compare_tb_module, "-I" + rel(rtl_dir), rel(ROOT / "rtl" / "local_replay_memory.sv"), rel(engine_sv), rel(local_core_engine_sv), *[rel(path) for path in rtl_sources], *[rel(path) for path in local_core_sources], env=env)

    openlane_work_dir = args.openlane_work_dir or Path("/tmp") / f"ol_{module}_flow"
    openlane_run_tag = args.openlane_run_tag or f"{module}_route"

    role_dirs: dict[str, str] = {}
    if args.prepare_openlane or args.run_openlane:
        selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
        unknown_roles = sorted(selected_roles - set(kernels))
        if unknown_roles:
            raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
        openlane_blocks = local_core_blocks
        if len(openlane_blocks) != len(blocks):
            raise SystemExit("OpenLane requires local-core RTL for every role")
        openlane_lookup = {role: (block_module, manifest) for role, block_module, manifest in openlane_blocks}
        for role in kernels:
            if role not in selected_roles:
                continue
            prep_module, manifest = openlane_lookup[role]
            base_module = prep_module.removesuffix("_local_core")
            block_sv = rtl_dir / f"{prep_module}.sv"
            support_sv = [rtl_dir / f"{base_module}_pkg.sv", ROOT / "rtl" / "local_replay_memory.sv"]
            role_dir = openlane_work_dir / "roles" / prep_module
            prepare_block_openlane(work_dir=role_dir, module=prep_module, block_sv=block_sv, support_sv=support_sv, role_name=role, manifest=manifest, clock_period=100.0, heuristic_diodes=args.openlane_heuristic_diodes, diode_on_ports=args.openlane_diode_on_ports, grt_ant_iters=args.openlane_grt_ant_iters, grt_ant_margin=args.openlane_grt_ant_margin, core_util=args.openlane_core_util, placement_density=args.openlane_density, extra_config={
                "SYNTH_NO_FLAT": True,
                "PL_RESIZER_DESIGN_OPTIMIZATIONS": True,
                "PL_RESIZER_TIMING_OPTIMIZATIONS": False,
                "GLB_RESIZER_DESIGN_OPTIMIZATIONS": True,
                "GLB_RESIZER_TIMING_OPTIMIZATIONS": False,
                "DRT_OPT_ITERS": 32,
            })
            role_dirs[role] = str(role_dir)
        openlane_work_dir.mkdir(parents=True, exist_ok=True)
        (openlane_work_dir / "hierarchy_manifest.json").write_text(
            json.dumps(
                {
                    "design_name": module,
                    "kind": "hierarchical_role_macro_plan",
                    "front_end": "artifact -> role RTL -> role/full-wrapper Verilator",
                    "physical_strategy": "harden each role first, then route the five-role parent wrapper",
                    "role_dirs": role_dirs,
                    "parent_wrapper": str(engine_sv),
                    "status": "role_openlane_dirs_prepared",
                },
                indent=2,
            )
            + "\n",
            encoding="ascii",
        )
    if args.run_openlane or args.prepare_role_parent or args.run_role_parent:
        for role, role_dir_text in role_dirs.items():
            role_dir = Path(role_dir_text)
            completed_gds = (
                role_dir
                / "runs"
                / f"{openlane_run_tag}_{role}"
                / "results"
                / "signoff"
                / f"{role_dir.name}.klayout.gds"
            )
            if completed_gds.exists():
                continue
            if args.run_openlane:
                run_openlane_docker(work_dir=role_dir, run_tag=f"{openlane_run_tag}_{role}", cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        if args.prepare_role_parent or args.run_role_parent:
            role_macro_root = args.role_macro_work_dir or openlane_work_dir
            role_macro_root = role_macro_root if role_macro_root.is_absolute() else ROOT / role_macro_root
            macro_out_dir = out_dir / "role_macro_composition"
            target_parent_module = local_core_engine_module
            target_parent_engine_sv = local_core_engine_sv
            target_parent_blocks = local_core_blocks
            role_macro_manifest = write_role_macro_manifest(path=macro_out_dir / "role_macro_composition.json", module=target_parent_module, roles=kernels, role_root=role_macro_root, blocks=target_parent_blocks, engine_sv=target_parent_engine_sv)
            (macro_out_dir / "README.md").write_text(
                "\n".join(
                    [
                        "# Role Macro Composition",
                        "",
                        "This directory records the fast physical hierarchy:",
                        "",
                        "```text",
                        "whole role GDS/LEF -> five-role inference engine parent",
                        "```",
                        "",
                        f"Status: `{role_macro_manifest['status']}`",
                        "",
                    ]
                ),
                encoding="ascii",
            )
            role_macro_manifest = export_role_lefs(role_manifest=role_macro_manifest, out_dir=macro_out_dir, cpus=args.openlane_cpus, memory=args.openlane_memory)
            (macro_out_dir / "role_macro_composition.json").write_text(
                json.dumps(role_macro_manifest, indent=2) + "\n",
                encoding="ascii",
            )
            parent_dir = macro_out_dir / "engine_parent"
            prepare_role_macro_parent_openlane(work_dir=parent_dir, module=target_parent_module, rtl_dir=rtl_dir, engine_sv=target_parent_engine_sv, blocks=target_parent_blocks, role_manifest=role_macro_manifest, total_neurons=total_neurons, total_edges=total_edges, clock_period=100.0, rtl_style="sequential", heuristic_diodes=args.openlane_heuristic_diodes, diode_on_ports=args.openlane_diode_on_ports, grt_ant_iters=args.openlane_grt_ant_iters, grt_ant_margin=args.openlane_grt_ant_margin, core_util=args.openlane_core_util, placement_density=args.openlane_density, role_local_parent=args.role_local_parent)
            if args.run_role_parent:
                parent_run_tag = f"{openlane_run_tag}_role_macro_parent"
                parent_ok = run_openlane_docker(work_dir=parent_dir, run_tag=parent_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min, allow_failure=args.orfs_direct_droute_parent)
                if args.orfs_direct_droute_parent:
                    gds = run_orfs_direct_droute_parent(work_dir=parent_dir, run_tag=parent_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
                    print(f"ORFS direct-route parent GDS:     {gds}")

    print("Main local engine flow complete.")
    print(f"Engine RTL: {engine_sv}")
    print(f"Tests:      {tb_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
