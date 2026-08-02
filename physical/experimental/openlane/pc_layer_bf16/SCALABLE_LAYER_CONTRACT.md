# Scalable BF16 PC Layer Contract

This is the architecture contract for the next CartPole/tapeout path. It keeps
the predictive-coding engine semantics while removing the physical scaling
failure caused by exposing every layer state and matrix signal as a giant
parallel parent-level bus.

## Goal

Build a BF16 predictive-coding layer macro that can be tiled into larger
networks without making top-level routing grow as an all-to-all wire problem.

The contract must preserve:

- BF16 predictive-coding tick equations.
- Mutable weights and bias state inside the layer.
- Online learning ticks with nonzero `alpha`.
- Query/inference ticks with `alpha=0`.
- Top and bottom boundary clamps.
- Replay compatibility with `cartpole_online_ops.npz` through the BF16 probe.

The contract must not preserve the old full-interface pin shape. The old
parallel ports are a debug/build artifact, not the scalable architecture.

## Non-Goals

These are explicitly not acceptable architecture fixes:

- Frozen-weight inference-only CartPole.
- Pruning backward/update data paths to make routing easier.
- Reverting to the float32/HardFloat path.
- Requiring a parent macro to own or route every weight, error, and state bit.
- Making layer-to-layer traffic depend on full flattened matrix dumps.

## Layer Role

A layer owns its local physical state:

- neuron activity/state `x_i`
- prediction error `eps_i`
- local mutable weights `theta[i][j]`
- bias state
- local update sequencing

The parent owns orchestration:

- operation command
- tick count
- boundary clamp selection
- stream ingress/egress
- global done/busy
- optional debug readback

The parent does not own internal layer matrices.

## External Interface

Use a bounded-width command/data interface. A 32-bit lane is the first target
because it matches the existing `serial32` precedent in the hardened `{3,3,3}`
flow and carries one FP32-compatible BF16-expanded value per beat.

Initial RTL seed: `03_rtl/pc_layer_bf16_stream_adapter.sv`.
Initial equivalence bench:
`03_rtl/tb/neuralcomputer/tb_bf16_stream_adapter_equiv.sv`.
Initial sequence bench:
`03_rtl/tb/neuralcomputer/tb_bf16_stream_adapter_sequence.sv`.
CartPole shape sweep:
`03_rtl/tb/neuralcomputer/tb_bf16_stream_adapter_cartpole_shapes.sv`.
First three-layer CartPole stream parent:
`03_rtl/cartpole_bf16_stream_network.sv`.
Parent equivalence bench:
`03_rtl/tb/online/tb_cartpole_bf16_stream_network_equiv.sv`.

Required control:

```verilog
input  wire        clk
input  wire        rst_n
input  wire        cmd_valid_i
output wire        cmd_ready_o
input  wire [3:0]  cmd_op_i
input  wire [15:0] cmd_ticks_i
input  wire        cmd_reset_state_i
input  wire        cmd_clamp_top_i
input  wire        cmd_clamp_bottom_i
input  wire [31:0] cmd_alpha_ieee_i
input  wire [31:0] cmd_gamma_ieee_i
output wire        busy_o
output wire        done_o
```

Required inbound stream:

```verilog
input  wire        in_valid_i
output wire        in_ready_o
input  wire [3:0]  in_kind_i
input  wire [15:0] in_index_i
input  wire [31:0] in_data_ieee_i
```

Required outbound stream:

```verilog
output wire        out_valid_o
input  wire        out_ready_i
output wire [3:0]  out_kind_o
output wire [15:0] out_index_o
output wire [31:0] out_data_ieee_o
```

Optional debug/readback:

```verilog
input  wire        dbg_valid_i
output wire        dbg_ready_o
input  wire [3:0]  dbg_kind_i
input  wire [15:0] dbg_index_i
output wire        dbg_resp_valid_o
input  wire        dbg_resp_ready_i
output wire [31:0] dbg_resp_data_ieee_o
```

The first implementation may use one 32-bit lane. Later versions may raise lane
count with a parameter, but top-level port width must be bounded by lane count,
not by `K*N`, `N*M`, or network depth.

## Packet Kinds

The packet kind field is semantic, not physical wiring. Initial required kinds:

| Kind | Direction | Meaning |
| --- | --- | --- |
| `0` | input | top/bottom clamp observation value |
| `1` | input | upstream activity value from adjacent layer |
| `2` | input | downstream back/error value from adjacent layer |
| `3` | output | local activity/state value for adjacent layer |
| `4` | output | back/error contribution for adjacent layer |
| `5` | debug | local state readback |
| `6` | debug | local weight readback |

Indices are local to the packet kind. For example, activity indices range over
`0..K-1`; back/error indices range over the receiving layer's expected fanout.

## Command Semantics

`cmd_valid_i && cmd_ready_o` captures one operation. The layer must then:

1. Accept all required inbound stream values for the operation.
2. Execute `cmd_ticks_i` predictive-coding ticks using the captured clamp/rate
   controls.
3. Update local mutable weights when `cmd_alpha_ieee_i` is nonzero.
4. Emit required output stream packets.
5. Pulse `done_o` after the final output packet is accepted.

`cmd_reset_state_i` clears activity/error accumulators but must not erase
learned weights unless a later explicit weight-reset command is added.

## Parent Network Contract

The parent CartPole chip is a scheduler plus streams:

- load top observation packets into the top layer
- optionally load bottom clamp packets into the bottom layer
- issue query/learn command sequences
- move activity packets from layer `L+1` to layer `L`
- move back/error packets from layer `L-1` to layer `L`
- read the bottom layer activity packets as action logits or value outputs

The parent may buffer packets in small FIFOs/register files. It must not expose
or route full flattened matrices across the chip boundary.

## Equivalence Gate

A scalable layer/network is behavior-faithful only when all of these pass:

- Python BF16 probe vs `runs/cartpole_online_ops/cartpole_online_ops.npz`.
- Scalable RTL op replay vs Python BF16 probe.
- Scalable RTL op replay vs existing BF16 chip-wrapper trace within the same
  tolerance used by `value_ops_chip_bf16_compare.md`.
- Query and learn operations both covered; nonzero-alpha learning must be in
  the trace.
- Debug readback, if enabled, shows weight/state mutation after learn ticks.

Current reference numbers:

- BF16 probe max abs vs artifact: `0.006029226191153647`.
- BF16 chip-wrapper max abs vs BF16 probe: `0.0390625` at tolerance `0.05`.

Current adapter smoke:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_bf16_stream_adapter_equiv.sv \
  tb_bf16_stream_adapter_equiv \
  03_rtl/bf16_arith.sv \
  03_rtl/nc_neuralcomputer_bf16.sv \
  03_rtl/pc_layer_bf16_stream_adapter.sv
```

Expected result:

```text
PASS tb_bf16_stream_adapter_equiv x_packets=2 back_packets=6
```

Run the multi-command sequence gate:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_bf16_stream_adapter_sequence.sv \
  tb_bf16_stream_adapter_sequence \
  03_rtl/bf16_arith.sv \
  03_rtl/nc_neuralcomputer_bf16.sv \
  03_rtl/pc_layer_bf16_stream_adapter.sv
```

Expected result:

```text
PASS_STEP query_2tick x0=3f000000 x1=be800000 packets=2/6
PASS_STEP learn_3tick x0=3e9a0000 x1=bf000000 packets=2/6
PASS_STEP query_after_learn x0=3f000000 x1=be800000 packets=2/6
PASS tb_bf16_stream_adapter_sequence
```

Run the CartPole layer-shape sweep:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_bf16_stream_adapter_cartpole_shapes.sv \
  tb_bf16_stream_adapter_cartpole_shapes \
  03_rtl/bf16_arith.sv \
  03_rtl/nc_neuralcomputer_bf16.sv \
  03_rtl/pc_layer_bf16_stream_adapter.sv
```

Expected result:

```text
PASS_SHAPE case=0 K=2 N=8 M=1 x_packets=2 back_packets=16
PASS_SHAPE case=1 K=8 N=4 M=2 x_packets=8 back_packets=32
PASS_SHAPE case=2 K=4 N=8 M=8 x_packets=4 back_packets=32
PASS tb_bf16_stream_adapter_cartpole_shapes
```

Run the three-layer CartPole stream-parent gate:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/online/tb_cartpole_bf16_stream_network_equiv.sv \
  tb_cartpole_bf16_stream_network_equiv \
  03_rtl/bf16_arith.sv \
  03_rtl/nc_neuralcomputer_bf16.sv \
  03_rtl/pc_layer_bf16_stream_adapter.sv \
  03_rtl/cartpole_bf16_stream_network.sv
```

Expected result:

```text
PASS_STEP query_2tick action=3a6000003a600000
PASS_STEP learn_2tick action=be4d00003ecd0000
PASS_STEP query_after_learn action=be3a00003eba0000
PASS tb_cartpole_bf16_stream_network_equiv
```

## Physical Gate

A scalable macro is physically useful only when:

- detailed routing reaches zero TritonRoute violations,
- antenna is repaired or bounded by an explicit waiver policy,
- LVS is checked through the intended DEF/LEF/netgen hard-macro path,
- Magic DRC status is reported separately from router DRC,
- post-route timing gives the actual cycle time used in efficiency estimates,
- post-route power is available for energy per PC tick/update.

## Why This Preserves the Engine

The predictive-coding efficiency argument lives in locality of computation and
learning, not in exporting every internal signal at once. This contract keeps
state and weights physically local to the layer, keeps online mutable learning,
and only changes how adjacent layers exchange values. If the op replay gate
passes, the transport change has preserved the engine semantics.

The expected tradeoff is cycles versus wires: a bounded stream may take more
cycles per PC tick, but should reduce parent-level routing, pin count, and wire
capacitance. The final efficiency claim must therefore be made from measured
post-route energy per operation, not from routing success alone.
