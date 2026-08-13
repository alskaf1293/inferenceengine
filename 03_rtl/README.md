# RTL Status Notes

## Local-Neighbor Q4.10 Branch

The local-neighbor branch is a new scaling path and does not replace the
current routed K8-chain physical baseline. The branch starts from an explicit
topology manifest:

```text
runs/local_neighbor_k8_chain4_degree4_topology.json
```

Generated RTL:

```text
03_rtl/generated_local_neighbor/local_neighbor_k8_chain4_degree4_q4_10_pkg.sv
03_rtl/generated_local_neighbor/local_neighbor_k8_chain4_degree4_q4_10.sv
```

Current generated contract:

- `5` networks
- `4` layers per network
- `8` neurons per layer
- local degree `4`
- `160` logical PC neurons total
- `114 / 192` active adjacent-layer edges per network
- no shared arithmetic/MAC serialization

Lint gate:

```sh
verilator --lint-only -I03_rtl/generated_local_neighbor \
  03_rtl/generated_local_neighbor/local_neighbor_k8_chain4_degree4_q4_10.sv \
  --top-module local_neighbor_k8_chain4_degree4_q4_10
```

Current status: lint-clean nonlinear local-neighbor Q4.10 PC tick RTL. The
module computes prediction with `phi(x)`, prediction error, backward error
accumulation with `phi_prime(x)`, state update, and optional weight/bias update
over the generated edge lists. The default generated activation is ReLU
(`ACT_KIND=1`), matching the existing Q4.10 core convention.

Observability rule: trace checks use testbench hierarchical reads of internal
arrays such as `dut.x_state_q` and `dut.eps_q`. Debug observability is not
exported as physical RTL ports.

Smoke gate:

```sh
VERILATOR_MDIR=obj_dir ./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_local_neighbor_k8_chain4_degree4_q4_10.sv \
  tb_local_neighbor_k8_chain4_degree4_q4_10 \
  -I03_rtl/generated_local_neighbor \
  03_rtl/generated_local_neighbor/local_neighbor_k8_chain4_degree4_q4_10.sv
```

Expected result:

```text
PASS tb_local_neighbor_k8_chain4_degree4_q4_10
```

Python-vs-RTL equivalence gate:

```sh
physical/experimental/openlane/pc_k8_layer_chain_q4_10/scripts/generate_local_neighbor_equiv_tb.py \
  --topology-json runs/local_neighbor_k8_chain4_degree4_topology.json \
  --module local_neighbor_k8_chain4_degree4_q4_10 \
  --out-sv 03_rtl/tb/neuralcomputer/tb_local_neighbor_k8_chain4_degree4_q4_10_equiv.sv \
  --ticks 3

VERILATOR_MDIR=obj_dir ./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_local_neighbor_k8_chain4_degree4_q4_10_equiv.sv \
  tb_local_neighbor_k8_chain4_degree4_q4_10_equiv \
  -I03_rtl/generated_local_neighbor \
  03_rtl/generated_local_neighbor/local_neighbor_k8_chain4_degree4_q4_10.sv
```

Expected result:

```text
PASS tb_local_neighbor_k8_chain4_degree4_q4_10_equiv
```

Learning-enabled Python-vs-RTL equivalence gate:

```sh
physical/experimental/openlane/pc_k8_layer_chain_q4_10/scripts/generate_local_neighbor_equiv_tb.py \
  --topology-json runs/local_neighbor_k8_chain4_degree4_topology.json \
  --module local_neighbor_k8_chain4_degree4_q4_10 \
  --out-sv 03_rtl/tb/neuralcomputer/tb_local_neighbor_k8_chain4_degree4_q4_10_learn_equiv.sv \
  --ticks 3 \
  --learn

VERILATOR_MDIR=obj_dir ./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_local_neighbor_k8_chain4_degree4_q4_10_learn_equiv.sv \
  tb_local_neighbor_k8_chain4_degree4_q4_10_learn_equiv \
  -I03_rtl/generated_local_neighbor \
  03_rtl/generated_local_neighbor/local_neighbor_k8_chain4_degree4_q4_10.sv
```

Expected result:

```text
PASS tb_local_neighbor_k8_chain4_degree4_q4_10_learn_equiv
```

The learning bench checks `x_state_q`, `eps_q`, `bias_q`, and `weight_q` against
the Python Q4.10 reference using hierarchical testbench reads. No trace/debug
ports are added to the physical RTL interface.

Next step: create the first OpenLane target for this local-neighbor RTL branch.

## Q4.10 Autonomous PC Tile

`pc_tile_q4_10.sv` is the active RTL path for the scalable/local PC tile
architecture. The old float32/HardFloat RTL path has been retired; the
remaining active neural core is the Q4.10 fixed-point family.

The point of this module is to move the physical boundary up from one exposed
neuron to one local tile:

- `x` state is held in tile-local storage.
- external/backward input lanes are sampled into tile-local storage.
- existing Q4.10 neuron cores run under an autonomous scheduler when
  `enable_i` is asserted.
- per-neuron `back_vec` stays internal to the tile; it is not exported as a
  top-level tile port.
- the tile accumulates the per-neuron backward vectors into local storage for
  later tile-to-tile or layer-local use.
- initial weights are compile-time tile parameters, so a generator can bake in
  trained Q4.10 weights without exposing live weight buses at the tile boundary.

This is not pursuing a dense all-to-all neural network. The current architecture
target is a sparse adjacent-layer PC graph: each neuron in layer `l` connects to
its closest `N` neighbors in layer `l-1` and closest `M` neighbors in layer
`l+1`. The active wide-lane physical evidence is the Q4.10 `N=64,M=64` route
probe, so the design direction is bounded local fan-in/fan-out rather than
dense matrix exposure. The current tile still instantiates existing compact
Q4.10 neuron cores, so it proves the new boundary/scheduler shape before
replacing the internals with a more local tile-native implementation.

Current smoke test:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv \
  tb_pc_tile_q4_10_smoke \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/pc_tile_q4_10.sv
```

Expected result:

```text
PASS tb_pc_tile_q4_10_smoke
```

Current autonomous dynamics test:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_dynamics.sv \
  tb_pc_tile_q4_10_dynamics \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/pc_tile_q4_10.sv
```

Expected result includes evolving state/action and nonzero internal
`back_vec` storage:

```text
PASS tb_pc_tile_q4_10_dynamics
```

Current sparse-network generation gate:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_network_q4_10.py \
  --widths 4,100,100,10 \
  --max-fanin 64 \
  --max-fanout 64 \
  --module cartpole_sparse_4_100_100_10_q4_10
```

Generated topology outputs:

- `generated/cartpole_sparse_4_100_100_10_q4_10_pkg.sv`
- `generated/cartpole_sparse_4_100_100_10_q4_10_topology.json`

Validation:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_cartpole_sparse_topology_pkg.sv \
  tb_cartpole_sparse_topology_pkg \
  03_rtl/generated_cartpole/cartpole_sparse_4_100_100_10_q4_10_pkg.sv
```

Expected result:

```text
PASS tb_cartpole_sparse_topology_pkg
```

Structural sparse RTL generated from that package:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_structural_q4_10.py \
  --topology-json 03_rtl/generated_cartpole/cartpole_sparse_4_100_100_10_q4_10_topology.json \
  --out-sv 03_rtl/generated_cartpole/cartpole_sparse_4_100_100_10_q4_10.sv
```

Current generated module:

- `generated/cartpole_sparse_4_100_100_10_q4_10.sv`
- `214` independent Q4.10 neuron lanes
- `6268 / 11400` active sparse edges

Validation:

```sh
verilator --lint-only \
  -Wno-WIDTHEXPAND \
  -Wno-WIDTHTRUNC \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/generated_cartpole/cartpole_sparse_4_100_100_10_q4_10.sv \
  --top-module cartpole_sparse_4_100_100_10_q4_10
```

Result: lint clean.

The generator also emits a small `4->8->8->2`, degree-4 smoke RTL target that
passes `tb_pc_sparse_smoke_q4_10`. The trained `4->100->100->10` sparse module
now bakes exported Q4.10 PC weights into the independent lane initializers, and
the full trained RTL bench checks the exact ten-output visible vector.

Trained sparse RTL is now generated as:

- `generated/cartpole_sparse_4_100_100_10_trained_q4_10.sv`
- `214` independent Q4.10 neuron lanes
- `6268 / 11400` active sparse edges

The weights come from:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/export_sparse_pc_weights_q4_10.py \
  --widths 4,100,100,10 \
  --degree 64 \
  --epochs 3 \
  --train-samples 128 \
  --test-samples 64 \
  --infer-ticks 20 \
  --learn-ticks 5 \
  --query-ticks 40 \
  --out-npz runs/cartpole_sparse_4_100_100_10_q4_10_weights.npz
```

Current trained export final sparse MSE: `0.02529482759173019`.

Full trained RTL validation:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_cartpole_sparse_trained_q4_10.sv \
  tb_cartpole_sparse_trained_q4_10 \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/generated_cartpole/cartpole_sparse_4_100_100_10_trained_q4_10.sv
```

Expected result:

```text
PASS tb_cartpole_sparse_trained_q4_10
```

The bench checks this two-tick output vector:

```text
[4, 15, 17, -19, 6, 6, 2, -5, -15, -13]
```

The full Verilator smoke build is large; the observed build time was about
`233s`. Use lint for frequent structural checks and reserve the full smoke for
meaningful RTL changes.

Current Python-vs-RTL visible trace check:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/trace_sparse_pc_structural_q4_10.py \
  --topology-json 03_rtl/generated_cartpole/cartpole_sparse_4_100_100_10_q4_10_topology.json \
  --weights-npz runs/cartpole_sparse_4_100_100_10_q4_10_weights.npz \
  --ticks 2 \
  --alpha-q 10 \
  --gamma-q 64 \
  --input-q 256,-128,96,48 \
  --expect-output-prefix 4,15,17 \
  --out-json runs/cartpole_sparse_4_100_100_10_q4_10_trace.json
```

Result:

```text
tick 2 output_state_q=[4, 15, 17, -18, 6, 6, 2, -5, -15, -13]
PASS output prefix [4, 15, 17]
```

This matches the visible prefix printed by `tb_cartpole_sparse_trained_q4_10`.
The standalone Python structural trace still differs by one Q4.10 count on
output index `3` (`-18` Python vs `-19` RTL), so the RTL bench is the current
executable truth for exact generated-lane semantics.

## Packetized K8 Boundary Prototype

`pc_k8_packet_wrapper_q4_10.sv` is the first channelized-boundary wrapper for
the DRT/LVS-clean compact-IO K8 hard macro:

```text
pc_layer_q4_10_hardlane_k8_n8_m8_linear_compactio
```

This does not change the PC equations, lower precision, or share lane
arithmetic. The K8 tile internals still see the same local `x_obs_q_flat`,
`x_up_q_flat`, and `back_sum_down_q_flat` buses. The parent-facing boundary is
replaced with 64-bit RX/TX packet lanes carrying load/start/read commands over
multiple cycles, so the physical pin count target is much smaller than the
current 577-pin macro boundary. The cost model is therefore:

```text
local PC work: 3N + M + 4
boundary work: packet transfer cycles for edge/state values
```

Current wrapper smoke:

```sh
VERILATOR_MDIR=obj_dir ./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_pc_k8_packet_wrapper_q4_10.sv \
  tb_pc_k8_packet_wrapper_q4_10 \
  03_rtl/pc_k8_packet_wrapper_q4_10.sv
```

Expected result:

```text
PASS tb_pc_k8_packet_wrapper_q4_10
```

Current tiny packet-parent smoke:

```sh
VERILATOR_MDIR=obj_dir ./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_pc_packet_k8_smoke_4_8_8_2_q4_10.sv \
  tb_pc_packet_k8_smoke_4_8_8_2_q4_10 \
  03_rtl/pc_k8_packet_wrapper_q4_10.sv \
  03_rtl/pc_packet_k8_smoke_4_8_8_2_q4_10.sv
```

Expected result:

```text
PASS tb_pc_packet_k8_smoke_4_8_8_2_q4_10
```

Important physical result:

- `pc_k8_packet_wrapper_q4_10` synthesizes small as wrapper logic:
  `760` cells and `6409.897600 um^2` mapped cell area in the OpenLane probe.
- The bounded wrapper route reached global routing and detailed routing.
- It was stopped during DRT optimization because it still had thousands of
  violations: iteration 0 ended at `4697`, and iteration 1 was still at `3669`
  by 60%.
- Conclusion: a register shim around the compact-IO child macro reduces the
  eventual parent boundary, but it still tries to route many parallel local
  wrapper registers into the child macro pins. That is not the physical
  primitive to repeat.

Fake packet-parent physical probe:

```text
/tmp/ol_pc_packet_k8_smoke_fake/runs/pc_packet_k8_smoke_fake_drt24
```

This route-only probe replaces each `pc_k8_packet_wrapper_q4_10` macro with a
fake `500 x 1200 um`, `163`-pin LEF/Lib abstract and places four of them in the
tiny `4->8->8->2` packet parent. Result:

```text
DRT clean
reports/routing/drt.drc: 0 bytes
```

The run fails later in Magic GDS generation because the fake macro has no real
GDS. That is expected. The useful conclusion is that a parent made from
packet-boundary K8 blocks is routeable when the macro really exposes only the
packet pins. The real implementation must therefore generate the K8 tile with
packet IO as its own top-level boundary, not wrap an already-hardened
compact-IO child macro.

Real packet-IO K8 macro result:

```text
pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio
```

Generated by `generate_q4_10_hard_lane_layer.py --packet-io`, this target
instantiates the same eight independent Q4.10 lane macros but exposes only the
packet boundary at the K8 layer top level. Current OpenLane result:

```text
/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio/runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio_drt24
```

- macro size: `1100 x 6200 um`
- LEF pins: `163`
- TritonRoute DRC: clean, `drt.drc` is `0` bytes
- LVS: clean, `Circuits match uniquely`
- final GDS/LEF/lib/SPICE views generated
- full Magic DRC was stopped during the slow DRC tail

## Generated CartPole Q4.10 Tiles

`02_scripts/tapeout/generate_pc_tile_q4_10.py` emits baked-weight wrappers from
`runs/cartpole_online_ops/cartpole_online_ops.npz`.

Generated value/policy tile wrappers:

- `03_rtl/generated_cartpole/cartpole_value_l0_tile_q4_10.sv`: `K=2,N=8,M=1`
- `03_rtl/generated_cartpole/cartpole_value_l1_tile_q4_10.sv`: `K=8,N=4,M=2`
- `03_rtl/generated_cartpole/cartpole_policy_l0_tile_q4_10.sv`: `K=2,N=8,M=1`
- `03_rtl/generated_cartpole/cartpole_policy_l1_tile_q4_10.sv`: `K=8,N=4,M=2`

These wrappers bake Q4.10 quantized weights and per-neuron biases into tile
parameters. Runtime ports carry sensory/boundary/clamp lanes and debug taps;
they do not expose live weight buses or per-neuron `back_vec` output buses.

Current generated-tile dynamics test:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_cartpole_value_l0_tile_q4_10.sv \
  tb_cartpole_value_l0_tile_q4_10 \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/pc_tile_q4_10.sv \
  03_rtl/generated_cartpole/cartpole_value_l0_tile_q4_10.sv
```

Expected result:

```text
PASS tb_cartpole_value_l0_tile_q4_10
```

All four generated value/policy tile wrappers currently pass `sv2v` lowering
and standalone Verilator lint. The next gate is a Python-vs-RTL trace comparison
for the generated tile schedule.

Current `value_l0` Python-vs-RTL trace:

```sh
02_scripts/tapeout/pc_tile_q4_10_trace.py \
  --kernel value \
  --layer 0 \
  --ticks 5 \
  --out-json runs/cartpole_tile_q4_10_trace/value_l0_trace.json
```

The generated trace matches the RTL bench exactly for `action_q`, `x0`, and
internal `backvec0` across five autonomous tile sweeps.

Current `value_l0` physical result:

```text
/tmp/ol_cartpole_value_l0_tile_q4_10/runs/cartpole_value_l0_tile_q4_10_drt16/results/final/gds/cartpole_value_l0_tile_q4_10.gds
```

The OpenLane run completed with `0` TritonRoute violations. See
`physical/experimental/openlane/pc_tile_q4_10/README.md` for metrics and
remaining antenna/electrical cleanup.
