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
  03_rtl/tb/tb_local_neighbor_k8_chain4_degree4_q4_10.sv \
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
python3 02_scripts/equiv_tb.py \
  --topology-json runs/local_neighbor_k8_chain4_degree4_topology.json \
  --module local_neighbor_k8_chain4_degree4_q4_10 \
  --out-sv 03_rtl/tb/tb_local_neighbor_k8_chain4_degree4_q4_10_equiv.sv \
  --ticks 3

VERILATOR_MDIR=obj_dir ./02_scripts/run_test.sh \
  03_rtl/tb/tb_local_neighbor_k8_chain4_degree4_q4_10_equiv.sv \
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
python3 02_scripts/equiv_tb.py \
  --topology-json runs/local_neighbor_k8_chain4_degree4_topology.json \
  --module local_neighbor_k8_chain4_degree4_q4_10 \
  --out-sv 03_rtl/tb/tb_local_neighbor_k8_chain4_degree4_q4_10_learn_equiv.sv \
  --ticks 3 \
  --learn

VERILATOR_MDIR=obj_dir ./02_scripts/run_test.sh \
  03_rtl/tb/tb_local_neighbor_k8_chain4_degree4_q4_10_learn_equiv.sv \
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
  03_rtl/tb/tb_pc_tile_q4_10_smoke.sv \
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
  03_rtl/tb/tb_pc_tile_q4_10_dynamics.sv \
  tb_pc_tile_q4_10_dynamics \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/pc_tile_q4_10.sv
```

Expected result includes evolving state/action and nonzero internal
`back_vec` storage:

```text
PASS tb_pc_tile_q4_10_dynamics
```

Current generated local-neighbor RTL lives in:

```text
03_rtl/generated_local_neighbor/
```

Generate/check it with the flattened scripts:

```sh
python3 02_scripts/topology.py
python3 02_scripts/generic_rtl.py
python3 02_scripts/equiv_tb.py
```

The current executable RTL checks are:

```text
03_rtl/tb/tb_local_neighbor_k8_chain4_degree4_q4_10_equiv.sv
03_rtl/tb/tb_local_neighbor_k8_chain4_degree4_q4_10_learn_equiv.sv
```
