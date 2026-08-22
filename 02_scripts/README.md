# Scripts

This folder is the bridge layer between Python artifacts, RTL generation,
RTL verification, and physical flow.

## Main Flow

```text
Python .npz artifact
  -> run_local_flow.py
  -> physical/openlane/pc_local_neighbor_q4_10/
```

This is the flow to study first. It keeps locality in the network description
and uses the same manifest for RTL generation, testbench generation, and the
OpenLane target.

Fast verification command:

```sh
python3 02_scripts/run_local_flow.py
```

## Local-Neighbor / Inference-Engine Scripts

```text
run_local_flow.py               artifact -> manifest -> RTL -> testbench -> Verilator
local_neighbor_rtl.py topology  widths/degree or .npz artifact -> local manifest
local_neighbor_rtl.py generic   local manifest -> local RTL
local_neighbor_verify.py        local manifest -> Python-equivalence testbench
topology.py                     implementation for local topology manifests
generic_rtl.py                  implementation for generated local RTL
equiv_tb.py                     implementation for Python-equivalence testbenches
structural_rtl.py               older structural local RTL generator
sequential_rtl.py               older sequential local RTL generator
run_test.sh                     compile/run the generated RTL testbench
```

## Legacy Dense CartPole Baseline

These are kept as an older baseline and for older physical scripts. They are
not the main flow to study first.

```text
generate_pc_tile_q4_10.py       .npz weights -> generated CartPole RTL wrappers
pc_tile_q4_10_trace.py          .npz weights -> expected Q4.10 tile trace
```

Physical helpers:

```text
sv2v_yosys.py
```

OpenLane design flows stay nested under:

```text
physical/openlane/
```
