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
topology.py                     widths/degree or .npz artifact -> local manifest
generic_rtl.py                  local manifest -> local RTL
equiv_tb.py                     local manifest -> Python-equivalence testbench
run_test.sh                     compile/run the generated RTL testbench
```

Physical helpers:

```text
sv2v_yosys.py
```

OpenLane design flows stay nested under:

```text
physical/openlane/
```
