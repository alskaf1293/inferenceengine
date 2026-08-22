# Scripts

This folder is the bridge layer between Python artifacts, RTL generation,
RTL verification, and physical flow.

## Main Flow

```text
Python .npz artifact or explicit widths
  -> topology.py
  -> generic_rtl.py --rtl-style sequential
  -> equiv_tb.py
  -> run_test.sh
  -> optional OpenLane/GDS
```

This is the flow to study first. It keeps locality in the network description
and uses the same manifest for RTL generation, testbench generation, and the
OpenLane target.

Fast verification command:

```sh
python3 02_scripts/run_local_flow.py --engine cartpole --rtl-style sequential
```

Physical command:

```sh
python3 02_scripts/run_local_flow.py --engine cartpole --rtl-style sequential --run-openlane
```

## Local-Neighbor / Inference-Engine Scripts

```text
run_local_flow.py               main flow driver
topology.py                     widths/degree or .npz artifact -> local manifest
generic_rtl.py                  local manifest -> sequential local RTL
equiv_tb.py                     local manifest -> Python-equivalence testbench
run_test.sh                     compile/run the generated RTL testbench
dpi_casts.cc                    tiny DPI helper used by Verilator tests
sv2v_yosys.py                   sv2v output cleanup before OpenLane
```

OpenLane/GDS for the current engine flow is driven directly by
`run_local_flow.py`.
