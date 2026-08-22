# Project Guide

This repo currently has one main hardware story:

```text
Python/task artifact or explicit widths
  -> local-neighbor topology manifest
  -> generated sequential Q4.10 PC RTL
  -> generated Python-equivalence testbench
  -> Verilator
  -> optional OpenLane/GDS
```

Run it:

```bash
python3 02_scripts/run_local_flow.py --engine cartpole --rtl-style sequential
```

Run the physical flow:

```bash
python3 02_scripts/run_local_flow.py --engine cartpole --rtl-style sequential --run-openlane
```

## Files To Study

```text
02_scripts/run_local_flow.py   one-command flow driver
02_scripts/topology.py         local graph/edge manifest generation
02_scripts/generic_rtl.py      local Q4.10 PC RTL generation
02_scripts/equiv_tb.py         Python expected behavior -> SystemVerilog testbench
02_scripts/run_test.sh         Verilator compile/run wrapper
02_scripts/dpi_casts.cc        tiny DPI helper used by Verilator tests
02_scripts/sv2v_yosys.py       sv2v cleanup before OpenLane
```

The active RTL is generated into `runs/<flow>/generated/`.

## Current Claim

The generated cores implement local-neighbor predictive-coding inference and
learning in Q4.10 fixed point. With fixed local degree, active edges scale with
the local graph rather than with dense all-to-all layer products.
