# 02 Scripts

This folder is the bridge from artifact to hardware:

```text
.npz artifact
-> manifest.py
-> main_flow.py
-> tb_gen.py / run_test.sh
-> openlane_flow.py
-> GDS
```

## Current Files

```text
main_flow.py       main driver: artifact -> RTL -> Verilator -> OpenLane
manifest.py        artifact/widths -> local-neighbor graph manifest
tb_gen.py          manifest -> Python-reference RTL testbench
openlane_flow.py   OpenLane/GDS setup, role macros, parent wrappers
run_test.sh        Verilator compile/run wrapper
dpi_casts.cc       tiny DPI helper for Verilator
```

`main_flow.py` intentionally exposes only two hardware branches: the complete
artifact/local-core physical flow and the adaptive-PC captured-update audits.
Older isolated Q7.16 and mixed Q11.20 milestone generators remain available in
Git history rather than as parallel executable flows.

## Current Hardware Path

```text
artifact
-> local-neighbor manifest per role
-> reference RTL per role
-> local-core RTL per role
-> role equivalence
-> five-role local-core engine equivalence
-> role macro GDS
-> parent engine GDS
```

The local-core RTL is the intended architecture path:

```text
local neuron cores
local state
local weights/biases
sparse local-neighbor edges
```

## Commands

Fast RTL check:

```bash
python3 02_scripts/main_flow.py \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
  --emit-local-core-role-rtl
```

Prepare physical role flow:

```bash
python3 02_scripts/main_flow.py \
  --artifact runs/<task>_online_ops/<task>_online_ops.npz \
  --prepare-openlane
```

Software simulation commands live in:

```text
../01_python_rtl/adaptive_aif_sim.py
../01_python_rtl/task_artifact.py
```
