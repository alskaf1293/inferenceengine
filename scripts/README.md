# Scripts

This folder is the bridge from artifact to hardware:

```text
.npz artifact
-> integrated local-neighbor manifest
-> main_flow.py
-> integrated testbench / Verilator runner
-> openlane_flow.py
-> GDS
```

## Current Files

```text
main_flow.py       artifact audit, RTL generation, Verilator, and OpenLane
openlane_flow.py   OpenLane/GDS setup, role macros, parent wrappers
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
python3 scripts/main_flow.py \
  --artifact runs/smoke_test_cartpole/cartpole_five_role_smoke.npz \
  --emit-local-core-role-rtl
```

Prepare physical role flow:

```bash
python3 scripts/main_flow.py \
  --artifact runs/<task>_online_ops/<task>_online_ops.npz \
  --prepare-openlane
```

The complete software behavior, perturbation, and export CLI is:

```text
inference_engine.py
```
