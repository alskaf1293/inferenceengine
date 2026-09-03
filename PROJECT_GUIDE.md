# Project Guide

Read this first. The repo has one current story:

```text
software behavior
-> five-role .npz artifact
-> local-neighbor manifest
-> generated Q4.10 RTL
-> Verilator equivalence
-> role-macro / parent OpenLane flow
-> GDS
```

## Current Task Ladder

```text
CartPole
Pendulum
Reacher
HalfCheetah
Walker2d
Humanoid
```

Do not optimize around old MountainCarContinuous, Acrobot, or
LunarLanderContinuous work. They were removed from the active ladder.

## Files To Study

```text
01_python_rtl/task_artifact.py      task artifact export
01_python_rtl/adaptive_aif_sim.py   fixed-G/adaptation experiments
01_python_rtl/online_pc_engine.py   Python PC engine reference
01_python_rtl/pc_network.py         PC network math

02_scripts/main_flow.py             main Python -> RTL -> GDS driver
02_scripts/manifest.py              artifact/widths -> local graph manifest
02_scripts/rtl_gen.py               manifest -> SystemVerilog
02_scripts/tb_gen.py                manifest -> equivalence testbench
02_scripts/run_test.sh              Verilator wrapper
```

## Software Story

Current strongest software claim:

```text
fixed G / preference circuit
fixed starting policy Q(a|s)
online encoder/decoder/transition updates
batch size 1
memory size 1
real Gym perturbation tests
```

This is not the same as "strict reward-only G learned live for every task."
That stricter path is not the current locked claim.

## Hardware Story

The artifact contains:

```text
role widths
weights/biases
fixed/plastic role flags
local topology degree
Q4.10 metadata
verification operations
```

`main_flow.py` turns that into:

```text
manifest JSON
role RTL
engine wrapper RTL
role testbenches
engine equivalence testbench
optional OpenLane configs/runs
```

## Locked Hardware Anchors

```text
CartPole:     artifact + Verilator + small role-macro GDS anchor
Pendulum h64: artifact + Verilator + role-macro parent GDS
Reacher h64:  artifact + Verilator + role-macro parent GDS
HalfCheetah:  artifact + role macros + parent GDS
Walker2d h64: artifact + Verilator + role macros + parent GDS
Humanoid h256: software artifact + role macros + parent GDS, antenna remains
```

Exact metrics and caveats live in `EXPERIMENT_RESULTS.md`.

## Commands

Generate a task artifact:

```bash
python3 01_python_rtl/task_artifact.py --task cartpole
```

Run RTL equivalence:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
  --rtl-style sequential
```

Run physical flow:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/<task>_online_ops/<task>_online_ops.npz \
  --rtl-style sequential --run-openlane
```

## Preserve

Preserve these ideas when slimming:

```text
five roles: encoder, transition, decoder, policy, value/G
local-neighbor connectivity
Q4.10 fixed-point arithmetic
fixed/plastic role metadata
Verilator equivalence before GDS
role-macro parent flow for larger designs
```

Avoid adding side flows unless they directly support this chain.
