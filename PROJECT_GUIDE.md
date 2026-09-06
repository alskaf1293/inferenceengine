# Project Guide

Before changing hardware architecture, read
[ARCHITECTURE_GUARDRAILS.md](ARCHITECTURE_GUARDRAILS.md).
That file is permanent project law. Do not modify it.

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
01_python_rtl/adaptive_aif_sim.py   fixed-G/adaptation, source-policy, render, plot
01_python_rtl/online_pc_engine.py   Python PC engine reference
01_python_rtl/pc_network.py         PC network math

02_scripts/main_flow.py             main Python -> RTL -> GDS driver
02_scripts/manifest.py              artifact/widths -> local graph manifest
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
reference role RTL
local-core role RTL
engine wrapper RTL
role testbenches
engine equivalence testbench
optional OpenLane configs/runs
```

Architecture boundary:

```text
reference RTL = simple equivalence target
local-core RTL = intended physical architecture direction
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

## Good Local Artifacts

These are the compact files to preserve. Bulky OpenLane directories can be
regenerated from them.

```text
CartPole:
  runs/cartpole_online_ops/cartpole_online_ops.npz

Pendulum:
  runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  runs/pendulum_fixed_g_h64/pendulum_fixed_g.pt
  runs/pendulum_fixed_g_h64/pendulum_source_policy.pt

Reacher:
  runs/reacher_fixed_g_h64_online_ops/reacher_fixed_g_h64_online_ops.npz
  runs/reacher_fixed_g_h64/reacher_fixed_g.pt
  runs/reacher_fixed_g_h64/reacher_source_policy.pt

HalfCheetah:
  runs/halfcheetah_fixed_g_h128_online_ops/halfcheetah_fixed_g_h128_online_ops.npz
  runs/halfcheetah_fixed_g_source.pt
  runs/halfcheetah_fixed_g_policy_from_g.pt

Walker2d:
  runs/walker2d_fixed_g_h64_online_ops/walker2d_fixed_g_h64_online_ops.npz
  runs/walker2d_behavior_source/walker2d_fixed_g.pt
  runs/walker2d_behavior_source/walker2d_source_policy.pt

Humanoid:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz
  runs/humanoid_fixed_g_h256_g.pt
  runs/humanoid_fixed_g_h256_policy_from_g.pt
```

## Commands

Generate a task artifact:

```bash
python3 01_python_rtl/task_artifact.py --task cartpole
```

Run RTL equivalence:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz
```

Run physical flow:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/<task>_online_ops/<task>_online_ops.npz \
  --prepare-openlane --run-openlane --prepare-role-parent --run-role-parent
```

## Removed Paths

These were deleted to keep the repo centered on the current flow:

```text
single-role main_flow.py mode: old debug path for one role at a time
flat OpenLane mode: old whole-engine-at-once physical path
PCNet3Layer: unused 3-layer Python reference
plot_real_gym_learning.py: merged into adaptive_aif_sim.py --plot-learning
render_real_gym_rollout.py: merged into adaptive_aif_sim.py --render-rollout
train_sb3_source_policy.py: merged into adaptive_aif_sim.py --train-sb3-source-policy
```

The preserved path is:

```text
.npz artifact
-> five role manifests
-> role RTL + Verilator
-> reference role RTL
-> local-core role RTL + equivalence
-> local-core five-role engine RTL + equivalence
-> local-core role-macro OpenLane
-> local-core five-role parent GDS
```

## Preserve

Preserve these ideas when slimming:

```text
five roles: encoder, transition, decoder, policy, value/G
local-neighbor connectivity
Q4.10 fixed-point arithmetic
fixed/plastic role metadata
Verilator equivalence before GDS
local neuron/tile compute as the intended hardware architecture
reference RTL only as the equivalence target, not the physical architecture
local-core RTL as the physical hardware path
local-core neuron state, weights, and biases are local mutable state for plastic roles
role-macro parent flow for larger designs
```

Avoid adding side flows unless they directly support this chain.
