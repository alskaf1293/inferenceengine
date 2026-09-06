# Experiment Results Ledger

This file is the memory for what worked, what failed, and what to preserve.
Raw OpenLane directories, temporary Verilator outputs, videos, and failed
sweeps are not source of truth.

## Current Flow

```text
software behavior/checkpoint
-> five-role .npz artifact
-> 02_scripts/main_flow.py
-> local-neighbor manifest
-> generated Q4.10 RTL
-> generated Verilator testbench
-> role-macro / parent OpenLane
-> GDS
```

## Architecture Correction

```text
Current state-bank RTL:
  kept as reference / fallback physical path.

New local-core RTL:
  intended direction for the final architecture.
  per-neuron state lives in generated neuron-core modules.
  per-edge weights and per-neuron biases live in generated local RTL for plastic roles.
  no shared whole-role scanner for the claimed final architecture.
```

Current local-core milestone:

```text
CartPole artifact
-> manifest
-> reference role RTL
-> local-core role RTL
-> direct local-core inference + learning PASS for encoder/transition/decoder/policy/value
-> role equivalence PASS for encoder/transition/decoder/policy/value
-> five-role local-core engine equivalence PASS
```

This includes local bias and weight update checks against the Python-generated
Q4.10 reference trace.

## Good Artifacts

```text
CartPole:
  runs/cartpole_online_ops/cartpole_online_ops.npz

Pendulum h64:
  runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz

Reacher h64:
  runs/reacher_fixed_g_h64_online_ops/reacher_fixed_g_h64_online_ops.npz

HalfCheetah h128:
  runs/halfcheetah_fixed_g_h128_online_ops/halfcheetah_fixed_g_h128_online_ops.npz

Walker2d h64:
  runs/walker2d_fixed_g_h64_online_ops/walker2d_fixed_g_h64_online_ops.npz

Humanoid h256:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz
```

## Good Source Checkpoints

```text
Pendulum:
  runs/pendulum_fixed_g_h64/pendulum_fixed_g.pt
  runs/pendulum_fixed_g_h64/pendulum_source_policy.pt

Reacher:
  runs/reacher_fixed_g_h64/reacher_fixed_g.pt
  runs/reacher_fixed_g_h64/reacher_source_policy.pt

HalfCheetah:
  runs/halfcheetah_fixed_g_source.pt
  runs/halfcheetah_fixed_g_policy_from_g.pt

Walker2d:
  runs/walker2d_behavior_source/walker2d_fixed_g.pt
  runs/walker2d_behavior_source/walker2d_source_policy.pt

Humanoid:
  runs/humanoid_fixed_g_h256_g.pt
  runs/humanoid_fixed_g_h256_policy_from_g.pt
```

## Software Status

```text
CartPole:
  small artifact anchor.

Pendulum:
  fixed-G h64 robustness passes with policy frozen.

Reacher:
  fixed-G h64 artifact exists.
  source policy is weaker/less seed-stable than Walker2d.

HalfCheetah:
  fixed-G h128 artifact exists.
  policy-preserved 0.9 actuator perturbation passes.
  batch1 plastic-policy recovery is not locked.

Walker2d:
  strongest adaptive result.
  fixed G + learned policy + online encoder/decoder/transition.
  transition-through-G policy update passes 3 seeds at 0.8 actuator scale:
    seed42: 345.29
    seed7:  342.75
    seed13: 346.74
  threshold: 300

Humanoid:
  fixed G + policy preserved passes 3 seeds at 0.9 actuator scale:
    seed42: 1224.26
    seed7:  1638.27
    seed13: 1633.57
  threshold: 1000
  policy-adaptive recovery is not seed-stable.
```

## Hardware Status

```text
CartPole:
  artifact -> Verilator PASS -> small role-macro GDS anchor.

Pendulum h64:
  artifact -> Verilator PASS -> role-macro parent GDS PASS.

Reacher h64:
  artifact -> Verilator PASS -> role-macro parent GDS PASS.

HalfCheetah h128:
  artifact -> role macros -> parent GDS PASS.
  remaining caveat: antenna warnings.

Walker2d h64:
  artifact -> Verilator PASS -> 5 role macros -> parent GDS PASS.

Humanoid h256:
  artifact -> 5 role macros -> parent GDS PASS after detailed-route workaround.
  remaining caveat: antenna/signoff warnings.
```

## Failed Or Retired Paths

```text
Strict reward-only live G learning:
  brittle across tasks.
  do not claim this as locked.

HalfCheetah fixed G + batch1 plastic policy:
  failed or unstable.
  fixed G helped, but policy update did not reliably preserve locomotion.

Humanoid policy-adaptive recovery:
  policy updates sometimes damage an already working gait.
  policy-preserved robustness is the locked result, not adaptive recovery.

Whole-role h64 flat synthesis:
  Yosys blowup / long synthesis.
  use role macros / parent composition instead.

Many tiny K8 tile macros at parent level:
  too much parent routing pressure.
  better path is local-core role macros with cleaner parent composition.

Old ladder tasks:
  MountainCarContinuous, Acrobot, LunarLanderContinuous.
  not part of the active story.
```

## Local-Core Hardware Correction

CartPole local-core five-role engine:

```text
runs/cartpole_online_ops/cartpole_online_ops.npz
-> local-neighbor manifests
-> reference role RTL
-> local neuron-core role RTL
-> local-core five-role engine RTL
-> Verilator engine equivalence PASS
-> 5/5 local-core role GDS PASS
-> local-core role-macro parent routed with ORFS direct-route fallback
-> final parent GDS produced
```

Final parent GDS:

```text
/tmp/main_flow_local_core_parent_gds/role_macro_composition/engine_parent/runs/cartpole_local_core_parent_gds_orfs_role_macro_parent/results/signoff/cartpole_engine_local_q4_10_local_core.direct_orfs.klayout.gds
```

Notes:

```text
local-core roles preserve one logical neuron-core instance per neuron
plastic roles store and update local bias/weight registers in the local-core RTL
local graph and sparse edge list are preserved
the old statebank/physical RTL path was removed from the active flow
OpenLane's built-in detailed route hit the known utl::warn argument bug
ORFS direct-route fallback completed with 0 detailed-route violations
```

## Regenerate

Fast RTL verification:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential
```

Physical role flow:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential --prepare-openlane --openlane-hierarchy roles
```

Physical parent flow:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential --reuse-role-macros --run-role-parent
```

Humanoid parent fallback:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz \
  --rtl-style sequential --reuse-role-macros --run-role-parent \
  --role-local-parent --orfs-direct-droute-parent
```

## Cleanup Policy

Keep:

```text
01_python_rtl/
02_scripts/
tools/sv2v
PROJECT_GUIDE.md
TASK_LADDER.md
EXPERIMENT_RESULTS.md
compact .npz artifacts
small source checkpoints/results JSON
final GDS/LEF only when local inspection is needed
```

Delete when space/readability matters:

```text
runs/*/generated/
runs/*/tb/
runs/*/logs/
old OpenLane run internals
failed/intermediate OpenLane attempts
duplicate policy zip archives when matching .pt exports exist
```
