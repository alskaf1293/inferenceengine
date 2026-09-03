# Task Ladder

Current active ladder:

```text
CartPole
Pendulum
Reacher
HalfCheetah
Walker2d
Humanoid
```

Removed from the active ladder:

```text
MountainCarContinuous
Acrobot
LunarLanderContinuous
```

## Current Claim

```text
fixed/prelearned G preference circuit
fixed or guarded starting policy Q(a|s)
online encoder/decoder/transition learning
batch size 1
memory size 1
real Gym perturbation tests
same artifact shape feeds RTL/GDS
```

Do not claim strict reward-only live G learning for every task. That path was
tested and was brittle. The current hardware-facing story is fixed/prelearned G
plus online world/sensor adaptation, with policy adaptation only when it passes.

## Software Status

```text
CartPole:
  compact artifact anchor for the flow.

Pendulum:
  fixed-G h64 artifact exists.
  frozen-policy robustness passes.

Reacher:
  fixed-G h64 artifact exists.
  source policy needs to stay strong; seed stability is weaker than Walker2d.

HalfCheetah:
  fixed-G h128 artifact exists.
  policy-preserved 0.9 actuator perturbation passes.
  batch1 plastic-policy recovery is not locked.

Walker2d:
  strongest adaptive result.
  fixed G + learned policy + online encoder/decoder/transition.
  transition-through-G policy update passes 3 seeds for 0.8 actuator scale.

Humanoid:
  fixed-G h256 artifact exists.
  policy-preserved 0.9 actuator perturbation passes 3 seeds.
  policy-adaptive recovery is not seed-stable yet.
```

## Hardware Status

```text
CartPole:
  artifact + Verilator + small role-macro GDS anchor.

Pendulum h64:
  artifact + Verilator + role-macro parent GDS.

Reacher h64:
  artifact + Verilator + role-macro parent GDS.

HalfCheetah h128:
  artifact + role macros + parent GDS.

Walker2d h64:
  artifact + Verilator + role macros + parent GDS.

Humanoid h256:
  artifact + role macros + parent GDS.
  remaining caveat: antenna/signoff warnings.
```

## Good Artifacts

```text
runs/cartpole_online_ops/cartpole_online_ops.npz
runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
runs/reacher_fixed_g_h64_online_ops/reacher_fixed_g_h64_online_ops.npz
runs/halfcheetah_fixed_g_h128_online_ops/halfcheetah_fixed_g_h128_online_ops.npz
runs/walker2d_fixed_g_h64_online_ops/walker2d_fixed_g_h64_online_ops.npz
runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz
```

## Flow To Preserve

```text
Python behavior/checkpoint
-> five-role .npz artifact
-> local-neighbor manifest
-> Q4.10 RTL
-> Verilator equivalence
-> role macro OpenLane
-> parent engine OpenLane
-> GDS
```

## Done Criteria

For a task to be fully locked:

```text
1. Software behavior is recorded.
2. One compact .npz artifact exists.
3. Artifact metadata names role widths, fixed/plastic flags, Q4.10, locality.
4. main_flow.py emits manifest/RTL/testbench from that artifact.
5. Verilator equivalence passes.
6. Role macros harden.
7. Parent engine GDS is produced.
8. Caveats are recorded exactly.
```
