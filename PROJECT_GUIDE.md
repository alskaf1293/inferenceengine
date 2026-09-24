# Project Guide

This is the repository map, execution guide, and final acceptance checklist.
The project has one destination:

```text
demonstrated online behavior
-> versioned five-role deployment artifact
-> bit-exact fixed-point engine
-> cycle-accurate RTL
-> synthesis and place-and-route
-> post-layout behavioral replay
-> GDS with measured latency, area, power, and traffic
```

The final claim requires the same implementation to preserve bounded OOD
adaptation and perturbation recovery. A software result, isolated RTL test, or
GDS file is not sufficient by itself.

The formal RL-to-AIF-to-local-engine equivalence argument and its evidence
boundary are maintained in `PROOFS.md`.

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

## Read In This Order

1. `PROJECT_GUIDE.md` - repository map, active flow, and acceptance gates.
2. `ARCHITECTURE_GUARDRAILS.md` - permanent architecture constraints.
3. `PROOFS.md` - RL/AIF/local-engine and adaptation bounds.
4. `EXPERIMENT_RESULTS.md` - chronological accepted, failed, and superseded evidence.
5. `runs/README.md` - retained artifacts and regeneration commands.

`AGENTS.md` is coding-agent infrastructure, not project evidence.

## Canonical Handoff

```text
runs/golden_walker_integration/walker2d_complete_adaptive_engine.npz
```

This is the current software-to-RTL anchor. It contains all five forward roles
and adaptive transition, twin-G, target-G, eligibility, accumulator, and policy
state. Its embedded seed-37 comparison recovers a withheld fallen pose at step
`375` online versus `1510` frozen, a `4.03x` recovery-time advantage. The
independent artifact audit passes schema, numeric-range, locality, deployment,
behavioral-recovery, and provenance gates. Full trajectory-equivalent RTL and
post-layout replay remain open.

The older Q4.10 fixed-policy/fixed-G artifact is a predictive-model and physical
flow regression input, not the complete adaptive endpoint.

## Current Task Ladder

Active ladder:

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

Current hardware-facing claim:

```text
fixed/prelearned G preference circuit
fixed or guarded starting policy Q(a|s)
online encoder/decoder/transition learning
replay allowed only in the labeled software acquisition bridge
no-addressable-replay neuron-local deployment/adaptation endpoint; distributed
recurrent neural reactivation is permitted under `ARCHITECTURE_GUARDRAILS.md`
real Gym perturbation tests
same artifact shape feeds RTL/GDS
```

Do not claim strict reward-only live G learning for every task. That path was
tested and was brittle. The current story is fixed/prelearned G plus online
world/sensor adaptation, with policy adaptation only where it passes.

Software status:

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
  policy-preserved actuator perturbation passes.
  strict one-reset PC/AIF recovery passes for persistent asymmetric actuator
  damage in the 20,000-tick seed-21 run.
  clean/immediate/recovered velocity: 0.560 / 0.262 / 0.308 m/s.
  longer-horizon retention is not locked: the same engine later destabilizes.

Walker2d:
  strongest adaptive result.
  fixed G + learned policy + online encoder/decoder/transition.
  transition-through-G policy update passes 3 seeds for 0.8 actuator scale.
  transient push recovery is shown in one continuous rollout.
  strict persistent asymmetric-damage recovery is not solved.

Humanoid:
  fixed-G h256 artifact exists.
  policy-preserved actuator perturbation passes 3 seeds.
  policy-adaptive recovery is not seed-stable yet.
```

Done criteria for a task to be fully locked:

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

## Files To Study

```text
01_python_rtl/experiments.py        artifact runtime and continuous deployment
01_python_rtl/inference_engine.py   PC equations and streaming engine reference
01_python_rtl/rl_aif_equivalence.py RL/AIF acquisition and equivalence audits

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
replay allowed only in the labeled software acquisition bridge
no-addressable-replay neuron-local deployment/adaptation endpoint; distributed
recurrent neural reactivation is permitted under `ARCHITECTURE_GUARDRAILS.md`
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

Run RTL equivalence:

```bash
python3 02_scripts/main_flow.py \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz
```

Run closed-loop engine simulation:

```bash
python3 01_python_rtl/experiments.py --closed-loop-engine-sim \
  --render-task cartpole \
  --render-artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
  --steps 200 --render-format gif
```

Run the partial predictive-model adaptation diagnostic:

```bash
python3 01_python_rtl/experiments.py --closed-loop-engine-sim \
  --render-artifact runs/walker2d_fixed_g_h64_online_ops/walker2d_recovered_local_d8_online_ops.npz \
  --steps 500 --seed 2007 --render-format none \
  --closed-loop-online-update --closed-loop-perturb-step 100 \
  --closed-loop-action-scale 0.8 --closed-loop-update-ticks 4 \
  --closed-loop-update-interval 8 --closed-loop-alpha 0.0009765625 \
  --closed-loop-gamma 0.05078125 --closed-loop-quantized
```

This keeps policy and value/G fixed and updates encoder, decoder, and
transition using current-transition-only local PC updates.  The actuator
perturbation does not reset the environment or role state. It is a model-loss
diagnostic, not the authoritative behavioral recovery or hardware artifact.

The canonical all-role handoff is:

```text
runs/golden_walker_integration/walker2d_complete_adaptive_engine.npz
```

It contains the transition, twin-G, target-G, eligibility, accumulator, and
policy state from the complete local update, plus matched online/frozen
fall-recovery evidence. Regenerate it with
`rl_aif_equivalence.py --export-hardware-artifact --adaptive-capture ...
--recovery-evidence ... --frozen-evidence ...`.

Run physical flow:

```bash
python3 02_scripts/main_flow.py \
  --artifact runs/<task>_online_ops/<task>_online_ops.npz \
  --prepare-openlane --run-openlane --prepare-role-parent --run-role-parent
```

## Final Acceptance Gates

The GDS may be claimed to implement the demonstrated Moravec-regime behavior
only when one versioned artifact passes this chain:

```text
bit-exact software oracle
== local-core RTL
== synthesized netlist
== post-layout representative trace replay
```

The representative traces must include clean behavior, perturbation,
adaptation, and recovered behavior. LVS must connect the streamed GDS to the
verified netlist.

For selected control ticks compare:

```text
quantized observation and preference/reward input
action output and all five role outputs
neuron activities and prediction errors
every changed weight and bias
eligibility, target-weight, recurrent, and per-synapse optimizer state
```

The continuous behavioral gate requires one uninterrupted environment and
engine state, a recorded perturbation, measurable degradation, subsequent
sustained recovery, and a matched frozen control showing either failure or a
predeclared positive recovery advantage. No reset, action remap, external
controller, or hidden checkpoint reload may occur after perturbation.

Report efficiency from that same finalized implementation:

```text
logical neurons and active synapses
physical area and maximum clock frequency
cycles and latency per environment step
energy per inference and learning tick
on-chip persistent state and off-chip traffic
environment steps and wall-clock time to sustained recovery
```

Any baseline comparison must match task, behavioral threshold, numeric
precision, process, voltage, and power assumptions.

## Removed Paths

These were deleted to keep the repo centered on the current flow:

```text
single-role main_flow.py mode: old debug path for one role at a time
flat OpenLane mode: old whole-engine-at-once physical path
PCNet3Layer: unused 3-layer Python reference
isolated Q7.16 control/MAC/policy/learning modes: superseded by complete local-core tests
isolated Q11.20 mixed-synapse/role flow: superseded by adaptive-PC captured-update tests
PPO-to-G fitting/extraction modes: superseded by the audited RL/AIF equivalence path
teacher recovery and phase-remap modes: prohibited/superseded recovery paths
HalfCheetah hand-tuned PC/AIF CLI: superseded gait-search path retained in Git history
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
