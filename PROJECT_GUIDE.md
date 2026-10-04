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
runs/millidge_m3/m3_from_start_live_batch1_seed7_100k.json
runs/millidge_m3/m3_from_start_live_batch1_seed7_100k.pt
```

This is the current software anchor. It loads the transferred M0 Walker state,
uses the M3 variational-policy and bootstrapped-G rule on every subsequent live
transition, performs 100,000 updates without replay, and retains five complete
1,000-step evaluation episodes at a mean return of `2178.787`.

The current software-to-RTL handoff artifact remains:

```text
runs/golden_walker_integration/walker2d_complete_adaptive_engine.npz
```

It contains all five forward roles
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
transferred M0 Walker state
-> M3 rule on every live transition
-> 100,000 updates without replay
-> retained Walker gait
```

The hardware task is to preserve this exact update while replacing autograd,
Adam, floating-point tensor execution, and host scheduling with explicit
neuron/synapse-owned state and RTL timing.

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
scripts/inference_engine.py      PC equations, streaming engine, RL/AIF
                                 equivalence, Walker protocols, and export

scripts/main_flow.py             artifact audit, manifest/testbench generation,
                                 Verilator, RTL, OpenLane, and GDS driver
```

## Software Story

Current strongest software claim:

```text
transferred M0 Walker state
M3 variational-policy and bootstrapped-G update from the first live transition
100,000 current-transition updates without replay
five of five 1,000-step evaluations
2178.787 mean return
```

The software still uses transferred initialization, autograd, Adam, and
target-G weights. Those are the remaining software-to-hardware transformations.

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
  runs/smoke_test_cartpole/cartpole_five_role_smoke.npz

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

Acquire Walker behavior from neutral parameters with the current stabilized
Millidge-style software anchor:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --timesteps 500000 \
  --batch-size 16 \
  --learning-starts 16 \
  --output runs/millidge_m3/warmup_ablation_variational_batch16_learningstarts16_seed7_500k
```

This is the current gait-from-neutral software reference. It uses Millidge-style
objectives with practical stabilizers: central replay, minibatch gradient
averaging, Adam/autograd, target networks, and automatic entropy. The active
hardware path is to replace those stabilizers with distributed local SRAM,
per-synapse gradient accumulators, per-synapse optimizer state, per-synapse slow
target copies, explicitly owned precision-temperature state, and PC/local
error-gradient computation.

Run the auxiliary transition/G co-training ablation probe:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cpu \
  --timesteps 5000 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 0 \
  --eval-episodes 1 \
  --transition-aux-mode model-target \
  --transition-model-weight 0.05 \
  --transition-precision-scale 1.0 \
  --output runs/millidge_m3/transition_aux_model_target_seed7_5k_probe
```

This is an ablation/probe only. It is not the accepted gait anchor unless a
long run passes the same neutral Walker threshold.

Run the passing transition-observer acquisition result:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cuda \
  --timesteps 500000 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 100000 \
  --eval-every 100000 \
  --eval-episodes 5 \
  --transition-aux-mode model-target \
  --transition-model-weight 0.0 \
  --transition-precision-scale 0.1 \
  --output runs/millidge_m3/transition_aux_observer_rngfixed_seed7_500k
```

This keeps the learned transition model as an observer: `T(s,a) -> s_next`
learns, but model-predicted successors are not yet coupled into G. The recorded
500k run passed with mean return 3646.043612349451 and transition-loss tail
0.09442905336618423.

Run the passing continuous precision-weighted T-to-G coupling result:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cuda \
  --timesteps 300000 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 100000 \
  --eval-every 100000 \
  --eval-episodes 5 \
  --transition-aux-mode model-target \
  --transition-model-weight 1.0 \
  --transition-coupling-form blend \
  --transition-max-coupling 0.05 \
  --transition-precision-scale 0.1 \
  --transition-precision-ema-rate 0.99 \
  --transition-precision-threshold 0.01 \
  --output runs/millidge_m3/transition_blend_precision_lowcap_seed7_300k
```

This is the stronger software ablation: T learns from neutral and
model-predicted successors contribute nonzero precision-weighted influence to
the G target. The recorded 300k run passed with mean return 2209.1587101333357
and transition-coupling tail 0.012547248974442482.

Run the passing five-role observer/coupled result:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cuda \
  --timesteps 300000 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 100000 \
  --eval-every 100000 \
  --eval-episodes 5 \
  --transition-aux-mode model-target \
  --transition-model-weight 1.0 \
  --transition-coupling-form blend \
  --transition-max-coupling 0.05 \
  --transition-precision-scale 0.1 \
  --transition-precision-ema-rate 0.99 \
  --transition-precision-threshold 0.01 \
  --encoder-decoder-mode autoencoder \
  --encoder-decoder-latent-dim 17 \
  --output runs/millidge_m3/five_role_observer_transition_blend_seed7_300k
```

This adds the learned encoder/decoder observer role. The recorded 300k run
passed with mean return 2209.1587101333357 and encoder-decoder loss tail
0.00024701477377675474. The encoder/decoder is learned but not yet the active
latent state used by policy/G/T.

Run the integrated local bridge manifest through the main flow:

```bash
python3 scripts/main_flow.py \
  --run-local-inference-bridge \
  --local-inference-bridge-output runs/millidge_m3/local_inference_bridge_manifest.json
```

This is the current integration gate for localized bridge primitives. It is not
a full local Walker learner or RTL claim.

Audit the active Walker anchor role inventory:

```bash
python3 scripts/inference_engine.py audit-walker-anchor-role-inventory \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --output runs/millidge_m3/walker_anchor_role_inventory
```

This records that the active anchor has policy, twin-G/critic, target-G, and
temperature state, but no separate transition/world-model module.

Audit one complete localized software update against central autograd/Adam:

```bash
python3 scripts/inference_engine.py audit-integrated-local-update-parity \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --policy-samples 64 \
  --output runs/millidge_m3/integrated_local_update_parity_audit \
  --tolerance 1e-5
```

This is the one-update software parity gate only. It is not a behavioral
acquisition claim.

Audit a short localized software update trajectory against central autograd/Adam:

```bash
python3 scripts/inference_engine.py audit-integrated-local-trajectory-parity \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --policy-samples 64 \
  --audit-trajectory-steps 8 \
  --output runs/millidge_m3/integrated_local_trajectory_parity_audit \
  --tolerance 1e-5
```

This is the multi-update software parity gate only. It is not a behavioral
acquisition claim.

Audit the actual Walker twin critic / expected-G local gradients against autograd:

```bash
python3 scripts/inference_engine.py audit-walker-critic-local-gradient \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --output runs/millidge_m3/walker_critic_local_gradient_audit \
  --tolerance 1e-6
```

This is the critic/G objective gradient proof only.

Audit the actual Walker variational policy local gradients against autograd:

```bash
python3 scripts/inference_engine.py audit-walker-policy-local-gradient \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --policy-samples 64 \
  --output runs/millidge_m3/walker_policy_local_gradient_audit \
  --tolerance 1e-5
```

This is the variational policy score-function gradient proof only.

Audit two-layer local PC/error-gradient transport against autograd:

```bash
python3 scripts/inference_engine.py audit-local-pc-mlp-gradient \
  --seed 7 \
  --batch-size 16 \
  --audit-pc-input-dim 17 \
  --audit-pc-hidden-dim 32 \
  --audit-pc-output-dim 6 \
  --output runs/millidge_m3/local_pc_mlp_gradient_audit \
  --tolerance 1e-7
```

This is one small tanh MLP gradient proof only.

Audit one-layer local PC/error-gradient transport against autograd:

```bash
python3 scripts/inference_engine.py audit-local-pc-gradient \
  --seed 7 \
  --batch-size 16 \
  --audit-pc-input-dim 17 \
  --audit-pc-output-dim 32 \
  --output runs/millidge_m3/local_pc_gradient_audit \
  --tolerance 1e-7
```

This is one fixed-prediction dense-layer gradient proof only.

Audit automatic entropy/temperature as explicitly owned precision state:

```bash
python3 scripts/inference_engine.py audit-local-temperature \
  --seed 7 \
  --batch-size 16 \
  --audit-action-dim 6 \
  --initial-entropy-coefficient 1.0 \
  --learning-rate 0.0003 \
  --audit-temperature-steps 64 \
  --output runs/millidge_m3/local_temperature_precision_audit \
  --tolerance 1e-5
```

This is precision-temperature arithmetic only.

Audit target networks as per-synapse slow-copy state and local arithmetic:

```bash
python3 scripts/inference_engine.py audit-local-target-copy \
  --seed 7 \
  --target-rate 0.005 \
  --output runs/millidge_m3/local_target_copy_audit \
  --tolerance 1e-12
```

This is target-copy arithmetic only.

Audit Adam as per-synapse optimizer state and arithmetic:

```bash
python3 scripts/inference_engine.py audit-local-adam \
  --seed 7 \
  --learning-rate 0.0003 \
  --audit-adam-steps 64 \
  --audit-adam-size 257 \
  --output runs/millidge_m3/local_adam_equivalence_audit \
  --tolerance 1e-6
```

This is an optimizer-arithmetic proof only. It does not prove local gradient
computation.

Audit distributed field replay storage: each observation/action/successor
component, reward, and done field is recalled from its own owner-local memory
under the same content-free slot indices:

```bash
python3 scripts/inference_engine.py audit-distributed-field-memory \
  --batch-size 16 \
  --audit-memory-size 64 \
  --audit-observation-dim 17 \
  --audit-action-dim 6 \
  --audit-phase 5 \
  --local-recall-stride 3 \
  --output runs/millidge_m3/distributed_field_memory_recall_audit
```

This is a replay-storage proof only. It does not solve replay sample selection.

Audit the batch-16 bridge from central minibatch gradient averaging to a
sequential accumulator over 16 samples:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cpu \
  --timesteps 32 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 0 \
  --eval-episodes 1 \
  --audit-gradient-accumulator runs/millidge_m3/batch16_gradient_accumulator_audit_smoke_audit.json \
  --output runs/millidge_m3/batch16_gradient_accumulator_audit_smoke_run \
  --tolerance 1e-5
```

The audit is a batch-computation proof only. It still uses the central software
replay sampler to obtain the sampled batch.

Run RTL equivalence:

```bash
python3 scripts/main_flow.py \
  --artifact runs/smoke_test_cartpole/cartpole_five_role_smoke.npz
```

The retained historical all-role recovery artifact is:

```text
runs/golden_walker_integration/walker2d_complete_adaptive_engine.npz
```

It contains the transition, twin-G, target-G, eligibility, accumulator, and
policy state from the former transferred-recovery path, plus matched
online/frozen fall-recovery evidence. It remains historical evidence; it is not
the active acquisition implementation. New hardware artifacts are exported
directly from the canonical local learner's `.local.pt` checkpoint.

Run physical flow:

```bash
python3 scripts/main_flow.py \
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
