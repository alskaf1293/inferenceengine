# Architecture Guardrails

NO EXCEPTIONS EXCEPT AN EXPLICIT USER-DIRECTED ARCHITECTURE REVISION RECORDED
IN THIS FILE.

This file is the permanent architecture contract for the project. Future cleanup,
refactoring, RTL generation, OpenLane work, or software experiments must preserve
these guardrails exactly. If the implementation conflicts with this file, fix
the implementation. Do not weaken, rewrite, delete, rename, or reinterpret this
file to make a shortcut look valid.

If a proposed change violates this file, stop.

## Active Architecture Revision (2026-10-05)

The active project path is the exact neutral-to-gait Walker software learner
mapped into local hardware.

The software anchor is:

```text
command:
  python3 scripts/inference_engine.py policy-ablation \
    --policy-objective variational \
    --seed {1,7,42} \
    --device cuda \
    --timesteps 300000 \
    --buffer-size 1000000 \
    --batch-size 64 \
    --learning-starts 5000 \
    --policy-samples 64 \
    --transition-aux-mode model-target \
    --transition-model-weight 1.0 \
    --transition-coupling-form precision-epistemic \
    --transition-max-coupling 0.05 \
    --transition-precision-scale 0.1 \
    --transition-precision-ema-rate 0.99 \
    --transition-precision-threshold 0.01 \
    --eval-every 100000 \
    --eval-episodes 5 \
    --log-every 100000 \
    --output runs/millidge_m3/transition_precision_epistemic_seed{seed}_batch64_warmup5000_300k

artifact:
  runs/millidge_m3/transition_precision_epistemic_seed1_batch64_warmup5000_300k.json
  runs/millidge_m3/transition_precision_epistemic_seed7_batch64_warmup5000_300k.json
  runs/millidge_m3/transition_precision_epistemic_seed42_batch64_warmup5000_300k.json

result:
  neutral_initialization: true
  seed1_mean_eval_return: 3185.127822071093
  seed7_mean_eval_return: 2548.5888243638606
  seed42_mean_eval_return: 2571.9322060438053
  acceptance_threshold: 1500.0
  all_seeds_passed: true
```

This exact learner is the source object. The hardware story must map this
learner's active mechanisms into local hardware. Do not silently switch to a
different learner, different result files, different objective, different batch
size, different transition-coupling mode, different entropy mode, different
replay mode, or different acceptance criterion and claim continuity with this
contract.

The exact active software mechanisms are:

```text
policy_objective: variational
replay: central random replay in the software reference
buffer_size: 1000000
batch_size: 64
learning_starts: 5000
timesteps: 300000
optimizer: Adam
learning_rate: 0.0003 for policy, G, and entropy
autograd_backward: true
target_network: true
target_rate: 0.005
target_update_equation: w_slow=(1-tau)*w_slow+tau*w_fast
entropy_coefficient: automatic
initial_entropy_coefficient: 1.0
policy_samples: 64
discount: 0.99
transition_model: true
transition_aux_mode: model-target
transition_model_weight: 1.0
transition_coupling_form: precision-epistemic
transition_max_coupling: 0.05
transition_precision_scale: 0.1
transition_precision_ema_rate: 0.99
transition_precision_threshold: 0.01
```

The required hardware mapping is:

```text
central software replay
-> bounded distributed local SRAM experience fields

software random replay/minibatch selection
-> hardware-faithful local recall mechanism with no central replay-data bus

software minibatch gradient averaging, batch_size=64
-> per-synapse gradient accumulator over 64 recalled samples

software Adam / optimizer state
-> per-synapse optimizer state and arithmetic

software target networks / slow copies
-> per-synapse slow target weight copy and local slow-copy update

software automatic entropy / temperature adaptation
-> explicitly owned precision-temperature state and update arithmetic

autograd gradient transport
-> predictive-coding / local error-gradient computation for the same objectives
```

The accepted engine may be called a stabilized active-inference / predictive-
coding inference engine. It must not be called a strict bare Algorithm 1 result
unless replay, minibatches, target networks, Adam, entropy adaptation, and other
practical stabilizers are removed and the published pseudocode loop alone is
shown to acquire the behavior.

## Core Goal

Build a hardware inference engine for active-inference / predictive-coding
agents aimed at robust sensorimotor adaptation in Moravec-style tasks:

```text
working stabilized software learner
-> hardware-faithful local software model
-> artifact export
-> reference RTL
-> local physical compute RTL
-> RTL parity
-> OpenLane/GDS
-> post-layout parity and signoff
```

Do not add unrelated alternate flows. Do not create a maze of files. Preserve
the simplest Python -> artifact -> RTL -> verification -> GDS path.

## Required Software Learning Object

The software learning object is the exact passing Walker reference above. It is
an Algorithm-1-derived, Millidge-style learner with these roles and objectives:

```text
roles:
  encoder / observation-state representation where present in the implementation
  decoder / observation model where present in the implementation
  transition/world model
  policy Q(a|s)
  expected-free-energy / G model

objectives:
  observation/state inference objective where present
  transition objective
  variational policy objective
  bootstrapped expected-free-energy / G objective
```

The active implementation may not yet expose every role in its final PC/RTL
form. That is exactly why the acceptance ladder includes role-by-role
replacement. The software anchor remains the passing neutral Walker artifact;
the hardware path is the disciplined localization of that learner, not a new
algorithm.

Required active stabilizers for continuity with the passing artifact:

```text
central replay in the software reference
batch_size=64 minibatch gradient averaging
Adam optimizer
central autograd in the software reference
target network / slow copy with tau=0.005
automatic entropy / temperature with initial coefficient 1.0
64 policy samples for the variational policy objective
precision-epistemic transition coupling
```

Removing or changing any of these is an ablation. An ablation may replace the
anchor only if it also learns Walker from neutral under the same acceptance
criterion and is explicitly promoted into this file by a later architecture
revision.

## Local Hardware Mapping

### Replay Is Local SRAM

The software anchor uses central random replay. The hardware endpoint must
replace it with bounded, explicit, distributed local SRAM. Each
stored field must have one declared owner:

```text
observation component -> physical neuron/tile that consumes or emits it
action component      -> action/policy neuron/tile that consumes or emits it
reward/preference     -> declared reward/preference owner
done/status           -> declared status owner
successor component   -> physical neuron/tile that consumes or emits it
```

A `tile` means the physical implementation of one named logical neuron, or an
ownership-preserving local partition of that neuron's incoming synapses and
state. It does not mean a role-wide, layer-wide, or network-wide owner.

Forbidden:

```text
central replay buffer
role-wide experience store
layer-wide experience store
network-wide experience store
global sampler
shared replay-data bus
host-scheduled recall
central transition tuple object
unbounded memory growth
```

Fixed phase/event coordination is allowed only when it carries no experience
content. A phase index may make all local owners recall the corresponding local
field; it must not become a global replay-data bus or host-selected sampler.

### Batch 64 Is A Per-Synapse Gradient Accumulator

The software anchor uses batch_size=64. The hardware equivalent of this
minibatch computation is not a central batch tensor. It is a per-synapse
accumulator over 64 recalled samples:

```text
for sample k in 0..63:
    local SRAM recalls one experience field per owner
    the normal five-role / PC graph computes local activity and error signals
    each synapse computes its own local gradient contribution g_k
    each synapse updates grad_acc <- grad_acc + g_k

after 64 recalled samples:
    each synapse computes grad_mean <- grad_acc / 64
    each synapse applies its optimizer update
    each synapse clears grad_acc
```

During accumulation, weights used for the minibatch update must remain fixed in
the same way as the software implementation's minibatch semantics. Updating
weights after every recalled sample is a different algorithm unless explicitly
labeled as an ablation.

### Optimizer State Is Per-Synapse

If the working software learner uses Adam or another optimizer, the hardware
mapping must make the optimizer state local:

```text
each synapse owns:
  weight
  gradient accumulator
  optimizer first moment, if used
  optimizer second moment, if used
  step/bias-correction state or accepted equivalent, if used
  slow/target weight copy, if used
  eligibility or other accepted temporal state, if used
```

No host-computed gradient, precomputed update, or external optimizer step may
enter the accepted hardware loop at runtime.

### Target Networks Are Slow Local Copies

If the software learner uses target networks or slow bootstrapping copies, the
hardware mapping is:

```text
software target weight
-> per-synapse slow target copy

software Polyak / slow update
-> local per-synapse slow-copy update arithmetic
```

The target copy is local adaptive state, not a centralized shadow network.

### Entropy / Temperature Is Explicit Precision State

If the working software learner uses automatic entropy or temperature
adaptation, the hardware mapping must make that state explicit:

```text
software entropy coefficient / temperature
-> declared precision-temperature state

software entropy-temperature optimizer
-> explicit update arithmetic owned by a declared local or modulatory unit
```

This state is not usually per-synapse like Adam. It may be a declared global or
role-level modulatory scalar if it carries no experience content and does not
compute gradients centrally. It must have an owner, fixed-point format, reset
value, update equation, and broadcast boundary. It may modulate policy/G updates
but must not become an external controller, exploration schedule, or hidden RL
trainer.

Fixed entropy/temperature is allowed as an explicitly labeled ablation. If the
passing software learner uses automatic entropy, the hardware path must either
localize that automatic mechanism or demonstrate a fixed/local replacement that
still acquires the behavior.

## Predictive-Coding / Local Gradient Requirement

Autograd may be used in the software acquisition/reference bridge, but it is not
an accepted deployed hardware mechanism. The hardware path must replace autograd
with predictive-coding or otherwise explicit local error-gradient computation
for the same objectives.

The local update path must preserve the learning objectives. Replacing the
variational active-inference objectives with a conventional actor-critic,
advantage, policy-gradient-through-critic, MPC search, action remapping, or
external recovery controller is not a hardware mapping; it is a different
algorithm.

## Physical-Neuron Endpoint

The final inference-engine claim means locality inside neurons and synapses,
not merely SRAM placed near a network block.

Each logical predictive-coding neuron must correspond to one identifiable
physical neuron instance or one dedicated neuron tile in the synthesized netlist
and placed layout:

```text
one logical PC neuron
-> one physical neuron circuit/tile

one logical PC synaptic edge
-> physical edge-local weight and learning state owned by its destination neuron
```

Each physical neuron/tile must contain or directly own:

```text
activation / prediction state
prediction-error state
bias
incoming synaptic weights
per-synapse gradient accumulators
per-synapse optimizer state when used
per-synapse slow/target state when used
explicit precision/temperature state or declared modulation input when used
eligibility or other accepted temporal synaptic state when used
local fan-in accumulation and update machinery
local SRAM fields assigned to that neuron/tile, when used
```

A neuron may reuse one local multiplier across its own incoming synapses. This
is still local physical compute because the neuron retains exclusive ownership
of its state and arithmetic schedule. Sharing one datapath across many logical
neurons or scanning centralized role-wide arrays is not acceptable as the final
GDS architecture.

Clock, reset, fixed phase/slot indices, and fixed-width broadcast modulation
scalars may coordinate local work. They may not own adaptive state, transport
experience content, compute gradients centrally, or select replay samples.

## Disciplined Network Tiling

Physical tiling must preserve the canonical network:

```text
canonical role
-> canonical layer
-> named logical neuron
-> one physical neuron/tile
-> declared incoming synapses
-> declared outgoing connections
```

Forward activations follow canonical forward edges. Prediction-error
contributions follow canonical reverse/local edges. Dense layers remain dense
when the accepted software network is dense. Sparse masks and absent edges
remain sparse and absent.

Floorplanning may fold, bank, or partition a layer to make placement and routing
practical, but it must preserve role identity, layer identity, neuron identity,
fan-in, fan-out, edge direction, numerical behavior, and local state ownership.

Forbidden replacements:

```text
arbitrary nearest-neighbor lattice unrelated to the accepted network
cellular-automaton-style graph unrelated to the accepted network
shared pool of generic neuron slots dynamically assigned across roles
ad hoc sparse topology introduced only to route more easily
centralized processor pretending to be many neuron tiles
```

## Allowed Verification Acceleration

Host-side RTL verification may cache a compiled simulator and may checkpoint a
fully loaded hardware state. A checkpoint is valid only as acceleration of a
configuration/verification procedure:

```text
same RTL state bits
same canonical tick boundary
same subsequent inputs
same subsequent state transitions and outputs
```

It must not splice behavioral trajectories, reset the deployed learner, skip an
update, inject a software-computed internal value, or serve as evidence of
online recovery by itself. Short-window audits must overlap when used toward a
long trajectory claim. A final release still requires an uninterrupted canonical
trajectory audit or an explicitly accepted replacement criterion recorded here.

## Claim Labels

Every result must state exactly what passed:

```text
Python behavior
which stabilizers were used: replay, minibatch, Adam, targets, entropy/temperature
strict Algorithm 1 vs stabilized Millidge implementation
central software bridge vs local hardware mapping
replay ownership: central, distributed SRAM, or none
batch implementation: central minibatch or per-synapse accumulator
autograd vs PC/local gradient status by role
fixed G vs learned G
fixed policy vs plastic policy
fixed entropy vs learned/adaptive entropy
RTL equivalence status
GDS routing status
DRC/LVS/antenna/timing status
```

Never blur:

```text
behavior solved
RTL equivalence passed
GDS routed
post-layout signoff passed
strict Algorithm 1
stabilized Millidge implementation
software acquisition
hardware-faithful acquisition
central replay/minibatch
distributed SRAM/per-synapse accumulation
autograd training
local predictive-coding update
```

## Main Forbidden Shortcuts

The accepted path forbids:

```text
centralized replay in the hardware endpoint
global replay sampler
centralized minibatch tensor in the hardware endpoint
host-computed gradients or weight updates in the hardware endpoint
autograd as a runtime hardware learner
external optimizer as a runtime hardware learner
conventional RL controller hidden as the active-inference engine
actor-critic / advantage recovery sold as active inference
MPC/future-rollout planner sold as the inference engine
action remapping or actuator-gain wrapper sold as adaptation
hand-coded gait clocks or recovery mode switches
episode stitching or reset videos sold as continuous recovery
```

Conventional RL/SAC/TD3/PPO components may appear only as explicitly labeled
baselines, bootstrap priors, or comparison scaffolds. They must not be the hidden
deployed controller for a claimed inference-engine result.

## Required Acceptance Ladder

The main path is:

```text
1. Working stabilized Millidge-style software learner acquires Walker gait.
2. The exact active stabilizers are documented.
3. Replay is replaced by bounded distributed local SRAM in a hardware-faithful
   software model.
4. Minibatch averaging is replaced by per-synapse gradient accumulation in that
   model.
5. Adam state is represented as per-synapse local optimizer state and arithmetic.
6. Target weights are represented as per-synapse slow copies with the same
   slow-copy equation and target_rate=0.005.
7. Automatic entropy/temperature is represented as explicitly owned
   precision-temperature state and update arithmetic, or replaced by a verified
   fixed/local ablation that still learns from neutral.
8. Autograd is replaced role-by-role by PC/local error-gradient computation for
   the same objectives.
9. The local hardware-faithful model matches the accepted software learner's
   update semantics and behavior.
10. Reference RTL matches the local model.
11. Local physical-neuron/tile RTL matches reference RTL.
12. Five-role engine wrapper passes action, role-state, error, and update parity.
13. Physical layout preserves logical neuron/synapse identity.
14. Post-layout trace replay, DRC, LVS, antenna, setup/hold, extracted timing,
    and hash binding pass.
```

Passing isolated primitives is useful evidence but is not a full engine claim.
Full Walker hardware acquisition is demonstrated only when the complete local
hardware implementation performs the accepted acquisition/recovery criterion
with the same stabilizer-localized learning process and no forbidden central
training path.

NO EXCEPTIONS.
