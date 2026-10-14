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
-> on-chip replay SRAM block with fixed ownership/interface

software random replay/minibatch selection
-> hardware address generator / RNG / deterministic scan mode

software minibatch gradient averaging, batch_size=64
-> streamed sample sequence plus per-synapse gradient accumulators over 64 samples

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

## Forced Hardware Endpoint

The hardware endpoint is a forced physical implementation of the frozen passing
software learner, not a retuned learner and not an approximate new algorithm.
The expected hardware object is:

```text
policy network physical tiles
G / expected-free-energy network physical tiles
transition/world-model network physical tiles
on-chip replay SRAM block beside the networks
hardware-owned replay address generator / RNG / deterministic scan mode
batch64 streamed replay interface
per-synapse gradient accumulators
per-synapse Adam / optimizer state
per-synapse target / slow-copy state
explicit entropy / precision-temperature state
fixed phase controller
registered inter-network and SRAM interfaces
```

Encoder/decoder networks are not required for this forced endpoint unless they
are present in the frozen passing software anchor being mapped. Do not invent an
encoder/decoder path merely to satisfy a broader story. The accepted physical
object for the current anchor is the three-network learner plus replay SRAM and
its required optimizer/target/entropy/update machinery.

The guarantee target is not empirical rediscovery of gait by a changed machine.
The guarantee target is deterministic reproduction of the already-passing
software learner as a hardware transition system:

```text
same initial weights and state
same replay contents
same replay sample order or same RNG stream
same policy samples / stochastic draws
same observations, rewards, done flags, and environment interaction order
same arithmetic or a declared bit-exact replacement
same batch64 accumulation semantics
same Adam updates
same target updates
same entropy / temperature updates
same transition coupling
same update ordering
same action outputs
```

If those conditions are met, the hardware result is required to match the frozen
software trajectory. If any condition is changed, missing, approximated, or only
statistically similar, the result is not the guaranteed forced mapping and must
be labeled as an ablation or incomplete bridge.

This forbids learner tuning on the hardware path. Do not change batch size,
replay semantics, optimizer, entropy mode, target update, transition coupling,
policy objective, policy samples, action sampling, arithmetic semantics, or
update order to make an experiment pass. Physical implementation changes are
allowed only when they preserve the frozen learner transition system exactly or
are proven equivalent at the declared observation boundary.

Allowed physical forcing techniques:

```text
larger area
slower clock
more cycles for the same operation
registered input/output boundaries
pipeline stages with preserved architectural state order
buffer insertion
memory banking
SRAM/register-file implementation choices
flat standard-cell implementation before hard-macro hierarchy
hard-macro hierarchy after the primitive is stable
fixed floorplan and pin ordering
low-utilization layout
one local MAC/update datapath per neuron tile reused over fan-in
```

Forbidden as fixes for the forced endpoint:

```text
retuning the learner
changing the learner hyperparameters
changing the replay distribution
changing batch64 into batch1 or another batch size
changing Adam into another optimizer
turning off entropy adaptation unless a new passing anchor is promoted here
using a different transition-model coupling
using a different policy objective
using a host-computed update at runtime
using a centralized processor to update many neuron identities
claiming approximate numerical similarity as the guaranteed mapping
```

The physical neural network must still look like the canonical neural network:
roles contain layers, layers contain named neuron tiles, and each destination
neuron tile owns its incoming synaptic state. The on-chip replay SRAM is a
separate engineering block beside the networks, not a hidden host buffer and not
neuron-internal memory. The replay SRAM may stream samples into the learner
under a hardware-owned controller, but it may not select or compute samples on
the host at runtime.

The minimum forced GDS primitive is allowed to be slow and large. It should be a
boring deterministic processing element: one neuron tile, one local MAC/update
datapath, local synapse state, explicit phase FSM, registered IO, and tiny local
fanin. Scaling to three networks is replication and interconnect of that forced
primitive plus the replay SRAM block, not a new learning algorithm.

## Compromise Scalar-Core Bridge

The user has explicitly authorized a compromise bridge artifact whose purpose is
to get a full-engine-shaped physical GDS object quickly, even if it does not yet
preserve the final Moravec-local physical-neuron story.

This compromise may use:

```text
one shared scalar MAC/update datapath
central on-chip state memories/register arrays
one hardware phase FSM sequencing replay, accumulation, optimizer, target copy,
and entropy/precision state
slow multi-cycle execution
large floorplan and low utilization
```

This compromise must still preserve the frozen learner semantics being modeled
at its declared packet boundary. It may not tune the learner, change the replay
or batch64 contract, remove Adam/target/entropy state, or relabel approximate
behavior as the final local engine.

The claim label for this object is:

```text
brute-force scalar-core bridge GDS
```

It is not:

```text
final Moravec-local inference engine
physical-neuron endpoint
neuron-local GDS proof
```

The scalar bridge exists to produce a working physical implementation target
first. The later localization path must progressively replace the central state
arrays with role/layer/neuron-owned memories and then neuron/tile-owned state
without changing the frozen learner transition semantics.


## RTL / OpenLane Status Boundary

The current repo RTL/OpenLane flow does not produce the inference engine we want.
It is useful only as exploratory physical-design evidence and primitive bring-up.
Do not present the current RTL/GDS scripts, scalar-core bridge, tile experiments,
or OpenLane closure attempts as the final Moravec-local inference engine.

The desired endpoint remains:

```text
working Walker software learner
-> GPU/device-resident execution bridge where useful
-> explicit local/hardware-faithful learner model
-> role/layer/neuron-owned physical implementation
-> complete parity and signoff evidence
```

Any RTL/OpenLane result must state exactly which boundary it satisfies. If it is
only a primitive, scalar core, tile, role block, routing experiment, or signoff
exercise, label it that way. It must not be treated as the full engine merely
because it produces GDS.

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

### Replay Is On-Chip SRAM

The software anchor uses central random replay. The hardware endpoint may
preserve the replay mechanism as a bounded, explicit on-chip replay SRAM block.
This SRAM is an engineering block, not a neuron-internal biological claim. It
must have a fixed ownership/interface and must be driven only by hardware-owned
write/read/address-generation logic.

The replay SRAM stores the accepted transition fields:

```text
observation component
action component
reward/preference
done/status
successor component
```

A `tile` means the physical implementation of one named logical neuron, or an
ownership-preserving local partition of that neuron's incoming synapses and
state. It does not mean a role-wide, layer-wide, or network-wide owner.

The replay SRAM interface must declare:

```text
field layout
capacity
write policy
read/address policy
fixed-point format
valid/done/status handling
streaming order into the learner
ownership of the address generator / RNG / deterministic scan state
```

Forbidden:

```text
off-chip replay buffer
host-owned replay buffer
host-selected replay samples
host-scheduled recall
software/global sampler at runtime
unbounded replay memory growth
host-computed transition tuple object
```

Allowed:

```text
on-chip replay SRAM macro/block
on-chip replay controller
hardware address generator
hardware RNG for sample addresses
deterministic scan mode
streaming replay-data bus from the SRAM block into the learner
```

The streaming replay interface may carry experience content because replay is
now an explicit on-chip engineering block. It may not be host-selected or
host-computed at runtime.

### Batch 64 Is A Per-Synapse Gradient Accumulator

The software anchor uses batch_size=64. The hardware equivalent of this
minibatch computation is not a central batch tensor. It is a per-synapse
accumulator over 64 recalled samples:

```text
for sample k in 0..63:
    on-chip replay SRAM streams one recalled sample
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
replay SRAM stream interface, when replay is used
```

The default physical-neuron implementation is one local MAC/update datapath per
logical neuron or neuron tile, time-multiplexed over that neuron's own incoming
synapses. One MAC/update datapath per synapse is not required. The neuron/tile
must still own its incoming weights, gradient accumulators, optimizer state,
slow/target copies, local fan-in accumulator, and local synapse index/schedule.
This is local physical compute because the neuron retains exclusive ownership of
its state and arithmetic schedule. Sharing one datapath across many logical
neurons, scanning centralized role-wide arrays, or using a central processor to
update many neurons is not acceptable as the final GDS architecture.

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

## Continuous Engine Requirement

The target inference engine is a continuously updating machine. It must remain
plastic during deployment unless an explicitly declared safety mode disables
learning for a bounded diagnostic purpose.

Forbidden as engine-success evidence:

```text
best-checkpoint selection
rollback to an earlier policy after later collapse
early stopping sold as the deployed learner
choosing the best evaluation interval as the final engine result
host-side model selection over checkpoints
freezing the policy/G/transition state after it first works
```

Allowed only as diagnostics:

```text
saving checkpoints to inspect when and why collapse begins
reporting best-eval and final-eval separately
using checkpoint comparison to debug divergence
```

A valid engine result must report final continuous-run behavior after the full
declared training/adaptation interval. If a run reaches gait and later collapses,
the result is unstable, not solved.

### One Continual Update Rule

The engine must use one continual update rule from reset through acquisition,
deployment, perturbation, and recovery. Do not introduce separate algorithmic
regimes such as:

```text
train/acquisition schedule
perturbation/recovery schedule
post-gait safety schedule
manual recovery mode
```

A proposal that says "learn with one rule, then recover with another rule" is
not an accepted engine mechanism. It is an ablation or diagnostic unless the
same rule is applied from reset and shown to acquire and retain the behavior.

Allowed: continuous reliability modulation inside the same update equation, for
example an actor/plasticity gain computed every update from declared learner
state such as transition precision, G/critic agreement, replay support, entropy,
or other local/owned uncertainty signals. The modulation equation must run at
all times, including from neutral initialization, and must not depend on a
host-declared phase such as "now perturbation recovery begins."

Forbidden as engine-success evidence:

```text
normal actor/G schedule during acquisition but delayed actor schedule only after perturbation
freezing policy only after gait acquisition
manual mode switch when a perturbation is detected
changing learning rates, update periods, entropy behavior, or objectives only for recovery
using a recovery controller/schedule that was not active from reset
```

If delayed actor updates, reliability-gated actor updates, KL limits, support
gates, transition-precision gates, or other stabilizers are proposed as the
engine rule, they must be part of the single rule used from the beginning and
validated for both neutral gait acquisition and perturbation/recovery.

## Main Forbidden Shortcuts

The accepted path forbids:

```text
off-chip or host-owned replay in the hardware endpoint
host-selected replay sampler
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
3. Replay is represented as a bounded on-chip replay SRAM block with declared
   field layout, write/read policy, and hardware-owned address generation in a
   hardware-faithful software model.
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
