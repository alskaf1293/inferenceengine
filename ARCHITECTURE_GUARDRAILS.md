# Architecture Guardrails

NO EXCEPTIONS EXCEPT AN EXPLICIT USER-DIRECTED ARCHITECTURE REVISION RECORDED
IN THIS FILE.

This file is the permanent architecture contract for the project. Future cleanup,
refactoring, RTL generation, OpenLane work, or software experiments must preserve
these guardrails exactly. If the implementation conflicts with this file, fix
the implementation. Do not weaken, rewrite, delete, rename, or reinterpret this
file to make a shortcut look valid.

If a proposed change violates this file, stop.

## Explicit Memory Architecture Revision (2026-09-30)

Memory is allowed. Centralized memory is never allowed in the accepted
inference-engine endpoint.

Allowed memory is bounded explicit experience memory distributed among
neurons or physical neuron tiles. In this document, `tile` means the physical
implementation of one named logical neuron, or an ownership-preserving local
partition of that neuron's incoming synapses and state. It does not mean a
role-wide, layer-wide, or network-wide memory owner. Each stored field must
have one declared local physical owner, and storage must sit beside the neuron
or synapse-local compute that consumes or emits it. Fixed phase/event
coordination is allowed when it carries no experience content.

A centralized replay buffer, role-wide experience store, layer-wide experience
store, network-wide experience store, global sampler, shared replay-data bus,
host-scheduled recall, central training datapath, and unbounded memory growth
are forbidden.

Explicit distributed memory does not have to be replaced by memory-free
recurrence or autonomous compression. Compression is an optional optimization,
not an acceptance requirement. This section overrides older language below
that appears to prohibit explicit distributed experience memory. Physical
locality and the absence of a centralized von Neumann memory/compute path are
the governing constraints.

### Walker RTL Learning Commitment

The Walker RTL can reproduce the Walker learning demonstrated in simulation,
provided it implements the same distributed-memory learning process, update
equations, numerical behavior, ordering, and experience stream verified in
software.

This is an implementation commitment, not permission to claim an unfinished
result. The claim becomes demonstrated RTL evidence only after the complete
Walker RTL performs acquisition with:

```text
bounded neuron/tile-owned experience memory
no centralized memory, sampler, replay bus, or external trainer
cycle/state-equivalent predictive-coding and five-role updates
the same accepted behavioral success criterion as the software learner
uninterrupted end-to-end trajectory verification
```

Failure of an incomplete or non-equivalent RTL implementation is not evidence
that the verified learning computation is unimplementable. Conversely, passing
isolated primitives is not sufficient to claim that RTL Walker acquisition has
already been demonstrated.

## Primary Target

```text
local graph
+ local physical compute
+ correct behavior
+ GDS success
```

This project is not satisfied by a sequential scanner that merely simulates a
local graph over time.

## Software Target

```text
real/sim environment
+ active-inference / predictive-coding loop
+ five roles:
  encoder
  decoder
  transition/world model
  policy Q(a|s)
  value/G preference model
+ active gait acquisition and deployment may use bounded, explicitly declared
  neuron/tile-owned experience memory
+ the accepted neuron-local result has no centralized replay store, global
  sampler, shared replay-data bus, or reconstructed centralized minibatch
+ historical replay-trained transfer artifacts must remain explicitly labeled
+ pure online learning required for any claim described as online learning
+ fixed/prelearned G allowed when explicitly stated
+ fixed/source policy allowed when explicitly stated
+ plastic encoder/decoder/transition for online world-model adaptation
+ policy updated online through Algorithm 1's variational-free-energy objective
+ online action remapping is forbidden as a recovery mechanism
+ no fake "solved" claim from artifact fitting alone
```

Fixed/prelearned G or policy configurations are permitted only as explicitly
labeled ablations, robustness tests, or hardware tests. They are not strict
from-scratch Algorithm 1 learning results.

## Neuron-Local Inference-Engine Endpoint

The final inference-engine claim means locality inside neurons and synapses,
not merely SRAM placed near a network block:

```text
each neuron stores its own activity and prediction error
each synapse stores its own weight and permitted eligibility / slow state
error communication follows existing neural connections
weight updates use local pre/post activity and permitted modulatory scalars
no centralized replay buffer of historical transitions
no global replay sampler or centralized minibatch reconstruction
no automatic differentiation or external optimizer in the accepted loop
no CPU/GPU/external controller in the action or adaptation loop
```

Central replay, centralized minibatches, and automatic differentiation may be
used only in the explicitly labeled software acquisition/reference bridge.
Bounded distributed experience memory is permitted at the endpoint when its
ownership, capacity, routing, and update behavior are explicit and local.

Distributed neural reactivation may be driven by bounded local experience
memory, recurrent neuron/synapse dynamics, or both:

```text
stored experience fields are partitioned among their consuming or emitting
physical neurons, neuron tiles, or synapse-local owners
no role-wide memory owner, centralized transition tuple, global replay index,
or global sampler
no CPU/GPU/controller selecting what is reactivated
fixed local phase/event state selects corresponding distributed local fields
reactivation uses the same local pre/post/error/modulatory update pathways
fixed local settling/reactivation ticks may run between physical control ticks
reactivation must not emit hidden environment actions or reset the environment
```

This is `distributed neuromorphic replay`: explicit memory is allowed, but its
storage and consumption remain spatially local. It is an augmented local-engine
result, not strict Millidge Algorithm 1 unless the published algorithm is
separately shown to contain the same mechanism.

### Hardware-Faithful Reactivation Software Gate

Before distributed neural reactivation may support an acquisition, adaptation,
or hardware claim, it must work in a software model that exposes exactly the
state and operations available to the intended physical neuron/synapse fabric.
The accepted software path is the executable hardware specification, not an
unconstrained matrix-level surrogate.

```text
every recurrent activity has one declared physical-neuron owner
every recurrent, decoding, and plastic weight has one declared local owner
every stored experience field has one declared physical-neuron,
physical-neuron-tile, or synapse-local owner
no stored experience field is owned by an entire role, layer, or network
all persistent state has a declared fixed-point width and reset value
all writes use local pre/post/error/modulatory quantities available in hardware
all reads and communication follow declared physical neural connections
reactivation advances through a fixed local handshake/phase schedule
the software model uses the same rounding, saturation, ordering, and latency
no centralized transition tuple, global replay index, global sampler, or
centralized minibatch exists
no host code chooses, reconstructs, transports, or schedules reactivated experience
no runtime matrix operation hides nonlocal communication or shared state
```

The following may be used only as explicitly labeled mathematical/reference
audits and do not satisfy this gate:

```text
offline construction of orthogonal experience codes
offline construction or direct assignment of decoder matrix D
offline construction or direct assignment of recurrent matrix R
preselection of the finite experience support by host software
NumPy/PyTorch matrix multiplication standing in for undeclared neural wiring
central assembly of distributed fields into host-visible transition tuples
```

When recurrence or compression is claimed, it must acquire its representation
online through the same local rules that will exist in RTL. Neither recurrence
nor compression is mandatory when bounded distributed experience memory is
used. Memory capacity and replacement behavior must instead be fixed,
physically realizable, and reported explicitly.

Required recurrence verification is:

```text
hardware-faithful fixed-point software recurrence learns online
-> software recurrence reproduces the required current-weight local updates
-> generated local recurrent RTL is cycle/state equivalent to that software
-> recurrence is integrated with the same five-role engine
-> uninterrupted acquisition and perturbation behavior passes
-> post-layout recurrence/engine replay and signoff pass
```

Until every stage above passes, report the precise completed boundary. A
finite-support Hadamard/phase-code construction proves representability only;
it is not hardware-faithful recurrence or full gait acquisition evidence.

## Augmented Moravec Hardware Mode

Results using candidate action lanes, eligibility, recurrent reactivation, or
policy amortization must be labeled `moravec_hardware_augmented`, never strict
Algorithm 1. The allowed mechanism is:

```text
current belief state
-> fixed-width local candidate actions
-> updated transition model predicts candidate consequences
-> G scores those consequences
-> fixed reduction selects and emits one action
-> realized prediction/preference error updates local synaptic state
-> policy amortizes successful inferred actions online
-> the same mechanism repeats every control tick
```

Permitted additions are fixed candidate lanes and reduction, finite causal
eligibility, bounded slow target weights, continuously error-driven precision,
local success metaplasticity, and autonomous recurrent neural reactivation.
Every persistent value must have an explicit neuron/synapse owner.

This mode still forbids a deployed conventional RL controller, addressable
transition replay, minibatch sampling, autograd, an external optimizer or
teacher, MPC/future-trajectory search, action remapping, scheduled controller
switches, episode-triggered rollback, and stitched trajectories.

The formal contraction, model-error, action-regret, recoverability, and
replay-to-reactivation conditions are maintained in `PROOFS.md`. Passing a
behavioral run does not waive those stated assumptions.

## RTL Verification Acceleration

Host-side RTL verification may cache a compiled simulator and may checkpoint a
fully loaded hardware state. A checkpoint is valid only as an acceleration of
the configuration/verification procedure:

```text
same RTL state bits
same canonical tick boundary
same subsequent inputs
same subsequent state transitions and outputs
```

It must not splice behavioral trajectories, reset the deployed learner, skip
an update, inject a software-computed internal value, or serve as evidence of
online recovery by itself. Every checkpoint used for signoff must be hash-bound
to its source artifact, generated RTL, simulator build, tick index, and complete
persistent state. Short-window audits must overlap, and the final release still
requires one uninterrupted canonical trajectory audit.

Permitted persistent local state includes:

```text
current/recurrent neural activity
autonomously reactivated recurrent neural activity
prediction errors
synaptic eligibility traces
slow and fast synaptic components
locally decaying error or precision statistics
fixed-width broadcast reward / preference / phase signals
```

A centralized addressable collection of old transitions or a global sampler
does not satisfy this endpoint. A bounded collection whose fields remain
partitioned among local owners and are reactivated by fixed local phase/event
coordination is permitted distributed neuromorphic replay. Memory-free
recurrent regeneration also remains permitted, but is not required.

## Canonical Millidge Algorithm 1 Boundary

For any result labeled as a strict Algorithm 1 result, the governing loop is the
published pseudocode in Millidge, *Deep Active Inference as Variational Policy
Gradients* (arXiv:1907.03876):

```text
infer current state with Q_theta(s|o)
-> predict the next-state distribution with p_phi(s'|s,a)
-> sample the action from Q_xi(a|s)
-> receive the next observation and reward
-> infer the realized next state
-> form the bootstrapped expected-free-energy target
-> compute variational free energy F
-> update observation-model parameters theta from F
-> update transition-model parameters phi from F
-> update policy parameters xi from F
-> update EFE-network parameters psi from the G prediction loss
-> repeat
```

The encoder and decoder are the two directions of the observation model, giving
the five hardware roles used by this project: encoder, decoder, transition,
policy, and G.

The predictive-coding substrate may replace automatic differentiation only as
the optimizer for these same Algorithm 1 objectives. It must preserve the
observation-model, transition-model, variational-policy, and bootstrapped-G loss
signals; changing those objectives is an algorithm change, not merely a hardware
mapping.

Strict Algorithm 1 claims therefore require:

```text
online bootstrapped G / expected-free-energy learning
policy learning through the variational action term, including policy entropy
action sampling from the learned policy Q_xi(a|s)
the same update rule at every timestep
```

Do not add an external behavioral-improvement gate, positive-only imitation
gate, candidate-action search controller, advantage update, or actor-through-
critic gradient and call the result exact Algorithm 1. Replay memory,
minibatches, and target networks used as later implementation stabilizers in the
paper are not steps in the published Algorithm 1 pseudocode and are not required
for the strict Algorithm 1 claim. They are prohibited from the active gait
acquisition path. Historical transfer evidence may remain documented, but its
replay trainer is not part of the active implementation.

## Always-Online Engine Boundary

```text
NO CLEAN RL CONTROLLER PLUS POST-DAMAGE BOLT-ONS SOLD AS THE HARDWARE STORY.
NO SWITCHING INTO A DIFFERENT RECOVERY SYSTEM AFTER DAMAGE.
NO EXCEPTIONS.
```

For strict from-scratch Moravec-regime embodied recovery claims, the deployed
system must be:

```text
always-online predictive engine
-> learns/executes clean behavior through its own five-role dynamics
-> perturbation/damage occurs
-> the same engine continues adapting online
```

The invalid causal chain is:

```text
clean SAC/TD3/PPO policy is the real controller
-> damage occurs
-> separate residual, remap, planner, or recovery wrapper tries to rescue it
-> result is presented as the hardware inference engine
```

## Single Continuous Engine State For Moravec Recovery

```text
NO POLICY-ONLY RELOAD INTO A FRESH WORLD MODEL SOLD AS ONLINE RECOVERY.
NO SPLITTING CLEAN ACQUISITION AND DAMAGE RECOVERY INTO SEPARATE ENGINE STATES.
NO "LEARN CLEAN IN ONE RUN, LOAD ONLY Q/POLICY IN ANOTHER RUN, THEN CLAIM SAME-ENGINE RECOVERY."
NO EXCEPTIONS.
```

For a strict from-scratch Moravec-regime recovery claim, acquisition and
perturbation must happen inside the same continuing PC/AIF engine state:

```text
same PC/AIF engine starts deployed
-> learns clean gait/behavior online through its own PC/AIF loop
-> keeps the learned encoder / decoder / transition / policy / G state in memory
-> perturbation happens
-> the same engine continues updating and inferring actions
-> recovery is measured
```

Saving artifacts for logging, inspection, reproducibility, or later ablations is
allowed. But the causal recovery claim must not depend on loading only a saved
policy into a fresh encoder/decoder/transition/world model. If the world model,
context, policy, or other PC/AIF state is reset between clean acquisition and
damage, the result is not a same-engine online recovery result.

The main experiment must therefore be one uninterrupted engine run:

```text
same PC/AIF engine learns clean gait online
-> same PC/AIF engine keeps its learned world model/policy/G state
-> damage occurs
-> same PC/AIF engine adapts
```

For strict same-engine acquisition/recovery claims, checkpoint reloads may only
be labeled as replay, inspection, or ablation. The separately defined
transferred-gait deployment claim below is the sole exception and must preserve
one uninterrupted engine state after the declared transfer boundary.

### Historical Transferred-Gait Evidence

A retained historical artifact may support the explicitly labeled transfer claim:

```text
replay-based RL-equivalent AIF acquires a gait in software
-> the complete five-role synaptic state is transferred into the local engine
-> replay, minibatches, autograd, and the external optimizer are removed
-> the local engine demonstrates clean gait before perturbation
-> perturbation occurs in one uninterrupted deployed rollout
-> the same local engine adapts through PC errors and synaptic eligibility
-> recovery is measured without reset or state reload
```

This evidence establishes gait preservation and neuron-local deployment/adaptation. It
must not be described as replay-free or hardware-local gait acquisition from
random initialization. Loading only a conventional RL action policy while a
separate controller performs recovery remains forbidden. The transferred state
must be represented as the initial synaptic state of the declared five roles,
and that same engine must control clean behavior, perturbation, and recovery.

Conventional RL policies may be used only as explicitly labeled bootstrap
priors, teachers for clean behavior, or comparison baselines. They must not be
the hidden deployed controller for a claimed hardware-faithful online recovery
result.

## G Carries Expected Future Boundary

```text
NO EXPLICIT MPC / ROLLOUT PLANNER SOLD AS THE HARDWARE-FAITHFUL PC/AIF CORE.
NO "IMAGINE MANY FUTURE TRAJECTORIES AT ACTION TIME" AS THE PRIMARY CLAIMED MECHANISM.
NO REPLACING ONLINE G / EXPECTED-FREE-ENERGY LEARNING WITH A MANUAL LOOKAHEAD SEARCH.
NO EXCEPTIONS.
```

For the main active-inference / predictive-coding hardware story, expected
future consequences must be represented in the online G / expected-free-energy
model:

```text
state/action
-> G estimates expected free energy / preference cost
-> real transition happens
-> realized preference, epistemic value, and next-state G form the online EFE target
-> prediction error updates observation model, world model, and G online
-> variational free energy updates policy Q(a|s)
-> the next action is sampled from Q(a|s)
```

The valid causal story is:

```text
future consequences are compressed into G through online learning
```

The invalid causal story is:

```text
at every tick, run an external or manually authored future rollout planner
-> score imagined trajectories
-> call that the inference engine
```

Short diagnostic rollouts may be used only as explicitly labeled ablations,
debugging tools, or non-core comparisons. They must not be presented as the
primary hardware-faithful PC/AIF mechanism. If future-looking behavior is
claimed, the burden is on the online G / expected-free-energy model, not on a
separate MPC-style search loop.

## No Staged Exploration Schedule Boundary

```text
NO FIXED "EARLY EXPLORATION, LATE EXPLOITATION" SCHEDULE SOLD AS PC/AIF.
NO HAND-AUTHORED ANNEALING STORY WHERE THE AGENT CHANGES MODES OVER TRAINING TIME.
NO "FIRST RANDOMLY EXPLORE, THEN SWITCH TO G EXPLOITATION" AS THE CORE MECHANISM.
NO EXCEPTIONS.
```

For the main hardware-faithful PC/AIF claim, the engine is always doing the same
thing:

```text
predict -> observe error -> update beliefs/world/G/policy -> infer action
```

Exploration and exploitation must be two expressions of that same ongoing
inference process, not separate scheduled phases. The valid story is:

```text
uncertainty / prediction error / imprecision / unstable G
-> broader action settling or more variable motor inference

confidence / low prediction error / stable G
-> sharper action settling around preferred outcomes
```

The invalid story is:

```text
training time is early
-> inject random exploration
training time is late
-> turn exploration off and exploit
```

Random initial actions, sigma decay, action-prior annealing, or similar
time-based schedules may be used only as explicitly labeled engineering
ablations or smoke-test scaffolding. They must not be presented as the core
PC/AIF mechanism or as evidence that the hardware story has learned a gait.
Algorithm 1's single initialized prior action `a0` is allowed; it is not a
random-action warmup or exploration schedule.

## No Crutches Boundary

```text
NO CRUTCHES.
NO FIXED RANDOM-ACTION WARMUP FOR MAIN PC/AIF CLAIMS.
NO SIGMA DECAY / TIME-BASED EXPLORATION ANNEALING FOR MAIN PC/AIF CLAIMS.
NO ACTION-PRIOR ANNEALING FOR MAIN PC/AIF CLAIMS.
NO ACTION-INFERENCE WARMUP TIMER FOR MAIN PC/AIF CLAIMS.
NO ROLLOUT ACTION-SELECTION MODE FOR MAIN HARDWARE-FAITHFUL PC/AIF CLAIMS.
NO LIMB-SPECIFIC OR FOOT-SPECIFIC SHAPING FOR MAIN GAIT CLAIMS.
NO EXCEPTIONS.
```

The following mechanisms are banned from main PC/AIF gait/recovery evidence:

```text
pc_aif_random_steps > 0
sigma_decay != 1.0
pc_aif_action_prior > 0
action_inference_warmup_steps > 0
pc_aif_action_selection == rollout
front_leg_use_weight > 0
limb_action_balance_weight > 0
front_foot_clearance_weight > 0
front_foot_lift_weight > 0
front_foot_drag_weight > 0
foot_clearance_imbalance_weight > 0
```

For main claims, the engine must run the same loop from the first tick:

```text
state + recurrent predictive state
-> online G estimates expected free energy
-> policy Q(a|s) is updated by the Algorithm 1 variational action objective
-> action is sampled from Q(a|s) under current precision
-> real transition occurs
-> prediction error, realized preference, and bootstrapped EFE update world/G/policy
-> precision is a fixed or continuously inferred model quantity, never an
   elapsed-training-time schedule
```

Any use of the banned mechanisms must be labeled as an ablation, smoke test, or
debugging scaffold. Such runs cannot be used as the main learned-gait,
Moravec-regime recovery, or hardware-faithful PC/AIF result.

## Forbidden SAC-Centered PC/AIF Framing

```text
NO "SAC WALKING POLICY + PC/AIF PATCH" SOLD AS ONLINE PC/AIF.
NO "TD3/PPO/SAC IS THE WALKING SYSTEM" FRAMING FOR A PC/AIF RECOVERY CLAIM.
NO CLEAN RL GAIT PLUS LOCAL RESIDUAL SOLD AS THE INFERENCE ENGINE.
NO EXCEPTIONS.
```

For any result claimed as online predictive-coding / active-inference recovery,
the PC/AIF loop must be the deployed controller from tick 0:

```text
PC/AIF state
-> prediction
-> observation error
-> local world/context/G/policy update
-> action sampled from policy Q(a|s)
-> motor output
```

Do not describe or implement the claimed recovery system as:

```text
clean SAC/TD3/PPO gait
-> damage
-> PC/AIF residual/action-inference wrapper tries to rescue the RL policy
```

SAC, TD3, PPO, or another conventional RL policy may appear only when explicitly
labeled as one of:

```text
comparison baseline
bootstrap prior
source policy for a separate, honestly labeled ablation
```

They must not be treated as the walking controller in the causal story for a
PC/AIF online recovery claim. If the PC/AIF engine is not the controller before
damage, during damage, and after damage, do not call the result online PC/AIF
recovery.

## Forbidden TD / Actor-Critic Recovery Shortcut

```text
NO CONVENTIONAL RL TD-ERROR POLICY RECOVERY SOLD AS ACTIVE INFERENCE.
NO ACTOR-CRITIC / ADVANTAGE UPDATE AS THE RECOVERY MECHANISM.
NO POLICY-GRADIENT RECOVERY CLAIMS THROUGH A LEARNED RL CRITIC.
NO EXTERNAL OR OFF-DEVICE REPLAY/TRAINING LOOP FOR CLAIMED ONLINE RECOVERY.
NO EXCEPTIONS.
```

The recovery mechanism must stay in the active-inference / predictive-coding
story:

```text
prediction error
-> latent/world-model/context update
-> preference/free-energy scoring through G
-> Algorithm 1 variational policy update and policy action sampling
-> changed behavior in the same continuous rollout
```

Millidge Algorithm 1's online batch-1 expected-free-energy bootstrap is part of
the intended active-inference mechanism and is explicitly allowed:

```text
realized preference / free-energy term
-> bootstrap expected future free energy from G at the next state
-> local G prediction error update
-> policy update through the Algorithm 1 variational action objective
```

Centralized replay, global sampling, centralized minibatches, and autograd are
forbidden in the active acquisition and deployment loop. Bounded distributed
neuromorphic replay is permitted. Historical reference/transfer evidence must
remain labeled as such and is not an active training path. Temporal credit in the
local endpoint must be carried by current/recurrent neural state, local
prediction errors, synaptic eligibility traces, bounded locally owned experience
state, and other explicitly declared per-neuron, per-synapse, or per-tile state.

Do not replace this with a conventional RL recovery chain:

```text
reward
-> external RL critic target / advantage estimate
-> actor update through critic gradient
-> recovery claim
```

G may be used as a preference/free-energy model inside the five-role engine,
including Millidge Algorithm 1's online EFE bootstrap. It must not be quietly
replaced by a conventional RL critic whose error or advantage drives the claimed
recovery result. Conventional TD/SAC/TD3/PPO-style machinery may appear only as
an explicitly labeled comparison baseline or bootstrap prior, not as the
deployed online recovery mechanism.

Walking, gait, balance, and other temporal motor structure must emerge from the
engine's learned predictive state and closed-loop dynamics. Do not add a
hand-coded gait clock, explicit left/right phase schedule, or task-specific
damage recovery controller and present it as emergent active inference.

The same continuous engine loop must run before damage, during damage, during
fall/stall states, and during any recovered behavior:

```text
predict -> observe error -> update latent/world/G/policy locally -> infer action
```

Do not add internal recovery mode switches such as:

```text
stand mode -> balance mode -> step mode -> walk mode
```

Do not add procedural recovery stages, manually toggled subcontrollers, staged
objectives, or task-specific fall-recovery logic and present them as the
hardware inference engine. If posture, balance, stall, or forward progress
matter, they must appear as simultaneous terms in one continuous preference/error
landscape, not as hand-authored modes.

Do not add an external controller, supervisor, safety wrapper, manual policy
freeze/resume switch, or recovery arbiter and present the result as the
inference engine. Stability, rollback-like behavior, trust, and update
attenuation must arise from the same continuous local objective/dynamics of the
engine itself. If a policy update is reduced, resisted, or reversed, that must be
implemented as continuous in-engine plasticity dynamics, not as a manually
toggled controller outside the five-role system.

## Forbidden Recovery Shortcut

```text
NO ONLINE ACTION REMAPPING.
NO ACTUATOR-GAIN WRAPPER AS RECOVERY.
NO OUTPUT-SIDE COMMAND SCALING SOLD AS ADAPTATION.
NO EXCEPTIONS.
```

If a perturbation damages the system, recovery must come from the active
inference / predictive-coding architecture itself: local inference, local
world-model adaptation, valid policy plasticity, or another explicitly modeled
mechanism inside the five-role engine. A post-policy remap such as:

```text
policy action -> multiply selected actuator commands -> environment
```

does not count as inference-engine recovery and must not be used as the basis
for a behavioral recovery claim.

## Pure Online Learning Boundary

```text
NO OFFLINE RECOVERY DISTILLATION SOLD AS ONLINE LEARNING.
NO HIDDEN TEACHER/ORACLE RECOVERY POLICY SOLD AS ONLINE LEARNING.
NO PRETRAINED DAMAGE-RECOVERY SKILL SOLD AS POST-PERTURBATION LEARNING.
NO EXCEPTIONS.
```

If a result is described as online learning, the relevant adaptation must occur
after deployment from streaming environment interaction in the same run being
claimed. Offline pretraining may be used only when explicitly labeled as a prior
or fixed/source policy. It cannot be counted as the online-learning mechanism.

For a perturbation-recovery claim labeled online learning, the valid causal
chain is:

```text
clean deployed system
-> perturbation/damage event
-> streaming prediction/reward/error signals
-> online world-model/context/policy update
-> behavioral recovery
```

The invalid causal chain is:

```text
offline teacher/controller solves damaged recovery
-> policy is distilled before deployment
-> deployed system merely selects or executes that pretrained recovery skill
```

That may be a valid pretrained robustness controller if labeled honestly, but it
is not pure online learning.

## Forbidden Recovery Visualization

```text
NO DISCONTINUOUS RESET VIDEOS PRESENTED AS RECOVERY.
NO STITCHING MULTIPLE EPISODES INTO ONE "REAL-TIME" RECOVERY DEMO.
NO RESET CUTS BETWEEN CLEAN, DAMAGE, ADAPTATION, AND RECOVERY PHASES.
NO EXCEPTIONS.
```

A behavioral recovery video must be a single continuous rollout if it is
presented as showing real-time recovery. The damage event, immediate degradation,
online adaptation, and recovered behavior must occur in one unbroken environment
trajectory. If separate episodes are shown for comparison, they must be labeled
as separate comparison clips and must not be described as one continuous
recovery event.

## Hardware Target

```text
same artifact
-> local-neighbor manifest
-> local physical compute RTL
-> RTL verification
-> OpenLane/GDS
```

Final hardware must use:

```text
local neuron cores or local tile cores
state stored near compute
weights stored near compute
sparse local-neighbor edges
no one/few central datapaths scanning the whole role as the final architecture
```

For dense transferred roles, the scalable local realization is:

```text
each neuron owns its state, bias, fan-in weights, and temporal traces
one local MAC per neuron accumulates that neuron's fan-in over local slots
all neurons in a layer accumulate concurrently
only layer phase and fan-in slot index are broadcast
sensory/input neurons remain clamped during inference
each completed layer initializes the next layer from its local prediction
predictive errors and weight updates use the same local banks in reverse phase
```

The following do not satisfy the final hardware boundary:

```text
one global MAC scanning an entire role
one combinational multiplier per dense edge when it prevents physical scaling
unclamped predictive settling substituted for the accepted action path
reference/local-core equivalence without action parity to the accepted engine
```

Cycle verification must compare identical quantized observations against the
accepted software engine and require action, role-state, prediction-error, and
online-update parity. Structural equivalence between two RTL implementations
is necessary but not sufficient.

## GDS Physical-Neuron Implementation

The final GDS implements the predictive-coding graph physically. A logical
predictive-coding neuron is not merely data processed by a shared accelerator:
it must correspond to one identifiable physical neuron instance or one
dedicated neuron tile in the synthesized netlist and placed layout.

```text
one logical PC neuron
-> one physical neuron circuit/tile

one logical PC synaptic edge
-> physical edge-local weight and learning state owned by its destination neuron
```

Each physical neuron must contain or directly own:

```text
its activation/prediction state
its prediction-error state
its bias
its incoming synaptic weights
its eligibility or other accepted temporal synaptic state
its slow/target synaptic state where the canonical equations require it
its local fan-in accumulation and update machinery
```

The neuron may reuse one local multiplier across its own incoming synapses.
This is still one physical PC neuron because the neuron retains exclusive local
ownership of its state and arithmetic schedule. Sharing one datapath across
many logical neurons or scanning centralized role-wide weight arrays is not an
acceptable substitute for the final GDS.

Neighboring physical neurons exchange activations and weighted prediction-error
contributions. Backward error transport must accumulate the full local edge
products and apply the canonical rounding point at the receiving neuron. Weight
updates must be produced from locally available presynaptic activity,
postsynaptic error, synaptic state, and explicitly permitted broadcast scalars.
Precomputed gradients, updates, or actions may not enter the GDS as runtime
inputs.

This mapping applies to all five roles:

```text
encoder
decoder
transition/world model
policy Q(a|s)
expected-free-energy G
```

### Disciplined Network Tiling

Physical tiling must be a disciplined realization of the canonical neural
network, not an arbitrary local-neighborhood fabric. Neuron tiles are organized
by role and layer, and each tile implements one named logical neuron with exactly
the fan-in and fan-out declared for that neuron.

```text
canonical role
-> canonical layer
-> named logical neuron
-> one physical neuron tile
-> its declared incoming synapses
-> its declared outgoing connections
```

Forward activations follow the canonical forward edges. Prediction-error
contributions follow the corresponding canonical reverse/local edges. Dense
layers remain dense when the accepted network is dense; sparse masks and absent
edges remain sparse and absent. Serialization may change when a tile processes
its edges, but it may not change which neuron or edge the tile represents.

Floorplanning may fold, bank, or partition a layer to make placement and routing
practical. Such geometric transformations must preserve role identity, layer
identity, neuron identity, fan-in, fan-out, edge direction, numerical behavior,
and local state ownership. The generated manifest must make this correspondence
auditable from the canonical network through the synthesized netlist and final
layout.

The following are not acceptable replacements:

```text
an arbitrary nearest-neighbor lattice
a cellular-automaton-style graph unrelated to the accepted network
a shared pool of generic neuron slots dynamically assigned across roles
an ad hoc sparse topology introduced only to make routing easier
a centralized processor presenting itself externally as many neuron tiles
```

Clock, reset, fixed phase/slot indices, and canonical global modulation scalars
may be broadcast. They may coordinate local work but may not perform centralized
neural computation or own role-wide adaptive state.

GDS acceptance requires machine-checkable evidence of this identity:

```text
logical-neuron-to-physical-instance manifest
logical-synapse-to-local-state-instance manifest
synthesis evidence that the instances were not collapsed into a central scanner
post-layout action, state, error, and update parity
DRC, LVS, antenna, setup, hold, and extracted-timing signoff
hash binding from the canonical trajectory and RTL through the final GDS
```

A routed GDS containing only a conventional centralized neural-network
accelerator does not satisfy this project, even if it reproduces the numerical
outputs.

### Non-Binding Area/Latency Tradeoff

This is design guidance, not a fixed acceptance constraint. Sensorimotor use is
normally bounded by the rate at which sensors, bodies, and actuators provide
meaningfully new experience. Internal predictive-coding operations therefore
do not need minimum possible latency when they already complete inside the
required control period.

During implementation, consider trading otherwise unused cycle budget for
lower area and power. Valid options include:

```text
serial fan-in accumulation inside each physical neuron
reuse of a neuron's local MAC for forward, error, and learning phases
multi-cycle eligibility, weight, and slow-target updates
sequential or partially parallel candidate evaluation
bounded-width, shift-add, or bit-serial local arithmetic
clock gating of inactive physical neurons
local SRAM or compiled register files for synaptic state
```

The governing engineering inequality is:

```text
sensing + inference + online learning + local communication latency
< required environment/control period
```

Choose parallelism from that budget rather than maximizing it by default. A
slower, smaller local neuron is preferable when both implementations preserve
the canonical equations and meet the control deadline. Conversely, add local
parallel lanes when measured workload misses that deadline.

This flexibility does not relax the physical-neuron mapping above. Arithmetic
may be reused within a neuron, and implementation choices may evolve during
physical closure, but adaptive state must remain locally owned and a centralized
role-wide scanner may not replace the physical PC-neuron graph.

## Reference RTL Boundary

Sequential/state-bank RTL is allowed only as:

```text
reference behavior
comparison target
fallback sanity check
```

It is not the final efficiency architecture unless the user explicitly changes
the architecture target.

If routing/GDS pressure makes local physical compute hard, do not silently
replace it with sequential scanner hardware.

## Required Verification Ladder

```text
Python behavior works
-> hardware-faithful fixed-point recurrence software works, when recurrence is claimed
-> artifact exported
-> reference RTL generated
-> local physical compute RTL generated
-> local physical compute RTL == reference RTL
-> five-role engine wrapper passes
-> role/engine GDS passes
```

## Claims Must Stay Exact

No claim is valid unless it states exactly which of these passed:

```text
Python behavior
acquisition replay/batch status and exact transfer boundary
deployed replay-free status
autograd vs predictive-coding update status by role
eligibility / recurrent / slow-synapse state used
recurrence reference proof vs hardware-faithful online recurrence status
fixed G / learned G status
fixed policy / plastic policy status
RTL equivalence
GDS routing
DRC/timing/antenna
```

Never blur:

```text
behavior solved
RTL equivalence passed
GDS routed
antenna/timing/DRC status
fixed G vs learned G
fixed policy vs plastic policy
in-engine adaptation vs output-side action remapping
software acquisition vs transferred local deployment
offline-constructed recurrence vs locally acquired hardware recurrence
streaming neuron-local state vs replay/minibatches
```

## Core Goal

Build a hardware inference engine for active-inference / predictive-coding
agents aimed at robust sensorimotor adaptation in Moravec-style tasks.

Do not optimize only for "it routes."
Do not replace the intended local physical compute story with sequential
simulation hardware without explicitly saying so.
Do not add unrelated alternate flows.
Do not create a maze of files.
Preserve the simplest Python -> artifact -> RTL -> verification -> GDS path.

NO EXCEPTIONS.
