# Moravec Hardware Mode

This is an explicitly augmented hardware mode. It does not weaken or replace
the canonical Millidge Algorithm 1 contract in `ARCHITECTURE_GUARDRAILS.md`.
Results from this mode must be labeled `moravec_hardware_augmented`, never
`strict_algorithm1`.

## Required Mechanism

```text
current online belief state
-> fixed-width parallel local action candidates
-> online G scores each candidate
-> fixed comparator tree selects the lowest-energy candidate
-> selected action is emitted
-> realized transition and environment reward update the five roles online
-> finite local G eligibility assigns recent temporal credit
-> Q/policy amortizes successful inferred actions online
-> error-driven precision broadens or narrows candidate inference
-> continuously decaying success state modulates plasticity
-> repeat with the same mechanism every timestep
```

The finite eligibility and success state are part of the proposed neuron-local
state. The accepted deployment/adaptation mode does not retain an addressable
set of past transitions and does not sample replay minibatches. Temporal credit
must remain in recurrent neural activity, synaptic eligibility, slow synaptic
state, or other explicitly declared neuron/synapse-local variables.

## Permitted Augmentations

```text
parallel G candidate lanes and a fixed compare/select tree
finite causal eligibility traces
Algorithm 1 one-step bootstrapped G as a controlled replacement for eligibility
continuously error-driven candidate precision
continuously decaying local success metaplasticity
online policy amortization of the emitted inferred action
transferred complete five-role synaptic state for a labeled transfer experiment
```

The preference signal may be the environment reward or an explicitly recorded
reward-derived task preference. A run using the bootstrapped G replacement must
record `algorithm1_bootstrapped_g`; it remains augmented rather than canonical
Algorithm 1 because candidate selection and policy amortization are retained.

## Forbidden Mechanisms

```text
conventional RL deployed controller
pretrained or reloaded policy for the primary acquisition claim
centralized or distributed replay buffer / minibatch sampling during deployment
target network that is not represented as declared local slow synaptic state
automatic differentiation or external optimizer during deployment
offline teacher or optimizer
future-trajectory rollout planner / MPC
online action remapping or actuator compensation wrapper
random warmup followed by a different control mode
time-decayed exploration schedule
limb-specific reward shaping
episode-triggered consolidation, rollback, or policy locking
stitched recovery trajectories
```

## Evidence Boundary

A result in this mode supports an augmented local-hardware embodied-learning
claim. It does not establish canonical Algorithm 1 behavior. Software evidence
must record the candidate count, eligibility horizon, precision mechanism,
metaplastic state, acquisition method, transfer boundary, absence of replay and
autograd after transfer, absence of forbidden mechanisms, and behavioral
acceptance metrics. Hardware claims require corresponding RTL and physical
measurements for the added candidate lanes, reduction tree, and neuron/synapse-
local state.
