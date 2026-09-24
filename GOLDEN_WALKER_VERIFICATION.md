# Golden Walker Verification

This is the required evidence chain for claiming that the GDS implements the
demonstrated Moravec-regime behavior. No individual artifact, RTL test, or GDS
run is sufficient by itself.

```text
one versioned deployment artifact
-> bit-exact software oracle
-> closed-loop Verilator/Gym run
-> continuous clean/degrade/recover experiment
-> synthesized and post-layout netlist equivalence
-> post-layout trace replay
-> measured area, timing, storage, and power
```

## Artifact Gate

Run:

```bash
python3 02_scripts/verify_deployment_artifact.py <artifact.npz> \
  --report <artifact.audit.json>
```

The checker requires:

```text
five complete roles
shape-correct finite arrays and binary masks
no undeclared fixed-point saturation
declared local-neighbor topology matching every mask
observation preprocessing
role-to-role I/O semantics
action postprocessing
online update equations and persistent local state
one continuous perturbation experiment and gates
source provenance
```

## Current Artifact Split

### Strong transferred Walker artifact

```text
runs/rl_aif_equivalence/walker2d_local_recovery_hardware_q4_10.npz
sha256: 0e3c7021ce37efd829c209ac5fee97394b1c70cf4cdc8fb97b6b13fdd5b04e99
```

Current audit:

```text
five roles: pass
array schema: pass
source provenance: pass
Q4.10 range: fail, 3 transition values saturate
local-neighbor contract: fail, no locality declaration and dense masks
deployment contract: fail, behavioral semantics are incomplete
continuous recovery contract: fail, protocol/gates are not embedded
```

This artifact cannot be used for the final local-graph GDS claim as-is.

### Sparse h64 Walker artifact

```text
runs/walker2d_fixed_g_h64_online_ops/walker2d_fixed_g_h64_online_ops.npz
sha256: 0ded9c7282d6ca954449f76762fa0cb5df17f9b51dc8ba8239e680dd85f13f6d
```

Current audit:

```text
five roles: pass
array schema: pass
Q4.10 range: pass
local-neighbor contract: pass
deployment contract: fail, behavioral semantics are incomplete
continuous recovery contract: fail, protocol/gates are not embedded
source provenance: fail, source checkpoints are not named in the artifact
```

This artifact is a valid sparse hardware anchor, but it does not establish the
strong software recovery claim.

## Required Golden Experiment

Use one uninterrupted Walker2d run:

```text
same fixed-point local engine starts in the clean environment
-> clean gait passes a recorded threshold
-> a recorded unseen perturbation is applied without reset
-> behavior falls below a recorded degradation threshold
-> the same local engine continues updating
-> sustained recovery passes a recorded threshold
-> matched frozen engine does not recover
```

The deployed loop may not contain replay, minibatches, autograd, an external
optimizer, action remapping, an external recovery controller, a checkpoint
reload, or an environment reset. A transferred complete five-role state is
allowed only under the transferred-deployment claim in
`ARCHITECTURE_GUARDRAILS.md`.

## Required Equivalence

For every selected control tick, compare:

```text
quantized observation and reward/preference input
action output
all five role outputs
neuron activities and prediction errors
weights and biases changed during the tick
eligibility, precision, reactivation, and optimizer-local state when present
```

Required chain:

```text
bit-exact software oracle == local-core RTL == synthesized netlist
```

The post-layout netlist must then replay representative clean, perturbation,
adaptation, and recovered windows. LVS must establish that the streamed GDS
matches that netlist.

## Efficiency Gate

Report from the same finalized implementation:

```text
logical neurons and active synapses
physical area
maximum clock frequency
cycles and latency per environment step
energy per inference tick
energy per learning tick
on-chip persistent state
off-chip traffic
environment steps to sustained recovery
```

Efficiency comparisons must use a named baseline with matched task,
performance gate, numeric precision, and process/power assumptions.

## Current Behavioral Blocker

The same-device CUDA reproduction of the synapse-local Adam-equivalent update
did not meet the Walker acceptance gate:

```text
artifact: runs/rl_aif_equivalence/local_neutral_walker_synapse_local_adaptive_pc_exact_cuda_seed7_100k.json
seed: 7
environment steps: 100,000
mean deterministic return: 1327.87
acceptance threshold: 1500.00
full 1,000-step evaluations: 0 / 5
result: FAIL
```

Two evaluations reached strong returns, but the result is not stable enough to
freeze as the golden behavioral source. This rules out the earlier explanation
that the lower result was caused only by running on CPU. The local Adam
primitive still matches PyTorch Adam exactly in its isolated update audit; the
unresolved problem is stability of the coupled transition/G/policy acquisition
trajectory.

## Connected Sparse Walker Milestone

The recovered sparse Walker artifact is now connected end to end through the
software deployment boundary and local-core RTL flow:

```text
runs/walker2d_fixed_g_h64_online_ops/walker2d_recovered_local_d8_online_ops.npz
-> artifact-driven Walker2d Gym loop
-> five reference role RTL blocks
-> five local-core role RTL blocks
-> reference five-role engine == local-core five-role engine
```

Two integration defects were found and fixed:

1. The artifact runner used a different observation scaling rule from the
   source-policy training path. Exported artifacts now carry observation and
   action preprocessing metadata, and old fixed-G artifacts use the matching
   legacy preprocessing rule.
2. The Python fixed-point oracle rounded negative products differently from
   the SystemVerilog package. `tb_gen.py` now uses the RTL's symmetric signed
   rounding rule.

Measured software deployment results for seeds 2007 through 2011 were returns
`1069.24`, `895.67`, `862.73`, `519.05`, and `447.41`. All exceed the historical
Walker threshold of `300`, but none survives the full 1,000-step horizon. The
saved policy checkpoint and artifact action outputs agree within `1.7e-7` on
the same states.

The full local-core engine equivalence test passes. This locks a concrete
sparse behavior-to-RTL path. It does not yet prove continuous adaptive recovery:
the connected artifact freezes policy and G, and the current Gym artifact
runner does not execute the plastic encoder/decoder/transition update equations.
# Golden Adaptive Walker Artifact

The current hardware-facing adaptive artifact is:

```text
runs/golden_walker_integration/walker2d_continuous_adapted_q4_10.npz
```

It was produced by one uninterrupted Walker2d rollout with a step-100 actuator
scale change, fixed policy/value, and Q4.10 local encoder/decoder/transition
updates using batch size 1 and memory size 1.  Paired frozen/adaptive results
improve decoded next-state prediction on all five seeds 2007-2011.

Independent audit report:

```text
runs/golden_walker_integration/adapted_artifact_audit.json
golden_artifact_ready: true
```

The exact deterministic adapted parameter arrays passed reference-role,
local-core-role, learning, direct role, and full five-role engine Verilator
equivalence in:

```text
runs/golden_walker_integration/adapted_rtl_flow/
```

This is the artifact to use for the physical macro flow. The next missing proof
is reusable hard local synapse/neuron macros -> role macros -> five-role parent
GDS. Ordinary RTL hierarchy is insufficient because OpenLane flattens it; the
policy role reached about 11.3 million primitive cells and died during that
flatten pass. Do not substitute the older recovered artifact, whose metadata
only declared one global degree.

All four concrete policy neuron/synapse macro variants subsequently routed to
GDS with zero detailed-route violations. This validates the macro mechanism,
but their measured cell counts rule out stamping one arithmetic-heavy macro per
edge. The next required implementation is one local fan-in core per neuron,
retaining degree-4/8 local weights and local updates. Evidence is archived in
`runs/golden_walker_integration/local_compute_macro_proof.tar.gz`.
