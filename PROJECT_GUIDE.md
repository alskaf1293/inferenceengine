# Project Guide

This repository has one active path:

```text
neutral Walker software learner
-> localized software update with exact parity
-> versioned five-role artifact
-> local fixed-point RTL
-> synthesis and place-and-route
-> post-layout parity
-> GDS
```

Read `ARCHITECTURE_GUARDRAILS.md` first. It is the authoritative contract.
A result is invalid for the inference-engine claim if any applicable guardrail
is unmet or unsupported.

## Active Software Anchor

The source object is the neutral Walker2d learner:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --timesteps 500000 \
  --batch-size 16 \
  --learning-starts 16 \
  --output runs/millidge_m3/warmup_ablation_variational_batch16_learningstarts16_seed7_500k
```

The recorded run achieved mean return `3646.0436`, above the declared
`1500` gait threshold. It starts from neutral network parameters. Its
stabilizers are central replay, random batch-16 sampling, autograd, Adam,
target networks, and automatic entropy adjustment.

That is the only behavioral source object being transformed. Historical
transferred-policy, recurrence, batch-1, and recovery branches are not part of
the active implementation.

## Software-to-Hardware Contract

The modified inference engine preserves the complete stabilized software
learning procedure. Replay, batch 16, Adam, slow targets, entropy adaptation,
and stochastic policy sampling are engine mechanisms, not temporary software
machinery that must be removed before hardware implementation.

Each software operation has one declared hardware correspondence:

| Software mechanism | Required inference-engine implementation |
|---|---|
| Central replay arrays | Bounded component-local SRAM histories beside their owning neurons/tiles |
| Random replay index | Synchronized local address generation with no central sampler or replay-data bus |
| Batch tensor of 16 transitions | Sixteen sequential local recall and PC-settling cycles with weights held fixed |
| Batch gradient mean | Per-synapse gradient accumulator divided by 16 before one committed update |
| Autograd gradient | PC activity, prediction-error transport, and local pre-activity times post-error products for the same objective |
| Adam | Weight, first moment, second moment, and step state plus update arithmetic owned by each synapse |
| Target networks | Slow target weight owned beside each corresponding fast synaptic weight |
| Automatic entropy | Explicitly owned precision/temperature state and update arithmetic |
| Sixty-four policy samples | Sequential local stochastic-policy sampling slots driven by declared random state |
| Software training loop | Fixed hardware phases for live action, experience write, recall, settling, accumulation, and update commit |

The batch implementation is sequential in time but algebraically identical to
the software minibatch: all 16 recalled samples use the same weights, every
synapse accumulates its own 16 contributions, and Adam runs once after the
mean gradient is available. No centralized batch tensor is required.

Replay is likewise distributed rather than removed. Each owner stores only its
own observation, action, reward/preference, successor, or status field. Local
address generators remain synchronized so those fields refer to the same
experience slot. Coordination may carry phase and address information, but it
may not carry experience content or perform a host-selected update.

Neural recurrence is not required by this architecture. Hidden activities and
errors are recomputed from each recalled experience using the current fixed
weights. No centralized transition object or host-computed learning update is
allowed in the final engine.

## Current Evidence

Established:

- The neutral batch-16 Walker source learner passes the gait threshold.
- The neutral transition/G/policy learner with precision-gated,
  dimension-normalized Millidge transition surprise passes at 300k steps for
  seeds 1 and 7, with final means 3141.2503 and 3026.9189. Seed 42 fails with
  final mean 853.8462, so the recorded pass rate is two of three seeds.
- Extending coupled seed 42 from scratch to 500k produces final mean 1747.3332.
  On a shared 20-episode evaluation set, its mean improves from 912.3296 at
  300k to 1510.9046 at 500k, with full-horizon survival improving from 0/20 to
  15/20. All three tested coupled seeds therefore acquire by 500k or earlier.
- A matching uncoupled seed-42 control also fails at 300k and later acquires,
  showing that the difficult trajectory is not unique to transition coupling.
- Updating the policy every second batch strongly stabilizes seed 42: its
  shared 20-episode mean rises from baseline 1510.9046 to 3463.4350 and its
  return standard deviation falls from 866.1327 to 306.0922. This candidate
  does not generalize: seed 7 scores 844.7613 with zero full horizons, while
  seeds 1 and 42 pass. It is an ablation, not the active rule.
- Reducing only policy learning rate to 0.0001 passes the common 20-episode
  final evaluation for all three tested coupled seeds: 1902.3913 for seed 1,
  3596.6311 for seed 7, and 2630.9996 for seed 42. This is tested final-policy
  robustness, not monotonic training or elimination of transient failures.
- Behavior-neutral diagnostics identify the transient failure mode: G can be
  accurate on replay yet overvalue behavior induced by the changing policy.
  Real failed experience then enters replay, corrects G, and permits recovery.
- A five-head bootstrap G ensemble shows elevated mean disagreement at the
  known seed-7 and seed-42 overvaluation events, but its per-state/action error
  ranking is inconsistent and sometimes worse than a shuffled control. It is
  an observer-only negative result; no uncertainty policy gate is accepted.
- Distributed field memories reproduce selected observation, action,
  successor, reward, and terminal fields from owner-local storage.
- Sequential accumulation reproduces the batch-16 gradient mean.
- Per-synapse Adam arithmetic matches the software reference.
- Per-synapse slow target copies match the software reference.
- Explicit temperature/precision updates match the software reference.
- Local dense and two-layer error-gradient calculations match autograd.
- Walker critic/G and variational-policy local gradients match autograd.
- One integrated local update and an eight-update local trajectory match the
  central reference within their declared tolerances.
- The checked-in local memory, synapse, neuron, and network-slice RTL tests pass.
- A generated five-role local RTL shell can be elaborated and verified.

Not established:

- Fixed-budget seed robustness and checkpoint retention are not established;
  one of three coupled runs fails at 300k and seed-42 evaluations remain
  highly variable across checkpoints and evaluation resets.
- Policy learning rate 0.0001 is the first tested update-timescale change to
  pass the final common-20 mean threshold across all three coupled seeds.
- Training remains nonmonotonic; temporary off-support G overvaluation still
  occurs and no convergence guarantee has been established.
- No tested uncertainty signal yet identifies off-support G error accurately
  enough to control policy updates.
- The complete 500k Walker acquisition has not run through one integrated
  localized software engine.
- A five-role active latent encoder/decoder path has not acquired the gait.
  The passing encoder/decoder result is an auxiliary observer.
- The active local learner has not yet been quantized and exported as the final
  versioned hardware artifact.
- Full behavioral RTL parity, post-layout parity, and final GDS metrics remain
  open.
- The primary continuous perturbation-and-recovery guardrail has not yet been
  passed by that same final implementation.

## Files

```text
scripts/inference_engine.py  active learner and localization/parity audits
scripts/main_flow.py         local bridge, artifact, RTL, and physical flow
scripts/openlane_flow.py     OpenLane preparation and execution
rtl/                         checked-in local hardware primitives
tb/                          primitive RTL tests
EXPERIMENT_RESULTS.md        chronological ledger, including retired work
EXPERIMENTS_SECTION.tex      current paper-ready experimental summary
```

## Active Commands

Run all software localization audits and write the integration manifest:

```bash
python3 scripts/main_flow.py \
  --run-local-inference-bridge \
  --local-inference-bridge-output \
  runs/millidge_m3/local_inference_bridge_manifest.json
```

Run the checked-in local RTL stack:

```bash
python3 scripts/main_flow.py --run-local-rtl-stack
```

Generate and verify the small five-role local RTL shell:

```bash
python3 scripts/main_flow.py --run-generated-local-rtl-engine
```

Audit an exported artifact:

```bash
python3 scripts/main_flow.py \
  --artifact runs/<artifact>.npz \
  --audit-artifact-only
```

Generate reference and local-core role RTL and run equivalence:

```bash
python3 scripts/main_flow.py \
  --artifact runs/<artifact>.npz \
  --emit-local-core-role-rtl
```

Prepare or run the role-macro physical flow only after the artifact and RTL
parity gates pass:

```bash
python3 scripts/main_flow.py \
  --artifact runs/<artifact>.npz \
  --emit-local-core-role-rtl \
  --prepare-openlane --run-openlane \
  --prepare-role-parent --run-role-parent
```

## Acceptance Order

1. Reproduce the neutral Walker source result.
2. Run the same learner through one integrated localized software update path.
3. Reproduce gait acquisition with that localized path.
4. Export one versioned artifact containing all required owned state.
5. Establish bit-exact software-to-RTL parity for forward and learning ticks.
6. Establish synthesis and post-layout trace parity.
7. Run one continuous embodied perturbation experiment with the same engine:
   recorded perturbation, meaningful failure, and sustained recovery without a
   reset, checkpoint reload, external controller, or action remapping.
8. Report area, timing, power, on-chip state, traffic, and control-tick latency
   from that finalized implementation.

No later gate can substitute for an earlier one.
