# Project Guide

## Direction

The project is moving toward a bridge between **software-acquired gait** and a
**local predictive-coding inference engine implemented in hardware**:

```text
AVG online learner in software
-> acquire and validate a Walker gait
-> export a versioned five-role artifact
-> compile the artifact into local PC inference-engine RTL
-> establish software/RTL and post-layout parity
-> evaluate the hardware engine on the same gait and online task
```

The software learner and hardware engine have distinct jobs. AVG is intended
to acquire behavior online, updating from the current experience without
minibatches, replay, target networks, or SAC-style optimizer machinery. The
five-role local PC engine is the deployment path that consumes the learned
artifact. The handoff must preserve the behavior and specify how software
parameters and state map to the hardware roles.

This is the **target architecture**, not a claim that the full bridge already
works. AVG is not yet implemented and validated as the gait learner in this
repository. Do not describe AVG gait acquisition, an AVG-produced artifact, or
AVG-to-RTL parity as completed until those gates pass.

## Current State

### Software learner

[`scripts/inference_engine.py`](./scripts/inference_engine.py) contains the
existing Walker learner and audits. Its gait-acquisition path is a Millidge/
SAC-style reference with replay, minibatches, Adam, warmup, and target
networks. Historical experiments report successful software gait acquisition
and successful transfer to a five-role software engine. This is useful
historical behavior evidence, but it is **not AVG**, and those stabilizers are
not requirements for the planned AVG learner or final PC hardware.

Implement and evaluate AVG as a distinct online learner. Preserve its
per-experience update semantics: do not add replay, minibatch aggregation,
or target networks. The AVG paper's Walker2d configuration does use Adam,
with one optimizer update per transition and betas `[0.0, 0.999]`; this is
part of the reference algorithm rather than a replay/minibatch mechanism.
Implementations should match the paper's equations, state, and update timing;
the name alone is not a sufficient algorithm specification.

[`scripts/avg_replication.py`](./scripts/avg_replication.py) is the separate
Walker2d-v4 reproduction runner. Its defaults match the paper's selected
Walker2d hyperparameters and 30-run, 10-million-step-scale protocol. Short
smoke runs are useful for checking the implementation, but do not reproduce
the reported result.

### Local PC hardware

[`scripts/main_flow.py`](./scripts/main_flow.py) is the restored five-role
Q4.10 artifact-to-RTL flow. It can create role topologies and reference RTL,
generate Python-reference testbenches, and optionally invoke Verilator and
OpenLane. Its current default input is
[`cartpole_five_role_smoke.npz`](./runs/smoke_test_cartpole/cartpole_five_role_smoke.npz),
which checks the flow on a small CartPole artifact; it is not a Walker gait
artifact.

The root `rtl/` and `tb/` prototype trees have been removed. The flow writes
generated RTL and testbenches beneath its output directory (by default under
`runs/`). The current checkout does not retain the historical Walker
checkpoints, Walker role artifacts, or GDS outputs. Historical physical-flow
results in [`EXPERIMENT_RESULTS.md`](./EXPERIMENT_RESULTS.md) document routed
designs and GDS milestones, but distinguish routing/GDS from complete,
antenna-clean signoff and from a fully integrated adaptive five-role engine.

The default five-role Q4.10 artifact flow is separate from optional adaptive
PC audit modes in `main_flow.py`. Those older modes are not the planned AVG
learner and must not be treated as proof that AVG learning is implemented in
the RTL.

## The Software-to-Hardware Contract

The bridge should be explicit and testable:

1. **Behavior contract:** declare the Walker task, observation/action
   preprocessing, action postprocessing, evaluation seeds, horizon, and gait
   threshold.
2. **AVG learner contract:** record the exact update equations, online state,
   precision, and when each update occurs. The learner consumes each
   experience once and updates online; no replay/minibatch/target-network
   machinery is introduced by default.
3. **Artifact contract:** export a versioned artifact with metadata, role
   names, tensor shapes, activation conventions, numeric format, and all
   parameters/state required by the handoff. Reject missing or inconsistent
   fields explicitly.
4. **Mapping contract:** map the learned model and any required online state
   into the five roles—encoder, transition, decoder, policy, and value/G—and
   document which roles are active, frozen, or absent for the selected AVG
   formulation.
5. **Parity contract:** compare artifact inference, fixed-point software
   reference, generated RTL, and (when available) post-layout behavior on
   identical inputs and update sequences.
6. **Embodied behavior contract:** run the same declared gait and perturbation
   evaluations through software and hardware paths. Report failures and
   limitations, not only successful seeds.

Do not force AVG into an existing five-role schema if its equations or state
do not match. If mapping requires a role, state, or update rule absent from the
current hardware flow, identify that gap and add it deliberately.

## Active Commands

Inspect the current artifact-to-RTL interface:

```bash
python3 scripts/main_flow.py --help
```

Generate Q4.10 role RTL and Python-reference testbenches from the retained
smoke artifact, without running HDL simulation:

```bash
python3 scripts/main_flow.py \
  --skip-verilator \
  --skip-learn \
  --out-dir /tmp/five-role-smoke
```

Run the flow on a future AVG-exported artifact:

```bash
python3 scripts/main_flow.py \
  --artifact runs/<avg-walker-artifact>.npz \
  --out-dir runs/<avg-walker-flow>
```

The AVG artifact path above is a placeholder until the learner and exporter
exist. Run physical preparation or routing only after the artifact contract,
role mapping, behavior checks, and RTL parity are established. Check
`main_flow.py --help` for supported options; do not rely on old guide commands
for flags that are not present in the current CLI.

## Acceptance Order

1. Specify AVG precisely from its source equations or reference implementation.
2. Implement the online learner without unrequested replay, minibatches,
   target networks, or SAC-specific machinery.
3. Demonstrate Walker gait acquisition with repeatable evaluation and report
   seed variation, failures, and the predeclared gait threshold.
4. Define and validate the versioned AVG artifact and its preprocessing and
   postprocessing contract.
5. Map the artifact to the five-role PC engine, documenting any mismatch
   between AVG and the current role/update interfaces.
6. Establish fixed-point software-reference and RTL forward/update parity.
7. Establish post-layout parity and report physical metrics and signoff
   caveats.
8. Evaluate the resulting engine on the same gait and predeclared online
   perturbation task without silently adding an external RL controller or
   changing the evaluation contract.

No downstream hardware or routing result substitutes for demonstrating that
AVG acquires the behavior, and no software gait result substitutes for proving
the hardware mapping.

## Project Records

- [`EXPERIMENT_RESULTS.md`](./EXPERIMENT_RESULTS.md): chronological evidence,
  including historical successes, failures, and physical-flow caveats.
- [`scripts/inference_engine.py`](./scripts/inference_engine.py): existing
  SAC-style Walker learner and software audits; not the AVG implementation.
- [`scripts/main_flow.py`](./scripts/main_flow.py): five-role Q4.10 artifact,
  RTL, testbench, and physical-flow entry point.
- [`scripts/openlane_flow.py`](./scripts/openlane_flow.py): OpenLane and
  physical-flow helpers.
