# Repository Map

This repository has one destination and two evidence lines that have not yet
been joined completely.

## Destination

```text
demonstrated online behavior
-> bit-exact fixed-point engine
-> cycle-accurate RTL
-> synthesis and place-and-route
-> post-layout behavioral replay
-> GDS with measured latency, area, power, and traffic
```

The final claim requires the same implementation to preserve bounded OOD
adaptation and perturbation recovery. A software result, isolated RTL test, or
GDS file is not sufficient by itself.

## Current Evidence Lines

### Golden deployment artifact

`runs/golden_walker_integration/walker2d_continuous_adapted_q4_10.npz`

This is the current artifact-driven software-to-RTL-to-physical-flow anchor.
It uses fixed policy and `G`, with online encoder/decoder/transition updates.
Its schema, quantization, locality, provenance, and deterministic role checks
pass. The strengthened behavioral recovery contract currently fails because
the embedded evidence does not establish behavioral degradation, adaptive
recovery, and a matched frozen failure. Full physical macro composition and
post-layout behavioral replay also remain incomplete.

### RL/AIF local-engine path

`01_python_rtl/rl_aif_equivalence.py`

This establishes RL/AIF objective and update equivalence, autonomous neural
reactivation, gait acquisition, OOD/fall-recovery experiments, and the newer
synapse-local adaptive-PC update path. The local adaptive update is now
verified in RTL at real Walker dimensions, including shared-state
inference-update-inference tests. Its synapse-local from-neutral gait run has
not yet passed the behavioral acceptance gate, so it is not yet the golden
deployment source.

These paths must not be described as already unified.

## Read In This Order

1. `ARCHITECTURE_GUARDRAILS.md` - permanent architectural constraints.
2. `REPOSITORY_MAP.md` - scope and evidence boundary.
3. `GOLDEN_WALKER_VERIFICATION.md` - final acceptance gates.
4. `PROOFS.md` - RL/AIF/local-engine equivalence argument.
5. `EXPERIMENT_RESULTS.md` - detailed chronological evidence and failures.
6. `runs/README.md` - retained artifacts and regeneration commands.

## Active Source

```text
01_python_rtl/inference_engine.py
    Predictive-coding equations and the compact streaming engine reference.

01_python_rtl/experiments.py
    Artifact-driven deployment, retained fixed-G artifact generation,
    source-policy baselines, rendering, and the golden adaptive experiment.

01_python_rtl/rl_aif_equivalence.py
    RL/AIF equivalence, local acquisition, recovery, and update captures.

01_python_rtl/artifact.py
    Artifact schema and task export.

02_scripts/main_flow.py
    RTL generation, equivalence tests, and physical-flow orchestration.

02_scripts/manifest.py
    Artifact-to-local-topology manifest conversion.

02_scripts/tb_gen.py
    Fixed-point reference simulation and testbench generation.

02_scripts/openlane_flow.py
    Role macro and parent physical-flow support.

02_scripts/verify_deployment_artifact.py
    Independent deployment-artifact acceptance audit.
```

## Generated Data

`runs/` is evidence and input storage, not source code. Keep compact accepted
artifacts, reports, videos, RTL/testbench source archives, GDS/LEF, and signoff
metrics. Delete Verilator object directories, Python caches, and reproducible
OpenLane intermediates after recording their results.

## Historical Material

`EXPERIMENT_RESULTS.md` intentionally records failed and superseded research
paths. Historical evidence is not an active implementation contract. In
particular, action remapping is prohibited and no longer has an executable CLI
mode.

The active software CLIs also no longer expose the superseded PPO-to-G fitting,
teacher-recovery, recovery-phase remapping, or hand-tuned HalfCheetah PC/AIF
gait-search paths. Their provenance remains available in Git history.

The hardware CLI likewise omits the superseded isolated Q7.16
control/MAC/policy/learning experiments and Q11.20 mixed-role experiments.
Their stronger replacements are the complete local-core engine comparison and
adaptive-PC captured-update audits.
