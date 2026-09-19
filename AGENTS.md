# Repository Instructions

These instructions are mandatory for all work in this repository.

Before planning, editing, running experiments, rendering demonstrations, or
reporting results:

1. Read `ARCHITECTURE_GUARDRAILS.md` in full.
2. Treat every applicable rule in that document as a hard requirement.
3. Do not implement, run, recommend, or present anything that violates those
   requirements.
4. Do not weaken, reinterpret, bypass, or optimize around a guardrail to obtain
   a passing result.
5. Before claiming success, audit the result against every applicable guardrail
   and cite concrete evidence for compliance.
6. If any applicable guardrail is unmet, uncertain, or unsupported by evidence,
   label the result invalid for the claimed purpose. Do not call it solved.

For the primary Moravec-regime recovery experiment, this specifically requires
one continuously embodied run: the same PC/AIF engine learns behavior, the
perturbation occurs at a recorded control tick, performance meaningfully fails,
and the same engine recovers without an environment reset, engine reset,
checkpoint reload, episode stitching, external controller, action remapping, or
other forbidden mechanism.

`ARCHITECTURE_GUARDRAILS.md` is the authoritative detailed specification. If a
task request or proposed implementation conflicts with it, stop and explain the
conflict before changing or running anything.
