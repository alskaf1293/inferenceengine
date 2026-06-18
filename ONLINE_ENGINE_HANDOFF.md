# Online Inference Engine Handoff

## Direction

Move away from the current replay/history-centered Millidge experiment as the hardware target. The inference engine should be a streaming online predictive-coding substrate:

- no replay buffer as a core hardware concept
- no episode-level training phase as a core hardware concept
- no batch optimizer as the central story
- every input/control step can update neural states and weights immediately

The Millidge/DeepActiveInference loop is useful context, but the tapeout target is not a hardcoded CartPole or Gym learner. The target is a reusable online PC network engine that can run query/inference and learning through clamps, local prediction errors, and tick dynamics.

## Software First

Build a software reference for the online engine before writing new RTL. The software API should expose hardware-shaped operations, not high-level RL calls:

- reset or preserve PC states
- load/clamp input/top vector
- optionally load/clamp output/bottom target or error vector
- set rates such as `alpha` and `gamma`
- run one or more ticks
- read output/bottom state
- update weights locally when learning is enabled

In this framing:

- query/inference means weights fixed, states settle
- learn means the same substrate runs with learning enabled and appropriate clamps/error signals
- the difference is rates and boundary conditions, not a separate algorithmic phase

## Reuse Existing Verifier

Use `01_python_rtl/pc_network.py` as the software verifier/reference for the RTL substrate. In particular, preserve alignment with:

- `PCNetNLayer`
- `Layer.tick`
- `tick_parallel`
- clamp-top / clamp-bottom semantics
- layer ordering bottom-to-top
- local prediction error and backflow behavior

Do not invent a disconnected simulator for the online engine. The online software reference should wrap or extend the existing PC network verifier so generated traces can be compared directly against RTL.

## Reuse Existing RTL

The new RTL work should use the existing `03_rtl` code as the starting substrate, not replace it wholesale. Relevant existing pieces include:

- neuron/layer predictive-coding RTL primitives
- `pc_network_nlayer`-style scheduling
- existing testbenches under `03_rtl/tb`
- trace-generation and sweep infrastructure under `02_scripts/rtl_sweep.py`
- existing run artifacts under `runs/rtl_*`

The next RTL step should be an online engine wrapper/controller around the current PC network substrate, with a minimal command/tick interface that mirrors the software reference.

## Desired Bridge

The bridge should be:

```text
online software engine API
  -> PCNetNLayer / pc_network.py execution
  -> golden traces
  -> existing RTL PC network execution
  -> RTL trace comparison
```

The goal is for the same online operation sequence to run in Python and RTL.

## Important Design Constraint

Do not center the design around:

- `run_cartpole_millidge.py` replay updates
- `History` batches
- `memory` replay buffer
- episode-end policy updates
- TD replay batches

Those are useful for understanding the Millidge Julia implementation, but they are not the inference-engine hardware substrate. The engine should be able to run continuously on streams of inputs, outputs, targets/errors, and modulatory rates.

## Near-Term Work Items

1. Define the minimal online PC engine operation set in Python.
2. Implement it using `PCNetNLayer` from `pc_network.py`.
3. Create tiny deterministic online traces: query-only, clamped learn, alternating query/learn.
4. Compare those traces against existing RTL primitives where possible.
5. Only then add or modify RTL wrapper/control logic to execute the same online operation sequences.

