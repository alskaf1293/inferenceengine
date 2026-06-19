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

## Current Software Entry Point

`01_python_rtl/online_pc_engine.py` is the first software reference for this
direction. It wraps `PCNetNLayer` and exposes one small operation object with:

- rates: `alpha`, `gamma`
- boundary vectors: top/input and bottom/output target
- clamp controls: top and bottom
- state reset/preserve behavior
- one or more ticks per operation

Generate the tiny deterministic traces with:

```sh
python3 01_python_rtl/online_pc_engine.py --suite all --out-dir runs/online_engine
```

These traces are intentionally software-only for now. The next step is to add an
RTL checker/testbench path that runs the same operation sequence against the
existing `pc_network_nlayer` substrate.

## CartPole Millidge Bridge

`01_python_rtl/run_cartpole_millidge.py` can now route the CartPole PC kernels
through the online substrate:

```sh
python3 01_python_rtl/run_cartpole_millidge.py online-check
python3 01_python_rtl/run_cartpole_millidge.py online
python3 01_python_rtl/run_cartpole_millidge.py online --export-op-artifact runs/cartpole_online_ops/cartpole_online_ops.npz --export-op-csv runs/cartpole_online_ops/cartpole_online_ops.csv
python3 02_scripts/check_rtl_trace.py --kind cartpole-online-ops --artifact runs/cartpole_online_ops/cartpole_online_ops.npz
python3 02_scripts/rtl_sweep.py --suite cartpole-online-value --generate
python3 01_python_rtl/run_cartpole_millidge.py hybrid --value-backend pc --pc-value-substrate online
python3 01_python_rtl/run_cartpole_millidge.py hybrid --value-backend pc --pc-value-substrate online --pc-optimizer online
python3 01_python_rtl/run_cartpole_millidge.py hybrid --value-backend pc --policy-backend pc --pc-value-substrate online --pc-policy-substrate online --pc-optimizer online
```

The first command checks that `PCNetNLayer` and `OnlinePCEngine` query paths
match exactly on deterministic CartPole-shaped states for both the value and
policy PC kernels. The `online` optimizer uses online engine operations for
clamped value/policy learn steps, then copies the locally updated PC weights
back into the Millidge models.

This is still a bridge, not the final hardware story: the outer CartPole runner
can continue to use replay/history for experiments, but the PC value and policy
kernels now have hardware-shaped query/learn operation paths. The RTL
operation-sequence checker remains the next step.

## Online CartPole Loop

The `online` command is the current software version of the desired engine loop:

```text
observe state
query policy PC ticks
emit action
step environment
compute immediate value and policy targets
learn value PC ticks
learn policy PC ticks
repeat
```

This loop is Millidge-derived, but not a literal reproduction of the paper's
experiment machinery. It deliberately avoids replay memory, history batches,
target networks, and episode-end learning so the outer loop matches the intended
streaming hardware control pattern.

With `--export-op-artifact`, the loop freezes the value/policy initial weights
and records every hardware-shaped query/infer/learn operation. The
`cartpole-online-ops` checker reloads that artifact and replays the operation
stream through `OnlinePCEngine`, proving that the CartPole workload has been
compiled down to the same PC engine API used by the RTL trace path.

The `cartpole-online-value` RTL sweep is the first file-driven replay of that
workload. It generates a compact continuous-state CartPole stream, emits the
value-kernel operation file and theta package, runs `pc_network_nlayer` in RTL,
and checks the RTL value outputs against the frozen artifact.

## Removed MuJoCo Runner

The old MuJoCo TD3/AIF runner and sweep harness are no longer part of the active
tree. Use CartPole-derived online streams as the representative workload source
while the hardware path is being built. The active implementation should stay
centered on `online_pc_engine.py`, `pc_network.py`, `run_cartpole_millidge.py`,
and the RTL operation-sequence checker.

## RTL Online Engine Trace

The first RTL operation-sequence testbench is:

```text
03_rtl/tb/tb_online_engine_trace.sv
```

It drives the existing `pc_network_nlayer` substrate with the same online
operation sequence as `OnlinePCEngine`'s alternating trace: query, clamped
learn, query, clamped learn, query-after-learn. Run it with:

```sh
python3 02_scripts/rtl_sweep.py --suite online-engine
```

The checker entry point is:

```sh
python3 02_scripts/check_rtl_trace.py --kind online-engine --csv runs/online_engine/online_engine_trace.csv
```
