# Inference Engine Project Guide

This guide combines the stable parts of:

- `README.md`
- `RESULTS_INDEX.md`
- `CHAT_HANDOFF.md`
- `EFFICIENCY_STATEMENT.md`

It is intended as the single high-level orientation document.  The original
files can remain as source-specific references, but this is the easiest place
to understand what the repository is, what is proven, how to run the core
checks, and what the efficiency claim actually is.

## Project Purpose

This repository is organized around one main verification path:

```text
Python task artifact
  -> local-neighbor topology manifest
  -> generated local-neighbor RTL
  -> Verilator Python-equivalence testbench
  -> OpenLane/GDS
```

The point is to keep the Python behavior, RTL behavior, and physical layout
flow tied to the same predictive-coding network description.

The active hardware direction is not a hardcoded CartPole learner and not a
conventional host-programmed accelerator.  The target is an online
predictive-coding network substrate that can run query, inference, and learning
through:

- top/input clamps
- optional bottom/output target clamps
- local prediction errors
- local weight updates
- tick dynamics
- hardware-shaped operation streams

The design should not be centered on replay buffers, episode-end learning,
history batches, TD replay batches, or batch optimizers.  Those are useful
lineage and comparison machinery, but they are not the hardware substrate.

## Non-Negotiable Hardware Invariant

The project target is learning hardware.  Do not redefine the tapeout/product
goal as a fixed-weight inference accelerator.

Any physical implementation proposed as the main project direction must preserve
online predictive-coding learning semantics:

- learned weights/theta must be mutable in hardware
- local prediction errors must be computed in hardware
- local weight updates must occur in hardware under an explicit learning rate
- query/inference/learn operation streams must remain part of the contract
- learned state/synapses must persist across environment steps

Fixed-point or fixed-weight inference-only blocks may be kept only as explicitly
labeled negative experiments, calibration baselines, or throwaway routing
probes.  They must never be described as the product target, tapeout target, or
replacement for the online-learning PC substrate.  Do not remove this invariant
unless the project itself is deliberately abandoned or renamed.

## Repository Structure

```text
01_python_rtl/      Python reference dynamics and experiment runners
02_scripts/         Bridge scripts, sweep harnesses, RTL/Python checkers
03_rtl/             SystemVerilog RTL, testbenches, generated RTL packages
DeepActiveInference/
                    Upstream/reference Julia Deep Active Inference code
runs/               Small checked-in fixtures/evidence; bulk output is ignored
python_runs/        Ignored local Python experiment outputs
```

Main flow files:

```text
01_python_rtl/cartpole_trace.py
  writes CartPole .npz artifacts with weights, ops, and local masks

02_scripts/local_neighbor_rtl.py
  turns widths/degree or a .npz artifact into a local topology manifest
  turns that manifest into generated local-neighbor RTL

02_scripts/local_neighbor_verify.py
  generates RTL testbenches from the same manifest

02_scripts/run_test.sh
  runs the Verilator checks

02_scripts/physical/openlane/pc_local_neighbor_q4_10/
  runs the local-neighbor RTL through OpenLane
```

Supporting / older baseline files:

```text
01_python_rtl/online_pc_engine.py
01_python_rtl/pc_network.py
01_python_rtl/run_cartpole_millidge.py
02_scripts/generate_pc_tile_q4_10.py
02_scripts/pc_tile_q4_10_trace.py
03_rtl/core/nc_neuralcomputer_q4_10.sv
03_rtl/core/nc_neuralcomputer_q4_10_lite.sv
03_rtl/core/pc_tile_q4_10.sv
03_rtl/generated_cartpole/*_q4_10.sv and 03_rtl/generated_local_neighbor/*_q4_10.sv
03_rtl/tb/
```

The active RTL direction is Q4.10 fixed-point. The old Berkeley HardFloat
float32 dependency has been removed from the active tree.

## Core Software And RTL Contract

The current software reference is:

```text
01_python_rtl/online_pc_engine.py
```

It defines:

- `OnlinePCOp`: one hardware-shaped operation packet
- `OnlinePCEngine`: a streaming wrapper around `PCNetNLayer`

The operation fields are the intended RTL command contract:

```text
name
ticks
alpha
gamma
top vector
bottom vector
clamp_top
clamp_bottom
reset_state
```

The active bridge is now:

```text
.npz artifact with weights + local masks
  -> local-neighbor topology manifest
  -> generated Q4.10 local RTL
  -> generated Python-equivalence testbench
  -> Verilator PASS
  -> OpenLane/GDS
```

The current RTL substrate is:

```text
03_rtl/core/pc_tile_q4_10.sv
  neuron_core_single_back_q4_10
  neuron_core_single_back_q4_10_lite
  generated CartPole Q4.10 tile wrappers
```

The current command wrapper is:

```text
03_rtl/core/pc_tile_q4_10.sv
```

It is intentionally local: tile-held state/backflow memories, fixed Q4.10
rates/clamps, autonomous neuron sweeps, and debug readback for trace checks.

## CartPole Online Path

The current software version of the desired hardware-facing loop is:

```sh
python3 01_python_rtl/run_cartpole_millidge.py online
```

The loop is:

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

This is based on the referenced deep active-inference loop, but it deliberately
avoids replay memory, history batches, target networks, and episode-end
learning so the outer loop matches the intended streaming hardware control
pattern.

`CartPoleOnlineTrace` records the loop as hardware-shaped ops, such as:

```text
cartpole_policy_query
cartpole_value_query_current
cartpole_value_query_next
cartpole_policy_query_next
cartpole_value_infer
cartpole_value_learn
cartpole_policy_infer
cartpole_policy_learn
```

The trace artifact freezes initial value/policy weights and records the
operation stream so RTL can replay the same workload from the same starting
point.

## Algorithm-1 RTL Story

The target RTL story follows the shape of the referenced Algorithm 1, with every
learned network represented as an online predictive-coding subnetwork:

```text
Q_theta(s | o)       observation encoder / state inference PC network
p_theta(o | s)       observation decoder / likelihood PC network
p_phi(s' | s, a)     transition PC network
Q_xi(a | s)          policy PC network
G_psi(s, a)          bootstrapped EFE/value PC network
```

The engine should be described as an embodied online PC machine:

```text
observation/reward boundary conditions
  -> clamp/query relevant PC subnetworks
  -> act
  -> clamp/query next observation/state
  -> compute local scalar targets/terms outside or at the boundary controller
  -> learn each PC subnetwork through clamped online PC ticks
  -> keep local theta/bias synapses alive across environment steps
```

Current implementation status:

```text
Q_theta(s | o):       PC encoder first version present for CartPole
p_theta(o | s):       PC decoder first version present for CartPole
p_phi(s' | s, a):     PCTransitionModel first version present
Q_xi(a | s):          PCPolicyModel present
G_psi(s, a):          PCValueModel used as EFE/value proxy
Algorithm 1 target:   first named scalar target builder present
RTL scalar terms:     transition/decoder/bootstrap/EFE target block present
RTL replay:           five-kernel PC op replay passes
```

The current RTL story has all five Algorithm-1 network roles represented as
online PC subnetworks.  It is still not the complete paper algorithm because
the full EFE/VFE distributional term construction remains approximate.

## Main Verification Flow

For the current local-neighbor path, the shortest correct story is:

```text
Python produces the artifact:
  runs/cartpole_online_ops/cartpole_online_ops.npz

The artifact becomes a local-neighbor manifest:
  02_scripts/local_neighbor_rtl.py topology --artifact ... --kernel policy

The manifest becomes RTL:
  02_scripts/local_neighbor_rtl.py generic --topology-json ...

The same manifest becomes the expected testbench:
  02_scripts/local_neighbor_verify.py equiv-tb --topology-json ...

Verilator checks RTL against the Python reference:
  02_scripts/run_test.sh ...

OpenLane takes that same manifest/RTL shape to GDS:
  02_scripts/physical/openlane/pc_local_neighbor_q4_10/run_openlane.sh
```

Recent end-to-end local proof:

```text
Python .npz -> local manifest -> local RTL -> Verilator PASS -> OpenLane SUCCESS
```

The generated GDS from that proof was:

```text
/tmp/ol_cartpole_locality_verify/runs/cartpole_policy_local_route/results/signoff/cartpole_policy_local.klayout.gds
```

That run completed routing with 0 TritonRoute violations. DRC/LVS/antenna
signoff are later gates for that candidate.

## Older Dense CartPole Baseline

The older dense/tile CartPole flow is still useful as a reference, but it is not
the main path for locality:

```text
runs/cartpole_online_ops/cartpole_online_ops.npz
  -> 02_scripts/generate_pc_tile_q4_10.py
  -> 03_rtl/generated_cartpole/
  -> 02_scripts/pc_tile_q4_10_trace.py
  -> 03_rtl/tb/tb_cartpole_*.sv
  -> 02_scripts/run_test.sh
  -> 02_scripts/physical/openlane/pc_tile_q4_10/
```

## What Is Proven

The clean engineering milestone is:

```text
We replaced the backprop networks in Algorithm 1 with PC networks,
including encoder/decoder/transition/policy/G, with mortality-style local
learning and reset semantics, and we can show it running in RTL on CartPole.
```

This does not mean every mathematical term in the reference paper is implemented
exactly.  It means the learned network roles in the Algorithm-1 loop are
represented by local predictive-coding subnetworks, and the CartPole hardware
path can run the observe/infer/act/update cycle through RTL.

The current proof stack covers:

```text
Q4.10 tile smoke
Q4.10 tile dynamics
generated CartPole value-l0 tile trace
fixed-point q-format validation
Q4.10 area attribution summaries
```

Compact result categories:

```text
PASS CartPole online op artifact replays through OnlinePCEngine
PASS CartPole AIF scalar terms match artifact formula
PASS mixed online engine top RTL ops match op artifact
PASS environment-loop RTL owns argmax policy probabilities and matches non-value kernels
PASS CartPole machine trace format is complete and internally consistent
PASS PC learn audit: all five kernels update behavior and RTL matches Python audit probes
PASS long Algorithm-1 replay sweep
```

The learning audit is the most important local-learning evidence.  In the
compact seed-42 proof, all five local PC kernels changed behavior after their
learn operation:

```text
encoder
decoder
transition
policy
value/G
```

## What Is Not Yet Proven

This is not yet a fully paper-faithful implementation of the reference algorithm.

The current Algorithm-1 target is intentionally practical and hardware-shaped:

```text
epistemic term  ~= transition prediction error
ambiguity term  ~= decoder reconstruction error
G target        ~= reward + epistemic - ambiguity + discounted future G
policy update   ~= target-logit / clamp-style PC learning
```

The paper's full variational free-energy expression contains log observation
likelihood, KL terms between predicted and inferred state distributions, action
posterior/precision terms, and policy entropy terms.  The current engine
exposes and verifies a named scalar approximation of those roles, not the exact
full distributional math.

This is also not yet a general mortal Algorithm-1 engine.  The current engine
is still CartPole-shaped:

```text
state/observation width = 4
action width = 2
small hidden widths in proof artifacts
fixed five-kernel schedule
generated theta package used as verification scaffolding
RTL trace formats specialized to the current loop
```

## Learned Memory And Reset Semantics

The reset story is:

```text
environment episode reset:
  resets Gym/CartPole world state
  does not reset learned value/policy/transition weights

engine learned memory:
  theta/bias weights
  persist across steps and episodes as local synaptic state

engine transient activity:
  x_state, local prediction-error scratch, backflow scratch
  may be reset between ops/episodes while weights persist
```

The Q4.10 tile path keeps state reset local to tile/neuron state:

```text
pc_tile_q4_10.state_reset_i
  -> neuron_core_single_back_q4_10.state_reset_i
  -> tile-local x/back/back_vec state
```

The reset clears transient neuron state/scratch and returns neurons to idle,
but intentionally does not rewrite `theta`.

Mortal-computation boundary:

```text
each neural core owns its scalar state, prediction error, and synaptic weights
weights are local physical state, not centralized parameter memory
learning happens by local update dynamics under clamping/rate boundary conditions
task structure is imposed through connectivity, parameters, and boundary conditions
```

Compile-time theta presets and generated testbench data are verification
scaffolding, not the intended architectural interface.

## Efficiency Statement

The efficiency claim is not that this project universally beats GPUs.

The claim is:

```text
For online active-inference control, task latency scales mainly with tick count
and worst local fan-in/fan-out, while energy benefits from keeping weights and
state local instead of repeatedly moving them through global memory.
```

For the current RTL neuron core:

```text
prediction over N inputs:      N + 1 cycles
error:                         1 cycle
back-sum over M inputs:        M cycles
back-vector over N outputs:    N cycles
weight update over N+bias:     N + 1 cycles
state update:                  1 cycle
```

So:

```text
cycles_per_tick_layer = 3N + M + 4
network_cycles_per_tick = max_layer(3N_layer + M_layer + 4)
task_time = task_ticks * network_cycles_per_tick / clock
```

For dense width `H`:

```text
CPU/GPU streamed dense work:  O(H^2)
local tick latency:           O(H)
local area/energy:            O(H^2)
```

Approximate movement-energy ratio:

```text
local register/SRAM-like access:  5-20 pJ
global/DRAM access:              500-1000 pJ
```

So, for the same active touches:

```text
global movement costs about 25x-200x more energy than local access
```

The companion workbook is:

```text
inference_engine_efficiency_model.xlsx
```

## Scaling And Task Interpretation

CartPole:

```text
small fan-in/fan-out
tens-of-microseconds estimated tick-loop time
correctness and execution-model proof
```

Humanoid-scale control:

```text
H=256:   task time roughly 0.25 ms at 60 ticks / 250 MHz
H=512:   task time roughly 0.49 ms at 60 ticks / 250 MHz
H=1024:  task time roughly 0.98 ms at 60 ticks / 250 MHz
```

This is the likely near-term efficiency target: one embodied agent, batch size
one, continuous observe-infer-act-update, and local learning.

Larger world models:

```text
H=2048 active tile:  roughly 1.31 ms at 80 ticks / 500 MHz
H=4096 active tile:  roughly 2.62 ms at 80 ticks / 500 MHz
H=8192 active tile:  roughly 5.24 ms at 80 ticks / 500 MHz
```

The phrase **active tile** matters.  A naive monolithic world model that
activates every parameter every step is not the target.  The scalable path is
latent, tiled, sparse, or gated active computation.

## Distribution Shift

The distribution-shift advantage is not magic generalization.  It comes from
fast local adaptation.

Conventional deployment often looks like:

```text
train offline -> freeze policy/model -> deploy
```

This engine is designed for:

```text
continuous inference
local state settling
local weight updates
persistent learned synaptic state
```

So distribution shift can be less brutal when the shift is within the model's
reachable structure: sensor drift, dynamics changes, terrain/load changes,
morphology calibration, latent-state mismatch, and policy/value recalibration.

It can still fail if the model cannot represent the new regime, if local
updates destabilize, or if the wrong active module is engaged.

## Canonical Commands

Main local-neighbor artifact flow:

```sh
python3 02_scripts/local_neighbor_rtl.py topology \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
  --kernel policy \
  --degree 4 \
  --out-json runs/cartpole_online_ops/cartpole_policy_local_topology.json
```

```sh
python3 02_scripts/local_neighbor_rtl.py generic \
  --topology-json runs/cartpole_online_ops/cartpole_policy_local_topology.json \
  --module cartpole_policy_local_q4_10
```

```sh
python3 02_scripts/local_neighbor_verify.py equiv-tb \
  --topology-json runs/cartpole_online_ops/cartpole_policy_local_topology.json \
  --module cartpole_policy_local_q4_10
```

OpenLane local-neighbor flow:

```sh
TOPOLOGY_JSON=runs/cartpole_online_ops/cartpole_policy_local_topology.json \
02_scripts/physical/openlane/pc_local_neighbor_q4_10/run_openlane.sh
```

Older dense CartPole tile trace:

```sh
02_scripts/pc_tile_q4_10_trace.py \
  --kernel value \
  --layer 0 \
  --ticks 5 \
  --out-json runs/cartpole_tile_q4_10_trace/value_l0_trace.json
```

Lightweight Python syntax checks:

```sh
PYTHONPYCACHEPREFIX=/private/tmp/inferenceengine_pycache \
python3 -m py_compile 01_python_rtl/*.py 02_scripts/*.py 03_rtl/gen_theta_init_pkg.py
```

## Canonical Result Artifacts

Most experiment output is generated and ignored by git.  Do not treat every
local CSV as permanent evidence.

Retained / important result families:

```text
runs/cartpole_online_ops/cartpole_online_ops.{npz,csv}
runs/cartpole_online_ops/cartpole_online_trace.csv
runs/cartpole_tile_q4_10_trace/value_l0_trace.json
runs/qformat_validation/
runs/synth/q4_10_area_attribution/summary.{json,md}
```

Machine trace artifact format:

```text
cartpole_machine_trace_v1
```

Each step records:

```text
episode, step
observation, next_observation
reward, action, done
reset_before_step
scalar_terms
kernel_outputs
reset_markers
learned_weight_checksums
```

Top-level trace metadata records initial/final checksums for every local PC
kernel:

```text
encoder
decoder
transition
value / G_psi
policy
```

## Testbench Files

`03_rtl/tb/` is source, not result output.  Keep it separate from `runs/` and
`python_runs/`.

Active benches after the fixed-point cleanup:

```text
tb_pc_tile_q4_10_smoke.sv
tb_pc_tile_q4_10_dynamics.sv
tb_cartpole_value_l0_tile_q4_10.sv
tb_cartpole_value_l1_generic_tile_q4_10_trace.sv
tb_cartpole_value_l1_clustered_q4_10.sv
tb_q4_10_lite_equiv.sv
tb_q4_10_fixed_n4_m2_equiv.sv
```

## Cleanup Rule

When adding future results, add only one of these:

- a summary CSV that supports a named claim,
- a small frozen fixture needed by an RTL checker,
- a result explicitly referenced by this guide or `RESULTS_INDEX.md`.

Everything else should stay ignored local output or move to `archive/`.

## Near-Term Work

The next meaningful work should strengthen the current substrate rather than
restart from old replay/history machinery:

1. Keep Q4.10 tile golden checking strong against Python fixed-point traces.
2. Extend generated value/policy tile traces into a complete CartPole demo vector set.
3. Push synthesis/OpenROAD/OpenLane evidence from Q4.10 sanity to real PPA.
4. Use the efficiency model to compare post-layout tick time and energy/tick
   against the pre-layout estimates.
5. Preserve the local-weight/mortal-computation story: weights are local
   physical state, not a normal host-programmed parameter memory.
