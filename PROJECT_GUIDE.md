# Project Guide

## Direction

Maintain exactly four Python source files: `scripts/inference_engine.py` (SAC
trainer), `scripts/main_flow.py`, `scripts/openlane_flow.py`, and
`scripts/avg_replication.py`.

`avg_replication.py` is now a byte-for-byte copy of the authors' 306-line
[`avg.py`](https://github.com/gauthamvasan/avg/blob/0746f9327519865568ebe10355222dea1cf9ecbc/avg.py),
pinned to upstream revision `0746f9327519865568ebe10355222dea1cf9ecbc`.
Keep it unchanged. Its original flags use underscores, `--N` for transitions,
and `--results_dir` for outputs. Its defaults are for Humanoid, so supply the
published Walker parameters explicitly. PC/hardware reference helpers and
existing hardware tests live in `main_flow.py`; they no longer import the
replication script. Generated RTL and external dependency checkouts belong
under ignored `runs/`. The earlier software-tool commands documented below
are historical; `avg_replication.py --avg-tool` and its custom Pendulum CLI
were removed. The hardware CLI and inline checks remain available.

On a fresh checkout, install the upstream utilities as an external dependency:

```bash
git clone https://github.com/gauthamvasan/avg.git runs/avg_upstream_reference
git -C runs/avg_upstream_reference checkout 0746f9327519865568ebe10355222dea1cf9ecbc
python3 -m venv --system-site-packages runs/avg_upstream_env
runs/avg_upstream_env/bin/python -m pip install 'numpy==1.26.4' 'torch==2.4.1' 'gymnasium[mujoco]==0.29.1' 'mujoco==3.3.7' matplotlib opencv-python
```

Run Walker2d with the published configuration (the small `--N` below is an
execution check, not a learning-performance reproduction):

```bash
mkdir -p runs/avg_upstream_walker
PYTHONPATH=runs/avg_upstream_reference MPLBACKEND=Agg \
  runs/avg_upstream_env/bin/python scripts/avg_replication.py \
  --env Walker2d-v4 --seed 7 --N 1000 \
  --actor_lr 0.000011 --critic_lr 0.000077 --alpha_lr 0.3 \
  --results_dir runs/avg_upstream_walker --save_model
```

Create the output directory before using `--save_model`: the unmodified
upstream script saves its first checkpoint before creating that directory.
It also catches training exceptions, so inspect logs and optimizer-step counts
rather than treating exit code zero alone as success. Optional upstream video
recording is outside the verified Walker path.

Use `python3 scripts/main_flow.py --avg tests` for hardware/reference checks.
The legacy software batch worker now uses `main_flow.py --avg software`.
Physical attempts and concurrent runs remain in `openlane_flow.py`.

The active bridge targets **two AVG networks: actor and critic**, implemented
with local predictive-coding error propagation and neuron-owned learning state:

```text
AVG actor/critic computation verified in software
-> explicit fixed-point actor/critic computation and local state ownership
-> connected neuron-tile RTL with forward, PC error, and update parity
-> connected sampled action and critic-to-actor error path
-> complete likelihood/entropy/TD-loss/scaler integration
-> physical implementation and embodied evaluation
```

Behavioral gait verification and bounded hardware-block work can proceed
alongside one another. AVG updates from current experience without minibatches,
replay, or target networks. Its reference Adam optimizer must be preserved or
any replacement evaluated explicitly. Actor and critic are the active network
identities; the older encoder/decoder/transition/policy/G wrapper is a separate
historical path and is not required by this AVG bridge.

The complete supplied-noise AVG update now has bounded fixed-point/RTL parity,
including both optimizers. Full-width RTL, useful gait acquisition, and physical
signoff remain separate acceptance gates. Block arithmetic parity does not
establish those claims.

## Current State

### Confirmed small pendulum software controller

The current successful behavioral baseline is
`runs/avg_balance_normalized_h8_deployment_confirmed`: **five independently
initialized AVG learners passed**, and their deployed policies completed all
**500 fresh 200-step upright-balancing episodes without falling**. This is the
explicit local UprightBalance task, not standard swing-up or an RTL result.
Mean fresh return is 194.14/200; frozen initial actors, evaluated through the
same final observation normalizers, score about 6.53/200.

`scripts/avg_replication.py --pendulum` preserves the original online AVG update,
separate Adam optimizers, actor sampling convention and losses. It uses online
Gymnasium observation normalization and two hidden layers of eight units in
each network. Actor/critic rates are .0003/.001, alpha .001, gamma .99; balance
reward is used directly. These choices were changed together, so the improved
outcome cannot be assigned to normalization or capacity alone.

The successful protocol uses **training followed by deployment**. Every 2,000
updates, evaluate 20 fixed validation resets with frozen copied statistics.
Stop at the first three consecutive evaluations with every episode lasting
200 steps and mean return >=180. Freeze actor weights and normalization for
100 additional, unseen resets. All five seeds must pass; no seed is dropped.
Acquisition took 8,000–24,000 updates per seed and the complete confirmation
finished in about 71 seconds on the local CPU. Checkpoints include optimizer,
TD-scaler and observation-normalization state. They support policy deployment;
exact interrupted environment/training resumption is not implemented.

Constant-rate continued-training tests still show collapses, including with
32-unit networks. A learning-rate decay did not resolve this across all seeds.
The deployment result does not establish indefinite learning stability. A
separate 32-unit train-and-deploy comparison also passed all 500 fresh episodes.
Standard swing-up tests have not met their acceptance criteria.

The same eight-unit protocol has now passed in both the autonomous integer
model and live clocked RTL: **five of five learners, all 500 fresh 200-step
episodes completed without falling**, mean return 195.579396/200. The RTL
contains 35 permanent neuron tiles and 243 weights/biases. It learned from
untrained initialization for 64,000 total transitions, with 1,597,938 exact
checks and no integration failures. Acquisition took 8,000–26,000 updates per
seed. This closes the normalized protocol's functional RTL learning gate.

Evidence lives in `runs/avg_normalized_h8_integer_confirmation` and
`runs/avg_normalized_h8_live_rtl_confirmation`. The live RTL simulator is
`runs/avg_normalized_h8_rtl_build`. The host supplies observation normalization,
Gaussian noise, physics and the validation stopping decision; RTL owns actions,
weights, optimizer state, TD scaling and every learning update. These are
train-and-freeze results, not indefinite online-learning stability. The mapped
synthesis, area/timing and physical-layout gates for this actual topology remain
open. The physical wrapper now targets this exact 35-tile configuration and
checks the converted Verilog before synthesis; see the physical-flow section.

Run the matching protocol through `main_flow.py --avg pendulum`, or run all
five independent workers with `openlane_flow.py --avg-pendulum-batch`. Both
accept `--backend integer` or `--backend rtl`; RTL also needs `--build-dir`.
The default reference is the confirmed software protocol above. No additional
source modules or test files are needed.

Evidence: `audit.json`, `protocol.json`, `behavior_summary.json`,
`learning_summary.png`, saved checkpoints and full fresh evaluation trajectories
under the confirmed directory. Five focused normalization/deployment tests pass
in `scripts/main_flow.py --avg tests`.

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
unmodified upstream AVG runner. Supply the published Walker2d hyperparameters
shown above; the upstream defaults target Humanoid. Each invocation runs one
seed. Short execution checks do not reproduce the reported learning result.

### Local PC hardware

The active complete learner is
[`scripts/main_flow.py --avg transition`](./scripts/main_flow.py), using
[embedded AVG RTL](./scripts/main_flow.py). It integrates the
entropy/-Q actor objective, detached next-state target, TD scaling and critic
learning. See the complete-transition evidence in `EXPERIMENT_RESULTS.md`.

The earlier connected action path is
[`scripts/main_flow.py --avg action`](./scripts/main_flow.py), using
[embedded AVG RTL](./scripts/main_flow.py).
It generates bounded actions from supplied Gaussian standard noise and returns
critic errors through those actions into actor learning. This verifies the
actor's -Q objective component, not the complete AVG learner.

The active actor/critic head integration is
[`scripts/main_flow.py --avg heads`](./scripts/main_flow.py), using
[embedded AVG RTL](./scripts/main_flow.py). It connects the
actor mean/log-variance and critic value heads to the learning feature tiles.
The completed boundary and remaining full-loss operations are detailed below.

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
4. **Mapping contract:** retain actor/critic identities and declare ownership
   of each neuron, incoming weight, optimizer value, saved forward value,
   error bank, and auxiliary operation. The active AVG path has two networks;
   it does not require adding encoder/decoder/transition/G roles.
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

Capture the first real Walker transition and its complete CPU AVG update:

```bash
python3 scripts/avg_replication.py --avg-tool capture --output runs/avg_capture_walker_seed7
python3 scripts/avg_replication.py --avg-tool capture --verify runs/avg_capture_walker_seed7/transition.pt
python3 scripts/main_flow.py --avg tests
```

Requires PyTorch, NumPy, and `gymnasium[mujoco]==0.29.1`, as specified by the
replication runner. `--synthetic` provides an
explicitly labeled Walker-shaped diagnostic without MuJoCo; `--synthetic
--terminated` exercises the terminal update branch. Captures use CPU, one
thread, seed 7, and the default 256-unit actor/critic. They start from random
initialization and are not gait, PC-gradient, or hardware evidence.

`transition.pt` contains the transition, raw Walker observations and observation
normalization statistics, actual Gaussian noise and CPU RNG states, actor/critic
intermediates and available gradients, parameter gradients and deltas, and
before/after parameters, Adam state, TD-scaling statistics, and return state.
Named sections distinguish the current actor, detached current critic, no-grad
next-state actor/critic, and differentiable policy critic. Both actor samples
retain covariance/Cholesky values; `clamped_log_variance` names the quantity
historically called `log_std` by the runner. Capturing observes the existing
update; it does not replace its equations or ordering.

`audit.json` records source and fixture hashes, package versions, and exact
replay checks. Verification also runs without tracing to check instrumentation
neutrality and reconstructs sampled pre-tanh actions from the saved noise.
Replay checks the learner on the stored transition; it does not rerun MuJoCo
physics or claim portability of exact floating-point results across platforms.
Load the fixture using `torch.load(path, map_location="cpu", weights_only=True)`.

Build and audit the explicit AVG computation graph from that fixture:

```bash
python3 scripts/avg_replication.py --avg-tool graph --fixture runs/avg_capture_walker_seed7/transition.pt
python3 scripts/main_flow.py --avg tests
```

The generated `runs/avg_graph_walker_seed7/graph.json` declares each node's
operation, dependencies, shape, dtype, parameter sharing, gradient mode, and
captured reference where available. It checks 57 intermediate values and all
14 parameter-gradient tensors using an explicit PyTorch/autograd graph.
This is the specification/reference stage, not a PC gradient implementation.
Composite operations (Gaussian log probability, tanh correction, and TD
scaling) are explicitly marked; their internal PC decomposition remains open.
Adam and environment preprocessing remain named boundaries rather than new
implementations. A capability-gap inventory is scoped to the current default
role flow, not every historical hardware experiment.

The actor is evaluated twice and the critic three times with shared pre-update
parameters. The current critic-loss path detaches the action; the policy-loss
path differentiates through the critic into the current actor. Both next-state
calls run without gradients. Actor Adam executes before critic Adam, but the
critic backward uses the graph already computed before either update. Critic
gradients produced by policy backward are discarded by critic `zero_grad`.
The critic is AVG's action-value function; no mapping to active-inference G or
additional learned encoder/decoder/transition roles is assumed.

The first PC bridge experiment tests the affine/LeakyReLU/
feature-normalization subgraph, including coupled normalization derivatives,
against these captured learning signals, as documented below. The default role core currently
offers linear/ReLU activation arithmetic, not this complete graph interface.

### Fixed-Prediction PC Feature Audit

That first subgraph experiment is implemented in `scripts/avg_replication.py --avg-tool pc-features`:

```bash
python3 scripts/avg_replication.py --avg-tool pc-features
python3 scripts/main_flow.py --avg tests
```

It recomputes both affine layers, LeakyReLU activations, and feature
normalization from the fixture inputs/weights, without autograd. Separate
prediction-error units relax synchronously with frozen forward predictions
and derivatives:

```text
eps_i[t+1] = (1-eta) eps_i[t] + eta sum_child J_child,i(mu)^T eps_child[t]
eps_output = captured dL/d(normalized_features), held fixed
dL/dW = outer(eps_affine_output, frozen_presynaptic_activity)
dL/db = eps_affine_output
```

Errors use the positive loss-gradient sign; gradient descent would subtract
the returned parameter gradients. Every tick reads only the previous error
bank. Norm, clamp and division have separate error routes; the direct feature
route and the route through the scalar norm are added at the feature owner.
No full Jacobian is constructed. PyTorch matrix arithmetic and reductions are
mathematical execution conveniences here, not evidence of physical locality.

The formulation is the fixed-prediction modification described by
[Millidge et al.](https://arxiv.org/abs/2006.04182) and analyzed by
[Rosenbaum](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0266102).
It differs from the existing nonlinear PC role update. At unit step size its
fixed-point error computation is functionally equivalent to reverse-mode
differentiation; this experiment establishes no speed advantage.

The real Walker fixture passes the declared relative-L2 and scaled-max error
tolerances of `1e-5` for current actor, current critic, and policy-critic feature
signals. Signal parity first occurs at tick 34 with `eta=0.5`, and tick 6 with
`eta=1`. At tick 64, actor/current-critic feature parameter gradients also pass.
Policy-critic parameter gradients are discarded by the actual AVG update, so
they are not compared against the stored critic-loss parameter gradients.

`runs/avg_pc_features_walker_seed7/audit.json` records each tick's discrepancies,
fixed-point residual, arithmetic counts, hashes, and precise claim boundary;
`states.pt` contains final predictions, error states, boundary inputs and
parameter gradients. These are software inference ticks, not RTL clock cycles.
The captured downstream errors still originate from autograd: the complete
stochastic actor, critic losses, optimizer and online learning are not yet PC.
Tests include independent float64 autograd and directional finite differences,
synchronous propagation timing, radial normalization-error cancellation, zero
features, clamp equality, disabled-autograd execution, and insufficient-settling
rejection. Fixed-point and hardware implementation remain open.

### Complete AVG Gradient Audit Without Captured Error Inputs

The next bridge stage is implemented in `scripts/avg_replication.py --avg-tool pc-update`:

```bash
python3 scripts/avg_replication.py --avg-tool pc-update
python3 scripts/main_flow.py --avg tests
```

This candidate constructs its own frozen forward graph and relaxes its own
error units for the complete actor and critic objectives. Only the two scalar
loss error units are seeded (at one). Candidate inputs are allowlisted:
configuration, pre-update parameters/scaler/return state, observation/reward/
next-observation/termination, and the two sampled Gaussian noise tensors.
Captured activations, losses, gradients, and post-update state are absent from
the candidate interface. They remain external comparison data for the audit.

The explicit derivatives cover both actor heads, variance clamp/exp/Cholesky,
reparameterized sampling, tanh, Gaussian log probability, the stable tanh
log-density correction, both normalized feature networks, critic output and
both losses. Gaussian probability is decomposed into subtraction, a shared
Cholesky factor, triangular whitening, square/sum, and diagonal log/sum. Its
derivative products preserve those operations and their accumulation order.
Tanh and softplus error transport use explicit native ATen elementwise VJP
kernels under `no_grad`, preserving the reference CPU kernel rounding without
calling the autograd engine. These software kernels are not RTL implementations.
TD scaling reuses the scalar reference
implementation with candidate-computed log probability. It has no error path.

Detached current actions and next-state targets remain error stops. The
policy critic sends action error to the actor, but its parameter signals are
excluded from the critic update, matching AVG's later `zero_grad`. All forward
calls use pre-update weights. The runtime updates complete error banks
synchronously; it does not perform an in-place reverse sweep.

On the real Walker seed-7 fixture, all 57 checked forward values match exactly.
All 14 parameter-gradient tensors pass the same declared `1e-5` relative-L2 and
scaled-max tolerances as the feature audit. Gradient parity first occurs at
tick 72 for `eta=0.5` and tick 24 for `eta=1`; both are run through tick 128.
Unit-step final gradients match exactly; the worst final gradient relative-L2
error for `eta=0.5` is below `2.4e-7`.
These are software relaxation ticks, not hardware clock cycles.

`runs/avg_pc_update_walker_seed7_corrected/audit.json` binds sources, fixture and states
by hash and records the 93-node graph, error stops, convergence histories and
per-tensor errors. `states.pt` stores final predictions, errors, gradients and
scalar state. Tests enforce absence of reference-error inputs and autograd,
and check complete actor/critic directional finite differences, terminal and
noninitial scalar state, saturated actions, variance clamps and short-run
failure. The combined capture/graph/PC test suite has 28 tests.

Completed boundary: one-transition, floating-point fixed-prediction PC gradient
calculation for the complete AVG update. Adam is still reference software and
is not executed by this candidate. Repeated updates through separate Adam state
are checked by the stream audit below. Closed-loop gait acquisition, fixed-point
state, physical locality, RTL and speed advantages remain unproven.

### Controlled-Stream Drift Audit

`scripts/avg_replication.py --avg-tool pc-stream` now applies candidate gradients through its own
reference Adam instances, preserving separate parameters, optimizer moments,
TD statistics, and return state across transitions. There is no reference-state
reload after initialization. The reference drives Walker; the candidate sees
the same observations/rewards/termination and two Gaussian noise samples but
generates its own actions. Candidate actions do not affect this diagnostic
stream, so this is not a closed-loop PC gait experiment.

```bash
python3 scripts/avg_replication.py --avg-tool pc-stream --output runs/avg_pc_stream_new
python3 scripts/avg_replication.py --avg-tool pc-stream \
  --replay runs/avg_pc_stream_walker_seed7/stream.pt \
  --output runs/avg_pc_stream_replay_new
python3 scripts/main_flow.py --avg tests
```

The fixed protocol is written before updates: 32 synchronous unit-step PC
ticks, per-element `atol=1e-6, rtol=1e-5` for weights, gradients, outputs,
scalar statistics and Adam first moments; Adam second moments use
`atol=1e-10, rtol=1e-5`. Integer counts and optimizer steps must match exactly.
The first stage runs 100 updates and records the first discrepancy, even if
later updates recover. Only a wholly passing stage extends to 1,000. Exit code
1 means the numerical experiment failed its declared gate, not a Python crash.
Completed audit directories are preserved; choose a fresh output directory.

Current seed-7 Walker result: **both strict 100- and 1,000-update gates pass**.
Every checked weight, gradient, Adam moment/step, output and scalar-state value
matches exactly at every update: maximum absolute discrepancy is zero in each
category. Both final independent states also match exactly. The first 100
reference transitions, noise and initial state match the original failing
experiment exactly. The tolerance protocol is unchanged.

Current evidence is in `runs/avg_pc_stream_walker_seed7_corrected_1000/`:
`audit.json`, `stream.pt`, `final_states.pt`, and `protocol.json`. Fifty episode
ends are logged; this remains a reference-driven diagnostic. It establishes
controlled-stream update parity on this CPU stack and seed, not independent PC
gait acquisition, hardware parity, or a speed advantage.

The initial implementation failed the strict gate at update 1 in several actor
Adam second-moment elements. Those failures exposed algebraically equivalent
but numerically different division and Gaussian derivative expressions, a
collapsed shared Cholesky path, and different branch accumulation. The corrected
candidate preserves the reference operations, including the two separate tanh
correction routes, and sums incoming errors in reverse creation order while
reading only the previous tick's bank. Native tanh/softplus VJP kernels preserve
backend rounding. These changes repair the candidate's numerical contract;
they do not alter AVG, Adam, the stream, or the acceptance limits.

Historical failed evidence is retained under `runs/avg_pc_stream_walker_seed7/`;
its replay before the rounding correction is
`runs/avg_pc_stream_walker_seed7_replay/audit.json`. Both contain the saved
stream, independent final states, predeclared protocol, and first-divergence
checkpoint. The saved stream reproduces every numerical comparison over all
100 updates. An earlier harness trial is retained separately under
`runs/avg_pc_stream_walker_seed7_initial_harness/` and is superseded for scalar
state comparisons.

The stream test exposed scalar restoration truncating NumPy-promoted running
statistics back to float32. The shared restoration helper now preserves the
runtime promotion rule, and a continuous-versus-restored update test passes
exactly. Numeric scalar comparison also treats equivalent Python/NumPy double
values consistently. That earlier fix alone did not remove the Adam discrepancy;
the subsequent operation-order correction did. All 28 regression tests pass, including exact
stream replay, independent persistent state, no-autograd candidate execution,
and failed-stage extension rejection. A passing harness test suite is distinct
from passing the strict drift experiment. New regressions require exact
gradients/Adam state in a small-feature-norm case and verify shared Cholesky
wiring and synchronous propagation. Reference arithmetic details are in
[PyTorch 2.4.1 derivative formulas](https://raw.githubusercontent.com/pytorch/pytorch/v2.4.1/torch/csrc/autograd/FunctionsManual.cpp)
and [CPU activation kernels](https://raw.githubusercontent.com/pytorch/pytorch/v2.4.1/aten/src/ATen/native/cpu/Activation.cpp).

### Autonomous Walker Integration and Stability Run

`scripts/avg_replication.py --avg-tool pc-closed-loop` connects the PC candidate directly to Walker:

```bash
python3 scripts/avg_replication.py --avg-tool pc-closed-loop --output runs/avg_pc_closed_loop_new
python3 scripts/main_flow.py --avg tests
```

The defaults are seed 7, random 256-unit actor/critic, a 100-step integration
gate, then 10,000 total steps in the same continuing learner. Its own CPU
Gaussian generator and PC action-only graph produce each executed action.
The observation/reward/next-observation comes from that action's real simulator
transition. Learning recomputes the action and log probability exactly from
the same pre-update state/noise, then uses 32 unit-step synchronous PC ticks
and its own reference Adam. `AVG.act` and `AVG.update` are never called.

The integration/stability gate requires finite parameters, gradients, optimizer
state and losses; bounded actions; exact act/update recomputation; one optimizer
and TD-scaler update per control tick; and actual changes in both networks.
Environment resets occur only on termination/truncation, retaining the learner,
optimizer, sampler and TD statistics. True termination zeros the bootstrap;
time-limit truncation retains it, matching the software reference.

Outputs include `steps.csv`, `episodes.csv`, `trajectory.npz`, random initial
state, a predeclared protocol, and inspection checkpoints at step 100 and each
1,000 steps. The final audit reports throughput, episode returns/lengths,
loss/gradient/norm diagnostics, failures, package versions and hashes. Trajectory
data include observations, executed actions, rewards, flags and both noise
samples. Checkpoints include parameters, Adam/scaler state, sampler RNG,
normalization statistics and a partial physics snapshot; exact simulator resume
is not implemented. Completed audits are preserved, so use a fresh output path.

Tests use an action-driven environment with reference action/update and
autograd calls forbidden, verify action causality and learner continuity across
terminal/truncation resets, enforce action/update handshakes and sampler
independence, and ensure nonfinite transitions fail with retained diagnostics.
This is a one-seed integration/stability experiment, not gait acquisition,
strict Algorithm 1, a complete five-role mapping, or hardware evidence.

Observed seed-7 result under
`runs/avg_pc_closed_loop_walker_seed7_10k/`: both the 100-step integration gate
and the 10,000-step stability gate PASS. Runtime is 538.52 seconds (8m59s),
18.57 steps/second. All 10,000 action/update recomputations match exactly;
parameters, gradients, losses, and Adam/scaler state remain finite, with 10,000
updates retained across episode resets. Both models change from random
initialization (actor/critic parameter L2 changes 0.6783 / 9.1361).

Behavior remains weak: 487 completed episodes, maximum length 62 steps, best
return 36.14, mean return of first/last ten episodes 3.62 / -1.16. This run does
not demonstrate improved return or walking acquisition. Critic loss drops from
3.3247 to 0.04108 in the first/last 100-step means; this alone is not behavioral
success. The first 100 and 1,000 autonomous checkpoints match the prior validated
reference states exactly across 582,768 values each, without a reference
controller in this run.

The audit hash-binds source and core artifacts, including eleven inspection
checkpoints. `diagnostics.png` plots returns, episode lengths and critic loss;
`trajectory.npz` retains all 10,000 transitions/noise pairs. All 31 regression
tests pass. The completed boundary is an independently controlled, numerically
stable PC-gradient/Adam software loop; multi-seed gait acquisition, fixed-point
conversion and the hardware bridge remain open.

### Two-network neuron-tile bridge

The feature-only hardware entry point is `scripts/main_flow.py --avg tile`, independent of
the older five-role wrapper. It instantiates actor and critic feature blocks,
each containing two affine/LeakyReLU layers and feature normalization. The
default diagnostic uses 17 actor inputs, 23 critic inputs, and 8 neurons per
hidden layer: **32 permanent neuron instances and 480 parameters** in total.
The production software's hidden width remains 256; this smaller RTL test is
an integration audit, not a changed Walker learning experiment.

Each neuron owns its incoming weights, bias, first/second optimizer moments,
gradients, saved presynaptic values, forward state and synchronous error state.
A selected edge-product datapath is reused over forward, backward and gradient
slots. Additional activation/Adam arithmetic remains local to that neuron;
this is not yet a synthesis-proven minimum-multiplier design. No role-wide
parameter store or role-wide neural arithmetic lane is introduced.

Backward edge products remain 128-bit through explicit balanced reduction
trees and are rounded once at the receiving neuron. The norm uses a separate
explicit sum-of-squares tree and square-root operation. Its denominator-error
reduction and result distribution are explicit too. These trees are functional
RTL; their physical owners, placement and routed communication have not been
validated.

The conservative default format uses signed 64-bit values with 48 fractional
bits, 128-bit product/accumulator values, and 128-bit second moments with 96
fractional bits. Moment mixing/correction has 256-bit intermediates. Multiply
rounding is nearest with ties away from zero, division truncates toward zero,
and square root rounds down. Saturation is defined, but any saturation fails
the numeric audit. AVG's beta1=0 and beta2=0.999 are the supported optimizer;
arbitrary Adam settings are not claimed. This format is a functional starting
point, not a final area/power choice.

Block commands are configuration-write, forward, one PC tick, and learn.
Commands are single pulses accepted only when idle. The input vector and
normalized-feature loss derivative are copied on forward; numeric controls
remain stable throughout a transaction. Forward clears transient errors but
preserves learned weights/moments. Each PC tick reads the old error bank;
learning requires eight ticks and invalidates the saved forward context.
Reset clears learning state and is not used between diagnostic updates.
Configuration writes load weights/biases and invalidate saved forward context;
they are initialization/debug operations, not a way to resume optimizer state.

The **normalized-feature loss derivative is an explicit supplied test boundary**.
The block calculates its own parameter gradients and optimizer updates. It is
not yet connected to the actor heads, critic head, likelihood/sampling, TD
scaler or full AVG loss graph. Multiple actor/critic calls, saved contexts,
branch-error accumulation and gradient stops still need graph-level scheduling.
In particular, critic use for the actor loss must transport an action error
without applying that loss's critic-parameter gradients.
There is no embodied action loop or gait claim for this block.

Run the two-network software/RTL audit (requires Verilator and a C++ compiler):

```bash
python3 scripts/main_flow.py --avg tile \
  --hidden 8 --updates 16 \
  --output runs/avg_two_network_tiles_new
```

Audit the captured Walker-width arithmetic without compiling full-width RTL:

```bash
python3 scripts/main_flow.py --avg tile --python-only --updates 16 \
  --fixture runs/avg_capture_walker_seed7/transition.pt \
  --output runs/avg_tiles_fullwidth_numeric_new
```

The fixture supplies initial feature weights and the first input/error boundary;
later inputs/boundaries are seeded diagnostics. This is not a replay of full AVG
updates. The float comparator independently evolves float64 PC features and
PyTorch Adam. Reports contain fixed predeclared tolerances, all update metrics,
an owner/parameter-slot manifest, source snapshots and SHA-256 bindings. RTL
tests compare forward values, every PC error tick, gradients, moments, beta
powers and updated weights exactly against the independent integer model.
Completed reports are protected from overwrite. `--python-only` explicitly
reports that no RTL test ran.

Completed evidence: `runs/avg_two_network_tiles_checked/audit.json` passes 16
updates per network on 32 neuron tiles, with 41,280 exact RTL state comparisons
and zero saturation. `runs/avg_tiles_fullwidth_numeric/audit.json` separately
passes 16 updates per role at the captured 256-neuron width in software only.
The connected block is verified; the complete AVG graph and physical endpoint
remain open.

### Actor and critic heads

`scripts/main_flow.py --avg heads` extends the same tiles through the network outputs:

```text
actor:  observation -> normalized features -> mean[A], clamped log_variance[A]
critic: observation/action -> normalized features -> value[1]
```

Heads use neuron-owned linear tiles with the same local weight, bias and Adam
state. Negative outputs are preserved; the hidden-layer LeakyReLU is not
applied to heads. The actor's historical `log_std` parameter name actually feeds
the logarithm of the covariance diagonal in this AVG implementation. The RTL
therefore exposes **log variance**, clamped to [-20,2], not a computed standard
deviation or variance. Its derivative is zero outside the interval and one at
both equality boundaries, matching the software reference.

The actor shares one feature block between both heads. Full-width weighted
error contributions from both branches reduce together before rounding at the
feature boundary. This computes feature-error signals inside the hardware;
the test boundary has moved from features to actual network outputs.

The integrated command protocol is:

- Configuration layer 0/1 selects feature neurons; layer 2 selects head neurons.
  Actor head indices [0,A) are means and [A,2A) are log variances. Critic head
  index 0 is its value. The last incoming-weight slot is each neuron's bias.
- `forward_i` copies inputs and computes features and heads. `outputs_o` has
  2*A actor values or one critic value, valid when `done_o` pulses.
- `propagate_i` copies dL/d(network outputs), gates the variance clamp, settles
  the linear-head errors in two commits, transports/reduces head contributions,
  and performs eight synchronous feature PC ticks. It changes error state but
  does not change weights, gradients, moments or optimizer powers.
- `learn_i`, issued after propagation, computes local parameter gradients and
  updates heads/features. A backward-only critic call omits this command;
  subsequent forward calls can replace the old context without learning.
- Commands are single pulses accepted only while idle. Numerical controls stay
  stable throughout the transaction. Reset/configuration invalidates context;
  learning consumes it. A fresh forward is required before further learning.

This is an explicit **phased fixed-prediction schedule**: forward values and
weights stay frozen during error propagation. It is tested against the same
settled gradients, not claimed cycle-identical to every tick of the complete
93-node software error graph. The feature-only default interface remains
forward-latched; integrated heads use its explicit dynamic-boundary mode with
a stable boundary throughout feature propagation.

Run an RTL audit with Walker's 17 observations and six action dimensions,
using a bounded hidden width of 3:

```bash
python3 scripts/main_flow.py --avg heads --hidden 3 --steps 12 \
  --output runs/avg_heads_walker_io_new
```

Audit the captured full 256-neuron networks in software arithmetic only:

```bash
python3 scripts/main_flow.py --avg heads --python-only --steps 16 \
  --fixture runs/avg_capture_walker_seed7/transition.pt \
  --output runs/avg_heads_fullwidth_new
```

The diagnostic reference is an independent differentiable float64 network plus
PyTorch Adam. The integer candidate and RTL do not call autograd. Output errors
are seeded diagnostic loss derivatives; a supplied fixture contributes all
initial weights and the first inputs/output-loss derivatives. Later inputs and
derivatives are diagnostics, not a full AVG environment trajectory. Every
fourth critic diagnostic propagates errors without learning, testing that
nonzero adaptive state remains unchanged. Three additional independent reset
cases test outside, inside and exactly at both variance-clamp boundaries.

Completed RTL evidence is `runs/avg_heads_walker_io_rtl/audit.json`: 17
observations, six actions, hidden width 3, 25 neuron tiles and 202 parameters.
It passes 13,050 exact state comparisons over 12 actor updates, 9 critic
updates, 3 critic backward-only calls and three independent clamp/reset cases,
with zero saturation. The captured full hidden-width-256 arithmetic passes
separately in `runs/avg_heads_fullwidth_numeric/audit.json`; that is software
evidence, not full-width RTL. All 44 software regression tests pass.

The standalone head test still supplies output-error boundaries. The connected
action bridge below adds sampling, tanh and critic input-error export. Complete
AVG losses, multi-call scheduling and physical implementation remain open.

### Connected actor action and critic error return

`scripts/main_flow.py --avg action` verifies this complete subpath in RTL:

```text
observation -> actor mean/log_variance
            -> z = mean + exp(log_variance/2) * supplied_standard_noise
            -> action = tanh(z)
observation/action -> critic -> value Q
constant -1 loss seed -> critic input errors -> action errors
                     -> tanh/sample error transport -> actor head errors
                     -> actor PC feature errors -> local actor Adam updates
```

The factor 1/2 follows from this AVG implementation's covariance convention.
For returned action error g, the sample computes:

```text
g_z = g * (1 - action^2)
g_mean = g_z
g_log_variance = g_z * (0.5 * scale * supplied_standard_noise)
```

The critic exports observation AND action input errors. Every first-layer
neuron computes its full-width weighted backward contributions from the
settled affine error. Explicit per-input reduction trees round once at the
receiver. Export is optional and disabled for existing standalone tests; when
enabled it completes after the eighth PC tick before the propagate command
acknowledges. No critic learn command occurs in the connected -Q path. Its
weights, gradients, moments and optimizer powers remain unchanged.

The top has configuration (actor/critic role plus the existing layer/neuron/
slot address), forward, propagate and actor-learn commands. Forward latches
observation and noise and runs actor, sample and critic in order. Propagate
runs critic, sample backward and actor backward in order using the same saved
context and frozen weights. Learn changes only the actor and consumes that
context. No host-supplied action, action derivative or head derivative enters
this top. Noise, initialization, observations and command phases are supplied.
Entropy is deliberately absent, so this is the -Q policy component only.

Nonlinear RTL is synthesizable integer arithmetic: degree-12 Horner exp after
ln(2) range reduction; tanh from exp(-2*abs(z)), with explicit saturation at
abs(z)>=16. A 4,097-point float comparison over each supported domain observed
maximum exp/tanh absolute errors of approximately 1.25e-12 / 2.66e-13. Analytic
VJPs approximate the ideal floating-point target; bitwise float parity and
derivatives of the discrete quantized function are not claimed. This wide,
combinational arithmetic still needs physical scheduling/area optimization.

Run the connected RTL audit (Walker I/O, bounded hidden width):

```bash
python3 scripts/main_flow.py --avg action --hidden 3 --steps 12 \
  --output runs/avg_action_critic_return_new
```

Use the captured full-size actor/critic and first recorded noise/observation
in a software-only arithmetic audit:

```bash
python3 scripts/main_flow.py --avg action --python-only --steps 16 \
  --fixture runs/avg_capture_walker_seed7/transition.pt \
  --output runs/avg_action_fullwidth_new
```

Completed evidence: `runs/avg_action_rtl_initial/audit.json` passes 12 repeated
actor updates, 12,078 exact RTL comparisons and zero saturation on 25 neuron
tiles with 202 parameters, plus six action lanes. This includes 258 direct
nonlinear RTL checks. `runs/avg_action_fullwidth_numeric_v2/audit.json` separately
passes 16 updates at hidden width 256 (1,037 logical neurons, 145,677 parameters)
in software only. Initial fixture weights are used, not restored optimizer
state; later observations/noise are seeded diagnostics, not an embodied run.
The reference evolves its own actor weights and Adam state independently;
candidate values are not overwritten from it. All 52 software tests pass.

On-chip random-number generation, entropy/log probability, TD targets/scaling,
critic learning, the complete AVG multi-call schedule and physical signoff
remain open. These results do not establish complete AVG updates or gait.

### Historical five-role flow

Inspect the older artifact-to-RTL interface:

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

This wrapper is not the active two-network AVG handoff. Check
`main_flow.py --help` for supported options; do not rely on old guide commands
for flags that are not present in the current CLI.

## Complete AVG transition bridge

`generated AVG RTL under runs/avg_rtl_sources/avg_transition.sv` now owns the two-call `act_i` / `update_i`
protocol. `act_i` saves the observation, supplied standard-normal noise,
executed action and log probability. `update_i` supplies the next observation,
next noise, reward and **terminated** flag. The executed action remains stable
while evaluating the next state. Hyperparameters must stay stable throughout
an outstanding transition. Configuration writes invalidate saved context;
commands must not overlap or arrive while busy.

The controller updates the entropy-adjusted return statistics, computes a
frozen next-state target, recomputes the saved current actor context, evaluates
-Q and the entropy derivative, updates actor weights, then computes the TD
critic gradient and updates critic weights. Recomputing with unchanged weights
avoids a second context bank. Assertions check identical recomputed action,
log probability and current critic value. Neither next-state target evaluation
nor statistics receive learning gradients. Each network retains its own Adam
moments and update powers. Truncation is not termination in the original AVG
update interface and therefore does not suppress bootstrapping.

The complete bridge uses signed 64-bit values with **40 fractional bits**,
128-bit optimizer moments with 80 fractional bits, and 128-bit scaler statistics
with 40 fractional bits. Scaler samples reproduce the original NumPy float32
sample rounding before Welford updates. This precision contract differs from
the earlier 48-fractional-bit component experiments; bounded tests report zero
saturations, not an unbounded overflow guarantee.

Run a fresh bounded RTL audit (output directories preserve completed evidence):

```bash
LC_ALL=C LANG=C python3 scripts/main_flow.py --avg transition \
  --output runs/avg_complete_transition_new --steps 100
python3 scripts/main_flow.py --avg tests
```

The integer model supplies every expected internal value; the independent
float64/autograd reference supplies the numeric acceptance oracle. Tolerances
are per-element `atol=1e-6, rtol=1e-5`, declared before evaluation. Both networks'
parameters, gradients and Adam moments, plus actions, log probabilities, losses,
targets and scaler state, are checked after consecutive updates. A separate
test checks one full update against the original float32 AVG implementation.
Inputs to RTL contain transitions and configuration, never oracle gradients.
Full-width software checks do not substitute for full-width RTL or gait tests.

The physical feasibility entry point is:

```bash
LC_ALL=C LANG=C python3 scripts/openlane_flow.py --avg-physical --run \
  --output runs/avg_physical_new --to synthesis --timeout 600
```

It uses the cached ARM64 OpenLane image, local read-only sky130A PDK, and an
explicit CPU/memory/time bound. The default wrapper is the verified Pendulum
learner (OBS=3, ACTIONS=1, HIDDEN=8): **35 neuron instances, 243 parameters**.
Preparation checks the RTL against the successful learning simulator's source
snapshot. `--topology minimal` selects the older seven-neuron baseline.
The initial 10,000 ns clock is a feasibility constraint, not a measured speed.
`preparation.json`, `attempt.json`, and flow logs distinguish source preparation,
actual tool progress and completion. Timing/DRC/LVS failure checks remain enabled.
Consult `EXPERIMENT_RESULTS.md` for the actual reached physical stage.
The sv2v conversion needs three explicit signed casts when widening packed
weight/gradient array elements. Both raw and repaired output are retained with
hashes. The converted wrapper passes 4,090 exact checks across initialization
and three updates, including optimizer/scaler state and a terminal transition.
`--coarse-audit` records pre-mapping operator counts, which are not cell area.
`--prepared --native-map` reuses a preparation and its coarse RTLIL with the
newer local Yosys, a time bound and a monitored process-tree memory limit.
The cached script has an unconditional SAT sharing pass even with
`SYNTH_SHARE_RESOURCES=0`. `--skip-sat-sharing` creates a hashed override that
skips only that pass; it does not change RTL arithmetic or waive downstream
checks. Failed/timeout attempts return a nonzero status and preserve their logs.

The neuron optimizer now uses a private iterative arithmetic engine instead of
combinational wide moment multiplication, division and square root. It retains
64-bit Q40 weights/gradients, 128-bit second moments and 256-bit intermediate
arithmetic. Neurons own their state and run concurrently; each neuron updates
its incoming parameters sequentially. AVG's beta1=0 contract is unchanged.

The engine's unsigned division takes 256 cycles, its 128-bit integer square
root takes 64, and multiplication ends after the multiplier shifts to zero.
Signed division, rounding and saturation remain in the neuron controller.
The measured eight-input neuron updates its nine weights/biases in 5,933
cycles for the confirmed controls. Its two activation/error multiplications
remain combinational in addition to the reused edge-product datapath.
Inactive sampling, feature-error and TD-scaler arithmetic is gated during
the serialized waits; normalized features are valid again when learning ends.

```bash
python3 scripts/main_flow.py --avg serial --tile \
  --output runs/avg_serial_verification
python3 scripts/openlane_flow.py --avg-physical --topology neuron \
  --clock-period-ns 400 --tile-verification runs/avg_serial_verification \
  --output runs/avg_serial_neuron_new --coarse-audit
python3 scripts/openlane_flow.py --avg-physical --topology neuron --prepared \
  --output runs/avg_serial_neuron_new --native-map --sta --timeout 180
```

Use fresh output directories for reproduction. The arithmetic verification has
1,135 independent integer vectors, including square boundaries, divide-by-zero,
operand capture and reset cancellation. Both native and sv2v-converted tile
tests pass 576 exact checks over 12 updates, including tiny/negative gradients.
The full inline suite passes 76 tests with the live simulator enabled.

`runs/avg_serial_neuron_mapped` contains a strict native Sky130 mapping:
211,126 standard cells, cell area 1,218,260.908802 um^2 (1.218261 mm^2), including
the serial-input/state-readout wrapper and programmable learning controls.
The unbuffered area mapping fails a 100 ns setup target by 182.3471 ns and has
+117.6529 ns setup slack at 400 ns. These are single-corner, ideal-wire setup
estimates, not placement/routing, hold, slew/capacitance or signoff results.
At a 400 ns clock the measured tile update corresponds to 2.3732 ms; the
complete learner latency and clock still require their own timing analysis.

`--import-mapped PATH --run` starts OpenLane from a matching successful native
mapping with standard-cell blackboxes loaded. This avoids repeating arithmetic
lowering in the older cached Yosys. Input hashes must match the verified RTL;
downstream flow checks remain enabled. `--gate-sim` checks mapped Sky130 cells
through the public tile interface, separately from RTL simulation.

The serialized 35-neuron simulator is
`runs/avg_serial_gated_h8_rtl_build`. The complete five-seed learning rerun is
tracked in `runs/avg_serial_normalized_h8_rtl_confirmation`; it was stopped at
the user's request for RunPod handoff. Seeds 317 and 331 completed training and
all 100 fresh episodes each. Seeds 307, 311 and 313 have verified 8,000-update
checkpoints but did not finish their protocols. This is not a completed new
five-seed result. A short 100-update
closed-loop regression already passed 18,928 exact checks. Full acceptance
requires all five learners and their fresh evaluation episodes to pass. After
completion, compare every saved state, action/reward stream and evaluation
against the prior learner with:

```bash
python3 scripts/openlane_flow.py --avg-serial-compare \
  --output runs/avg_serial_normalized_h8_rtl_confirmation
```

The final PDK-compliant, buffered native map is
`runs/avg_serial_neuron_buffered`: 164,266 cells, 1,573,327.696003 um^2 cell area,
and +352.5656 ns ideal-wire setup slack at 400 ns. Both PDK exclusion lists
are applied and no excluded cells remain. It is a setup estimate, not physical
signoff; this final map's gate-level simulation has not been run. The earlier
unrestricted map passed three mapped-cell updates. The compliant unbuffered
precursor reached OpenLane floorplanning, IO/tap insertion and power-grid
generation in `runs/avg_serial_neuron_floorplan`; placement/routing remain open.

## Small closed-loop learning demonstration

The small behavioral path uses **15 neuron tiles / 63 parameters**: three
neurons per hidden layer, three observations and one action. Actor: 8 neurons,
32 parameters; critic: 7 neurons, 31 parameters. The RTL is the same complete
AVG transition controller and local learning tiles as the bounded parity gates.

There are two explicitly different tasks. `swingup` is standard Pendulum-v1;
its initial development experiments failed their threshold. `balance` wraps
the same physics with initial angle/velocity uniform in [-0.1, 0.1], true
termination at absolute angle >0.5 radians, and a 200-step horizon. Reward is
-5 on falling, otherwise `1 - angle^2 - .05*velocity^2 - .001*torque^2`.
Observations are `[cos(angle), sin(angle), velocity/8]`, torque is twice the
tanh output, and learning rewards are multiplied by 0.1. Time-limit truncation
resets the environment while retaining bootstrap, as in the AVG reference.
This is an upright-balancing demonstration, not a standard swing-up result.

The live environment is driven by actions read from the clocked RTL process.
The integer model follows those hardware-caused transitions as a checker;
it supplies no gradients or updated parameters to the circuit. Host Gaussian
noise remains external. Evaluations run zero-noise actions through RTL and
check complete equality of weights, gradients, moments, Adam powers and scaler
state before/after. An idempotent configuration write of the existing actor
bias discards the saved evaluation context without changing any learning value.

Entry points:

- `scripts/avg_replication.py --pendulum-legacy`: original online AVG update with a verified
  analytic diagonal-Gaussian actor; float32 behavioral gate.
- `scripts/main_flow.py --avg integer`: autonomous bit-exact integer-model
  behavioral gate, useful before longer RTL runs.
- `scripts/main_flow.py --avg session`: builds a reusable interactive Verilator server
  and exposes initialization, action, transition update and state inspection.
- `scripts/main_flow.py --avg rtl`: live hardware-controlled environment,
  exact transition checks, periodic full state checks and recorded evaluations.
- `scripts/openlane_flow.py --avg-batch`: independent concurrent seed processes and a
  declared multi-seed/last-checkpoint gate. The launcher stays free of PyTorch
  initialization to avoid the observed macOS OpenMP child-process crash.
- `scripts/main_flow.py --avg numerics`: checks recorded RTL gradients against float64
  at the same reconstructed pre-update parameters, avoiding trajectory drift.
- `scripts/main_flow.py --avg presentation`: standalone HTML player, learning curves,
  weight changes and a GIF using the first predeclared seed/evaluation reset.

Use fresh output directories. Each experiment writes its protocol before
training and retains source snapshots and result hashes. The initial RTL
behavioral failure and later experiments are recorded in `EXPERIMENT_RESULTS.md`.
The following commands reproduce the smaller-rate candidate; consult the
recorded outcomes before treating it as an accepted configuration:

```bash
python3 scripts/openlane_flow.py --avg-batch --backend software --output runs/balance_float_new
python3 scripts/openlane_flow.py --avg-batch --backend integer --output runs/balance_integer_new
LC_ALL=C LANG=C python3 scripts/main_flow.py --avg session \
  --output runs/balance_server_new --actor-lr .0001 --critic-lr .0007 --alpha .001
python3 scripts/openlane_flow.py --avg-batch --backend rtl \
  --build-dir runs/balance_server_new --output runs/balance_rtl_new
python3 scripts/main_flow.py --avg presentation --software runs/balance_float_new \
  --rtl runs/balance_rtl_new --output runs/balance_presentation_new
```

Default candidate confirmation: training seeds 61/73/89, ten separate evaluation
resets 30000..30009, 60,000 updates per seed. The gate requires mean final
return >=150, mean paired improvement >=75, at least two thirds of seeds
improving by >=50, and mean return >=150 at **each of the final three**
evaluation checkpoints. Worker one-seed audits cannot pass the multi-seed gate;
the batch audit evaluates that condition. Intermediate failures remain visible.
The task and finite-checkpoint criterion do not establish indefinite training
stability, full-size hardware learning, FPGA operation, or physical metrics.

The completed smaller-rate RTL run is
`runs/avg_balance_live_rtl_slow/audit.json`: 180,000 live transitions,
1,641,578 exact checks, zero saturations, two retained-control seeds out of
three, **aggregate behavioral gate failed**. Its independent integer run
matched every training transition and all 18 saved adaptive-state checkpoints.
The shareable artifact is
[`runs/avg_balance_presentation_slow/demo.html`](./runs/avg_balance_presentation_slow/demo.html),
with an accompanying `before_after.gif`. Both show recorded RTL behavior;
all three seed outcomes and the failed aggregate gate remain visible.
`main_flow.py --avg equivalence` verifies the independently generated closed loops.

## Acceptance Order

1. Specify AVG precisely from its source equations or reference implementation.
2. Implement the online learner without unrequested replay, minibatches,
   target networks, or SAC-specific machinery.
3. Establish fixed-point software-reference and connected neuron RTL
   forward/error/update parity for bounded actor/critic blocks.
4. Complete the actor/critic graph, state ownership and scheduling; validate
   the full AVG hardware update against the software reference.
5. Demonstrate Walker gait acquisition with repeatable evaluation and report
   seed variation, failures, and the predeclared gait threshold. This behavioral
   work may proceed alongside the bounded hardware work above.
6. Validate the complete hardware/software handoff, including preprocessing,
   postprocessing and all persistent learner state.
7. Establish post-layout parity and report physical metrics and signoff caveats.
8. Evaluate the resulting engine on the same gait and predeclared online
   perturbation task without silently adding an external RL controller or
   changing the evaluation contract.

No downstream hardware or routing result substitutes for demonstrating that
AVG acquires the behavior, and no software gait result substitutes for proving
the hardware mapping.

## Project Records

- [`scripts/main_flow.py --avg transition`](./scripts/main_flow.py): complete
  transition integer model, independent autograd oracle, and repeated RTL gate.
- [`scripts/openlane_flow.py --avg-physical`](./scripts/openlane_flow.py): bounded
  OpenLane feasibility attempt for the minimum complete seven-neuron learner.
- [`scripts/main_flow.py --avg action`](./scripts/main_flow.py): connected
  actor sampling, frozen-critic input errors and -Q actor updates.
- [`scripts/main_flow.py --avg heads`](./scripts/main_flow.py): actor/critic head
  integration, independent float oracle, integer model and RTL evidence.
- [`scripts/main_flow.py --avg tile`](./scripts/main_flow.py): standalone two-network
  feature-tile integer/float/RTL audit and ownership manifest.
- [embedded AVG RTL](./scripts/main_flow.py): neuron-owned actor/critic feature-block RTL sources.
- [`EXPERIMENT_RESULTS.md`](./EXPERIMENT_RESULTS.md): chronological evidence,
  including historical successes, failures, and physical-flow caveats.
- [`scripts/inference_engine.py`](./scripts/inference_engine.py): existing
  SAC-style Walker learner and software audits; not the AVG implementation.
- [`scripts/main_flow.py`](./scripts/main_flow.py): five-role Q4.10 artifact,
  RTL, testbench, and physical-flow entry point.
- [`scripts/openlane_flow.py`](./scripts/openlane_flow.py): OpenLane and
  physical-flow helpers.

## Upstream AVG license

The copied `scripts/avg_replication.py` is distributed under the authors' MIT
license. The following notice applies to that file and its upstream utilities.

```text
MIT License

Copyright (c) 2024 Gautham Vasan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
