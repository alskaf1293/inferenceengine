# Project Guide

Known-good paper reproduction:

```text
_papers/DeepActiveInference/active_inference.jl
-> 01_python_rtl/run_cartpole_millidge.py bp
-> CartPole-v1 reaches final_avg50 = 500.0 over 15000 episodes
```

This paper-shaped baseline uses replay memory, minibatch 200, and a target
value net. Preserve it separately from the stricter batch-size-1/no-replay
hardware experiments.

Minibatch bridge result:

```text
batch 200 -> final_avg50 500.00, pass
batch 128 -> final_avg50 500.00, pass
batch 64  -> final_avg50 500.00, pass
batch 32  -> final_avg50 9.26, fail
batch 1   -> final_avg50 57.42, fail
```

The first preserved reduction point is batch 64. Naive minibatch-1 replay does
not preserve the paper result.

Next preserved bridge point:

```text
batch 64 + target_update_every 1 -> final_avg50 500.00, pass
batch 48 + target_update_every 1 -> final_avg50 131.52, fail
batch 32 + target_update_every 1 -> final_avg50 145.68, fail
```

So the current reduced-but-working CartPole anchor is batch 64 with the target
value net synced every episode.

First preserved batch-size-1 CartPole point:

```text
batch_size 1
replay_updates_per_step 1
replay_updates_per_episode 0
target_update_every 50
lr_value 0.001
lr_policy 0.001

seed 42 -> final_avg50 500.00, pass
seed 7  -> final_avg50 500.00, pass
```

This is batch-size-1 value learning during live interaction. It still preserves
two paper stabilizers: replay memory and the target value net.

Current Pendulum batch-size-1 Python anchor:

```text
python3 01_python_rtl/task_artifact.py --online-aif --task pendulum_gym \
  --online-episodes 200 --online-eval-every 10 --policy-eval-episodes 6 \
  --steps 200 --hidden 32 --online-lr 0.01 --online-actor-lr 0.0 \
  --online-policy-updates 24 --online-planning-candidates 48 \
  --online-planning-horizon 20 --online-exploration 0.10 --seed 42

initial mean return -1102.13
final mean return   -176.56
status pass
```

This emits:

```text
runs/pendulum_gym_online_ops/pendulum_gym_online_ops.npz
```

Boundary: this is the batch-size-1 AIF reward/preference-model path. The
stricter learned-value-only path is tracked separately below; current locked
strict Pendulum seed42 reaches -201.53.

This repo currently has one main hardware story:

```text
Python/task artifact or explicit widths
  -> local-neighbor topology manifest
  -> generated sequential Q4.10 PC RTL
  -> generated Python-equivalence testbench
  -> Verilator
  -> optional OpenLane/GDS
```

Run it:

```bash
python3 01_python_rtl/task_artifact.py --task cartpole
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential
```

Generate task artifacts:

```bash
python3 01_python_rtl/task_artifact.py --task cartpole
python3 01_python_rtl/task_artifact.py --task pendulum
python3 01_python_rtl/task_artifact.py --task mountaincar_continuous
python3 01_python_rtl/task_artifact.py --task all --solve
python3 01_python_rtl/task_artifact.py --task all
python3 01_python_rtl/task_artifact.py --real-gym --task all --policy-eval-episodes 4
python3 02_scripts/main_flow.py --engine artifact --artifact runs/pendulum_online_ops/pendulum_online_ops.npz --rtl-style sequential
```

Run the physical flow:

```bash
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential --run-openlane
python3 02_scripts/main_flow.py --engine artifact --artifact runs/pendulum_online_ops/pendulum_online_ops.npz --rtl-style sequential --run-openlane
```

## Files To Study

```text
01_python_rtl/task_artifact.py task dynamics -> batch-size-1 online artifacts
02_scripts/main_flow.py        one-command flow driver
02_scripts/manifest.py         local graph/edge manifest generation
02_scripts/rtl_gen.py          local Q4.10 PC RTL generation
02_scripts/tb_gen.py           Python expected behavior -> SystemVerilog testbench
02_scripts/run_test.sh         Verilator compile/run wrapper
02_scripts/dpi_casts.cc        tiny DPI helper used by Verilator tests
```

The active RTL is generated into `runs/<flow>/generated/`.

## Task Artifacts

`01_python_rtl/task_artifact.py` is the shared Python side of the task ladder.
Each task supplies its dynamics/environment boundary, dimensions, metric, and
tolerance. The shared code builds the five role artifacts, trains local masked
networks one sample at a time, writes the `.npz`, and writes a short Python
convergence report.

Current tasks in this shared path:

```text
cartpole
pendulum
mountaincar_continuous
acrobot
lunarlander_continuous
reacher
```

This is the rule to preserve:

```text
task-specific: dynamics/environment, metric, tolerance
shared: role schema, local masks, batch-size-1 online training, .npz format
```

Python order:

```text
first:  --solve    checks end-to-end task behavior in Python
second: artifact   checks five-role batch-size-1 artifact fitting
third:  main_flow  checks generated RTL against the artifact
```

## Current Claim

The current repo demonstrates one shared path from Python task artifacts to
local-neighbor Q4.10 PC RTL, Verilator equivalence/smoke tests, and OpenLane
GDS generation. Six lightweight task artifacts fit in Python and pass the
generated child RTL checks and repeated-timestep five-role engine wrapper
checks. The non-CartPole task ladder reaches routed GDS with zero TritonRoute
DRC and clean typical setup/hold timing. Final antenna signoff is still open.

The real Gymnasium artifact path covers the six task-ladder environments:
CartPole-v1, Pendulum-v1, MountainCarContinuous-v0, Acrobot-v1,
LunarLanderContinuous-v3, and Reacher-v5. The command above emits one `.npz`
per task under `runs/<task>_online_ops/`, with observations, actions, next
observations, rewards, dones, role weights/biases, local masks, and verification
ops. The six lightweight real-Gym Python artifacts currently pass:

```text
cartpole_gym                    final mean return 200.00
pendulum_gym                    final mean return -176.56
mountaincar_continuous_gym      final mean return 98.26
acrobot_gym                     final mean return -104.25
lunarlander_continuous_gym      final mean return 253.44
reacher_gym                     final mean return -8.25
```

All six real Gym artifacts have also been pushed through full-engine RTL
equivalence:

```text
cartpole_gym -> Verilator engine equivalence PASS
pendulum_gym -> Verilator engine equivalence PASS
mountaincar_continuous_gym -> Verilator engine equivalence PASS
acrobot_gym -> Verilator engine equivalence PASS
lunarlander_continuous_gym -> Verilator engine equivalence PASS
reacher_gym -> Verilator engine equivalence PASS
```

Boundary: these are Python behavior/artifact passes for the lightweight task
ladder. They are batch-size-1 online role-update artifacts, but not all are the
stricter learned-value-only path.

After the wrapper scheduler was fixed to pulse child PC networks for one cycle,
the Pendulum five-role engine still reaches route-clean GDS with clean typical
setup/hold timing and clean max slew/fanout/cap checks. Antenna remains open.
The larger Reacher five-role engine also reaches route-clean GDS after the
wrapper fix, with clean setup/hold timing and remaining max slew/antenna work.

The generated cores implement local-neighbor predictive-coding inference and
learning in Q4.10 fixed point. With fixed local degree, active edges scale with
the local graph rather than with dense all-to-all layer products.

## Current Inference Engine

The implemented hardware unit is a generated local-neighbor PC network block.
Each block contains layers of neurons, local adjacent-layer edges, Q4.10
activity state, predictions, errors, weights, and biases.

The CartPole engine wrapper composes five such blocks:

```text
encoder
transition
decoder
policy
value
```

These are the intended deep active-inference roles. The wrapper currently
loads observation/context boundary values, runs the encoder, moves the encoder
latent state into the policy/value/decoder networks, then runs the remaining
roles and exposes action, value, latent, decoder, and transition outputs.

This is now a connected five-network timestep shell. It is still not a full
autonomous CartPole controller with environment I/O and task policy wrapped
around it.

## Full Engine Target

The next engine milestone is to connect the five PC networks as one timestep
machine:

```text
observation/state boundary
  -> encoder PC network
  -> latent/state interface
  -> policy PC network -> action/output boundary
  -> value PC network  -> value/EFE boundary
  -> transition PC network -> next-state prediction
  -> decoder PC network -> reconstruction/prediction boundary
```

The important point is that each role should still be a generated local PC
network. Do not replace the PC blocks with a central software controller or a
normal dense MLP datapath. The wrapper may sequence ticks and move boundary
values, but activity/error/weight/bias updates belong inside the local PC
networks.

## Proposed Final Inference Engine

The target system is:

```text
real Gym environment
-> agent discovers useful behavior from reward, from scratch
-> batch-size-1 online updates during interaction
-> five predictive-coding roles
-> local-neighbor Q4.10 RTL
-> Verilator equivalence
-> OpenLane/GDS
```

The five hardware roles are:

```text
encoder     observation -> latent state
transition  latent/action -> next latent prediction
decoder     latent -> observation reconstruction
policy      latent/state -> action
value       latent/state -> reward, return, or expected-free-energy proxy
```

Strict Algorithm 1 status is tracked separately from older artifact/helper
paths. Do not call a task strict unless it obeys the hard gate:

```text
NO EXCEPTIONS

real Gym interaction
batch size 1 updates
learned encoder, transition, decoder, policy, and G/value
action selection through learned G / expected free energy
preferences encoded only as task reward/objective
no teacher/controller
no reward-search outer loop
no handcrafted action prior
no proxy target action
no imitation/distillation
no offline dataset
no minibatch
no replay buffer
no "solved" claim from artifact fitting alone

NO EXCEPTIONS
```

Current strict Algorithm 1 Python status:

```text
cartpole_gym seed42 -> pass, final learned-G return 200.0
cartpole_gym seed7  -> pass, final learned-G return 200.0
pendulum_gym seed42 -> pass, final learned-G return -201.53
pendulum_gym seed7  -> pass, final learned-G return -158.12
pendulum_gym seed13 -> fail, final learned-G return -987.52
harder Gym tasks    -> not yet strict-locked
```

Older six-task artifact/helper results remain useful for hardware-flow testing,
but they are not the strict Algorithm 1 claim.

Preserve these constraints:

```text
batch size 1
online learning during interaction
same artifact format for every task
same Python -> RTL -> GDS flow for every task
no separate task-specific hardware flow
no replacing PC cores with a normal MLP datapath
```

## Past Working Lessons

Older commits proved a useful physical hierarchy:

```text
K8 PC layer macro
  -> four-layer K8 chain macro
  -> five-chain inference-engine parent
  -> OpenLane routing
```

What worked there:

```text
2/3/4/5-layer K8 chain macros routed cleanly
five-network parent route reached DRT 0
each network stayed independent: no shared state, weights, or arithmetic
the parent wrapper only stitched network boundaries together
hard-macro parent routing worked best with simple per-network control pins
```

What to carry forward:

```text
prove one generated PC network first
then compose five proven networks
keep network internals local
keep parent-level wiring boring and explicit
avoid reviving old hard-macro folders unless needed for comparison
```

Current connected local-engine route evidence:

```text
command:
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential --run-openlane
python3 02_scripts/main_flow.py --engine artifact --artifact runs/pendulum_online_ops/pendulum_online_ops.npz --rtl-style sequential --run-openlane

observed:
Verilator child equivalence tests pass
Verilator engine wrapper equivalence test passes across repeated timesteps
OpenLane flow completes
KLayout GDS is produced
detailed routing violations = 0
typical setup/hold timing violations = 0

caveat:
final reports still show antenna violations, so this is route-clean GDS
evidence, not final signoff-clean silicon evidence.
```

## Preserve During Cleanup

Do not delete or break this main flow:

```text
02_scripts/main_flow.py
  -> 02_scripts/manifest.py
  -> 02_scripts/rtl_gen.py
  -> 02_scripts/tb_gen.py
  -> 02_scripts/run_test.sh
  -> optional OpenLane/GDS prep/run inside main_flow.py
```

Preserve these properties:

```text
local-neighbor topology
arbitrary generation-time width/depth
Q4.10 fixed-point arithmetic
mutable x/mu/eps/weights/biases
Verilator equivalence check against generated Python behavior
five-block CartPole inference-engine wrapper
optional RTL-to-GDS path
```

Safe cleanup rule: remove surrounding files only if the command below still
passes:

```bash
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential
```
