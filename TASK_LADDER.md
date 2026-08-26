# Task Ladder

## Paper Reproduction Anchor

Preserve this as the known-good behavioral baseline before tightening hardware
constraints:

```text
source: _papers/DeepActiveInference/active_inference.jl
task: CartPole-v1
method: policy net + value net
training: replay memory, minibatch 200, target value net
episodes: 15000
local reproduction:
  /home/gregoryv/miniconda3/envs/dsl2/bin/python 01_python_rtl/run_cartpole_millidge.py bp --episodes 15000 --device cpu
observed result:
  final_avg50 = 500.0
  best = 500
```

This is the paper-shaped working result. It is not the stricter
batch-size-1/no-replay hardware loop.

First bridge step: reduce only the replay minibatch and leave the rest of the
paper-shaped algorithm alone.

```text
batch 200: final_avg50 = 500.00, best = 500, pass
batch 128: final_avg50 = 500.00, best = 500, pass
batch 64:  final_avg50 = 500.00, best = 500, pass
batch 32:  final_avg50 = 9.26,   best = 500, fail
batch 1:   final_avg50 = 57.42,  best = 269, fail
```

Saved CSVs:

```text
runs/cartpole_paper_bp_batch200_15000.csv
runs/cartpole_paper_bp_batch128_15000.csv
runs/cartpole_paper_bp_batch64_15000.csv
runs/cartpole_paper_bp_batch32_15000.csv
runs/cartpole_paper_bp_batch1_15000.csv
```

So the first preserved reduction point is batch 64. The next bridge step should
start from batch 64, not batch 1.

Second bridge step: keep batch 64 and sync the target value net every episode.

```text
batch 64, target_update_every 1: final_avg50 = 500.00, best = 500, pass
batch 48, target_update_every 1: final_avg50 = 131.52, best = 500, fail
batch 32, target_update_every 1: final_avg50 = 145.68, best = 500, fail
```

Saved CSVs:

```text
runs/cartpole_paper_bp_batch64_target1_15000.csv
runs/cartpole_paper_bp_batch48_target1_15000.csv
runs/cartpole_paper_bp_batch32_target1_15000.csv
```

So the next preserved point is:

```text
batch 64
target_update_every 1
replay memory still enabled
episodic policy-history update still enabled
```

Third bridge step: keep the paper target-network lag, but make value learning
batch-size 1 and move value updates into the live environment timestep.

```text
batch 1
replay_updates_per_step 1
replay_updates_per_episode 0
target_update_every 50
lr_value 0.001
lr_policy 0.001
```

Observed results:

```text
seed 42: final_avg50 = 500.00, best = 500, pass
seed 7:  final_avg50 = 500.00, best = 500, pass
```

Saved CSVs:

```text
runs/cartpole_bp_batch1_stepupdate_target50_lr1e3_15000.csv
runs/cartpole_bp_batch1_stepupdate_target50_lr1e3_seed7_15000.csv
```

This is the first preserved batch-size-1 CartPole point. It still uses replay
memory and the target value net, but each value update consumes one sampled
transition.

## Pendulum Batch-1 Anchor

Fresh Pendulum-v1 Python milestone:

```text
command:
  python3 01_python_rtl/task_artifact.py --online-aif --task pendulum_gym \
    --online-episodes 200 --online-eval-every 10 --policy-eval-episodes 6 \
    --steps 200 --hidden 32 --online-lr 0.01 --online-actor-lr 0.0 \
    --online-policy-updates 24 --online-planning-candidates 48 \
    --online-planning-horizon 20 --online-exploration 0.10 --seed 42

result:
  status = pass
  initial mean return = -1102.13
  final mean return = -176.56
  solved threshold = -200.0
```

Saved artifact:

```text
runs/pendulum_gym_online_ops/pendulum_gym_online_ops.npz
runs/pendulum_gym_online_ops/pendulum_gym_online_ops.verify.json
```

This preserves the five-role, batch-size-1, online-update structure:

```text
encoder
decoder
transition
policy
value
```

Important boundary: the passing Pendulum path uses the task reward/preference
model inside the live AIF action loop. The stricter learned-value-only path was
tested and did not solve Pendulum yet.

The hardware scale-up path is:

```text
CartPole
-> Pendulum
-> MountainCarContinuous
-> Acrobot
-> LunarLanderContinuous
-> Reacher / MuJoCo
-> Walker2d
-> HalfCheetah
-> Humanoid
```

Each task should preserve the same main flow:

```text
Python task artifact
-> local-neighbor PC topology manifest
-> generated Q4.10 PC RTL
-> generated Verilator equivalence test
-> connected inference-engine wrapper when needed
-> optional OpenLane/GDS
```

## Done Criteria Per Task

For each new task, do this in order:

```text
1. Python agent/artifact runs.
2. Artifact training is online: batch size 1, one transition/sample at a time.
3. Artifact defines network roles, widths, weights, biases, and local masks.
4. Python verification shows role-fit convergence for that task.
5. Local PC manifest is generated.
6. RTL is generated.
7. Verilator equivalence passes.
8. Engine wrapper exposes the correct task boundary.
9. OpenLane route-clean GDS is produced if the task reaches physical flow.
```

## Final Target

The proposed inference engine is not just "can export a controller." The target
is:

```text
real Gym task
-> behavior is discovered from reward
-> updates happen online, one sample at a time
-> five PC roles are learned/updated
-> one artifact is emitted
-> the same artifact drives RTL generation and verification
-> the same RTL path reaches GDS
```

The five roles stay fixed across tasks:

```text
encoder
transition
decoder
policy
value
```

## Current Working Software Baseline

Preserve this as the current behavior anchor before shrinking supports:

```text
Pendulum-v1:
  replay1/batch1 paper-shaped path passes.

MountainCarContinuous-v0:
  batch1 with large replay passes.

Acrobot-v1:
  high replay / batch64 passes.

Reacher-v5:
  continuous actor + learned G passes.

HalfCheetah-v5:
  continuous actor + learned G passes.
  diagnostic rerun:
    runs/halfcheetah_continuous_aif_highreplay_gdiag_200.json
    final mean return = 3105.11 / threshold 1000
    diag_g_abs_td_error = 0.1220
    diag_g_action_std = 0.1546
    diag_g_actor_margin = 0.3882
    diag_g_actor_top_frac = 0.6875
  batch shrink with replay=100000 and target_tau=0.005:
    batch 256 -> pass, final mean return 3105.11, actor_top_frac 0.6875
    batch 128 -> pass, final mean return 5663.18, actor_top_frac 0.7500
    batch 64  -> pass, final mean return 1970.34, actor_top_frac 0.5313
    batch 32  -> pass, final mean return 1458.23, actor_top_frac 0.6250
    batch 16  -> pass, final mean return 1242.11, actor_top_frac 0.5000
    batch 8   -> fail, final mean return 431.47, actor_top_frac 0.3750
  current boundary:
    batch 16 is the smallest passing point for this exact setup.
    batch 8 is the first failed shrink point.
  fixed-G hardware-story test:
    source G:
      runs/halfcheetah_fixed_g_source.pt
      trained from the passing continuous actor/G run.
      final mean return = 5663.18 / threshold 1000
    frozen G + plastic actor:
      runs/halfcheetah_fixed_g_plastic_actor_batch16_200.json
      batch 16, replay 100000
      final mean return = 3307.22 / threshold 1000
      actor_top_frac = 0.7500
      result: locomotion is preserved with G fixed and actor plastic.
    frozen G + plastic actor, hardware-strict stress:
      runs/halfcheetah_fixed_g_plastic_actor_batch1_mem1_200.json
      batch 1, memory 1
      final mean return = -593.97 / threshold 1000
      result: fail.
    frozen G + plastic actor, batch-only stress:
      runs/halfcheetah_fixed_g_plastic_actor_batch1_mem100k_200.json
      batch 1, replay 100000
      final mean return = -593.87 / threshold 1000
      result: fail.
  fixed-G boundary:
    Hardcoding G removes the reward-to-G learning bottleneck.
    For HalfCheetah, fixed G + plastic policy works at batch 16.
    Batch 1 policy adaptation still fails, even when replay is large.

Walker2d-v5:
  PPO-shaped AIF passes.

Humanoid-v5:
  PPO-shaped AIF passes.
```

Boundary:

```text
These prove learned behavior in software.
They do not by themselves prove the hardware-strict loop.
The hardware bridge starts by making amortized G reliable enough that action
selection can be local and online.
```

## G-Centered Bridge Gate

Before removing replay/minibatch/trajectory supports, check G directly:

```text
G TD fit:
  does G(state, action) match the learned reward/future target?

G action sensitivity:
  does changing action at the same state change G enough to steer control?

Actor follows G:
  does the actor's chosen action score above random candidate actions?
```

The continuous runner logs these fields:

```text
diag_g_abs_td_error
diag_g_td_std
diag_g_action_std
diag_g_actor_margin
diag_g_actor_top_frac
```

Only after these look stable should we shrink supports again.

Current status: keep two claims separate. The paper-shaped CartPole baseline
works with replay, minibatches, and a target value net. The stricter
batch-size-1/no-replay hardware loop is still experimental and should not be
described as the reproduced paper result.

## Python Fit Milestone

Before pushing a task into RTL/GDS, run the software fit pass:

```bash
python3 01_python_rtl/task_artifact.py --task all --solve
python3 01_python_rtl/task_artifact.py --task all
python3 01_python_rtl/task_artifact.py --real-gym --task all --policy-eval-episodes 4
```

Current Python fit tasks:

```text
cartpole
pendulum
mountaincar_continuous
acrobot
lunarlander_continuous
reacher
```

`--task all` covers the six built-in lightweight tasks. `--real-gym --task all`
covers the real Gymnasium ladder:

```text
cartpole_gym
pendulum_gym
mountaincar_continuous_gym
acrobot_gym
lunarlander_continuous_gym
reacher_gym
walker2d_gym
halfcheetah_gym
humanoid_gym
```

`--solve` checks end-to-end policy behavior in the Python task dynamics.
The artifact command checks batch-size-1 online fitting for the five roles.
Do both before pushing a task into RTL/GDS.

Current lightweight solve status:

```text
python3 01_python_rtl/task_artifact.py --task all --solve
-> pass for cartpole, pendulum, mountaincar_continuous, acrobot,
   lunarlander_continuous, reacher
```

Current lightweight real-Gym Python artifact status:

```text
cartpole_gym                    pass, final mean return 200.00
pendulum_gym                    pass, final mean return -176.56
mountaincar_continuous_gym      pass, final mean return 98.26
acrobot_gym                     pass, final mean return -104.25
lunarlander_continuous_gym      pass, final mean return 253.44
reacher_gym                     pass, final mean return -8.25
```

`--online-aif` is the older standalone Pendulum path. The main real Gym path is
now `--real-gym`.

## Boundary Rule

Keep the chip boundary explicit:

```text
inside chip:
PC network state, prediction, error, weights, biases, inference ticks, local learning ticks

outside chip unless deliberately moved in:
environment physics, reward calculation, replay buffer, experiment logging, task reset logic
```

## Current Anchor

Current locked milestone:

```text
Six lightweight task artifacts
-> Python solve/fitting checks pass
-> generated local Q4.10 RTL checks pass
-> five-role engine wrapper equivalence checks pass across repeated timesteps
-> non-CartPole OpenLane/GDS flows complete
-> TritonRoute DRC = 0
-> typical setup/hold timing violations = 0
-> final antenna signoff still open
```

| Task | OpenLane/GDS | TritonRoute DRC | Setup/Hold | Antenna |
| --- | --- | ---: | --- | --- |
| pendulum_gym | complete | 0 | clean | open |
| pendulum | complete | 0 | clean | open |
| mountaincar_continuous | complete | 0 | clean | open |
| acrobot | complete | 0 | clean | open |
| lunarlander_continuous | complete | 0 | clean | open |
| reacher | complete | 0 | clean | open |

Wrapper-fixed physical anchor:

```text
pendulum and reacher five-role engines
-> wrapper output equivalence passes
-> fixed one-cycle child tick scheduler
-> OpenLane flow completes
-> TritonRoute DRC = 0
-> typical setup/hold timing violations = 0
-> final antenna signoff still open
```

Pendulum has clean max slew/fanout/cap checks after the wrapper fix. Reacher
still reports max slew warnings, but reaches GDS with zero TritonRoute DRC and
clean setup/hold timing.

Real Gymnasium source anchor:

```text
python3 01_python_rtl/task_artifact.py --real-gym --task all --policy-eval-episodes 4
-> pass for CartPole-v1, Pendulum-v1, MountainCarContinuous-v0,
   Acrobot-v1, LunarLanderContinuous-v3, Reacher-v5
-> emits six real Gym .npz artifacts
-> each artifact contains five PC roles, local masks, rollout data, and
   verification ops
-> rollouts use the live five-role AIF loop with task preferences
-> no stored policy seed, per-step teacher/controller rollout, or separate
   reward-search phase in this path
```

Harder MuJoCo tasks now in the ladder:

```text
walker2d_gym
halfcheetah_gym
humanoid_gym
```

These can use the same live five-role path. Current Python status from the
older preference-assisted runs:

```text
walker2d_gym     -> pass, final mean return 369.07 / threshold 300
halfcheetah_gym  -> pass, final mean return 2376.34 / threshold 1000
humanoid_gym     -> pass, final mean return 1161.80 / threshold 1000
```

Those numbers are not the strict final claim. They used optional locomotion
preference assistance inside the planner. Keep that path only as exploratory
scaffolding.

The strict path we actually want is:

```text
NO EXCEPTIONS

real Gym reward
-> online TD value/G learning
-> online transition learning from observed next states
-> one live policy action per timestep
-> local TD/G error reinforces the live action when it beats expectation
-> no proxy target action
-> no separate reward-search phase
-> no handcrafted gait prior
-> candidate actions may be scored only by learned G / expected free energy
-> no separate optimizer/search outside the live action-selection step
-> no best-checkpoint restore unless equivalent weight checkpoint hardware exists

NO EXCEPTIONS
```

Use this command shape for strict runs:

```bash
python3 01_python_rtl/task_artifact.py --real-gym --task halfcheetah --strict-online-aif
python3 01_python_rtl/task_artifact.py --real-gym --task humanoid --strict-online-aif
```

Current strict Algorithm 1 status:

```text
CartPole-v1:
  strict learned-G action selection passes seed42 and seed7 at 200 return.

Pendulum-v1:
  previous pass numbers used best-net restore and are invalid under the
  no-restore hardware gate.
  current live-final strict loop is not solved yet.

HalfCheetah-v5:
  short runs can show small forward-motion pockets.
  longer live-only runs do not stabilize into locomotion.

The strict loop currently keeps the right constraints, but the local policy/G
update is not strong enough yet for stable locomotion.
```

Optional older preference experiments:

```bash
python3 01_python_rtl/task_artifact.py --real-gym --task walker2d --preference-source reward --preference-init random --preference-iters 8 --preference-population 48 --preference-sigma 0.35
python3 01_python_rtl/task_artifact.py --real-gym --task halfcheetah --preference-source reward --preference-init random --preference-iters 8 --preference-population 48 --preference-sigma 0.35
python3 01_python_rtl/task_artifact.py --real-gym --task humanoid --preference-source reward --preference-init seed --preference-iters 3 --preference-population 32 --preference-sigma 0.12
```

These label the preference source as `reward_optimized_preference` in the
artifact metadata. Do not describe them as the main no-shortcut Algorithm 1
path.

State-conditioned reward prior path:

```bash
python3 01_python_rtl/task_artifact.py --real-gym --task halfcheetah --preference-source reward --preference-model policy --preference-iters 12 --preference-population 64 --preference-basis 24 --preference-sigma 0.35
```

This learns a compact `state -> action` prior from real Gym reward using a
random-feature policy. It is closer to the RL shape than a gait equation, but it
is still not the strict main path:

```text
HalfCheetah policy prior -> pass, final mean return 3293.42 / threshold 1000
Humanoid policy prior    -> not yet, reached 982.72 / threshold 1000
```

Real Gym RTL anchor:

```text
cartpole_gym -> full-engine Verilator equivalence PASS
pendulum_gym -> full-engine Verilator equivalence PASS
mountaincar_continuous_gym -> full-engine Verilator equivalence PASS
acrobot_gym -> full-engine Verilator equivalence PASS
lunarlander_continuous_gym -> full-engine Verilator equivalence PASS
reacher_gym -> full-engine Verilator equivalence PASS
```

Small-GDS Pendulum anchor:

```text
runs/pendulum_gym_online_ops/pendulum_gym_h16_online_ops.npz
-> solved Pendulum-v1 in Python: final mean return -156.59
-> five-role local Q4.10 RTL equivalence passes
-> OpenLane completes with 32g Docker memory
-> GDS: /tmp/ol_pendulum_gym_h16_engine_local_q4_10_flow_32g/runs/pendulum_gym_h16_engine_local_q4_10_route_32g/results/signoff/pendulum_gym_engine_local_q4_10.klayout.gds
-> TritonRoute DRC = 0
-> typical setup/hold timing violations = 0
-> final antenna signoff still open: 13748 pin, 9255 net
-> max slew warning still open
```

Best antenna cleanup result so far:

```text
same h16 Pendulum artifact and same generated RTL
-> mid-size floorplan + heuristic/input diode insertion
-> OpenLane flow completes
-> TritonRoute DRC = 0
-> typical setup/hold timing violations = 0
-> antenna improves to 397 pin, 390 net
-> still not final antenna-clean signoff
```

Antenna/split lesson from older physical work:

```text
what worked before:
tiny parent signoff closed antenna by inserting sink diodes before routing,
regenerating route guides, then running detailed routing.

what did not fully close here yet:
the simplified Pendulum engine is a flat standard-cell five-role design.
It is easier to understand, but it has many more routed nets than the old
tiny hard-macro parent and still needs antenna cleanup.

current repo hook:
main_flow.py exposes OpenLane diode/antenna knobs so the same flow can try
heuristic diode insertion without creating another parallel physical flow.
```

Repeated-timestep wrapper verification:

```text
cartpole
pendulum
mountaincar_continuous
acrobot
lunarlander_continuous
reacher
```

Each task passes a two-timestep wrapper equivalence test with persistent PC
network state between wrapper ticks.

Current task artifact path:

```text
01_python_rtl/task_artifact.py
-> runs/<task>_online_ops/<task>_online_ops.npz
-> 02_scripts/main_flow.py --engine artifact --artifact ...
```

Currently implemented in that shared path:

```text
cartpole
pendulum
mountaincar_continuous
acrobot
lunarlander_continuous
reacher
```

Do not scale to the next task by creating a parallel flow. Extend the current
Python -> manifest -> RTL -> Verilator -> optional GDS flow.
