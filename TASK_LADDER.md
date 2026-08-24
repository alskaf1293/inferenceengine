# Task Ladder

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

Current status: the strict real Gym path emits from-scratch live AIF artifacts.
The real Gym path initializes the five PC roles from scratch, selects actions
inside the encoder/policy/transition/value/decoder loop, updates online with
batch size 1, and uses no stored policy seed, teacher rollout, or separate
reward-search phase.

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

These use the same live five-role path. Current Python status:

```text
walker2d_gym     -> pass, final mean return 335.75 / threshold 300
halfcheetah_gym  -> pass, final mean return 2231.23 / threshold 1000
humanoid_gym     -> pass, final mean return 1161.80 / threshold 1000
```

HalfCheetah and Humanoid use a compact locomotion preference model inside the
live planner. The current goal is to derive that model from real Gym reward:

```bash
python3 01_python_rtl/task_artifact.py --real-gym --task walker2d --preference-source reward --preference-iters 1
python3 01_python_rtl/task_artifact.py --real-gym --task halfcheetah --preference-source reward --preference-iters 1
python3 01_python_rtl/task_artifact.py --real-gym --task humanoid --preference-source reward --preference-iters 1
```

This labels the preference source as `reward_optimized_preference` in the
artifact metadata. Those compact preference parameters are optimized against
real Gym episode return before the same five-role AIF loop consumes them. Value
learning remains online TD from live reward during the batch-1 rollout.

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
