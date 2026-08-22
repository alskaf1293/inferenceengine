# Task Ladder

The hardware scale-up path is:

```text
CartPole
-> Pendulum
-> MountainCarContinuous
-> Acrobot
-> LunarLanderContinuous
-> Reacher / MuJoCo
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
2. Artifact defines network roles, widths, weights, biases, and local masks.
3. Local PC manifest is generated.
4. RTL is generated.
5. Verilator equivalence passes.
6. Engine wrapper exposes the correct task boundary.
7. OpenLane route-clean GDS is produced if the task reaches physical flow.
```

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
CartPole five-network local PC inference engine
-> Verilator checks pass
-> OpenLane produces route-clean GDS
```

Do not scale to the next task by creating a parallel flow. Extend the current
Python -> manifest -> RTL -> Verilator -> optional GDS flow.
