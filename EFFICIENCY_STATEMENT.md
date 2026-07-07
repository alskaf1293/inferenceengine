# Inference Engine Efficiency Statement

This project is not claiming to beat GPUs at large batched dense tensor
throughput.  The efficiency claim is narrower and stronger:

> For online embodied control and active inference, the engine can run the
> observe-infer-act-update loop with latency tied mostly to local tick time,
> while avoiding repeated global movement of weights and state.

## Correct Complexity Model

The relevant task-time unit is one predictive-coding network tick.

For the current RTL neuron core, one tick is scheduled as:

```text
prediction over N inputs:      N + 1 cycles
error:                         1 cycle
back-sum over M inputs:        M cycles
back-vector over N outputs:    N cycles
weight update over N+bias:     N + 1 cycles
state update:                  1 cycle
```

So the per-layer tick cost is approximately:

```text
cycles_per_tick_layer = 3N + M + 4
```

where:

```text
N = fan-in from the layer above
M = back input / fan-out contribution from the layer below
```

Because neurons in a layer are spatially instantiated, a network tick is
bounded by the worst local layer schedule:

```text
network_cycles_per_tick = max_layer(3N_layer + M_layer + 4)
```

Task latency is therefore:

```text
task_time = task_ticks * network_cycles_per_tick / clock
```

This is the key architectural distinction:

```text
CPU/GPU streamed dense work:   latency tends to scale with total active weights
local PC fabric:              latency tends to scale with ticks and worst fan-in/fan-out
```

For dense width `H`, this means:

```text
CPU/GPU streamed work:  O(H^2)
local tick latency:     O(H)
local area/energy:      O(H^2)
```

The design trades global memory traffic and repeated tensor passes for local
physical state and local tick dynamics.

## Example Latencies

These are pre-layout estimates.  OpenROAD/OpenLane results should replace the
clock and capacitance assumptions.

### CartPole

Rough current proof path:

```text
max N ~= 6
max M ~= 4
cycles/tick = 3*6 + 4 + 4 = 26
ticks ~= 86
clock ~= 100 MHz
```

Estimated task time:

```text
86 * 26 / 100 MHz ~= 22 us
```

CartPole is mainly a correctness and execution-model proof.  It is too small to
be the strongest efficiency benchmark.

### Humanoid-Scale Control

For a dense hidden width `H`, with `N ~= H` and `M ~= H`:

```text
cycles/tick ~= 4H + 4
```

At 60 total PC ticks and 250 MHz:

```text
H=256:   cycles/tick ~= 1,028   task time ~= 0.25 ms
H=512:   cycles/tick ~= 2,052   task time ~= 0.49 ms
H=1024:  cycles/tick ~= 4,100   task time ~= 0.98 ms
```

This is the intended sweet spot: a single embodied agent running a fast
observe-infer-act-update loop, not a large offline batch.

### Larger Latent World Models

For active latent/tiled modules, using 80 ticks and 500 MHz:

```text
H=2048:  cycles/tick ~= 8,196    task time ~= 1.31 ms
H=4096:  cycles/tick ~= 16,388   task time ~= 2.62 ms
H=8192:  cycles/tick ~= 32,772   task time ~= 5.24 ms
```

The important phrase is **active module**.  A naive monolithic world model that
activates every parameter every step is not the target.  The scalable path is
latent, tiled, sparse, or gated active computation.

## Energy Model

Latency and energy scale differently.

Latency is dominated by:

```text
ticks * worst local fan-in/fan-out schedule
```

Energy and area are dominated by:

```text
active local fabric and active synaptic/state switching
```

Approximate 32-bit movement costs:

```text
local register/SRAM-like access:  5-20 pJ
global/DRAM access:              500-1000 pJ
```

So for the same number of active touches:

```text
global movement costs ~= 25x-200x more energy than local access
```

This is the core energy claim.  The engine does not make large models free; it
moves the cost from repeated global data movement into local switching, area,
and routed capacitance.

## Comparison To GPUs

GPUs are excellent throughput machines when work can be batched into large dense
tensor operations.

Embodied online control is different:

```text
batch size = 1
tight latency budget
stateful inference
frequent updates
small-to-medium kernels
synchronization between phases
changing input distribution
```

A GPU-style loop tends to look like:

```text
observe -> launch kernels -> stream weights/activations -> synchronize
        -> act -> launch update kernels -> stream optimizer/model state
```

The local inference-engine loop is closer to:

```text
clamp observation -> run local ticks -> read action/state -> update local weights
```

The GPU comparison is therefore:

```text
GPU latency:   overhead + streamed active work / effective throughput
local latency: ticks * max_layer(3N + M + 4) / clock
```

For optimized batched inference-only workloads, GPUs may win.

For batch-1 online infer-and-learn control, the local PC engine can plausibly
win in latency and should have a stronger energy story because weights and
state do not need to be repeatedly moved through global memory.

## Distribution Shift

The distribution-shift advantage is not magic generalization.  It comes from
fast local adaptation.

Conventional deployment often looks like:

```text
train offline -> freeze policy/model -> deploy
```

When the environment changes, the system must survive with static parameters or
wait for expensive retraining.

This engine is designed for:

```text
continuous inference
local state settling
local weight updates
persistent learned synaptic state
```

So distribution shift can be less brutal when the shift is within the model's
reachable structure:

```text
sensor drift
dynamics changes
terrain/load changes
morphology calibration
latent-state mismatch
policy/value recalibration
```

It can still fail if the model cannot represent the new regime, if local updates
destabilize, or if the active module is wrong.  The claim is that cheap,
continuous local adaptation makes many shifts less catastrophic than a frozen
offline policy.

## Adaptation-Speed Extrapolation

Adaptation speed has two separate pieces:

```text
hardware adaptation latency:
  how fast one observe-infer-act-update loop runs

learning adaptation horizon:
  how many online update steps are needed before behavior improves
```

The hardware part follows directly from the tick-time model:

```text
task_time_per_step = task_ticks * max_layer(3N + M + 4) / clock
adaptation_time    = adaptation_steps * task_time_per_step
```

The learning horizon is empirical.  It depends on the shift, the learning rates,
the representation, and whether the shifted dynamics are reachable by the local
PC subnetworks.

### CartPole

Using the rough proof-path estimate:

```text
cycles/tick ~= 26
ticks/step  ~= 86
clock       ~= 100 MHz
task_time   ~= 22 us
```

Then:

```text
10 adaptation steps:    ~= 0.22 ms
100 adaptation steps:   ~= 2.2 ms
1000 adaptation steps:  ~= 22 ms
```

For CartPole, hardware is not the bottleneck.  The question is whether the PC
learning rule adapts stably to the changed dynamics.  CartPole proves that the
online update loop can run extremely quickly, but it is too small to be the
strongest scaling evidence.

### Humanoid-Scale Control

For a Humanoid-style active-inference controller with hidden width `H=512`:

```text
cycles/tick ~= 2,052
ticks/step  ~= 60
clock       ~= 250 MHz
task_time   ~= 0.49 ms
```

Then:

```text
10 adaptation steps:    ~= 4.9 ms
100 adaptation steps:   ~= 49 ms
1000 adaptation steps:  ~= 0.49 s
```

For `H=1024`:

```text
task_time ~= 0.98 ms
```

Then:

```text
10 adaptation steps:    ~= 9.8 ms
100 adaptation steps:   ~= 98 ms
1000 adaptation steps:  ~= 0.98 s
```

This is the practical control claim: Humanoid-scale online adaptation could
happen on the order of milliseconds to sub-seconds, depending on how many
environment steps the local learning dynamics need.

Small shifts may be corrected in tens to hundreds of milliseconds:

```text
sensor bias
mass or payload changes
friction changes
terrain slope
joint calibration drift
moderate latent-state mismatch
```

Larger shifts may need hundreds or thousands of update steps:

```text
new gait regime
large terrain change
damaged actuator
unmodeled contact dynamics
major morphology mismatch
```

### Larger World Models

For world models, the same calculation applies to the active latent tile or
module:

```text
adaptation_time = adaptation_steps * active_tile_time
```

The total parameter count is not the right latency variable if most of the model
is inactive.  Adaptation remains fast only if the changed part of the world is
localized to active modules whose state and weights stay near compute.

If a distribution shift forces the system to activate or rewrite a huge
monolithic model, the advantage collapses back toward a streaming machine.  The
scalable path is:

```text
local latent modules
tiled active world state
sparse/gated updates
small local corrections every control step
```

The deeper advantage is that every control step can also be an adaptation step.
Adaptation is not a separate expensive retraining process; it is part of the
online control loop.

## Summary Claim

The clean claim is:

```text
For online active-inference control, task latency scales mainly with tick count
and worst local fan-in/fan-out, while energy benefits from keeping weights and
state local instead of repeatedly moving them through global memory.
```

For CartPole, this proves the execution path.

For Humanoid-scale control, this is the likely near-term efficiency target.

For future world models, the approach remains plausible only if the active
working set is local, tiled, sparse, or gated.
