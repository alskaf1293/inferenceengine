# Efficiency Statement

This project should not claim that the inference engine has proven faster
from-scratch RL convergence than PPO/SAC/TD3. The locked claim is narrower and
stronger:

```text
prelearned / fixed G preference circuit
fixed or guarded starting policy
online encoder / decoder / transition adaptation
batch size 1
memory size 1
local-neighbor sparse connectivity
Q4.10 fixed-point RTL
same compact artifact feeds Verilator and GDS
```

The efficiency story is about replacing the traditional online RL training loop
with local physical inference and adaptation. Traditional RL convergence keeps
moving observations, activations, gradients, weights, replay samples, and
optimizer state through a von Neumann memory hierarchy. The inference engine
keeps the online adaptation path local: errors are generated near the state they
correct, and only sparse local role weights participate.

## Measured Ratios From Current Artifacts

Humanoid PPO source-policy training:

```text
PPO reaches solved threshold at roughly 503,808 environment steps.
The strong final Humanoid source policy uses 2,000,000 environment steps.
```

Humanoid inference-engine robustness/adaptation run:

```text
40 episodes * 1000 steps = 40,000 total environment steps
perturbation after 20 episodes = 20,000 post-perturb adaptation steps
batch size = 1
memory size = 1
```

Step-count comparison:

```text
PPO threshold vs full inference robustness run:
  503,808 / 40,000 = 12.6x fewer steps

PPO threshold vs post-perturb inference adaptation:
  503,808 / 20,000 = 25.2x fewer steps

Full PPO source training vs post-perturb inference adaptation:
  2,000,000 / 20,000 = 100x fewer steps
```

Humanoid connectivity / weight-edge traffic:

```text
dense equivalent edges: 1,053,696
active local artifact edges: 19,818

1,053,696 / 19,818 = 53.2x fewer active weight edges
```

The conservative measured statement is therefore:

```text
The current Humanoid evidence supports about 12x-25x fewer online
reconvergence/adaptation steps, plus about 53x fewer active weight edges in the
local sparse artifact.
```

## Hardware Projection

The hardware claim is not just that a simulator would run faster on silicon.
The important difference is that the learning process is physically different:

```text
traditional RL:
  rollout / replay
  dense forward passes
  dense backward passes
  global gradient movement
  optimizer-state movement
  repeated weight updates through memory

inference engine:
  local prediction errors
  local settling
  local sparse weight updates
  no replay-buffer-sized online memory
  no dense global backprop pass in the runtime adaptation path
```

The current OpenLane flow uses a conservative clock target:

```text
100 ns clock period = 10 MHz
```

A plausible local settle/update window of 100-1000 hardware cycles would imply:

```text
100 cycles at 10 MHz = 10 us
1000 cycles at 10 MHz = 100 us
20,000 post-perturb updates = 0.2 s to 2.0 s of on-chip update time
```

This is a projection until cycle counts and post-layout timing are measured.

## Claim Boundaries

Defensible now:

```text
order-of-magnitude faster online adaptation in environment-step count
tens-of-x less active weight-edge traffic on Humanoid
batch-1, memory-1 adaptation path
local sparse update structure
RTL/GDS path for the same artifact shape
```

Reasonable but not yet measured:

```text
hundreds-to-thousands-x lower physical adaptation latency/traffic versus a
traditional dense RL training loop, after accounting for local hardware
parallelism and reduced memory movement
```

Do not claim yet:

```text
1000x-10000x measured faster convergence
universal from-scratch RL convergence advantage
strict reward-only live G learning across all tasks
final silicon PPA superiority without post-layout cycle/power/area data
```

## Short Version

```text
The inference engine does not merely accelerate a software RL simulation. It
changes the physical learning loop: online adaptation is local, sparse, batch-1,
and memory-1, instead of dense global backprop through a von Neumann training
stack. Current Humanoid artifacts support roughly 12x-25x fewer adaptation
steps and 53x fewer active weight edges. Real hardware could compound this into
hundreds-to-thousands-x lower adaptation latency/traffic, but that remains a
projection until RTL cycle counts and post-layout timing are recorded.
```
