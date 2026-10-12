# GPU-Resident Active Inference Engine Plan

## Purpose

This file defines the GPU-resident bridge path for the active-inference /
predictive-coding engine.

The goal is not to create a new learner. The goal is to move the active software
anchor toward a device-resident execution model:

```text
passing PyTorch Walker learner
-> explicit GPU-owned update kernels
-> GPU-resident replay / batch64 / Adam / target / entropy state
-> persistent GPU loop
-> neuron-owned state layout experiments
-> later ASIC / GDS mapping
```

This path tests the execution organization before custom silicon. It does not
claim to be the final physical-neuron ASIC.

## Guardrail Relationship

The current project anchor remains the frozen passing Walker learner documented
in `ARCHITECTURE_GUARDRAILS.md`.

The GPU bridge must preserve the same learning semantics:

```text
policy objective: variational
replay: device-owned replay buffer
batch size: 64
optimizer: Adam
target networks: slow copies
entropy / temperature: automatic explicit state
policy samples: 64
transition model: enabled
transition coupling: precision-epistemic
```

Changing any of these is an ablation, not continuity with the anchor.

## Claim Boundary

The GPU bridge may claim:

```text
GPU-resident execution-model prototype
device-owned replay and learning loop
explicit update-kernel bridge away from PyTorch autograd
latency / memory-traffic / launch-overhead benchmark
host is not the learner/controller after launch
```

It may not claim:

```text
final Moravec-local ASIC
physical-neuron endpoint
GDS signoff
proof that CUDA locality equals hardware locality
strict bare Millidge Algorithm 1
```

The GPU reproduces the computational schedule and locality discipline. It does
not reproduce physical locality, dedicated wires, local SRAM, or instantiated
neuron circuits.

## Comparison Object

The GPU comparison object is:

```text
one logical PC neuron identity
-> one CUDA thread / Triton lane / warp-owned lane, depending on the benchmark
-> owned device-resident activity, error, bias, incoming-weight slice,
   gradient accumulator, Adam state, and target state
```

This means every GPU worker lane can execute one neuron update identity. It does
not mean a specific logical neuron is pinned forever to a named physical CUDA
core. NVIDIA exposes threads, warps, blocks, SMs, registers, shared memory, and
global memory; it does not expose fixed CUDA-core identities as placeable neural
circuits.

The future ASIC comparison object is:

```text
one logical PC neuron
-> one physical neuron/tile
-> one local MAC/update datapath reused over that neuron's fan-in
-> local registers/SRAM for activity, error, bias, incoming weights,
   gradient accumulators, Adam state, and target state
```

Therefore the fair comparison is not "CUDA core versus ASIC neuron". The fair
comparison is:

```text
GPU-local execution:
  many persistent logical neuron lanes scheduled by GPU hardware
  device-resident state
  SIMT/shared-memory/global-memory execution

ASIC-local execution:
  instantiated physical neuron/tile identities
  local state physically near the arithmetic
  fixed hardware schedule and local interconnect
```

The GPU benchmark is evidence for the executable workload shape. The future ASIC
proof must add an explicit cycle, memory-traffic, area, and energy model for the
physical neuron/tile object.

## No Von-Neumann-Intermediary Boundary

For this GPU path, "no von Neumann intermediary" means the CPU is not the active
learner, controller, sampler, optimizer, or scheduler of cognition after engine
launch.

Allowed CPU role:

```text
allocate memory
load initial weights and configuration
start the GPU engine
provide raw environment observations when the environment is external
receive actions
read logs / diagnostics
stop the run
```

Forbidden CPU role for a claimed GPU-resident engine:

```text
choose replay samples
assemble minibatches
call autograd / backward
compute gradients
apply Adam or any optimizer update
update target weights
update entropy / temperature
choose actions
schedule every learning phase from the host
repair instability
select checkpoints
swap policies
```

The GPU is still a digital machine. This path does not claim that CUDA is the
final anti-von-Neumann substrate. The narrower claim is that the CPU stops being
the runtime intermediary for inference, replay, action selection, and learning.

## Engine Object

The target GPU runtime object owns all adaptive state on device:

```text
GPUActiveInferenceEngine
  replay_buffer_device
  replay_address_rng_or_scan_state
  policy_weights
  G_or_value_weights
  transition_weights
  target_weights
  gradient_accumulators
  adam_m
  adam_v
  adam_step_state
  entropy_temperature_state
  policy_sample_rng_state
  phase_state_machine
  logs / action mailbox
```

The CPU may initialize state, provide external observations, receive actions,
and read logs. The CPU must not compute gradients, select replay samples, update
weights, choose actions, or run the learner control loop for a claimed
GPU-resident result.

## Staged Implementation

### Stage 1: Frozen Reference Packet

Extract one update packet from the current software learner:

```text
same initial weights and optimizer state
same replay contents
same batch64 addresses
same policy samples / RNG draws
same observations, rewards, dones, successors
same target weights and entropy state
```

Pass condition:

```text
the explicit GPU implementation produces matching forward values, gradients,
Adam state, updated weights, target weights, entropy state, and action outputs
within the declared numeric tolerance
```

### Stage 2: Explicit GPU Kernels

Implement normal launched CUDA kernels first:

```text
write replay sample
sample batch64 addresses on device
forward policy / G / transition
accumulate gradients
apply Adam
update target weights
update entropy / temperature
sample action
```

This stage prioritizes correctness over persistence.

### Stage 3: Device-Resident Loop

Move the learner control loop onto the GPU:

```text
while running:
    read observation mailbox
    run inference / forward phases
    choose action
    write transition into device replay
    draw or scan batch64 replay addresses
    accumulate gradients
    apply Adam / target / entropy updates
    emit action and logs
```

The host remains an I/O shell.

### Stage 4: Persistent Kernel

Replace repeated launches with one or more persistent kernels. Benchmark this
against the normal explicit-kernel version and the PyTorch reference.

This stage tests whether launch overhead, synchronization, and state residency
matter on GPU.

### Stage 5: Neuron-Owned Layout Experiments

Only after the explicit GPU learner passes parity:

```text
one thread / warp / block per PC neuron
local neuron state layout
local incoming-weight ownership
per-neuron or per-synapse gradient accumulation
warp-shuffle / shared-memory communication where appropriate
```

This stage tests whether CUDA can approximate the final neuron-local execution
discipline. It is an experiment, not the first correctness target.

## Local Update Contract

The hardware-facing update shape is:

```text
for recalled sample k in 0..63:
    compute local activity and local error
    g_i = local_error * presynaptic_activity_i
    grad_acc_i += g_i

after 64 samples:
    grad_mean_i = grad_acc_i / 64
    adam_m_i, adam_v_i = Adam(adam_m_i, adam_v_i, grad_mean_i)
    weight_i += adam_update_i
    target_weight_i = (1 - tau) * target_weight_i + tau * weight_i
    grad_acc_i = 0
```

Weights remain fixed during the batch64 accumulation window, matching minibatch
semantics.



## GPU-Owned Inner Loop Artifact

The `gpu-inner-loop` command is the first concrete no-CPU-inside-the-learner-loop
artifact:

```text
python3 scripts/gpu_resident_engine.py gpu-inner-loop   --neurons 16384   --fanin 128   --ticks 1024
```

Claim boundary:

```text
CPU role:
  allocate tensors
  launch one GPU chunk
  read the report

GPU role inside the launched chunk:
  execute repeated neuron ticks
  maintain activity/error state
  update local incoming weights
  update Adam m/v state
  update target slow-copy state
```

This is not yet the full Walker/MuJoCo learner. It is the first substrate test
showing that the learner's inner local-update loop can execute for many ticks on
the GPU without the CPU scheduling every tick.

## Moravec-Task Estimation

The GPU path now includes an `engine-estimate` command that connects measured
GPU-local neuron throughput to a hypothetical ASIC-local tile model.

The estimate separates three things:

```text
measured GPU-local execution:
  resident-neuron benchmark throughput on the actual GPU

projected ASIC-local execution:
  declared physical neuron/tile clock, cycles per synapse, tile count,
  local memory accesses, and energy assumptions

Moravec-style task pressure:
  control frequency, PC inference rounds, batch64 learning updates per tick,
  neuron count, and fan-in
```

This is the correct proof shape for future ASIC advantage claims:

```text
GPU measurement proves the workload shape is executable.
ASIC model states the physical tile assumptions.
Moravec estimate asks whether the declared engine has control-tick headroom.
Actual silicon would still be required to prove realized energy/latency.
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py engine-estimate   --benchmark-json runs/gpu_resident/resident_neurons_dense_fanin_sweep.json   --neurons 16384   --fanin 128   --pc-rounds 8   --batch-size 64   --learning-updates-per-tick 1   --control-hz 1000   --asic-clock-mhz 500
```

The output must be read as a conditional estimate, not a silicon result.

## Benchmark Matrix

Compare at least these modes:

```text
A. current PyTorch reference
B. explicit GPU kernels with normal launches
C. CUDA Graphs, if useful
D. persistent GPU-resident loop
E. neuron-owned layout experiment
```

Measurements:

```text
latency per action tick
latency per PC inference round
learning updates per second
device memory traffic
kernel-launch overhead
GPU occupancy
time to gait threshold
final continuous-run return
recovery after declared perturbation
```

## First Milestone

The first milestone is deliberately narrow:

```text
one role
one frozen batch64 packet
device-owned replay addresses
explicit gradient accumulation
explicit Adam update
explicit target update
hash or numeric parity against PyTorch
```

After this passes, extend to the policy, G/value, transition, entropy, and
full Walker loop.


## Immediate Build Sequence

The next concrete implementation work should happen in this order:

```text
1. add a GPU bridge mode beside the current software anchor
2. export one frozen Walker update packet from the PyTorch learner
3. implement a device-owned replay/address/gradient/Adam packet runner
4. compare packet outputs against the PyTorch reference
5. extend packet parity from one role to policy + G/value + transition
6. move replay sampling and policy sampling fully onto device
7. build a GPU-owned learner loop with normal kernel launches
8. only then convert the loop to a persistent kernel
```

The first implementation should optimize for exactness and debuggability, not
speed. Persistent execution is only meaningful after the explicit GPU update
matches the frozen software learner.

## Non-Goals

Do not start by writing the full five-network persistent CUDA organism.

Do not begin with thread-per-neuron as the correctness target.

Do not retune the learner to make the GPU version pass.

Do not hide PyTorch autograd inside the claimed GPU-resident learner.

Do not claim GPU locality is equivalent to ASIC locality.
