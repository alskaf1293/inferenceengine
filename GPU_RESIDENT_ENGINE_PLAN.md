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


## No-Parity Local-Neuron Efficiency Probe

This benchmark deliberately skips Walker packet parity. Its purpose is narrower:
measure whether a GPU can execute many local PC-neuron update identities with
device-owned state while the CPU does not schedule every neuron tick.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py gpu-inner-loop \
  --neurons 16384 \
  --fanin 128 \
  --ticks 2048 \
  --output runs/gpu_resident/gpu_inner_loop_16k_f128_t2048_no_parity.json
```

Current results:

```text
16,384 neurons, fanin 128, 16 ticks:
  4.112 ms, 63.75M neuron-ticks/s, 8.159B synapse-ticks/s

16,384 neurons, fanin 128, 256 ticks:
  126.184 ms, 33.24M neuron-ticks/s, 4.255B synapse-ticks/s

16,384 neurons, fanin 128, 2048 ticks:
  504.485 ms, 66.51M neuron-ticks/s, 8.514B synapse-ticks/s

16,384 neurons, fanin 64, 2048 ticks:
  248.617 ms, 134.96M neuron-ticks/s, 8.638B synapse-ticks/s

2,073 neurons, fanin 128, 2048 ticks:
  406.722 ms, 10.44M neuron-ticks/s, 1.336B synapse-ticks/s
```

Claim boundary:

```text
measured:
  one GPU launch executes many local update ticks internally
  each logical neuron lane owns activity/error/bias/incoming-weight state arrays
  no CPU scheduling inside the measured tick loop
  local-update throughput on the available RTX 4090

not measured:
  exact Walker learner correctness
  exact packet/update parity
  one logical neuron pinned to a named CUDA core
  full GPU-resident replay/action/environment loop
  ASIC energy or physical locality
```

This probe is useful for the execution-organization question: what happens when
the von-Neumann host stops controlling every tick and the device runs the local
update loop itself? It is not a learner-validity result.

## Walker-Topology GPU Benchmark

The `walker-topology-gpu` command loads the accepted Walker anchor and extracts
the real policy, G/value, and transition layer dimensions. It then runs the
GPU-local resident-neuron kernel for those exact layer widths, with explicit
batch/sample parallelism.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-topology-gpu   --sample-parallelism 64   --ticks 128   --output runs/gpu_resident/walker_topology_gpu_seed7_batch64.json
```

Claim boundary:

```text
measured:
  accepted Walker anchor topology
  real policy/G/transition layer widths
  batch64-shaped GPU execution lanes
  GPU-local neuron/update kernel timing

not yet measured:
  actual Walker weights inside the kernel
  actual replay tensors inside the kernel
  exact variational policy / G / transition objective parity
  full MuJoCo environment loop
```

This is the first GPU benchmark tied to the actual software learner shape rather
than a generic synthetic layer.


## Walker Device-Loop Benchmark

The `walker-device-loop` command moves one level closer to the actual embodied
loop without requiring packet parity. It uses the accepted Walker policy, G/value,
and transition weights, keeps replay tensors on the GPU, writes synthetic
transitions into the device replay buffer, samples batch64 indices on device, and
runs policy action, transition, current-G, and target-G phases each control tick.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-device-loop \
  --ticks 1024 \
  --warmup-ticks 16 \
  --batch-size 64 \
  --replay-capacity 8192 \
  --output runs/gpu_resident/walker_device_loop_seed7_t1024.json
```

Current result on the RTX 4090:

```text
128 ticks:  70.989 ms total, 0.555 ms/control tick, 1803 ticks/s
1024 ticks: 516.661 ms total, 0.505 ms/control tick, 1982 ticks/s
```

Per control tick this benchmark performs:

```text
policy action forward on the current observation
write one transition into device replay tensors
device-side batch64 replay index sampling
transition forward on replay batch
current twin-G forward on replay batch
policy forward on replay next observations
target twin-G forward on replay batch
small device-owned scalar bookkeeping signal
```

Claim boundary:

```text
measured:
  accepted Walker policy/G/transition weights
  device-owned synthetic observation stream
  device replay tensors and replay sampling
  Walker-shaped control tick timing
  no CPU computation of the network phases or replay tensors

not measured:
  exact Walker learning
  MuJoCo environment I/O
  exact stochastic policy samples
  exact losses/gradients/Adam/entropy/target update parity
  persistent kernel or CUDA Graph execution
  named CUDA-core pinning per neuron
```

This is the first Walker-shaped loop benchmark aimed directly at the question:
what happens when the runtime controller is reduced and the device owns the
policy/replay/G/transition work for each control tick?

## Walker CUDA Graph Benchmark

The `walker-cuda-graph` command captures one static Walker-shaped phase packet
as a CUDA Graph and replays it many times. This directly tests how much Python /
host launch overhead remains in the Walker-shaped GPU device-loop benchmark.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-cuda-graph \
  --replays 8192 \
  --warmup-replays 16 \
  --batch-size 64 \
  --replay-capacity 8192 \
  --output runs/gpu_resident/walker_cuda_graph_seed7_r8192.json
```

Current result on the RTX 4090:

```text
2048 graph replays: 215.181 ms total, 0.1051 ms/replay, 9518 replays/s
8192 graph replays: 848.645 ms total, 0.1036 ms/replay, 9653 replays/s
```

Comparison to the Python-ordered Walker device-loop:

```text
Python-ordered loop, 1024 ticks: 0.5046 ms/control tick
CUDA Graph static packet, 8192 replays: 0.1036 ms/replay
observed reduction: about 4.9x for this static phase sequence
```

Claim boundary:

```text
measured:
  accepted Walker policy/G/transition weights
  device replay tensors
  captured policy/replay/transition/current-G/target-G phase packet
  reduced host launch/phase-order overhead

not measured:
  changing observations each tick
  MuJoCo I/O
  exact learning updates
  stochastic policy sampling
  persistent kernel
```

This is the first concrete answer to the controller-overhead question: moving
the fixed Walker-shaped phase sequence from Python-ordered launches to CUDA Graph
replay cuts the measured per-packet time by roughly fivefold.

## Walker MuJoCo I/O Benchmark

The `walker-mujoco-io` command connects the GPU Walker phase machinery to the
real MuJoCo `Walker2d-v5` environment. The CPU owns the environment boundary,
but the accepted Walker policy, device replay tensors, transition forward,
current-G forward, and target-G forward phases run on the GPU.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-mujoco-io \
  --steps 512 \
  --batch-size 64 \
  --replay-capacity 8192 \
  --output runs/gpu_resident/walker_mujoco_io_seed7_s512.json
```

Current result:

```text
steps: 512
wall time per env step: 1.178 ms
measured GPU phase time per step: 0.879 ms
MuJoCo env.step time per step: 0.107 ms
total return over partial rollout: 1713.43
completed episodes: 0
```

Claim boundary:

```text
measured:
  real MuJoCo Walker observations/actions
  accepted Walker policy weights for action selection
  device-owned replay tensors
  device-side replay sampling after batch64 fills
  GPU transition/current-G/target-G phases on real rollout data

not measured:
  exact learning updates
  gradient/Adam/entropy/target update parity
  no-CPU environment execution
  persistent kernel
```

This is the first real-body I/O rung: the loop is connected to Walker again,
while the learner-like replay and network phases remain device-side.

## Explicit Local Update Kernel: Target Slow Copy

The `walker-explicit-slowcopy` command replaces one update equation with an
explicit Triton device kernel over the accepted Walker critic/target weights:

```text
target_i = (1 - tau) * target_i + tau * live_i
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-slowcopy \
  --repeats 1000 \
  --target-rate 0.005 \
  --output runs/gpu_resident/walker_explicit_slowcopy_seed7_r1000.json
```

Current result:

```text
Walker critic target parameter elements: 144,386
explicit Triton kernel: 11.894 us per full slow-copy update
parity vs PyTorch tensor update: passed
max_abs_delta: 0.0
```

Claim boundary:

```text
measured:
  one explicit local update equation
  actual accepted Walker critic/target parameter tensors
  device-side per-parameter kernel
  exact numeric parity with PyTorch tensor update

not measured:
  gradients
  Adam m/v update
  entropy update
  actor/critic/transition loss replacement
  full learning-loop replacement
```

This is the first concrete replacement of a PyTorch update mechanism with an
explicit hardware-shaped kernel. The next local kernels should be gradient
accumulation and Adam for one layer.

## Explicit Local Update Kernel: Adam Arithmetic

The `walker-explicit-adam` command replaces Adam optimizer arithmetic with an
explicit Triton device kernel when a gradient vector already exists:

```text
m_i = beta1 * m_i + (1 - beta1) * grad_i
v_i = beta2 * v_i + (1 - beta2) * grad_i^2
w_i = w_i - lr * m_hat_i / (sqrt(v_hat_i) + eps)
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-adam \
  --repeats 1 \
  --learning-rate 3e-4 \
  --output runs/gpu_resident/walker_explicit_adam_seed7_r1.json
```

Current result:

```text
Walker critic parameter elements: 144,386
explicit Triton Adam update: 69.632 us for one warmed update
parity vs PyTorch tensor update: passed
max_abs_delta: 1.49e-08
```

Claim boundary:

```text
measured:
  explicit per-parameter Adam arithmetic
  actual accepted Walker critic parameter vector
  fixed device gradient vector
  exact numeric parity with PyTorch tensor arithmetic

not measured:
  gradient computation
  gradient accumulation over batch64
  actor/critic/transition loss replacement
  entropy update replacement
  full learning-loop replacement
```

A 100-step run also passed numerically, but its timing includes Triton compiling
new specializations for changing bias-correction constants. The warmed one-step
result is the clean current timing datum.

## Explicit Local Gradient Kernel: Transition Final Layer

The `walker-explicit-linear-grad` command replaces autograd gradient transport
for one real Walker layer with an explicit batch64 device kernel. The tested
layer is the final linear layer of the transition model, `transition.net.4`.

The kernel computes:

```text
dy = d MSE(predicted_next, next_observation) / d predicted_next
grad_w[o, i] = sum_b dy[b, o] * hidden[b, i]
grad_b[o]    = sum_b dy[b, o]
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-linear-grad \
  --packet runs/forced_packets/stream_seed7_update000000.npz \
  --repeats 1000 \
  --output runs/gpu_resident/walker_explicit_linear_grad_transition_net4_packet000000_r1000.json
```

Current result:

```text
packet: stream_seed7_update000000.npz
layer: transition.net.4
batch size: 64
input dim: 256
output dim: 17
gradient elements: 4,369
explicit Triton gradient: 15.108 us per batch64 gradient
parity vs PyTorch tensor gradient: passed
max_abs_delta: 3.58e-07
```

Claim boundary:

```text
measured:
  explicit batch64 gradient accumulation
  real Walker packet replay tensors
  real accepted transition weights
  one real transition layer
  local-form rule: error times presynaptic activity, accumulated over batch64

not measured:
  hidden-layer error transport
  full transition-model gradient replacement
  actor/G gradient replacement
  Adam wiring after this gradient
  full learning-loop replacement
```

This is the first explicit replacement of autograd gradient transport for a real
Walker layer. The next bridge is to propagate the error through ReLU and repeat
this for `transition.net.2`, then combine gradient accumulation + explicit Adam
for one full transition update.

## Explicit Transition-Model Update

The `walker-explicit-transition-update` command combines the explicit pieces into
one full transition-model update on a real Walker packet:

```text
forward transition model
compute MSE output error
transport error through ReLU hidden layers
accumulate batch64 gradients for net.4, net.2, and net.0
apply explicit Adam update to all transition parameters
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-transition-update \
  --packet runs/forced_packets/stream_seed7_update000000.npz \
  --output runs/gpu_resident/walker_explicit_transition_update_packet000000.json
```

Current result:

```text
packet: stream_seed7_update000000.npz
explicit full transition update time: 697.344 us
parity vs tensor reference: passed
max_abs_delta: 3.58e-07
transition loss before: 20.5642
transition loss after explicit update: 20.1265
```

Claim boundary:

```text
measured:
  real Walker packet batch64
  real accepted transition weights
  explicit ReLU error transport
  explicit gradient accumulation for all transition layers
  explicit Adam update over all transition parameters

not measured:
  actor/policy explicit gradients
  G/critic explicit gradients
  entropy explicit update
  integration into the full MuJoCo learning loop
  packet after-hash parity against the frozen anchor
```

This is the first full role-local update replacement: the transition model can
perform one complete explicit gradient+Adam update without autograd for that
role.

## Explicit G / Critic Head Update

The `walker-explicit-critic-update` command applies the explicit update pattern to
one G/critic head on a real Walker packet:

```text
construct deterministic target Q from target critic head
forward current critic head
compute MSE error
transport error through ReLU hidden layers
accumulate batch64 gradients for qf*.4, qf*.2, qf*.0
apply explicit Adam update to that critic head
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-critic-update \
  --head qf0 \
  --packet runs/forced_packets/stream_seed7_update000000.npz \
  --output runs/gpu_resident/walker_explicit_critic_qf0_update_packet000000.json
```

Current results:

```text
qf0:
  explicit update time: 549.888 us
  parity vs tensor reference: passed
  max_abs_delta: 1.19e-07
  loss before: 0.4665
  loss after: 0.3583

qf1:
  explicit update time: 518.144 us
  parity vs tensor reference: passed
  max_abs_delta: 7.45e-08
  loss before: 0.5029
  loss after: 0.3791
```

Claim boundary:

```text
measured:
  real Walker packet batch64
  real accepted qf0/qf1 critic weights
  explicit ReLU error transport
  explicit gradient accumulation for one critic head
  explicit Adam update over that critic head

not measured / not yet exact anchor:
  twin-min target construction across both heads
  entropy term in target
  transition precision/epistemic coupling
  actor/policy update
  variational policy objective
  full frozen packet after-state parity
```

This is the first G/critic role explicit-update primitive. It proves the same
local-kernel pattern used for transition can update the G heads, but the full
critic objective still needs twin-min, entropy, and transition-coupling details
before it is the frozen-anchor critic update.

## Enriched Explicit G / Critic Target

The `walker-explicit-critic-update` command now supports a richer target
construction for the explicit critic-head update:

```text
--twin-min-target
--entropy-target
--transition-coupling-target
--policy-output-tanh
```

This adds three missing critic-target mechanisms to the explicit G primitive:

```text
twin-min target critic heads
entropy-shaped target term
transition prediction-error coupling bonus
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-critic-update \
  --head qf0 \
  --packet runs/forced_packets/stream_seed7_update000000.npz \
  --policy-output-tanh \
  --twin-min-target \
  --entropy-target \
  --transition-coupling-target \
  --transition-coupling 0.05
```

Current results:

```text
qf0 enriched target:
  explicit update time: 596.992 us
  parity vs tensor reference: passed
  max_abs_delta: 1.91e-06
  loss before: 16.8305
  loss after: 14.8475

qf1 enriched target:
  explicit update time: 623.616 us
  parity vs tensor reference: passed
  max_abs_delta: 1.91e-06
  loss before: 16.1053
  loss after: 14.2438
```

Claim boundary:

```text
measured:
  explicit critic-head gradients and Adam
  twin-min target construction
  entropy-shaped target term
  transition-coupling bonus from transition prediction error
  real Walker packet tensors

not exact yet:
  simultaneous twin-head critic optimizer state parity
  exact variational actor objective
  full packet after-state hash parity
```

The forced packet exporter now records the stochastic tensors needed to avoid
critic-target proxies:

```text
cached__target_next_actions: [64, 6]
cached__target_next_log_prob: [64, 1]
cached__target_q_real_successor: [64, 1]
cached__variational_policy_raw_actions: [4096, 6]
cached__variational_policy_actions: [4096, 6]
cached__variational_policy_loss: [1]
```

Using `--cached-target-actions`, the explicit critic update consumes the packet's
actual sampled target actions and target log-probs. Current cached-target results
on `stream_cached_seed7_update000000.npz`:

```text
qf0 cached target:
  explicit update time: 379.904 us
  parity vs tensor reference: passed
  max_abs_delta: 1.91e-06
  loss before: 18.5960
  loss after: 16.2270

qf1 cached target:
  explicit update time: 537.600 us
  parity vs tensor reference: passed
  max_abs_delta: 2.86e-06
  loss before: 17.9247
  loss after: 15.6464
```

This closes the stochastic next-action/log-prob proxy gap for the critic target.
A stricter packet-after mode now uses `--cached-target-q --loss-scale 0.5`,
which matches the software critic loss `0.5 * (MSE(qf0) + MSE(qf1))` and compares
explicit weights/Adam state against the packet after-state. Current results on
`stream_cached_seed7_update000000.npz`:

```text
qf0 packet-after exact:
  explicit update time: 460.800 us
  parity vs packet after-state: passed
  max_abs_delta: 9.54e-07

qf1 packet-after exact:
  explicit update time: 450.560 us
  parity vs packet after-state: passed
  max_abs_delta: 9.54e-07
```

The remaining exactness gaps are simultaneous twin-head wrapper parity and
composed full packet after-state parity.

## Explicit Variational Actor / Policy Update

The `walker-explicit-actor-update` command applies the explicit-update pattern to
the accepted variational policy objective. It consumes the cached raw action
samples exported from the real packet and computes the policy gradient without
PyTorch autograd:

```text
raw actions: cached__variational_policy_raw_actions, shape [64 * 64, 6]
actions: tanh(raw actions)
log_prob: tanh-Gaussian actor log probability
energy: detach(log_prob - min(G0, G1) / entropy_temperature)
per-observation energy centering over 64 policy samples
loss: entropy_temperature * mean(energy * log_prob)
```

The critic/G values used in `energy` come from the packet's after-critic state,
matching the software update order where the actor update follows the critic
optimizer step.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-actor-update \
  --packet runs/forced_packets/stream_cached_seed7_update000000.npz \
  --output runs/gpu_resident/walker_explicit_actor_update_cached_packet000000_v2.json
```

Current results:

```text
packet 000000:
  explicit actor update time: 1150.976 us
  parity vs packet after-state: passed
  max_abs_delta: 2.38e-07
  loss: 3.15791678

packet 000001:
  explicit actor update time: 1541.120 us
  parity vs packet after-state with nonzero Adam state: passed
  max_abs_delta: 8.92e-07
  loss: 2.14946103
```

Claim boundary:

```text
measured:
  real Walker packet batch64 observations
  real cached 64-sample variational policy raw actions per observation
  explicit tanh-Gaussian log-probability derivatives
  explicit local gradient transport through actor latent, mu, and log_std layers
  explicit Adam update using packet before optimizer state
  parity against recorded packet after actor weights and Adam state

not measured:
  composed full packet after-hash parity
  persistent GPU learner loop
  device-owned generation of the variational raw action samples
```

This closes the standalone actor/policy update primitive for the frozen
variational objective.

## Exact Packet Target Slow-Copy Update

The `walker-explicit-packet-target-update` command checks the target-network
slow-copy step at the frozen packet boundary:

```text
after_target = (1 - tau) * before_target + tau * after_live_critic
```

Unlike the earlier standalone slow-copy microbenchmark, this compares against
the packet's recorded `after__critic_target` tensors.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-packet-target-update \
  --packet runs/forced_packets/stream_seed7_update000000.npz \
  --output runs/gpu_resident/walker_explicit_packet_target_update_packet000000.json
```

Current results:

```text
packet 000000:
  explicit packet target update time: 72.704 us
  parity vs packet after-state: passed
  max_abs_delta: 0.0

packet 000001:
  explicit packet target update time: 74.752 us
  parity vs packet after-state: passed
  max_abs_delta: 0.0
```

Claim boundary:

```text
measured:
  real Walker packet before critic-target state
  real Walker packet after live critic state
  explicit target slow-copy arithmetic
  exact parity against recorded packet after critic-target state

not measured:
  actor/policy explicit gradients
  full packet after-hash parity
  persistent GPU learner loop
```

This makes the target-network mechanism exact at the packet boundary. It is one
of the frozen learner stabilizers needed by the forced mapping.

## Explicit Entropy / Temperature Update

The `walker-explicit-entropy-update` command replaces the automatic entropy /
temperature optimizer step with explicit owned scalar state and Adam arithmetic:

```text
grad_log_alpha = -mean(cached_log_prob + target_entropy)
Adam update over log_ent_coef, entropy m, entropy v, entropy step
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-entropy-update \
  --packet runs/forced_packets/stream_seed7_update000000.npz \
  --output runs/gpu_resident/walker_explicit_entropy_update_packet000000.json
```

Current results:

```text
packet 000000:
  explicit entropy update time: 80.896 us
  parity vs tensor reference and packet after-state: passed
  max_abs_delta: 2.91e-11
  log_ent_coef after: -0.000300000014

packet 000001:
  explicit entropy update time: 80.896 us
  parity vs tensor reference and packet after-state: passed
  max_abs_delta: 5.82e-11
  log_ent_coef after: -0.000600347761
```

Claim boundary:

```text
measured:
  real Walker packet cached entropy log-prob
  explicit scalar precision-temperature state
  explicit entropy Adam m/v/step arithmetic
  parity against recorded packet after-state, including nonzero optimizer state

not measured:
  composed full packet after-hash parity
  persistent GPU learner loop
```

This closes the standalone automatic entropy-state primitive. The remaining
software-side explicit-update gap is composition of transition + both critic
heads + actor + entropy + target slow-copy in the frozen packet order.


## Explicit Packet Update Suite

The `walker-explicit-packet-suite` command runs the explicit packet-level
primitives in the frozen software update order:

```text
1. transition model update
2. entropy / temperature update
3. G / critic qf0 update
4. G / critic qf1 update
5. variational actor / policy update
6. target critic slow-copy update
```

Each primitive consumes the same frozen packet fields and compares its explicit
weights / optimizer state against the packet after-state where applicable.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-packet-suite \
  --packet runs/forced_packets/stream_cached_seed7_update000000.npz \
  --output runs/gpu_resident/walker_explicit_packet_suite_cached_packet000000_v2.json
```

Current results:

```text
packet 000000:
  suite passed: true
  steps: 6
  max_abs_delta: 9.54e-07

packet 000001:
  suite passed: true
  steps: 6
  max_abs_delta: 9.54e-07

packet 000002:
  suite passed: true
  steps: 6
  max_abs_delta: 7.15e-07
```

Claim boundary:

```text
measured:
  three consecutive real Walker update packets
  explicit transition gradients + Adam
  explicit entropy scalar Adam
  explicit twin G/critic head gradients + Adam
  explicit variational actor gradients + Adam
  explicit target slow-copy
  packet after-state parity for each primitive

not yet measured:
  one fused stateful packet runner with a single live state object
  full after-hash parity from one composed execution
  GPU-resident MuJoCo learning loop with these explicit primitives replacing autograd
  persistent kernel
```

This proves every active update mechanism in the frozen Walker packet has an
explicit GPU-owned primitive that matches packet after-state over three
consecutive updates. The fused packet runner below is the stronger current
state-transition result.


## Fused Stateful Packet Runner

The `walker-explicit-fused-packet` command is the first fused packet transition
runner. Unlike `walker-explicit-packet-suite`, it does not merely run six
separate primitive commands. It loads one packet's before-state into live tensors
and mutates that state in the frozen software update order:

```text
live transition weights/Adam state
live entropy temperature/Adam state
live qf0 weights/Adam state
live qf1 weights/Adam state
live actor weights/Adam state
live critic-target weights
```

The live-state update order is:

```text
1. transition update from replay observation/action -> successor MSE
2. entropy/temperature Adam update
3. qf0 critic update using cached packet target-Q
4. qf1 critic update using cached packet target-Q
5. variational actor update using the fused after-critic state
6. target slow-copy using the fused after-critic state
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-fused-packet \
  --packet runs/forced_packets/stream_cached_seed7_update000000.npz \
  --output runs/gpu_resident/walker_explicit_fused_packet_cached000000.json
```

Current results:

```text
packet 000000:
  fused state transition passed: true
  max_abs_delta: 2.38e-07
  worst field: actor_loss

packet 000001:
  fused state transition passed: true
  max_abs_delta: 9.09e-07
  worst field: actor_weight

packet 000002:
  fused state transition passed: true
  max_abs_delta: 1.19e-07
  worst field: critic_m
```

Claim boundary:

```text
measured:
  one live state object per packet
  explicit mutation of transition, entropy, qf0, qf1, actor, and target state
  actor update consumes the fused after-critic state
  target update consumes the fused after-critic state
  composed after-state parity over three consecutive frozen packets

not yet measured:
  streaming many packets through one persistent live state without reloading packet before-state
  GPU-resident MuJoCo learning loop with explicit updates replacing autograd
  device-owned generation of replay samples and policy samples for new live experience
  persistent kernel
```

This turns the role primitives into a packet-bounded transition system. The
streaming packet runner below is now the stronger current bridge result.

A packet continuity audit also passes exactly:

```text
python3 scripts/gpu_resident_engine.py walker-packet-continuity \
  --packet-glob 'runs/forced_packets/stream_cached_seed7_update*.npz' \
  --output runs/gpu_resident/walker_packet_continuity_cached_seed7.json

packet pairs: 2
passed: true
max_abs_delta: 0.0
```

This proves that packet 000000 after adaptive state equals packet 000001 before
adaptive state, and packet 000001 after adaptive state equals packet 000002
before adaptive state.

## Streaming Explicit Packet Runner

The `walker-explicit-stream-packets` command initializes live adaptive state once
from the first cached Walker packet, then streams the explicit update over the
packet sequence without reloading each packet's before-state.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-explicit-stream-packets \
  --packet-glob 'runs/forced_packets/stream_cached_seed7_update*.npz' \
  --output runs/gpu_resident/walker_explicit_stream_packets_cached_seed7.json
```

Current result:

```text
packets: 3
passed: true
max_abs_delta: 1.10e-06

packet 000000:
  passed: true
  max_abs_delta: 2.38e-07
  worst field: actor_loss

packet 000001:
  passed: true
  max_abs_delta: 1.10e-06
  worst field: actor_weight

packet 000002:
  passed: true
  max_abs_delta: 1.10e-06
  worst field: actor_weight
```

Claim boundary:

```text
measured:
  one live adaptive state initialized from packet 000000 before-state
  three explicit update steps streamed through that same live state
  transition, entropy, qf0, qf1, actor, and target updates all explicit
  no per-packet reload of before weights or optimizer state
  after-state parity at every packet boundary

not yet measured:
  live MuJoCo environment interaction
  device-owned replay sampling for newly collected transitions
  device-owned generation/export of fresh variational policy samples
  replacing the current CUDA-autograd Walker learner loop with this explicit core
  persistent kernel
```

This is the current strongest software-to-explicit-device bridge. It has become
a multi-update explicit transition system over a continuous packet stream. The
next step is to move this streaming update core into the real GPU Walker learning
loop, replacing the CUDA autograd updates there.

## Walker MuJoCo CUDA Learning-Update Benchmark

The `walker-mujoco-learn` command adds actual CUDA learning updates to the real
MuJoCo Walker I/O loop. It loads the accepted SB3 actor/critic weights on CUDA,
keeps replay tensors on device, and performs CUDA autograd/Adam updates for:

```text
transition model MSE
automatic entropy coefficient
critic / G network
actor / policy network
target critic slow-copy
```

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-mujoco-learn \
  --steps 512 \
  --batch-size 64 \
  --replay-capacity 8192 \
  --learning-starts 64 \
  --train-freq 1 \
  --gradient-steps 1 \
  --output runs/gpu_resident/walker_mujoco_learn_seed7_s512.json
```

Current results:

```text
256 steps: 193 updates, 4.917 ms/env step wall, 5.499 ms/update, return 541.63
512 steps: 449 updates, 4.461 ms/env step wall, 4.359 ms/update, return 1344.74
```

Claim boundary:

```text
measured:
  real MuJoCo Walker I/O
  accepted actor/critic weights on CUDA
  device-owned replay tensors
  CUDA autograd/Adam updates for transition, entropy, critic, actor, target copy
  online weight/state changes during the rollout

not measured / not claimed:
  final local-PC gradient replacement
  exact frozen variational anchor update
  packet after-hash parity
  persistent kernel
  no-CPU environment execution
```

This closes the first practical GPU learning rung: the Walker loop is no longer
only forward/replay movement; it performs online CUDA learning updates. It is
still an ablation bridge, because the actor objective is SAC-style rather than
the exact frozen variational anchor objective.

## Walker Tensor Forward Parity

The `walker-forward-gpu` command loads the accepted Walker anchor tensors and
runs policy, twin G/value, and transition forward passes through Triton GPU
kernels, comparing against PyTorch on the same batch.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-forward-gpu   --batch-size 64   --tolerance 1e-3   --output runs/gpu_resident/walker_forward_gpu_seed7_batch64.json
```

Current result:

```text
passed: true
max_abs_delta: 0.0006103515625
mean_abs_delta: 8.821233368649928e-06
```

Claim boundary:

```text
measured:
  actual accepted Walker policy weights
  actual accepted Walker twin G/value weights
  actual accepted Walker transition weights
  Triton GPU forward kernels
  PyTorch-vs-Triton numeric parity on batch64 synthetic inputs

not yet measured:
  actual replay batch tensors
  loss/objective computation
  backward/local update parity
  Adam/target/entropy update parity on real Walker packets
  full GPU-resident MuJoCo learner loop
```

## Walker Packet Forward / Objective Bridge

The `walker-update-gpu` command consumes real exported forced-update packets from
the accepted Walker learner and runs the before-update policy, log-std head,
transition model, current G/value networks, target G/value networks, and
transition MSE objective through Triton GPU kernels. The reference is PyTorch
tensor math on the exact same replay batch and packet weights.

Current command shape:

```text
python3 scripts/gpu_resident_engine.py walker-update-gpu \
  --packet runs/forced_packets/stream_seed7_update000000.npz \
  --tolerance 1e-3 \
  --output runs/gpu_resident/walker_update_gpu_packet000000.json
```

Current packet results:

```text
packet000000: passed, max_abs_delta=1.9073486328125e-06
packet000001: passed, max_abs_delta=2.384185791015625e-06
packet000002: passed, max_abs_delta=2.86102294921875e-06
```

Claim boundary:

```text
measured:
  real exported Walker replay batch64 tensors
  real before-update Walker actor / G / target-G / transition weights
  Triton GPU forward kernels
  transition MSE objective parity
  PyTorch-vs-Triton numeric parity on three real packets

not yet measured:
  stochastic policy-sample parity
  autograd gradient parity or local/PC replacement
  transition / critic / actor / entropy Adam update parity
  target slow-copy after-state parity
  full after-state hash parity from GPU execution
  full GPU-resident MuJoCo learner loop
```

This is the first bridge step using real Walker learner packets rather than
synthetic inputs.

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

## Walker MuJoCo Explicit Update Smoke

The `walker-mujoco-explicit-learn` command connects the explicit update bridge to real `Walker2d-v5` environment I/O. It uses the accepted Walker anchor weights, device replay tensors, explicit transition/G/policy gradient code, explicit Adam arithmetic, explicit entropy state, and explicit target slow-copy updates.

Current command:

```text
python3 scripts/gpu_resident_engine.py walker-mujoco-explicit-learn   --steps 512   --learning-starts 64   --batch-size 64   --replay-capacity 8192   --gradient-steps 1   --train-freq 1   --policy-samples 64   --output runs/gpu_resident/walker_mujoco_explicit_learn_smoke_s512.json
```

Current result on the RTX 4090:

```text
steps: 512
explicit updates: 449
completed episodes: 2
total return over rollout: 1053.04
wall time per env step: 129.924 ms
learn GPU time per update: 147.310 ms
action GPU time per step: 0.273 ms
last actor loss: 0.4449
last critic loss: 23.7728
last transition loss: 0.1561
last entropy coefficient: 0.8647
```

Claim boundary:

```text
measured:
  real MuJoCo Walker observations/actions
  accepted Walker anchor initialization
  device-owned replay tensors
  batch64 replay sampling inside the GPU loop
  explicit transition update
  explicit twin-G/critic update
  explicit variational policy update
  explicit Adam arithmetic
  explicit target slow-copy update
  explicit entropy/temperature state update

not measured:
  300k neutral-to-gait acquisition
  seed-robust learning success
  persistent CUDA kernel
  no-CPU environment execution
  ASIC or GDS implementation
```

This is the first live Walker loop where the learning update path is no longer `optimizer.step()`/autograd. It is still an integration smoke, not the final inference engine result.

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


## Efficiency Question Runs

Question 1: does resident, neuron-owned execution reduce controller overhead and expose a scalable local-computation regime?

Current evidence:

```text
gpu-inner-loop, 16,384 logical neurons, fanin 128, 2048 ticks:
  artifact: runs/gpu_resident/question_efficiency_inner_loop_16k_f128_t2048.json
  best elapsed: 477.871 ms
  neuron ticks/sec: 70.216M
  synapse ticks/sec: 8.988B

walker-device-loop, accepted Walker weights, Python-ordered GPU phases:
  artifact: runs/gpu_resident/question_efficiency_walker_device_loop_t1024.json
  1024 ticks: 515.881 ms
  ms/control tick: 0.504
  ticks/sec: 1984.954

walker-cuda-graph, accepted Walker phase packet:
  artifact: runs/gpu_resident/question_efficiency_walker_cuda_graph_r8192.json
  8192 replays: 841.722 ms
  ms/replay: 0.103
  replays/sec: 9732.431
```

Current answer: yes, the GPU can measure this regime. The strongest current controller-overhead evidence is the Walker-shaped CUDA Graph packet: 0.103 ms versus 0.504 ms for the Python-ordered Walker device loop. The resident synthetic neuron loop also reaches 8.988B synapse-ticks/sec with device-owned state. This is GPU execution evidence, not ASIC energy/area proof.
