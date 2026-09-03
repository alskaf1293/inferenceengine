# Project Guide

Main Python software simulation:

```text
01_python_rtl/adaptive_aif_sim.py
```

This is the active adaptive-inference workbench. The current hardware-facing
story is fixed/pretrained `G` as a preference/reward circuit, with online
adaptation in the sensor/world side. The current locked path freezes both `G`
and the policy circuit, while encoder/decoder/transition learn online.

Fixed-G command shape:

```bash
python3 01_python_rtl/adaptive_aif_sim.py --fit-g-from-ppo --load-ppo runs/<task_policy>.pt --save-g runs/<task_g>.pt
python3 01_python_rtl/adaptive_aif_sim.py --fixed-g-robustness --freeze-policy --load-g runs/<task_g>.pt --load-policy runs/<task_policy>.pt --export-artifact runs/<task>_fixed_g_online_ops/<task>_fixed_g_online_ops.npz
python3 02_scripts/main_flow.py --engine artifact --artifact runs/<task>_fixed_g_online_ops/<task>_fixed_g_online_ops.npz --rtl-style sequential
```

The first two commands are the software story. The third command checks that
the exported fixed-G artifact still enters the Python->RTL->Verilator flow.

Current h64 physical scaling bridge:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz \
  --rtl-style sequential --skip-learn --emit-tiled-role-rtl
```

This checks that each five-role network can be split into K8 local tiles and
rebuilt with bit-exact Verilator behavior. The next hardware step is replacing
the rebuilt edge list with actual K8 edge-compute tile modules.

Current stronger tile-module check:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz \
  --rtl-style sequential --skip-learn --emit-tile-module-role-rtl
```

This emits actual K8 tile modules, wraps them back into each role, compares
each original role against its tile-module role, and compares the original
five-role engine against the tile-module five-role engine.

## Full Inference Engine Flow

This is the flow to preserve and build toward:

```text
1. Source skill
   Get a good policy for the task.

2. Fixed circuits
   Freeze:
   - G / preference model
   - initial policy Q(a|s)

3. Adaptive circuits
   Keep plastic:
   - encoder
   - decoder
   - transition/world model
   - eventually policy, but gated/slow

4. Python proof
   Show batch1/memory1 online adaptation:
   - world model improves
   - sensor model stays stable
   - behavior survives perturbation
   - policy adaptation helps or at least does not destroy behavior

5. Artifact export
   Emit one .npz containing:
   - five role networks
   - fixed/plastic flags
   - local topology
   - Q4.10 metadata
   - verification ops

6. Hardware flow
   .npz
   -> local RTL
   -> Verilator equivalence PASS
   -> OpenLane GDS PASS

7. Scale proof
   Repeat on:
   - CartPole
   - Pendulum
   - Reacher
   - HalfCheetah
   - Walker2d
   - then Humanoid
```

Current boundary:

```text
fixed G + fixed policy + adaptive encoder/decoder/transition is the locked
hardware-facing path.

adaptive policy is the next research target, but it must be slow/gated and
must not damage already working behavior.
```

Current Walker2d policy-plasticity rule:

```text
safe default:
  freeze policy
  keep encoder/decoder/transition plastic online

if testing policy plasticity:
  use transition-through-G
  use state-delta transition
  use a completed previous-episode collapse gate
  do not gate on current in-episode return

current result:
  previous-episode floor 100 passes seeds 42/7/13 at action_scale_after=0.8
  and does not damage gait, but mostly leaves policy plasticity off.

do not claim:
  Walker2d policy adaptation improves behavior.
```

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

Current active task ladder:

```text
cartpole
pendulum
reacher
halfcheetah
walker2d
humanoid
```

Legacy side tasks, not active ladder targets:

```text
mountaincar_continuous
acrobot
lunarlander_continuous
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
GDS generation. The active ladder is CartPole, Pendulum, Reacher, HalfCheetah,
Walker2d, and Humanoid. Older MountainCarContinuous, Acrobot, and
LunarLanderContinuous files/results are legacy side work, not the ladder to
optimize around.

The artifact path emits one `.npz` per task under `runs/<task>_online_ops/`,
with observations, actions, next observations, rewards, dones, role
weights/biases, local masks, and verification ops. Lightweight real-Gym Python
artifacts currently pass:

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
no best-checkpoint restore unless equivalent weight checkpoint hardware exists
no "solved" claim from artifact fitting alone

NO EXCEPTIONS
```

Current strict Algorithm 1 Python status:

```text
cartpole_gym seed42 -> pass, final learned-G return 200.0
cartpole_gym seed7  -> pass, final learned-G return 200.0
pendulum_gym        -> not live-final solved yet after banning best-net restore
harder Gym tasks    -> not yet strict-locked
```

Older six-task artifact/helper results remain useful for hardware-flow testing,
but they are not the strict Algorithm 1 claim.

## Current AIF Checkpoint

Do not collapse these into one claim. They answer different questions.

```text
1. Strict Algorithm 1
   Goal:
     reward/objective -> learned G -> policy/action selection
     batch 1, memory 1, no replay, no teacher, no offline data
   Current status:
     CartPole strict passes.
     Pendulum and harder locomotion are not locked under this gate.

2. Fixed prelearned G bridge
   Goal:
     freeze a good G/value circuit, then test whether the other networks and
     policy can adapt around it.
   Current status:
     HalfCheetah fixed G + plastic policy works at batch 16 / large memory.
     Walker2d fixed G can produce a working extracted policy.

3. Fixed G + batch1/memory1 robustness
   Goal:
     fixed G, online encoder/decoder/transition, online policy adaptation.
   Direct-G Walker2d result:
     pre-perturb policy works: mean return 342.83.
     transition learns online: loss 0.0159 -> 0.00136.
     reconstruction learns online: loss 0.0444 -> 0.00330.
     policy does not recover after actuator perturbation:
       post-perturb final mean return 112.64.
   Transition-through-G Walker2d result:
     implemented policy update:
       action -> transition -> predicted next state -> fixed G score
     seed42, action_scale_after=0.8:
       pass, post-perturb final mean return 305.33 / threshold 300.
     seed7, action_scale_after=0.8:
       near miss, post-perturb final mean return 296.80 / threshold 300.
     seed13, action_scale_after=0.8:
       fail, post-perturb final mean return 168.05.
     seed13 extended to 160 episodes:
       fail, post-perturb final mean return 155.19.
     action_scale_after=0.9 seeds 42/7/13:
       fail, final means 181.69 / 97.40 / 160.71.
     seed-stable fix:
       state-space delta transition
       transition-through-G policy update
       5 post-perturb warmup episodes
       policy trust coefficient = 0.1
       policy learning rate = 0.00001
       action_scale_after=0.8 seeds 42/7/13:
         pass, final means 345.29 / 342.75 / 346.74.
```

Interpretation:

```text
The online sensor/world-model side can adapt under fixed G.
Policy recovery through G + transition is seed-stable on Walker2d for the
current 0.8 actuator-scale perturbation when the policy update uses a
state-delta transition model, warmup, and trust-region penalty.
Do not generalize this beyond Walker2d / this perturbation without rerunning
the same gate.
```

Do not repeat these holes:

```text
do not call artifact fitting "task solved"
do not call PPO-shaped AIF "hardware strict"
do not call fixed-G extraction "from-scratch Algorithm 1"
do not add parallel flows for each task
do not switch to RL transfer unless explicitly labeled as a separate baseline
```

Humanoid fixed-G checkpoint:

```text
source PPO-shaped checkpoint:
  runs/humanoid_ppo_500k_best.pt
  eval mean return = 2124.39

fitted fixed G:
  runs/humanoid_ppo_500k_fit_g.pt
  mean rollout return used for fit = 1695.57

G-only extracted policy:
  runs/humanoid_ppo_500k_extracted_policy_from_g.pt
  fail, eval mean return = 230.50

PPO-policy converted to deterministic robustness policy:
  runs/humanoid_ppo_500k_policy_from_ppo.pt
```

Humanoid robustness status:

```text
0.8 actuator scale:
  seed42 with adaptation fails:
    pre-perturb mean = 1689.55
    post-perturb final mean = 252.15 / threshold 1000

0.9 actuator scale, Walker-style adaptation:
  trust coef 0.1, lr 0.00001:
    seed42 fails, final mean = 245.01

0.9 actuator scale, safer adaptation:
  state-delta transition, transition-through-G, warmup 5,
  trust coef 1.0, lr 0.000001:
    seed42 passes, final mean = 1017.42 / threshold 1000
    seed7 fails, final mean = 830.52 / threshold 1000
    seed13 passes, final mean = 1151.96 / threshold 1000

0.9 actuator scale, no policy adaptation:
  seed42 passes, final mean = 1224.26 / threshold 1000
  seed7 passes, final mean = 1638.27 / threshold 1000
  seed13 passes, final mean = 1633.57 / threshold 1000

0.9 actuator scale, guarded adaptation:
  adapt policy only while current episode return is below 1000:
    seed42 fails, final mean = 965.54 / threshold 1000
    seed7 fails, final mean = 928.14 / threshold 1000
    seed13 passes, final mean = 1031.83 / threshold 1000
```

Interpretation:

```text
Humanoid has a robust learned policy for mild actuator weakening.
The current fixed-G world/sensor learning path runs online.
Humanoid is seed-stable for 0.9 actuator scaling when policy is preserved and
the online world/sensor models keep adapting.
The policy adaptation rule is not seed-stable on Humanoid yet and can hurt.
Do not claim Humanoid policy-adaptive recovery yet.
```

Current locomotion boundary:

```text
Up through Walker2d:
  fixed prelearned G
  learned policy
  online encoder/decoder/transition learning
  policy recovery through transition -> G
  batch 1 / memory 1
  multi-seed perturbation recovery
  PASS for tested perturbation.

Humanoid:
  fixed prelearned G
  learned policy
  online encoder/decoder/transition learning
  policy preserved/frozen
  multi-seed mild perturbation robustness
  PASS.

Humanoid policy-adaptive recovery:
  policy updates through transition -> G
  NOT seed-stable yet.
```

Duplicated fixed-G robustness setup below Walker2d:

```text
HalfCheetah-v5:
  source policy:
    runs/halfcheetah_ppo_300k_best.pt
    eval mean = 1724.96 / threshold 1000
  fixed G:
    runs/halfcheetah_ppo_300k_fit_g.pt
  deterministic policy:
    runs/halfcheetah_ppo_300k_policy_from_ppo.pt
  0.8 actuator scale, policy preserved:
    seed42 fails, final mean = 960.99 / threshold 1000
    seed7 fails, final mean = 979.54 / threshold 1000
    seed13 fails, final mean = 971.63 / threshold 1000
  0.9 actuator scale, policy preserved:
    seed42 passes, final mean = 1453.90 / threshold 1000
    seed7 passes, final mean = 1451.33 / threshold 1000
    seed13 passes, final mean = 1440.27 / threshold 1000

Reacher-v5:
  source policy:
    runs/reacher_fixed_g_h64/reacher_source_policy_redistill.pt
    eval mean = -4.06 / threshold -10
  fixed G:
    runs/reacher_fixed_g_h64/reacher_fixed_g_redistill.pt
  deterministic policy:
    same redistilled policy checkpoint
  sensor-noise robustness, policy preserved:
    sensor_noise_after = 0.3
    sensor_filter_alpha = 0.7
    seed42 passes, final mean = -8.24 / threshold -10
    seed7 passes, final mean = -8.52 / threshold -10
    seed13 passes, final mean = -7.79 / threshold -10
  boundary:
    Reacher robustness is solved as fixed G + fixed policy + online
    sensor/world adaptation. Do not use policy plasticity for Reacher
    sensor-noise tests unless separately revalidated.

Pendulum-v1:
  attempted source policy:
    runs/pendulum_ppo_100k_best.pt
    eval mean = -965.12 / threshold -250
  boundary:
    PPO-shaped source policy did not solve, so fixed-G robustness was not run.

Legacy side tasks:
  MountainCarContinuous-v0 and LunarLanderContinuous-v3 are not active ladder
  targets. Do not spend cleanup or robustness time on them unless the ladder is
  explicitly reopened.
```

## Plasticity Policy

For the Moravec-regime inference engine, use this default split:

```text
G / value / preference:
  freeze, or update only on a much slower timescale.
  This network defines what counts as good: balance, stability, target
  reaching, energy, safety, task objective.

encoder:
  plastic.
  Adapts to sensor calibration, observation statistics, and body/environment
  changes.

decoder:
  plastic.
  Keeps the sensor reconstruction model aligned with the current body and
  environment.

transition:
  plastic.
  Learns changing body/world dynamics: terrain, payload, actuator strength,
  friction, joint wear, contact changes.

policy:
  stable by default.
  Allow only slow or gated plasticity when performance collapses or prediction
  error says the current controller is no longer valid.
```

Reason:

```text
Walker2d tolerated policy plasticity.
Humanoid did not: policy updates damaged a working gait.

So the safer general rule is:
  fixed durable preferences
  + adaptive world/sensor model
  + preserved policy with cautious gated adaptation
  = robust sensorimotor behavior
```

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

Current scaling lesson:

```text
Do not ask OpenLane/Yosys to flatten a large plastic five-role engine into one
standard-cell block.

For larger h64/h128 artifacts, preserve the same artifact -> RTL -> Verilator
front end, but make physical export hierarchical:

artifact roles
  -> local PC blocks/layers
  -> hardened network macros
  -> five-network parent wrapper
  -> OpenLane routes parent-level stitching

This is why old K8/local-neighbor runs scaled farther: repeated local blocks
were hardened and reused instead of reopened as one giant mux/register problem.

Role-level macro staging alone is not enough for h64. A frozen policy role still
stalled in Yosys synthesis when treated as one child macro. The next physical
export boundary must be inside each role:

h64 role
  -> K8/local-neighbor tiles or layer macros
  -> role/network macro
  -> five-role parent wrapper
```

Current representative K8 tile-module OpenLane command:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz \
  --rtl-style sequential \
  --skip-learn --skip-verilator --emit-tile-module-role-rtl \
  --run-openlane \
  --openlane-hierarchy tiles \
  --openlane-target tilemod \
  --openlane-roles all \
  --openlane-tiles first \
  --openlane-heuristic-diodes \
  --openlane-diode-on-ports both
```

This routes one representative K8 tile from each role. It produces GDS with
zero detailed-route violations and clean typical setup/hold timing. Antenna is
reduced but still nonzero, so this is a route-clean tile-macro anchor, not final
signoff-clean silicon.

Current stronger policy all-tile command:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz \
  --rtl-style sequential \
  --skip-learn --skip-verilator --emit-tile-module-role-rtl \
  --run-openlane \
  --openlane-hierarchy tiles \
  --openlane-target tilemod \
  --openlane-roles policy \
  --openlane-tiles all \
  --openlane-heuristic-diodes \
  --openlane-diode-on-ports both
```

2026-08-26 result: policy role all generated K8 tiles reached GDS, 38/38.
Detailed-route violations were 0 total, typical setup/hold were clean, and
antenna remained nonzero up to 5 pin / 5 net. This proves the policy role's K8
physical boundary scales across all its generated tile variants.

Current full all-role tile result:

```text
artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
roles: encoder, transition, decoder, policy, value
K8 tile modules: 190 / 190 reached GDS
TritonRoute violations: 0 total
typical setup/hold violations: 0 / 0
antenna: still nonzero, worst role transition at 12 pin / 11 net
```

This proves the K8 physical boundary scales across the whole five-role h64
inference-engine artifact. The next physical step is macro composition:
hardened K8 tiles -> role wrappers -> five-role engine parent.

Current K8 macro-composition staging:

```text
command:
python3 02_scripts/main_flow.py \
  --engine artifact \
  --artifact runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz \
  --rtl-style sequential \
  --out-dir runs/pendulum_fixed_g_h64_tile_openlane \
  --skip-learn \
  --skip-verilator \
  --emit-tile-module-role-rtl \
  --compose-k8-macros \
  --macro-tile-work-dirs /tmp/ol_pendulum_h64_k8_policy_all_tiles_diode,/tmp/ol_pendulum_h64_k8_remaining_roles_all_tiles_diode

manifest:
runs/pendulum_fixed_g_h64_tile_openlane/macro_composition/k8_macro_composition.json

result:
expected/found/hardened K8 tiles = 190 / 190 / 190
per role = 38 tiles each
status = macro_inputs_staged_needs_lef_export
```

Meaning: the hardened K8 tile outputs are now linked back into the five-role
engine hierarchy. Parent role routing still needs per-tile macro LEF abstracts.

Current macro-composition lesson:

```text
LEF export works:
  OpenROAD write_abstract_lef can export LEFs from hardened K8 tile ODBs.

Old 3000x2200 K8 tile macros are too large for role-parent routing:
  policy role reached macro placement, but the parent wrapper became huge.

Compact 1200x900 K8 tile hardening works:
  policy tile smoke reached GDS with DRC/timing clean.
  policy all-tile compact run reached GDS for 38/38 generated policy K8 tiles.
  6/38 compact tile synthesis reports contain max slew/fanout warning text.
  tile OpenLane runs now skip already completed GDS outputs on resume.

Fresh LEF export matters:
  stale old 3000x2200 LEFs caused the policy role wrapper to fail placement.
  main_flow.py now overwrites exported LEFs from the selected compact ODBs.

Policy role macro status:
  38 compact policy K8 hard macros reached synthesis, floorplan, manual macro
  placement, global placement, and CTS inside the policy role wrapper.
  Global routing stalled in extra congestion iterations and was stopped.
  Policy role macro GDS is not complete yet.

Simplified parent LEF attempt:
  sample tile LEF dropped from 63029 lines to 1950 lines.
  role routing blockages dropped from 348719 to 252222.
  global routing still stalled, so the remaining issue is parent-level routing
  pressure/top-level tile pin traffic, not stale LEFs alone.

Scalar/no-wup K8 tile attempt:
  tile interface was reduced to current-edge scalar operands:
    lower_x_q_i
    upper_eps_q_i
  dead learn_delta_q_i / wup_y_o tile traffic was removed from tile-module RTL.
  Verilator equivalence still passes:
    original five-role engine == scalar/no-wup tile-module five-role engine.
  updated policy K8 tile hardening reached GDS for 38/38 tiles.
  policy role macro still stalled in global placement:
    NumPlaceInstances ~= 113k
    NumNets ~= 115k
    NumPins ~= 388k
    Nesterov overflow stayed near 0.89 after many iterations.
  Conclusion: 38 tiny K8 macros inside one role still create too much parent
  glue/placement pressure. More K8 pin trimming is not the main fix.

Next physical step:
  move to larger physical chunks, probably layer-level or wider grouped macros,
  so the parent wrapper has fewer hard macros and much less glue routing.
  Then rerun policy role macro GDS before scaling to all roles.
```

Current connected local-engine route evidence:

```text
Strongest current hardware milestone:
  artifact:
    runs/walker2d_fixed_g_h64_online_ops/walker2d_fixed_g_h64_online_ops.npz
  behavior:
    Walker2d fixed-G + fixed-policy source behavior passes perturbation test
    with online plastic encoder/decoder/transition.
  flow:
    Python artifact
    -> h64 local/statebank RTL
    -> role/full-engine Verilator equivalence PASS
    -> 5/5 role GDS/LEF hardened
    -> role-macro parent GDS PASS
  compact physical archive:
    runs/walker2d_fixed_g_h64_gds_milestone/
  parent result:
    TritonRoute DRC: 0
    setup/hold: 0
    max slew/fanout/cap: 0
    remaining: antenna 51 pin / 41 net

Current h64 role-macro parent milestone:
  artifact:
    runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  flow:
    Python artifact
    -> h64 local/statebank RTL
    -> role/full-engine Verilator equivalence PASS
    -> 5/5 role GDS/LEF hardened
    -> role-macro parent GDS PASS
  parent result:
    TritonRoute DRC: 0
    setup/hold: 0
    remaining: antenna 52 pin / 44 net, max fanout warning
  key lesson:
    keep OpenROAD-exported role LEF obstructions and prune unused pins.
    The simplified role LEF obstruction model broke parent detailed routing.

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

Current Walker2d software rule:

```text
For fixed-G robustness, raw G-gradient policy updates are not the locked path.
Use gated local_perturb_g policy adaptation when testing policy plasticity:
fixed G scores nearby actions, policy nudges toward the best local action, and
updates only after completed-episode collapse.
Use policy_adapt_prev_return_patience and policy_adapt_max_episodes to keep
policy plasticity bounded.

For Reacher sensor-noise tests:
  keep policy fixed
  use sensor_filter_alpha = 0.7
  keep encoder/decoder/transition online
  reason: that failure is corrupted state input, not actuator recovery.
```

Safe cleanup rule: remove surrounding files only if the command below still
passes:

```bash
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential
```

Current HalfCheetah hardware anchor:

```text
HalfCheetah h128 fixed-G five-role inference engine
-> h128 local/statebank RTL equivalence PASS
-> 5/5 role GDS/LEF hardened
-> role-macro parent GDS PASS
-> routing/timing clean
-> remaining antenna: 10 pin / 5 net

artifact:
  runs/halfcheetah_fixed_g_h128_online_ops/halfcheetah_fixed_g_h128_online_ops.npz

parent GDS:
  runs/halfcheetah_v5_engine_local_q4_10_flow/role_macro_composition/engine_parent/runs/halfcheetah_fixed_g_h128_roles_flatten_mem64_role_macro_parent/results/signoff/halfcheetah_v5_engine_local_q4_10_statebank.klayout.gds

preserve:
  fixed G + fixed policy
  plastic encoder/decoder/transition metadata
  batch_size = 1, memory_size = 1 in the exported robustness artifact
  local-neighbor topology
  role-macro physical hierarchy
```

Current CartPole/Reacher hardware anchors:

```text
CartPole h8:
  artifact -> statebank RTL equivalence PASS
  5/5 role macros hardened
  role-macro parent GDS PASS
  routing/timing clean
  remaining antenna: 22 pin / 15 net

Reacher h64:
  artifact -> statebank RTL equivalence PASS
  5/5 role macros hardened
  role-macro parent GDS PASS
  routing/timing clean
  remaining antenna: 14 pin / 12 net

final GDS:
  runs/cartpole_h8_role_macro_lock/role_macro_composition/engine_parent/runs/cartpole_h8_role_macro_dens20_role_macro_parent/results/signoff/cartpole_engine_local_q4_10_statebank.klayout.gds
  runs/reacher_h64_role_macro_lock/role_macro_composition/engine_parent/runs/reacher_h64_role_macro_role_macro_parent/results/signoff/reacher_v5_engine_local_q4_10_statebank.klayout.gds
```

Current Humanoid software anchor:

```text
Humanoid h256:
  solved source policy best eval: 5867.08
  fixed G fitted from source rollouts
  batch1/memory1 fixed-G/fixed-policy robustness PASS on seeds 42, 7, 13
  perturbation: actuator scale 0.8 after episode 20
  online encoder/decoder/transition losses improve during the run

artifact:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz

do not overclaim:
  policy extracted directly from G failed
  policy-adaptive Humanoid recovery is not locked
  Humanoid hardware/GDS is not locked yet

Humanoid h256 hardware attempt:
  statebank RTL equivalence PASS
  encoder OpenLane reached CTS/global routing
  no h256 role GDS/LEF lock yet
  bottleneck: first h256 encoder role is too large/slow in current physical form

Humanoid h256 physical scaling lesson:
  16-neuron statebank slice GDS PASS
  route violations: 0
  setup/hold: clean
  remaining: antenna 104 pin / 81 net, max slew warning
  use this direction next:
    statebank slices -> layer/role wrappers -> five-role parent

Reusable Humanoid h256 statebank macro:
  pc_state_bank_slice16_q4_10 GDS PASS
  route violations: 0
  setup/hold: clean
  remaining: antenna 90 pin / 74 net, max fanout warning
  key lesson:
    do not harden 341 unique slices
    harden one reusable slice and stamp it in wrappers

Humanoid h256 sliced-statebank RTL:
  original role RTL == sliced-statebank role RTL
  original five-role engine == sliced-statebank five-role engine
  Verilator: PASS
  preserve this before physical composition:
    one reusable statebank slice macro
    stamped into layer/role wrappers
    composed into five-role engine parent

Humanoid h256 hybrid physical path:
  pair-only policy parent timed out in synthesis
  statebank-slice-only role still left pair-compute logic in parent
  hybrid policy role with pair macros + reusable statebank slice macro:
    OpenLane flow PASS
    timing clean
    route violations now clean after parent-friendly hybrid role config
  preserve:
    hybrid_macros hierarchy in 02_scripts/main_flow.py

Current Humanoid h256 hardware status:

```text
5/5 hybrid role macros hardened:
  encoder
  transition
  decoder
  policy
  value

all five role macros:
  OpenLane flow PASS
  TritonRoute violations: 0
  WNS/TNS: 0.0 / 0.0
  antenna warnings remain

five-role parent:
  LEF export PASS
  parent prep PASS
  synthesis/floorplan/macro placement/CTS/global route reached
  final detailed-route GDS not locked yet

preserve these fixes:
  prefer hardened *_statebank_slice16_phys role artifacts
  instantiate actual hardened role macro module names in parent
  simplify exported role LEF OBS before parent routing
  use lightweight parent placement

do not overclaim:
  Humanoid h256 role macros are locked.
  Humanoid h256 final parent GDS is still pending.
```

Humanoid h256 parent routing lesson:

```text
preserve:
  serial policy readout in the parent
    action_read_index_i -> action_value_q_o

known result:
  policy role reroutes cleanly with serial readout
  five-role parent still does not route cleanly

tried:
  antenna repair off
  3mm parent channels
  GRT adjustment 0
  20 global-route overflow iterations
  12mm parent channels

lesson:
  the remaining blocker is not solved by waiting or simple spacing.
  next work should improve role macro pin/LEF abstracts or narrow the parent
  protocol further before another long parent route.
```

Humanoid h256 failed parent attempts to avoid repeating:

```text
date: 2026-09-02

keep:
  serialized role-access parent
  policy LEF pin pruning
  bottom-row FS macro orientation
  wider role LEF routing ring

failed / not enough:
  value-only parent narrowing
  one-row macro placement
  4mm/6mm channel widening
  breakout/direct per-role top-level pins
  west-side role input pins on policy macro
  waiting longer on high-violation detailed route
  pin-inset parent LEF abstracts

best observed parent global route:
  serialized role access + wider role LEF ring
  total overflow: 85288
  detailed route still failed to converge

west-side role input pin result:
  policy role global route overflow: 0
  detailed route reached 7604 violations by 80% of first pass
  stopped; do not repeat as-is

next useful work:
  improve role macro pin access/abstracts more selectively.
```

Humanoid h256 current parent best:

```text
role-local parent interface
  separate narrow pin group per role
  no shared role_sel_i bus

parent physical config
  role LEFs expose only needed pins
  met4/met5 open over role macros
  parent CTS disabled
  boundary pin abstracts widened
  boundary pin abstracts inset by 1um was tried and did not fix droute
  parent routing restricted to top metals

best achieved:
  parent synthesis/floorplan/macro placement PASS
  parent detailed placement PASS
  parent global route PASS
  global-route overflow: 0
  routed nets: 380
  pin-inset retry: also global-route overflow 0, routed nets 380

not solved yet:
  pinned OpenLane detailed route crashes inside TritonRoute:
    Wrong number of arguments :utl::warn tool id msg argument 2
  pinned OpenLane full-flow final Humanoid parent GDS is not locked.
```

Humanoid h256 direct ORFS route lock:

```text
date: 2026-09-02

what worked:
  use pinned OpenLane through clean global route
  then run detailed_route directly with openroad/orfs:latest

new OpenROAD:
  26Q3-1860-g0b54bb3203

result:
  detailed route: PASS
  direct-route DRC: 0 lines
  final detailed-route violations: 0
  parent GDS exists:
    runs/humanoid_h256_rolelocal_droute_novrb_role_parent/role_macro_composition/engine_parent/runs/humanoid_h256_rolelocal_droute_novrb_role_macro_parent/results/signoff/humanoid_v5_engine_local_q4_10.direct_orfs.klayout.gds

preserve:
  Humanoid h256 role-local parent interface
  five hardened role macros
  ORFS direct detailed-route workaround

automation:
  main_flow.py now supports --orfs-direct-droute-parent to run this workaround
  after parent global routing and stream out the final GDS.
```
