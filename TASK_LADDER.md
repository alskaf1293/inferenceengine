# Task Ladder

## Main Software Direction

```text
01_python_rtl/adaptive_aif_sim.py
```

Primary story:

```text
fixed/pretrained G preference circuit
+ online encoder/decoder/transition adaptation
+ policy robustness or guarded policy adaptation
```

This is the software side to keep pushing toward the hardware inference-engine
story.

## Baseline Anchor

Preserve this as the known-good behavioral baseline before tightening hardware
constraints:

```text
source: CartPole active-inference baseline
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

This is the old working result. It is not the main fixed-G/adaptive hardware
story.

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
    source G was trained from the passing continuous actor/G run.
      final mean return = 5663.18 / threshold 1000.
    frozen G + plastic actor:
      batch 16, replay 100000
      final mean return = 3307.22 / threshold 1000
      actor_top_frac = 0.7500
      result: locomotion is preserved with G fixed and actor plastic.
    frozen G + plastic actor, hardware-strict stress:
      batch 1, memory 1
      final mean return = -593.97 / threshold 1000
      result: fail.
    frozen G + plastic actor, batch-only stress:
      batch 1, replay 100000
      final mean return = -593.87 / threshold 1000
      result: fail.
    frozen G + plastic actor, hardware-local tuning attempts:
      runs/halfcheetah_fixed_g_batch1_mem1_lr1e4_u8_500.csv
        batch 1, memory 1, actor lr 0.0001, updates/step 8
        stopped at episode 100, eval = -330.80
        result: fail/flat.
      runs/halfcheetah_fixed_g_batch1_mem1_lr1e3_u2_300.csv
        batch 1, memory 1, actor lr 0.001, updates/step 2
        stopped at episode 100, eval = -599.56
        result: fail/flat.
    frozen G + local perturbation policy attempts:
      mode:
        current state -> actor action -> nearby action candidates -> fixed G
        scores candidates -> actor nudges toward best local candidate.
      runs/halfcheetah_fixed_g_perturb_batch1_mem1_300.csv
        batch 1, memory 1, candidates 64, sigma 0.25, updates/step 4
        episode 1 eval = 1176.86
        episode 50 eval = 830.13
        stopped at episode 100, eval = -222.21
        result: promising early signal, unstable.
      runs/halfcheetah_fixed_g_perturb_batch1_mem1_sig010_300.csv
        batch 1, memory 1, candidates 128, sigma 0.10, updates/step 4
        stopped at episode 100, eval = -404.32
        result: fail/too weak.
  fixed-G boundary:
    Hardcoding G removes the reward-to-G learning bottleneck.
    For HalfCheetah, fixed G + plastic policy works at batch 16.
    Batch 1 policy adaptation still fails, even when replay is large or
    when local update ticks / actor learning rate are adjusted.
    A local perturbation rule can find useful behavior briefly, but is not
    stable yet.

Walker2d-v5:
  PPO-shaped AIF passes.
  fixed-G attempt:
    source G:
      runs/walker2d_fixed_g_source.pt
      trained from the continuous actor/G path with normalize_obs.
      result: fail, final mean return = -17.57 / threshold 300
      best eval during run = 172.75, below threshold.
    frozen G + plastic actor:
      runs/walker2d_fixed_g_plastic_actor_batch16_150.json
      batch 16, replay 100000
      result: fail, final mean return = -6.56 / threshold 300
    boundary:
      Walker2d does not yet have a high-quality continuous state-action G
      checkpoint. The PPO-shaped path solves Walker2d, but the current fixed-G
      circuit path needs a solved/exported state-action G before hardware
      preservation is meaningful.
  PPO-derived G attempt:
    PPO checkpoint:
      runs/walker2d_ppo_best.pt
      saved from PPO-shaped AIF run.
      source run final mean return = 572.90 / threshold 300
    fitted state-action G:
      runs/walker2d_ppo_fit_g.pt
      trained from PPO policy rollouts.
      source rollout mean return = 579.33
      final G fit loss = 0.00000747
    frozen PPO-derived G + plastic actor:
      runs/walker2d_ppo_fit_g_plastic_actor_batch16_200.json
      batch 16, replay 100000
      result: fail, final eval mean = 77.17 / threshold 300
      note: training episodes sometimes exceeded 300, but deterministic eval
      did not preserve the behavior.
    frozen PPO-derived G + perturbation policy:
      runs/walker2d_ppo_fit_g_perturb_batch16_150.json
      batch 16, replay 100000
      result: fail, final eval mean = 224.31 / threshold 300
      best single eval episode = 386.91
    policy extracted from fixed G:
      runs/walker2d_extracted_policy_from_g.pt
      source G = runs/walker2d_ppo_fit_g.pt
      method:
        sample states -> score candidate actions with fixed G
        train actor toward best-G actions
      result: pass, eval mean = 345.81 / threshold 300
      best eval episode = 420.85
    boundary:
      Walker2d now has a much better fitted G from the solved PPO path.
      Direct policy extraction from fixed G passes. The next local-hardware
      bridge is to use this as the initial policy, keep G fixed, and test
      whether plastic local updates preserve or improve behavior.
    fixed-G online robustness test:
      runs/walker2d_fixed_g_robustness_action080_adaptonly.json
      setup:
        fixed G = runs/walker2d_ppo_fit_g.pt
        initial policy = runs/walker2d_extracted_policy_from_g.pt
        batch 1, memory 1
        transition model, encoder, and decoder update online every step
        policy updates start only after perturbation
        perturbation = actuator command scaled to 0.8 after episode 30
      result: fail for policy robustness.
      pre-perturb mean return = 342.83 / threshold 300
      post-perturb first-window mean return = 136.02
      post-perturb final-window mean return = 112.64
      transition loss improved from 0.0159 to 0.00136
      reconstruction loss improved from 0.0444 to 0.00330
      meaning:
        The online sensor/world-model side learns under perturbation.
        The fixed-G policy adaptation side does not yet recover walking.
    transition-through-G policy update:
      code path:
        --fixed-g-robustness --robustness-policy-update transition_g
      update:
        policy action
        -> learned transition predicts next latent state
        -> decoder maps predicted latent back to state space
        -> fixed G scores predicted state/action
        -> policy update follows that score
      results:
        runs/walker2d_fixed_g_robustness_transition_g_action080.json
          seed42: pass, post-perturb final mean = 305.33 / threshold 300
        runs/walker2d_fixed_g_robustness_transition_g_action080_seed7.json
          seed7: near miss, post-perturb final mean = 296.80 / threshold 300
        runs/walker2d_fixed_g_robustness_transition_g_action080_seed13.json
          seed13: fail, post-perturb final mean = 168.05 / threshold 300
        runs/walker2d_fixed_g_robustness_transition_g_action080_seed13_160.json
          seed13 extended: fail, post-perturb final mean = 155.19 / threshold 300
        runs/walker2d_fixed_g_robustness_transition_g_action090_seed42.json
        runs/walker2d_fixed_g_robustness_transition_g_action090_seed7.json
        runs/walker2d_fixed_g_robustness_transition_g_action090_seed13.json
          action scale 0.9: all fail.
        seed-stable stabilized version:
          config:
            --robustness-policy-update transition_g
            --robustness-transition-model state_delta
            --policy-warmup-episodes 5
            --policy-trust-coef 0.1
            --lr-policy 0.00001
            action scale after perturb = 0.8
          runs/walker2d_fixed_g_robustness_state_delta_trust010_lr1e5_seed42.json
            seed42: pass, post-perturb final mean = 345.29 / threshold 300
          runs/walker2d_fixed_g_robustness_state_delta_trust010_lr1e5_seed7.json
            seed7: pass, post-perturb final mean = 342.75 / threshold 300
          runs/walker2d_fixed_g_robustness_state_delta_trust010_lr1e5_seed13.json
            seed13: pass, post-perturb final mean = 346.74 / threshold 300
      boundary:
        This closes the missing code loop through transition -> G and gives
        seed-stable Walker2d recovery for the tested actuator perturbation.
        Do not generalize to harder perturbations or Humanoid without rerunning
        the same multi-seed gate.

Humanoid-v5:
  PPO-shaped AIF passes.
  fixed-G robustness attempt:
    source PPO-shaped checkpoint:
      runs/humanoid_ppo_500k_best.pt
      eval mean return = 2124.39
    fitted G:
      runs/humanoid_ppo_500k_fit_g.pt
      mean rollout return used for fit = 1695.57
    G-only extracted policy:
      runs/humanoid_ppo_500k_extracted_policy_from_g.pt
      result: fail, eval mean return = 230.50 / threshold 1000
    deterministic policy converted from PPO actor:
      runs/humanoid_ppo_500k_policy_from_ppo.pt
    0.8 actuator scale:
      runs/humanoid_fixed_g_robustness_state_delta_trust010_lr1e5_seed42.json
      result: fail, post-perturb final mean = 252.15 / threshold 1000
    0.9 actuator scale, Walker-style adaptation:
      runs/humanoid_fixed_g_robustness_state_delta_trust010_lr1e5_action090_seed42.json
      result: fail, post-perturb final mean = 245.01 / threshold 1000
    0.9 actuator scale, safer adaptation:
      config:
        --robustness-policy-update transition_g
        --robustness-transition-model state_delta
        --policy-warmup-episodes 5
        --policy-trust-coef 1.0
        --lr-policy 0.000001
      runs/humanoid_fixed_g_robustness_state_delta_trust100_lr1e6_action090_seed42.json
        seed42: pass, post-perturb final mean = 1017.42 / threshold 1000
      runs/humanoid_fixed_g_robustness_state_delta_trust100_lr1e6_action090_seed7.json
        seed7: fail, post-perturb final mean = 830.52 / threshold 1000
      runs/humanoid_fixed_g_robustness_state_delta_trust100_lr1e6_action090_seed13.json
        seed13: pass, post-perturb final mean = 1151.96 / threshold 1000
    no-policy-adaptation ablation:
      runs/humanoid_fixed_g_robustness_state_delta_nopolicy_action090_seed42.json
        seed42: pass, post-perturb final mean = 1224.26 / threshold 1000
      runs/humanoid_fixed_g_robustness_state_delta_nopolicy_action090_seed7.json
        seed7: pass, post-perturb final mean = 1638.27 / threshold 1000
      runs/humanoid_fixed_g_robustness_state_delta_nopolicy_action090_seed13.json
        seed13: pass, post-perturb final mean = 1633.57 / threshold 1000
    guarded policy-adaptation ablation:
      config:
        same safer adaptation, but policy only updates while current episode
        return is below 1000.
      runs/humanoid_fixed_g_robustness_guarded_floor1000_action090_seed42.json
        seed42: fail, post-perturb final mean = 965.54 / threshold 1000
      runs/humanoid_fixed_g_robustness_guarded_floor1000_action090_seed7.json
        seed7: fail, post-perturb final mean = 928.14 / threshold 1000
      runs/humanoid_fixed_g_robustness_guarded_floor1000_action090_seed13.json
        seed13: pass, post-perturb final mean = 1031.83 / threshold 1000
    boundary:
      Humanoid has a robust learned policy for mild actuator weakening.
      Humanoid is seed-stable for 0.9 actuator scaling when policy is preserved
      and world/sensor models keep adapting online.
      Current fixed-G policy adaptation is not seed-stable and can hurt.
      Do not claim Humanoid policy-adaptive recovery yet.

Current locomotion boundary:

```text
Up through Walker2d:
  fixed prelearned G + learned policy + online world/sensor learning
  + policy recovery through transition -> G
  + batch 1 / memory 1
  passes multi-seed perturbation recovery for the tested perturbation.

Humanoid:
  fixed prelearned G + learned policy + online world/sensor learning
  + policy preserved/frozen
  passes multi-seed mild perturbation robustness.

Humanoid policy-adaptive recovery:
  not seed-stable yet.
```

Plasticity rule going forward:

```text
Freeze or slow:
  G / value / preference

Keep plastic:
  encoder
  decoder
  transition

Preserve by default:
  policy

Only adapt policy with slow/gated plasticity when performance collapses or
prediction error says the current controller is no longer valid.
```

Fixed-G robustness duplication status:

```text
HalfCheetah-v5:
  runs/halfcheetah_ppo_300k_best.pt
    source policy eval mean = 1724.96 / threshold 1000
  runs/halfcheetah_ppo_300k_fit_g.pt
  runs/halfcheetah_ppo_300k_policy_from_ppo.pt
  0.8 actuator scale, policy preserved:
    seed42/7/13 fail just below gate:
      960.99 / 979.54 / 971.63
  0.9 actuator scale, policy preserved:
    seed42/7/13 pass:
      1453.90 / 1451.33 / 1440.27

Reacher-v5:
  runs/reacher_ppo_100k_best.pt
    source policy eval mean = -9.34 / threshold -10
  runs/reacher_ppo_100k_fit_g.pt
  runs/reacher_ppo_100k_policy_from_ppo.pt
  0.8 actuator scale, policy preserved:
    seed42/7 pass, seed13 fail:
      -8.64 / -9.00 / -11.20
  0.9 actuator scale, policy preserved:
    seed42/7 pass, seed13 fail:
      -9.00 / -9.20 / -11.51
  boundary:
    Needs a stronger seed-stable source policy before claiming duplicated
    fixed-G robustness.

Pendulum-v1:
  runs/pendulum_ppo_100k_best.pt
    source policy eval mean = -965.12 / threshold -250
  boundary:
    Source policy failed, so fixed-G robustness was not run.

MountainCarContinuous-v0 / LunarLanderContinuous-v3:
  no clean solved fixed-G-ready checkpoint yet.
```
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
