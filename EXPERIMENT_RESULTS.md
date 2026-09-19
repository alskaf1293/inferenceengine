# Experiment Results Ledger

This file is the memory for what worked, what failed, and what to preserve.
Raw OpenLane directories, temporary Verilator outputs, videos, and failed
sweeps are not source of truth.

## Current Flow

```text
software behavior/checkpoint
-> five-role .npz artifact
-> 02_scripts/main_flow.py
-> local-neighbor manifest
-> generated Q4.10 RTL
-> generated Verilator testbench
-> role-macro / parent OpenLane
-> GDS
```

## Architecture Correction

```text
Current state-bank RTL:
  kept as reference / fallback physical path.

New local-core RTL:
  intended direction for the final architecture.
  per-neuron state lives in generated neuron-core modules.
  per-edge weights and per-neuron biases live in generated local RTL for plastic roles.
  no shared whole-role scanner for the claimed final architecture.
```

Current local-core milestone:

```text
CartPole artifact
-> manifest
-> reference role RTL
-> local-core role RTL
-> direct local-core inference + learning PASS for encoder/transition/decoder/policy/value
-> role equivalence PASS for encoder/transition/decoder/policy/value
-> five-role local-core engine equivalence PASS
```

This includes local bias and weight update checks against the Python-generated
Q4.10 reference trace.

## Good Artifacts

```text
CartPole:
  runs/cartpole_online_ops/cartpole_online_ops.npz

Pendulum h64:
  runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz

Reacher h64:
  runs/reacher_fixed_g_h64_online_ops/reacher_fixed_g_h64_online_ops.npz

HalfCheetah h128:
  runs/halfcheetah_fixed_g_h128_online_ops/halfcheetah_fixed_g_h128_online_ops.npz

Walker2d h64:
  runs/walker2d_fixed_g_h64_online_ops/walker2d_fixed_g_h64_online_ops.npz

Humanoid h256:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz
```

## Good Source Checkpoints

```text
Pendulum:
  runs/pendulum_fixed_g_h64/pendulum_fixed_g.pt
  runs/pendulum_fixed_g_h64/pendulum_source_policy.pt

Reacher:
  runs/reacher_fixed_g_h64/reacher_fixed_g.pt
  runs/reacher_fixed_g_h64/reacher_source_policy.pt

HalfCheetah:
  runs/halfcheetah_fixed_g_source.pt
  runs/halfcheetah_fixed_g_policy_from_g.pt

Walker2d:
  runs/walker2d_behavior_source/walker2d_fixed_g.pt
  runs/walker2d_behavior_source/walker2d_source_policy.pt

Humanoid:
  runs/humanoid_fixed_g_h256_g.pt
  runs/humanoid_fixed_g_h256_policy_from_g.pt
```

## Software Status

```text
CartPole:
  small artifact anchor.

Pendulum:
  fixed-G h64 robustness passes with policy frozen.

Reacher:
  fixed-G h64 artifact exists.
  source policy is weaker/less seed-stable than Walker2d.

HalfCheetah:
  fixed-G h128 artifact exists.
  policy-preserved 0.9 actuator perturbation passes.
  strict PC/AIF clean gait maintenance now passes without a conventional RL
  controller:
    clean tail velocity: 8.261 m/s
    rendered episode velocity: 7.678 m/s
    rendered episode both-leg balance: 0.979
    rendered episode non-foot floor contact: 0.154
    target: 0.5 m/s
    artifact: runs/pc_aif_gait/halfcheetah_long_clean_contact_candidate_ep134.json
    video: runs/demo_videos/halfcheetah_long_clean_contact_candidate_ep134.mp4
    boundary: best contact-aware clean candidate so far; closer to gait than
      prior crawls, but still visually bounded.
  strict same-engine 0.5 actuator-scale recovery now passes numerically:
    clean tail velocity: 4.548 m/s
    immediate damaged velocity: -0.120 m/s
    recovered tail velocity: 0.605 m/s
    target: 0.5 m/s
    artifact: runs/pc_aif_gait/halfcheetah_strict_main_scale05_recovery_ep119.json
    video: runs/demo_videos/halfcheetah_strict_main_scale05_recovered_ep119.mp4
  visual boundary: clean gait is strong; damaged recovery is slow/awkward.

Walker2d:
  strongest adaptive result.
  fixed G + learned policy + online encoder/decoder/transition.
  transition-through-G policy update passes 3 seeds at 0.8 actuator scale:
    seed42: 345.29
    seed7:  342.75
    seed13: 346.74
  threshold: 300

Humanoid:
  fixed G + policy preserved passes 3 seeds at 0.9 actuator scale:
    seed42: 1224.26
    seed7:  1638.27
    seed13: 1633.57
  threshold: 1000
  policy-adaptive recovery is not seed-stable.
```

## Behavioral Claims And Boundaries

Current evidence supports three separate claims:

```text
1. Behavioral robustness under perturbation on several tasks.
2. Online world-model / distribution re-centering with batch size 1, memory size 1.
3. Hardware-local update latency below the physical control timestep for tested task scales.
```

Do not blur these with strict damage recovery. A strict recovery result must have
this shape:

```text
clean above threshold
-> same deployed system damaged below threshold or meaningfully degraded
-> same in-engine online update recovers sustained behavior
```

Forbidden mechanisms are not evidence:

```text
online action remapping
actuator-gain wrappers
output-side command scaling
reset-stitch videos
offline damaged-recovery teachers
external recovery controllers or mode switches
```

The clean current Walker2d status is:

```text
transient push recovery: demonstrated in one continuous rollout
persistent asymmetric torque-loss recovery: not solved in one continuous rollout
```

Clean PC/AIF gait acquisition status:

```text
HalfCheetah-v5 now has a modest clean gait acquired with the PC/AIF loop as the
controller from tick 0. This is not a conventional RL controller result and not
a damage-recovery claim. It is the first locomotion acquisition foothold.
```

## Task Result Summary

| Task | Current result | Claim strength |
| --- | --- | --- |
| CartPole | Closed-loop engine reaches `200/200` return | Strong sanity check |
| Pendulum | Valid VN deployed-policy damage baseline at `0.5` actuator scale | VN baseline; local remap recovery invalid |
| Reacher | Robust under noisy sensing: about `-8.32 -> -8.24`, threshold `-10.0` | Good perception/world-model robustness |
| Walker2d | Transient push recovery passes; persistent torque-loss recovery fails under strict guardrails | Main unsolved recovery target |
| HalfCheetah | Contact-aware clean PC/AIF candidate passes: clean tail `8.261 m/s`, rendered episode `7.678 m/s`, both-leg balance `0.979`, non-foot floor contact `0.154`; strict same-engine `0.5` actuator-scale recovery passes separately: clean `4.548`, immediate damaged `-0.120`, recovered `0.605 m/s`. | Best clean gait candidate so far; bounded damaged recovery |
| Humanoid | Recovered-local robustness under `0.8` actuator scale, mean `3989.19`, worst `1184.15` | Robustness, needs more validation |

## PC/AIF Locomotion Acquisition

Current valid pass:

| Task | Controller | Target | Final-window result | Best episode | Status |
| --- | --- | ---: | ---: | ---: | --- |
| HalfCheetah-v5 | strict PC/AIF from tick 0; online G; continuous metaplasticity; no conventional RL deployed controller; no random warmup; no rollout action selection; no limb/foot shaping; no explicit episode-level consolidation; contact-aware validation | `0.5 m/s` | `8.261 m/s` | `9.194 m/s` | best clean gait candidate so far; rendered episode 134 |
| HalfCheetah-v5 | same strict PC/AIF engine; perturb after clean acquisition; persistent `0.5` actuator scale | `0.5 m/s` | recovered `0.605 m/s`; immediate damaged `-0.120 m/s` | clean best `4.715 m/s` | same-engine recovery pass, slow/awkward |
| HalfCheetah-v5 | strict Markov PC/AIF from tick 0; online G; no crutches | `0.5 m/s` | `0.719 m/s` | `2.861 m/s` | locomotion pass; not clean bipedal gait |
| HalfCheetah-v5 | PC/AIF from tick 0; no SAC/TD3/PPO deployed controller | `0.5 m/s` | `1.799 m/s` | `7.291 m/s` | pass |

Current strict locomotion artifact:

```text
runs/pc_aif_gait/halfcheetah_long_clean_contact_candidate_ep134.json
runs/pc_aif_gait/halfcheetah_long_clean_contact_candidate_ep134.csv
runs/demo_videos/halfcheetah_long_clean_contact_candidate_ep134.mp4
runs/pc_aif_gait/halfcheetah_strict_main_scale05_recovery_ep119.json
runs/pc_aif_gait/halfcheetah_strict_main_scale05_recovery_ep119.csv
runs/demo_videos/halfcheetah_strict_main_scale05_recovered_ep119.mp4
runs/pc_aif_gait/halfcheetah_pc_aif_strict_markov_clean_gait_stable.json
runs/pc_aif_gait/halfcheetah_pc_aif_strict_markov_clean_gait_stable.csv
runs/pc_aif_gait/halfcheetah_pc_aif_strict_markov_clean_gait_render.json
runs/pc_aif_gait/halfcheetah_pc_aif_strict_markov_clean_gait_render.csv
runs/demo_videos/halfcheetah_pc_aif_strict_markov_clean_gait.mp4
```

Visual boundary:

```text
Earlier short clean runs produced forward crawl/wobble and were rejected as gait
evidence. The longer clean contact-aware run produced a visibly better candidate:
the body is more elevated, both limb groups contribute, and the rendered episode
shows repeated support phases instead of pure dragging. It is the best clean
gait candidate so far, but still visually bounded: not yet a polished RL-style
HalfCheetah gait.
```

Longer-online-run interpretation:

```text
More online ticks improved the observed behavior from crawl/wobble toward a more
gait-like contact pattern. The plausible extrapolation is:

  more online ticks
  -> more chances to discover useful contact cycles
  -> G/world/policy refine around those cycles
  -> better sustained gait candidates may emerge

This is a projection, not a monotonic guarantee. Longer runs can still plateau,
drift, or find new contact exploits. Therefore future claims must keep using
contact-aware validation and visual inspection, not velocity alone.

Hardware relevance: if ASIC/local-graph execution makes online PC/AIF ticks
cheap, then longer real-time adaptation is exactly the regime where this
architecture should improve relative to a von-Neumann RL loop.
```

Strict gait-recovery attempt after the contact-aware clean gait:

```text
Clean baseline before damage:
  run family: halfcheetah_gait_recovery_scale{05,06,07}_sigma06
  clean tail velocity: 6.297 m/s
  clean contact-aware score: 2.345
  clean non-foot floor contact: 0.195
  clean contact alternation score: 0.043

Persistent 0.5 actuator scale:
  immediate damaged score: 0.024
  final damaged tail score: 0.010
  result: damage breaks gait; no recovery.

Persistent 0.6 actuator scale:
  immediate damaged score: 0.900
  best damaged score: 1.505
  final damaged tail score: 1.067
  result: partial locomotion returns, but contact-aware gait is not recovered.

Persistent 0.7 actuator scale:
  immediate damaged score: 1.290
  best damaged score: 2.625
  final damaged tail score: 0.016
  result: early damaged robustness/gait-like episodes occur, but recovery is
  not stable; the tail collapses.
```

Interpretation:

```text
The current strict PC/AIF loop has a clean contact-aware gait candidate, and
persistent actuator damage produces the right failure signal. However, strict
stable gait recovery under persistent actuator scaling is not solved yet.

The useful boundary is:
  0.5 scale: too severe, breaks and stays broken.
  0.7 scale: not a clean failure/recovery story; early robustness, later drift.
  0.6 scale: closest middle case, but still only partial locomotion recovery.

Next valid perturbations should probably target world/body dynamics that are
recoverable through online world-model updating, e.g. friction/mass/slope, or
use a transient push for real-time recovery. Persistent actuator damage remains
a harder recovery target.
```

Strict follow-up probes failed to produce a clean alternating bipedal gait:

```text
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_probe.json
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_alive_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_trained_recurrent_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_absorb_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_envg_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_envg_alive_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_baseline_probe.csv
runs/pc_aif_gait/bipedalwalker_pc_aif_strict_biped_probe.csv
runs/pc_aif_gait/bipedalwalker_pc_aif_strict_baseline_probe.csv
```

Additional diagnostic after adding gated inferred-action imitation, actor
eligibility traces, slow actor consolidation, and sequence-level actor traces:

```text
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_actor_trace_strong_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_diagnostic_best_fragment_render.json
runs/demo_videos/walker2d_pc_aif_diagnostic_best_fragment.mp4
```

The best rendered fragment reached `0.879 m/s`, but visual inspection rejects it
as a clean gait: the body is tilted/collapsing and later dragging, not upright
alternating bipedal walking. This is useful evidence that velocity alone is not
a valid success criterion for the gait claim.

Motor-persistence diagnostic:

```text
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_motor_persistence_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_motor_persistence_fragment_render.json
runs/demo_videos/walker2d_pc_aif_motor_persistence_fragment.mp4
```

Adding continuous motor-activity persistence produced a stronger fragment
(`1.445 m/s`, episode 4), but visual inspection still rejects it as clean
bipedal gait: the body is low/crouched and later collapses/leans rather than
showing stable upright alternating walking.

Absolute preference gate diagnostic:

```text
runs/pc_aif_gait/walker2d_pc_aif_strict_biped_abs_pref_gate_probe.csv
```

This prevents the policy/consolidation path from absorbing merely "less bad"
collapsed states. It reduced obvious bad-fragment consolidation, but did not yet
produce a strong upright gait fragment.

Posture-gated strict retention diagnostics:

```text
runs/pc_aif_gait/walker2d_pc_aif_strict_negative_plasticity_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_envreward_negative_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_episode_consolidation_repro_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_dormant_strong_consolidation_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_consolidated_action_prior_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_strong_episode_actor_eligibility_420_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_strong_episode_actor_eligibility_800_probe.csv
```

These runs add explicit gait-success metrics to the CSV/JSON output:
mean/min torso height and mean/max absolute torso angle. Under those gates,
velocity-only floor-sliding artifacts are rejected automatically.

Best valid single-episode upright discovery so far:

```text
run: runs/pc_aif_gait/walker2d_pc_aif_strict_negative_plasticity_probe.csv
episode: 9
mean_forward_velocity: 0.627 m/s
mean_torso_height: 1.174
min_torso_height: 0.789
mean_abs_torso_angle: 0.345
max_abs_torso_angle: 0.948
```

This clears the current speed and posture gates for one episode, but it is not
a solved gait claim because the tail window still collapses back to backward
motion:

```text
tail_velocity: -0.859 m/s
tail_mean_torso_height: 1.174
tail_mean_abs_torso_angle: 0.370
status: fail
```

Interpretation: the strict PC/AIF loop can discover an upright forward Walker2d
fragment without the banned crutches, but the current online plasticity still
does not retain the fragment as a stable learned gait.

Stronger intermittent gait discovery:

```text
run: runs/pc_aif_gait/walker2d_pc_aif_strict_strong_episode_actor_eligibility_420_probe.csv
episode: 351
mean_forward_velocity: 1.167 m/s
mean_torso_height: 1.094
min_torso_height: 0.861
mean_abs_torso_angle: 0.337
max_abs_torso_angle: 1.048
```

The same run also produced later metric-valid forward episodes:

```text
episode 406: 0.628 m/s, mean_torso_height 1.133, mean_abs_torso_angle 0.525
episode 408: 0.820 m/s, mean_torso_height 1.145, mean_abs_torso_angle 0.322
```

However, the extended 800-episode probe still failed the tail-window criterion:

```text
run: runs/pc_aif_gait/walker2d_pc_aif_strict_strong_episode_actor_eligibility_800_probe.csv
best_episode_velocity: 1.167 m/s
best_actor_episode: 351
tail_velocity: -0.729 m/s
tail_mean_torso_height: 1.204
tail_mean_abs_torso_angle: 0.356
status: fail
```

Historical interpretation before the later success-memory fix: strict PC/AIF
could discover real upright forward Walker2d gait episodes, including a strong
`1.167 m/s` fragment, but the learned dynamics were still intermittent. This
failure mode is superseded by the later positive-actor / slow-success-memory
passing run listed below.

Attempted retention mechanisms that did not solve tail stability:

```text
slow actor trace consolidation after gait-pass episodes
consolidated-action prior after gait-pass episodes
slow G / expected-free-energy consolidation
episode-end actor eligibility boost
longer 800-episode continuation of the strongest eligibility setting
```

3D render status for the best fragment:

```text
target video: runs/demo_videos/walker2d_pc_aif_valid_fragment_ep351.mp4
status: blocked by local MuJoCo/OpenGL setup
GLFW: failed to open X11 display
EGL: cannot initialize device display
OSMesa: OpenGL function table failed to initialize
```

The video remains unverified until the local renderer path is fixed.

Clean-only Walker2d acquisition diagnostics:

```text
runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_800_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_negative_escape_800_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_g_eligibility_800_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_g_eligibility_strong_1200_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_soft_episode_credit_1000_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_soft_episode_credit_hi_threshold_1000_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_success_precision_1000_probe.csv
runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_success_precision_light_1000_probe.csv
```

Reason for these runs:

```text
Earlier Walker2d probes used the default post-20-episode actuator scale. That
is useful for recovery experiments, but it is a confound for the clean-gait
milestone. The clean-only runs set perturb_after_episodes=999999 and
action_scale_after=1.0, so all episodes are clean-body acquisition.
```

Clean-only baseline with the same retention settings failed to discover forward
gait:

```text
run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_800_probe.csv
best_episode_velocity: -0.058 m/s
tail_velocity: -1.314 m/s
status: fail
```

Stronger local negative preference plasticity made clean forward gait
discoverable:

```text
run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_negative_escape_800_probe.csv
best_episode_velocity: 0.806 m/s
best_actor_episode: 355
mean_torso_height: 1.143
min_torso_height: 0.796
mean_abs_torso_angle: 0.292
max_abs_torso_angle: 0.840
tail_velocity: -1.000 m/s
status: fail
```

Adding episode-end G eligibility improved clean discovery and tail behavior, but
still did not solve retention:

```text
run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_g_eligibility_800_probe.csv
best_episode_velocity: 1.072 m/s
best_actor_episode: 571
tail_velocity: -0.551 m/s
status: fail
```

The best episode in that run narrowly misses the mean-angle gate
(`0.5506` vs threshold `0.55`), but other episodes in the same run do clear the
full gate:

```text
episode 360: 1.043 m/s, mean_torso_height 1.124, mean_abs_torso_angle 0.342
episode 355: 0.806 m/s, mean_torso_height 1.143, mean_abs_torso_angle 0.292
episode 724: 0.546 m/s, mean_torso_height 1.137, mean_abs_torso_angle 0.418
```

Increasing G eligibility further did not solve tail stability:

```text
run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_g_eligibility_strong_1200_probe.csv
best_episode_velocity: 0.890 m/s
best_actor_episode: 835
tail_velocity: -0.606 m/s
status: fail
```

Soft episode credit was also tested. A low threshold produced earlier gait
discovery but worse final tail, while a high threshold was too conservative:

```text
low-threshold soft credit:
  run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_soft_episode_credit_1000_probe.csv
  best_episode_velocity: 0.782 m/s
  tail_velocity: -0.857 m/s
  status: fail

high-threshold soft credit:
  run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_soft_episode_credit_hi_threshold_1000_probe.csv
  best_episode_velocity: 0.446 m/s
  tail_velocity: -0.964 m/s
  status: fail
```

Success-conditioned precision sharpening was tested as a local inference
mechanism: recent gait-quality credit sharpens action-candidate variance, while
prediction/G/stall errors still broaden it. This is not a time schedule.

```text
strong success precision:
  run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_success_precision_1000_probe.csv
  interrupted after episode 600
  best_episode_velocity at interruption: 0.694 m/s
  outcome: discovered a candidate late, but too conservative early

light success precision:
  run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_success_precision_light_1000_probe.csv
  interrupted after episode 700
  best_episode_velocity at interruption: 0.016 m/s
  outcome: worse discovery than the no-success-precision G-eligibility branch
```

Clean-only Walker2d artifact that passed the old coarse gates but is invalid
under visual inspection:

```text
run: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_positive_actor_slow_memory_1200_probe.csv
summary: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_positive_actor_slow_memory_1200_probe.json
render rerun: runs/pc_aif_gait/walker2d_pc_aif_strict_clean_only_positive_actor_slow_memory_render_rerun.json
video: runs/demo_videos/walker2d_pc_aif_strict_clean_gait_tail.mp4
old coarse status: pass
current visual status: invalid locked-body / sliding artifact, not clean
bipedal gait
tail_velocity: 0.758 m/s
tail_return: 277.69
best_episode_velocity: 0.943 m/s
best_actor_episode: 1120
tail_mean_torso_height: 1.150
tail_min_torso_height: 0.789
tail_mean_abs_torso_angle: 0.234
tail_max_abs_torso_angle: 0.921
video_frames: 161
video_duration: 5.37 s
video_resolution: 960x540
```

Clean-only interpretation:

```text
The strict PC/AIF loop learned an upright forward-moving Walker2d behavior
without actuator perturbation and without the banned crutches, but visual
inspection showed that the rendered tail episode is not a clean bipedal gait.
It is a locked-body/sliding artifact that passed the older coarse velocity and
posture gates. This result must not be described as solved gait.
```

What changed in the runner:

```text
recurrent predictive state can now be trained from transition-error loss
G can learn from raw environment reward as realized preference
policy plasticity can use a streaming preference baseline/advantage
inferred-action imitation can be gated by positive preference advantage
actor weights can use slow consolidation from successful fragments
actor weights can use online synaptic eligibility traces
short state/action sequences can be consolidated by positive preference traces
continuous motor activity can persist across ticks for smoother action inference
policy/consolidation updates can require absolute realized preference, not only
baseline-relative advantage
CSV/JSON status now requires posture gates as well as forward velocity
policy plasticity can reject fallen/sliding updates even when they move forward
policy can update through the online G surface under realized-preference gates
episode-level slow-trace consolidation can be tested after a real gait-pass
episode
slow actor and G traces can be consolidated after real gait-pass episodes
episode-end actor eligibility can reinforce online traces after a real
gait-pass episode
episode-end G eligibility can reinforce expected-free-energy traces after a
real gait-pass episode
soft episode credit can grade neuromodulation by forward/posture quality
actor/G eligibility can be gated to locally successful ticks
success-memory metaplasticity can blend baseline-relative preference toward
absolute realized preference only after strong local gait evidence
success-memory metaplasticity can damp fast actor plasticity while leaving slow
consolidation active
```

The invalid artifact branch uses positive-only actor plasticity, G negative learning,
gated actor/G eligibility, policy-through-G updates under realized-preference
gates, slow actor/G consolidation after real gait-pass episodes, and slow
success memory (`0.9995`) to keep fast actor plasticity from overwriting the
discovered forward-moving artifact. It remains useful as a negative control for
why visual/joint-motion gates are required.

Strict boundary for this result:

```text
no conventional RL deployed controller
no random warmup
no sigma decay / scheduled exploration
no random action prior
no rollout planner
no action remap
no limb-specific reward or front-foot shaping
no recurrent side channel
no reload of a conventional RL controller
```

Older online-G pass, retained as non-main evidence:

| Task | Mechanism | Target | Final-window result | Best episode | Visual status |
| --- | --- | ---: | ---: | ---: | --- |
| HalfCheetah-v5 | online G / expected-free-energy action selection with eligibility traces, recurrent predictive state, and front-tip clearance preference | `0.5 m/s` | `2.119 m/s` | `2.946 m/s` | raised-body recurrent gait candidate |

Artifacts:

```text
runs/pc_aif_gait/halfcheetah_pc_aif_online_g_clearance_probe.json
runs/pc_aif_gait/halfcheetah_pc_aif_online_g_clearance_probe.csv
runs/pc_aif_gait/halfcheetah_pc_aif_online_g_recurrent_probe.json
runs/pc_aif_gait/halfcheetah_pc_aif_online_g_recurrent_probe.csv
runs/demo_videos/halfcheetah_pc_aif_online_g_recurrent_gait.mp4
```

Mechanism:

```text
state/action -> online G estimates expected free-energy / preference value
streaming prediction error updates recurrent predictive state
local candidate action selection reads G directly
real transition happens
realized velocity + front-tip clearance + body-angle preference updates G online
policy absorbs the G-selected action
```

Boundary for older artifacts:

```text
These are no longer main evidence if they use recurrent side channels,
front-tip clearance shaping, random warmup, sigma schedules, action priors, or
any limb-specific shaping. They remain useful for ablation/history only.
```

A front-leg-use / front-foot-lift ablation was tested:

```text
runs/pc_aif_gait/halfcheetah_pc_aif_online_g_frontleg_light_probe.json
runs/pc_aif_gait/halfcheetah_pc_aif_online_g_frontleg_light_probe.csv
runs/pc_aif_gait/halfcheetah_pc_aif_online_g_footlift_probe.json
runs/pc_aif_gait/halfcheetah_pc_aif_online_g_footlift_probe.csv
```

These improved speed but encouraged locked-limb/contact artifacts, so they are
retired and should not be promoted as corrected gait. The next gait fix should
come from non-limb-specific temporal state / recurrent predictive dynamics, not
leg-specific shaping.

Artifact:

```text
runs/pc_aif_gait/halfcheetah_pc_aif_acq_target05_decayed_prior.json
runs/pc_aif_gait/halfcheetah_pc_aif_acq_target05_decayed_prior.csv
runs/pc_aif_gait/halfcheetah_pc_aif_acq_target05_decayed_prior_best.pt
```

Mechanism:

```text
state includes observation + measured forward-velocity belief
transition/world model updates online
G scores predicted forward velocity and action cost
action inference selects motor commands through the learned world model
Q/policy absorbs only positive realized-preference actions
batch size 1 streaming interaction
```

Boundary:

```text
This is clean locomotion acquisition, not perturbation recovery.
The `0.5 m/s` HalfCheetah target is now stable after decaying the random action
prior after the initial developmental phase:
  final-window velocity `1.799 m/s`
  best episode velocity `7.291 m/s`
  best episode return `368.15`
Earlier failures were caused by persistent random action-prior contamination
during late acquisition, not by inability to discover a gait.
Walker2d clean gait acquisition is now solved by the later strict PC/AIF
positive-actor / slow-success-memory run listed above.
```

## Single-Run PC/AIF Perturbation Recovery

Current valid HalfCheetah perturbation result under the strict guardrail:

| Task | Controller | Perturbation | Clean tail | Immediate damaged | Recovered tail | First sustained recovery | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| HalfCheetah-v5 | same PC/AIF engine from tick 0; no reload, no SAC/TD3/PPO deployed controller | uniform `0.8` actuator scale after episode `140` | `1.663 m/s` | `0.046 m/s` | `0.835 m/s` | episodes `170-179` | pass |

Artifact:

```text
runs/pc_aif_gait/halfcheetah_pc_aif_single_run_scale08.json
runs/pc_aif_gait/halfcheetah_pc_aif_single_run_scale08.csv
```

Mechanism:

```text
same PC/AIF engine starts from random policy/world model
-> learns clean HalfCheetah gait online
-> keeps encoder / decoder / transition / policy / G state in memory
-> actuator-scale perturbation starts at episode 140
-> immediate damaged window falls below target
-> same engine continues online world-model updates and action inference
-> recovered tail returns above target
```

Measured result:

```text
velocity target: 0.5 m/s
clean tail: 1.663 m/s
immediate damaged: 0.046 m/s
recovered tail: 0.835 m/s
first single damaged episode above target: episode 170, velocity 1.501 m/s
first 10-episode damaged recovery window: episodes 170-179, mean 0.523 m/s
damage-to-sustained-recovery interval: 30 episodes = 15,000 control ticks
```

Boundary:

```text
This is the first valid same-engine online recovery result for the PC/AIF
locomotion path. The older policy-only reload perturbation run is now treated
only as an ablation/replay result, not as the primary Moravec-regime recovery
claim.
```

## Walker2d Damage Recovery Ledger

Strict damage probe:

```text
Task: Walker2d-v5
Historical threshold: 600 return
Real damage family: asymmetric leg / joint torque loss
Uniform 0.8 actuator scale is robustness-only because it can remain above threshold.
```

Historical asymmetric damage sweep with recovered d8 policy:

| Damage | Mean return | Interpretation |
| --- | ---: | --- |
| none, `1.0` | `953.47` | clean solved |
| uniform `0.8` | `628.94` | degraded but still solved |
| first leg half torque, `0.5,0.5,0.5,1,1,1` | `462.01` | below threshold |
| second leg half torque, `1,1,1,0.5,0.5,0.5` | `297.07` | below threshold |

Failed early online local recovery attempts under second-leg half torque:

| Local mode | Initial post-damage mean | Final post-damage mean | Status |
| --- | ---: | ---: | --- |
| frozen policy, world-model update only | `305.79` | `308.86` | fail |
| local perturb-G policy update | `-10.54` | `93.12` | fail |
| direct-G policy update | `73.99` | `-4.09` | fail |
| transition-G policy update | `72.18` | `-4.83` | fail |

Guarded in-engine boundary attempts at second-leg `65%` torque sometimes found
above-threshold episodes but did not produce stable final recovery windows:

| Protocol | Damaged initial | Best episode | Final window | Status |
| --- | ---: | ---: | ---: | --- |
| guarded local perturb-G, freeze after first solved episode | `328.40` | `663.70` | `381.17` | fail |
| guarded local perturb-G, no freeze | `328.40` | `956.27` | `366.20` | fail |
| five-episode damaged warmup | `590.01` | `1006.99` | `310.37` | fail |

Historical latent-context candidate:

```text
Mechanism: inferred 4D body context in transition/world model.
Damage: second leg at 65% torque, no output remap.
Clean mean: 892.96
Immediate damaged mean: 586.01
Final recovered mean: 631.52
Artifact: runs/walker2d_allowed_recovery/context_legB065_d4_contextonly_warm5_lock5_eval20.json
```

Boundary: this remains useful history, but it is not the current final claim.
The newer guardrails require the same always-online engine loop, no recovery
mode switches, no manual freeze/resume switch, and no external controller.

Single-continuous persistent torque-loss attempts:

| Run family | Clean velocity | Damaged velocity | Recovery velocity | Status |
| --- | ---: | ---: | ---: | --- |
| persistent second-leg/foot damage, early continuous attempt | `1.51 m/s` | `0.97 m/s` | `-0.002 m/s` | fail |
| always-online predictive engine smoke, foot `0.5` | `2.369 m/s` | `0.920 m/s` | `0.066 m/s` | fail |
| predictive engine with clean imitation, foot `0.5` | `2.955 m/s` | `0.773 m/s` | `0.167 m/s` | fail |
| stronger continuous preference, foot `0.5` | `2.955 m/s` | `0.773 m/s` | `0.141 m/s` | fail |
| calibrated local predictive energy, foot `0.5` | `2.969 m/s` | `1.081 m/s` | `0.320 m/s` | fail |
| calibrated local predictive energy, foot `0.7` | `2.969 m/s` | `1.992 m/s` | `0.252 m/s` | fail |
| strong SAC prior + eligibility trace, foot `0.5` | `3.298 m/s` | immediate plasticity | `0.091 m/s` | fail |
| strong SAC prior + eligibility trace, foot `0.7` | `3.298 m/s` | immediate plasticity | `0.215 m/s` | fail |
| strong SAC prior + action inference, foot `0.5` | `3.298 m/s` | immediate plasticity | `0.081 m/s` | fail |
| strong SAC prior + action inference, foot `0.7` | `3.298 m/s` | immediate plasticity | `0.206 m/s` | fail |
| strong SAC prior + action inference, foot `0.8` | `3.298 m/s` | immediate plasticity | `0.278 m/s` | fail |
| fast latent context + eligibility, foot `0.8` | `3.298 m/s` | immediate plasticity | `0.222 m/s` | fail |
| fast latent context + eligibility, foot `0.7` | `3.298 m/s` | immediate plasticity | `0.146 m/s` | fail |
| posture-heavy eligibility, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.390 m/s` | fail |
| posture-heavy predictive energy, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.430 m/s` | fail |
| aggressive recurrent eligibility, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.227 m/s` | fail |
| no-plastic baseline, foot `0.9` | `3.298 m/s` | no policy plasticity | `0.453 m/s` | fail |
| fall-risk eligibility, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.091 m/s` | fail |
| fall-risk eligibility, foot `0.8` | `3.298 m/s` | immediate plasticity | `0.202 m/s` | fail |
| negative-only eligibility, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.379 m/s` | fail |
| negative-only eligibility, foot `0.8` | `3.298 m/s` | immediate plasticity | `0.198 m/s` | fail |
| base-policy plasticity, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.259 m/s` | fail |
| base-policy plasticity + negative-only, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.321 m/s` | fail |
| retired TD/critic-style online G + direct policy gradient, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.385 m/s` | invalid under guardrails |
| retired bootstrapped TD-style online G + action settling, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.077 m/s` | invalid under guardrails |
| fast context-only world adaptation, foot `0.9` | `3.298 m/s` | no policy plasticity | `0.453 m/s` | fail |
| fast context-only world adaptation, foot `0.8` | `3.298 m/s` | no policy plasticity | `0.208 m/s` | fail |
| retired TD-error eligibility, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.428 m/s` | invalid under guardrails |
| retired TD-error eligibility, foot `0.8` | `3.298 m/s` | immediate plasticity | `0.218 m/s` | invalid under guardrails |
| retired low-gain TD-error eligibility, foot `0.9` | `3.298 m/s` | immediate plasticity | `0.417 m/s` | invalid under guardrails |
| retired low-gain TD-error eligibility, foot `0.8` | `3.298 m/s` | immediate plasticity | `0.210 m/s` | invalid under guardrails |

Clean-only online plasticity calibration did work:

| Calibration | Clean velocity |
| --- | ---: |
| `clean_calib_energy_a` | `2.965 m/s` |
| `clean_calib_energy_b` | `2.969 m/s` |
| `clean_calib_energy_c` | `2.968 m/s` |

Interpretation:

```text
Clean online plasticity is now stable.
Persistent damage recovery is still not solved.
The blocker is damage-time credit assignment: the same local rule cannot yet
find a better damaged gait from live damaged trajectories.
Using the stronger Walker checkpoint fixes the clean-control issue but not
the persistent-damage recovery issue. Under foot torque loss, the walker enters
a slow/stalled basin and current online eligibility/action-inference variants
do not climb back out in the same continuous rollout.
Fast latent-context settling does infer the changed body more strongly, but it
does not by itself produce a stabilizing damaged gait. The strongest observed
pattern is a brief high-velocity damaged window followed by posture collapse:
height drops to about `0.07 m` and torso angle rises to about `1.67 rad`.
Adding fall-risk terms, negative-only eligibility, and base-policy plasticity
did not solve the failure. The best mild foot-damage result in this family is
still below the no-plastic baseline and far below clean walking.
Bootstrapped TD-style online G and direct policy-gradient recovery are now
retired under `ARCHITECTURE_GUARDRAILS.md`; those rows remain only as negative
history and must not be used as recovery claims. Fast context-only adaptation drives the damage context
strongly but leaves behavior identical to no-plastic, confirming that damage
detection is not the bottleneck. The remaining bottleneck is online policy
improvement that avoids the delayed fall.
TD-error eligibility is also retired and forbidden as an active-inference
recovery mechanism.
```

Valid continuous transient perturbation result:

```text
File: runs/demo_videos/walker2d_continuous_push_recovery.mp4
Perturbation: backward torso push, force [-150,0,0,0,0,0], steps 300-309
No reset cuts, no remap, actuator scale all ones.
Clean mean forward velocity: 1.1717 m/s
Push/no-plasticity mean forward velocity: 0.9650 m/s
Online recovery mean forward velocity: 1.1741 m/s
```

This demonstrates bounded continuous recovery from a transient physical push. It
does not establish persistent asymmetric actuator-damage recovery.

Forbidden remap history:

```text
Known action remapping can recover some damaged Walker policies in direct eval.
Example: damaged leg remap 1.7 gave 616.29 mean return under half torque.
Online CEM-style remap inference reached final five-episode mean 645.86.
These are invalid as recovery claims under ARCHITECTURE_GUARDRAILS.md.
They remain archived only as pilots that motivated the guardrails.
```

## Distribution Recovery

Distribution recovery is measured through reconstruction and transition losses,
not through reward alone. Representative batch-1/memory-1 re-centering results:

| Task | Reconstruction Loss | Transition Loss |
| --- | --- | --- |
| Walker2d fixed-G freeze | `0.50 -> 0.32 -> 0.31` | `0.13 -> 0.09 -> 0.12` |
| HalfCheetah fixed-G freeze | `0.33 -> 0.16 -> 0.14` | `0.60 -> 0.36 -> 0.29` |
| Humanoid seed13 fixed-G freeze | `0.10 -> 0.05 -> 0.04` | `0.04 -> 0.01 -> 0.01` |
| Reacher fixed-G adaptive | `0.174 -> 0.149 -> 0.085` | `0.0037 -> 0.0111 -> 0.0087` |
| Pendulum h64 fixed-G freeze | `0.0275 -> 0.0070 -> 0.0024` | `0.00076 -> 0.00039 -> 0.00015` |

This is the best current evidence for online world-model formation: the
encoder/decoder/transition path tracks shifted sensorimotor distributions using
streaming local updates.

## Hardware Tick Latency

Assumption:

```text
Conservative hardware clock: 10 MHz
Clock period: 100 ns
```

Projected update latency from current artifacts:

| Task | Active Edges | Update @10MHz | Env Timestep |
| --- | ---: | ---: | ---: |
| Walker2d recovered d8 | `4,604` | `0.349 ms` | `8.0 ms` |
| Walker2d h64 original | `3,958` | `0.224 ms` | `8.0 ms` |
| HalfCheetah h128 | `7,926` | `0.442 ms` | `50.0 ms` |
| HalfCheetah recovered d64 | `18,456` | `2.543 ms` | `50.0 ms` |
| Humanoid h256 | `19,818` | `1.211 ms` | `15.0 ms` |
| Humanoid recovered d64 | `60,513` | `9.113 ms` | `15.0 ms` |
| Reacher h64 | `3,830` | `0.221 ms` | `20.0 ms` |
| Pendulum h64 | `3,382` | `0.206 ms` | `50.0 ms` |

Interpretation:

```text
The hardware-local update path fits inside the physical control timestep for
these task scales. The major efficiency story must still be tied to valid
behavioral protocols, not per-update latency alone.
```

## Efficiency Statement

Do not claim proven faster from-scratch RL convergence than PPO/SAC/TD3. The
locked claim is narrower:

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
with local physical inference and adaptation. Traditional RL convergence moves
observations, activations, gradients, weights, replay samples, and optimizer
state through a von Neumann memory hierarchy. The inference engine keeps the
online adaptation path local: errors are generated near the state they correct,
and only sparse local role weights participate.

Measured ratios from current Humanoid artifacts:

```text
PPO reaches solved threshold at roughly 503,808 environment steps.
The strong final Humanoid source policy uses 2,000,000 environment steps.

Humanoid inference-engine robustness/adaptation run:
  40 episodes * 1000 steps = 40,000 total environment steps
  perturbation after 20 episodes = 20,000 post-perturb adaptation steps
  batch size = 1
  memory size = 1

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

Conservative measured statement:

```text
Current Humanoid evidence supports about 12x-25x fewer online
reconvergence/adaptation steps, plus about 53x fewer active weight edges in the
local sparse artifact.
```

Hardware projection:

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

A plausible local settle/update window of `100-1000` hardware cycles would
imply:

```text
100 cycles at 10 MHz = 10 us
1000 cycles at 10 MHz = 100 us
20,000 post-perturb updates = 0.2 s to 2.0 s of on-chip update time
```

This is a projection until cycle counts and post-layout timing are measured.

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

## Strict Recovery Criteria

To claim strict recovery on any task, require:

```text
1. Clean deployed system above threshold.
2. Same deployed system damaged below threshold or meaningfully degraded.
3. Same in-engine update path recovers sustained behavior.
4. No remap, actuator wrapper, reset stitching, external controller, or mode switch.
5. Matched SAC/TD3/PPO baseline where relevant.
6. Hardware tick latency reported for the exported local artifact.
```

Current feasibility:

| Task | Strict recovery status |
| --- | --- |
| Pendulum | VN damage baseline exists; valid local non-remap recovery still needed |
| Reacher | Noisy-sensing robustness exists; strict damage recovery still needed |
| CartPole | Closed-loop sanity passes; discrete action limits actuator-recovery story |
| Walker2d | Best damage probe; persistent one-leg torque recovery still unsolved |
| HalfCheetah | Single-run PC/AIF recovery passes under uniform `0.8` actuator scale: `1.663 -> 0.046 -> 0.835 m/s` |
| Humanoid | Robustness exists; strict below-threshold damage probe still needed |

## Hardware Status

```text
CartPole:
  artifact -> Verilator PASS -> small role-macro GDS anchor.

Pendulum h64:
  artifact -> Verilator PASS -> role-macro parent GDS PASS.

Reacher h64:
  artifact -> Verilator PASS -> role-macro parent GDS PASS.

HalfCheetah h128:
  artifact -> role macros -> parent GDS PASS.
  remaining caveat: antenna warnings.

Walker2d h64:
  artifact -> Verilator PASS -> 5 role macros -> parent GDS PASS.

Humanoid h256:
  artifact -> 5 role macros -> parent GDS PASS after detailed-route workaround.
  remaining caveat: antenna/signoff warnings.
```

## Failed Or Retired Paths

```text
Strict reward-only live G learning:
  brittle across tasks.
  do not claim this as locked.

HalfCheetah fixed G + batch1 plastic policy:
  failed or unstable.
  fixed G helped, but policy update did not reliably preserve locomotion.

Humanoid policy-adaptive recovery:
  policy updates sometimes damage an already working gait.
  policy-preserved robustness is the locked result, not adaptive recovery.

Whole-role h64 flat synthesis:
  Yosys blowup / long synthesis.
  use role macros / parent composition instead.

Many tiny K8 tile macros at parent level:
  too much parent routing pressure.
  better path is local-core role macros with cleaner parent composition.

Old ladder tasks:
  MountainCarContinuous, Acrobot, LunarLanderContinuous.
  not part of the active story.
```

## Local-Core Hardware Correction

CartPole local-core five-role engine:

```text
runs/cartpole_online_ops/cartpole_online_ops.npz
-> local-neighbor manifests
-> reference role RTL
-> local neuron-core role RTL
-> local-core five-role engine RTL
-> Verilator engine equivalence PASS
-> 5/5 local-core role GDS PASS
-> local-core role-macro parent routed with ORFS direct-route fallback
-> final parent GDS produced
```

Final parent GDS:

```text
/tmp/main_flow_local_core_parent_gds/role_macro_composition/engine_parent/runs/cartpole_local_core_parent_gds_orfs_role_macro_parent/results/signoff/cartpole_engine_local_q4_10_local_core.direct_orfs.klayout.gds
```

Notes:

```text
local-core roles preserve one logical neuron-core instance per neuron
plastic roles store and update local bias/weight registers in the local-core RTL
local graph and sparse edge list are preserved
the old statebank/physical RTL path was removed from the active flow
OpenLane's built-in detailed route hit the known utl::warn argument bug
ORFS direct-route fallback completed with 0 detailed-route violations
```

## Regenerate

Fast RTL verification:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential
```

Physical role flow:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential --prepare-openlane --openlane-hierarchy roles
```

Physical parent flow:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential --reuse-role-macros --run-role-parent
```

Humanoid parent fallback:

```bash
python3 02_scripts/main_flow.py --engine artifact \
  --artifact runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz \
  --rtl-style sequential --reuse-role-macros --run-role-parent \
  --role-local-parent --orfs-direct-droute-parent
```

## Strict Continuous Recovery Result

The first result that satisfies the no-reset Moravec-recovery protocol is the
single-seed `Swimmer-v5` run in:

```text
runs/pc_aif_gait/swimmer_continuous_gear_symmetric_seed45.json
```

One PC/AIF engine starts from neutral policy/G outputs and runs for 70,000
control ticks in one uninterrupted MuJoCo trajectory. There is exactly one
environment reset, at initialization. At tick 40,000, the first actuator's
physical gear direction is permanently reversed. No checkpoint is loaded, no
action remap or external controller is used, and no conventional RL controller
runs.

Fixed 1,000-tick windows:

```text
clean:             +0.01407 m/s, joint range 3.533, pass
immediate damage:  -0.00057 m/s, joint range 3.400, fail
recovered:         +0.02139 m/s, joint range 3.533, pass
```

The machine-readable continuity audit and `strict_recovery_pass` are both true.
This is a one-seed mechanism proof on weak Swimmer locomotion, not evidence of
benchmark-level performance or broad reliability.

The earlier episodic HalfCheetah result remains invalid continuous-recovery
evidence. A new corrected one-reset result now passes:

```text
runs/pc_aif_gait/halfcheetah_g_strict_recovery_rendered_seed21.json
runs/demo_videos/halfcheetah_strict_continuous_online_recovery.mp4

clean:             0.55991 m/s, pass
immediate damage:  0.26210 m/s, fail
recovered:         0.30782 m/s, pass
```

One from-scratch PC/AIF engine runs continuously for 20,000 control ticks. At
tick 12,000, one actuator is permanently weakened to 65% gear. The strict audit
reports exactly one initial reset, no reload, no action remap, no external or
conventional RL controller, no episode stitching, and
`strict_recovery_pass=true`. The rendered rerun reproduces all three phase
metrics exactly.

The mechanism corrections were functional residual-encoder state in the
five-role loop and removal of a duplicated motor-momentum application. This is
a bounded recovery result, not indefinite retention. A separate 112,000-tick
continuation produced 25 consecutive passing damaged-gait windows and 47
passing post-damage windows overall, then later destabilized under continued
plasticity.

## Augmented Algorithm 1 HalfCheetah Conversion

The exactly reproduced September 16 HalfCheetah engine was converted gradually
in one uninterrupted learning process. Trace-supervised G was reduced from
100% to zero while online bootstrapped expected-free-energy learning was raised
to 100% over episodes 100--220. Candidate-action imitation was then reduced to
zero while the sampled variational `Q(a|s)` objective was raised to 100% over
episodes 240--360. Episodes 360--449 therefore use the converted endpoint only.

The endpoint retains explicitly labeled hardware augmentations: 64 parallel
candidate evaluations with a reduction, adaptive action precision, local
eligibility traces, and success-dependent metaplastic damping. It uses no
pretrained RL policy, checkpoint reload, replay buffer, minibatch, external
controller, or action remap.

| Seed | Endpoint mean, episodes 360--449 | Episodes above 0.5 m/s | Final-20 mean | Result |
|---:|---:|---:|---:|---|
| 44 | `4.920 m/s` | `97.8%` | `3.960 m/s` | accepted |
| 42 | `4.107 m/s` | `95.6%` | `3.140 m/s` | accepted |
| 7 | `0.305 m/s` | `3.3%` | `0.301 m/s` | rejected |

This establishes a working augmented Algorithm 1 HalfCheetah endpoint on two
independent seeds, not seed-independent convergence. Seed 7 failed to retain
the original gait before completing conversion and remains an explicit
negative result. This experiment concerns gait acquisition and objective
conversion; it is not a continuous perturbation-recovery result.

A telemetry-corrected seed-44 rerun reproduces the same endpoint and returns
`status=pass`: final-20 mean joint range `1.400 rad`, minimum leg-group range
`1.162 rad`, leg-range balance `0.834`, `254.9` contact switches,
contact-alternation score `0.0316`, and non-foot contact fraction `0.2452`.
These pass the configured gait thresholds (`0.15`, `0.10`, `0.25`, `80`,
`0.02`, and `0.25`, respectively).

Canonical implementation and evidence:

```text
01_python_rtl/halfcheetah_augmented_algorithm1.py
runs/pc_aif_gait/augmented_algorithm1/verification_summary.json
runs/pc_aif_gait/augmented_algorithm1/raw_verification_runs.tar.gz
```

The final fully converted episode is rendered as a single continuous 10-second
MuJoCo clip with 250 frames:

```text
runs/demo_videos/halfcheetah_augmented_algorithm1_gait.mp4
```

Frame sampling confirms that it is nonblank, correctly framed, and visibly
shows changing bilateral leg configurations during forward locomotion.

### Walker2d augmented gait acquisition

The same augmented hardware-local loop was transferred to `Walker2d-v5`
without a pretrained controller, replay, action remapping, time-based
exploration schedule, episode-triggered consolidation, or limb-specific
shaping. The only environment adapter added Walker's foot-geometry names for
contact telemetry. A continuously decaying local success signal was also
applied symmetrically to policy and G plasticity.

Seed 7 acquired a full 500-step gait episode after 91 online episodes:

```text
mean forward velocity:       0.312 m/s
mean / minimum height:       1.194 / 0.924
mean / maximum torso angle:  0.232 / 0.768 rad
minimum leg-group range:     0.863 rad
leg-range balance:           0.704
foot-contact switches:       69
contact alternation:         0.0435
non-foot contact:            0.012
```

The uninterrupted 10-second episode is retained at:

```text
runs/demo_videos/walker2d_augmented_algorithm1_gait.mp4
```

This establishes gait acquisition, not reliable convergence or long-horizon
retention. Over a 102,154-step run, the final tail retained upright stepping
but not forward gait (`-0.021 m/s` tail velocity and `0.0094` contact
alternation). The retention failure remains an open result and must not be
reported as solved persistent locomotion.

### Hardware-local hybrid quality result

Retaining local direct-preference eligibility credit and internal inferred-action
imitation at weight `0.5`, alongside bootstrapped EFE and variational-Q learning
at weight `0.5`, produces the first endpoint that passes all configured gait
quality gates:

```text
tail velocity:                 5.994 m/s
maximum absolute torso angle: 0.992 rad
mean joint range:             0.565 rad
minimum leg-group range:      0.256 rad
leg-range balance:            0.592
contact switches:             176.05
contact alternation:          0.0609
non-foot ground contact:      0.0402
```

The result remains online and hardware-local: no replay, pretrained RL policy,
teacher, external controller, checkpoint reload, or action remap is used. It is
an augmented hybrid rather than the pure 100% bootstrapped-G/variational-Q
endpoint. The canonical MP4 now shows this cleaner hybrid gait.

## Cleanup Policy

Keep:

```text
01_python_rtl/
02_scripts/
tools/sv2v
PROJECT_GUIDE.md
EXPERIMENT_RESULTS.md
compact .npz artifacts
small source checkpoints/results JSON
final GDS/LEF only when local inspection is needed
```

Delete when space/readability matters:

```text
runs/*/generated/
runs/*/tb/
runs/*/logs/
old OpenLane run internals
failed/intermediate OpenLane attempts
duplicate policy zip archives when matching .pt exports exist
```
