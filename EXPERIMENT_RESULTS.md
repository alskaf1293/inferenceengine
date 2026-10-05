# Experiment Results Ledger

## Millidge Transition-Error Walker Probe (2026-10-04)

The continuous Walker learner was tested with Millidge's transition coupling:

```text
epistemic_bonus = sum((s_next - T(s, a))^2)
G_target = reward + epistemic_bonus
           + (1-done) * discount * target_G(s_next, policy(s_next))
```

Everything else remained the stabilized continuous-action configuration:
neutral initialization, central replay, batch 16, variational policy, twin G,
Adam, Polyak targets, and automatic entropy. No encoder or decoder was active.

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational --seed 7 --device cuda \
  --timesteps 100000 --batch-size 16 --learning-starts 16 \
  --eval-every 25000 --eval-episodes 3 \
  --transition-aux-mode model-target \
  --transition-model-weight 1.0 \
  --transition-coupling-form epistemic-bonus \
  --output runs/millidge_m3/transition_epistemic_bonus_seed7_100k
```

Result:

```text
25k interval mean:   -46.0637
50k interval mean:   -30.2494
75k interval mean:   -28.6139
100k interval mean:  -26.8982
final mean:          -20.0757
gait threshold:      1500
transition MSE tail: 1.3550
bonus tail:          23.0353
status:              FAIL
```

The literal summed transition-error bonus remained much larger than ordinary
per-step Walker reward and prevented gait acquisition over 100k steps. This
rejects the unnormalized unit-weight transfer of the Julia rule to Walker; it
does not reject a predeclared normalized or scaled transition-surprise term.

### Dimension-normalized transition-surprise follow-up

Two follow-ups replaced the dimension-dependent sum with mean squared
transition error while preserving neutral initialization and the same stabilized
Walker learner.

| Bonus weight | Steps | Best interval mean | Final mean | Tail MSE | Status |
|---:|---:|---:|---:|---:|---|
| 1.0 | 100,000 | 905.7018 at 25k | 16.1504 | 0.8822 | FAIL |
| 0.1 | 300,000 | 1083.3234 at 200k | 1021.8275 | 0.1461 | FAIL |

The unit-weight normalized run initially produced three full-horizon episodes
but later collapsed. Scaling the normalized bonus to 0.1 prevented that
catastrophic collapse and acquired meaningful locomotion, but did not exceed
the 1500 gait threshold. Its effective tail contribution to the G target was
approximately 0.0146 per transition.

Dimension normalization therefore repairs the raw scale mismatch but does not
by itself reproduce the passing precision-weighted successor-coupling result.
Neither normalized run is accepted as gait acquisition.

### Precision-gated transition-surprise acquisition

The same normalized Millidge surprise term was gated by the transition
precision mechanism used in the passing successor-blend experiment:

```text
precision = exp(-EMA(MSE(T(s,a),s_next)) / 0.1)
coupling = 0.05 * precision, zeroed when precision < 0.01
bonus = coupling * mean((s_next-T(s,a))^2)
G_target = reward + bonus + discounted target_G
```

Three neutral runs used the same configuration for 300,000 steps:

```text
seed    final mean    full horizons    transition MSE    coupling    status
1       3141.2503     4/5              0.054059          0.014734    PASS
7       3026.9189     5/5              0.114496          0.009984    PASS
42       853.8462     0/5              0.211324          0.005559    FAIL

gait threshold:                    1500
passing seeds:                     2/3
mean of seed means:                2340.6718
```

Seed 1 was non-monotonic: its interval means were 1871.0376, 919.9119, and
3054.7098 at 100k, 200k, and 300k. Seed 42 improved from its 200k interval but
did not cross the gait threshold. All final evaluations and failures are
retained.

Artifacts:

```text
runs/millidge_m3/transition_precision_epistemic_seed1_300k.json
runs/millidge_m3/transition_precision_epistemic_seed7_300k.json
runs/millidge_m3/transition_precision_epistemic_seed42_300k.json
```

This establishes Python gait acquisition in two of three tested seeds for a
neutral transition/G/policy learner using a precision-gated,
dimension-normalized Millidge transition-surprise term. It does not establish
seed robustness: seed 42 failed. It is not the literal unnormalized Julia rule,
a hardware-faithful learner, RTL parity, or GDS evidence.

### Seed-42 longer-training and uncoupled control

Seed 42 was rerun from neutral initialization to 500k both with and without the
transition-surprise pathway. The coupled rerun exactly reproduced its earlier
100k, 200k, and 300k interval evaluations before continuing. The uncoupled
control used every shared setting unchanged.

```text
checkpoint       coupled interval mean    uncoupled interval mean
100k                  884.9413                   431.9216
200k                  611.5080                  1207.6056
300k                 1117.4499                   837.6278
400k                 1019.2095                  2532.1825
500k                  926.7174                  1492.9281
final five-episode   1747.3332                  1647.8158
```

Because the five-episode evaluations varied strongly with evaluation reset
seeds, the retained 300k coupled, 500k coupled, and 500k uncoupled models were
also evaluated over the same 20 deterministic episodes:

```text
model              mean       median      full horizons    mean length
coupled 300k       912.3296    903.8570       0/20            392.0
coupled 500k      1510.9046   1019.5862      15/20            911.5
uncoupled 500k    1666.8667   1666.4046       7/20            621.5
```

Artifact:

```text
runs/millidge_m3/seed42_more_training_common20.json
```

Additional training therefore rescues the coupled seed under the declared
mean-return threshold and greatly improves survival. The uncoupled learner is
also unstable on seed 42 and fails at 300k before acquiring later, so the 300k
failure is not uniquely caused by transition coupling. Coupling materially
changes the trajectory and appears to delay high-return acquisition relative
to the uncoupled 400k checkpoint, but this pair alone does not identify a
single causal mechanism. Fixed-budget seed robustness and checkpoint retention
remain open.

### Seed-42 stabilizer ablation and policy-period-2 generalization

Three single-change coupled seed-42 runs tested the existing update timescales:
policy commit every second batch, policy learning rate reduced to 0.0001, and
target rate reduced to 0.001. All other settings remained unchanged. On the
same 20 deterministic evaluation episodes at 500k:

```text
variant               mean       median      std         full horizons
baseline             1510.9046   1019.5862   866.1327       15/20
policy period 2      3463.4350   3588.9716   306.0922       16/20
policy LR 0.0001     2630.9996   2933.6970   602.9836       14/20
target rate 0.001    2187.1928   2158.9542   553.3558        4/20
```

The policy-period-2 seed-42 run also retained performance across late
checkpoint evaluations: 2628.6603 at 300k, 3210.3738 at 400k, and 3522.0988 at
500k. This supports the hypothesis that the policy was reacting too frequently
to a moving G estimate on seed 42. Merely reducing policy step size or slowing
the target did not produce the same retention.

The candidate did not generalize across all three training seeds. The same
500k policy-period-2 rule was trained from neutral for seeds 1, 7, and 42 and
evaluated on the shared 20-episode set:

```text
seed      mean       median       std         full horizons    status
1        2849.0599   3465.5278   1243.4674       16/20         PASS
7         844.7613    797.2129    191.1531        0/20         FAIL
42       3463.4350   3588.9716    306.0922       16/20         PASS
```

Artifacts:

```text
runs/millidge_m3/seed42_stabilizer_ablation_common20.json
runs/millidge_m3/policy_period2_multiseed_common20.json
```

Policy-period-2 is therefore a strong mechanistic ablation, not an accepted
general stability fix. It requires only a content-free local phase counter in
hardware, but the failed seed-7 result prevents promotion into the active
software-to-hardware contract.

### Coupled-instability diagnosis and lower-policy-rate result

Two behavior-neutral diagnostic reruns reproduced the original seed-7 and
seed-42 final scores exactly while evaluating the same five deterministic
episodes every 10k steps. The reruns recorded replay-batch TD error, both G
heads, gradient norms, entropy, action saturation, transition loss, and the
difference between initial G and realized discounted return.

Catastrophic one-checkpoint failures were not preceded by exploding replay TD
error, gradients, entropy, or transition loss. Instead, G remained accurate on
replay while overvaluing the behavior induced by the changing policy. For
example:

```text
seed 42 checkpoint     fixed mean return    initial-G bias
120k                         820.5569             -5.5749
130k                          77.1925            100.5466
140k                         721.6991              0.7411

seed 7 checkpoint      fixed mean return    initial-G bias
120k                         593.4254             81.8303
130k                        2459.9925            -13.7362
```

This supports a replay-support/timescale diagnosis: the policy can exploit a
shared G extrapolation error before real experience corrects it. The two G
heads can agree because they share replay support. Replay then incorporates
the failed behavior, corrects G, and permits recovery. Transition coupling is
near zero during the initial seed separation and is not the origin of this
failure mode.

Reducing only the policy learning rate from 0.0003 to 0.0001 was then tested
at 500k for seeds 1, 7, and 42. Every other coupled-learner setting remained
unchanged. On the common 20-episode evaluation set:

```text
seed      mean       median       std       full horizons    status
1        1902.3913   1983.9876   855.1229       5/20         PASS
7        3596.6311   3618.5024    66.6204      20/20         PASS
42       2630.9996   2933.6970   602.9836      14/20         PASS
```

This is the first tested coupled configuration to pass the declared final
mean-return threshold for all three training seeds. It establishes tested
three-seed final robustness, not elimination of training transients: the
diagnostic seed-1 and seed-7 runs still exhibited temporary G-overvaluation.
The result is a behavioral stabilizer, not a proof of convergence or a strict
Algorithm-1/hardware result.

Artifacts:

```text
runs/millidge_m3/coupled_seed1_500k_policylr1e-4_diagnostic.json
runs/millidge_m3/coupled_seed7_500k_policylr1e-4_diagnostic.json
runs/millidge_m3/coupled_seed42_500k_policylr1e-4.json
runs/millidge_m3/policy_lr1e-4_multiseed_common20.json
```

### G-uncertainty observer test

A five-head bootstrap ensemble was trained beside G as a behavior-neutral
observer for the known seed-7 and seed-42 collapse windows through 150k steps.
The observer did not feed the policy or G, and both runs exactly reproduced
the previously recorded base behavior.

Mean ensemble disagreement increased at both known overvaluation events. At
seed 7, 120k, it was 2.4019 while initial-G bias was +81.8303. At seed 42,
130k, it was 3.0958 while initial-G bias was +100.5466, compared with
disagreement 1.1132 at 120k and 1.1416 at 140k.

However, disagreement failed the predeclared action-level detection test. At
the seed-42 collapse its correlation with absolute G error was only 0.0655,
barely above the shuffled control at 0.0520; high- and low-uncertainty quartile
errors were 95.2353 and 92.4734. Across checkpoints, correlations were
inconsistent and were sometimes worse than the shuffled control. The current
ensemble therefore detects some global regime changes but does not reliably
identify which policy-induced state-actions have erroneous G values.

No policy gate was run. This specific uncertainty estimator is rejected as a
corrective mechanism unless a later detector first passes the observer-only
ranking test. The result does not weaken the established three-seed final
result above; it leaves transient off-support G overvaluation unresolved.

Artifacts:

```text
runs/millidge_m3/coupled_seed7_150k_g_uncertainty_observer.json
runs/millidge_m3/coupled_seed42_150k_g_uncertainty_observer.json
runs/millidge_m3/g_uncertainty_observer_detection_150k.json
```




This file is the memory for what worked, what failed, and what to preserve.
Raw OpenLane directories, temporary Verilator outputs, videos, and failed
sweeps are not source of truth.

## Active Evidence Boundary (2026-10-04)

The active source object is the neutral batch-16 Walker learner recorded in
`runs/millidge_m3/warmup_ablation_variational_batch16_learningstarts16_seed7_500k`,
with mean evaluation return `3646.0436`. The active hardware path is the
declared localization of its replay fields, batch accumulator, optimizer,
targets, temperature state, and gradients.

Everything below remains a chronological record. Earlier transferred-policy,
batch-1, recurrence/reactivation, candidate-search, and recovery branches are
historical unless the active sections of `ARCHITECTURE_GUARDRAILS.md` or
`PROJECT_GUIDE.md` explicitly cite them. Historical PASS
labels do not make those branches part of the current inference-engine claim.

## Current Walker2d Checkpoint

### Accepted

| Boundary | Evidence | Status |
|---|---|---|
| Gait acquisition | Replay-based RL-equivalent AIF acquires a Walker gait and transfers the five-role synaptic state | PASS, explicitly not replay-free acquisition |
| Local deployment | No replay, minibatches, autograd, RL controller, remap, or checkpoint reload after transfer | PASS |
| Continuous recovery | One reset; failure at step 2576; stable recovery at 2693; 117 control steps; tail reward/control-step 4.9378 | PASS |
| Fixed-point behavior | Q7.16 policy, Q11.20 transition/G, Q19.20 error/trace, 48-bit residues reproduce the 6,000-step recovery | PASS |
| Forward RTL | Real policy commands and real transition/twin-G outputs match fixed-point references | PASS |
| Local update RTL | All 5,888 captured synapses in G0 layer 0 match weight, trace, and target updates exactly | PASS |
| Neuron tile | One neuron owns 23 synaptic states and shares one update lane locally; all 256 captured rows match | PASS |
| Generic synthesis | Neuron tile synthesizes to 3,272 flip-flops and 105,730 generic primitive cells | PASS |

Compact evidence to preserve:

```text
runs/rl_aif_equivalence/walker2d_local_online_recovery_mixed_q7_16_q11_20.json
runs/rl_aif_equivalence/walker2d_five_role_pc_seed7_500k.zip
runs/rl_aif_equivalence/walker2d_local_recovery_hardware.npz
runs/rl_aif_equivalence/walker2d_local_recovery_hardware_q8_16.npz
runs/rl_aif_equivalence/walker2d_local_update_step2600.npz
runs/rl_aif_equivalence/walker2d_local_update_step2600_audit.json
runs/rl_aif_equivalence/walker2d_mixed_fixed_update_step2600.npz
runs/rl_aif_equivalence/walker2d_mixed_fixed_capture_3000.json
runs/demo_videos/walker2d_five_role_pc_gait.mp4
runs/demo_videos/walker2d_rl_equivalent_aif_gait.mp4
runs/demo_videos/online_engine_results/fall_pose_0.mp4 ... fall_pose_5.mp4
runs/demo_videos/online_engine_results/terrain_4x_seed_7.mp4
runs/demo_videos/online_engine_results/terrain_4x_seed_17.mp4
runs/demo_videos/online_engine_results/terrain_4x_seed_27.mp4
```

### Reproduced Walker gait and online recovery gates (2026-09-21)

The learned-gait gate was rerun through the transferred five-role float engine
for five independent 1,000-step evaluations. All five completed the horizon;
returns were `5373.85`, `5364.36`, `5376.25`, `5369.35`, and `5378.44`
(`5372.45` mean), against the predeclared `1500` threshold. Deployment used no
replay, minibatch, optimizer, autograd, or RL controller.

The hardware-shaped online run was also reproduced exactly. It used the
five-role checkpoint plus the Q8.16 recovery policy state, ran for 6,000 steps
without a reset, weakened actuator 0 to 50% at step 500, and applied a
`-200` torso push for 50 steps beginning at step 2500. The engine failed at
step `2576`, recovered stably at step `2693` (`117` control steps), and ended
at `4.9378` reward/control-step. Transition, G, target-G, eligibility, policy,
and policy-imitation updates remained online; replay and autograd were absent.

```text
runs/rl_aif_equivalence/walker_gait_gate.json
runs/rl_aif_equivalence/walker_online_adaptation_gate_qat.json
```

A matched all-plasticity-disabled run is **not** a valid causal control because
it failed during the nominal phase before the perturbation. It therefore does
not support the stronger claim that identically successful frozen and online
engines diverge only after damage. The accepted bounded claim is: a learned
Walker gait executes in the five-role engine, and the always-online,
hardware-shaped engine continuously calibrates that transferred state and
recovers after a real perturbation. Robust online superiority on withheld rough
terrain remains unestablished and is documented below.

### Failed Or Incomplete

| Boundary | Result |
|---|---|
| Replay-free gait acquisition | Not demonstrated; replay remains on the pre-transfer acquisition side |
| Fully prone get-up | Not demonstrated; accepted behavior is persistent actuator-fault compensation plus recovery from a sustained push |
| Broad withheld terrain | Not tested; the result covers one perturbation protocol, not universal OOD robustness |
| Complete adaptive RTL engine | Individual forward roles, local updates, and the neuron tile pass; one integrated five-role adaptive tick remains |
| Physical signoff | First neuron-tile run met 10 MHz setup/hold and reached zero detailed-route violations, but retained 399 antenna-net and 562 antenna-pin violations |
| Diode-corrected physical run | Started and reached global routing, then was interrupted before detailed route/signoff; no pass is claimed |

## Model-mediated Moravec ablation (2026-09-20)

Candidate selection now has an audited successor-state path:

```text
candidate action
-> local transition prediction
-> Walker reward-derived immediate preference
-> bootstrapped target G/Q at the predicted successor
-> fixed argmax reduction
```

Three deterministic checks pass: changing only the transition prediction changes
the selected action in the expected direction; the local bootstrap matches the
reference arithmetic within `2.44e-8`; and the selector rejects a better
immediate action when its predicted continuation is worse. The existing RL/AIF
equivalence audit remains passing.

The first frozen-versus-adaptive continuous-rollout tests do not yet establish
stable Moravec-regime recovery:

| Perturbation | Frozen result | Adaptive result | Conclusion |
|---|---|---|---|
| floor sliding friction `0.7 -> 0.14` | no failure; tail `6.105` reward/step | no failure; tail `5.970` | held-out robustness only, not adaptation |
| one-leg torque `50%` | no failure; tail `5.470` | no failure; tail `5.469` | robustness only; adaptive transition MSE `0.147` vs frozen `0.449` |
| one-leg torque `30%` | failure at step `2512`; no recovery; post-failure peak `1.423` | failure at `1275`; transient recovery at `1961`; post-failure peak `5.274`; eventual fall | meaningful transient adaptive advantage, sustained recovery fails |
| one-leg torque `10%` | failure at step `1163`; no recovery; post-failure peak `1.462` | failure at `1244`; transient recovery at `1547`; post-failure peak `4.244`; eventual fall | meaningful transient adaptive advantage, sustained recovery fails |

All arms use the same transferred five-role checkpoint and seed, one reset before
the trajectory, no post-change reset, no replay, no minibatch, no autograd, no
external controller, 65 local candidate lanes, and the model-mediated scorer.
The adaptive arms use the previously accepted local rates for transition,
eligibility-G, and policy amortization. These results support causal transient
adaptation and improved online model fit, but **do not support a stable unseen-
dynamics recovery claim yet**.

### Held-out physical rough terrain

A literal MuJoCo rough track was generated from the standard Walker model at
runtime: 32 contiguous slabs spanning `38.4 m`, with a fixed repeating height
profile from `0.015 m` to `0.075 m`. The track begins at `x=40 m`, after an
uninterrupted clean approach, and was absent from replay-based acquisition.

The adaptive run applied the same local transition, eligibility-G, and policy-
amortization updates continuously. To prevent cumulative erasure, every local
synaptic update was capped at `0.1%` of its layer-reference RMS per tick and at
`5%` cumulative drift from the transferred state. These bounds apply to the
existing unified update rule; there is no separate terrain controller, mode
switch, action remap, replay, reset, or checkpoint reload.

| Engine | Rough entry/exit | Minimum 100-step reward | Mean rough reward | Minimum torso height | Result |
|---|---:|---:|---:|---:|---|
| frozen five-role | `1153 / 2128` | `5.268` | `5.923` | `0.862` | PASS |
| bounded always-online | `1132 / 2082` | `5.604` | `6.047` | `0.963` | PASS |

Both engines traversed the full unseen track. This establishes transferred
rough-terrain robustness and shows that bounded online plasticity can remain
active without erasing gait. Since the frozen engine also passed, this test does
not establish that online adaptation was necessary for traversal; that causal
claim still requires a fixed terrain where frozen fails and adaptive succeeds.

A frozen-only height calibration then increased the same fixed terrain profile
without changing any engine parameter. Frozen passed height scales `2x`, `3x`,
`4x`, and `4.5x`, then failed at `4.75x` (`7.125-35.625 cm` slabs): it entered
but did not exit the track, with minimum rolling reward `0.977`. The adaptive
engine was run once at that locked boundary with the same bounds and learning
rates used above. It also failed, eventually falling to height `0.118 m`, with
minimum rolling reward `-2.850`. At `5x`, both engines also failed.

Therefore no frozen-fails/adaptive-succeeds rough-terrain regime has been
demonstrated. Current bounded plasticity safely preserves the transferred gait
on moderate rough terrain but does not extend its physical robustness boundary;
near that boundary, online updates are presently destabilizing.

### Fixed-architecture rough-terrain envelope

To avoid further architecture search, the original one-step augmented engine
was frozen before evaluation. The matrix used roughness scales `1`, `2`, `3`,
`4`, and `4.5`; seeds `7`, `17`, and `27`; and paired frozen/online arms. Every
run used the same transferred checkpoint, 65 candidate lanes, bounded
plasticity, and 4,000 uninterrupted control steps. The online rates remained
fixed at transition `1e-5`, G `3e-6`, policy gradient `0`, and policy imitation
`1e-5`. Epistemic bonuses, affine/contact adapters, and recursive G scoring
were disabled.

| Roughness | Frozen pass | Online pass | Frozen traverse | Online traverse | Frozen mean reward | Online mean reward | Mean online - frozen |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | `3/3` | `3/3` | `3/3` | `3/3` | `6.073` | `6.079` | `+0.006` |
| `2x` | `3/3` | `3/3` | `3/3` | `3/3` | `6.175` | `6.126` | `-0.048` |
| `3x` | `3/3` | `1/3` | `3/3` | `2/3` | `5.933` | `3.768` | `-2.164` |
| `4x` | `1/3` | `1/3` | `3/3` | `3/3` | `4.400` | `4.034` | `-0.366` |
| `4.5x` | `1/3` | `0/3` | `2/3` | `0/3` | `3.881` | `1.589` | `-2.292` |

The predetermined acceptance condition was a severity at which online control
consistently outperformed the paired frozen engine. No such severity was found.
At `1x-2x`, behavior is effectively equivalent and does not establish an
adaptation advantage. At `3x-4.5x`, online learning is less reliable overall.
Therefore this fixed implementation is **falsified as a demonstrated Walker
rough-terrain adaptation advantage** over the tested envelope. This conclusion
does not negate local online learning or transferred gait execution; it means
their present composition does not produce robust behavioral OOD improvement.

### Causal oracle decomposition

The fixed `3x`, seed `7` online failure was decomposed without changing its
checkpoint, online rates, 65 candidate actions, or uninterrupted trajectory.
Audit-only MuJoCo clones were used to rank candidates and were restored exactly
before every real action. Oracle transitions were never used as learning
targets.

| Ranking arm | Passed | Rough exit | Mean rough reward | Minimum rolling reward | Minimum height |
|---|---:|---:|---:|---:|---:|
| learned T + learned G | no | `2346` | `4.849` | `-0.371` | `0.312` |
| oracle one-step T + learned G | yes | `2051` | `6.192` | `5.216` | `0.979` |
| oracle five-step return | yes | `2125` | `5.781` | `4.856` | `0.979` |

Replacing only candidate transition predictions with real one-step successors
turns the failed run into a strong pass while retaining learned G and the exact
same action set. Therefore, for this case:

```text
candidate action coverage: sufficient
learned G with correct successors: sufficient
learned candidate-wide T: primary blocker
```

The five-step oracle-return pass independently confirms that stabilizing
actions exist inside the current candidate neighborhood. This does not solve
deployment because the oracle is forbidden there; it removes ambiguity about
what must be fixed. Further Walker work should target candidate-wide online
transition prediction, not G, recursive depth, or action radius, unless a new
oracle decomposition shows otherwise.

### Ordinary T-update generalization audit

The existing transition network and its ordinary one-sample local update were
audited on the same fixed `3x`, seed `7` failure. At 28 sampled rough-terrain
states, MuJoCo clones supplied evaluation-only outcomes for all 65 candidates.
A disposable copy of T received exactly one normal update using only the
executed candidate; neither clone outcomes nor the disposable network affected
control or learning.

| Metric | Before update | After one update |
|---|---:|---:|
| executed-action mean MSE | `0.2396` | `0.1978` |
| unexecuted-candidate mean MSE | `0.2430` | `0.2029` |

The executed action improved at `28/28` sampled states. Mean error across the
64 unexecuted candidates also improved at `28/28` states, and every individual
unexecuted candidate improved at every sample (`1.000` mean improved fraction).
Therefore the existing network formulation and local update do generalize in
the required direction across the nearby action set. The remaining failure is
quantitative: one update reduces candidate error by about `16.5%` on average
but leaves it far above the accuracy demonstrated necessary by the oracle-T
pass before the next physical control tick.

### Multiple local T-settling updates

The identical ordinary local T update was then repeated on the same real
transition in disposable audit copies. No replay sample, model, objective, or
controller was added.

| Local T updates | Mean unexecuted-candidate MSE | Candidate fraction improved |
|---:|---:|---:|
| `0` | `0.2430` | n/a |
| `1` | `0.2029` | `1.000` |
| `2` | `0.1713` | `1.000` |
| `4` | `0.1227` | `1.000` |
| `8` | `0.0641` | `1.000` |
| `16` | `0.0197` | `1.000` |
| `32` | `0.0040` | `1.000` |

Sixteen updates were selected before behavioral validation as the first count
to reduce mean candidate error by more than one order of magnitude. With all
other settings fixed:

| Roughness | Frozen pass/reward | One-update online pass/reward | 16-update online pass/reward |
|---:|---:|---:|---:|
| `3x` | `3/3`, `5.933` | `1/3`, `3.768` | `3/3`, `6.215` |
| `4x` | `1/3`, `4.400` | `1/3`, `4.034` | `1/3`, `4.004` |

At `3x`, faster settling removes the online-learning instability across all
three seeds and raises mean reward above frozen control by `0.282`. At `4x`, it
produces one direct frozen-fails/online-succeeds case (seed `17`: reward
`3.574 -> 5.671`, minimum height `0.293 -> 1.033`) but is not consistent across
seeds; the aggregate pass rate remains `1/3`. Thus multiple local updates are
a causal and hardware-relevant improvement, but the current evidence supports
a bounded `3x` result rather than broad rough-terrain superiority.

### Combined unseen-terrain fall-to-gait test

A stricter uninterrupted test combines the held-out `3x` rough track with a
physical torso torque at control step `1500`. The torque is applied through
MuJoCo generalized-force DOF 2 for 20 steps at `-500`; it does not modify the
observation, action, policy, or simulator state. A run passes only if torso
height first falls below `0.8`, a later 200-step window restores the existing
height, angle, and velocity gait criteria, and the Walker finishes the rough
track without a reset.

For seed 7, the frozen engine fell at step `1603`, never recovered, and never
finished the track. With the identical checkpoint, terrain, and perturbation,
the online engine using 32 local T-settling updates per physical transition
fell at step `1521`, recovered at step `1646` (`125` control steps), and
finished the track at step `2308`. Deployment used no replay, autograd,
oracle, remap, reset, or external controller.

This result did not replicate at seed 17: frozen, online-32, and online-64 all
fell without recovery. The evidence therefore establishes that the combined
online mechanism can produce fall-to-gait recovery on unseen terrain, and that
additional local settling can be causally decisive, but not yet that recovery
is reliable across seeds.

#### Seed-17 oracle decomposition

Audit-only cloned MuJoCo physics was used to isolate the seed-17 failure. None
of these oracle outcomes were supplied as learning targets or retained in the
deployable engine.

| Candidate audit | Result |
|---|---:|
| exact one-step ranking, existing 65-action neighborhood | no recovery |
| exact 25-step return after one existing candidate | no recovery |
| exact one-step ranking, `5x` broader candidate radius | no recovery |
| exact 25-step return after one broader candidate | no recovery |
| exact 25-step sustained broader action offsets | no recovery |

Thus seed 17 is not explained by stale learned T/G rankings or by a single
missing nearby action. More local T settling cannot solve this case. Within
the tested action family, the transferred recovery skill lacks a trajectory
out of this landing; the remaining boundary is richer coordinated sequence
inference or broader transferred fall-state competence. This conclusion does
not rule out all possible action sequences.

#### Online sequence acquisition probe

The deployable engine was then given continuously active, error-precision-
scaled sampling over the same 65 local G candidate lanes plus a decaying
recurrent motor-offset state (`0.95` decay). These are fixed neuron-local
dynamics used at every timestep; there is no post-fall mode, rollout planner,
oracle, replay, reset, teacher, or external recovery controller.

On the previously failing seed 17, the engine entered the `3x` rough track,
received the same 20-step `-500` torso torque, fell at step `1515`, recovered
the gait criterion at step `2011` after `496` control steps, and completed the
track at step `2709`. This is a positive online discovery result for an action
sequence outside the deterministic local comparator's demonstrated coverage.

Retention is not yet established. A second identical torque at step `2300`,
at step `3200` after track completion, and at the closest naturally recurring
pre-push body state (normalized RMS distance `0.5409`, step `3937`) all produced
a second fall without recovery. Thus the current mechanism can discover the
seed-17 recovery once, but does not consolidate it into reliably reusable
policy/G behavior. A signed policy-eligibility modulation probe also disrupted
clean gait and was rejected rather than retained as part of the mechanism.

The eligibility rule was then aligned with the actual categorical candidate
selector. Its deterministic audit passes exactly: positive delayed preference
error raises the selected candidate probability and lowers every competitor,
negative error reverses the change, zero error changes nothing, eligibility
sums to zero, and delayed decay is exact. Walker integration at the existing
G learning rate nevertheless failed before the first recovery. Thus the local
credit equation is correct, but this direct coupling changes G rankings enough
to disrupt the recovery-discovery behavior. No coefficient sweep was used.

#### Local two-timescale consolidation gate

A controlled continuous delayed-credit task isolates retention from Walker
physics. The engine must stochastically discover a four-action sequence, reuse
it twelve times, consolidate it using only synapse-local fast weights, slow
weights, eligibility, and confidence, and then survive 256 contradictory
overlapping updates. The transient fast weights are cleared before the final
retention test.

Seeds `1`, `7`, `17`, `42`, and `101` all pass. Discovery required between one
and fifteen encounters. After interference, the unprotected shared-weight
control forgot the sequence on every seed, while the protected slow weights
reproduced it exactly on every seed. This establishes the local consolidation
primitive on the controlled task without replay, an external controller, or a
global weight snapshot. It has not yet established Walker recovery retention;
that is the next integration gate.

The first locked Walker integration did not pass that gate. On seed `17`, the
engine recovered from the step-`1500` push at step `1924` and completed the
rough track, but it did not recover from the identical step-`3200` push. The
local continuous rule emitted `4170` consolidation events and drove maximum
synaptic confidence to approximately `1.0`. It therefore protected broad
ongoing activity instead of isolating the recovery-producing sequence. This
rejects the current Walker mapping; no threshold or coefficient sweep was
performed. The controlled result remains valid, while selective online
identification of the sequence to consolidate remains unsolved in Walker.

An adaptive deterioration-to-rebound event trace then replaced the broad
positive-preference trigger. This reduced consolidation from `4170` events to
`17`, but both push recoveries failed and confidence still reached `0.992`.
A locked pre-push prefix audit located `15` events at steps `198`--`1301`, with
confidence already `0.987` before the first push. Fast/slow preference rebound
therefore segments ordinary gait fluctuations, not the causal recovery event.
This rejects preference rebound alone as the missing temporal boundary; the
result was recorded without threshold tuning.

#### Transition-error context gate

The next audit asked whether the existing transition-error neurons provide a
selective key for context-conditioned recovery memory. Consolidation was
disabled. On the corrected seed-`17` baseline (`G` rate `1e-5`), the first
push recovered at step `2938`; the identical second push did not recover.
Twenty-step signed residual centroids for the two pushes had cosine similarity
`0.768`, repeat distance `0.443`, and a small positive reactivation margin
`0.065`. However, push-versus-pre-push separation ratios were only `0.216` and
`0.257`, because within-window residual variation was much larger than the
centroid shift. The predeclared representation gate therefore failed.

This means the present raw `T` residual contains some repeated-push signal but
is not selective enough to key protected recovery synapses without also
matching normal gait activity. Context-conditioned association was not enabled
after this failed gate, and no representation threshold was tuned.

#### Distributed neural reactivation gate

The architecture contract now permits distributed sequence reactivation only
when content is regenerated by recurrent neuron/synapse dynamics. Addressable
transition storage, replay indexes, samplers, minibatches, and external
reactivation scheduling remain forbidden.

A controlled delayed-credit audit implements that boundary. Live assembly
activity creates recurrent synaptic eligibility; delayed success stabilizes a
recurrent chain; fixed internal neural ticks then autonomously regenerate the
discovered four-action sequence. Each reactivated state/action assembly drives
the same categorical local policy update and branch-local metaplasticity. No
transition tuple or trajectory record is stored or sampled.

Seeds `1`, `7`, `17`, `42`, and `101` all pass. The recurrent chain reproduces
the discovered sequence exactly for twelve cycles. After 256 contradictory
updates and deletion of the fast recurrent weights, the unprotected control
forgets on every seed while the reactivation-consolidated policy retains the
exact sequence. This establishes the distributed-reactivation primitive on the
controlled task. It does not yet establish Walker recovery retention.

Two fixed Walker integrations were then tested with twelve autonomous internal
ticks per physical step. Both use policy hidden-neuron winners as assemblies,
local recurrent association synapses, local assembly-to-action synapses, and
updates to only the existing policy output synapses. No transition records or
sampler are present.

Raw positive-reward modulation preserved pre-push gait but rehearsed post-fall
activity and failed the first recovery. Replacing that modulator with the
existing bootstrapped policy-preference prediction error also preserved the
pre-push rough-terrain gait (`5.86` reward/step, minimum height `1.064`) but
failed the first recovery after the step-`1500` push. It performed `76,500`
internal updates over `81` hidden assemblies without finding a recovery.

Thus distributed reactivation itself is viable, but this coarse Walker mapping
reactivates common hidden-state dynamics rather than the rare successful
recovery trajectory. It is rejected as a Walker retention result. No tick,
learning-rate, or assembly-count sweep was performed.

#### Replay-to-reactivation equivalence proof audit

The historical analysis stated the following exact-equivalence conditions.
For reference transition distribution \(\mu\), neural code \(E\), recurrent
stationary distribution \(\nu\), reference update \(u_\theta\), and local
reactivation update \(\tilde u_\theta\), expected updates are identical when:

```text
u_theta(x) = tilde_u_theta(E(x))       (update sufficiency)
nu = E#mu                              (distribution equivalence)
local PC/fixed-point update error = 0  (transport equivalence)
```

The accompanying deterministic audit obtains exactly zero expected-update
error. Perturbing the recurrent distribution gives measured update mismatch
`0.0186011`, below the derived total-variation bound `0.0341760`; the measured
100-step parameter error is also `0.0186011`, below the propagated bound
`0.0341760`. A deliberately lossy code that aliases transitions requiring
different updates has irreducible error `0.879394`, verifying the necessary
information condition.

This proves the equivalence criterion and mismatch bounds. It does not prove
that the current Walker neural code or recurrent dynamics satisfy them. The
first Walker winner-assembly mapping demonstrably violates update sufficiency;
the next Walker step is therefore a full-pattern sufficient-code audit, not
additional tuning of that rejected representation.

### Reactive-envelope certificate

A certification-only MuJoCo oracle now evaluates all 65 candidate actions at
sampled states without feeding any oracle transition into control or learning.
It measures candidate next-state error, Bellman/EFE residual, selected-action
score gap, and distance to the Walker healthy-state boundary. Fixed provisional
tolerances were set to `0.25`, `1.0`, and `0.25`, respectively.

| Endpoint | Tail reward/step | max transition error | max Bellman residual | max action gap | min margin | Certificate |
|---|---:|---:|---:|---:|---:|---|
| friction scale `0.2` | `6.008` | `0.724` | `2.379` | `0.367` | `0.134` | FAIL |
| actuator scale `0.5` | `5.378` | `2.158` | `12.388` | `0.520` | `0.107` | FAIL |

Both continuous runs remained upright and productive, but both certificates
failed all three error tolerances. Thus the current engine demonstrates
behavioral robustness at these two endpoints, not the promised bounded-error
adaptation guarantee. The finite sampled audit also does not establish uniform
bounds over the continuous state/action envelope.

### Continuous epistemic identification test

The deployment selector was extended with a bounded, continuously active
epistemic term. Each candidate lane compares the prediction of the adapting
transition model with a slowly tracking local transition bank:

\[
b_{\mathrm{epi}}(s,a)=\frac{d(s,a)}{d(s,a)+0.1},\qquad
d=\|T_{\mathrm{fast}}(s,a)-T_{\mathrm{slow}}(s,a)\|_2^2.
\]

The candidate score adds `0.2 * b_epi`; therefore information gain is bounded
and cannot contribute more than `0.2` to a candidate score. Both transition
banks and their tracking operation are local and hardware implementable. There
is no exploration schedule, replay, reset, external controller, or oracle input.
A deterministic audit confirms that disagreement selects the informative
candidate when pragmatic scores tie, while a sufficiently better pragmatic
candidate remains selected.

The fixed test used persistent `0.3` effectiveness on one leg:

| Engine | Failure | Best post-failure window | Stable recovery | Minimum height |
|---|---:|---:|---|---:|
| frozen | step `1048` | `1.457` reward/step | no | `0.027` |
| bounded online + epistemic | step `965` | `1.443` reward/step | no | `0.042` |

The adaptive certificate also failed: maximum transition error `4.093`,
Bellman/EFE residual `10.036`, and action gap `2.112`; the recoverability margin
became negative. Thus this experiment rejects the claim that adding bounded
information-seeking alone produces online recovery. Here it causes earlier
failure because counterfactual model accuracy is insufficient while the agent
is gathering information. No coefficient sweep was used to reinterpret this
negative result.

### Candidate-wide local identification gate

A neuron-local affine residual transition layer was added as the first explicit
test of whether one executed transition can update nearby unexecuted candidate
predictions. Each output neuron owns one coefficient per state/action input and
uses the one-sample normalized-LMS rule

\[
W_{t+1}=W_t+\eta\frac{e_t\phi_t^\top}{\epsilon+\|\phi_t\|^2}.
\]

On a deterministic changed linear system, four persistently exciting executed
actions identified the dynamics while 16 different nearby candidate actions
were withheld. Maximum withheld-candidate error was `1.49e-8` against a fixed
`1e-4` tolerance. This passes the intended local-generalization gate without a
replay buffer or counterfactual training targets.

The identical adapter was then connected to Walker's transition-mediated
candidate selector, with its canonical normalized-LMS rate `1.0` and no sweep.
Under persistent one-leg effectiveness `0.3`:

| Engine | Failure | Transient recovery | Best post-failure window | Stable recovery |
|---|---:|---:|---:|---|
| frozen | `1048` | none | `1.457` | no |
| local affine + online epistemic | `1302` | `1650` | `2.801` | no |

The structured local adapter therefore delayed failure and restored behavior
transiently, but did not retain gait. Its full sampled certificate failed with
maximum transition error `8.561`, Bellman/EFE residual `26.603`, action gap
`5.156`, and a negative recoverability margin. The controlled proof transfers
to linear dynamics, but Walker contact dynamics violate that model class's
candidate-wide error assumption. Stable recovery now requires a nonlinear or
contact-conditioned local model whose candidate-wide identification bound can
be established before another locomotion claim is attempted.

### Contact-conditioned identification test

The affine residual was then replaced by eight sensory-gated local banks using
the current front-foot, back-foot, and non-foot contact bits. This does not
select a controller or behavior: the same local update and the same policy/G
action equation execute every tick, while contact only gates world-model
synapses. A deterministic two-contact switched-system audit passed with
`2.98e-8` maximum withheld-candidate error; deliberately using the wrong
contact bank produced at least `0.135` error.

The fixed Walker test nevertheless failed:

| Engine | Failure | Mean online prediction MSE | Stable recovery |
|---|---:|---:|---|
| frozen | `1048` | n/a | no |
| shared affine residual | `1302` | `0.420` | no |
| contact-conditioned residual | `760` | `0.106` | no |

Contact conditioning improved average executed-transition prediction but made
behavior fail earlier. Its certificate still failed with maximum candidate
transition error `9.587`, Bellman/EFE residual `16.485`, and action gap `2.465`.
Therefore low average executed-action MSE is not sufficient: sparsely visited
contact banks remain poorly calibrated on candidate actions, and G trusts those
counterfactuals before they are identified. No rate or contact-count sweep was
performed after this result.

### Recursive T-conditioned G propagation

The candidate scorer was extended from its original one-step target to a finite
recursive backup:

\[
J_H(s,a)=\sum_{h=0}^{H-1}\gamma^h\hat r_h
+\gamma^H G_{\mathrm{target}}(\hat s_H,\pi(\hat s_H)),
\qquad \hat s_{h+1}=T(\hat s_h,a_h).
\]

A deterministic delayed-consequence audit confirms this is not equivalent to
the old one-step score. One-step scoring tied at `[-1, -1]`; depth two selected
the correct delayed action, and changing only T's action effect reversed that
selection. The recursive G-ranking audit passes.

The fixed Walker test used depth three with the prior shared affine adapter and
no other parameter change. It failed at step `956`, versus `1048` frozen and
`1302` for one-step affine adaptation, with no transient or stable recovery.
The sampled certificate failed at transition error `5.225`, Bellman/EFE
residual `9.667`, and action gap `2.270`. Recursive propagation therefore fixes
the stale delayed-value mechanism in the controlled case, but compounds
inaccurate multi-step world-model predictions in Walker. It does not fix stable
recovery while candidate-wide T error remains unbounded.

The current defensible claim is therefore:

> A replay-acquired Walker gait transfers into a five-role, fixed-point,
> neuron-local inference engine that preserves gait and performs replay-free,
> autograd-free online recovery in one uninterrupted trajectory. Its real
> forward and local-learning operations have exact RTL evidence. Complete
> adaptive-engine integration, antenna-clean physical signoff, fully prone
> recovery, and broad unseen-terrain robustness remain open.

## Current Flow

```text
software behavior/checkpoint
-> five-role .npz artifact
-> scripts/main_flow.py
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
  runs/smoke_test_cartpole/cartpole_five_role_smoke.npz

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
runs/smoke_test_cartpole/cartpole_five_role_smoke.npz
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
python3 scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential
```

Physical role flow:

```bash
python3 scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential --prepare-openlane --openlane-hierarchy roles
```

Physical parent flow:

```bash
python3 scripts/main_flow.py --engine artifact \
  --artifact runs/<artifact_dir>/<artifact>.npz \
  --rtl-style sequential --reuse-role-macros --run-role-parent
```

Humanoid parent fallback:

```bash
python3 scripts/main_flow.py --engine artifact \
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
scripts/inference_engine.py halfcheetah
runs/pc_aif_gait/augmented_algorithm1/verification_summary.json
runs/pc_aif_gait/augmented_algorithm1/raw_verification_runs.tar.gz
```

The superseded HalfCheetah render was pruned during the 2026-09-22 run cleanup.
The tracked verification summary and raw verification bundle above remain the
historical source for this result; it is not part of the current Walker
equivalence evidence set.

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

The superseded augmented-Algorithm-1 Walker render was pruned during the
2026-09-22 run cleanup. The measurements below are retained as a historical
negative/partial result, not as current visual evidence.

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

## Walker2d RL/AIF Transfer and Local Recovery

### Six-pose local fall-to-gait audit (2026-09-21)

The transferred fall-recovery checkpoint was evaluated from the same six
withheld fallen poses under one uninterrupted 2,000-step local-engine rule.
Transition settling used only its current local prediction residual: continue
the ordinary local update until MSE falls below `0.1` of its pre-update value,
with `1-32` internal updates. There is no pose classifier, recovery mode,
reset, replay, autograd, external controller, action remap, or changed reward.

| Initial height / angle | Frozen recovery | Online recovery | Online tail velocity |
|---:|---:|---:|---:|
| `0.52 / -1.20` | step `53` | step `195` | `5.143 m/s` |
| `0.52 / +1.20` | step `703` | step `320` | `5.141 m/s` |
| `0.60 / -1.00` | step `73` | step `235` | `5.051 m/s` |
| `0.60 / +1.00` | **failed** | step `523` | `5.057 m/s` |
| `0.70 / -0.85` | step `158` | step `148` | `5.069 m/s` |
| `0.70 / +0.85` | step `341` | step `521` | `5.043 m/s` |

Frozen candidate inference recovered `5/6`; the online engine recovered
`6/6`. The `0.60 / +1.00` pose is the direct causal online-learning result:
the identical frozen engine remained down, whereas the online engine returned
to the declared gait window and retained gait through the tail window.

This establishes bounded online fall-to-gait adaptation from transferred
competence. It does not establish gait acquisition from neutral weights or
replay-equivalent acquisition inside the local engine.

The same residual-only rule did not generalize to the combined `3x` rough-
terrain plus `-500` torso-push protocol (`0/3` seeds), and passed only `1/3`
at the `4x` rough-terrain boundary. The failure is consistent with executed-
sample overfitting: current-transition residual reduction does not guarantee
candidate-wide model accuracy.

A transition-only geometric historical-gradient average recovered the combined
terrain/fall protocol for `1/3` seeds; applying the same historical-gradient
average to all five adaptive roles recovered `0/3`. These are not replay-
equivalent mechanisms because their stored gradients were computed under old
weights. True replay replacement must reactivate update-sufficient neural
activity and recompute its local updates under current weights.

A fixed additional 500,000-transition continuation of the reference
RL-equivalent AIF learner improved ten-episode clean mean return from `4789.38`
to `5619.22` and deterministic fallen-pose recovery from `3/6` to `4/6`.
However, under the unchanged local-engine tail gait criterion, five poses had
only transient qualifying windows and then drifted above the `0.7-rad` mean
torso-angle bound; the remaining pose never recovered. This continuation is
therefore preserved as a diagnostic and does not replace the accepted 500k
checkpoint.

### Distributed current-weight reactivation (2026-09-21)

The replay-equivalence construction was upgraded from stale gradient memory to
update-sufficient neural activity. A fixed Hadamard population supplies dense
orthogonal neural phases. Each experienced Walker transition is written into a
distributed decoder by the local product of post-synaptic prediction error and
pre-synaptic phase activity. A fixed recurrent oscillator advances phases
autonomously. Reactivated activity is decoded and passed through the **current**
transition, twin-G, and policy networks, so updates are recomputed at current
weights rather than copied from old gradients.

On 32 real Walker transition activities, the construction audit reports:

```text
maximum activity reconstruction error: 5.68e-14
maximum current-weight sample-update error: 2.25e-12
expected five-role update error: 1.14e-13
addressable transition records: no
replay index / sampler: no / no
external content scheduler: no
```

The update vector includes transition, both G networks, and policy. Combined
with the existing RL/AIF and local-PC gradient audits, this is the first exact
real-Walker instantiation of the replay-to-neural-reactivation theorem at the
audited capacity.

```text
runs/rl_aif_equivalence/walker_full_reactivation.walker_full_reactivation_audit.json
```

The same capacity-32 circuit, with one autonomous current-weight reactivation
per physical step and no policy imitation, passes all six withheld fallen
poses. Recovery begins at steps `53`, `389`, `74`, `570`, `326`, and `427`;
tail velocities are `5.058`, `5.048`, `5.070`, `5.078`, `5.070`, and
`5.033 m/s`. The matched frozen engine passes `5/6`; pose `0.60 / +1.00` is
the causal online result.

At the `4x` unseen rough-terrain boundary, distributed reactivation traverses
the complete track in `3/3` seeds and satisfies the stricter uninterrupted-
stability predicate in `2/3`, compared with the previously recorded frozen
`3/3` traversals and `1/3` strict passes. Seed 27 is not a traversal failure:
it becomes severely destabilized (minimum torso height `0.260 m`, minimum
200-step rolling reward `-0.484`) but subsequently resumes locomotion and exits
the rough track at step `2756`. On the combined `3x` terrain plus forced-fall
protocol, the engine recovers seed 7 in `431` steps but fails seeds 17 and 27.
This establishes a bounded OOD stability and recovery advantage, not universal
severe-terrain recovery.

The 32-pattern implementation validates the exact construction and bounded
deployment behavior. It does not yet demonstrate replay-equivalent Walker gait
acquisition from neutral parameters at the reference learner's full replay
capacity.

### Transferred fall-to-gait recovery

The gait-only checkpoint was first evaluated from six deterministic fallen
poses without resets inside a trial. It recovered from two poses and failed
four, so ordinary gait acquisition alone was not counted as get-up recovery.

The replay-based RL/AIF-equivalent acquisition bridge was then continued for
500,000 transitions with an equal mixture of clean and physically forwarded
fallen starts. Transition, twin-\(G\), and policy learning all used the audited
fixed-prediction predictive-coding gradient transport. The resulting five-role
checkpoint retained clean gait across all ten 1,000-step evaluations:

```text
mean return: 4789.38
survival:    10/10
```

On the same six withheld fallen poses, recovery improved from `2/6` to `3/6`.
This is positive but bounded evidence; broad pose-independent get-up behavior
is not solved.

The hardest newly recovered pose was then transferred into the full
replay-free neuron-local simulation. One uninterrupted 2,000-step trajectory
started prone at height `0.52` and torso angle `-1.2 rad`; body height reached
`0.164` before recovery. The engine entered a qualifying 200-step gait window
at step `54` and still passed the final 200-step window:

```text
tail height:              1.076
tail mean absolute angle: 0.586 rad
tail forward velocity:    5.069 m/s
post-fall reset:          none
replay/minibatch/autograd: none / none / none
external recovery control: none
maximum transition parameter change: 4.68e-3
maximum G parameter change:          4.64e-4
maximum policy parameter change:     1.79e-5
```

The `0.7-rad` mean-angle bound is calibrated against the independently measured
clean-gait tail (`0.583 rad`) and remains below Walker2d's `1.0-rad` healthy
bound. Deployment executes encoder, decoder, transition/world model, policy,
and twin-\(G\), with 65 local candidate lanes, online transition and \(G\)
updates, synaptic eligibility, and policy amortization. Acquisition used replay;
deployment and recovery did not.

The independent float32 transfer audit passes a `1e-3` absolute tolerance over
32 random inputs: maximum policy-action error `2.38e-6`, transition error
`3.81e-5`, and temperature-scaled \(G\) error `9.82e-4`. The bound accounts
for float32 reduction-order error amplified by division through the learned
policy temperature; the transferred tensors themselves are unchanged.

```text
runs/rl_aif_equivalence/walker2d_five_role_fall_recovery_seed7_500k.zip
runs/rl_aif_equivalence/walker2d_five_role_fall_recovery_seed7_500k.fall_recovery.json
runs/rl_aif_equivalence/walker2d_local_online_fall_recovery.json
runs/rl_aif_equivalence/walker2d_local_online_fall_recovery_rendered.json
runs/rl_aif_equivalence/walker2d_fall_recovery_transfer_audit.json
runs/demo_videos/online_engine_results/fall_pose_0.mp4 ... fall_pose_5.mp4
```

The replay-based software acquisition bridge trained the five-role Walker2d
engine from neutral initialization for 500,000 transitions. Transition, G, and
policy gradient transport used the numerically audited fixed-prediction local
updates. Five deterministic evaluation episodes all lasted 1,000 steps:

```text
mean return:          4750.81
acceptance threshold: 1500.00
```

The complete encoder, decoder, transition, policy, and twin-G synaptic state
was then transferred into the float32 neuron-local deployment model. Replay,
minibatches, autograd, and optimizer objects were absent after this boundary.
Its five-episode mean return was `4681.59`. This is a transferred deployment
claim, not replay-free gait acquisition from scratch.

The accepted continuous recovery run used `moravec_hardware_augmented` mode:

```text
single reset:                  before step 0
actuator fault:                actuator 0 at 50% strength from step 500 onward
physical push:                 -200 generalized force, steps 2500--2549
failure threshold:             1.5 reward/control-step, 100-step rolling mean
measured failure:              step 2569
stable recovery:               step 2846
tail reward/control-step:      5.1645
post-damage reset:             none
replay/minibatch/autograd:     none
```

The deployed mechanism used 65 fixed parallel action lanes, online G scoring,
a fixed argmax reduction, prediction-error-controlled candidate radius, local
transition updates, per-synapse G eligibility, online policy amortization, a
slow local target-G state, and continuously decaying success metaplasticity.
The matched fixed-policy control failed at step 2570, never recovered, and
ended at `-0.1604` reward/control-step. Its superseded render was pruned during
the 2026-09-22 cleanup; the numerical result remains in the compact JSON
evidence listed above.

Persistent stand-up recovery after the body has entered a fully prone basin is
still not solved. The accepted result demonstrates persistent actuator-fault
compensation plus recovery from a sustained physical displacement while that
fault remains active.

### Q4.10 hardware transfer

Directly rounding the float32 actor to Q4.10 was not behaviorally acceptable:
only two of five evaluation episodes survived. Quantization-aware transfer,
using the accepted float32 actor as the target and applying Q4.10 rounding and
clipping at every policy layer, passed all ten fresh 1,000-step episodes:

```text
mean return: 4798.80
survival:    10/10 episodes
threshold:   1500.00
```

The first reported Q4.10 recovery-preservation result was invalid: the saved
actor keys lacked the checkpoint's `actor.` prefix, so the override did not
replace the deployed actor. The exporter and deployment loader now verify the
mapping; exported policy weights match the selected QAT actor with zero error.

An exact wide-accumulator local-MAC QAT actor passes the clean behavioral gate:

```text
bit-true mean return: 4757.42
survival:             10/10 episodes
threshold:            1500.00
```

A second calibration including states from the accepted recovery trajectory
also passes clean hardware arithmetic (`4792.47`, 10/10), but does not preserve
stable recovery. It fails at step 2591, crosses the threshold transiently at
step 2757, then falls and ends at `-0.0045` reward/control-step. Therefore
Q4.10 clean gait is accepted; Q4.10 stable perturbation recovery is not.

The accepted recovery-preserving numeric path is Q7.16 (24-bit signed). It was
trained against the exact wide local-MAC forward arithmetic, without recovery
states or a damaged-policy teacher. Independent bit-true evaluation and the
continuous recovery protocol pass:

```text
clean mean return:       4808.93
clean survival:          10/10 episodes
failure step:            2593
stable recovery step:    2638
tail reward/control-step: 5.1838
```

This result uses the same candidate lanes, local transition/G updates,
eligibility, policy amortization, fault, and physical push as the float32
accepted run. The precision increase is an explicit local hardware cost, not a
behavioral mechanism. Its zero-error exported actor mapping is stored in:

```text
runs/rl_aif_equivalence/walker2d_local_recovery_hardware_q8_16.npz
```

The currently exported five-role artifact is:

```text
runs/rl_aif_equivalence/walker2d_local_recovery_hardware_q4_10.npz
```

The dense five-role RTL generated from this artifact includes a synthesizable
Q4.10 tanh lookup and passes Verilator elaboration. This closes the clean-policy
numeric-format gate only; stable recovery requires a higher or mixed-precision
local path and new behavioral verification.

The first physical Walker-role audit exposed and corrected two generator
errors: identity matrices had been exported as dense 17x17 graphs, and unused
per-neuron parameters forced Yosys to specialize a separate arithmetic core
for every neuron. After correction, encoder/decoder manifests contain 17
active identity edges rather than 289. The corrected encoder completed the
sky130 OpenLane flow with zero routing, antenna, setup, hold, slew, fanout, or
capacitance violations, and produced GDS. Its measured implementation is still
far too large to extrapolate directly to the dense roles:

```text
die area:          38.5 mm^2
placed cells:      501,040
suggested clock:   9.901 ns (101 MHz)
OpenLane runtime:  7m51s
```

This is accepted as a role-level physical-flow proof and rejected as the final
full-engine physical architecture. The current fully unrolled arithmetic must
be reduced before transition, policy, and twin-G hardening; otherwise physical
scaling would be misleading. Preserved signoff files are under:

```text
runs/walker2d_local_recovery_qat_engine_flow/physical/encoder/
```

The replacement local fan-in primitive is now implemented and verified. Each
neuron lane owns its weight bank, bias, and accumulator; all neuron lanes run
concurrently while a shared slot index advances through local fan-in. The
three-neuron/four-input unit test passed bit-for-bit against an independent
Python Q4.10 calculation. Its accumulator retains the complete dot product and
quantizes once at the neuron output. Generic Yosys synthesis of the initial
version reported `6,865` primitive cells for three lanes, with exactly three
14x14 multiply paths rather than one multiplier per edge. This establishes the
required scaling primitive but is not yet a complete role or five-role engine
result.

The primitive is now parameterized and passes the same independent RTL test at
the accepted 24-bit Q7.16 format. Generic synthesis reports `17,266` primitive
cells for three 24-bit lanes. Artifact manifest generation now reads the
declared numeric contract; the accepted policy manifest records `q7_16`, 24
total bits, 16 fractional bits, and no longer silently requantizes to Q4.10.

The accepted Walker actor has also been instantiated as its real three-layer
neuron-local RTL network. For an actual `Walker2d-v5` observation, Verilator
matches an independent wide-MAC Q7.16 reference for all six logits and all six
post-`tanh` actuator commands. The checked flow is under:

```text
runs/walker2d_local_policy_q7_16_flow/
```

A Q7.16 synapse-local learning cell now stores its own weight, eligibility
trace, slow target weight, and high-precision update residue. It passes exact
tests for eligibility decay, scalar-modulated plasticity, Polyak target
movement, and accumulation of ten sub-LSB `1e-5` updates. The higher-precision
residue is required because the accepted online learning rates are smaller
than one Q7.16 weight unit. The checked flow is under:

```text
runs/walker2d_local_learning_q7_16_flow/
```

These results verify the action datapath and the individual plastic-synapse
primitive. They do **not** yet verify network-wide transition, twin-G, and
policy update parity in RTL, a bit-true continuous recovery rollout driven by
those RTL updates, or physical signoff of the complete local engine.

An authoritative post-failure update vector was captured at control step
`2600` from a fresh reproduction of the accepted uninterrupted run. That run
again failed at step `2593`, reached stable recovery at step `2638`, and ended
at `5.1838` reward/control-step. Independent replay covers transition learning,
both G networks, both slow target-G banks, all G and policy eligibility traces,
65-lane candidate scoring, and final policy imitation. All 67 compared states
match the recorded post-update state exactly (`maximum_error = 0`). The compact
evidence is:

```text
runs/rl_aif_equivalence/walker2d_local_update_step2600.npz
runs/rl_aif_equivalence/walker2d_local_update_step2600_audit.json
```

This proves the complete float local-update specification is deterministic and
captured at the actual recovery boundary. It is now the oracle for Q7.16
network-wide and RTL update parity; it does not by itself prove those remaining
fixed-point/RTL gates.

### Accepted mixed-fixed continuous recovery

The complete hardware-shaped fixed-point simulator now passes the same
uninterrupted 6000-step protocol. A conversion bug that quantized already
integer transition and policy targets a second time was found and removed
before acceptance. The accepted heterogeneous numeric contract is:

```text
policy weights/activations:       Q7.16 (24 bit)
transition/G weights/activations: Q11.20 (32 bit)
local error/eligibility state:    Q19.20 (40 bit)
per-synapse update accumulator:   48 bit
learning-rate input:              Q30
```

The role widths are local tile properties. Role-boundary values are explicitly
converted; no behavioral controller, replay, reset, action remap, or fallback
path is introduced. The accepted result is:

```text
steps:                            6000
clean reward/control-step:        4.6240
immediate damaged reward/step:    5.0666
minimum post-damage rolling:     -1.1297
failure step:                     2576
stable recovery step:             2693
recovery interval:                117 control steps
tail reward/control-step:         4.9378
single reset:                     yes
deployment replay/autograd:       no / no
```

The authoritative result is:

```text
runs/rl_aif_equivalence/walker2d_local_online_recovery_mixed_q7_16_q11_20.json
```

This closes hardware-shaped fixed-point behavioral recovery in software. It
does not yet close integrated transition/twin-G/policy RTL update parity or
complete-engine physical signoff.

The corresponding transition/G plastic-synapse RTL now implements Q11.20
weights and modulation, Q19.20 eligibility/error state, a 48-bit local update
accumulator, and Q30 learning/target rates. Independent Verilator tests pass
for trace decay, modulated clipping, weight and target updates, and accumulation
of ten `1e-5` sub-LSB updates. The generated source is under:

```text
runs/walker2d_mixed_learning_q11_20_flow/
```

Generic Yosys synthesis succeeds and reports:

```text
primitive logic cells: 48,265
flip-flops:                136
```

This proves synthesizability but also rejects a naïve arithmetic unit per dense
synapse. The integration architecture must retain local synaptic state while
sharing the multiplier/update datapath within each neuron lane, matching the
existing one-MAC-per-neuron forward architecture.

The actual transferred transition and both actual G networks are now
instantiated as Q11.20 neuron-local RTL roles. At captured post-failure step
`2600`, they consume the real 23-element state/action vector and match an
independent fixed-point oracle bit-for-bit for all 17 transition outputs and
both scalar G outputs. This test loads the real transferred weights rather than
using a reduced toy network. The passing flow is:

```text
runs/walker2d_mixed_roles_q11_20_flow/
```

Together with the existing bit-exact Q7.16 policy test, every forward role used
by action selection and online recovery now has real-network RTL parity. The
remaining RTL gate is wiring the local error/gradient phases and synaptic
updates across those full roles, then comparing complete post-update state.

## Cleanup Policy

Keep:

```text
scripts/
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
### Captured mixed-precision synapse RTL parity

The Q11.20/Q19.20 local-learning RTL was tested against an actual synapse from
the accepted Walker2d recovery trajectory at control step 2600. The test loads
the captured weight accumulator, slow target-weight accumulator, eligibility
trace, local gradient, TD/preference error, and plasticity scale, then performs
one hardware update. Verilator reproduces the software engine's post-update
weight accumulator, target accumulator, and eligibility trace exactly. This is
an exact captured-update result, not a synthetic arithmetic-only test. The
generated RTL and testbench are in
`runs/walker2d_mixed_learning_q11_20_flow/`.

The same captured-vector test was applied exhaustively to all 5,888 synapses
in the first 256-by-23 layer of `G0`. Every post-update weight accumulator,
eligibility trace, and slow target-weight accumulator matched exactly in
Verilator. This establishes complete captured-layer arithmetic coverage. It
does not yet establish the area or timing of the integrated local state array
and shared per-neuron update lanes; that structural RTL is the next hardware
boundary.

The structural neuron tile has now also been implemented and verified. Each
tile owns 23 weight accumulators, 23 slow target accumulators, and 23
eligibility traces, while sharing one update datapath only across that neuron's
own fan-in. Reusing the same tile over all 256 captured neuron rows reproduces
all 5,888 updates exactly in Verilator. Generic Yosys synthesis succeeds with
3,272 flip-flops and 105,730 primitive cells for one 23-input neuron tile. This
is substantially smaller than placing a complete arithmetic datapath at every
synapse, while preserving neuron-local state and requiring no central replay
memory.

## From-neutral Walker gait acquisition in the local engine

The transformed local inference engine acquired a sustained `Walker2d-v5`
gait from neutral network initialization. No policy or learning checkpoint was
loaded. The acquisition loop used autonomous phase-coded neural reactivation,
fixed-prediction predictive-coding gradients for the transition and twin-G
networks, and local policy gradients. It did not use an addressable replay
buffer, replay sampler, external RL controller, or autograd/backpropagation.
Environment episodes reset after terminal physical states, but the engine,
optimizer state, and neural reactivation state remained continuous.

```text
seed:                         7
environment steps:           100,000
local update ticks:           99,001
elapsed GPU simulation time:  459.25 s
deterministic evaluations:    5 / 5 full 1,000-step rollouts
evaluation returns:           2166.39, 2174.34, 2171.41, 2191.93, 2176.52
mean evaluation return:       2176.12
gait acceptance threshold:    1500.00
result:                       PASS
```

The accepted artifacts are:

```text
runs/rl_aif_equivalence/local_neutral_walker_seed7_100k.json
runs/rl_aif_equivalence/local_neutral_walker_seed7_100k.zip
runs/demo_videos/walker2d_local_engine_from_neutral.mp4
runs/demo_videos/walker2d_local_engine_acquisition_start_to_finish.mp4
```

The rendered deterministic rollout lasts all 1,000 control steps and scores
2162.25 without deployment replay, optimization, or autograd. The behavior is
a sustained but crouched gait; the result establishes gait acquisition and
retention, not human-like gait quality. This closes the previously missing
behavioral validation of the finite-capacity replay-to-neural-reactivation
equivalence for Walker. It does not yet establish from-neutral acquisition in
integrated RTL, seed robustness, or the corresponding Humanoid result.

The acquisition video evaluates chronological snapshots at neutral
initialization and every 10,000 environment steps through 100,000. Every stage
uses the same evaluation seed and is visibly labeled. The instrumented rerun
reproduced the accepted learning curve and all five final evaluation returns
exactly; snapshots are read-only instrumentation and do not affect learning.
Stage boundaries are explicit evaluation resets, not a stitched continuous
training trajectory.

### Native predictive-coding WUP gate

The from-neutral acquisition path was rerun with Adam removed from all
transition, twin-G, and policy weight updates. Settled local gradients were
applied directly with the RTL-native rule

```text
w <- clip(w - alpha * local_gradient, -20, 20)
```

The transition and policy gradient/update audits remained passing. With one
shared `alpha=3e-4`, the 100,000-step run learned limited locomotion but failed
the gait gate (`442.10` mean return). Role-specific fixed PC rates
(`model=0.01`, `G=0.001`, `policy=0.001`) improved the 100,000-step mean to
`1173.97`, with evaluation lengths of `746--947` steps, but still failed the
`1500`/full-episode gate. Extending the same uninterrupted learning equations
to 200,000 steps did not consolidate the behavior: mean return was `521.00`
with `262--273`-step episodes.

Accepted conclusion: direct native PC WUP learns meaningful Walker behavior
without Adam or optimizer state, but does not yet preserve the previously
accepted gait quality and retention. This path is therefore not promoted to
integrated RTL/GDS until the software gait gate passes.

A stateless neuron-local RMS precision normalization was also tested at
100,000 steps to determine whether the missing behavior was explained by
gradient scale alone. It remained stable but failed (`457.16` mean return,
`269--307`-step evaluations), so that experimental branch was removed rather
than retained as another acquisition mechanism.

Focused optimizer-factor diagnostics then separated temporal integration from
per-synapse scaling while leaving the PC gradients and training stream fixed.
At 30,000 steps, local RMS precision alone reached `422.88`. Local momentum
reached `834.10` and completed two of three 1,000-step evaluations, identifying
temporal integration as useful. It did not retain that advantage at 100,000
steps (`542.51` mean; `273--302` steps). Thus neither raw WUP, RMS precision
alone, nor momentum alone reproduces the accepted Adam-backed gait. The
remaining observed difference is the combined first-moment and second-moment
conditioning used by Adam; PC gradient transport itself remains passing.

### Synapse-local adaptive PC update

The combined update was then implemented directly as synapse-owned state,
without invoking a PyTorch optimizer for learning:

```text
g_ij <- local PC gradient
m_ij <- beta1*m_ij + (1-beta1)*g_ij
v_ij <- beta2*v_ij + (1-beta2)*g_ij*g_ij
w_ij <- w_ij - alpha*(m_ij/(1-beta1^t))/(sqrt(v_ij/(1-beta2^t))+epsilon)
```

Using PyTorch's exact floating-point operation order, a 64-update audit reports
zero error for weights, first moments, and second moments against PyTorch Adam.
The learning state is therefore fully local (`w,m,v,t`) even though the update
is mathematically Adam-equivalent; predictive coding still supplies every
gradient.

The first exact CPU Walker run did not pass the behavioral gate (`804.11` mean
return, `327--358` steps). This does not contradict update equivalence: the
accepted `2176.12` trajectory was acquired on CUDA, and exploratory RL diverges
under device-level floating-point differences. A same-device CUDA rerun is
still required before promoting this adaptive update into the complete RTL/GDS
behavior claim.

```text
runs/rl_aif_equivalence/local_neutral_walker_synapse_local_adaptive_pc_exact_seed7_100k.json
```

The corresponding fixed-point adaptive-PC synapse primitive is now generated
by the existing hardware flow:

```text
python scripts/main_flow.py --adaptive-pc-synapse-only
```

The Q20 primitive stores local `w`, first moment `m`, second moment `v`, and
both bias-correction powers. It implements fixed-point moment updates, bias
correction, integer square root, normalization, and weight integration. A
Verilator test matches an independent Python integer reference exactly for six
consecutive positive and negative gradients: **PASS**.

The same primitive is now integrated into a neuron-owned four-synapse bank.
Its Verilator test applies three update rounds to all four local synapses and
matches the independent integer reference for every stored `w`, `m`, `v`, and
bias-correction power: **PASS**.

Five independent neuron banks are then instantiated behind fixed role routing
for encoder, decoder, transition/world model, policy, and `G`. Each role
receives its own gradient and retains its own adaptive state. The five-role
Verilator test matches the independent reference for every role and confirms
that role updates remain isolated: **PASS**.

The update fabric was next expanded to the real Walker acquisition topology.
It contains 294,787 parameter states: 306 encoder, 306 decoder, 76,305
transition, 73,484 policy (including mean and log-standard-deviation heads),
and 144,386 across twin `G` networks. An exhaustive Verilator sweep updates
and checks every fixed-point `w`, `m`, `v`, and bias-correction state against
the independent integer reference: **PASS**.

A real first learning update was then captured from the from-neutral local
engine. The capture contains fixed-prediction predictive-coding gradients for
all 294,175 learned transition, policy, and twin-`G` parameters; encoder and
decoder are the deployed fixed identity roles. After Q20 quantization, RTL
matches the independent fixed-point update for every parameter state:
**PASS**.

The forward and learning paths were then joined through shared role-owned
weight memories. Four real-dimension role tests execute the following without
reloading weights between phases:

```text
fixed-point forward inference
-> captured predictive-coding gradient update over every role parameter
-> fixed-point forward inference using the modified weights
```

Transition (`76,305` parameters), policy mean path (`71,942` parameters),
`G_0` (`72,193` parameters), and `G_1` (`72,193` parameters) all match an
independent integer prediction/update/prediction reference: **PASS**. The
policy's additional `1,542` log-standard-deviation parameters are included in
the exhaustive adaptive-state audit above; they are not part of deterministic
action inference. Encoder and decoder remain exact fixed identity roles.

```text
python scripts/main_flow.py \
  --adaptive-pc-full-engine-only \
  --adaptive-pc-update-capture \
  runs/adaptive_pc_full_engine_flow/real_pc_update_1.npz

python scripts/main_flow.py \
  --adaptive-pc-all-role-ticks-only \
  --adaptive-pc-update-capture \
  runs/adaptive_pc_full_engine_flow/real_pc_update_1.npz
```

This establishes fixed-point software/RTL parity from one adaptive synapse
through neuron-owned banks, the real-dimension five-role state fabric, one real
full-width PC learning update, and shared-state consecutive inference ticks for
every learned behavioral role. It does not yet establish the final single-top
role scheduler, on-RTL PC-gradient generation for a long trajectory, synthesis
quality, or complete-engine GDS.

```text
runs/rl_aif_equivalence/local_neutral_walker_pc_wup_seed7_100k.json
runs/rl_aif_equivalence/local_neutral_walker_native_pc_role_alpha_seed7_100k.json
runs/rl_aif_equivalence/local_neutral_walker_native_pc_role_alpha_seed7_200k.json
```

## Golden Walker hardware-behavior audit

The same-device CUDA rerun of the synapse-local Adam-equivalent acquisition was
completed at 100,000 environment steps:

```text
runs/rl_aif_equivalence/local_neutral_walker_synapse_local_adaptive_pc_exact_cuda_seed7_100k.json
mean return: 1327.87
acceptance threshold: 1500.00
full 1000-step evaluations: 0 / 5
result: FAIL
```

This result rules out CPU execution as the sole explanation for the earlier
failed local-update run. The isolated local Adam update remains exactly matched
to PyTorch Adam; stability of the coupled transition/G/policy acquisition is
not yet sufficient for the golden deployment artifact.

`scripts/main_flow.py --audit-artifact-only` now enforces the artifact-side gates.
It rejects the strong transferred Walker artifact because three transition
values saturate Q4.10, its masks are dense/undeclared, and its deployment and
continuous-recovery contracts are incomplete. It accepts the sparse h64
artifact's five-role arrays, Q4.10 range, and degree-4 masks, but rejects it as
golden because source provenance and the continuous behavioral contract are
missing. See the final acceptance gates in `PROJECT_GUIDE.md`.

The sparse Walker deployment path was subsequently connected and checked using
`walker2d_recovered_local_d8_online_ops.npz`. Correcting observation preprocessing
raised one held-out rollout from `72.63` to `832.43`; direct checkpoint/artifact
action comparison is within `1.7e-7`. Five deployment seeds returned `1069.24`,
`895.67`, `862.73`, `519.05`, and `447.41`, all above the historical `300` gate.

The generic Q4.10 equivalence test also exposed a negative-product rounding
mismatch in the testbench generator now integrated into `main_flow.py`. After
matching the RTL's symmetric signed rounding,
all five reference roles, all five local-core roles, every role-to-role compare,
and the full five-role engine compare passed for the same sparse artifact.
## 2026-09-23: Continuous Artifact-Driven Online Adaptation

The Walker2d artifact runner now performs one uninterrupted Gym rollout with
fixed policy/value roles and plastic encoder/decoder/transition roles.  Each
learning pulse uses only the current transition, persistent role state, and the
edge-local predictive-coding rule emitted by the RTL.  There is no replay,
minibatch, autograd, optimizer, reset at perturbation, or external controller.

Hardware-facing run:

```text
source artifact: walker2d_recovered_local_d8_online_ops.npz
seed: 2007
actuator scale: 1.0 -> 0.8 at step 100, no reset
numeric path: Q4.10
PC settle ticks: 4
learning pulse: every 8 environment transitions
alpha: 1/1024
gamma: 52/1024
steps survived: 262
return: 676.28
batch size / memory size: 1 / 1
PC-energy-improving learning pulses: 100%
reconstruction-improving learning pulses: 100%
```

All three plastic roles changed.  Policy and value/G remained fixed.  The
adapted artifact is:

```text
runs/golden_walker_integration/walker2d_continuous_adapted_q4_10.npz
```

That exact artifact passed reference-role, local-core-role, learning, direct
role comparison, and full five-role engine Verilator checks under:

```text
runs/golden_walker_integration/adapted_rtl_flow/
```

The apparent transition regression was a metric error: latent-coordinate MSE
is not invariant while the encoder itself is plastic.  The deployed world-model
metric is decoded predicted-next-state MSE.  A frozen/adaptive paired run over
seeds 2007-2011 produced:

```text
frozen decoded next-state MSE:  1.4864477013
adaptive decoded next-state MSE: 1.4759764548
mean delta:                     -0.0104712465
seeds improved:                 5/5
PC-energy-improving pulses:     100%
decoded-state-improving pulses: 99.4%
```

The old artifact's single global degree was also inaccurate.  Its actual masks
are valid centered local-neighbor masks with per-role degrees: encoder 4,
decoder 4, transition 4, policy 8, and value 4.  The adapted artifact now stores
that exact contract plus preprocessing, action mapping, online update controls,
five-seed continuous evidence, and source provenance.  Independent audit:

```text
five roles PASS
array schema PASS
Q4.10 range PASS
locality contract PASS
deployment contract PASS
continuous recovery contract PASS
source provenance PASS
golden_artifact_ready true
```

The remaining boundary is behavioral: policy/value are fixed, so this result
proves online sensor/world-model adaptation and perturbation survival, not
policy relearning after skill failure.

## 2026-09-23: Walker Local-Core Physical Boundary

The exact adapted artifact's policy role was used to test the explicit local
synapse and neuron RTL. Verilator passed fixed-policy role equivalence and
plastic-encoder learning equivalence. Each active edge owns its weight,
forward/backward contributions, and local update; each neuron owns its state
and prediction-error update.

Three bounded OpenLane attempts established the physical boundary:

```text
inline edge arithmetic:        synthesis expansion / timeout
register-backed local weights: synthesis remained too large
kept synapse/neuron hierarchy: first synthesis completed hierarchically,
                               final OpenLane flatten was killed
policy scale:                  151 neurons, 1476 local edges
pre-flatten primitive cells:   about 11.3 million
```

This is not a behavioral or RTL-equivalence failure. Ordinary RTL hierarchy
does not preserve physical locality because OpenLane flattens it before
placement. The next implementation is reusable hardened local synapse/neuron
macros, stamped into role wrappers, followed by five-role parent composition.
Do not repeat flat or hierarchy-only role synthesis for this artifact.

The follow-up concrete-macro experiment successfully routed all four policy
compute variants:

```text
synapse act0: GDS PASS, 8371 synthesized cells, 0 route violations
synapse act1: GDS PASS, 8180 synthesized cells, 0 route violations
neuron act0:  GDS PASS, 3160 synthesized cells, 0 route violations
neuron act1:  GDS PASS, 3094 synthesized cells, 0 route violations
```

This proves that the hard-macro mechanism works, but it rules out one generic
multiplier-rich macro per edge: the Walker policy has 1476 edges, so that
composition would be physically enormous. The next local architecture is one
fanin compute core per neuron. Each neuron retains only its local weights and
scans only its degree-4/8 neighborhood; there is no global state bank or shared
network scanner. This preserves local learning while amortizing arithmetic
within each physical neuron.

Compact GDS and metrics evidence is retained in:

```text
runs/golden_walker_integration/local_compute_macro_proof.tar.gz
```

## Canonical Complete Adaptive Artifact (2026-09-24)

The fixed-policy/fixed-G Q4.10 artifact above is retained as a predictive-model
diagnostic, not as the complete Moravec-regime endpoint. The canonical handoff
is now:

```text
runs/golden_walker_integration/walker2d_complete_adaptive_engine.npz
```

It contains all five roles and the captured mixed-precision local state for
transition, twin G, slow target G, eligibility traces, per-synapse
accumulators, and policy updates. Its matched fallen-pose protocol starts from
height `0.60 m`, torso angle `+1.00 rad`, and seed `37`, with no post-fall
reset, replay, minibatch, autograd, action remap, or external controller.

```text
online recovery step:            375
matched frozen recovery step:   1510
recovery-time advantage:        4.03x
online transition max delta:    0.0330709
online G max delta:             0.00589740
online policy max delta:        0.00130767
frozen deltas:                  0 / 0 / 0
online tail forward velocity:   4.574 m/s
```

The integrated `main_flow.py` artifact audit passes the five-role, array-schema,
quantization-range, locality, deployment, continuous-recovery, and provenance
gates. The generated real-dimension five-role adaptive RTL store passes
Verilator across `294,787` adaptive states. This closes the previous metadata
and handoff discrepancy; full trajectory-equivalent RTL and post-layout replay
remain later gates.

## Physical-Neuron Walker RTL Composition (2026-09-26)

The canonical G network has now crossed the reference/locality boundary. Its
`23 -> 256 -> 256 -> 1` topology is emitted as `513` distinct physical-neuron
instances. Every neuron exclusively owns its fan-in weights, bias, eligibility
traces, slow target weights, activation/error state, serial local MAC, and
update lane. Only phase and edge-slot indices are coordinated.

Exact captured-update regressions pass for all three constituent layers:

```text
layer 0: 256 physical neurons,  6,144 locally owned synapses  PASS
layer 1: 256 physical neurons, 65,792 locally owned synapses  PASS
layer 2:   1 physical neuron,     257 locally owned synapses  PASS
```

The composed G0 role also passes across all `72,193` persistent states. The
audit covers forward values, full reverse-edge error accumulation with the
canonical sum-then-round point and ReLU derivative, eligibility evolution,
fast-weight updates, slow-target updates, canonical-address-to-neuron ownership,
and target-G evaluation. Verilator elaborated the complete role in `141.35 s`
and ran the exhaustive state audit in `262.91 s`. These are host simulation
times, not projected ASIC tick latency.

The transition and policy roles now pass the same physical-neuron boundary:

```text
transition: 23 -> 256 -> 256 -> 17
            529 physical neurons / 76,305 synapses   PASS
policy:     17 -> 256 -> 256 -> 6
            518 physical neurons / 71,942 synapses   PASS
```

The transition audit covers all 17 predictions and every post-update weight.
The policy audit covers Q16 forward/tanh computation, local tanh derivatives,
the policy eligibility phase, the direct-imitation phase, eligibility
preservation during imitation, and all `71,942` final states. The exhaustive
host simulations took `291.79 s` for transition and `430.36 s` for both policy
phases. These are Verilator audit times, not hardware latency.

Thus all three distinct adaptive role types now have exact physical-neuron RTL
parity. The second G instance uses the same verified structure.

The remaining fixed and action-selection structures also pass their isolated
physical regressions:

```text
identity encoder/decoder: 34 named neurons / 17 identity edges       PASS
candidate input bank:      65 x 23 named input-neuron registers      PASS
candidate evaluation:      all 65 candidates through one physical G PASS
```

The integrated adaptive engine also elaborates successfully with the physical
transition, policy, twin-G, candidate, selector, and control modules. Native
Verilator serialization now captures the exact post-configuration state after
serially loading approximately `288,000` persistent states. Restoring that
checkpoint and executing one complete sensor-to-action/update tick passes
exactly: all six actuator commands and the selected candidate match the
canonical adaptive artifact.

```text
integrated physical-engine build:                  PASS
native post-configuration checkpoint:              PASS
complete physical sensor-to-action/update tick:     PASS
six actuator outputs and selected candidate:        exact
checkpoint restore plus one tick, host wall time:   430.80 s
host CPU utilization / peak RSS:                    713% / 88,788 KiB
```

The `430.80 s` result is Verilator host-simulation cost, not projected ASIC
latency. It shows that serialization removes repeated configuration loading but
does not remove the cost of reevaluating the fully explicit physical design.
At that rate a naive serial 3,000-tick host regression would take about 15 days.
Hash-bound overlapping checkpoint windows are therefore required for routine
differential regression. The isolated exhaustive role audits above remain
valid, but full five-role 3,000-tick parity and physical signoff remain open and
must pass before making the complete-GDS claim.

## Final Five-Role Top and Synthesis Feasibility (2026-09-26)

The passing physical identity roles are now integrated into the adaptive top.
One encoder neuron per sensor owns both artifact-defined Q7.16 and Q11.20
representations; one decoder neuron per sensor reconstructs the Q11.20 output.
This avoids deriving one quantization from the other (which is not bit exact)
and removes the previous direct decoder bypass. The complete 17-module
five-role hierarchy passes Verilator lint and elaboration.

A hierarchy-preserving Yosys 0.30 feasibility synthesis then completed:

```text
generic cells:             6,152,128
multipliers:                  10,460
equality comparators:       1,211,556
multiplexers:               2,223,664
inferred synaptic memories:         0
peak synthesis memory:       2.75 GiB
```

This is a structural feasibility result, not mapped area, timing, or power.
It identifies one dominant physical blocker: expressing every synapse as an
independent state module forces global-address comparisons and large mux trees
instead of local memory inference. The next physical representation must pack
each neuron's exclusively owned fan-in state into neuron-local arrays/SRAM while
retaining the same serial MAC/update order, widths, rounding, and externally
visible state transition. This is a storage/decode transformation only; it may
not change the learned artifact, graph topology, or update equations.

That storage/decode transformation is now implemented. Each physical neuron
owns local weight, target-weight, and eligibility arrays and retains its single
serial update lane. A second hierarchy-preserving synthesis completed with:

```text
generic cells:               661,559   (9.3x fewer)
multipliers:                  10,460   (unchanged)
equality comparators:         52,438
multiplexers:                245,715
neuron-local memories:         8,305   ($mem_v2)
peak synthesis memory:      2.58 GiB
```

This establishes memory inference and removes the dominant global-address
decode explosion. Exhaustive role regressions pass exactly for the packed
representation:

```text
transition: 76,305 persistent states                         PASS
policy:     71,942 persistent states, policy + imitation    PASS
G0:         72,193 persistent states                         PASS
```

These checks cover forward results and all final weight, target-weight, and
eligibility states, so the storage transformation preserves the canonical
role computations and updates. It does not yet establish full-engine
long-trajectory parity, mapped SRAM macros, final area, timing, or power.

The packed roles are also integrated into the complete physical five-role
engine. Its first end-to-end attempt exposed invalid start-pulse clock gating:
the role clock stopped while the role FSM was still busy. Replacing this with
phase-aware gating keeps each role clock active through its complete local
transaction and wait states. With that correction, the engine passes two
consecutive complete sensor-to-action ticks exactly. The second tick includes
online transition, twin-G/target-G, eligibility, policy, and imitation updates.

```text
packed physical engine boot/configuration: PASS
complete tick 0 action/candidate parity:    PASS
complete tick 1 action/candidate parity:    PASS
phase-aware role clock progression:         PASS
```

This is bounded end-to-end integration parity, not yet a 3,000-tick physical
regression. The trajectory artifact contains only initial and final adaptive
states, so arbitrary late physical windows cannot honestly be initialized
without first generating hash-bound intermediate state snapshots.

### Local-memory physical boundary

The packed RTL currently contains approximately `6.97 MiB` of neuron-owned
input, weight, target-weight, and eligibility state. Removing target and
eligibility arrays from roles that do not use them reduces the theoretical
state requirement to approximately `5.47 MiB` without changing behavior.

That specialization is now implemented and physically visible to synthesis.
Transition neurons retain only inputs and weights; policy neurons retain
inputs, weights, and eligibility; G neurons retain all four state classes.
The same exhaustive role regressions above still pass. A hierarchy-preserving
Yosys run changed the packed design as follows:

```text
                              before       specialized
generic cells:               661,559          645,779
neuron-local memories:         8,305            6,729
multiplexers:                245,715          231,498
multipliers:                  10,460           10,460
```

The unchanged multiplier count and exact role parity confirm that this removes
unused persistent state without changing arithmetic or learning behavior.

The exact shared neuron update lane has also completed synthesis, placement,
clock-tree synthesis, global routing, and detailed routing in Sky130. Detailed
routing reports zero DRC violations, and both Magic and KLayout GDS were
emitted with zero XOR differences. Its synthesized standard-cell area is
`221,303.50 um^2`. The run was interrupted during the remaining extraction/LVS
sequence, so this is routed-GDS evidence rather than clean final signoff. It is
the arithmetic portion of the eventual SRAM-backed neuron tile; it is not yet
reported as a complete neuron or used to extrapolate full-Walker PPA.

The installed Sky130 1 KiB SRAM macro measures `479.78 x 397.5 um`, or about
`0.1907 mm^2`. Even with perfect aggregate packing, `5.47 MiB` requires at
least 5,606 such macros and approximately `1,069 mm^2` of SRAM macro area.
This is a lower bound before per-neuron fragmentation, arithmetic, routing,
clocking, or pads. Therefore a monolithic full-Walker Sky130 GDS in the prior
`3 x 3 mm` floorplan is not physically credible.

The defensible physical path is hierarchical: harden the exact local neuron or
neuron-tile implementation, verify its mapped memory and update timing, and
compose repeated locally connected tiles across a larger or multi-die system.
The full system must retain static neuron ownership and local routing; moving
the state into a centralized off-chip store would not satisfy the architecture.

### SRAM-backed G-neuron tile

A complete 256-input hidden G neuron now uses seven adjacent Sky130
`32x512` dual-port SRAM macros: one input bank, two weight banks, two slow
target-weight banks, and two eligibility banks. The existing exact serial MAC
and eligibility/weight/target update lane operates directly on those banks.
The synchronous-SRAM controller was checked against the accepted Walker layer-1
capture:

```text
forward output:                         exact
257 post-update weights:                exact
257 post-update target weights:         exact
257 post-update eligibility values:     exact
combined forward + adaptive update:     3,343 cycles
```

The frozen macro-aware Sky130 route completed synthesis, explicit SRAM power
hookup, macro placement, CTS, global and detailed routing, extraction,
hierarchical LVS, GDS generation, and GDS comparison. No further placement or
routing optimization was performed after this measurement point:

```text
TritonRoute violations:                 0
LVS net/device/pin/property mismatches: 0
Magic/KLayout GDS XOR differences:      0
Magic antenna violations:                0
nominal setup slack at 10 MHz:          +18.99 ns
nominal hold slack:                      +0.52 ns
worst audited setup slack at 10 MHz:    -12.22 ns
worst audited hold slack:                +0.19 ns
routed die:                               8.12 mm^2
reported nominal vectorless logic power: 37.9 mW
Magic met3.3d SRAM-boundary markers:      14
Magic GDS size:                           260,311,982 bytes
```

The nominal critical period is approximately `81.01 ns`, or `12.34 MHz`.
The worst audited corner requires approximately `112.22 ns`, or `8.91 MHz`.
The measured 3,343-cycle forward-plus-update transaction therefore takes
`334.3 us` at 10 MHz, approximately `270.8 us` at the nominal extracted limit,
or approximately `375.2 us` at the worst audited setup corner. Consequently,
10 MHz is nominally clean but is not closed across every audited corner.

The supplied OpenRAM hard macro is treated hierarchically, as intended. A
generic Magic check reports 14 instances of one `met3.3d` rule class at an SRAM
macro boundary. There are no TritonRoute violations in top-level wiring, and
the final antenna report is empty. The boundary markers and worst-corner setup
failure mean this artifact must be described as functionally exact, routed,
antenna-clean, XOR-clean, and LVS-clean, but not unqualified tapeout-clean.

OpenSTA's aggregate `37.9 mW` nominal vectorless report does not separately attribute
SRAM dynamic power (`Macro` is reported as zero), so it must not be treated as
a complete measured tile-power number. The SRAM Liberty contributes at least
`7 x 17.726 uW = 0.124 mW` of characterized leakage; workload-specific SRAM
dynamic power still requires activity annotation or a corrected macro-power
classification.

A literal fully parallel Walker replication contains 529 transition neurons,
518 policy neurons, and 1,026 twin-G neurons: 2,073 physical neuron tiles in
total. Of these, 1,026 require the full seven-bank G tile. Replicating this
fixed 256-input proof tile verbatim would therefore be physically enormous;
the G roles alone would occupy about `8,331 mm^2` of routed die. This is a
measured warning against naive one-neuron-per-floorplan replication, not the
projected area of an optimized Walker ASIC. Practical composition requires
denser multi-neuron tiles and role-specialized local SRAM packing while
preserving neuron ownership and local update semantics.

The frozen result is identified by the following SHA-256 chain:

```text
RTL source: 8320b265247e3c3070b7901578152b484bf68b2b1df36770ea1f3d8cb74bdb0a
routed DEF: 895c72dcbc61af3a42d049e16d12407f64f738d579bb51dd39d8d109535d4afc
netlist:    92b57660fd4a3f8bc8a8c75b3dfc4bd59d30883bb460561e2a1c6adc5d8754fe
Magic GDS:  fe7cd8b35a120ec2f86b2f835734a69ed7843e9277d388f34798b770ea92f197
```

### Hierarchical four-neuron composition proof

The hardened G-neuron was then used as a true physical macro in a four-neuron
sample layer. Each logical neuron maps to a separate fixed macro instance; the
parent contains no shared neuron MAC or adaptive state. A wrapper-level
regression verifies neuron-select loading, broadcast start, and four distinct
output lanes. The final DEF preserves the mapping exactly:

```text
logical neuron 0 -> physical_neuron[0].u_neuron at (100, 100) um
logical neuron 1 -> physical_neuron[1].u_neuron at (3000, 100) um
logical neuron 2 -> physical_neuron[2].u_neuron at (100, 3100) um
logical neuron 3 -> physical_neuron[3].u_neuron at (3000, 3100) um
shared runtime arithmetic: false
```

The parent uses the hardened macro GDS plus a standard simplified LEF routing
abstract. This changes only the parent router's obstruction view; it does not
change macro circuitry, pins, neuron ownership, or the embedded GDS. The
bounded OpenLane run completed in `16 min 21 s`:

```text
fixed dedicated neuron macros: 4
parent die area:               35.99 mm^2
parent synthesis cells:        49
hierarchical KLayout GDS:      emitted
typical setup/hold checks:     no reported violation
detailed-route violations:     222
antenna pin/net violations:    192 / 64
```

This is a successful hierarchical-composition and routing proof, not clean
parent signoff. The first-pass violations are retained as the measured
boundary; no antenna or routing repair loop was run. Parent timing is also not
a complete end-to-end number because the proof macro does not yet have a
characterized Liberty timing model.

The measured parent footprint is approximately `8.998 mm^2` per instantiated
proof neuron, including parent whitespace and interconnect. Literal replication
at that density projects to approximately `9,232 mm^2` for the 1,026 twin-G
neurons, or `18,652 mm^2` if every one of the 2,073 Walker neurons used this
largest tile. These are deliberately conservative proof-tile projections, not
an optimized ASIC estimate. They establish that hierarchical reuse makes the
flow computationally tractable, while the physical tile itself still requires
substantial compaction for a practical full Walker system.

The hierarchical artifacts are bound by:

```text
parent RTL: 8389aabecc915fad3843fe8e6490b3a38d8843d4e6ba9944a4646b53e4e8cef2
manifest:   8bc3328ceac07c141ee273122f2a50176a93fec3fe949da7bf20debbd36b92d4
routed DEF: 40a450d32212ae8cff281b265063863e6af3752896196aaa50d030e9e6ddf3e1
parent GDS: 25c96e74ae24bffdb635ff0e2a5a528e0f3329002d95b8689e1e14c2d48432a3
```

### Full Walker physical-hierarchy gate

The flow now emits a complete named-neuron manifest before attempting a full
parent layout. It includes 2,073 adaptive neurons (transition, policy, and
twin-G) plus 34 identity encoder/decoder neurons, for 2,107 dedicated physical
neurons. Every entry records its role, layer, index, fan-in, activation, local
state, required tile template, and physical-hardening status. Shared runtime
compute is explicitly false.

The current hardening audit reports:

```text
total named physical neurons:  2,107
compatible hardened neurons:     512
RTL-only neurons:              1,595
complete physical engine ready: false
```

The 512 hardened instances are exactly the two G middle layers that match the
signed-off 256-input ReLU G-neuron macro. The remaining identity, transition,
policy, small-input G, and linear-output G templates are not silently replaced
by that macro. They must be hardened with their actual precision, activation,
and locally owned learning state before a complete Walker GDS can be claimed.
This gate converts the remaining work from one unbounded flattened route into
a finite template-hardening and hierarchical-composition problem.

The companion `walker_research_endpoint.json` report passes. It binds the
uninterrupted 3,000-tick reference-RTL audit, the exact trajectory, the
representative hardened-neuron LEF/GDS, and the four-neuron hierarchical GDS
by SHA-256. This is the bounded research endpoint: demonstrated behavior,
physical-neuron implementation, hierarchical composition, and measured
scaling are connected in one auditable chain. The report deliberately records
`complete_full_walker_gds: false` and `complete_full_walker_signoff: false`.

### Role-specialized SRAM-neuron integration

The SRAM neuron source now supports compile-time fan-in, Q format, activation,
and role-state specialization. The original 256-input Q20 G configuration
continues to match its captured output and all 771 adaptive state values.
After unifying all products onto one neuron-owned sequential MAC, the exact
transaction takes 4,885 cycles rather than 3,343 cycles. Independent smoke
vectors also pass for a 23-input Q20
transition neuron and a 17-input Q16 policy hidden neuron.

The role-specific physical state is now explicit:

```text
transition neuron: input + weight low/high                  3 SRAMs
policy neuron:     input + weight low/high + eligibility    5 SRAMs
G neuron:          input + weight + target + eligibility    7 SRAMs
```

Seven independently named macro tops are staged under the ignored
`runs/walker_physical_templates/` directory. A bounded physical trial showed
that flattening the multiplier-rich update lane is not viable: even after
removing unused SRAM state, detailed routing retained about 40,000 violations.
Composing the older hardened neuron-update lane as a dedicated child macro
eliminated that flattened block and reached placement, but forward and gradient
multipliers remaining in the neuron wrapper still created roughly 31,000 routed
nets.

That boundary is now implemented as one neuron-owned sequential MAC used across
forward, gradient, eligibility decay, modulation, weight update, and slow-target
update phases. It is not shared between logical neurons. The MAC itself completed
Sky130 routing with zero detailed-route and post-GDS Magic DRC violations, zero
setup/hold violations at the 100 ns clock, and zero Magic/KLayout XOR differences.
Its conservative electrical audit is not clean yet: 61 pin-antenna violations,
54 net-antenna violations, and three maximum-slew violations remain.

The hardened MAC was then composed with the three local SRAMs of a real
23-input transition neuron. After correcting macro spacing, the complete neuron
completed detailed routing with zero violations and generated hierarchical GDS
and LEF views. Final KLayout XOR and the remaining signoff stages exceeded the
explicit 20-minute bounded-run cap, so this is a routed representative neuron,
not yet a signed-off role template. Relative to the earlier flattened attempts,
the route result improved from roughly 40,000 violations to zero while preserving
dedicated per-neuron compute and state.

### Physical neural-reactivation integration

The autonomous neural-reactivation boundary is now present in RTL and connected
to the complete physical Walker engine. Live transitions write previous
observation, executed action, realized reward, next observation, and terminal
activity into phase-coded synaptic state. The circuit exposes no replay address,
index, sampler, or minibatch interface. Reactivation advances through its fixed
recurrent phase and presents activity to the same transition, twin-G, and policy
update sequencer used by live experience.

```text
autonomous phase order over two complete cycles: PASS
exact recalled neural content:                    PASS
complete 18-module physical Walker elaboration:  PASS
environment action emitted during reactivation:  prohibited by RTL
finite-support live/reactivated update parity:   PASS
adaptive cells compared exactly:                  290,633
one local T update per observed transition:       PASS
```

The parity regression starts two canonical engines from identical neutral
state, presents the same real Walker transition through the live and recurrent
paths, and compares every transition weight, policy weight and eligibility,
twin-G weight, target weight, and eligibility value. All 290,633 cells match
exactly, and the recurrent path emits no environment action. Separate exhaustive
role regressions establish canonical-to-dedicated-physical-neuron arithmetic;
the complete 18-module physical top also elaborates with the same recurrence
connection. This is a compositional RTL reference proof that reactivated
activity can drive the exact same update path. It is not the accepted
hardware-faithful recurrence: the reference circuit allocates one phase slot
per retained transition, which the architecture guardrails prohibit as
disguised transition storage. The next gate is a fixed-capacity, locally
learned recurrent representation that compresses experience and passes the
same update comparison. Complete physical hierarchy and signoff remain pending.

The ordinary canonical and physical-engine generators instantiate
`walker_reactivation_disabled`, a stateless zero-output placeholder. The
finite-support reference can only be selected by the explicitly named
reactivation-parity audit. A deployment or GDS build therefore cannot silently
inherit the prohibited transition store while compressed recurrence is open.

The canonical engine performs one transition update per observed physical
transition, matching the accepted 3,000-step bit-true recovery trajectory.
An adaptive `1`--`32` update experiment was rejected: with every other setting
held equal, it reduced clean reward per step from `4.6240` to `-0.4851`, failed
at step `500`, and never recovered. Repeated transition fitting reduced the
prediction-error signal that controls candidate radius before the transition
model was used to rank candidates. Multi-update settling is therefore not part
of the canonical hardware path.

### Compressed-recurrence diagnostics

Two fixed-capacity alternatives were tested against real Walker activity and
rejected before RTL implementation.

A sparse Hebbian assembly/sequence memory was also tested on one uninterrupted
128-transition Walker stream. It used 256 recurrent neurons, eight active
neurons per pattern, fixed signed sensory fan-in, online local normalized-LMS
decoder updates, and online local pre/post recurrent Hebbian updates. It had no
transition slots, replay index, or sampler. Autonomous recurrence nevertheless
produced `5.79%` code-bit error, `0.7933` normalized activity RMSE, and `63.41`
relative expected-update error. Even replaying the correct learned codes through
its decoder gave `11.33` relative update error. The failure is therefore not
accepted as recurrence evidence: sparse Hebbian association alone does not
learn an update-sufficient Walker decoder in one online pass.

An online competitive recurrent code with 64 fixed assemblies compressed 128
transitions into learned prototypes and locally accumulated recurrent
connections. It achieved normalized activity RMSE `0.1496`, but its prototype
code alone changed the expected five-role update by `0.3671` relative L2 error.
Including the autonomously induced stationary distribution increased the error
to `0.7313` (distribution total variation `0.2010`). Moderate state
reconstruction is therefore not update-sufficient for Walker learning.

The retained Walker transition network was also run recursively through the
deployed policy. Mean state MSE was `0.4487` after one model step, `4.2071`
after four steps, and `491.51` after eight steps; longer unanchored rollouts
diverged. Unconstrained model-generated replay is therefore not an accepted
recurrence implementation either.

These are failed diagnostics, not claimed mechanisms. The remaining valid
direction is fixed-capacity recurrence through locally owned current neural
activities, with sensory anchoring and an explicitly stable local transition
operator. It must pass update-sufficiency and behavioral acquisition gates
before RTL hardening.

#### Sensory-anchored structured-recurrence diagnostic

A fixed-capacity structured recurrence passes a bounded update-sufficiency
diagnostic on the source-policy stream on which it was learned. The recurrent
input is the current 17-dimensional body state plus the six raw-policy actions.
Exact local activity transports the current state; a neutral-initialized
`23 -> 128 -> 128 -> 19` outcome network learns reward, successor state, and
terminal activity with one local prediction-error update per live transition.
It has no transition slots, addressable replay, sampler, minibatch, or hidden
motor command.

After 65,536 uninterrupted warmup transitions, one sensory-anchored autonomous
tick reproduced the reference five-role expected update within the predeclared
5% relative-L2 tolerance on every fixed seed:

```text
seed   float relative error   Q11.20 relative error
7      0.00368760             0.00368778
17     0.00386025             0.00386022
27     0.00441927             0.00441908
```

The Q11.20 arithmetic was then implemented in RTL. Verilator checked every
forward output and every one of its 22,035 persistent updated weight states
against the captured software tick exactly: `PASS`. The hash-linked report is
`runs/golden_walker_integration/structured_reactivation_rtl/`\
`walker_structured_reactivation_rtl_audit.json`.

The required canonical-trajectory gate then failed. On the accepted 3,000-tick
local-engine trajectory, the source-stream recurrence produced a `366.2252`
relative expected-update error. Forcing terminal activity to the canonical
engine contract (`done=0`) still left `75.6241` relative error. The raw source
policy and the canonical engine's candidate-selected action distribution are
not interchangeable. This circuit is therefore retained as an exact arithmetic
and fixed-capacity learning diagnostic, not accepted as the Walker recurrence.
A 128-step unanchored rollout also diverges and is not claimed.

The next candidate must learn from and regenerate the canonical engine's own
state/action/outcome activity while preserving the 2,107-neuron ownership
topology. It must pass this canonical update-distribution gate before top-level
integration or physical hardening.

That canonical stream was reproduced from the documented checkpoint and rates.
All 199 numeric fields in a fresh 3,000-tick trajectory matched the golden
trajectory exactly, including failure at step `2576` and stable recovery at
`2693`. A neutral Q11.20 `23 -> 128 -> 128 -> 18` outcome learner was then
trained inside that same uninterrupted loop from the engine's selected action
and realized outcome exactly once per transition. It preserved the behavior,
but its recovered-tail prediction MSE was `0.026925` and its relative expected
five-role update error was `219.481`; this fails the `0.05` gate. Sixteen fixed
local settling updates reduced MSE to `0.006007`, but update error remained
`106.045`. Repeating local fitting is therefore not an accepted remedy.

A population-budget test used 2,048 sparse feature neurons and 32 active neurons
per assembly, leaving the complete feature-plus-output population below 2,107.
All decoder and recurrent updates were normalized local pre/post prediction-
error updates. Although the most recent association was exact and one-step-old
tail MSE was `0.00542`, teacher-forced next-outcome tail MSE was `0.04252` and
a 128-step autonomous sequence fell to `0.10474` mean code overlap. This larger
sparse associative circuit is also rejected. Neither result is part of the
canonical engine or GDS claim.

#### Integrated physical-neuron Walker gate (2026-09-29)

The complete explicit physical-neuron Walker RTL elaborated successfully from
19 modules into 2,107 dedicated neuron instances. The generated top includes
physical encoder/decoder I/O, transition, policy, twin G roles, 65-candidate
evaluation, candidate selection, and adaptive control. No runtime MAC is shared
between logical neurons.

After serially loading the canonical state once and saving a Verilator
checkpoint, the checkpointed engine passed one complete sensor-to-action tick
exactly:

```text
PASS walker_physical_engine (1 complete sensor-to-action ticks)
```

All nine remaining physical-neuron template classes pass Yosys hierarchy and
process checks: eight adaptive SRAM/MAC variants and the shared identity-neuron
template used by 34 distinct encoder/decoder instances. This is a bounded RTL
integration gate, not the final endpoint: the checked top still instantiates
`walker_reactivation_disabled`, long-trajectory physical parity has not passed,
the newly staged templates are not yet hardened, and the complete 2,107-neuron
hierarchy has not been routed or signed off as one GDS.

Template staging now emits
`runs/walker_physical_templates/template_staging_manifest.json`, binding all
nine generated RTL/configuration pairs to the exact dedicated-MAC Liberty, LEF,
and GDS views by SHA-256. The owned MAC timing characterization produced a
Liberty view and passed setup/hold timing with an `8.71 ns` critical path at a
`100 ns` clock, zero route DRC, and LVS match. It still reports three clock-slew
violations and antenna markers, so this view is suitable for complete parent
STA but is not labeled clean electrical signoff.

A bounded physical run of the newly staged 23-input transition neuron reached
routed GDS/LEF with zero detailed-route DRC violations. After adding the MAC
Liberty view, parent STA no longer blackboxes the MAC. A direct continuation of
the generated Netgen setup completed LVS with `Circuits match uniquely` across
`1,067,323` devices and `14,722` nets. Nominal extracted STA reports `21.38 ns`
setup slack, `0.07 ns` hold slack, zero WNS/TNS, and `2.87 mW` estimated typical
power at the deliberately relaxed `100 ns` template clock. Multicorner hold is
not closed: the reported worst hold slack ranges from `-0.04 ns` to `-0.07 ns`.
Magic DRC, XOR, antenna, and final electrical cleanup also remain outstanding,
so this is routed, LVS-clean template evidence rather than clean signoff.

#### Canonical autonomous-reactivation gate (2026-09-29)

The recurrence audit now collects the same 65-lane, twin-G-ranked candidate
actions that the canonical Walker engine executes. It also requires autonomous
expected-update equivalence; teacher-forced agreement alone can no longer emit
a passing result. On a bounded 4,096-transition probe, the 128-neuron outcome
model reaches `0.01725` relative teacher-forced update error but `63.24`
autonomous update error. Predicting successor-state deltas rather than absolute
states does not close the free-running recurrence.

Two fixed-capacity autonomous alternatives were rejected on the same canonical
candidate-selected stream. A 128-assembly online competitive/Hebbian circuit
over 1,024 transitions reproduces its stationary visitation distribution to
`0.00523` total variation, but prototype averaging leaves `0.5027` relative
expected-update error. A 2,048-neuron sparse distributed circuit with 32 active
neurons per pattern has only `0.0301` autonomous code-bit error, but decoder
interference produces `23.94` relative expected-update error. These are failed
diagnostics, not accepted recurrence or hardware evidence.

The existing transition/world-model role is not itself a replay replacement.
When driven autonomously, its generated states diverge; more fundamentally,
training `T` on outcomes generated by that same `T` removes the realized
prediction residual that live learning must preserve. The remaining recurrence
gate is therefore a jointly learned predictive-code encoder, decoder, and
latent recurrent attractor that regenerates the experienced activity/error
distribution under the declared fixed-capacity, local-update hardware rules.

A subsequently implemented 128-neuron predictive-code latent circuit uses
online local encoder, decoder, and recurrent updates with no transition slots,
sampler, or external scheduler. Explicit current-belief neurons reduce its
teacher-forced expected-update error to `0.01975` after 4,224 transitions.
Local decode/encode manifold settling reduces 128-step autonomous error from
`0.7655` to `0.2514`. After 65,664 transitions, teacher-forced error reaches
`0.00471`, but autonomous error remains `0.4078`; this circuit therefore does
not pass the autonomous gate.

The audit also found and removed an invalid discontinuity: Gym `TimeLimit`
truncations had been encoded as terminal transitions despite the declared
continuous no-reset engine. Only true physical termination now suppresses the
bootstrapped continuation, and the continuous Walker terminal neuron is
clamped to zero. Under this stricter contract, recurrent successor-state error
is strongly amplified by the current-weight transition/G updates. The accepted
next circuit must preserve that successor-state/error activity autonomously;
small generic reconstruction MSE is not sufficient evidence.

The successor/error-sufficient variant assigns explicit recurrent neurons to
current state, executed action, realized reward, and transition residual
\(s'-T(s,a)\). It reconstructs the corresponding current-weight update with
`8.94e-6` relative error and therefore passes the representation/sufficiency
half of Theorem 2. A two-layer 128-neuron recurrent predictor lowers tail
latent MSE to `1.49e-4` after 65,664 transitions, but free-running and
interleaved recurrence still fail statewise update equivalence. It is not an
accepted recurrence and is not connected to RTL.

The historical capacity lower bound was: exact state-for-state regeneration
of \(N\) pairwise update-distinct experiences
requires at least \(N\) distinguishable recurrent states. The current
guardrails simultaneously forbid one state/slot per transition and require
exact state-for-state equivalence. Those requirements are jointly satisfiable
only if the canonical Walker update stream has enough predictable redundancy.
The measured transition-residual stream has not demonstrated that redundancy.

A corrected competitive-assembly audit removed a prototype-occupancy counting
error and now reports update mismatch separately for transition, twin-G, and
policy roles.  On 1,024 canonical candidate-selected transitions, 512 fixed
assemblies reduce normalized activity-reconstruction RMSE to `0.09175`.  When
weighted by the empirical live occupancy, their relative expected-update error
is `0.1180`; the role errors are `0.2208` (transition), `0.2179` (G0), `0.1002`
(G1), and `0.3468` (policy).  The autonomously learned temporal chain does not
preserve that occupancy: its total variation is `0.1191`, raising total update
error to `0.3308`.  Increasing capacity to 768 does not solve the mechanism:
589 assemblies are used, empirical-code update error remains `0.1114`, and the
autonomous chain becomes effectively nonergodic (`0.9971` total variation).
Thus raw-transition prototypes plus pairwise Hebbian temporal edges are
rejected.  The next accepted recurrence must represent the layer-local
activation/error factors that determine synaptic updates and must maintain an
autonomous ergodic activity distribution; merely increasing prototype count is
not an acceptable substitute.

The local-factor audit now decomposes every current-weight Walker update into
`4,207` neuron-owned presynaptic-activity and postsynaptic-error quantities.
Reconstructing synaptic gradients from their local outer products is exact in
floating point. Direct Q11.20 factor neurons retain the expected update to
`6.61e-8` relative error and the statewise updates to `9.05e-8`. A 32-level
product code reaches `0.0411` expected-update error, but uses offline
full-window scales and has no passing autonomous recurrence; it is therefore a
representation diagnostic only.

A Q19.20 synapse-local accumulator represents the static-weight mean update
with `1.27e-7` relative error, and the physical transition role now retains
eligibility in every synapse while preserving all `76,305` checked role states.
The autonomous one-state phase neuron also passes its RTL handshake, including
a simultaneous live-update/reactivation collision. This does **not** close the
reactivation gate: accumulated eligibility is tied to the weights at which it
was observed and cannot recompute current-weight updates after parameters move.
Consequently it is not connected as the canonical replay-equivalent recurrence.

An intrinsic-rank audit on those same 128 local-factor samples gives ranks
`17`, `46`, and `88` for 95%, 99%, and 99.9% explained variance. Reconstructing
through 64 dimensions preserves the expected five-role update to `0.00820`
relative error; 96 dimensions reaches `0.00131`. The corresponding statewise
errors are `0.0914` and `0.0265`. This is concrete evidence that the canonical
Walker update stream has useful low-dimensional structure, so a fixed-capacity
64--96-neuron local predictive code is a justified target. The reported basis
was obtained by offline SVD and is not endpoint evidence; acceptance still
requires learning the basis online with local fixed-point rules and generating
the correct autonomous activity distribution.

A fixed-capacity stochastic positive/negative-phase reference was tested and
then removed from the active code. It used 42 visible transition neurons, 64
hidden neurons, 2,688 locally updated synapses, streaming per-visible
normalization, no transition slots, and no replay index. One local update per
observation produced `6.97` relative expected-update error; the declared
16-settling-tick configuration still produced `3.25`. The mechanism therefore
fails the `0.05` gate and is not an RTL candidate. This prevents an unverified
Boltzmann-style branch from accumulating in the canonical flow.

Plain local Sanger/Oja acquisition of the low-rank factor basis was also tested
and removed. With 64 latent neurons, 128 observations and 16 local updates per
observation, expected-update error was `1.16`. Extending the uninterrupted
stream to 4,224 observations with one update each produced `1.50`; correcting
the objective to preserve physical factor scale with a permitted inferred
population-precision scalar produced `1.85`. Offline rank-64 representability
therefore does not imply that one-pass Oja acquires the required subspace. The
existing predictive-code representation result remains stronger; autonomous
latent-distribution generation, not another basis learner, is the open gate.

The synapse-local expected-eligibility path was then tested under parameter
drift using the canonical role rates (`1e-5` transition/G, `1e-7` policy) and
the physical `+-10` local clip. After one internally reactivated update, the
current-weight mismatch is `0.0204` for transition, which passes the `0.05`
gate. It is `0.2196` for G0, `0.2078` for G1, `0.2029` for policy, and `0.2159`
for the complete update, which fail. At ten ticks even transition reaches
`0.2642`. Therefore eligibility plus an autonomous phase is accepted only as a
bounded one-tick transition-learning mechanism. The remaining recurrence must
regenerate sufficient state/action/outcome activity so current G and policy
errors are recomputed; it cannot repeatedly apply stale all-role traces.

Role-wise attribution of the existing 128-neuron predictive-code recurrence
over 4,224 streaming transitions shows that its teacher-forced representation
is already sufficient: expected-update errors are `4.81e-8` (transition),
`1.02e-5` (G0), `7.71e-6` (G1), and `1.19e-7` (policy). Under one-step
interleaving from live activity, policy remains effectively exact at `3.85e-7`,
but transition is `13.59`, G0 is `598.57`, and G1 is `530.84`. Repairing only
the generated successor-state field reduces aggregate error from `562.45` to
`4.26`, whereas repairing reward alone leaves `558.22`. The remaining
autonomous-content problem is therefore specifically accurate successor/outcome
activity for recomputing current G targets. It is not policy-gradient transport
or predictive-code representation capacity.

Retaining only the currently executing neural activity for one additional
current-weight update was compared against a matched two-phase reference:
every live transition was followed either by one deterministic uniform replay
sample or by reactivation of that same current transition. Both paths used 128
live transitions, 128 second-phase updates, canonical clipping, and canonical
role rates from identical initial parameters. Relative final-parameter error
against the replay displacement is `0.8038` overall: `0.2898` transition,
`0.9518` G0, `0.6426` G1, and `0.4561` policy. Current-activity repetition is
therefore not replay/update-distribution equivalent and is rejected as the
canonical recurrence. The reference permutation exists only inside this audit;
no replay sampler was added to the endpoint engine.

The unresolved boundary is now explicit. Exact current-weight regeneration of
arbitrary update-distinct experience requires distinguishable recurrent state;
the guardrails prohibit scaling that state as a disguised transition store.
The Walker stream has a low-rank approximate expected update, but the tested
online local predictive, Hebbian, competitive, stochastic, Oja, eligibility,
and current-activity mechanisms have not autonomously learned a compressed
distribution inside the `0.05` complete-engine gate. `walker_reactivation_disabled`
must remain in the canonical physical top until that conflict is resolved by a
passing mechanism or an explicit architecture-contract revision.
## Distributed Walker experience memory (2026-09-30)

The memory architecture was clarified and implemented as bounded distributed
neuromorphic replay rather than mandatory memory-free recurrence. Walker
experience fields are partitioned across 42 owners: 17 observation neurons,
six action neurons, one reward/preference neuron, 17 successor neurons, and
one terminal neuron. Each owner has a local circular bank; the shared phase
state contains no experience content.

The hardware-shaped software audit passes with zero float delivery error, zero
raw fixed-point LSB error, exact phase synchronization, and exact circular
replacement. The replay/reactivation expected-update audit remains exact.
The owner-local RTL then passed the exhaustive live/reactivated comparison for
all 290,633 adaptive states. The canonical engine passed one complete
sensor-to-action tick, and the complete 2,107-neuron physical top elaborated
with the distributed memory connected.

The checked RTL capacity is 32 entries. A controlled capacity ladder reran the
exact accepted commit, seed, CUDA learner, 100,000-step stream, and five
evaluation seeds while changing only distributed-memory capacity:

```text
capacity   mean return   full episodes   result
100,000      2176.12          5/5        PASS
 90,000       592.30          0/5        FAIL
 75,000       693.78          0/5        FAIL
 50,000       626.37          0/5        FAIL
```

The 100,000-entry run exactly reproduced every accepted evaluation return.
It is therefore the smallest demonstrated capacity and the default hardware
target. At 1,265 bits per experience, it requires 126.5 Mbit (15.08 MiB).
Smaller capacities are not claimed. Full-capacity SRAM mapping, uninterrupted
RTL acquisition parity, and GDS signoff remain open; no centralized replay
buffer or sampler was introduced.

## Walker 100k Distributed-SRAM Integration (2026-09-30)

The accepted 100,000-entry distributed experience memory is now mapped to 42
field owners and 8,043 private Sky130 512x32 SRAM macros. The generated physical
Walker top instantiates the SRAM-backed memory, not the behavioral memory model.

Verified gates:

- Real foundry SRAM model hierarchy elaboration: PASS.
- Owner-bank boundaries at entries 0, 511, 512, and 99,999, including packed
  terminal flags: PASS.
- Complete physical-neuron Walker sensor-to-action tick with the SRAM hierarchy:
  PASS, exact action and selected-candidate comparison.
- Live-transition versus SRAM-reactivated update parity: PASS across all
  290,633 transition, policy, twin-G, target-G, and eligibility states.
- Reactivation motor-action suppression: PASS.
- Ownership manifest: 42 owners, 8,043 macros, 126,500,000 used experience bits,
  no centralized memory and no global sampler.

Functional parity uses a clock-accurate, delay-free model of the same SRAM macro.
The real foundry model separately passes hierarchy elaboration and direct
boundary simulation. Analog delay is reserved for synthesis and extracted
timing signoff.

Boundary: this establishes integrated SRAM-timed functional update parity for a
bounded transition and one complete physical action tick. It does not yet
establish uninterrupted 100,000-step RTL acquisition, complete trajectory
parity, routed full-Walker GDS, or extracted timing/power signoff.

### Full-capacity owner-column physical boundary

One complete 32-bit observation-field owner was instantiated at the accepted
100,000-entry capacity using 196 private Sky130 512x32 SRAM macros. The staged
owner occupies a `10,422 um x 6,698 um` die envelope. OpenLane preserved all 196
macros and passed synthesis, static timing setup, exact manual macro placement,
tap/decap insertion, and PDN generation. The bounded 30-minute run remained in
global placement and produced no signed-off GDS. This result is therefore
`PARTIAL`, not a routed-owner or full-Walker GDS pass.

After adding event-gated clocks to the distributed memory, the complete SRAM
reactivation regression was rerun. It again passed exact live-versus-reactivated
parity across all 290,633 adaptive states, with no motor action emitted during
reactivation. Clock gating therefore changes idle switching activity without
changing the accepted learning update.

The remaining verification boundary is unchanged: a scalable complete-state
loader is needed for multi-tick physical-hierarchy simulation, and physical
placement/routing must converge before owner-bank or full-Walker signoff can be
claimed.

### Hierarchical owner-local SRAM sharding

The flat 196-SRAM owner reached global and detailed routing but produced 57,026
initial detailed-route violations. The dominant problem was the flat 196-way
read-mux wiring, not memory ownership or functional behavior. The owner was
therefore refactored physically into fourteen owner-local shards, each containing
fourteen private SRAMs and a first-level local read mux. The full hierarchy still
contains exactly 196 SRAM macros and keeps one declared field owner.

The hierarchical RTL reran the complete SRAM reactivation audit and passed exact
parity across all 290,633 adaptive states with no reactivated motor action. One
14-SRAM shard then completed OpenLane and produced Magic and KLayout GDS. It
passed detailed-route DRC, LVS, setup/hold timing at a 100 ns clock, and GDS XOR.
Its extracted critical path was 60.83 ns.

The shard is not clean signoff yet. The retained audit reports one non-macro
`nwell.4` marker, 204 antenna nets, 1,363 max-slew violations, 81 max-capacitance
violations, and 84 unconstrained endpoints. A resizer-heavy experiment reduced
capacitance and fanout warnings but increased antenna violations, so it is
rejected as the canonical configuration. The next physical task is focused
antenna/electrical closure of this shard, followed by composition of fourteen
hardened shard macros into the complete 100k owner.

## Current Walker M3 Software Result (2026-10-01)

The transferred M0 Walker state was loaded once. Every subsequent learning
event used the M3 variational-policy and bootstrapped-G rule on the current
physical transition, with no replay or conversion schedule:

```text
M3 updates:          100,000
replay:              none
initial mean return: 2176.119
final mean return:   2178.787
full evaluations:    5 / 5
result:              PASS
```

Canonical evidence:

```text
runs/millidge_m3/m3_from_start_live_batch1_seed7_100k.json
runs/millidge_m3/m3_from_start_live_batch1_seed7_100k.pt
```

This is the current software anchor. It establishes that the M3 rule preserves
the transferred Walker gait for 100,000 live updates. The initial state is
transferred, and the software update still uses autograd, Adam, and target-G
weights.

## Neutral Walker M3 Attempt (2026-10-01)

The same M3 software rule was also run from random policy and G parameters from
the first update, consuming exactly one current transition per update with no
replay. Two 100,000-update learning-rate settings were evaluated:

```text
policy/G learning rates   initial mean   final mean   gait threshold   result
3e-4 / 3e-4                    8.884       249.861            1500       FAIL
1e-4 / 3e-4                    8.884       277.190            1500       FAIL
```

The lower policy-rate configuration reached a 30,000-update pilot mean of
461.151, but did not retain that performance at 100,000 updates. These runs
demonstrate nontrivial learning from neutral initialization under the live,
batch-1 data path, but they do not demonstrate successful gait acquisition.
This remains a software result using autograd, Adam, and target-G weights; it is
not a hardware-faithful or strict Algorithm 1 result.

Canonical evidence:

```text
runs/millidge_m3/m3_neutral_live_seed7_lr3e4_100k.json
runs/millidge_m3/m3_neutral_live_seed7_g3e4_p1e4_100k.json
```

## Walker Policy/Batch Ablation (2026-10-01)

Starting from the successful replay-based RL-equivalent AIF configuration, the
SAC pathwise actor objective was replaced by the M3 variational action objective
while all other canonical acquisition settings were retained. The successful
configuration used neutral initialization, 500,000 environment steps, a
1,000,000-transition replay buffer, a 5,000-step warm-up, automatic entropy,
Adam, and 64 policy samples per replayed state.

```text
policy objective   replay batch   mean return   full 1000-step evals   result
variational                 256       2561.339                      3/5   PASS
variational                  64       2282.997                      3/5   PASS
variational                  16       2783.921                      5/5   PASS
variational                   8        764.474                      1/5   FAIL
variational                   4        526.256                      0/5   FAIL
variational                   1        234.388                      0/5   FAIL
```

Reducing the batch-1 fixed learning rate from `3e-4` to `7.5e-5` increased
mean return from `234.388` to `361.349`, but all five evaluations still
terminated early and the run failed the `1500` threshold. Fixed learning-rate
scaling alone therefore did not recover batch-1 gait acquisition.

The actor-objective replacement therefore retains neutral gait acquisition at
replay batch sizes 256, 64, and 16. Batch sizes 8, 4, and 1 fail even while
random replay is retained, so replay removal is not the first isolated failure
in this ladder. The demonstrated breakpoint for this seed and configuration is
between batch sizes 16 and 8; the
failed batch-1 result does not prove that every possible batch-1 mechanism or
hyperparameterization is incapable of acquisition.

These are replay-based, autograd/Adam reference ablations. They are not strict
Algorithm 1, hardware-faithful, or replay-free acquisition results.

## Five-Role Observer/Coupled Walker Acquisition (2026-10-04)

A learned encoder/decoder observer was added to the passing precision-weighted
transition/G coupling run. The encoder/decoder learns `o -> z -> o_hat` from
replayed observations and successor observations. It is present as a learned
auxiliary role and does not yet replace the observation vector used by the
policy, G, or transition model.

Command:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cuda \
  --timesteps 300000 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 100000 \
  --eval-every 100000 \
  --eval-episodes 5 \
  --transition-aux-mode model-target \
  --transition-model-weight 1.0 \
  --transition-coupling-form blend \
  --transition-max-coupling 0.05 \
  --transition-precision-scale 0.1 \
  --transition-precision-ema-rate 0.99 \
  --transition-precision-threshold 0.01 \
  --encoder-decoder-mode autoencoder \
  --encoder-decoder-latent-dim 17 \
  --output runs/millidge_m3/five_role_observer_transition_blend_seed7_300k
```

Artifact:

```text
runs/millidge_m3/five_role_observer_transition_blend_seed7_300k.json
```

Result:

```text
passed: true
timesteps: 300000
mean_eval_return: 2209.1587101333357
acceptance_threshold: 1500.0
transition_loss tail: 0.09220951795578003
transition_precision tail: 0.25094497203826904
transition_coupling tail: 0.012547248974442482
encoder_decoder_loss tail: 0.00024701477377675474
interval mean returns: 1179.25, 1533.97, 2618.51
```

Claim boundary:

```text
This is a central replay/minibatch/Adam/autograd software ablation in which
policy, G, transition/world model, and encoder/decoder observer are all learned
from neutral and Walker gait acquisition passes. The encoder/decoder does not
yet provide the active latent state consumed by policy/G/T. This is not yet
hardware-faithful locality, RTL, GDS, or a final full-engine claim.
```

## Continuous Precision-Weighted Transition/G Coupling (2026-10-04)

A continuous precision-weighted T-to-G coupling rule was added and tested. This
is not a time schedule: every update computes transition prediction error,
converts that error into precision, applies a small confidence dead-zone, and
blends the real-successor G target with the model-successor G target. The model
target stochastic samples use an isolated auxiliary RNG stream so evaluating the
model target does not perturb the main learner's stochastic stream.

Command:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cuda \
  --timesteps 300000 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 100000 \
  --eval-every 100000 \
  --eval-episodes 5 \
  --transition-aux-mode model-target \
  --transition-model-weight 1.0 \
  --transition-coupling-form blend \
  --transition-max-coupling 0.05 \
  --transition-precision-scale 0.1 \
  --transition-precision-ema-rate 0.99 \
  --transition-precision-threshold 0.01 \
  --output runs/millidge_m3/transition_blend_precision_lowcap_seed7_300k
```

Artifact:

```text
runs/millidge_m3/transition_blend_precision_lowcap_seed7_300k.json
```

Result:

```text
passed: true
timesteps: 300000
mean_eval_return: 2209.1587101333357
acceptance_threshold: 1500.0
transition_coupling_form: blend
transition_max_coupling: 0.05
transition_precision_threshold: 0.01
transition_loss tail: 0.09220951795578003
transition_precision tail: 0.25094497203826904
transition_coupling tail: 0.012547248974442482
model_target_loss tail: 47.16950988769531
interval mean returns: 1179.25, 1533.97, 2618.51
```

Claim boundary:

```text
This is the first passing neutral Walker software result in which T learns from
neutral and model-predicted successors contribute nonzero weight to the G target
through a continuous precision rule. It is still a central replay/minibatch/Adam/
autograd software ablation, not hardware-faithful locality, RTL, or GDS. The
coupling is small and precision-gated; stronger coupling remains unproven.
```

## Transition Observer Walker Acquisition (2026-10-04)

The transition/world-model role can be added as a learned auxiliary observer
without breaking the accepted Walker gait learner, provided its predictions are
not yet coupled into the G target. This run preserves the active anchor settings
and trains `T(s,a) -> s_next` in parallel with `transition_model_weight=0.0`.

Command:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cuda \
  --timesteps 500000 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 100000 \
  --eval-every 100000 \
  --eval-episodes 5 \
  --transition-aux-mode model-target \
  --transition-model-weight 0.0 \
  --transition-precision-scale 0.1 \
  --output runs/millidge_m3/transition_aux_observer_rngfixed_seed7_500k
```

Artifact:

```text
runs/millidge_m3/transition_aux_observer_rngfixed_seed7_500k.json
```

Result:

```text
passed: true
timesteps: 500000
mean_eval_return: 3646.043612349451
acceptance_threshold: 1500.0
transition_aux_mode: model-target
transition_model_weight: 0.0
transition_loss tail: 0.09442905336618423
transition_precision tail: 0.407828688621521
interval mean returns: 1374.61, 943.59, 2773.42, 3468.21, 3050.69
```

Claim boundary:

```text
This proves the accepted Walker learner can carry a learned transition/world
model observer from neutral while preserving gait acquisition. It does not prove
that model-predicted successor targets can safely replace or augment the real
observed successor in G; nonzero transition-to-G coupling remains an ablation
that did not yet pass. This is still central replay/minibatch/Adam/autograd
software, not hardware-faithful RTL or GDS.
```

## Auxiliary Transition/G Co-Training Probe (2026-10-04)

An opt-in transition/world-model ablation was added to the current Walker
software anchor. The default anchor remains unchanged unless
`--transition-aux-mode model-target` is passed. In the ablation, every replay
update trains an auxiliary transition model `T(s,a) -> s_next`, computes a
precision scalar from transition prediction error, and adds a precision-weighted
model-successor target to the critic/G loss.

Command:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cpu \
  --timesteps 5000 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 0 \
  --eval-episodes 1 \
  --transition-aux-mode model-target \
  --transition-model-weight 0.05 \
  --transition-precision-scale 1.0 \
  --output runs/millidge_m3/transition_aux_model_target_seed7_5k_probe
```

Artifact:

```text
runs/millidge_m3/transition_aux_model_target_seed7_5k_probe.json
```

Result:

```text
passed: false
timesteps: 5000
mean_eval_return: 118.38626598267355
acceptance_threshold: 1500.0
transition_aux_mode: model-target
transition_loss tail: 2.3782711029052734
transition_precision tail: 0.09678246080875397
model_target_loss tail: 30.264739990234375
```

Claim boundary:

```text
This is a short software probe only. It shows the auxiliary transition model
path runs and that the precision gate starts low while transition prediction
error is high. It does not prove gait acquisition, a superior learner,
hardware-faithful locality, RTL, or GDS. The accepted software anchor remains
the passing batch-16 variational run unless this ablation later learns Walker
from neutral under the same threshold.
```

Canonical evidence:

```text
runs/millidge_m3/policy_ablation_variational_seed7_500k.json
runs/millidge_m3/policy_ablation_variational_batch64_seed7_500k.json
runs/millidge_m3/policy_ablation_variational_batch16_seed7_500k.json
runs/millidge_m3/policy_ablation_variational_batch8_seed7_500k.json
runs/millidge_m3/policy_ablation_variational_batch4_seed7_500k.json
runs/millidge_m3/policy_ablation_variational_batch1_replay_seed7_500k.json
runs/millidge_m3/policy_ablation_variational_batch1_replay_lr7p5e5_seed7_500k.json
```


## Stabilizer Localization Ledger (2026-10-02)

The slim Walker learner in `scripts/inference_engine.py` is now the current
Millidge-Julia-like software anchor: an Algorithm-1-derived variational-policy
and bootstrapped-G learner stabilized with replay/minibatches, Adam/autograd,
target networks, entropy/temperature machinery, and formerly SAC-style warmup.
It is a reference learner, not a strict Algorithm 1 or hardware-faithful result.

Current status by stabilizer:

```text
target networks
-> localizable and implemented
-> each parameter/synapse owns a slow copy
-> update equation: w_slow = (1 - tau) * w_slow + tau * w_fast
-> exact audit vs Polyak update: max error 0.0, PASS
```

```text
warmup
-> removed behaviorally for the passing batch-16 central-replay learner
-> learning_starts = 16, batch_size = 16, 500k steps
-> mean return 3646.044, threshold 1500, PASS
```

```text
entropy / temperature
-> mechanism is localizable as fixed or explicitly owned precision/modulatory state
-> fixed alpha = 0.2 was tested but did not pass
-> mean return 1007.783, threshold 1500, FAIL
-> automatic temperature remains behaviorally active for now
```

```text
replay / minibatch
-> physically plausible as neuron-local memory rows plus per-synapse accumulation
-> behavior not solved
-> cyclic scheduled replay, batch 16, 500k: mean 118.524, FAIL
-> deterministic uniform permutation replay, batch 16, 500k: mean 181.183, FAIL
-> central random replay remains necessary in the current passing acquisition
```

```text
Adam
-> state is localizable if the update signal is local
-> each synapse can own first/second moment or precision state
-> behavioral dependence has not yet been measured in the slim learner
```

```text
autograd
-> intended replacement is predictive-coding error transport
-> ordinary network losses can be matched by local PC updates of the form
   post_error * pre_activity
-> full Walker role-by-role replacement remains unproven
```

The current interpretation is therefore:

```text
All remaining stabilizers have plausible local forms.
No component is currently known to fundamentally require a von Neumann runtime
controller.
However, localizable does not mean behaviorally demonstrated. Replay/minibatch
and PC replacement for autograd are the two hardest unresolved pieces.
```

## Local Inference Bridge Manifest (2026-10-03)

This is the current integrated bridge gate. It is run through `main_flow.py`, as
the entry point that will own RTL-facing flow integration.

Command:

```bash
python3 scripts/main_flow.py \
  --run-local-inference-bridge \
  --local-inference-bridge-output runs/millidge_m3/local_inference_bridge_manifest.json
```

Artifact:

```text
runs/millidge_m3/local_inference_bridge_manifest.json
```

Result:

```text
passed: true
passed_bridge_items:
  batch16_accumulator
  distributed_field_memory
  local_adam
  pc_dense_gradient
  pc_mlp_gradient
  walker_anchor_role_inventory
  integrated_local_update_parity
  integrated_local_trajectory_parity
  walker_critic_local_gradient
  walker_policy_local_gradient
  target_slow_copy
  temperature_precision
```

Remaining invalid for a full engine claim:

```text
hardware-faithful replay sample selection
current software anchor has no separate transition/world-model role to localize
neutral Walker acquisition with all localized mechanisms integrated
reference RTL parity
physical neuron/tile RTL parity
OpenLane/GDS/post-layout signoff
```

Claim boundary:

```text
This manifest integrates the audited bridge primitives only. It does not claim a
full hardware-faithful Walker learner, replay sample-selection solution,
role-complete PC replacement, RTL parity, GDS, or behavioral acquisition.
```

## Walker Anchor Role Inventory Audit (2026-10-04)

This audit instantiates the active Walker software anchor and records which
trainable roles actually exist in that object. This prevents the bridge from
claiming or chasing a role that is not present in the source learner.

Command:

```bash
python3 scripts/inference_engine.py audit-walker-anchor-role-inventory \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --output runs/millidge_m3/walker_anchor_role_inventory
```

Artifact:

```text
runs/millidge_m3/walker_anchor_role_inventory.json
```

Result:

```text
passed: true
software_anchor: warmup_ablation_variational_batch16_learningstarts16_seed7_500k
observation_dim: 17
action_dim: 6
top_level_torch_modules: actor, critic, critic_target, policy
policy_actor parameters: 73484
expected_free_energy_g_twin_critic parameters: 144386
slow_target_g_twin_critic parameters: 144386
precision_temperature parameters: 1
transition_world_model present: false
encoder_decoder_observation_model present: false
```

Claim boundary:

```text
This is an inventory audit only. The current anchor exposes actor/policy, twin
critic/G, slow target critic/G, replay, batch, Adam, and temperature state, but
no separate transition/world-model module. This does not prove behavioral
acquisition, replay locality, integrated local updates, RTL, or GDS.
```

## Integrated Local Update Parity Audit (2026-10-04)

This is the first software-only integrated update gate for the current Walker
anchor. It compares one central autograd/PyTorch-Adam update against explicit
localized entropy, critic/G, policy, Adam, and target-copy machinery.

Command:

```bash
python3 scripts/inference_engine.py audit-integrated-local-update-parity \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --policy-samples 64 \
  --output runs/millidge_m3/integrated_local_update_parity_audit \
  --tolerance 1e-5
```

Artifact:

```text
runs/millidge_m3/integrated_local_update_parity_audit.json
```

Result:

```text
passed: true
software_anchor: warmup_ablation_variational_batch16_learningstarts16_seed7_500k
batch_size: 16
policy_samples: 64
observation_dim: 17
action_dim: 6
max_abs_delta entropy_gradient: 0.0
max_abs_delta target_q: 0.0
max_abs_delta critic_gradient: 0.0
max_abs_delta actor_gradient: 2.9802322387695312e-08
max_abs_delta temperature_state: 0.0
max_abs_delta critic_parameters: 0.0
max_abs_delta actor_parameters: 3.252178430557251e-06
max_abs_delta target_critic_parameters: 0.0
tolerance: 1e-5
```

Claim boundary:

```text
This proves one synthetic batch-16 update of the current Walker anchor can be
matched by explicit localized update machinery. It does not prove replay sample
selection, neutral behavioral acquisition with localized mechanisms, RTL, or
GDS.
```

## Integrated Local Trajectory Parity Audit (2026-10-04)

This extends the integrated software gate from one isolated update to a short
trajectory of updates with persistent local Adam moments.

Command:

```bash
python3 scripts/inference_engine.py audit-integrated-local-trajectory-parity \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --policy-samples 64 \
  --audit-trajectory-steps 8 \
  --output runs/millidge_m3/integrated_local_trajectory_parity_audit \
  --tolerance 1e-5
```

Artifact:

```text
runs/millidge_m3/integrated_local_trajectory_parity_audit.json
```

Result:

```text
passed: true
software_anchor: warmup_ablation_variational_batch16_learningstarts16_seed7_500k
trajectory_steps: 8
batch_size: 16
policy_samples: 64
observation_dim: 17
action_dim: 6
max_abs_delta last_entropy_gradient: 0.0
max_abs_delta last_critic_gradient: 1.7881393432617188e-07
max_abs_delta last_actor_gradient: 4.842877388000488e-08
max_abs_delta temperature_state: 0.0
max_abs_delta critic_parameters: 1.4901161193847656e-08
max_abs_delta actor_parameters: 1.1548399925231934e-07
max_abs_delta target_critic_parameters: 7.450580596923828e-09
max_abs_delta worst_step_state_delta: 2.86102294921875e-06
tolerance: 1e-5
```

Claim boundary:

```text
This proves a short synthetic batch-16 update trajectory of the current Walker
anchor can be matched by explicit localized update machinery with persistent
local Adam state. It does not prove replay sample selection, neutral behavioral
acquisition with localized mechanisms, RTL, or GDS.
```

## Walker Critic/G Local Gradient Audit (2026-10-03)

This audit applies local error-gradient transport to an actual Walker software
anchor role objective: the twin critic / expected-G MLP update.

Command:

```bash
python3 scripts/inference_engine.py audit-walker-critic-local-gradient \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --output runs/millidge_m3/walker_critic_local_gradient_audit \
  --tolerance 1e-6
```

Artifact:

```text
runs/millidge_m3/walker_critic_local_gradient_audit.json
```

Result:

```text
passed: true
software_anchor: warmup_ablation_variational_batch16_learningstarts16_seed7_500k
objective: 0.5 * sum(MSE(q_i(observation, action), target_q)) over twin critics
batch_size: 16
observation_dim: 17
action_dim: 6
critic_input_dim: 23
q_network_count: 2
all parameter max_abs_delta values: 0.0
tolerance: 1e-6
```

Claim boundary:

```text
This proves the actual Walker twin critic / expected-G MLP gradients can be
reproduced by local reverse-error transport and post_error * pre_activity
accumulation for one synthetic batch-16 bootstrapped target. It does not prove
policy gradient replacement, transition objective replacement, replay sample
selection, behavioral acquisition, RTL, or GDS.
```

## Walker Policy Local Gradient Audit (2026-10-03)

This audit applies local error-gradient transport to the actual Walker software
anchor policy objective used by the variational learner.

Command:

```bash
python3 scripts/inference_engine.py audit-walker-policy-local-gradient \
  --seed 7 \
  --batch-size 16 \
  --learning-starts 16 \
  --policy-samples 64 \
  --output runs/millidge_m3/walker_policy_local_gradient_audit \
  --tolerance 1e-5
```

Artifact:

```text
runs/millidge_m3/walker_policy_local_gradient_audit.json
```

Result:

```text
passed: true
software_anchor: warmup_ablation_variational_batch16_learningstarts16_seed7_500k
objective: variational policy score-function loss with detached energy weights
batch_size: 16
policy_samples: 64
observation_dim: 17
action_dim: 6
sample_count: 1024
largest parameter max_abs_delta: 2.9802322387695312e-08
tolerance: 1e-5
```

Claim boundary:

```text
This proves the actual Walker variational policy actor gradient for one
synthetic batch-16, 64-sample score-function objective can be reproduced by
local reverse-error transport and post_error * pre_activity accumulation. It
does not prove transition objective replacement, replay sample selection,
behavioral acquisition, RTL, or GDS.
```

## Local PC MLP Gradient Audit (2026-10-03)

This audit extends the autograd-replacement bridge from one dense layer to a
two-layer nonlinear network:

```text
autograd through tanh MLP
-> local output error, reverse-edge hidden error, tanh derivative, and
   post_error * pre_activity accumulation
```

Command:

```bash
python3 scripts/inference_engine.py audit-local-pc-mlp-gradient \
  --seed 7 \
  --batch-size 16 \
  --audit-pc-input-dim 17 \
  --audit-pc-hidden-dim 32 \
  --audit-pc-output-dim 6 \
  --output runs/millidge_m3/local_pc_mlp_gradient_audit \
  --tolerance 1e-7
```

Artifact:

```text
runs/millidge_m3/local_pc_mlp_gradient_audit.json
```

Result:

```text
passed: true
objective: 0.5 * mean(sum((prediction - target)^2))
batch_size: 16
input_dim: 17
hidden_dim: 32
output_dim: 6
synapse_count: 736
layer0_weight max_abs_delta: 1.4901161193847656e-08
layer0_bias max_abs_delta: 1.4901161193847656e-08
layer1_weight max_abs_delta: 0.0
layer1_bias max_abs_delta: 0.0
tolerance: 1e-7
```

Claim boundary:

```text
This proves a small nonlinear MLP's autograd gradient can be reproduced by local
error transport and local outer-product accumulation. It does not prove full
Walker role replacement, variational policy/G objectives, nonlinear PC settling
dynamics, behavioral learning, RTL, GDS, or full hardware acquisition.
```

## Local PC Gradient Audit (2026-10-03)

This audit is the first narrow autograd-replacement bridge:

```text
autograd gradient transport
-> local post_error * pre_activity error-gradient computation
```

Command:

```bash
python3 scripts/inference_engine.py audit-local-pc-gradient \
  --seed 7 \
  --batch-size 16 \
  --audit-pc-input-dim 17 \
  --audit-pc-output-dim 32 \
  --output runs/millidge_m3/local_pc_gradient_audit \
  --tolerance 1e-7
```

Artifact:

```text
runs/millidge_m3/local_pc_gradient_audit.json
```

Result:

```text
passed: true
objective: 0.5 * mean(sum((prediction - target)^2))
local_rule: dW_ij=sum_batch(post_error_i * pre_activity_j); db_i=sum_batch(post_error_i)
batch_size: 16
input_dim: 17
output_dim: 32
synapse_count: 544
weight_max_abs_delta: 0.0
bias_max_abs_delta: 0.0
tolerance: 1e-7
```

Claim boundary:

```text
This proves one fixed-prediction dense layer's autograd gradient can be replaced
by local error-gradient accumulation. It does not prove full Walker role
replacement, nonlinear PC settling, variational policy/G objectives, behavioral
learning, RTL, GDS, or full hardware acquisition.
```

## Local Temperature Precision Audit (2026-10-03)

This audit targets the automatic entropy/temperature hardware mapping:

```text
software automatic entropy / temperature adaptation
-> explicitly owned precision-temperature state and update arithmetic
```

Command:

```bash
python3 scripts/inference_engine.py audit-local-temperature \
  --seed 7 \
  --batch-size 16 \
  --audit-action-dim 6 \
  --initial-entropy-coefficient 1.0 \
  --learning-rate 0.0003 \
  --audit-temperature-steps 64 \
  --output runs/millidge_m3/local_temperature_precision_audit \
  --tolerance 1e-5
```

Artifact:

```text
runs/millidge_m3/local_temperature_precision_audit.json
```

Result:

```text
passed: true
owner: precision_temperature_unit
state_owned: log_alpha, alpha=exp(log_alpha), first_moment, second_moment
steps: 64
batch_size: 16
action_dim_for_target_entropy: 6
target_entropy: -6.0
initial_entropy_coefficient: 1.0
learning_rate: 0.0003
log_temperature max_abs_delta: 5.587935447692871e-09
temperature max_abs_delta: 0.0
first_moment max_abs_delta: 1.430511474609375e-06
second_moment max_abs_delta: 0.0
tolerance: 1e-5
```

Claim boundary:

```text
This proves automatic entropy/temperature adaptation can be represented as an
explicitly owned scalar precision unit with local Adam state and update
arithmetic. It does not prove policy/G gradients, replay locality, behavioral
learning, RTL, GDS, or full hardware acquisition.
```

## Per-Synapse Target Slow-Copy Audit (2026-10-03)

This audit targets the target-network hardware mapping:

```text
software target networks / slow copies
-> per-synapse slow target weight copy and local slow-copy update
```

Command:

```bash
python3 scripts/inference_engine.py audit-local-target-copy \
  --seed 7 \
  --target-rate 0.005 \
  --output runs/millidge_m3/local_target_copy_audit \
  --tolerance 1e-12
```

Artifact:

```text
runs/millidge_m3/local_target_copy_audit.json
```

Result:

```text
passed: true
target_rate: 0.005
equation: w_slow=(1-tau)*w_slow+tau*w_fast
parameter_count: 124
maximum_abs_error_vs_polyak_update: 0.0
tolerance: 1e-12
```

Claim boundary:

```text
This proves the target-network update can be represented as per-synapse slow-copy
state with local arithmetic. It does not prove replay locality, local gradient
computation, behavioral learning, RTL, GDS, or full hardware acquisition.
```

## Per-Synapse Adam Equivalence Audit (2026-10-03)

This audit targets the optimizer-state hardware mapping:

```text
software Adam / optimizer state
-> per-synapse optimizer state and arithmetic
```

Command:

```bash
python3 scripts/inference_engine.py audit-local-adam \
  --seed 7 \
  --learning-rate 0.0003 \
  --audit-adam-steps 64 \
  --audit-adam-size 257 \
  --output runs/millidge_m3/local_adam_equivalence_audit \
  --tolerance 1e-6
```

Artifact:

```text
runs/millidge_m3/local_adam_equivalence_audit.json
```

Result:

```text
passed: true
steps: 64
synapse_count: 257
learning_rate: 0.0003
beta1: 0.9
beta2: 0.999
eps: 1e-08
weight max_abs_delta: 2.9802322387695312e-08
first_moment max_abs_delta: 1.4901161193847656e-07
second_moment max_abs_delta: 0.0
tolerance: 1e-6
```

Claim boundary:

```text
This proves the Adam optimizer arithmetic can be represented as per-synapse
state: weight, first moment, second moment, plus a step counter. It does not
prove local gradient computation, replay locality, behavioral learning, RTL,
GDS, or full hardware acquisition.
```

## Distributed Field Memory Recall Audit (2026-10-03)

This audit targets the storage half of the replay hardware mapping:

```text
central software replay fields
-> bounded distributed local SRAM fields owned by neuron/component owners
```

Command:

```bash
python3 scripts/inference_engine.py audit-distributed-field-memory \
  --batch-size 16 \
  --audit-memory-size 64 \
  --audit-observation-dim 17 \
  --audit-action-dim 6 \
  --audit-phase 5 \
  --local-recall-stride 3 \
  --output runs/millidge_m3/distributed_field_memory_recall_audit
```

Artifact:

```text
runs/millidge_m3/distributed_field_memory_recall_audit.json
```

Result:

```text
passed: true
owner_count: 42
owner_granularity: one scalar field per logical neuron/component owner
observation_dim: 17
action_dim: 6
batch_size: 16
max_abs_delta observations/actions/rewards/next_observations/dones: 0.0
```

Claim boundary:

```text
This proves the replay data representation can be decomposed into owner-local
fields and recalled exactly when all owners receive the same content-free slot
indices. It does not prove local random replay selection, behavioral learning
with local replay, PC/autograd replacement, RTL, GDS, or full hardware
acquisition.
```

## Batch 16 Accumulator Bridge Audit (2026-10-03)

This audit targets one narrow hardware-mapping claim from `ARCHITECTURE_GUARDRAILS.md`:

```text
software minibatch gradient averaging, batch_size=16
-> per-synapse gradient accumulator over 16 recalled samples
```

Command used for the smoke audit:

```bash
python3 scripts/inference_engine.py policy-ablation \
  --policy-objective variational \
  --seed 7 \
  --device cpu \
  --timesteps 32 \
  --batch-size 16 \
  --learning-starts 16 \
  --log-every 0 \
  --eval-episodes 1 \
  --audit-gradient-accumulator runs/millidge_m3/batch16_gradient_accumulator_audit_smoke_audit.json \
  --output runs/millidge_m3/batch16_gradient_accumulator_audit_smoke_run \
  --tolerance 1e-5
```

Result artifact:

```text
runs/millidge_m3/batch16_gradient_accumulator_audit_smoke_audit.json
```

Result:

```text
passed: true
batch_size: 16
policy_objective: variational
policy_samples: 64
entropy_mode: auto
critic max_abs_delta: 7.152557373046875e-07
actor max_abs_delta: 1.6689300537109375e-06
entropy max_abs_delta: 9.5367431640625e-07
tolerance: 1e-5
```

Claim boundary:

```text
This proves the batch-computation bridge for one live sampled update:
central batch gradient == sequential per-sample accumulated gradient, within
float32 tolerance, when weights are held fixed and the update is applied once
after all 16 samples.

It does not prove local replay sampling, PC replacement for autograd, RTL, GDS,
or full hardware acquisition. The audited batch still came from the central
software replay sampler.
```

Recent canonical evidence:

```text
runs/millidge_m3/warmup_ablation_variational_batch16_learningstarts16_seed7_500k.json
runs/millidge_m3/fixed_entropy_alpha0p2_variational_batch16_learningstarts16_seed7_500k.json
runs/millidge_m3/local_schedule_variational_batch16_seed7_500k.json
runs/millidge_m3/local_permutation_variational_batch16_seed7_500k.json
runs/millidge_m3/slim_smoke_local_target_copy.json
```

## Local RTL Stack And Generated Engine Shell (2026-10-02)

A checked-in local RTL stack is now verified through:

```text
scripts/main_flow.py --run-local-rtl-stack
```

Passing stages:

```text
local_replay_memory
local_replay_neuron
local_pc_synapse
local_pc_neuron
local_pc_network_slice
```

A generated composition shell is also available through:

```text
scripts/main_flow.py --run-generated-local-rtl-engine
```

This shell instantiates the existing local PC network slice once for each named
role: encoder, transition, decoder, policy, and value/G. It is a composition
and verification checkpoint for neuron-owned replay memory plus synapse-owned
PC update state.

Evidence boundary:

```text
PASS: RTL smoke plus Verilator lint for local replay, neuron-owned replay,
      synapse-local update, multi-synapse neuron, tiny network slice, and a
      generated five-role composition shell.
NOT:  full Walker RTL, GDS, complete Algorithm 1 hardware learner, or
      hardware-faithful gait acquisition.
```

## Neuron/Synapse Ownership Manifest And Local-Core Parity Smoke (2026-10-02)

The main local-engine flow now emits a strict ownership manifest and audit:

```text
scripts/main_flow.py --skip-verilator --out-dir runs/ownership_manifest_smoke
```

Smoke audit result:

```text
schema: neuron_synapse_ownership_audit_v1
passed: true
roles: 5
neurons: 77
synapses: 281
local_memories: 77
```

The full generated smoke RTL/local-core ladder also passed:

```text
scripts/main_flow.py --emit-local-core-role-rtl --out-dir runs/ownership_manifest_smoke_rtl --ticks 2
```

Completed boundary:

```text
PASS: manifest skeleton, neuron/synapse ownership audit, fixed-point forward
      parity for each role, PC local-update parity for each role, generated
      local-core role parity, and whole-engine reference-vs-local-core parity
      on the CartPole five-role smoke artifact.
NOT:  Walker trajectory/action/update parity, distributed memory wired into the
      generated real-network local cores, OpenLane, or GDS.
```



## Generated Local-Core Distributed Replay Wiring Smoke (2026-10-02)

The generated local-core role RTL now instantiates bounded replay/reactivation
memory inside each generated logical neuron, using `local_replay_owner` for the
neuron's own activity/error field and one content-free `local_replay_batch_controller`
per role for fixed recall phase coordination.

Verification command:

```text
scripts/main_flow.py --emit-local-core-role-rtl --out-dir runs/local_replay_core_smoke --ticks 1
```

Observed smoke result:

```text
ownership_passed: true
roles: 5
neurons: 77
synapses: 281
local_memories: 77
PASS: per-role reference RTL parity
PASS: per-role local-core forward/update parity
PASS: per-role generated local replay write/recall checks
PASS: whole-engine reference-vs-local-core parity
```

Completed boundary:

```text
PASS: distributed neuron-owned memory/reactivation is wired into the generated
      real-network local cores and verified for all five CartPole smoke roles.
NOT:  Walker trajectory/action/update parity, full acquisition, OpenLane route,
      post-layout parity, or GDS signoff.
```

## Walker RTL Parity Ladder Recheck (2026-10-02)

After slimming `scripts/inference_engine.py`, `scripts/main_flow.py` still needed
the historical fixed-point oracle helpers `fixed_round_shift` and `FixedLocalMLP`
to generate Walker RTL expected vectors. Those helpers were restored as
compatibility/audit code only; the slim learner algorithm was not broadened.

Verification commands:

```text
python3 scripts/main_flow.py --audit-walker-trajectory-only \
  --walker-trajectory runs/golden_walker_integration/walker2d_bittrue_recovery_trajectory.npz

python3 scripts/main_flow.py --walker-reactivation-sram-parity-only \
  --out-dir runs/walker_sram_reactivation_parity_current

python3 scripts/main_flow.py --walker-canonical-synapse-only \
  --walker-engine-only \
  --out-dir runs/walker_canonical_engine_current \
  --walker-engine-ticks 2

python3 scripts/main_flow.py --walker-canonical-synapse-only \
  --walker-physical-engine-only \
  --out-dir runs/walker_physical_engine_current \
  --walker-engine-ticks 1
```

Observed results:

```text
trajectory audit: PASS
trajectory_sha256: a20d550ebd128a7e621aea834b6f580dd1e8eb491b1a91f19ba6a94b03c1b8fc
steps: 3000
failure_step: 2576
stable_recovery_step: 2693

SRAM reactivation parity: PASS
adaptive_cells_compared: 290633
memory_field_owners: 42
centralized_replay: false
global_sampler: false
motor_action_during_reactivation: false
boundary: Capacity-100000 Sky130 SRAM update parity.

canonical Walker engine: PASS
checked: 2 complete sensor-to-action ticks

physical-neuron Walker engine: PASS
checked: 1 complete sensor-to-action tick
checkpoint: runs/walker_physical_engine_current/walker_physical_boot.vlt
```

Completed boundary:

```text
PASS: hash-bound Walker trajectory oracle still audits; distributed SRAM
      reactivation/memory update parity still passes across 290,633 adaptive
      cells; canonical Walker RTL engine still passes two uninterrupted
      sensor-to-action ticks; physical-neuron Walker engine still passes one
      complete sensor-to-action tick and saves a boot checkpoint.
NOT:  full 3000-tick physical trajectory parity, from-neutral hardware-faithful
      Walker acquisition, post-layout representative trace replay, DRC/LVS,
      extracted timing, or GDS signoff.
```

## Walker Physical-Neuron Three-Tick Parity Extension (2026-10-02)

The existing saved physical-neuron Walker boot checkpoint was reused to extend
bounded physical action/candidate parity from one tick to three consecutive
sensor-to-action ticks. This run uses the already generated physical hierarchy
and does not change the learning algorithm or replay/local-memory mechanism.

Verification commands:

```text
runs/walker_physical_engine_current/obj_physical_engine/Vwalker_physical_engine \
  +TICKS=2 \
  +RESTORE_CHECKPOINT=runs/walker_physical_engine_current/walker_physical_boot.vlt

runs/walker_physical_engine_current/obj_physical_engine/Vwalker_physical_engine \
  +TICKS=3 \
  +RESTORE_CHECKPOINT=runs/walker_physical_engine_current/walker_physical_boot.vlt
```

Observed results:

```text
PASS walker_physical_engine (2 complete sensor-to-action ticks)
PASS walker_physical_engine (3 complete sensor-to-action ticks)
```

Completed boundary:

```text
PASS: physical-neuron Walker action vector and selected-candidate parity now
      pass for three consecutive ticks from the saved boot checkpoint.
NOT:  full 3000-tick physical trajectory parity, internal role-state/error/update
      parity, from-neutral hardware-faithful acquisition, post-layout replay,
      DRC/LVS, extracted timing, or GDS signoff.
```
