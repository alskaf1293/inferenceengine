# Experiment Results Ledger

> Historical note: run artifacts referenced below have been pruned from `runs/`
> except for `runs/smoke_test_cartpole/cartpole_five_role_smoke.npz`, which is
> the default input for the restored five-role flow. The recorded results remain
> as historical documentation; rerunning commands may require regenerating their
> inputs and outputs.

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

The prior reference run is the neutral batch-16 Walker learner recorded in
`runs/millidge_m3/warmup_ablation_variational_batch16_learningstarts16_seed7_500k`,
with mean evaluation return `3646.0436`. The learner and hardware path described
below are historical and do not define the current AVG-based direction.

Everything below remains a chronological record. Historical PASS labels do not
make those branches evidence for the current inference-engine direction.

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
retired from that recovery approach; those rows remain only as negative
historical results. Fast context-only adaptation drives the damage context
strongly but leaves behavior identical to no-plastic, confirming that damage
detection is not the bottleneck. The remaining bottleneck is online policy
improvement that avoids the delayed fall.
TD-error eligibility was also retired from that recovery approach.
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
These remain archived pilots, not recovery claims.
They remain archived only as pilots from the earlier recovery experiments.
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
missing under the historical acceptance criteria recorded at that time.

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

This historical audit targets one narrow hardware-mapping claim:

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

## AVG Single-Transition Reference Capture (2026-10-23)

Added `scripts/avg_replication.py --avg-tool capture` and optional observational traces in the existing
AVG runner. Captured the first real `Walker2d-v4` transition from seed 7 with
17 observation dimensions, 6 actions, and the default 256-unit networks.
This is random-initialization diagnostic evidence, not gait acquisition,
PC-gradient equivalence, hardware learning, or physical signoff.

Environment: CPU, one PyTorch thread, PyTorch 2.4.1, NumPy 1.26.4,
Gymnasium 0.29.1, MuJoCo 3.3.7. Dependencies were installed in the isolated
`/tmp/avg-capture-venv` environment; system packages were not replaced.

Generated local evidence (ignored and reproducible):

- `runs/avg_capture_walker_seed7/transition.pt`
- `runs/avg_capture_walker_seed7/audit.json`
- Fixture SHA256: `192d3716444c801f01ae09aa4ece467d9470a637543f56d5e48d46623fec092a`

Verification passed exact replay of 907,098 tensor elements/scalar leaves,
traced-versus-untraced update parity, and reconstruction of both sampled
pre-tanh actions from saved Gaussian noise. An independent comparison against
`git show HEAD:scripts/avg_replication.py` from baseline commit `646fc9f`
passed exact action, log-probability, gradient, parameter, optimizer/scaler,
and RNG-state parity. The four reusable regression tests cover serialization,
gradient-stop boundaries, the synthetic terminal branch, replay with populated
optimizer state, and corrupted-gradient rejection.

Reproduce with `scripts/avg_replication.py --avg-tool capture` and run the commands in
`PROJECT_GUIDE.md`. Replay consumes the stored transition and does not rerun
the simulator. Exact replay is verified on this CPU/software stack; cross-stack
bitwise portability and agreement with the authors' external implementation
have not been established.

## Explicit AVG Update Graph (2026-10-23)

Added `scripts/avg_replication.py --avg-tool graph`, an explicit 92-node floating-point computation
specification evaluated against the saved real Walker seed-7 fixture. The
nodes declare operation dependencies, shapes, dtypes, shared parameter sources,
gradient stops, and captured references. The graph preserves the shared
MultivariateNormal Cholesky path used by sampling and log probability; making
independent equivalent Cholesky computations changed gradient rounding in the
initial implementation, so the reference sharing was restored.

On the same CPU stack as the capture:

- 57 captured intermediate comparisons: exact (maximum absolute error 0).
- 14 actor/critic parameter-gradient comparisons: exact (maximum absolute error 0).
- Eight capture/graph regression tests: PASS, including detached action versus
  differentiable policy paths, shared parameters, the terminal branch,
  populated optimizer-state replay, and corrupted-reference rejection.

Generated report: `runs/avg_graph_walker_seed7/graph.json`. It includes hashes,
the update schedule, role-mapping limitations, and a source-scoped PC capability
inventory. Reproduce using the commands in `PROJECT_GUIDE.md`.

Completed boundary: explicit AVG forward/loss graph and PyTorch-autograd
parameter-gradient reference parity on one real captured transition. TD scaling
remains an explicitly named composite reference operation; Gaussian probability
and tanh-correction internals also require further decomposition for PC.
Optimizer updates remain in the original reference software. This is not a PC
inference/gradient implementation, an AVG-to-five-role mapping, gait evidence,
fixed-point parity, RTL equivalence, or physical signoff.

## AVG Fixed-Prediction PC Feature Subgraph (2026-10-23)

Implemented `scripts/avg_replication.py --avg-tool pc-features`: floating-point fixed-prediction PC
error relaxation for both affine feature layers, LeakyReLU, and branched
norm/clamp/division. The runtime uses explicit derivatives and synchronous
previous-tick error banks, without autograd or a dense Jacobian. Local weight
signals are outer products of affine output errors and frozen presynaptic
activities. Inputs and weights come from the real Walker seed-7 capture;
only the downstream normalized-feature error is supplied from its autograd
trace. Existing learner and RTL update rules were not changed.

This is an explicit fixed-prediction modification, not a claim that the
existing nonlinear PC implementation produces AVG gradients. References:
https://arxiv.org/abs/2006.04182 and
https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0266102 .
Unit-step fixed-prediction error computation is functionally equivalent to
reverse-mode differentiation; no speed advantage is inferred.

Observed on the step-one CPU/software stack, with declared relative-L2 and
scaled-max discrepancy thresholds both 1e-5:

- All three differentiable calls (current actor, critic-loss critic, policy
  critic) reproduce the captured forward feature values exactly.
- At eta=0.5, signal parity first occurs at tick 34 for all three calls. At tick
  64 the maximum signal relative-L2 error is 1.955e-7; maximum captured feature
  parameter-gradient relative-L2 error is 1.955e-7.
- At eta=1.0, signal parity first occurs at tick 6 for all three calls. At tick
  64 the maximum signal relative-L2 error is 1.001e-7; maximum captured feature
  parameter-gradient relative-L2 error is 1.022e-7. Actor feature gradients are
  exact in this unit-step case.
- Parameter comparisons cover four feature tensors for the actor and four
  for the critic-loss path. Policy-critic gradients are discarded by AVG and
  are not miscompared against the critic-loss parameter gradients.
- Fifteen capture/graph/PC regression tests PASS. PC tests include an
  independent float64 autograd oracle and directional finite differences,
  zero/below-floor/equality norm cases, radial-error cancellation through the
  norm route, no-autograd execution, synchronous propagation timing and
  insufficient-settling rejection.

Reproduce with `python3 scripts/avg_replication.py --avg-tool pc-features`; see `PROJECT_GUIDE.md`.
Generated ignored evidence: `runs/avg_pc_features_walker_seed7/{audit.json,states.pt}`.
The audit binds the source, input fixture, and output states by SHA256 and
records full convergence histories and a limited logical arithmetic cost model.

Completed boundary: autograd-free fixed-prediction feature error/gradient
calculation matching the captured reference within declared tolerances. Not
complete PC actor/critic learning: the downstream boundary is still supplied
from autograd. No online learning, gait acquisition, new fixed-point mapping,
physical locality, RTL equivalence, post-layout parity or speedup established.

## Complete AVG Fixed-Prediction PC Gradient Audit (2026-10-23)

Added `scripts/avg_replication.py --avg-tool pc-update` and six regression tests. The candidate computes
both forward objectives and all actor/critic parameter gradients using a
75-node frozen-prediction graph, synchronous error banks and explicit derivative
products. Only scalar loss errors are seeded, at one. It does not call autograd
or read captured activations/gradients/losses/after-update state. Its allowlist
contains pre-update weights/scaler/return state, configuration, the transition,
and both Gaussian noise samples. The audit verifies the stored reference with
autograd outside the candidate and uses reference results only for comparison.

The candidate includes normalized features, critic outputs, actor mean and
variance heads, clamp/exp/sqrt, reparameterized Gaussian sampling, tanh and
log-density correction, diagonal Gaussian likelihood derivatives, TD loss,
policy loss, and scalar TD scaling. Gaussian forward likelihood uses the
reference MultivariateNormal under no_grad; its VJP is explicit. Current-action
and target stop boundaries are preserved. Policy-critic input errors propagate
to the actor while policy-critic parameter signals are excluded from the critic
update. The existing learner, optimizer implementation and RTL were not changed.

Real Walker seed-7 fixture results on the existing CPU/software stack:

- 53 checked intermediate/loss/scaler values match exactly.
- All 14 parameter-gradient tensors pass the unchanged 1e-5 relative-L2 and
  scaled-max discrepancy thresholds.
- Eta 0.5: first gradient parity at tick 67; after 128 ticks the worst tensor
  relative-L2 error is 2.253e-7 and maximum absolute element error is 1.145e-5.
- Eta 1.0: first gradient parity at tick 23; after 128 ticks the worst tensor
  relative-L2 error is 1.761e-7 and maximum absolute element error is 7.630e-6.
  Absolute errors are reported separately; the declared maximum-error criterion
  is scaled by max(1, max_abs(reference)), not an absolute 1e-5 threshold.
- All 21 combined regression tests PASS. New checks include execution with
  autograd forbidden and captured reference fields removed; directional finite
  differences for both complete objectives (with detached target fixed);
  terminal/populated scalar state; saturated actions and inactive variance
  clamp derivatives; and insufficient-settling failure.

Reproduce with `python3 scripts/avg_replication.py --avg-tool pc-update` and the test command in
`PROJECT_GUIDE.md`. Generated ignored evidence:
`runs/avg_pc_update_walker_seed7/{audit.json,states.pt}`. The audit hash-binds
sources, fixture and final states and declares the graph and limitations.

Completed boundary: complete one-transition AVG gradient computation through
explicit fixed-prediction PC error relaxation, without captured downstream
error inputs. Adam remains reference software and is not yet applied by this
candidate. Fixed-prediction inference remains distinct from the existing
nonlinear PC update; no speed advantage is established. No consecutive learning,
closed-loop gait, fixed-point implementation, physical locality, RTL parity or
physical signoff is claimed.

## AVG Controlled-Stream Independent-Adam Audit (2026-10-23)

Implemented `scripts/avg_replication.py --avg-tool pc-stream`: two learners retain independent weights,
Adam instances/moments, scalar statistics, and return state. The reference AVG
learner drives Walker2d-v4. Both receive the same observation/reward/next-state/
termination inputs and Gaussian noise samples; each computes its own current
and target actions. Candidate gradients are computed by PCUpdate without
reference-gradient or activation inputs and applied through its own PyTorch
Adam, actor before critic. No reference state is loaded after initialization.
This is a reference-driven numerical diagnostic, not a closed-loop PC gait or
continuous perturbation-recovery experiment. Five episode ends were recorded.

Protocol written before running, retained unchanged after observing results:

- 32 unit-step synchronous fixed-prediction PC inference ticks per transition.
- Per-element atol 1e-6 and rtol 1e-5 for parameters, gradients, outputs,
  scalar state and Adam first moments.
- Adam second moments: per-element atol 1e-10, rtol 1e-5.
- Integer counts and optimizer steps: exact.
- Complete 100 updates, recording first divergence. Extend to 1,000 only if
  every check in the 100-update stage passes.

Result: strict 100-update audit FAILS. First divergence is update 1 in actor
Adam second-moment state (features.0.bias and features.2.bias). At that update,
three elements of the first bias moment tensor and one of the second exceed
the bound. The worst-ratio first-bias element is index 182: reference moment
1.723237437545322e-5, candidate 1.723296554700937e-5, 2.17084 times its allowed
discrepancy. Its underlying gradients are -0.13127213716506958 and
-0.13127438724040985, respectively; those gradients pass the separately declared
gradient bound. The first-step second-bias worst ratio is 1.01510.

All parameter, gradient, output, and scalar-state category checks pass at every
update through 100. The largest absolute parameter discrepancy across the run
is 1.4901161193847656e-8. Second-moment discrepancies remain the failed gate;
the 1,000-update stage was not attempted. Tolerances were not widened and the
result is not called full stream parity.

The first harness trial also reported scalar dtype mismatches and was retained
under `runs/avg_pc_stream_walker_seed7_initial_harness/`. Investigation found
that populated RunningStats mean/M2 values, promoted to float64 by NumPy 1.x,
were restored through float32. `avg_capture.restore_scaler` now preserves the
runtime's promotion rule and is shared by capture restoration, graph, PC update
and stream candidate. Scalar comparison also avoids torch's default float32
conversion for Python double values. A continuous-versus-restored reference
update test passes exactly after this correction. The corrected same-tolerance
trial retains the genuine second-moment failure while all scalar checks pass.

Retained corrected real-stream evidence:
`runs/avg_pc_stream_walker_seed7/{protocol.json,stream.pt,audit.json,first_divergence.pt,final_states.pt}`.
A replay under the final harness is retained at
`runs/avg_pc_stream_walker_seed7_replay/`. Every numerical comparison and the
first failure reproduce exactly across all 100 updates. Audit files bind source
and evidence hashes. Completed result directories cannot be overwritten by the
runner. Reproduce with the commands in PROJECT_GUIDE.md; an expected gate FAIL
returns exit status 1.

All 26 regression tests PASS. New tests cover persistent independent state,
no-autograd execution including Adam, exact replay of all stream comparisons,
terminal/truncation records, failure preventing stage extension, evidence
preservation, and correct numeric scalar comparison. Test-suite success is not
experiment success.

Completed boundary: implemented and reproducible 100-transition independent
update comparison, with bounded observed parameter/output drift under the
specified checks but failed strict Adam-state parity. No 1,000-update parity,
closed-loop PC learning/gait, fixed-point implementation, hardware locality,
RTL equivalence, physical signoff or speedup established. Next unresolved issue
is to account for the second-moment discrepancy and its precision requirements
before advancing the strict gate.

## Adam-State Discrepancy Resolved: Exact 1,000-Update Stream (2026-10-23)

The earlier strict moment-state failure is resolved without changing the
reference learner, Adam, protocol, initial state, or shared input stream.
The issue was numerical execution fidelity in the candidate, not an Adam
implementation difference:

- Division's denominator VJP now retains the reference nested-division order.
- Sampling and Gaussian likelihood now share one explicit Cholesky node.
  Likelihood is decomposed into whitening solve, square/sum, and diagonal
  log/sum. The Cholesky VJP retains its two triangular solves.
- The two tanh log-density correction paths remain separate into their shared
  parent. Incoming errors accumulate in reverse creation order, reproducing
  reference branch ordering while every contribution still reads the old error
  bank. This does not convert synchronous settling into an in-place reverse sweep.
- Explicit native ATen tanh/softplus derivative kernels preserve CPU rounding;
  no autograd engine or captured gradients are used by the candidate. They are
  software arithmetic kernels, not an implementation claim for hardware.

Arithmetic sources: PyTorch v2.4.1 FunctionsManual.cpp and
aten/src/ATen/native/cpu/Activation.cpp (linked in PROJECT_GUIDE.md).
The division-only and partial stochastic-path corrections did not pass and
remain retained as diagnostics under `runs/avg_pc_stream_div_order/`,
`runs/avg_pc_stream_div_softplus_order/`, and
`runs/avg_pc_stream_shared_cholesky/`. The complete correction passes the
original 100-transition stream under `runs/avg_pc_stream_reference_order/`.

Final fresh Walker seed-7 run:
`runs/avg_pc_stream_walker_seed7_corrected_1000/audit.json`.

- 100-update stage PASS, then 1,000-update stage PASS.
- Zero discrepancy in every checked parameter, gradient, Adam moment/step,
  output, and scalar-state value at every update through 1,000.
- No first divergence. The original tolerance protocol is identical by direct
  dictionary comparison, including the 1e-10 absolute second-moment bound.
- Initial state and first 100 reference transitions/actions/noise match the
  original failed stream exactly, checked from the saved stream artifacts.
- Final independent states match across 582,768 tensor elements/scalar leaves.
- Fifty episode ends logged. The reference drives Walker; candidate actions
  remain counterfactual on this shared stream. This is not an uninterrupted
  recovery or independently embodied PC learner result.

The corrected single-update audit is retained at
`runs/avg_pc_update_walker_seed7_corrected/audit.json`: 93 nodes, all 57 checked
forward values exact, all 14 gradients exact with eta=1, and first gradient
parity at tick 24. Eta=0.5 reaches the declared tolerance at tick 72; final worst
relative-L2 error after 128 ticks is 2.320e-7. Both modes pass.

All 28 regression tests PASS, including two new checks for exact gradients
and Adam moments with small feature norms, shared sampling/likelihood Cholesky
identity, and synchronous error transport. Existing no-autograd/no-reference-
gradient, finite-difference, clamp/saturation, scalar restoration, state
independence, replay and failure-gating tests continue to pass.

Completed boundary: strict 1,000-transition controlled-stream update parity on
the measured CPU/software stack and seed, including independent Adam/scalar
state. The prior unresolved numerical mismatch is closed for this gate.
Unproven: independent closed-loop PC gait acquisition, broader seeds or numeric
backends, fixed-point arithmetic, PRNG/optimizer hardware, physical locality,
RTL equivalence, post-layout signoff, and speed advantage.

## Autonomous PC/AVG Walker 10,000-Step Stability Run (2026-10-23)

Added `scripts/avg_replication.py --avg-tool pc-closed-loop` and an action-only phase in PCUpdate.
The learner generates its own Gaussian noise and executes its own PC forward
actor graph, drives Walker2d-v4, then computes PC gradients from the resulting
transition. It applies them through its own reference PyTorch Adam. AVG is
used only to initialize random parameter/optimizer containers; its action and
update methods are never called. There is no reference trajectory, transferred
gait, teacher, replay, target network, autograd gradient computation, controller
switch, or weight/state reload during the run.

Protocol: seed 7, 17 observations, 6 actions, default 256-unit actor/critic,
32 unit-step synchronous fixed-prediction PC inference ticks per update,
FlattenObservation/NormalizeObservation and existing ClipAction. The same
learner passes the 100-step integration gate then continues to 10,000 steps.
Environment resets only on termination/truncation, retaining all learner,
optimizer, sampler and TD state. This is an episodic stability smoke, not a
continuous Moravec recovery experiment or strict Algorithm 1 result.

Result under `runs/avg_pc_closed_loop_walker_seed7_10k/`:

- PASS: both integration and stability gates; all 10,000 action/log-probability
  recomputations exactly reproduce the action actually executed before learning.
- PASS: all parameters, gradients, losses, and optimizer/scaler states remain
  finite. Both Adam optimizers and TD reward count finish at exactly 10,000.
- Runtime 538.5247 seconds (8m59s), 18.5693 control/update steps per second.
- 487 completed episodes; longest 62 steps, best return 36.1425. Mean return of
  first ten episodes 3.6168; last ten -1.1585. No behavioral improvement or gait
  acquisition is established by this run.
- First/last 100-step mean critic loss 3.324744 / 0.0410822. Lower critic loss
  must not be presented as successful motor learning.
- Actor/critic parameter L2 change from initialization: 0.678293 / 9.136113.
  Mean first/last 100-step gradient norms: actor 4.52506 / 1.97712; critic
  9.02623 / 0.193620. Updates remained nonzero and finite.
- Autonomous checkpoints at steps 100 and 1,000 exactly match the prior
  reference-driven audit's corresponding learner state, each across 582,768
  compared values. These are read-only post-run comparisons; no reference
  state or controller was used during the autonomous rollout.

Audit verification passes source/artifact hashes, both stage results, all
10,000 trajectory row counts, finite observations/rewards/actions/noise,
bounded actions, exact continuity at every nonterminal/nontruncated transition,
and final learner/optimizer/scaler counters. Observation normalization count
is 10,488.0001, accounting for steps and episode resets.

Retained outputs: protocol.json, initial.pt, steps.csv, episodes.csv,
trajectory.npz, audit.json, checkpoint_000100.pt and checkpoints every 1,000
steps through checkpoint_010000.pt. Checkpoints include parameter/Adam/scaler
state, own sampler RNG, normalization statistics and partial physics snapshots
at post-update/pre-reset boundaries. They are for inspection; exact simulator
resume is not implemented. diagnostics.png plots completed-episode return and
length and a 100-step mean critic-loss trace, labeled as smoke evidence.

All 31 regression tests PASS. Three new tests forbid AVG.act/AVG.update and
both autograd entry points during an action-driven fake-environment rollout;
verify action causality, persistent state across termination/truncation resets,
independent sampler/act-update handshake behavior; and reject nonfinite
transitions with preserved failure evidence. Prior gradient, Adam-state,
operation-order, finite-difference and controlled-stream tests remain passing.

Environment: PyTorch 2.4.1, NumPy 1.26.4, Gymnasium 0.29.1, MuJoCo 3.3.7;
CPU with one PyTorch thread. Reproduce with scripts/avg_replication.py --avg-tool pc-closed-loop and
the commands in PROJECT_GUIDE.md, using a fresh output directory.

Completed boundary: autonomous PC-gradient/Adam action-interaction-update loop
executes stably for 10,000 steps on one seed from random initialization. Not
accepted gait acquisition, multi-seed behavioral learning, full five-role PC/AIF
mapping, fixed-point hardware, local physical compute, RTL parity, GDS/signoff,
or an energy/speed advantage.

## Two-Network AVG Feature-Tile Bridge (2026-10-23)

The active hardware path now uses actor and critic identities directly. It
does not instantiate the earlier five-role wrapper. Sources are
`generated AVG RTL under runs/avg_rtl_sources/avg_fixed_pkg.sv`, `generated AVG RTL under runs/avg_rtl_sources/avg_neuron_tile.sv`,
`generated AVG RTL under runs/avg_rtl_sources/avg_feature_block.sv`, and `scripts/main_flow.py --avg tile`.

The bounded block comprises two affine/LeakyReLU layers and feature
normalization. Neurons own incoming weights/biases, first/second moments,
gradients, saved forward values and synchronous error state. A selected edge
product datapath processes each neuron's local slots; additional local
activation/optimizer arithmetic is not yet optimized or synthesis-counted.
Backward products are reduced at full width with one receiving-neuron rounding
point. Explicit balanced trees implement norm/error reductions. Physical
ownership and routed cost of these auxiliary trees remain unverified.

The normalized-feature loss derivative is supplied as an explicit block-test
boundary. Parameter gradients and Adam updates are computed inside the RTL.
This is not a complete AVG learner: actor/critic heads, sampling/likelihood,
TD scaling, full losses, multiple-call contexts, branch accumulation and the
required parameter-gradient stops still require integration.

An initial numerical audit, `runs/avg_tiles_initial/audit.json`, failed with
64-bit/Q*.48 second moments: quantizing squared tiny gradients to the weight
format erased their second moments and caused oversized Adam steps. Actor
weight error reached approximately 0.00137 after the first update. The format
was corrected rather than relaxing the predeclared acceptance tolerances:
weights/errors use 64 bits with 48 fractional bits, while second moments use
128 bits with 96 fractional bits and mixing/correction uses 256-bit
intermediates. AVG beta1=0 is explicit. This is conservative functional
arithmetic, not an area/power optimum.

A 32-fractional-bit diagnostic with the corrected moment format still failed
the fixed tolerances, first at actor update 11 (`runs/avg_tiles_precision32/`).
A 40-bit/seed-17 diagnostic passed 32 updates per role
(`runs/avg_tiles_precision40/`). Neither is an RTL or universal precision claim.

The 48-bit numerical audit also used the actual retained Walker capture's
initial weights, dimensions and first boundaries, then 15 further seeded
diagnostic transitions/boundaries per role. Actor input width is 17, critic
input width 23, hidden width 256. All 16 updates per role passed against an
independently evolving float64 PC/PyTorch-Adam reference with zero saturation:

```text
report: runs/avg_tiles_fullwidth_numeric/audit.json
maximum PC-error absolute difference:       6.24247320502036e-11
maximum gradient relative-L2 difference:    5.4658763770806424e-11
maximum weight absolute difference:         1.3206914728502994e-11
maximum moment absolute difference:         6.24247320502036e-11
RTL status:                                NOT RUN at full width
```

The first connected RTL gate used hidden width 3 (12 neuron instances), three
updates per role and eight synchronous PC ticks per update. Verilator passed
2,610 exact forward/error/gradient/moment/weight comparisons in 995 clocks:
`runs/avg_tiles_reset_checked/audit.json`. A pre-reset combinational divide-by-
zero was found and fixed before this gate passed. Replacing the flat reduction
array with explicit recursive tree branches also removed the simulator's
false combinational-cycle warning; strict lint passes without warning waivers.

The larger connected gate passed with hidden width 8: 32 neuron tiles and 480
parameters across the actor/critic feature blocks. Each network retained its
own weights and optimizer state across 16 updates, with eight PC ticks per
update and no resets between updates:

```text
report: runs/avg_two_network_tiles_checked/audit.json
RTL comparisons:          41,280 exact
simulation clocks:        6,405
saturations:              0
RTL status:               PASS
numeric float comparison: PASS, all 32 role/update records
```

All forward outputs, each tick's error banks, local parameter gradients,
first/second moments, beta powers and updated weights matched the independently
implemented integer model exactly. The report binds copied RTL sources,
generator source, testbench, expected-state memory and owner manifest by
SHA-256; the current source files match the tested snapshots. The build uses
strict Verilator diagnostics with no warning waivers. The first full build took
approximately 496 seconds; simulated execution took approximately 1.1 seconds.
These host timings are not circuit speed or hardware-efficiency measurements.
All 37 AVG software regression tests pass, including six new tests covering
signed rounding/saturation/overflow, unrepresentable epsilon, tiny-gradient
moment retention, synchronous error propagation, zero norm and repeated
independent actor/critic updates. PROJECT_GUIDE.md records commands and the
block interface contract.

These are feature-block arithmetic/integration results. They do not establish
full-width Walker RTL, embodied acquisition, complete AVG updates, physical
neuron placement, synthesis multiplier count, timing/area/power, OpenLane/GDS,
or gait preservation.

## AVG Actor/Critic Head Integration (2026-10-23)

`generated AVG RTL under runs/avg_rtl_sources/avg_network_heads.sv` connects actor mean/clamped-log-variance heads
and a critic value head to the existing learning feature blocks. Heads use
linear neuron tiles; negative outputs and their derivatives are preserved.
The actor's `log_std` field is the log covariance diagonal in this reference,
so hardware outputs are explicitly named log variance. Clamp derivatives match
the reference at both equality boundaries (-20 and 2) and are zero outside.

Actor head branches share one normalized-feature computation. Their full-width
weighted error contributions reduce before one rounding at each receiving
feature neuron. The testbench now supplies dL/d(network outputs); feature-error
signals, all parameter gradients and local Adam updates are calculated in RTL.
The phased schedule settles linear-head errors in two commits, transports head
errors, then performs eight synchronous feature ticks with frozen weights and
forward values. It is a settled-gradient equivalence test, not global full-graph
PC tick equivalence.

Forward, propagate and learn are separate commands. Every fourth critic
diagnostic omits learning after propagation. Its nonzero weights, gradients,
moments and beta powers remain unchanged, while its error state is allowed to
change. This supports backward-only use; critic action-input error export and
the complete AVG loss scheduling are not implemented by this milestone.

The first bounded gate uses hidden width 3, observation width 3 and action width
2: 17 permanent neuron tiles and 74 parameters. Twelve diagnostic steps per
network include 12 actor updates, 9 critic updates and 3 backward-only critic
calls. Three independent reset cases test variance biases [-21,-20], [2,3]
and [-19.5,1.5], including negative linear mean outputs. The integrated RTL
passed 5,418 exact forward/error/gradient/moment/weight/power comparisons over
3,126 clocks with zero saturation:
`runs/avg_heads_rtl_verified/audit.json`.

The full-width integer software model also passed with the captured Walker
network: 17 observation inputs, 6 action dimensions, 256 hidden neurons, 1,037
logical neuron owners and 145,677 parameters. The fixture supplies all initial
weights and the first output-error/input boundaries; later stimuli are seeded
diagnostics. The two candidates evolve independently against an autograd
float64/PyTorch-Adam reference over 16 actor updates, 12 critic updates and 4
backward-only critic calls, plus the separate reset/clamp cases:

```text
report: runs/avg_heads_fullwidth_numeric/audit.json
maximum output absolute difference:         1.0483981738307335e-11
maximum feature-error absolute difference:  6.368416904933838e-11
maximum gradient relative-L2 difference:    7.155238951109028e-11
maximum weight absolute difference:         2.289436695779301e-11
saturations:                               0
full-width RTL:                            NOT RUN
```

The original standalone feature interface remains unchanged by default.
Integrated heads enable an explicit stable dynamic error boundary. A bounded
standalone RTL regression passed 2,304 exact comparisons over four updates per
role with eight neuron tiles (`runs/avg_features_heads_regression/audit.json`).
All 44 software regression tests pass. Seven new head tests cover independent
autograd gradients, negative linear outputs, inclusive clamp edges, cancelling
actor branches, backward-only preservation of nonzero optimizer state,
no-autograd candidate execution/context guards and repeated complete-network
numerical checks. An initial test-only float32 seed mismatch was corrected by
using float64 reference seeds; tolerances were not relaxed.

The Walker-I/O-width RTL gate then passed with 17 observations, six action
dimensions, hidden width 3, 25 physical-neuron RTL instances and 202 parameters.
Actor outputs are six means plus six clamped log variances; the critic has one
value output. The main diagnostic keeps its adaptive state throughout twelve
steps per role (12 actor updates, 9 critic updates, 3 critic backward-only
calls). The three additional clamp cases are explicitly independent resets:

```text
report:                 runs/avg_heads_walker_io_rtl/audit.json
exact RTL comparisons:  13,050
simulation clocks:      4,646
saturations:            0
RTL and numeric gates:  PASS
```

The driver, reference sources, RTL snapshots, testbench, expected-state memory
and ownership manifest are SHA-256 bound. The current head driver and RTL match
the tested snapshots. Verilator 5.038 compiles without warning waivers. No
hardware weights or internal errors are overwritten from the floating-point
reference during these repeated main diagnostics. Separate networks evolve
from their own state. The testbench supplies observations, output-error
boundaries, initialization and fixed command phases only.

Completed boundary: connected feature-plus-head forward/error/update arithmetic.
Loss derivatives at network outputs are still supplied by the testbench. No
Gaussian sampling, tanh, likelihood, TD scaler, complete AVG losses, embodied
agent, full-width RTL, synthesis/physical signoff or efficiency claim is made.

## Actor Action Path And Critic-To-Actor Error Return (2026-10-23)

`generated AVG RTL under runs/avg_rtl_sources/avg_action_path.sv` implements reparameterized sampling and tanh:
scale=exp(log_variance/2), z=mean+scale*noise, action=tanh(z). The noise is supplied
and retained for the corresponding backward calculation. Its VJP returns
g_mean=g_action*(1-action^2) and
g_log_variance=g_mean*(0.5*scale*noise). The 1/2 factor preserves the actual AVG
covariance convention, despite the reference parameter name `log_std`.

`avg_feature_block.sv` now optionally exports errors through its first-layer
weights to every observation/action input. Full-width local edge products
reduce before one rounding at each input receiver. Existing tests retain the
default no-export mode. The export phase uses settled errors after eight PC
ticks and does not apply learning updates.

`generated AVG RTL under runs/avg_rtl_sources/avg_actor_critic_action.sv` connects actor, sampled bounded action and
critic in hardware. A constant -1 seed at Q produces the -Q actor objective
component. Critic input errors drive sample/tanh VJPs and the resulting actor
head/feature propagation, followed by local actor Adam updates. No host action,
action derivative or actor-head derivative is supplied. Critic learning is
disabled throughout this subpath; its adaptive state remains exactly unchanged.
It is not the entropy-augmented actor loss or a complete AVG update.

The exp uses ln(2) range reduction and a degree-12 integer Horner polynomial;
tanh uses exp(-2*abs(z)) and saturates explicitly at abs(z)>=16. No real-valued
SV math tasks implement the candidate. Independent 4,097-point float grids over
exp [-32,1] and tanh [-20,20] observed maximum absolute errors of
1.2496670365180762e-12 and 2.6539881403664367e-13. VJPs approximate the ideal
floating-point equations; no exact float or quantized-function derivative
claim is made. The arithmetic has not been physically optimized.

The connected RTL gate uses 17 observations, 6 actions, hidden width 3, 25
neuron tiles and 202 parameters, plus six sample/action lanes. It passed:

```text
report: runs/avg_action_rtl_initial/audit.json
actor updates:            12, same continuing local optimizer state
critic adaptive changes:  0, checked exactly after every update
exact RTL comparisons:   12,078 (includes 258 direct exp/tanh checks)
simulation clocks:        3,810
saturations:              0
RTL + numeric audits:    PASS
```

Comparisons cover both networks' forward state, sample scales/pre-tanh/actions,
critic observation/action errors, sample VJPs, actor head/feature errors,
gradients, moments, weights and beta powers. Against an independently evolving
float64/autograd/PyTorch-Adam reference, maximum action error was
2.4274915411126585e-11, critic-input error 2.8723912137706975e-11, actor-gradient
relative L2 error 9.968206229665957e-10, and actor-weight error
8.827105713038463e-13. Tolerances were declared before evaluation and unchanged.

A separate full-width integer-model audit uses the captured original actor and
critic weights, first observation and recorded standard-normal noise, then
15 further seeded diagnostic observations/noise vectors:

```text
report: runs/avg_action_fullwidth_numeric_v2/audit.json
hidden width / neurons / parameters: 256 / 1,037 / 145,677
actor updates:                      16
maximum action absolute error:      4.729105995693317e-12
maximum critic-input error:         1.155880946512866e-13
maximum actor-gradient relative L2: 2.394875382716694e-11
maximum actor-weight error:         5.624160859252214e-12
critic adaptive state unchanged:    exact throughout
saturations:                        0
full-width RTL:                     NOT RUN
```

The initial fixture loader incorrectly assumed the recorded noise was a trace
dictionary; the retained fixture stores it directly as a tensor. The loader
was corrected and the full-width audit rerun; no arithmetic or tolerance was
changed. Prior reports and incomplete output directories are preserved.

All 52 software tests pass. Eight new tests cover nonlinear grids/symmetry,
log-variance reparameterization, zero noise/saturation, all actor gradients and
critic input errors against autograd, directional finite differences with
identical noise, preservation of nonzero critic optimizer state, no-autograd
candidate/context guards, and repeated-update/evidence protection. RTL sources,
reference/candidate source snapshots, testbench, expected-state memory and local
ownership manifest are SHA-256 bound in the reports.

The original standalone feature path also passed a fresh RTL regression with
input export disabled: 2,304 exact comparisons across four updates per role
(`runs/avg_action_feature_regression/audit.json`). The current generator
reproduces the connected RTL gate's testbench and expected-state memory exactly
after normalizing its output path, including after the fixture-loading fix.
All current RTL source bytes match that gate's archived source snapshots.

Completed boundary: bounded action production and frozen-critic action-error
return into local actor learning for the -Q component. Noise generation,
entropy/log probability, TD targets/scaler, critic learning, full AVG multi-call
scheduling, embodied behavior, full-width RTL and physical signoff remain open.


## Complete two-network AVG hardware transition (2026-10-24)

This stage supersedes the preceding -Q-only boundary. New sources are
`generated AVG RTL under runs/avg_rtl_sources/avg_transition.sv`, `generated AVG RTL under runs/avg_rtl_sources/avg_td_scaler.sv`,
`scripts/main_flow.py --avg transition` and `scripts/test_main_flow.py --avg transition`.
The action path now includes stable squashed-Gaussian log probability and its
entropy derivative. The actor's second head remains **log variance**, so the
reparameterized log-variance derivative includes the one-half factor. Supplying
alpha=0 preserves the earlier -Q-only component interface.

The integrated controller evaluates a next-state action/value with frozen
parameters, forms `target = reward + discount * (Q_next - alpha * logp_next)`,
and stops gradients through that target. It reconstructs the current actor
context with the saved observation and identical supplied noise, then evaluates
`alpha * logp - Q`. It propagates the critic's action derivative and entropy
term into local actor learning, updates the actor, reconstructs the unchanged
current critic context, and updates the critic from
`((target - Q_current) / sigma)^2`. The executed action stays saved throughout;
next-state evaluation and the updated actor cannot replace it. Assertions check
recomputed actions/log probabilities and unchanged current critic value.

`avg_td_scaler.sv` implements the original entropy-adjusted episode return,
three Welford statistics, termination-only return samples/reset, variance floor
and sigma fallback. Statistics samples round to the original float32
significand (nearest, ties even); statistics themselves use wide fixed point.
Only terminated suppresses target bootstrapping. Truncation metadata in the
synthetic stream does not alter that original update API.

The complete bridge declares signed 64-bit Q*.40 values, signed 128-bit
Q*.80 Adam moments, and signed 128-bit Q*.40 statistics. This is a distinct
precision contract from earlier Q*.48 component gates. Its acceptance criterion
was declared before evaluation: every numeric element must satisfy
`abs(candidate-reference) <= 1e-6 + 1e-5 * abs(reference)`. The independent
reference has its own float64/autograd graph, original float32-sampled scaler,
and independent PyTorch Adam instances. The candidate uses explicit integer
operations and local PC propagation, without autograd or reference gradients.
A separate regression compares a full update to the original float32 AVG
implementation with a supplied identical random draw.

Completed evidence:

| Report | Scope | Outcome |
| --- | --- | --- |
| `runs/avg_transition_numeric_initial/audit.json` | H=3, obs=17, actions=6, 100 full integer updates | PASS; zero saturations; maximum tolerance ratio 0.064469 |
| `runs/avg_transition_rtl_100/audit.json` | H=3, obs=17, actions=6, 100 full RTL updates; 25 neuron tiles / 202 parameters | PASS; 87,100 exact RTL checks; 60,509 cycles; zero saturations |
| `runs/avg_transition_rtl_v2/audit.json` | H=2, obs=3, actions=2, 16 full RTL updates | PASS; 3,632 exact RTL checks; 5,942 cycles; zero saturations |
| `runs/avg_transition_fullwidth_numeric/audit.json` | Captured original H=256 actor/critic, obs=17, actions=6, 16 full integer updates | PASS; zero saturations; maximum tolerance ratio 0.352669; RTL not run |

Checks include actions/log probabilities, target and current/next values,
policy/critic losses, sigma, episode return, all statistic counts/means/M2,
head errors, both networks' weights/gradients/moments and optimizer powers.
The first numeric audit predates adding loss-output comparisons; the RTL and
full-width gates include them. Sources, transitions, generated testbench and
expected-state memory are archived and SHA-256 bound in each report. All
recorded hashes in all four completed reports were rechecked successfully.
Later synthesis-only assertion guards and a neuron hierarchy-preservation
attribute do not change arithmetic; archived source hashes identify each gate.

All **59 AVG tests pass**. The seven new regressions cover native distribution
log probability and entropy gradients, the original float32 full update,
float32 statistic sample rounding/ties, terminal sigma-floor behavior,
termination-only bootstrapping and both optimizer updates, context consumption,
absence of candidate autograd, and repeated-update/evidence protection.
The first RTL build stopped on explicit-width conversion warnings in the
scaler; those casts were corrected without changing the numerical criterion.
Its failure remains recorded in `runs/avg_transition_rtl_initial/audit.json`.

Physical work targets the complete computation, not the old standalone MAC.
`runs/avg_full_physical/structural_audit.json` confirms **seven neuron instances**
for the minimum OBS=1, ACTIONS=1, HIDDEN=1 learner. Native sv2v/Yosys import,
process lowering and structural checks passed. The coarse hierarchy contains
21,263 operators, including 51 divisions and 234 multiplications, before
technology mapping. These are operator counts, not standard-cell counts,
area or timing. Full-width RTL, embodied gait acquisition, external-noise
replacement and post-layout signoff remain unestablished.

The 100-update RTL gate took 868.6 seconds including compilation; actual
simulation took 18.5 seconds. Its maximum numeric tolerance ratio was 0.064469.
This is functional cycle-count evidence, not a clock-frequency or throughput
measurement. The testbench compilation cost should be reduced before scaling
these audits much further.


OpenLane physical attempts (cached ARM64 v1.0.2, local sky130A, four CPU / 8 GiB
container bounds):

- `runs/avg_full_openlane/attempt.json`: initial invocation failed because this
  cached flow does not support the newer `-to` command option. The runner now
  uses an interactive Tcl script with explicit stage commands.
- `runs/avg_full_openlane_v2/attempt.json`: synthesis exited abnormally after
  591.2 seconds, before mapping. The final Yosys log was in SAT-based `SHARE`;
  the flow's error handler itself raised a missing `PWD` exception, so the
  underlying Yosys exit cause is not established. This is not an area result
  or proof of an out-of-memory failure.
- `runs/avg_full_openlane_no_sat/attempt.json`: a separately hashed synthesis
  override skips only the unconditional SAT sharing pass. With a 180-second
  limit, the attempt reached structural CHECK (zero problems) and OPT_EXPR,
  then timed out before mapping. It therefore does not establish whether
  skipping SHARE resolves the original failure. The container was stopped.

The current physical runner also sets the actual container working directory
and `PWD`, preserves completed attempts, and returns nonzero on failure/timeout.
The earlier attempts retain their original command records. No synthesis job
is left running. **Mapped cell area, timing, floorplan, placement/routing and
physical signoff remain open.** The immediate physical work is to obtain a
bounded mapped result from the coarse netlist, diagnose arithmetic cost and
then evaluate clocked local arithmetic reuse if needed. The functional parity
gates above must remain intact through those changes.


## Small closed-loop AVG learning demonstration (2026-10-24)

The complete learner is now connected to a real Gymnasium environment through
an interactive clocked RTL simulator, rather than a precomputed replay
trajectory. The demonstration topology is **15 neuron tiles / 63 parameters**:
actor has two three-neuron feature layers and two scalar heads (8 neurons / 32
parameters); critic has two three-neuron feature layers and a scalar value head
(7 neurons / 31 parameters). The existing local PC/Adam tiles and complete
`avg_transition.sv` controller are retained without arithmetic changes.

Task definitions and acceptance criteria are written before each experiment.
Standard Pendulum-v1 swing-up was tested first. Seed-7 float32 development
runs did not meet the declared -500 final-return threshold: the initial
20,000-step run ended at -1404.57 from -1435.41; a longer 100,000-step run
ended at -965.32; a higher-rate alternative ended at -1597.02. Those failures
are preserved in `runs/avg_pendulum_initial`,
`runs/avg_pendulum_development_long` and
`runs/avg_pendulum_development_fast`. No standard swing-up success is claimed.

The smaller **UprightBalance** variant is explicitly different. Pendulum
physics are unchanged, initial angle/velocity are uniform in [-0.1, 0.1],
falling beyond 0.5 radians terminates the episode, and the horizon is 200
steps. Reward is -5 on falling, otherwise
`1 - angle^2 - .05*velocity^2 - .001*torque^2`. Observations use fixed
`[cos(angle), sin(angle), velocity/8]` scaling; torque is `2*tanh_output`;
learning reward is raw reward times 0.1. Only termination suppresses
bootstrapping; time-limit truncation resets the environment while retaining it.

`avg_replication.py --pendulum-legacy` preserves the original AVG update and replaces generic
MultivariateNormal factorization with an analytic diagonal-Gaussian actor.
Native-distribution tests check actions, log probability, every actor gradient,
a full update and optimizer state against the original implementation. The
log-variance convention, Adam betas (0, .999), per-transition updates and both
network identities are preserved. Pendulum-specific hyperparameters are
explicit, distinct from the Walker configuration; there is no replay, target
network, transferred trained policy or teacher gradient.

The first balancing development seed reached nearly 200 but later collapsed.
The initial float32 confirmation (`runs/avg_balance_heldout_initial`) used
training seeds 31/43/59, ten evaluation resets 20000..20009 and a fixed
40,000-update endpoint. Final mean return was **199.806663**, versus
**8.780261** for frozen initial policies. Its final-checkpoint gate passed;
intermediate failures remain in the curves. This is not long-term training
stability evidence.

### First complete live RTL behavioral result

`runs/avg_balance_live_rtl_initial/audit.json` contains **120,000 live
interactions**, 40,000 per seed, **1,089,514 exact checks**, no saturation and
no integration failure. Actor learning rate .001, critic .007, alpha .001,
gamma .99, signed 64-bit Q*.40 values and the existing wide Adam/scaler state.
The initial live smoke test (`runs/avg_balance_rtl_smoke/audit.json`) also
passed integration, with 58,852 checks across 200 updates; its behavioral gate
correctly remained false.

The persistent Verilator process takes initial configuration and then live
observation/noise/reward/termination commands. The environment is stepped
using the **action actually read from RTL**, before the integer checker is
advanced. RTL computes all gradients and adaptive updates. Every action/log
probability and transition output is checked; complete weights, gradients,
moments, powers and scaler state are checked for the first ten updates and
every 100 updates thereafter. Evaluation uses zero-noise RTL actions, discards
pending context by an idempotent write of an existing bias through the existing
configuration interface, and verifies complete adaptive-state equality before
and after. Neither evaluation nor the checker writes learned values into RTL.

Despite exact arithmetic agreement, this run **failed its behavioral gate**:

| Training seed | Frozen initial return | Final RTL return |
| --- | ---: | ---: |
| 31 | 7.589878 | 0.430636 |
| 43 | 5.226129 | 4.358215 |
| 59 | 13.524775 | 9.452226 |

Seed 31 reached 199.818459 at 10,000 updates, and seed 59 reached 199.663088
at 20,000, but both deteriorated with further learning. Mean final return was
4.747026. There is positive evidence of learning at those checkpoints, but
no retained three-seed success at the declared endpoint. The differing
float32 and fixed-point trajectories are not substituted for one another.

`main_flow.py --avg numerics` reconstructed the exact pre-update weights from the
saved gradients, second moments and Adam powers, then evaluated independent
float64 gradients at those same parameter/input states. All **12 recorded
10,000-update checkpoints** passed the preexisting per-element numeric
criterion (atol=1e-6, rtol=1e-5). This isolates tested arithmetic accuracy from
divergence between autonomously evolving control trajectories.
`gradient_numerics.json` is a companion diagnostic; original audited files
remain unchanged. `runs/avg_balance_presentation_initial_v2/demo.html` includes
the full curves and selectable recorded checkpoints, including failures.

### Smaller learning rates and process-launcher repair

Seed-7 integer-model development compared actor/critic rates .0003/.0021,
.0001/.0007, and .0001/.0007 with higher entropy alpha .01. The .0001/.0007,
alpha .001 candidate retained returns 197.09, 199.98, 199.71 and 199.97 at
30k/40k/50k/60k updates. These are one-seed development results, not held-out
confirmation. The .0003/.0021 alternative again deteriorated by 60k.

The first concurrent confirmations aborted during PyTorch/OpenMP initialization
with `OMP: Error #179: Function Can't open SHM failed` (SIGABRT / return -6),
before training. The launcher imported PyTorch indirectly merely to obtain
ROOT. Replacing that import with a standard-library Path expression kept the
parent free of OpenMP initialization; all three two-step worker smoke tests
then completed normally (`runs/avg_batch_crash_fix_smoke`). The launcher now
also rejects programmatic use after PyTorch initialization. Two regression
tests enforce the clean import and fail-fast guard. Aborted experiment reports
are preserved in `runs/avg_balance_integer_heldout_slow` and
`runs/avg_balance_software_heldout_slow`.

Corrected confirmations use new training seeds **61/73/89**, separate evaluation
resets **30000..30009**, a fixed **60,000-update** budget, actor/critic rates
**.0001/.0007**, alpha **.001**, and gamma **.99**. The declared gate requires
mean final return >=150, mean paired improvement >=75, at least two thirds of
seeds improving by >=50, and mean return >=150 at **each of the final three**
evaluation checkpoints (40k/50k/60k). Independent workers have separate RNGs,
environments and learner state; concurrent seeds are not training minibatches.
One-seed worker reports remain below the minimum seed count; only the parent
report evaluates the aggregate behavioral gate.

| Training seed | Frozen initial | Float32 final | Integer-model final |
| --- | ---: | ---: | ---: |
| 61 | 2.643614 | 196.096176 | 197.567462 |
| 73 | 3.213120 | 199.454222 | 197.221064 |
| 89 | 3.737311 | 199.250368 | 10.028470 |

`runs/avg_balance_software_heldout_slow_v2/audit.json`: **PASS**, final mean
198.266922; last-three aggregate means 199.007628, 198.350717, 198.266922.
`runs/avg_balance_integer_heldout_slow_v2/audit.json`: **FAIL behavioral gate**,
final mean 134.938998; last-three aggregate means 134.732942, 135.560988,
134.938998. Two seeds retained useful behavior at all three checkpoints; the
third did not learn sufficiently. No runtime aborts occurred in either corrected
confirmation. This candidate has useful small-network behavior but is not a
reliable all-seed success. The matching live RTL confirmation is recorded below.

All **69 tests pass**, including the live simulator regression, native actor
and full-update parity, evaluation-state preservation, real failure termination,
short-run rejection, source-hash protection, saved-Adam pre-weight
reconstruction, last-checkpoint retention gate and launcher crash regressions
(`runs/avg_balance_tests_v2.log`). This is simulation evidence, not FPGA/silicon
operation, full-size AVG gait acquisition, or measured area/power/frequency.


### Completed smaller-rate live RTL confirmation and shareable artifact

`runs/avg_balance_live_rtl_slow/audit.json` completed without runtime crashes:
**180,000 live transitions**, 60,000 per seed, **1,641,578 exact RTL checks**,
zero saturations and no integration failure. Three concurrent independent
workers completed in 369.9 seconds including checking and evaluations; this
is simulator runtime, not a measured hardware clock or throughput. Final RTL
returns exactly matched the autonomous integer-model predictions:

| Seed | Initial RTL return | Final RTL return | Last 40k/50k/60k evaluation returns |
| --- | ---: | ---: | --- |
| 61 | 2.643614 | 197.567462 | 196.528623 / 197.775681 / 197.567462 |
| 73 | 3.213120 | 197.221064 | 199.895723 / 199.623364 / 197.221064 |
| 89 | 3.737311 | 10.028470 | 7.774480 / 9.283919 / 10.028470 |

**Two seeds retained useful control; the aggregate behavioral gate FAILED.**
Mean final return was 134.938998, below the predeclared 150 threshold; it was
not relabeled as a three-seed success. The unreliable seed remains part of the
plots and reported aggregate. The floating-point/integer behavior difference
shows sensitivity of autonomous learning under these configurations; it does
not by itself establish a single numerical cause for the weak seed.

`integer_equivalence.json` verifies identical autonomous transitions across
all **180,000 steps**, all **18 saved complete adaptive-state checkpoints**,
and every evaluation-history value between the independently run integer and
live RTL experiments. `gradient_numerics.json` independently checks all 18
recorded gradients against float64 at the same reconstructed pre-update state;
all pass the unchanged per-element numerical criterion. Every hash recorded
in the three worker evidence manifests and parent child-audit manifest was
rechecked successfully. Companion diagnostics do not replace or modify the
original audit files. The six-transition concurrent smoke also passed exact
independent-loop equivalence (`runs/avg_balance_rtl_batch_smoke`).

The completed presentation is:

- `runs/avg_balance_presentation_slow/demo.html`: standalone offline HTML,
  actual RTL-recorded before/after trajectories, play/pause, time seek and
  selection of all six recorded checkpoints, complete three-seed curves,
  final scores and neuron-owned weight changes. It explicitly says the
  aggregate gate did not pass. Default visualization uses the first
  predeclared training seed (61) and first evaluation reset (30000).
- `before_after.gif`: 100-frame, 900x470 before/after animation from those
  recorded RTL trajectories; not a reconstructed software controller.
- `learning_curves.png`, `before_after.png`, `weight_changes.png`:
  standalone plots; manifest binds the artifacts, generator and input audits.

The curves were visually inspected. The HTML JavaScript passed Node syntax
checking and an interaction check for playback, seeking, checkpoint selection
and recorded trajectory rendering. GIF dimensions/frame count and all
presentation hashes were verified. All experiment workers stopped normally;
no training or RTL simulator process is intentionally left running.
The Python crash repair is complete; reliable learning across seeds remains
an open algorithm/precision/task-capacity question. Physical implementation
and full-size gait acquisition remain separate open gates.

### Normalized AVG balance acquisition and frozen deployment

The next behavioral investigation restored online observation normalization
and tested more capacity before demanding another tiny RTL demonstration.
These are task-specific software experiments, not reproductions of a published
Pendulum benchmark. All preserve the original AVG.update and separate Adam
betas (0,.999); no replay, target network, teacher policy or LQR controller was
introduced.

The successful protocol is recorded before training in
`runs/avg_balance_normalized_h8_deployment_confirmed/protocol.json`:

- Local UprightBalance physics/reward/reset/fall conditions remain explicit.
  Raw balance reward is used; the earlier 0.1 reward multiplier is removed.
- Gymnasium NormalizeObservation updates only during training. Evaluation
  applies frozen copied running statistics to raw observations.
- Actor and critic each use two eight-unit hidden layers. Initial actor and
  critic learning rates are .0003/.001, alpha .001, gamma .99, no rate decay.
- Evaluate 20 resets, seeds 80000–80019, every 2,000 updates. End acquisition
  at the first three consecutive evaluations with all episodes lasting 200
  steps and mean return >=180. Maximum acquisition budget is 40,000 updates.
- Deploy the frozen actor and observation statistics on 100 previously unseen
  resets, seeds 100000–100099. Every training seed must complete all episodes
  and attain mean return >=180. This acquisition/deployment criterion differs
  explicitly from the earlier constant-training 190-point score criterion.

All five independently initialized learners passed:

| Training seed | Acquisition updates | Fresh mean return | Full fresh episodes | Falls |
| --- | ---: | ---: | ---: | ---: |
| 307 | 12,000 | 191.306191 | 100/100 | 0 |
| 311 | 24,000 | 198.832378 | 100/100 | 0 |
| 313 | 12,000 | 183.885218 | 100/100 | 0 |
| 317 | 8,000 | 199.507678 | 100/100 | 0 |
| 331 | 8,000 | 197.167811 | 100/100 | 0 |

Fresh mean across seeds: **194.139855/200**. All 500 episodes lasted 200 steps;
raw recorded next-state angles independently confirm zero crossings of the
0.5-radian fall boundary, including on the final step. Frozen initial actors
through the same final normalizers average **6.530600/200**. Thus the new
normalizer alone does not account for the successful deployed controllers.
The local confirmation completed in 70.975 seconds, including training and
evaluations. This is software runtime, not measured hardware throughput.
`checkpoint_replay.json` separately verifies all archived source hashes and
reloads each final checkpoint: all 500 fresh episode returns reproduce exactly,
with no terminations and 243 actor/critic parameters per learner.

`avg_replication.py --pendulum-report` generates `behavior_summary.json` and the
visually inspected `learning_summary.png`, including all seeds, every declared
checkpoint, frozen initial comparisons, worst returns and episode lengths.
Training sources and Gymnasium environment/normalizer sources are archived
and hashed. Saved checkpoints preserve actor, critic, optimizer, TD scaler,
normalizer and RNG state; they are not exact environment-resume checkpoints.
Five focused tests verify normalization, copied/frozen statistics, evaluation
state preservation, rejection of inadequate retention/fresh evaluations,
checkpoint contents and deployment criteria, including final-step failure.

The first acquisition/deployment development run used the same five training
seeds and fresh resets 90000–90099; its 500 episodes also had no falls. That
run predates a correction to generic gate metadata: its explicit deployment
rule specified 180, but an unused generic fresh-score field still said 190.
Use the **confirmed** directory above, whose metadata agrees with the actual
deployment rule and which uses a separate fresh reset set. The 32-unit
deployment comparison `avg_balance_normalized_h32_deployment_validation`
also passed all five seeds and 500 fresh episodes, mean fresh return 196.713384.

Failed and limited results remain separate:

- `avg_balance_normalized_h8_validation`: fixed 40k update budget, no stopping,
  failed score/retention gate. Seed 113 learned then collapsed; seed 139
  remained upright but scored about 185, below the declared 190 target.
- `avg_balance_normalized_h32_validation`: all five final controllers survived
  all 500 fresh episodes (mean 198.178489), but the continued-training retention
  gate FAILED because seed 127 collapsed at 30k and recovered at 40k.
- `avg_balance_normalized_h8_decay_dev` retained the formerly collapsing seed
  for all 100 fresh episodes, but scored about 186 and failed the 190 target.
  The independent five-seed `avg_balance_normalized_h8_decay_validation` also
  failed. A preset decay alone is not a demonstrated solution.
- Standard, unmodified Pendulum-v1 swing-up development at widths 64/256,
  including a 200k-update run, did not meet its score criterion. These outcomes
  are not relabeled as balancing or as successful paper reproductions.

The result establishes **learned local balance followed by frozen deployment**,
not indefinite stability while updating. It is software evidence. The new
eight-unit protocol requires 35 neuron tiles/243 parameters if mapped directly;
integer/RTL behavioral confirmation with the same normalization and stopping
rule remains to be done. Existing RTL arithmetic and older closed-loop
evidence are preserved separately. No FPGA, silicon, physical area/timing or
full-size gait-learning claim follows from this run.

Reproduce the successful experiment in a fresh directory:

```sh
PYTHONPYCACHEPREFIX=/tmp/avg-pycache /usr/bin/python3 scripts/avg_replication.py --pendulum \
  --output runs/avg_balance_normalized_h8_reproduction --task balance \
  --seeds 307 311 313 317 331 --steps 40000 --eval-every 2000 --hidden 8 \
  --actor-lr .0003 --critic-lr .001 --alpha .001 \
  --eval-seed-start 80000 --eval-episodes 20 \
  --fresh-seed-start 100000 --fresh-episodes 100 --stop-when-balanced
```


### Confirmed normalized eight-unit learning in the integer model and RTL

The successful software acquisition/deployment protocol was carried into the
existing integer model and RTL without changing its equations, hyperparameters,
training seeds, validation resets, fresh evaluation resets or stopping rule.
All changes stay in the four maintained Python files. `main_flow.py --avg
pendulum` shares one environment/protocol runner between the two backends;
`openlane_flow.py --avg-pendulum-batch` launches independent seed workers from
a stdlib-only parent, preserving the earlier Python/OpenMP crash repair.

Both experiments PASSED:

- `runs/avg_normalized_h8_integer_confirmation`: all five learners and all 500
  fresh episodes passed, mean return 195.579396/200; 117.07 seconds locally.
- `runs/avg_normalized_h8_live_rtl_confirmation`: all five learners and all 500
  fresh episodes passed, **64,000 learning updates**, **1,597,938 exact checks**,
  mean return 195.579396/200; 540.87 seconds locally, excluding the simulator
  build. No worker integration failure occurred.

| Seed | Integer/RTL acquisition updates | Fresh return, both backends | Full fresh episodes | RTL exact checks |
| --- | ---: | ---: | ---: | ---: |
| 307 | 10,000 | 198.500179 | 100/100 | 259,246 |
| 311 | 26,000 | 196.986279 | 100/100 | 596,674 |
| 313 | 12,000 | 185.771614 | 100/100 | 295,976 |
| 317 | 8,000 | 199.116065 | 100/100 | 223,100 |
| 331 | 8,000 | 197.522843 | 100/100 | 222,942 |

The simulator in `runs/avg_normalized_h8_rtl_build` instantiates 35 neuron tiles
and 243 weights/biases, using signed 64-bit values with 40 fractional bits and
the existing wide moment/scaler arithmetic. Every experiment starts with
untrained random weights and zero adaptive state. RTL actions determine the
next environment transition before the independent checker runs; the checker
never supplies trained weights, gradients or updates. Observation running
statistics, Gaussian samples, simulated physics and the stopping decision are
host services. Every evaluation freezes host observation statistics and checks
that complete learner adaptive state is unchanged.

Integer and RTL trajectories are compared independently, including logged
transitions, complete adaptive-state/normalization checkpoints, evaluation
histories, fresh returns and cold replay of deployed actor weights. The final
`integer_equivalence.json` PASSED all 64,000 transitions, all 37 initial/update
checkpoints and all 500 fresh episodes; deployed policy replay reproduced every
return exactly. `gradient_numerics.json` PASSED at all 32 update checkpoints.
`source_verification.json` verified every worker audit/protocol and all 20
archived worker source files in each backend. The fresh
recordings also retain termination flags and raw states, allowing a separate
fall-boundary check including the final step. Saved gradients are compared
against float64 at identical reconstructed pre-update fixed-point states;
these checks do not assert identical autonomous float32/software trajectories.

The repeated float32 software and fixed-point runs can acquire at different
steps; their configuration and acceptance rule are the same. Seed 311's
fixed-point run includes a validation fall at 20k, so the original three-clean-
checkpoint rule correctly continues learning until 26k. No failed checkpoint
or seed is dropped. This establishes learned local upright balance followed
by frozen deployment; it does not establish standard swing-up, indefinite
online stability, FPGA/silicon operation or physical timing/area.

The consolidated suite ran 75 checks (one live-session test initially skipped);
that live-session test was then run separately against the new eight-unit
simulator and passed. A new environment-boundary regression independently
replays normalized observations/rewards and rejects an incomplete run. The
20-transition integer/RTL smoke also matched exactly before the full runs.

To reproduce in fresh run directories using the recorded software protocol:

```sh
python3 scripts/main_flow.py --avg session \
  --output runs/avg_normalized_h8_reproduction_build --hidden 8 \
  --actor-lr .0003 --critic-lr .001 --alpha .001 --gamma .99
python3 scripts/openlane_flow.py --avg-pendulum-batch --backend integer \
  --output runs/avg_normalized_h8_integer_reproduction
python3 scripts/openlane_flow.py --avg-pendulum-batch --backend rtl \
  --build-dir runs/avg_normalized_h8_reproduction_build \
  --output runs/avg_normalized_h8_rtl_reproduction
```

The default reference protocol is
`runs/avg_balance_normalized_h8_deployment_confirmed/protocol.json`; an explicit
`--reference-protocol` can supply that recorded file elsewhere. The physical
preparation below now targets the actual 35-tile topology.

### Verified Pendulum learner: synthesis preparation

The default `openlane_flow.py --avg-physical` wrapper now instantiates the
successful OBS=3, ACTIONS=1, HIDDEN=8 learner, with matching Q40 constants,
compact configuration ports and a source comparison against the successful
learning simulator. Native Yosys hierarchy/procedure checks confirm **35 neuron
instances and 243 weights/biases** in
`runs/avg_pendulum_synthesis_signed/coarse_audit.json`.

Checking the converted Verilog exposed a signedness loss in sv2v's packed-array
lowering. Widening a negative bias or gradient array element zero-extended it;
initial inference passed, but the first update corrupted subsequent actions.
Both Icarus and Verilator reproduced the raw-conversion failure. Three explicit
`$signed` casts repair the conversion without changing the learning RTL.
`conversion.json` preserves the raw/fixed hashes and replacement count.
The repaired converted wrapper passes **4,090 exact checks** across initial
state and three complete updates, including all configured parameters,
gradients, optimizer state, TD-scaler state and a terminal transition. The
original eight SV sources remain identical to the successful learning build.

The coarse audit counts 64,232 operators before optimization, including 126
128-bit dividers and 35 256-bit dividers. These count elaborated operator
instances, not mapped standard cells or physical area. The initial raw attempt
in `runs/avg_pendulum_synthesis` was deliberately stopped after the conversion
regression failed; its return code 137 is not evidence of an out-of-memory kill.

The corrected cached OpenLane attempt stopped at its 360-second limit during
coarse synthesis, before technology mapping. Current native Yosys rejected a
packed output port in `opt_hier`, so a separate flattened retry preserves that
failure and uses ordinary constant propagation. Its first optimization reduces
the design to **41,215 word-level operators**, with 108 128-bit and 35 256-bit
divider operators remaining. The flattened checkpoint and statistics are in
`runs/avg_pendulum_synthesis_native_flat/optimized.il` and
`optimized_stats.json`. Neither those counts nor the 10,000 ns input constraint
establish mapped area or an achieved clock frequency.

That first flattened native attempt was manually stopped after inspection
showed `synth -run coarse:fine` excluded the fine stage in the installed tool;
ABC had extracted zero gates. It is not a mapping result. The runner now uses
`fine:check` after word optimization, requires `check -mapped -assert`, and
supports `--resume-optimized`. The corrected attempt resumes the checkpoint in
`runs/avg_pendulum_synthesis_native_map` with a 180-second limit and a monitored
2 GiB process-tree RSS limit. Its script, input hashes and attempt record retain
the actual outcome.

The corrected resume reached **TECHMAP gate lowering** and timed out after
180.57 seconds, before standard-cell mapping. Peak monitored process-tree RSS
was 1,564,213,248 bytes (1.46 GiB), below its 2 GiB cap; this was a timeout,
not a memory-limit termination. No mapped cell count, area, achieved clock or
physical timing result is available. All synthesis jobs were stopped.
`runs/avg_pendulum_synthesis_signed/synthesis_summary.json` binds the valid
conversion/structural checks, optimization statistics and bounded attempts by
hash. The next hardware work is profiling and scheduling the wide division
and square-root arithmetic across cycles while preserving fixed-point results.

### Serialized neuron optimizer and physical profiling

`avg_neuron_tile` now owns one iterative arithmetic engine for its optimizer.
Two wide moment multiplications, bias-correction division, integer square root
and gradient division run as separate requests. The existing edge-product MAC
also computes the gradient square, beta power and final learning-rate product.
Weights, gradients, first state and second moments remain private to each tile.
The two activation/error products remain combinational. The precision and
rounding contract is unchanged: Q40 data, Q80 second moments and 256-bit moment
intermediates, with beta1=0, truncation toward zero and the prior saturation.
Learning controls must remain valid/stable until completion, as in the prior
interface. The engine captures each arithmetic request's operands.

Verification in `runs/avg_serial_verification`:

- 1,135 integer vectors pass against independent Python multiplication,
  division and `math.isqrt`, including full-width values, exact-square
  boundaries, divide-by-zero faults, operand capture and reset cancellation.
- The eight-input tile passes 576 exact checks across 12 updates in both
  Verilator and sv2v/Icarus, including tiny and negative gradients, all weight,
  gradient and optimizer values, backward products and beta powers.
- The nine-parameter update takes 5,933 clock cycles with the confirmed
  controls. Division takes 256 cycles; square root takes 64. Multiplication
  terminates when the multiplier shifts to zero, at most 256 cycles.
- All 76 inline regression tests pass with the live serialized simulator
  enabled; no tests are skipped in that run.

The first complete-learner smoke in
`runs/avg_serial_gated_pendulum_smoke` passes 100 real closed-loop updates and
18,928 exact comparisons. The short run correctly does not claim learned
behavior. Inactive sampling, feature-error and scaler arithmetic is gated
while neurons execute their serialized optimizer; it retains the completed
command results and synchronous error-bank behavior.

The full original five-seed protocol is being rerun in
`runs/avg_serial_normalized_h8_rtl_confirmation`, using
`runs/avg_serial_gated_h8_rtl_build`. Its first 6,000-update state snapshots
match the earlier learner exactly for all five seeds, including normalization.
The final acceptance and stream/checkpoint comparison are recorded separately;
partial checkpoints do not substitute for completing the deployment protocol.

The first unrestricted native Sky130 profile in
`runs/avg_serial_neuron_mapped` maps 211,126 cells and 1,218,260.908802 um^2 of
cell area, including the serial-loading/readout wrapper. OpenSTA gives
-182.3471 ns setup slack at 100 ns and +117.6529 ns at 400 ns with ideal wires,
zero IO delays and 10 fF output loads at TT/25 C/1.8 V. This unbuffered profile
uses cells excluded by the downstream PDK lists and is retained as a profile,
not a compliant physical implementation. Its zero-delay mapped-cell simulation
passes 144 comparisons over three complete updates in 583.63 seconds, using
the public wrapper ports and Sky130 functional models. The first shorter
180-second simulation attempt timed out and is preserved separately.

Native synthesis now applies both `no_synth.cells` and `drc_exclude.cells` from
the actual local PDK to flop and combinational mapping and checks the resulting
cell types. OpenLane import rejects a mapping that violates those exclusions.
The corrected physical-target mapping is recorded in `runs/avg_serial_neuron_pdk`.
No PDK files or downstream signoff requirements are changed.

Two cached OpenLane synthesis attempts reached their 360-second limit: direct
serialized RTL lowering and a native-mapped input. The mapped-input attempt
retains all 211,126 cells, but its filtered-library area subtotal omits excluded
cells and must not be reported as the design area. `--from-mapped` uses the
installed OpenLane `set_netlist`/`set_sdc` interface to start physical stages
from a source-matched, PDK-compliant native mapping without repeating synthesis.

At the user's RunPod handoff request, the remaining local jobs were stopped.
The final buffered PDK-compliant mapping in `runs/avg_serial_neuron_buffered`
has **164,266 cells, 1,573,327.696003 um^2 of cell area**, and no cells matching
either exclusion list. ABC dangling-node cleanup allows buffering/sizing;
OpenSTA reports **+352.5656 ns setup slack at 400 ns** under the same ideal-wire,
single-corner assumptions. This is not routed timing/signoff. Final buffered
gate-level simulation is outstanding; the unbuffered compliant simulation was
interrupted for handoff. The earlier unrestricted mapped-cell test passed.

The unbuffered compliant precursor completed OpenLane floorplanning, IO
placement, tap insertion and PDN generation in 64.80 seconds via `set_netlist`;
its core is approximately 3050.26 x 3049.12 um at 20% utilization. No placement,
clock tree, routing or signoff is claimed.

Serialized seeds 317 and 331 completed 8,000 training updates each and passed
their 100 fresh episodes each, with mean returns 199.11606457519076 and
197.52284311718464. The other three were stopped after their latest complete
8,000-update checkpoints, at logged transitions 9476 (307), 9437 (311) and
9476 (313). All available saved learning checkpoints match the earlier learner;
the new five-seed protocol remains incomplete. These snapshots do not store
everything required for exact interrupted-run resumption. The handoff starts
fresh Linux builds/runs and preserves the local partial evidence separately.


## Unmodified upstream AVG runner (2026-10-25)

Replaced the 2,331-line `scripts/avg_replication.py` with the authors' exact
306-line `avg.py` at revision `0746f9327519865568ebe10355222dea1cf9ecbc`.
The copied bytes match upstream Git blob `84ae16d9233e8b6f893b3f1f97481ca285a56ac9`.
Required upstream utilities are an external dependency under ignored `runs/`;
setup, original CLI flags, and the MIT notice are in `PROJECT_GUIDE.md`.
PC/hardware helper dependencies were moved into `main_flow.py`, and the legacy
software batch now invokes that flow. There are still four maintained Python
source files. Superseded standalone software CLIs were removed.

The unmodified runner completed 1,000 real Walker2d-v4 transitions at seed 7
with published Walker actor/critic rates and entropy coefficient, using
PyTorch 2.4.1, NumPy 1.26.4, Gymnasium 0.29.1 and MuJoCo 3.3.7. Saved episode
lengths sum to 1,000; both saved optimizers have exactly 1,000 steps for every
parameter; both networks changed; all weights and optimizer tensors are finite.
Evidence: `runs/avg_upstream_replacement/audit.json` and `walker_smoke/`.
This is execution/update evidence, not learned gait or a paper-scale result.
The preserved hardware/reference suite passes all 76 tests with the live RTL
build enabled, with no skips (`hardware_tests_live.log`).


## Q4.10 restoration (2026-10-26)

Restored the original and lite Q4.10 neuron RTL from `2037093` byte-for-byte
inside `scripts/main_flow.py`. Restored neuron/layer physical generators in
`scripts/openlane_flow.py`. Removed the active AVG integer model, RTL learner
and experiment runners. Kept the four-source layout; SAC and the unmodified
upstream AVG script remain separate and unchanged. Earlier AVG results above
are historical and their commands no longer describe the hardware flow.

Fresh Verilator checks:
- Original historical lite/original neuron regression: PASS (`x=23`, `back0=-7`).
- Two-neuron composition: PASS, 16 ticks, 480 exact checks.
- Eight-neuron composition: PASS, 16 ticks, 1,824 exact checks.
- Composition checks cover neuron states, both backward-matrix layouts and all
  local weights/biases against original reference neurons.

The restored N4/M2 linear lite neuron also prepares successfully through
SystemVerilog-to-Verilog conversion. Generated artifacts for these checks are
under `/tmp/q410_restored_*`; they are not maintained source files. No new GDS
or physical signoff is claimed by the simulation results.

Fresh OpenLane synthesis completed for the N4/M2 linear lite neuron using
Sky130 HD and the pinned arm64 OpenLane image, limited to two CPUs and 4 GB.
Yosys reported 5,284 cells and 41,952.736 square micrometers of cell area.
This is synthesized cell area, not die area. The flow also ran single-corner
STA. No placement, routing or GDS run was performed in this restoration.
Yosys emitted 73 warnings, including output-driver warnings after cell mapping;
the exported netlist contains cell connections driving those outputs, but
these warnings have not been cleared or validated with gate-level simulation.
Therefore this records synthesis execution, not a clean physical verification.
