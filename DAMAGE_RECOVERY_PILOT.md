# Damage Recovery Pilot

Created: 2026-09-11

## Question

Can we run the stricter damage-then-recovery experiment?

Target shape:

1. Clean local policy is solved.
2. Damage event drops the deployed policy below threshold.
3. Online local adaptation recovers above threshold.

## Walker2d Asymmetric Actuator Damage

Policy:

- `runs/walker2d_behavior_source/walker2d_recovered_local_d8_policy.pt`
- Task: `Walker2d-v5`
- Recovery threshold: `600`
- 5-episode eval, 1000 max steps, seed `42`

Immediate deployed-policy damage sweep:

| Damage | Mean return | Interpretation |
| --- | ---: | --- |
| none, `1.0` | `953.47` | clean solved |
| uniform `0.8` | `628.94` | degraded but still solved |
| first leg half torque, `0.5,0.5,0.5,1,1,1` | `462.01` | damaged below threshold |
| second leg half torque, `1,1,1,0.5,0.5,0.5` | `297.07` | damaged below threshold |
| second leg quarter torque, `1,1,1,0.25,0.25,0.25` | `329.24` | damaged below threshold |
| second leg disabled, `1,1,1,0,0,0` | `323.54` | damaged below threshold |

Conclusion: asymmetric actuator loss is a sensible damage model. It avoids the
ambiguity of uniform actuator damping, which can sometimes improve behavior.

## Online Local Recovery Attempt

Damage used:

- `1,1,1,0.5,0.5,0.5`
- Clean pre-perturb mean: `953.47`
- Threshold: `600`

Runs:

| Local mode | Initial post-damage mean | Final post-damage mean | Status |
| --- | ---: | ---: | --- |
| frozen policy, world-model update only | `305.79` | `308.86` | fail |
| local perturb-G policy update | `-10.54` | `93.12` | fail |
| direct-G policy update | `73.99` | `-4.09` | fail |
| transition-G policy update | `72.18` | `-4.83` | fail |

Conclusion: the strict damage event works, but the current local policy
adaptation rule does not recover Walker2d from asymmetric leg torque loss.
This should be treated as a failed recovery pilot, not as a positive result.

## What This Means

Current positive Walker2d evidence remains degradation robustness under uniform
`0.8` actuator scale: `953.47 -> 628.94`, still above the `600` threshold.

The stricter recovery-after-damage claim is not yet established. To establish
it, we need a better local policy recovery mechanism, for example:

- explicit actuator-gain inference,
- online system-identification of the action-to-transition map,
- action remapping before policy output reaches the environment,
- or a recovery policy distilled on asymmetric damage scenarios.

## Action-Remapping Pilot

I then tested the most direct recovery mechanism: compensate the damaged leg by
remapping the policy action before it reaches the weakened actuator. The damage
is still `1,1,1,0.5,0.5,0.5`; the remap multiplies the damaged leg command
before clipping and actuator scaling.

Direct damaged-policy eval:

| Action remap on damaged leg | Mean return | Interpretation |
| --- | ---: | --- |
| none, `1.0` | `297.07` | damaged below threshold |
| `1.5` | `561.14` | large recovery, below threshold |
| `1.6` | `593.34` | near threshold |
| `1.7` | `616.29` | above `600` threshold |
| `1.75` | `599.84` | threshold-sensitive |
| `2.0` | `585.20` | below threshold |

This shows that actuator-gain/action-remapping is the right recovery mechanism:
the same damaged policy can be brought from `297.07` back to `616.29` by a
simple remap.

However, the 15-episode sequential robustness protocol is still not a clean
pass. With fixed remapping and frozen policy, final five-episode windows were:

| Remap | Initial post-damage mean | Final post-damage mean | Status |
| --- | ---: | ---: | --- |
| `1.6` | `568.60` | `589.26` | fail |
| `1.7` | `591.93` | `574.08` | fail |
| `1.75` | `586.67` | `569.08` | fail |
| `2.0` | `574.53` | `598.44` | fail |

Conclusion: known action remapping can recover the damaged Walker2d policy in
direct evaluation, but the current online/sequential recovery experiment is
still threshold-sensitive and does not yet provide a robust final-window pass.
The next step is to infer the remap online from transition error or evaluate a
more stable remapping controller over more seeds.

## Online Remap Inference

I then tested online action-remap inference using a small CEM-style search over
the damaged leg's command gains. The policy remains fixed. The experiment
starts with clean episodes, applies the same asymmetric damage, and then
chooses candidate remap vectors from online rollout feedback.

Run:

- Damage: `1,1,1,0.5,0.5,0.5`
- Adapted joints: last three Walker action dimensions
- Clean mean return: `953.47`
- First damaged/adaptation episode: `449.32`
- Threshold: `600`
- Threshold crossing: adaptation episode `3`
- Final five adaptation episodes: `645.86`
- Best return: `674.57`
- Best inferred gain vector: `1.0,1.0,1.0,1.34,2.55,1.56`
- Status: pass

This establishes a stricter recovery shape:

`953.47 clean -> 449.32 damaged -> 645.86 recovered`

Important boundary: this is online remap inference from rollout feedback, not
yet a pure transition-error actuator-gain estimator. It is still much closer to
the desired damage-recovery experiment than the earlier uniform actuator-scale
robustness result.

Raw artifacts are archived in:

- `runs/damage_recovery_pilot_20260911.tar.gz`
- `runs/damage_recovery_remap_probe_20260911.tar.gz`
- `runs/damage_recovery_inferred_remap_20260911.tar.gz`
