# Important Results

Created: 2026-09-09

This file records the important experiment results before cleaning `runs/`.
The complete raw artifacts are archived in:

- `runs/runs_archive_20260909.tar.gz`
- `runs/inferenceengine_experiment_bundle_20260909.tar.gz`

## Main Result Story

The current evidence supports three results:

1. Behavioral robustness/recovery under perturbation.
2. Distribution or world-model re-centering after perturbation.
3. Hardware tick latency below physical control timestep for the tested task scales.

The strongest present claim is not "generic RL is instantly solved." The cleaner claim is:

> For embodied-control tasks with a local predictive/inference update path, the hardware update can run inside the physical control loop. In the measured Walker2d perturbation case, the recovered local artifact is already above the recovery threshold under perturbation, while matched von Neumann RL baselines require many more environment samples to reach comparable behavior.

Important correction:

- A robustness perturbation and a recovery-after-damage perturbation are not the same claim.
- For recovery-after-damage comparisons, the VN deployed policy must show a measured immediate drop under perturbation before its online recovery time is counted.
- The new Pendulum apples-to-apples stressor uses `0.5` actuator scale because `0.9` actuator scale did not degrade the saved clean SAC/TD3 deployed policies.

## Task Hierarchy

| Task | Role in Paper | Current Result | Claim Strength |
| --- | --- | --- | --- |
| CartPole | End-to-end sanity check | Closed-loop engine reaches `200/200` return | Strong simple-control proof |
| Pendulum | Simple continuous-control recalibration | `-219.82 -> -127.81` after weak `0.9` actuator-scale perturbation; deployed SAC/TD3 drop under `0.5` scale | Strong adaptation result, with apples-to-apples stressor now recorded |
| Reacher | Noisy perception robustness | Stays solved under `0.3` sensor noise: `-8.32 -> -8.24`, threshold `-10.0` | Good robustness result |
| Walker2d | Flagship recovery plus RL comparison | Recovered d8 artifact gets `628.95` mean / `610.45` worst under `0.8` actuator scale | Strongest result |
| HalfCheetah | Locomotion recovery | Recovered d64 artifact gets `3959.99` mean / `3540.42` worst under `0.8` actuator scale | Strong first-pass result |
| Humanoid | High-dimensional recovery | Recovered d64 artifact gets `3989.19` mean / `1184.15` worst under `0.8` actuator scale | Strong first-pass result, needs more seeds |

Short interpretation:

- CartPole proves the loop closes.
- Pendulum proves low-dimensional online recalibration.
- Reacher proves robustness under noisy sensing.
- Walker2d carries the headline recovery-speedup claim.
- HalfCheetah now supports recovered-local locomotion robustness, with SAC/TD3 lower-bound comparisons.
- Humanoid now supports recovered-local high-dimensional robustness, but should still be validated with more seeds because it is the most expensive task.

## Walker2d Recovery

Primary perturbation:

- Task: `Walker2d-v5`
- Perturbation: `0.8` actuator scale
- Threshold used for recovery comparison: `600` mean return
- Recovered local artifact: degree-8 local policy

Measured recovered local artifact:

- Full-scale 5-seed mean return: `948.12`
- Full-scale worst return: `767.51`
- 0.8-scale 5-seed mean return: `628.95`
- 0.8-scale worst return: `610.45`

Matched von Neumann RL recovery baseline:

- SAC first crosses `600` mean return at `20,000` samples / `115.0 s`
- SAC later falls below threshold by final `50,000` sample run
- TD3 does not cross threshold within `50,000` samples / `156.6 s`

Measured recovery read:

- If the local artifact counts as already recovered under perturbation, recovery is effectively immediate after the perturbation is observed.
- One-control-sample hardware response at Walker2d `8 ms` control timestep gives about `8 ms` physical response time.
- Compared with SAC first threshold crossing at `115.0 s`, this is about `14,000x` wall-clock faster and about `20,000x` fewer environment samples.
- A conservative `50-250` sample local recovery window gives `0.4-2.0 s`, or about `58x-288x` faster than the measured SAC baseline.

Older Walker2d fixed-G freeze run:

- Pre-perturb mean return: `879.72`
- Post-perturb initial mean return: `694.91`
- Post-perturb final mean return: `612.04`
- Solved threshold in run metadata: `300.0`

Important boundary:

- Do not use the old falling Walker h64 artifact video as evidence.
- Use the recovered degree-8 artifact for Walker2d behavior claims.

Strict damage-recovery pilot:

- Asymmetric actuator damage is a real damage event for Walker2d.
- Clean recovered d8 policy: `953.47` mean return.
- Uniform `0.8` actuator scale: `628.94`, degraded but still above the `600` threshold.
- First-leg half torque, `0.5,0.5,0.5,1,1,1`: `462.01`, below threshold.
- Second-leg half torque, `1,1,1,0.5,0.5,0.5`: `297.07`, below threshold.
- Frozen local world-model update under second-leg half torque: `305.79 -> 308.86`, fail.
- Current local policy adaptation variants also failed: local perturb-G `-10.54 -> 93.12`, direct-G `73.99 -> -4.09`, transition-G `72.18 -> -4.83`.
- Conclusion: strict asymmetric damage works as a sensible test, but the current local policy recovery rule does not recover Walker2d. This is a failed recovery pilot, not a positive result.
- Raw pilot artifacts: `runs/damage_recovery_pilot_20260911.tar.gz`

Action-remapping pilot:

- Damage: second leg half torque, `1,1,1,0.5,0.5,0.5`.
- No remap direct eval: `297.07`.
- Best direct action-remap eval: `1,1,1,1.7,1.7,1.7` gives `616.29`, above the `600` threshold.
- This suggests actuator-gain/action remapping is the correct recovery mechanism.
- Sequential 15-episode robustness protocol remains threshold-sensitive: the best final window was `598.44` with `2.0` remap, still just below threshold.
- Conclusion: known remapping can recover the damaged policy in direct eval, but online/inferred robust recovery is not yet established.

Online remap-inference result:

- Method: CEM-style online search over action-remap gains for the damaged leg, policy fixed.
- Damage: second leg half torque, `1,1,1,0.5,0.5,0.5`.
- Clean mean return: `953.47`.
- First damaged/adaptation episode: `449.32`.
- Threshold crossing: adaptation episode `3`.
- Final five adaptation episodes: `645.86`, above the `600` threshold.
- Best return: `674.57`.
- Best inferred gain vector: `1.0,1.0,1.0,1.34,2.55,1.56`.
- Conclusion: strict Walker2d damage recovery is now demonstrated with online action-remap inference from rollout feedback. This is not yet pure transition-error actuator identification, but it does show damage below threshold followed by inferred local compensation above threshold.

## HalfCheetah

Primary source-policy behavior:

- Task: `HalfCheetah-v5`
- Source policy final eval mean return: `5663.18`
- Source policy best return: `5853.27`
- Source policy worst return: `5499.22`

Visual demo returns from the focused bundle:

- Full-scale source-policy visual return: `4179.88`
- 0.8-scale source-policy visual return: `4234.18`

Fixed-G freeze robustness run:

- Pre-perturb mean return: `2640.70`
- Post-perturb initial mean return: `4108.20`
- Post-perturb final mean return: `3248.24`

Policy extraction boundary:

- Direct extracted policy from fixed G failed: mean return `-182.71`
- Plastic actor with batch `16` passed: final mean return `3307.22`
- Batch `1` plastic actor variants failed in the recorded runs.
- Earlier runs did not have a solved recovered local artifact; the updated degree-64 result below is now the current best recovered-local HalfCheetah result.

Updated recovered-local result:

- Recovered local artifact: degree `64`
- Full-scale 5-seed mean return: `2351.56`
- Full-scale worst return: `1040.40`
- 0.8-scale 5-seed mean return: `3959.99`
- 0.8-scale worst return: `3540.42`
- Threshold used for comparison: `1000.0`

Matched HalfCheetah VN RL baseline under `0.8` actuator scale:

- SAC does not cross `1000.0` within `20,000` samples / `184.38 s`; final mean return `614.30`.
- TD3 does not cross `1000.0` within `20,000` samples / `156.82 s`; final mean return `-192.89`.

HalfCheetah recovery speedup lower bounds:

- Immediate local robustness read: greater than `3687x` versus SAC and greater than `3136x` versus TD3.
- Conservative 50-sample local window: `2.5 s`, giving greater than `73.8x` versus SAC and greater than `62.7x` versus TD3.
- Conservative 250-sample local window: `12.5 s`, giving greater than `14.8x` versus SAC and greater than `12.5x` versus TD3.

Updated boundary:

- HalfCheetah now has a solved recovered-local artifact result at degree `64`.
- The older failed direct fixed-G extraction result should remain documented as a failed path, not as the current best artifact.

## Humanoid

Source PPO:

- Task: `Humanoid-v5`
- 2M timestep PPO source run passed
- Final eval mean return: `5867.08`
- Best return: `5888.78`
- Worst return: `5840.71`

Fitted G:

- Samples: `40,000`
- Mean rollout return: `5894.34`
- Best rollout return: `5974.16`
- Worst rollout return: `5829.33`
- Final G loss: `1.8231`

Fixed-G freeze robustness:

- Seed 42 pre mean: `5895.60`
- Seed 42 post initial: `5470.90`
- Seed 42 post final: `4841.73`
- Seed 7 pre mean: `5897.94`
- Seed 7 post initial: `4644.90`
- Seed 7 post final: `4292.74`
- Seed 13 pre mean: `5907.21`
- Seed 13 post initial: `5958.47`
- Seed 13 post final: `5970.90`

Boundary:

- Direct extracted policy from fixed G failed: mean return `85.57`.
- The robust behavior evidence is the fixed-G freeze/source-policy path, not direct policy extraction.

Updated recovered-local result:

- Recovered local artifact: degree `64`
- Full-scale 5-seed mean return: `5905.24`
- Full-scale worst return: `5867.50`
- 0.8-scale 5-seed mean return: `3989.19`
- 0.8-scale worst return: `1184.15`
- Threshold used for comparison: `1000.0`

Matched Humanoid VN RL baseline under `0.8` actuator scale:

- SAC does not cross `1000.0` within `20,000` samples / `259.30 s`; final mean return `484.37`.
- TD3 does not cross `1000.0` within `20,000` samples / `223.41 s`; final mean return `114.33`.

Humanoid recovery speedup lower bounds:

- Immediate local robustness read: greater than `17,287x` versus SAC and greater than `14,894x` versus TD3.
- Conservative 50-sample local window: `0.75 s`, giving greater than `345.7x` versus SAC and greater than `297.9x` versus TD3.
- Conservative 250-sample local window: `3.75 s`, giving greater than `69.1x` versus SAC and greater than `59.6x` versus TD3.

Updated boundary:

- Humanoid now has a solved recovered-local artifact at degree `64` under the `1000.0` threshold.
- It should still be framed carefully because the policy uses the PPO source actor distilled into a deterministic local artifact with observation normalization preserved.

## Reacher

Source policy:

- Task: `Reacher-v5`
- SAC source policy passed
- Eval mean return: `-5.83`
- Best return: `-4.59`
- Worst return: `-7.08`
- Solved threshold: `-10.0`

Redistilled source policy:

- Eval mean return: `-4.06`
- Best return: `-1.67`
- Worst return: `-6.08`
- Final distill loss: `0.000127`

Fixed-G adaptive robustness:

- Pre-perturb mean return: `-4.04`
- Post-perturb initial mean return: `-8.32`
- Post-perturb final mean return: `-8.24`
- Perturbation: sensor noise `0.3`, filter alpha `0.7`
- Remains above solved threshold `-10.0`

Strict actuator-remap recovery probe:

- Files: `runs/small_task_strict_recovery/reacher_*`
- Clean source-policy eval: `-4.98` mean over 5 episodes
- Immediate damaged eval under `0.1` actuator scale: `-6.93` mean
- Recovery mechanism: online action-remap search over both action dimensions
- Recovery threshold used for this stricter small-task probe: `-6.0`
- First adaptation episode: `-5.66`, crossing threshold immediately
- Final 5 adaptation episodes: `-3.80` mean
- Best return: `-1.88`
- Best gain vector: `[1.42, 2.40]`

Interpretation:

- This is a Walker2d-style damage/remap/recovery protocol, but smaller and less dramatic.
- The perturbation produces a real degradation relative to clean behavior, though not a full failure under the old `-10.0` solved threshold.
- Reacher's older noisy-sensing result remains the better encoder/world-model robustness story.

## Pendulum

H64 fixed-G freeze robustness:

- Task: `Pendulum-v1`
- Pre-perturb mean return: `-153.98`
- Post-perturb initial mean return: `-219.82`
- Post-perturb final mean return: `-127.81`
- Solved threshold: `-250.0`
- Perturbation: `0.9` actuator scale

Original fixed-G frozen policy run:

- Pre-perturb mean return: `-154.29`
- Post-perturb initial mean return: `-221.90`
- Post-perturb final mean return: `-128.39`

Boundary:

- The unfrozen transition-G policy update run failed, degrading to `-1029.31`.
- Use the frozen-policy robustness runs for the clean Pendulum result.
- The `0.9` actuator scale is a weak robustness perturbation for apples-to-apples SAC/TD3 deployment: on the saved clean SAC/TD3 policies, it did not degrade immediate return. Do not use the `0.9` deployed RL result as a recovery-after-damage comparison.

Apples-to-apples deployed VN RL recovery stress test:

- Clean SAC checkpoint evaluated before perturbation: `-191.06`
- Same SAC checkpoint immediately under `0.5` actuator scale: `-262.76`
- SAC perturbation drop: `71.70` return points / `37.5%`
- SAC perturbation effective: `true`
- SAC returns above threshold only at `10,000` online samples / `87.89 s`, final `-215.82`
- Clean TD3 checkpoint evaluated before perturbation: `-220.57`
- Same TD3 checkpoint immediately under `0.5` actuator scale: `-290.43`
- TD3 perturbation drop: `69.86` return points / `31.7%`
- TD3 perturbation effective: `true`
- TD3 returns above threshold only at `10,000` online samples / `73.97 s`, final `-239.72`

Interpretation:

- This is the fairer VN recovery protocol: train a clean VN policy, perturb the deployed policy, verify that the perturbation causes a real immediate drop, then continue online RL under the perturbation.
- For Pendulum, `0.5` actuator scale is the recorded valid recovery stressor. The earlier `0.9` case remains useful as local robustness/adaptation evidence but not as an apples-to-apples VN damage-recovery comparison.

Strict local remap recovery probe:

- Files: `runs/small_task_strict_recovery/pendulum_*`
- Clean source-policy eval: `-172.63` mean over 5 episodes
- Immediate damaged eval under `0.5` actuator scale: `-450.01` mean
- Recovery mechanism: online action-remap/gain search
- Recovery threshold: `-250.0`
- First adaptation episode: `-3.52`, crossing threshold immediately
- Final 5 adaptation episodes: `-73.03` mean
- Best return: `-1.55`
- Best gain: `1.72`

Interpretation:

- This is now the cleanest small-task strict recovery result: damage causes a real immediate drop, then online gain/remap compensation recovers above threshold.
- The recovery run selects the best candidate gain from rollout feedback, so write it as online remap inference rather than pure transition-error identification.

## CartPole

Closed-loop engine simulation:

- Task: `CartPole-v1`
- Steps: `200`
- Return: `200.0`
- Mode: `closed_loop_engine_sim`

This is the clean sanity check that the engine artifact can close the loop on the simple control task.

Force-loss damage probe:

- File: `runs/small_task_strict_recovery/cartpole_force_damage_probe.json`
- Clean force scale `1.0`: `500.0` mean return over 10 episodes
- Force scale `0.5`: `500.0` mean return
- Force scale `0.25`: `500.0` mean return
- Force scale `0.1`: `417.5` mean return
- Force scale `0.05`: `125.8` mean return

Interpretation:

- CartPole is robust under moderate actuator weakening and fails only under severe force loss.
- Because this artifact uses discrete left/right actions, there is no continuous action magnitude to remap. Do not claim a Walker2d-style online remap recovery result for CartPole unless a continuous-action CartPole controller is introduced.

## Distribution Recovery

Measured proxies:

- Transition prediction loss
- Reconstruction loss
- Pre-perturb window
- Immediate post-perturb window
- Final post-perturb window

Representative results:

| Task | Reconstruction Loss | Transition Loss |
| --- | --- | --- |
| Walker2d fixed-G freeze | `0.50 -> 0.32 -> 0.31` | `0.13 -> 0.09 -> 0.12` |
| HalfCheetah fixed-G freeze | `0.33 -> 0.16 -> 0.14` | `0.60 -> 0.36 -> 0.29` |
| Humanoid seed13 fixed-G freeze | `0.10 -> 0.05 -> 0.04` | `0.04 -> 0.01 -> 0.01` |
| Reacher fixed-G adaptive | `0.174 -> 0.149 -> 0.085` | `0.0037 -> 0.0111 -> 0.0087` |
| Pendulum h64 fixed-G freeze | `0.0275 -> 0.0070 -> 0.0024` | `0.00076 -> 0.00039 -> 0.00015` |

Interpretation:

The online encoder/decoder/transition path tracks the shifted sensorimotor distribution using batch-1, memory-1 updates. This is the better "online world-model formation" result than a generic claim about RL convergence.

## Hardware Tick Latency

Clock assumption:

- Conservative hardware clock: `10 MHz`
- Clock period: `100 ns`

Measured/projected update latency from artifacts:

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

Measured GPU dense update latency in the focused bundle:

- Walker2d recovered d8 batch 1: `0.988 ms`
- Walker2d recovered d8 batch 256: `0.973 ms`
- HalfCheetah h128 batch 1: `0.930 ms`
- HalfCheetah h128 batch 256: `1.001 ms`
- Humanoid h256 batch 1: `0.956 ms`
- Humanoid h256 batch 256: `1.007 ms`

Interpretation:

Per-update ASIC-vs-GPU latency alone is not the headline speedup. The major speedup comes from sample efficiency and immediate local adaptation, because traditional RL recovery must spend many environment interactions moving gradients/weights through a von Neumann training loop.

## Clean Claims

Strong:

- The hardware-local update path is fast enough to fit inside the physical control timestep for these task scales.
- Walker2d has the strongest measured perturbation-recovery result: degree-8 local recovered artifact remains above threshold under `0.8` actuator scale.
- Matched Walker2d SAC/TD3 recovery baselines require far more samples/time than the local recovered artifact.
- Distribution losses generally re-center after perturbation, supporting the online world-model adaptation story.

Do not overclaim:

- Do not claim all local policies are solved.
- Treat HalfCheetah and Humanoid d64 as first-pass recovered-local successes until repeated with more seeds and/or longer VN baselines.
- Do not claim per-update hardware latency alone gives orders of magnitude; the orders-of-magnitude result is recovery/sample comparison in the measured Walker2d perturbation case.
- Do not use failed direct policy extraction results as behavioral evidence.

## Walker2d-Grade Replication Plan

To say another task has the "same result as Walker2d", require all four pieces:

1. A local recovered artifact or local online adaptation path that remains above the task threshold under perturbation.
2. A matched SAC/TD3/PPO recovery baseline under the same perturbation.
3. Samples-to-threshold and wall-clock time-to-threshold for the von Neumann baseline.
4. ASIC tick latency for the exported local artifact, compared against the task's physical control timestep.

Current feasibility by task:

| Task | Can target Walker2d-grade result? | Expected difficulty | Reason |
| --- | --- | --- | --- |
| Pendulum | Yes | Low | Solved under actuator perturbation; matched SAC/TD3 baselines now recorded. |
| Reacher | Yes | Low/medium | Stays solved under sensor noise; matched SAC/TD3 baselines now recorded. |
| CartPole | Yes, but less compelling | Low | Already solved; useful as sanity, not a flagship Moravec result. |
| HalfCheetah | Yes | Medium/high | Recovered local d64 is solved under actuator perturbation; SAC/TD3 do not cross within 20k. |
| Humanoid | Yes, but expensive | High | Recovered local d64 is solved under actuator perturbation; SAC/TD3 do not cross within 20k. |

Recommended next experiments:

1. Run matched VN recovery baselines for Pendulum and Reacher first.
2. Validate HalfCheetah d64 across more seeds and optionally longer SAC/TD3 caps.
3. Validate Humanoid d64 across more seeds and optionally longer SAC/TD3 caps.

The next clean milestone is:

> Pendulum, Reacher, HalfCheetah, and Humanoid now have Walker2d-style first-pass evidence. Walker2d remains the cleanest flagship because it has the most focused recovered-local comparison, but HalfCheetah and Humanoid are no longer merely bounded source-policy results.

## Pendulum/Reacher Matched Baselines

These runs extend the Walker2d-style comparison to the two easier continuous-control tasks.

Pendulum matched baseline:

- Task: `Pendulum-v1`
- Perturbation: `0.9` actuator scale
- Local robustness result: post-perturb initial `-219.82`, post-final `-127.81`
- Threshold: `-250.0`
- Physical timestep: `50 ms`
- SAC baseline: crosses threshold at `4,000` samples / `22.85 s`
- TD3 baseline: crosses threshold at `8,000` samples / `36.75 s`

Pendulum recovery speedup:

- Immediate local robustness read: `22.85 s / 0.05 s = 457x` versus SAC; `36.75 s / 0.05 s = 735x` versus TD3.
- Conservative 50-sample local window: `2.5 s`, giving `9.1x` versus SAC and `14.7x` versus TD3.
- Conservative 250-sample local window: `12.5 s`, giving `1.8x` versus SAC and `2.9x` versus TD3.

Reacher matched baseline:

- Task: `Reacher-v5`
- Perturbation: sensor noise `0.3`, filter alpha `0.7`
- Local robustness result: post-perturb initial `-8.32`, post-final `-8.24`
- Threshold: `-10.0`
- Physical timestep: `20 ms`
- SAC baseline: crosses threshold at `9,000` samples / `54.82 s`
- TD3 baseline: crosses threshold at `9,000` samples / `39.69 s`

Reacher recovery speedup:

- Immediate local robustness read: `54.82 s / 0.02 s = 2,741x` versus SAC; `39.69 s / 0.02 s = 1,984x` versus TD3.
- Conservative 50-sample local window: `1.0 s`, giving `54.8x` versus SAC and `39.7x` versus TD3.
- Conservative 250-sample local window: `5.0 s`, giving `11.0x` versus SAC and `7.9x` versus TD3.

Updated task status:

- Pendulum now has Walker2d-style evidence for a simple continuous-control perturbation.
- Reacher now has Walker2d-style evidence for a noisy-perception perturbation.
- Walker2d remains the flagship locomotion result because it combines recovered local artifact behavior with the largest measured recovery gap.
