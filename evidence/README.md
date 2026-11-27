# Experiment evidence

These results were recovered from Git history. The tracked files preserve the historical values and paths. The repository now stores the artifacts under `evidence/`.

| Evidence | Source | Result and scope |
| --- | --- | --- |
| CartPole translation | `5eb3a21:CHAT_HANDOFF.md` | The ledger reports a mean final-50 training return of 270.37 across seeds 1, 7, 21, 42, and 84 after 2,000 episodes. |
| Pendulum learned-G control | `f3c30f6:TASK_LADDER.md` | Ledger-reported final returns were −201.53, −158.12, and −987.52 for seeds 42, 7, and 13. The first two passed the historical criterion. |
| TD3 comparisons | `3677547:python_runs/` | Five-seed HalfCheetah and Reacher curves, summaries, and aggregates, plus historical InvertedPendulum records. At 100k HalfCheetah steps the plain TD3 and sign-transformed backprop runs had identical mean final evaluation returns of 3,796.31. The PC variant reached 3,804.80. On Reacher the corresponding means were −8.98, −8.98, and −9.58. |
| Walker fall training and evaluation | [Tracked artifacts](rl_aif_equivalence/) from `5bacc0ef` | The checkpoint was continued for 500k steps with replay and fallen resets. Mean evaluation return was 4,789.38. The checkpoint failed the separate six-pose recovery gate. |
| Walker M3 live adaptation | [Tracked run](millidge_m3/m3_from_start_live_batch1_seed7_100k.json) from `0e9fa55` | A transferred gait went from 2,176.119 to 2,178.787 mean return after 100k one-transition updates. All five evaluations reached 1,000 steps. The original input path was `/tmp/m0_candidate.zip`. The recovered `.pt` stores the final state. |
| Walker M3 neutral attempts | `d0671fae:EXPERIMENT_RESULTS.md`, “Neutral Walker M3 Attempt” | Two ledger-reported 100k live-transition attempts ended at 249.861 and 277.190 mean return against a 1,500 gait threshold. |
| AVG smoke | `fb68b61:EXPERIMENT_RESULTS.md`, “Unmodified upstream AVG runner” | The ledger reports 1,000 Walker2d-v4 transitions and 1,000 optimizer steps per parameter for both networks. This establishes the scope of the recorded execution check. |

## Walker replay ablations

These results are transcribed from `d0671fae:EXPERIMENT_RESULTS.md`. The corresponding raw files cited by these sections are absent from that tracked snapshot. The historical commands and exact options are available there.

- **Actor and batch size.** The variational actor passed the 1,500 mean-return gate at batch sizes 256, 64, and 16, with means of 2,561.339, 2,282.997, and 2,783.921. Batches 8, 4, and 1 ended at 764.474, 526.256, and 234.388. Every batch size used random replay.
- **Transition-surprise scaling.** The summed unit-weight error run ended at −20.0757 after 100k steps. Two dimension-normalized runs also missed the threshold. Precision-gated mean error reached 3,141.2503, 3,026.9189, and 853.8462 at 300k for seeds 1, 7, and 42.
- **Stability and controls.** A policy update every second batch passed on seeds 1 and 42 and failed on seed 7. Lowering the policy learning rate to 0.0001 passed the final common 20-episode test on all three seeds, with means of 1,902.3913, 3,596.6311, and 2,630.9996. Temporary collapse remained visible during training.
- **Observation model.** The replay-based seed-7 observer run reported 2,209.1587 at 300k steps. The autoencoder ran as an auxiliary observer. The controller consumed the original observations.
- **Uncertainty.** The five-head observer registered increases in average disagreement around two collapse windows. At the seed-42 collapse its action-level correlation with absolute G error was 0.0655, versus 0.0520 for the shuffled control. It failed the ranking test. No policy gate was evaluated.
- **Recovery attribution.** The historical continuous push recovery used a transferred gait and fixed-point policy state. Its frozen control failed before the perturbation, so the trial could not isolate the effect of adaptation. The software fall-pose evaluator and gravity perturbation probe offer distinct tests with their own conditions.

The TD3 curves support matched comparisons within each recorded environment. The available AIF, SAC, TD3, and AVG records use different training and evaluation protocols, so a cross-algorithm ranking would require a common benchmark.
