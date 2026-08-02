# Q-Format Dynamics Validation

This directory contains fresh hidden=8 full-AIF validation artifacts generated
after the Q3.7 neuron routed successfully. The goal was to test whether Q3.7
actually preserves PC dynamics beyond the earlier local replay set.

Generated artifacts:

```text
runs/qformat_validation/seed_101/full_aif_ops.npz
runs/qformat_validation/seed_202/full_aif_ops.npz
```

Both artifacts use:

```text
hidden=8
episodes=2
max_steps_per_episode=8
full-AIF value/policy/transition/encoder/decoder PC kernels
continuous PC state
400 exported online PC ops
```

## Result

| Format | Bits | Seed 101 | Seed 202 | Verdict |
| --- | ---: | ---: | ---: | --- |
| Q3.7 | 10 | pass `0.034745877` | fail `0.116952426` | not safe enough |
| Q3.8 | 11 | pass `0.040278183` | fail `0.116952426` | not safe enough |
| Q4.7 | 11 | pass `0.034745877` | fail `0.116952426` | not safe enough |
| Q4.8 | 12 | pass `0.040278183` | fail `0.116952426` | not safe enough |
| Q4.9 | 13 | pass `0.022904486` | fail `0.104880805` | not safe enough |
| Q4.10 | 14 | pass `0.004607066` | pass `0.007384481` | current safe candidate |
| Q4.11 | 15 | pass `0.032953964` | pass `0.009426964` | safe, but larger |
| Q4.12 | 16 | pass `0.001644786` | pass `0.003526877` | reference |

Q3.7 did not clip on these fresh artifacts, so its failure is not a range
failure. It is precision/drift in the decoder path.

Current conclusion:

```text
Q3.7 routes and is compact, but does not preserve the stronger hidden=8
full-AIF dynamics gate.

Q4.10 is the smallest tested format that passes the fresh hidden=8 full-AIF
gate with zero clipping.
```
