# CartPole Fixed-Point Numeric Sweep

- artifact: `runs/full_aif_ops_reset/full_aif_ops.npz`
- kernels: `value, policy, transition`
- tolerance: `0.05`
- fp32 max abs vs artifact: `5.6477187371228865e-08`

| Numeric | Bits | Status | Max abs vs artifact | Max abs vs fp32 | Value err | Policy err |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| q4_12 | 16 | `pass` | `0.00017157518963727397` | `0.0001715745311230421` | `0.00014273490819975785` | `0.00015321876532703102` |
| q3_8 | 11 | `pass` | `0.0029657004067977603` | `0.002965700055938214` | `0.0024598464848472877` | `0.0029657004067977603` |
| q3_7 | 10 | `pass` | `0.004356560724109854` | `0.00435656076297164` | `0.004048984908199758` | `0.004356560724109854` |
| q3_6 | 9 | `pass` | `0.007299289107322693` | `0.007299289107322693` | `0.003763515091800242` | `0.007214850944686768` |
| q2_7 | 9 | `pass` | `0.004356560724109854` | `0.00435656076297164` | `0.004048984908199758` | `0.004356560724109854` |

## Artifacts
- csv: `runs/full_aif_ops_reset/fixed_point_sweep_all_local.csv`
- json: `runs/full_aif_ops_reset/fixed_point_sweep_all_local.json`
