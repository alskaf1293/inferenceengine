# CartPole Fixed-Point Numeric Sweep

- artifact: `runs/full_aif_ops/full_aif_ops.npz`
- kernels: `value, policy, transition`
- tolerance: `0.05`
- fp32 max abs vs artifact: `1.1993137905008666e-07`

| Numeric | Bits | Status | Max abs vs artifact | Max abs vs fp32 | Value err | Policy err |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| q4_12 | 16 | `pass` | `0.0009444211329197039` | `0.0009444952011108398` | `0.00031113967985663127` | `0.0009444211329197039` |
| q3_8 | 11 | `pass` | `0.013765260444905447` | `0.013765215873718262` | `0.007803387678017026` | `0.013765260444905447` |
| q3_7 | 10 | `pass` | `0.012907311757919704` | `0.01290738582611084` | `0.007879499054856631` | `0.012907311757919704` |
| q3_6 | 9 | `fail` | `0.06045348955509455` | `0.06045353412628174` | `0.015441165893479686` | `0.06045348955509455` |
| q2_7 | 9 | `pass` | `0.012907311757919704` | `0.01290738582611084` | `0.007879499054856631` | `0.012907311757919704` |

## Artifacts
- csv: `runs/full_aif_ops/fixed_point_sweep_all_local.csv`
- json: `runs/full_aif_ops/fixed_point_sweep_all_local.json`
