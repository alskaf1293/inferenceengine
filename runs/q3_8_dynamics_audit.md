# Fixed-Point Dynamics Audit

- numeric: `q3_8`
- tolerance: `0.05`
- artifacts: `9`

| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `runs/cartpole_online_ops/cartpole_online_ops.npz` | 40 | `value,policy` | `pass` | `0.0195662492` | `0` | `0` | `2.3515625` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.609375` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.609375` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.609375` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | 150 | `value,policy,transition,encoder,decoder` | `pass` | `0.0323354127` | `6` | `5.44771105e-05` | `4.83984375` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.609375` |
| `runs/full_aif_ops/full_aif_ops.npz` | 26 | `value,policy,transition` | `pass` | `0.0137652604` | `0` | `0` | `2.62890625` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | 26 | `value,policy,transition` | `pass` | `0.00296570041` | `0` | `0` | `2.63671875` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.609375` |

## Worst Error By Kernel

| Artifact | Kernel | Max abs |
| --- | --- | ---: |
| `runs/cartpole_online_ops/cartpole_online_ops.npz` | `policy` | `0.0195662492` |
| `runs/cartpole_online_ops/cartpole_online_ops.npz` | `value` | `0.0105677909` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `decoder` | `0.0122524186` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `encoder` | `0.00319863755` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `transition` | `0.00344504339` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `value` | `0.0033107448` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `decoder` | `0.0122524186` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `encoder` | `0.00319863755` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `transition` | `0.00344504339` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `value` | `0.00381099108` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `decoder` | `0.0122524186` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `encoder` | `0.00319863755` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `transition` | `0.00344504339` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `value` | `0.00384838762` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `decoder` | `0.0323354127` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `encoder` | `0.00620871384` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `policy` | `0.018419765` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `transition` | `0.00519152412` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `value` | `0.00782663028` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `decoder` | `0.0122524186` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `encoder` | `0.00319863755` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `transition` | `0.00344504339` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `value` | `0.00381099108` |
| `runs/full_aif_ops/full_aif_ops.npz` | `policy` | `0.0137652604` |
| `runs/full_aif_ops/full_aif_ops.npz` | `transition` | `0.00479240873` |
| `runs/full_aif_ops/full_aif_ops.npz` | `value` | `0.00780338768` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | `policy` | `0.00296570041` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | `transition` | `0.00233398654` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | `value` | `0.00245984648` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `decoder` | `0.0122524186` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `encoder` | `0.00319863755` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `transition` | `0.00344504339` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `value` | `0.00384838762` |

- csv: `runs/q3_8_dynamics_audit.csv`
- json: `runs/q3_8_dynamics_audit.json`
