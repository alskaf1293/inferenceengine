# Fixed-Point Dynamics Audit

- numeric: `q3_7`
- tolerance: `0.05`
- artifacts: `9`

| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `runs/cartpole_online_ops/cartpole_online_ops.npz` | 40 | `value,policy` | `pass` | `0.0195662492` | `0` | `0` | `2.328125` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.6015625` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.6015625` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.6015625` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | 150 | `value,policy,transition,encoder,decoder` | `pass` | `0.0291233674` | `6` | `5.44771105e-05` | `4.828125` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.6015625` |
| `runs/full_aif_ops/full_aif_ops.npz` | 26 | `value,policy,transition` | `pass` | `0.0129073118` | `0` | `0` | `2.609375` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | 26 | `value,policy,transition` | `pass` | `0.00435656072` | `0` | `0` | `2.6171875` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | 50 | `value,policy,transition,encoder,decoder` | `pass` | `0.0135963724` | `0` | `0` | `2.6015625` |

## Worst Error By Kernel

| Artifact | Kernel | Max abs |
| --- | --- | ---: |
| `runs/cartpole_online_ops/cartpole_online_ops.npz` | `policy` | `0.0195662492` |
| `runs/cartpole_online_ops/cartpole_online_ops.npz` | `value` | `0.0170717679` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `decoder` | `0.0087438575` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `encoder` | `0.00958662902` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `transition` | `0.00511235211` |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | `value` | `0.0072169948` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `decoder` | `0.0087438575` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `encoder` | `0.00958662902` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `transition` | `0.00511235211` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | `value` | `0.0064251035` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `decoder` | `0.0087438575` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `encoder` | `0.00958662902` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `transition` | `0.00511235211` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | `value` | `0.0062344579` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `decoder` | `0.0291233674` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `encoder` | `0.00790313705` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `policy` | `0.0222027819` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `transition` | `0.00672247915` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | `value` | `0.012220516` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `decoder` | `0.0087438575` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `encoder` | `0.00958662902` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `transition` | `0.00511235211` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | `value` | `0.0064251035` |
| `runs/full_aif_ops/full_aif_ops.npz` | `policy` | `0.0129073118` |
| `runs/full_aif_ops/full_aif_ops.npz` | `transition` | `0.00417774805` |
| `runs/full_aif_ops/full_aif_ops.npz` | `value` | `0.00787949905` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | `policy` | `0.00435656072` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | `transition` | `0.00417774805` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | `value` | `0.00404898491` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `decoder` | `0.0087438575` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `encoder` | `0.00958662902` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `policy` | `0.0135963724` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `transition` | `0.00511235211` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | `value` | `0.0062344579` |

- csv: `runs/q3_7_dynamics_audit.csv`
- json: `runs/q3_7_dynamics_audit.json`
