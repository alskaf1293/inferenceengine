# Fixed-Point Dynamics Audit

- numeric: `q4_12`
- tolerance: `0.05`
- artifacts: `2`

| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.00164478625` | `0` | `0` | `3.88745117` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.00352687654` | `0` | `0` | `3.51297148` |

## Worst Error By Kernel

| Artifact | Kernel | Max abs |
| --- | --- | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `decoder` | `0.000769248478` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `encoder` | `0.00079492453` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `policy` | `0.000967093386` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `transition` | `0.000675121647` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `value` | `0.00164478625` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `decoder` | `0.0015175627` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `encoder` | `0.00352687654` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `policy` | `0.00215882156` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `transition` | `0.00062527471` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `value` | `0.00111397975` |

- csv: `runs/qformat_validation/q4_12_hidden8_audit.csv`
- json: `runs/qformat_validation/q4_12_hidden8_audit.json`
