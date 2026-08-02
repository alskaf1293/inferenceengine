# Fixed-Point Dynamics Audit

- numeric: `q4_7`
- tolerance: `0.05`
- artifacts: `2`

| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.0347458771` | `0` | `0` | `3.9140625` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `fail` | `0.116952426` | `0` | `0` | `3.6015625` |

## Worst Error By Kernel

| Artifact | Kernel | Max abs |
| --- | --- | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `decoder` | `0.0347458771` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `encoder` | `0.0159316433` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `policy` | `0.0316709513` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `transition` | `0.0122100582` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `value` | `0.0314299425` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `decoder` | `0.116952426` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `encoder` | `0.0479504055` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `policy` | `0.0436627278` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `transition` | `0.0118069573` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `value` | `0.0287658331` |

- csv: `runs/qformat_validation/q4_7_hidden8_audit.csv`
- json: `runs/qformat_validation/q4_7_hidden8_audit.json`
