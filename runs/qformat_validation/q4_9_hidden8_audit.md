# Fixed-Point Dynamics Audit

- numeric: `q4_9`
- tolerance: `0.05`
- artifacts: `2`

| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.022904486` | `0` | `0` | `3.89453125` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `fail` | `0.104880805` | `0` | `0` | `3.51757812` |

## Worst Error By Kernel

| Artifact | Kernel | Max abs |
| --- | --- | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `decoder` | `0.0114430037` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `encoder` | `0.0114121067` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `policy` | `0.0152040487` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `transition` | `0.0046959721` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `value` | `0.022904486` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `decoder` | `0.104880805` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `encoder` | `0.0340808445` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `policy` | `0.0325091472` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `transition` | `0.00658368744` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `value` | `0.0101936442` |

- csv: `runs/qformat_validation/q4_9_hidden8_audit.csv`
- json: `runs/qformat_validation/q4_9_hidden8_audit.json`
