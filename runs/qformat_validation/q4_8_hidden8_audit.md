# Fixed-Point Dynamics Audit

- numeric: `q4_8`
- tolerance: `0.05`
- artifacts: `2`

| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.0402781832` | `0` | `0` | `3.9296875` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `fail` | `0.116952426` | `0` | `0` | `3.58984375` |

## Worst Error By Kernel

| Artifact | Kernel | Max abs |
| --- | --- | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `decoder` | `0.0402781832` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `encoder` | `0.0154102894` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `policy` | `0.0245771628` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `transition` | `0.0089759029` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `value` | `0.025923639` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `decoder` | `0.116952426` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `encoder` | `0.0479504055` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `policy` | `0.0373605274` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `transition` | `0.00793384902` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `value` | `0.0347282308` |

- csv: `runs/qformat_validation/q4_8_hidden8_audit.csv`
- json: `runs/qformat_validation/q4_8_hidden8_audit.json`
