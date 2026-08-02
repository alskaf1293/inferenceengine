# Fixed-Point Dynamics Audit

- numeric: `q4_10`
- tolerance: `0.05`
- artifacts: `2`

| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.00460706624` | `0` | `0` | `3.91308594` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.00738448081` | `0` | `0` | `3.55175781` |

## Worst Error By Kernel

| Artifact | Kernel | Max abs |
| --- | --- | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `decoder` | `0.00460706624` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `encoder` | `0.00190647833` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `policy` | `0.0042029448` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `transition` | `0.00199318506` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `value` | `0.00434985975` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `decoder` | `0.00368227101` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `encoder` | `0.00732694903` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `policy` | `0.00418883469` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `transition` | `0.00175937458` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `value` | `0.00738448081` |

- csv: `runs/qformat_validation/q4_10_hidden8_audit.csv`
- json: `runs/qformat_validation/q4_10_hidden8_audit.json`
