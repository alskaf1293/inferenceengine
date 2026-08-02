# Fixed-Point Dynamics Audit

- numeric: `q4_11`
- tolerance: `0.05`
- artifacts: `2`

| Artifact | Ops | Kernels | Status | Max err | Clipped | Clip rate | Max preclip |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.0329539644` | `0` | `0` | `3.88720703` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | 400 | `value,policy,transition,encoder,decoder` | `pass` | `0.00942696445` | `0` | `0` | `3.54003906` |

## Worst Error By Kernel

| Artifact | Kernel | Max abs |
| --- | --- | ---: |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `decoder` | `0.0329539644` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `encoder` | `0.00247012676` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `policy` | `0.00185202193` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `transition` | `0.00256889311` |
| `runs/qformat_validation/seed_101/full_aif_ops.npz` | `value` | `0.00248613905` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `decoder` | `0.00245506607` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `encoder` | `0.00942696445` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `policy` | `0.00318083986` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `transition` | `0.00484519574` |
| `runs/qformat_validation/seed_202/full_aif_ops.npz` | `value` | `0.0011713968` |

- csv: `runs/qformat_validation/q4_11_hidden8_audit.csv`
- json: `runs/qformat_validation/q4_11_hidden8_audit.json`
