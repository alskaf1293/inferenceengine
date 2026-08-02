# Full-AIF Fixed-Point Sweep Across Local Artifacts

| Artifact | Ops | Kernels | q4_12 | q3_8 | q3_7 | q3_6 | q2_7 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `runs/full_aif_algorithm1_ops/full_aif_ops.npz` | 50 | `decoder,encoder,policy,transition,value` | `pass 0.0008725` | `pass 0.0136` | `pass 0.0136` | `pass 0.04527` | `pass 0.0136` |
| `runs/full_aif_five_ops/full_aif_ops.npz` | 50 | `decoder,encoder,policy,transition,value` | `pass 0.0008725` | `pass 0.0136` | `pass 0.0136` | `pass 0.04527` | `pass 0.0136` |
| `runs/full_aif_long_replay/seed_42/full_aif_ops.npz` | 50 | `decoder,encoder,policy,transition,value` | `pass 0.0008725` | `pass 0.0136` | `pass 0.0136` | `pass 0.04527` | `pass 0.0136` |
| `runs/full_aif_long_replay/seed_43/full_aif_ops.npz` | 150 | `decoder,encoder,policy,transition,value` | `pass 0.001163` | `pass 0.03234` | `pass 0.02912` | `pass 0.04475` | `fail 0.1238` |
| `runs/full_aif_mixed_ops/full_aif_ops.npz` | 50 | `decoder,encoder,policy,transition,value` | `pass 0.0008725` | `pass 0.0136` | `pass 0.0136` | `pass 0.04527` | `pass 0.0136` |
| `runs/full_aif_ops/full_aif_ops.npz` | 26 | `policy,transition,value` | `pass 0.0009444` | `pass 0.01377` | `pass 0.01291` | `fail 0.06045` | `pass 0.01291` |
| `runs/full_aif_ops_reset/full_aif_ops.npz` | 26 | `policy,transition,value` | `pass 0.0001716` | `pass 0.002966` | `pass 0.004357` | `pass 0.007299` | `pass 0.004357` |
| `runs/machine_trace_smoke/full_aif_ops.npz` | 50 | `decoder,encoder,policy,transition,value` | `pass 0.0008725` | `pass 0.0136` | `pass 0.0136` | `pass 0.04527` | `pass 0.0136` |

- json: `runs/full_aif_fixed_point_all_local_summary.json`
