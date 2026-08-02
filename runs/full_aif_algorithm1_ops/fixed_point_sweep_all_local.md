# CartPole Fixed-Point Numeric Sweep

- artifact: `runs/full_aif_algorithm1_ops/full_aif_ops.npz`
- kernels: `value, policy, transition, encoder, decoder`
- tolerance: `0.05`
- fp32 max abs vs artifact: `1.2793008652423055e-07`

| Numeric | Bits | Status | Max abs vs artifact | Max abs vs fp32 | Value err | Policy err |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| q4_12 | 16 | `pass` | `0.0008725230141071183` | `0.0008726119995117188` | `0.0004025034160570762` | `0.0008725230141071183` |
| q3_8 | 11 | `pass` | `0.013596372406409873` | `0.013596415519714355` | `0.003310744797970333` | `0.013596372406409873` |
| q3_7 | 10 | `pass` | `0.013596372406409873` | `0.013596415519714355` | `0.007216994797970333` | `0.013596372406409873` |
| q3_6 | 9 | `pass` | `0.04527005511089288` | `0.04526996612548828` | `0.01953191206101143` | `0.04527005511089288` |
| q2_7 | 9 | `pass` | `0.013596372406409873` | `0.013596415519714355` | `0.007216994797970333` | `0.013596372406409873` |

## Artifacts
- csv: `runs/full_aif_algorithm1_ops/fixed_point_sweep_all_local.csv`
- json: `runs/full_aif_algorithm1_ops/fixed_point_sweep_all_local.json`
