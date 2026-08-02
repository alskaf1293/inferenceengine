# CartPole Fixed-Point Numeric Sweep

- artifact: `runs/full_aif_long_replay/seed_43/full_aif_ops.npz`
- kernels: `value, policy, transition, encoder, decoder`
- tolerance: `0.05`
- fp32 max abs vs artifact: `1.3873126314400963e-07`

| Numeric | Bits | Status | Max abs vs artifact | Max abs vs fp32 | Value err | Policy err |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| q4_12 | 16 | `pass` | `0.0011632695309819648` | `0.0011632703244686127` | `0.000683306589171595` | `0.0007870845752320221` |
| q3_8 | 11 | `pass` | `0.032335412678508146` | `0.03233540058135986` | `0.007826630282906644` | `0.018419764995317056` |
| q3_7 | 10 | `pass` | `0.029123367386198862` | `0.029123365879058838` | `0.012220516015460925` | `0.022202781944268724` |
| q3_6 | 9 | `pass` | `0.04474836738619886` | `0.04474836587905884` | `0.029183965299670378` | `0.04022854042476798` |
| q2_7 | 9 | `fail` | `0.12376528194426872` | `0.12376534938812256` | `0.012220516015460925` | `0.12376528194426872` |

## Artifacts
- csv: `runs/full_aif_long_replay/seed_43/fixed_point_sweep_all_local.csv`
- json: `runs/full_aif_long_replay/seed_43/fixed_point_sweep_all_local.json`
