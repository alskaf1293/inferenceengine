# CartPole Fixed-Point Numeric Sweep

- artifact: `runs/full_aif_long_replay/seed_43/full_aif_ops.npz`
- kernels: `value, policy, transition, encoder, decoder`
- tolerance: `0.05`
- fp32 max abs vs artifact: `1.3873126314400963e-07`

| Numeric | Bits | Status | Max abs vs artifact | Max abs vs fp32 | Value err | Policy err |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| q4_12 | 16 | `pass` | `0.0011632695309819648` | `0.0011632703244686127` | `0.000683306589171595` | `0.0007870845752320221` |
| q3_8 | 11 | `pass` | `0.032335412678508146` | `0.03233540058135986` | `0.007826630282906644` | `0.018419764995317056` |
| q2_8 | 10 | `fail` | `0.11985903194426872` | `0.11985909938812256` | `0.007826630282906644` | `0.11985903194426872` |
| q2_7 | 9 | `fail` | `0.12376528194426872` | `0.12376534938812256` | `0.012220516015460925` | `0.12376528194426872` |
| q2_6 | 8 | `fail` | `0.09251528194426872` | `0.09251534938812256` | `0.029183965299670378` | `0.09251528194426872` |

## Artifacts
- csv: `runs/full_aif_long_replay/seed_43/fixed_point_sweep.csv`
- json: `runs/full_aif_long_replay/seed_43/fixed_point_sweep.json`
