# CartPole q4_12 Numeric Probe

- status: `pass`
- artifact: `runs/cartpole_online_ops/cartpole_online_ops.npz`
- kernels: `value, policy`
- op_count: `40`
- tolerance: `0.05`
- numeric: `q4_12`

## Error Summary
- fp32 max abs vs artifact: `1.5421071197785352e-07`
- q4_12 max abs vs artifact: `0.0008084294095633826`
- q4_12 max abs vs fp32 probe: `0.0008084774017333984`

## Artifacts
- rows_csv: `runs/cartpole_q4_12_probe_all_rows.csv`
- json: `runs/cartpole_q4_12_probe_all.json`
