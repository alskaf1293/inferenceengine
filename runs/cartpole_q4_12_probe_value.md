# CartPole q4_12 Numeric Probe

- status: `pass`
- artifact: `runs/cartpole_online_ops/cartpole_online_ops.npz`
- kernels: `value`
- op_count: `20`
- tolerance: `0.05`
- numeric: `q4_12`

## Error Summary
- fp32 max abs vs artifact: `1.257803912135813e-07`
- q4_12 max abs vs artifact: `0.0005580252554888698`
- q4_12 max abs vs fp32 probe: `0.0005578994750976562`

## Artifacts
- rows_csv: `runs/cartpole_q4_12_probe_value_rows.csv`
- json: `runs/cartpole_q4_12_probe_value.json`
