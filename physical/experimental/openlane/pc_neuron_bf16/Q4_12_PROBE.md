# Q4.12 PC Numeric Probe

Experiment date: 2026-07-31

## Target

Test whether the CartPole online-PC dynamics survive a first fixed-point target:

```text
Q4.12 signed fixed point
16 total bits
12 fractional bits
range approximately [-8, 7.999755859375]
resolution 1/4096 = 0.000244140625
```

This probe uses the same software replay path as the BF16 probe and explicitly
quantizes PC state/datapath cuts at tick boundaries. It is a behavior gate, not
yet fixed-point RTL.

## Commands

Value-kernel path:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/bf16_probe.py \
  --numeric q4_12 \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
  --kernels value \
  --tolerance 0.05 \
  --out-json runs/cartpole_q4_12_probe_value.json \
  --out-md runs/cartpole_q4_12_probe_value.md \
  --rows-csv runs/cartpole_q4_12_probe_value_rows.csv
```

All available kernels in the artifact:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/bf16_probe.py \
  --numeric q4_12 \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
  --kernels all \
  --tolerance 0.05 \
  --out-json runs/cartpole_q4_12_probe_all.json \
  --out-md runs/cartpole_q4_12_probe_all.md \
  --rows-csv runs/cartpole_q4_12_probe_all_rows.csv
```

## Results

| Probe | Kernels | Max abs vs artifact | Max abs vs fp32 probe | Status |
| --- | --- | ---: | ---: | --- |
| value | `value` | `0.0005580252554888698` | `0.0005578994750976562` | pass |
| all | `value, policy` | `0.0008084294095633826` | `0.0008084774017333984` | pass |

Both runs pass the existing `0.05` BF16 chip tolerance by a wide margin.

## Interpretation

For this CartPole online-PC artifact, `Q4.12` preserves the replayed PC dynamics
much better than the tolerance required by the BF16 chip-wrapper comparison.

This does not prove every sensorimotor benchmark survives fixed point. It does
justify building the first fixed-point neuron/layer RTL target around `Q4.12`
instead of continuing to scale BF16 arithmetic per neuron.
