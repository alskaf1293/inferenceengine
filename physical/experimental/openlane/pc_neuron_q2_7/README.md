# Q2.7 PC Neuron Tile Hardening

This directory contains the Q2.7 fixed-point version of the compact PC neuron
tile flow. It keeps the same one-multiplier FSM structure as the Q4.12 compact
neuron, but narrows the datapath from 16 bits to 9 bits:

```text
Q4.12: signed 16-bit, 12 fractional bits
Q2.7:  signed 9-bit,  7 fractional bits
```

The Python CartPole numeric sweep shows Q2.7 is the smallest passing format in
the current value/policy artifact test:

```text
runs/cartpole_fixed_point_sweep_boundary.md
Q2.7 max abs vs artifact: 0.0195662491980243
tolerance: 0.05
status: pass
```

## N=8,M=1 ReLU Neuron

Command:

```sh
N=8 M=1 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_neuron_core_single_back_q2_7_n8_m1_relu_compact_700x550 \
  RUN_TAG=neuron_core_single_back_q2_7_n8_m1_relu_compact_700x550_drt16 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_neuron_q2_7/scripts/run_q2_7_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_core_single_back_q2_7_n8_m1_relu_compact_700x550/runs/neuron_core_single_back_q2_7_n8_m1_relu_compact_700x550_drt16
```

Final GDS:

```text
/tmp/ol_neuron_core_single_back_q2_7_n8_m1_relu_compact_700x550/runs/neuron_core_single_back_q2_7_n8_m1_relu_compact_700x550_drt16/results/final/gds/neuron_core_single_back_q2_7_n8_m1_relu.gds
```

OpenLane status:

```text
[SUCCESS]: Flow complete.
```

Key metrics:

| Metric | Q2.7 N8/M1 ReLU |
| --- | ---: |
| Die area | `0.385 mm^2` |
| Die dimensions | `700 x 550 um` |
| Runtime | `0h2m57s` |
| Routed runtime | `0h2m3s` |
| Synthesis cells | `3515` |
| Synthesis area | `31666.620800 um^2` |
| TritonRoute violations | `0` |
| Wire length | `142618 um` |
| Vias | `24143` |
| Critical path | `1.50 ns` |
| Magic DRC metrics violations | `1981` |
| Magic DRC manufacturability total | `7921` |
| Antenna pins/nets | `28 / 28` |
| Typical setup/hold | clean |

Comparison against compact Q4.12 N8/M1:

| Metric | Compact Q4.12 | Q2.7 | Reduction |
| --- | ---: | ---: | ---: |
| Synthesis cells | `7533` | `3515` | `53.3%` |
| Synthesis area | `64421.785600 um^2` | `31666.620800 um^2` | `50.8%` |
| Wire length | `481229 um` | `142618 um` | `70.4%` |
| Vias | `52257` | `24143` | `53.8%` |
| Critical path | `3.78 ns` | `1.50 ns` | `60.3%` |
| Antenna pins/nets | `227 / 160` | `28 / 28` | much lower |

Interpretation:

- Q2.7 is a real density win for the compact PC neuron tile.
- The same 700 x 550 um box was used for apples-to-apples comparison, so the
  next physical question is how far the Q2.7 tile can be compacted.
- Detailed routing is clean. The remaining noise is the same class of
  OpenLane/Magic DRC and LEF LVS reporting seen in the Q4.12 macro work, but it
  is materially smaller here.
