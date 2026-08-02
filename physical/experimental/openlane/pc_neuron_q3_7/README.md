# Q3.7 PC Neuron Tile Hardening

This directory contains the Q3.7 fixed-point version of the compact PC neuron
tile flow. It keeps the same one-multiplier FSM structure as Q4.12/Q2.7, but
uses a signed 10-bit datapath:

```text
Q3.7: signed 10-bit, 7 fractional bits, approximate range [-4, 3.992]
```

The first local full-AIF numeric sweep showed Q3.7 passed the pre-existing
full-AIF artifacts in `runs/` under the `0.05` replay tolerance:

```text
runs/full_aif_fixed_point_all_local_summary.md
Q3.7: 8/8 local full-AIF artifacts pass
worst observed max abs error: 0.029123367386198862
```

A stronger follow-up generated fresh hidden=8 full-AIF artifacts with 400 ops
per seed. Q3.7 failed one of those seeds:

```text
runs/qformat_validation/q3_7_hidden8_audit.md
seed_101: pass, max abs 0.03474587712050026
seed_202: fail, max abs 0.1169524257404877
```

So Q3.7 is now demoted to a physical experiment, not the preferred
dynamics-preserving product format. The current stronger numeric candidate is
Q4.10, which passed the same fresh hidden=8 artifacts with zero clipping:

```text
runs/qformat_validation/q4_10_hidden8_audit.md
seed_101: pass, max abs 0.004607066235174262
seed_202: pass, max abs 0.007384480814917271
```

## N=8,M=1 ReLU Neuron

Command:

```sh
N=8 M=1 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_neuron_core_single_back_q3_7_n8_m1_relu_compact_700x550 \
  RUN_TAG=neuron_core_single_back_q3_7_n8_m1_relu_compact_700x550_drt16 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_neuron_q3_7/scripts/run_q3_7_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_core_single_back_q3_7_n8_m1_relu_compact_700x550/runs/neuron_core_single_back_q3_7_n8_m1_relu_compact_700x550_drt16
```

Final GDS:

```text
/tmp/ol_neuron_core_single_back_q3_7_n8_m1_relu_compact_700x550/runs/neuron_core_single_back_q3_7_n8_m1_relu_compact_700x550_drt16/results/final/gds/neuron_core_single_back_q3_7_n8_m1_relu.gds
```

OpenLane status:

```text
[SUCCESS]: Flow complete.
```

Key metrics:

| Metric | Q3.7 N8/M1 ReLU |
| --- | ---: |
| Die area | `0.385 mm^2` |
| Die dimensions | `700 x 550 um` |
| Runtime | `0h3m33s` |
| Routed runtime | `0h2m28s` |
| Synthesis cells | `4028` |
| Synthesis area | `36014.540800 um^2` |
| TritonRoute violations | `0` |
| Wire length | `164113 um` |
| Vias | `27517` |
| Critical path | `1.82 ns` |
| Magic DRC metrics violations | `2025` |
| Magic DRC manufacturability total | `8097` |
| Antenna pins/nets | `31 / 30` |
| Typical setup/hold | clean |
| LEF LVS log | clean |

Comparison:

| Metric | Compact Q4.12 | Q3.7 | Q2.7 |
| --- | ---: | ---: | ---: |
| Numeric replay status | strong reference | fails fresh hidden=8 full-AIF | fails long full-AIF |
| Datapath bits | `16` | `10` | `9` |
| Synthesis cells | `7533` | `4028` | `3515` |
| Synthesis area | `64421.785600 um^2` | `36014.540800 um^2` | `31666.620800 um^2` |
| Wire length | `481229 um` | `164113 um` | `142618 um` |
| Vias | `52257` | `27517` | `24143` |
| Critical path | `3.78 ns` | `1.82 ns` | `1.50 ns` |
| Antenna pins/nets | `227 / 160` | `31 / 30` | `28 / 28` |

Measured Q3.7 reduction versus compact Q4.12:

```text
Synthesis cells: 7533 -> 4028 = 46.5% fewer
Synthesis area:  64421.785600 -> 36014.540800 um^2 = 44.1% smaller
Wire length:     481229 -> 164113 um = 65.9% shorter
Vias:            52257 -> 27517 = 47.3% fewer
```

Interpretation:

- Q3.7 is a useful compact physical data point, but the fresh hidden=8 full-AIF
  validation demotes it from the main dynamics-preserving target.
- Q2.7 remains useful as an aggressive lower-bound experiment, but it is not
  the main dynamics-preserving target.
- The next dynamics-preserving physical target should be Q4.10 unless a broader
  closed-loop study shows a lower format is safe.
