# Q4.12 PC Neuron Tile Hardening

This directory contains the fixed-point Q4.12 hard-macro tile flow for
`neuron_core_single_back_q4_12`.

Q4.12 keeps the same local PC tick structure used by the BF16 neuron tile:
prediction, error, backward signal, weight update, and state update. The change
is the numeric representation: signed 16-bit fixed point with 12 fractional
bits, replacing BF16/HardFloat arithmetic.

## Numeric Baseline Status

Fresh hidden=8 full-AIF replay validation now sets the compact numeric baseline:

```text
runs/qformat_validation/README.md
```

Current verdict:

| Format | Role |
| --- | --- |
| `Q4.12` | safest fixed-point reference |
| `Q4.10` | safe compact baseline for the next hardware path |
| `Q3.7` | useful compact physical experiment, but failed fresh hidden=8 full-AIF |
| `Q2.7` | too aggressive for dynamics preservation |

The concern is real: below Q4.10, the fresh hidden=8 full-AIF checks show
decoder drift even when there is no clipping. So larger network work should
continue from Q4.10 first, not Q3.7/Q2.7.

## Generator

```sh
physical/experimental/openlane/pc_neuron_q4_12/scripts/generate_q4_12_neuron.py
physical/experimental/openlane/pc_neuron_q4_12/scripts/run_q4_12_neuron.sh
```

The first comparison target is the same CartPole bottom-layer neuron shape used
for the BF16 tile:

```text
N=8
M=1
ACT=relu
fixed theta preset at macro boundary
mutable theta state inside the neuron
hard clamp enabled
```

## RTL Status

The standalone RTL smoke test passes:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_q4_12_neuron_smoke.sv \
  tb_q4_12_neuron_smoke \
  03_rtl/nc_neuralcomputer_q4_12.sv
```

This is not yet full artifact equivalence. The Python probe has already shown
that CartPole value/policy kernels survive Q4.12 quantization to below the
existing `0.05` tolerance; the RTL currently proves the tile datapath compiles
and executes a PC tick.

## OpenLane Runs: N8 M1 ReLU

### Naive Baseline

Command:

```sh
N=8 M=1 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_neuron_core_single_back_q4_12_n8_m1_relu \
  RUN_TAG=neuron_core_single_back_q4_12_n8_m1_relu_drt16 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_neuron_q4_12/scripts/run_q4_12_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_core_single_back_q4_12_n8_m1_relu/runs/neuron_core_single_back_q4_12_n8_m1_relu_drt16
```

OpenLane status:

```text
[SUCCESS]: Flow complete.
```

Final artifacts were generated:

```text
results/final/def/neuron_core_single_back_q4_12_n8_m1_relu.def
results/final/gds/neuron_core_single_back_q4_12_n8_m1_relu.gds
results/final/lef/neuron_core_single_back_q4_12_n8_m1_relu.lef
results/final/lib/neuron_core_single_back_q4_12_n8_m1_relu.lib
results/final/sdf/neuron_core_single_back_q4_12_n8_m1_relu.sdf
results/final/spef/neuron_core_single_back_q4_12_n8_m1_relu.spef
results/final/verilog/gl/neuron_core_single_back_q4_12_n8_m1_relu.v
```

Key metrics from `reports/metrics.csv` and
`reports/synthesis/1-synthesis.AREA_3.stat.rpt`:

| Metric | Q4.12 N8/M1 ReLU | BF16 N8/M1 ReLU baseline |
| --- | ---: | ---: |
| Runtime | `0h11m58s` | `0h16m24s` |
| Routed runtime | `0h7m29s` | `0h7m43s` |
| Synthesis cells | `15805` | `13246` |
| Synthesis area | `126147.235200 um^2` | `109723.984000 um^2` |
| Core area | `1470938.2464 um^2` | `12282499.8912 um^2` |
| TritonRoute violations | `0` | `0` |
| Wire length | `755590 um` | `1170001 um` |
| Vias | `105200` | `95112` |
| Typical internal power | `0.00159 uW` | `59000 uW` |
| Typical switching power | `0.00237 uW` | `135000 uW` |
| Critical path | `25.17 ns` | `69.01 ns` |

Signoff gaps:

- Magic DRC is not clean. The manufacturability report summarizes `39048`
  Magic DRC violations dominated by standard-cell well/tap/diffusion checks.
- Antenna is not clean: `200` pin violations and `164` net violations.
- LVS is not clean in the OpenLane LEF LVS report; `metrics.csv` reports
  `lvs_total_errors=6874`.
- Timing has no setup or hold violations at the typical corner, but max
  slew/fanout/capacitance checks still report violations.

### Compact One-Multiplier Datapath

The current RTL routes all Q4.12 multiply work through one explicit
phase-selected multiplier datapath. The FSM adds one stored `back_eff` phase;
the smoke-test value is unchanged, and the tick takes one extra internal cycle.

Command:

```sh
N=8 M=1 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_neuron_core_single_back_q4_12_n8_m1_relu_compact_paramcheck \
  RUN_TAG=neuron_core_single_back_q4_12_n8_m1_relu_compact_paramcheck_drt16 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_neuron_q4_12/scripts/run_q4_12_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_core_single_back_q4_12_n8_m1_relu_compact_paramcheck/runs/neuron_core_single_back_q4_12_n8_m1_relu_compact_paramcheck_drt16
```

OpenLane status:

```text
[SUCCESS]: Flow complete.
```

Final artifacts were generated:

```text
results/final/def/neuron_core_single_back_q4_12_n8_m1_relu.def
results/final/gds/neuron_core_single_back_q4_12_n8_m1_relu.gds
results/final/lef/neuron_core_single_back_q4_12_n8_m1_relu.lef
results/final/lib/neuron_core_single_back_q4_12_n8_m1_relu.lib
results/final/sdf/neuron_core_single_back_q4_12_n8_m1_relu.sdf
results/final/spef/neuron_core_single_back_q4_12_n8_m1_relu.spef
results/final/verilog/gl/neuron_core_single_back_q4_12_n8_m1_relu.v
```

Key metrics:

| Metric | Compact Q4.12 | Naive Q4.12 | BF16 baseline |
| --- | ---: | ---: | ---: |
| Runtime | `0h7m3s` | `0h11m58s` | `0h16m24s` |
| Routed runtime | `0h4m6s` | `0h7m29s` | `0h7m43s` |
| RTL `$mul` cells before mapping | `1` | `6` | n/a |
| Synthesis cells | `7533` | `15805` | `13246` |
| Synthesis area | `64421.785600 um^2` | `126147.235200 um^2` | `109723.984000 um^2` |
| TritonRoute violations | `0` | `0` | `0` |
| Wire length | `481229 um` | `755590 um` | `1170001 um` |
| Vias | `52257` | `105200` | `95112` |
| Critical path | `3.78 ns` | `25.17 ns` | `69.01 ns` |
| Antenna pins/nets | `227 / 160` | `200 / 164` | `411 / 332` |
| `metrics.csv` LVS total errors | `3705` | `6874` | `9453` |

Measured reduction from the naive Q4.12 tile:

```text
Synthesis cells: 15805 -> 7533  = 52.3% fewer
Synthesis area:  126147 -> 64422 um^2 = 48.9% smaller
Wire length:     755590 -> 481229 um = 36.3% shorter
Vias:            105200 -> 52257 = 50.3% fewer
```

Measured reduction versus the BF16 tile:

```text
Synthesis cells: 13246 -> 7533 = 43.1% fewer
Synthesis area:  109724 -> 64422 um^2 = 41.3% smaller
Wire length:     1170001 -> 481229 um = 58.9% shorter
Vias:            95112 -> 52257 = 45.1% fewer
```

### Compact Floorplan Sweep

The one-multiplier RTL was then rerouted at tighter macro boxes for the
`N=8,M=1,ACT_KIND=1` CartPole neuron shape.

| Run | Macro box | Box area | OpenDP util | TritonRoute | Wire length | Vias | Critical path | Antenna pins/nets | LVS errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Loose compact | `1800 x 1000 um` | `1.800 mm^2` | `4.47%` | `0` | `481229 um` | `52257` | `3.78 ns` | `227 / 160` | `3705` |
| Compact 900x700 | `900 x 700 um` | `0.630 mm^2` | `13.82%` | `0` | `344623 um` | `51239` | `2.05 ns` | `102 / 89` | `3143` |
| Compact 700x550 | `700 x 550 um` | `0.385 mm^2` | `23.66%` | `0` | `287261 um` | `50573` | `1.31 ns` | `49 / 46` | `2659` |

Current best compact artifact:

```text
/tmp/ol_neuron_core_single_back_q4_12_n8_m1_relu_compact_700x550/runs/neuron_core_single_back_q4_12_n8_m1_relu_compact_700x550_drt16/results/final/gds/neuron_core_single_back_q4_12_n8_m1_relu.gds
```

The compact `700 x 550 um` run is the current default for this exact
`N=8,M=1` generated target. Other shapes still use the looser generated
floorplan until they have their own route-clean compaction points.

Measured reduction from the loose compact floorplan to `700 x 550 um`:

```text
Macro box area: 1.800 -> 0.385 mm^2 = 78.6% smaller
Wire length:    481229 -> 287261 um = 40.3% shorter
Antenna:        227 / 160 -> 49 / 46
LVS errors:     3705 -> 2659
```

Remaining signoff gaps:

- Magic DRC is not clean. The manufacturability report summarizes `13866`
  Magic DRC violations dominated by standard-cell well/tap/diffusion checks;
  `metrics.csv` reports `Magic_violations=3467`.
- Antenna is not clean: `49` pin violations and `46` net violations.
- LVS is not clean in the OpenLane LEF LVS report; `metrics.csv` reports
  `lvs_total_errors=2659`.
- Timing has no setup or hold violations at the typical corner, but max
  slew/fanout/capacitance checks still report violations.

## Interpretation

The Q4.12 path now proves three things:

- the fixed-point neuron RTL compiles and executes a PC tick,
- the same source can go through OpenLane to final GDS/LEF/LIB/DEF views,
- the one-multiplier datapath fixes the first area-scaling mistake.

This still is not a full network product chip. The next scaling proof is to
assemble a Q4.12 layer from compact neuron tiles and check whether area grows
approximately linearly with neuron count.
