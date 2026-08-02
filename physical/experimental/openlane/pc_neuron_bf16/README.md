# BF16 PC Neuron Tile Hardening

This directory contains the BF16 hard-macro tile flow for
`neuron_core_single_back_bf16`. This is the correction to the flat BF16 layer
experiment: harden one neuron tile first, then build stream layers from repeated
clean tiles.

## Generator

```sh
physical/experimental/openlane/pc_neuron_bf16/scripts/generate_bf16_neuron.py
physical/experimental/openlane/pc_neuron_bf16/scripts/run_bf16_neuron.sh
```

The first target is the CartPole bottom-layer neuron:

```text
N=8
M=1
ACT=relu
fixed theta preset at macro boundary
mutable theta state inside the neuron
hard clamp enabled
```

## First Run: N8 M1 ReLU

Command:

```sh
N=8 M=1 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_neuron_core_single_back_bf16_n8_m1_relu \
  RUN_TAG=neuron_core_single_back_bf16_n8_m1_relu_drt16 \
  CPUS=2 MEMORY=16g \
  physical/experimental/openlane/pc_neuron_bf16/scripts/run_bf16_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_core_single_back_bf16_n8_m1_relu/runs/neuron_core_single_back_bf16_n8_m1_relu_drt16
```

OpenLane status:

```text
[SUCCESS]: Flow complete.
```

Final artifacts were generated:

```text
results/final/def/neuron_core_single_back_bf16_n8_m1_relu.def
results/final/gds/neuron_core_single_back_bf16_n8_m1_relu.gds
results/final/lef/neuron_core_single_back_bf16_n8_m1_relu.lef
results/final/lib/neuron_core_single_back_bf16_n8_m1_relu.lib
results/final/sdf/neuron_core_single_back_bf16_n8_m1_relu.sdf
results/final/spef/neuron_core_single_back_bf16_n8_m1_relu.spef
results/final/verilog/gl/neuron_core_single_back_bf16_n8_m1_relu.v
```

Key metrics from `reports/metrics.csv`:

| Metric | Value |
| --- | ---: |
| Runtime | `0h16m24s` |
| Routed runtime | `0h7m43s` |
| Synthesis cells | `13246` |
| Synthesis area | `109723.984000 um^2` |
| Core area | `12282499.8912 um^2` |
| DRT components | `191347` |
| Boundary bits | `682` |
| TritonRoute violations | `0` |
| Wire length | `1170001 um` |
| Vias | `95112` |
| Typical internal power | `0.059 W` |
| Typical switching power | `0.135 W` |
| Suggested clock | `10 MHz` |
| Critical path | `69.01 ns` |

Signoff gaps:

- Magic DRC is not clean. The manufacturability report summarizes `46717`
  Magic DRC violations dominated by standard-cell well/tap/diffusion checks.
- Antenna is not clean: `411` pin violations and `332` net violations.
- Timing is not signoff clean at the current `100 ns` clock. OpenLane reports
  no setup violations at the typical corner, but max slew/fanout/capacitance and
  hold violations remain.
- LVS reporting needs follow-up. The manufacturability report ends with
  `Design is LVS clean`, but `metrics.csv` still reports parser-level
  `lvs_total_errors=9453`; treat LVS as needing explicit audit before signoff.

## Interpretation

This proves the BF16 neuron-tile direction is viable enough to continue:

- the fixed-shape BF16 neuron macro reaches final routed views,
- detailed route reaches `0` TritonRoute violations,
- the tile is much smaller than the flat BF16 stream layer physical problem.

This does not yet prove a signoff-clean tile. The next work is signoff cleanup
and then building a stream layer from two instances of this hard macro plus the
small stream scheduler.

## Q4.12 Direction

`Q4.12_PROBE.md` records the first fixed-point behavior probe. The CartPole
online-PC artifact passes with `Q4.12` quantization:

- value kernel max abs vs artifact: `0.0005580252554888698`
- value/policy max abs vs artifact: `0.0008084294095633826`

That is far below the existing `0.05` BF16 chip tolerance and is the current
best reason to build a compact fixed-point neuron/layer RTL path.
