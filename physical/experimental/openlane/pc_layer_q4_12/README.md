# Q4.12 PC Layer Macro Experiments

This directory tests whether compact Q4.12 neuron hard macros can be assembled
into a layer without recreating the BF16/float32 flat-routing blowup.

## K=2,N=8,M=1 ReLU Layer

This target instantiates two compact `N=8,M=1` Q4.12 neuron hard macros:

```text
neuron_core_single_back_q4_12_n8_m1_relu
```

The parent preserves the local PC layer contract:

- shared `x_up_q_flat[127:0]`,
- per-neuron observed/clamp inputs,
- per-neuron bottom back input,
- `x_state_q_flat`,
- emitted `KxN` and transposed `NxK` back matrices.

Command:

```sh
WORK_DIR=/tmp/ol_pc_layer_q4_12_k2_n8_m1_relu_macro2_sta \
  RUN_TAG=pc_layer_q4_12_k2_n8_m1_relu_macro2_sta_drt16 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_layer_q4_12/scripts/run_q4_12_layer_k2_n8_m1.sh
```

Neuron macro input:

```text
/tmp/ol_neuron_core_single_back_q4_12_n8_m1_relu_compact_700x550/runs/neuron_core_single_back_q4_12_n8_m1_relu_compact_700x550_drt16
```

Run directory:

```text
/tmp/ol_pc_layer_q4_12_k2_n8_m1_relu_macro2_sta/runs/pc_layer_q4_12_k2_n8_m1_relu_macro2_sta_drt16
```

Final GDS:

```text
/tmp/ol_pc_layer_q4_12_k2_n8_m1_relu_macro2_sta/runs/pc_layer_q4_12_k2_n8_m1_relu_macro2_sta_drt16/results/final/gds/pc_layer_q4_12_k2_n8_m1_relu.gds
```

OpenLane status:

```text
[SUCCESS]: Flow complete.
```

Key metrics:

| Metric | Value |
| --- | ---: |
| Die area | `1.620 mm^2` |
| Die dimensions | `1800 x 900 um` |
| Raw child macro area | `0.770 mm^2` |
| Parent overhead vs two child boxes | `2.10x` |
| Synthesis cells in parent | `277` |
| Total cells including physical/fill | `40048` |
| Parent DEF components | `40048` |
| Parent DEF nets | `1579` |
| TritonRoute violations | `0` |
| Wire length | `565220 um` |
| Vias | `8113` |
| Critical path | `3.05 ns` |
| Typical setup/hold/slew/fanout/cap | clean |
| Magic DRC metrics violations | `6920` |
| Magic DRC manufacturability total | `27679` |
| Antenna pins/nets | `220 / 139` |
| LEF LVS | clean |

Interpretation:

- This is materially different from the BF16/float32 flat experiments. The
  hard-macro layer reached final GDS and detailed routing was clean.
- The parent overhead is currently large: two `0.385 mm^2` neurons occupy a
  `1.620 mm^2` parent box. This first route-clean parent is about proving the
  architecture ceiling is breakable, not yet proving dense packing.
- The next density work is layer floorplan compaction and pin/routing cleanup,
  not rewriting the neuron dynamics.

## K=8,N=4,M=2 ReLU Layer

This target is the first middle-layer CartPole stress test. It instantiates
eight compact `N=4,M=2` Q4.12 neuron hard macros:

```text
neuron_core_single_back_q4_12_n4_m2_relu
```

The child neuron was first hardened at the same `700 x 550 um` macro box:

```sh
N=4 M=2 ACT_KIND=1 \
  DIE_AREA='0 0 700 550' \
  CORE_AREA='45 45 655 505' \
  PL_TARGET_DENSITY=0.32 \
  WORK_DIR=/tmp/ol_neuron_core_single_back_q4_12_n4_m2_relu_compact_700x550 \
  RUN_TAG=neuron_core_single_back_q4_12_n4_m2_relu_compact_700x550_drt16 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_neuron_q4_12/scripts/run_q4_12_neuron.sh
```

Child neuron metrics:

| Metric | Value |
| --- | ---: |
| Die area | `0.385 mm^2` |
| Die dimensions | `700 x 550 um` |
| Synthesis cells | `6345` |
| TritonRoute violations | `0` |
| Wire length | `233023 um` |
| Vias | `41972` |
| Critical path | `1.40 ns` |
| Magic DRC metrics violations | `2934` |
| Magic DRC manufacturability total | `11734` |
| Antenna pins/nets | `43 / 39` |
| LEF LVS errors | `2335` |

The first eight-neuron parent route with `DRT_OPT_ITERS=16` completed to GDS
but left `2` met4 short violations. Re-running the same floorplan with
`DRT_OPT_ITERS=32` cleared detailed routing.

Command:

```sh
K=8 N=4 M=2 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_pc_layer_q4_12_k8_n4_m2_relu_macro8_drt32 \
  RUN_TAG=pc_layer_q4_12_k8_n4_m2_relu_macro8_drt32 \
  NEURON_RUN_DIR=/tmp/ol_neuron_core_single_back_q4_12_n4_m2_relu_compact_700x550/runs/neuron_core_single_back_q4_12_n4_m2_relu_compact_700x550_drt16 \
  DRT_OPT_ITERS=32 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_layer_q4_12/scripts/run_q4_12_layer.sh
```

Final GDS:

```text
/tmp/ol_pc_layer_q4_12_k8_n4_m2_relu_macro8_drt32/runs/pc_layer_q4_12_k8_n4_m2_relu_macro8_drt32/results/final/gds/pc_layer_q4_12_k8_n4_m2_relu.gds
```

Key metrics:

| Metric | Value |
| --- | ---: |
| Die area | `5.760 mm^2` |
| Die dimensions | `3600 x 1600 um` |
| Raw child macro area | `3.080 mm^2` |
| Parent overhead vs eight child boxes | `1.87x` |
| Synthesis cells in parent | `572` |
| Total cells including physical/fill | `168232` |
| Parent DEF components | `168232` |
| Parent DEF nets | `4639` |
| TritonRoute violations | `0` |
| Wire length | `3213720 um` |
| Vias | `34464` |
| Critical path | `5.44 ns` |
| Typical setup/hold | clean |
| Typical slew/fanout | violations remain |
| Magic DRC metrics violations | `24863` |
| Magic DRC manufacturability total | `99451` |
| Antenna pins/nets | `810 / 723` |
| LEF LVS | clean |

Interpretation:

- The middle CartPole layer now reaches final GDS with clean detailed routing
  and clean parent-level LEF LVS.
- The hard-macro scaling overhead improved from `2.10x` on the two-neuron
  layer to `1.87x` on the eight-neuron layer.
- Remaining problems are signoff cleanup and density improvement, especially
  antenna and Magic DRC noise. They are no longer basic route-completion
  blockers for this layer.

## K=4,N=8,M=8 ReLU Layer

This target is the top/back CartPole stress test. It instantiates four
`N=8,M=8` Q4.12 neuron hard macros.

An attempted `1000 x 800 um` child neuron route was too tight and entered DRT
with thousands of low-metal spacing/short violations. The loose generated
`2400 x 1400 um` child floorplan routed cleanly.

Child neuron command:

```sh
N=8 M=8 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_neuron_core_single_back_q4_12_n8_m8_relu_loose_2400x1400 \
  RUN_TAG=neuron_core_single_back_q4_12_n8_m8_relu_loose_2400x1400_drt24 \
  DRT_OPT_ITERS=24 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_neuron_q4_12/scripts/run_q4_12_neuron.sh
```

Child neuron metrics:

| Metric | Value |
| --- | ---: |
| Die area | `3.360 mm^2` |
| Die dimensions | `2400 x 1400 um` |
| Synthesis cells | `8025` |
| TritonRoute violations | `0` |
| Wire length | `591664 um` |
| Vias | `56229` |
| Critical path | `3.24 ns` |
| Magic DRC metrics violations | `4750` |
| Magic DRC manufacturability total | `18999` |
| Antenna pins/nets | `232 / 199` |
| LEF LVS errors | `4041` |

Top layer command:

```sh
K=4 N=8 M=8 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_pc_layer_q4_12_k4_n8_m8_relu_macro4_drt32 \
  RUN_TAG=pc_layer_q4_12_k4_n8_m8_relu_macro4_drt32 \
  NEURON_RUN_DIR=/tmp/ol_neuron_core_single_back_q4_12_n8_m8_relu_loose_2400x1400/runs/neuron_core_single_back_q4_12_n8_m8_relu_loose_2400x1400_drt24 \
  DRT_OPT_ITERS=32 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_layer_q4_12/scripts/run_q4_12_layer.sh
```

Final GDS:

```text
/tmp/ol_pc_layer_q4_12_k4_n8_m8_relu_macro4_drt32/runs/pc_layer_q4_12_k4_n8_m8_relu_macro4_drt32/results/final/gds/pc_layer_q4_12_k4_n8_m8_relu.gds
```

Key metrics:

| Metric | Value |
| --- | ---: |
| Die area | `18.720 mm^2` |
| Die dimensions | `10400 x 1800 um` |
| Raw child macro area | `13.440 mm^2` |
| Parent overhead vs four child boxes | `1.39x` |
| Synthesis cells in parent | `544` |
| Total cells including physical/fill | `305451` |
| TritonRoute violations | `0` |
| Wire length | `8435937 um` |
| Vias | `61451` |
| Critical path | `9.85 ns` |
| Typical setup/hold | clean |
| Typical slew/capacitance | violations remain |
| Magic DRC metrics violations | `13689` |
| Magic DRC manufacturability total | `54755` |
| Antenna pins/nets | `1106 / 1077` |
| LEF LVS | clean |

## CartPole 2-8-4 Layer Scaling

The three layer macros needed for the current CartPole-shaped Q4.12 PC engine
now all reach final GDS with clean detailed routing and clean parent-level LEF
LVS:

| Layer | Proven macro | Area | TritonRoute | LEF LVS |
| --- | --- | ---: | ---: | --- |
| `K=2,N=8,M=1` | `pc_layer_q4_12_k2_n8_m1_relu` | `1.620 mm^2` | `0` | clean |
| `K=8,N=4,M=2` | `pc_layer_q4_12_k8_n4_m2_relu` | `5.760 mm^2` | `0` | clean |
| `K=4,N=8,M=8` | `pc_layer_q4_12_k4_n8_m8_relu` | `18.720 mm^2` | `0` | clean |
| Total layer area |  | `26.100 mm^2` |  |  |

This is not a final integrated chip top. It is the routed hard-macro layer set.
The next physical step is a parent network wrapper that places these three
layer macros and routes the layer-to-layer state/back buses.
