# Q4.10 Hard-Lane PC Layer

This directory is the hierarchical scaling path for the Q4.10 PC engine. It
uses the routed, antenna-clean `N=4,M=2` lane as a hard macro and builds layer
parents from repeated physical copies instead of re-synthesizing the lane RTL.

## Fan-In/Fan-Out Contract

For one Q4.10 lane with `N` forward inputs and `M` backward inputs:

```text
logical fan-in values  = N + M
logical fan-out values = 1 + N
input data pins        = 14 * (N + M)
output data pins       = 14 * (1 + N)
```

For the current clean lane, `N=4,M=2`:

```text
logical fan-in values  = 6
logical fan-out values = 5
input data pins        = 84
output data pins       = 70
```

The layer fan-out matrix is still logically present:

```text
back_matrix_bits = 14 * K * N
```

The scaling win is physical hierarchy, not deleting the PC dynamics. The lane
macro keeps the neuron internals local. The layer parent should eventually keep
more of the `back_matrix` routing local too, so higher chip levels see compact
layer-to-layer channels instead of every per-neuron internal vector.

## First Hard-Lane Layer Target

This target instantiates two copies of the antenna-clean Q4.10 `N=4,M=2`
linear lite lane:

```sh
K=2 N=4 M=2 ACT_KIND=0 \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k2_n4_m2_linear \
  RUN_TAG=pc_layer_q4_10_hardlane_k2_n4_m2_linear_drt16 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Default macro inputs:

```text
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.lef
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.klayout.gds
/tmp/ol_neuron_q4_10_n4_m2_linear_lite_antrepair_700x550/runs/neuron_core_single_back_q4_10_n4_m2_linear_lite_antrepair_700x550_drt16/results/final/lib/neuron_core_single_back_q4_10_n4_m2_linear_lite.lib
```

This is the concrete checkpoint for the GPU-style direction: harden one lane,
freeze its physical views, then instantiate repeated copies hierarchically.

By default this flow now uses `PLACEMENT_STYLE=column`, because a PC layer is a
vertical column of neurons. `PLACEMENT_STYLE=grid` is kept only as a packing
experiment.

## Hard-Lane Scaling Results

The first scaling ladder reuses the same antenna-clean `N=4,M=2` Q4.10 lane
macro and varies only the number of lane instances in the parent layer.

| Target | Runtime | Route runtime | Die area | Parent synth cells | TritonRoute DRC | Parent LEF LVS | Antenna pins/nets | Wire length | Vias | GDS |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `K=2,N=4,M=2` | `0h3m17s` | `0h1m0s` | `2.0 mm^2` | `133` | `0` | clean | `15 / 14` | `374426 um` | `5104` | yes |
| `K=4,N=4,M=2` | `0h6m4s` | `0h1m37s` | `3.7 mm^2` | `256` | `0` | clean | `41 / 41` | `1236688 um` | `11624` | yes |
| `K=8,N=4,M=2` | `0h11m46s` | `0h2m56s` | `6.29 mm^2` | `508` | `0` | clean | `84 / 78` | `2684510 um` | `33174` | yes |
| `K=8,N=4,M=2,column` | `0h12m33s` | `0h3m0s` | `6.82 mm^2` | `508` | `0` | clean | `90 / 76` | `3245913 um` | `32496` | yes |

Run directories:

```text
/tmp/ol_pc_layer_q4_10_hardlane_k2_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k2_n4_m2_linear_drt16
/tmp/ol_pc_layer_q4_10_hardlane_k4_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k4_n4_m2_linear_drt16
/tmp/ol_pc_layer_q4_10_hardlane_k8_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k8_n4_m2_linear_drt16
/tmp/ol_pc_layer_q4_10_hardlane_k8_n4_m2_linear_column/runs/pc_layer_q4_10_hardlane_k8_n4_m2_linear_column_drt16
```

Final GDS artifacts:

```text
/tmp/ol_pc_layer_q4_10_hardlane_k2_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k2_n4_m2_linear_drt16/results/final/gds/pc_layer_q4_10_hardlane_k2_n4_m2_linear.gds
/tmp/ol_pc_layer_q4_10_hardlane_k4_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k4_n4_m2_linear_drt16/results/final/gds/pc_layer_q4_10_hardlane_k4_n4_m2_linear.gds
/tmp/ol_pc_layer_q4_10_hardlane_k8_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k8_n4_m2_linear_drt16/results/final/gds/pc_layer_q4_10_hardlane_k8_n4_m2_linear.gds
/tmp/ol_pc_layer_q4_10_hardlane_k8_n4_m2_linear_column/runs/pc_layer_q4_10_hardlane_k8_n4_m2_linear_column_drt16/results/final/gds/pc_layer_q4_10_hardlane_k8_n4_m2_linear.gds
```

Corrected vertical `K=8` macro placement:

```text
u_core0 180.000 180.000 N
u_core1 180.000 930.000 N
u_core2 180.000 1680.000 N
u_core3 180.000 2430.000 N
u_core4 180.000 3180.000 N
u_core5 180.000 3930.000 N
u_core6 180.000 4680.000 N
u_core7 180.000 5430.000 N
```

Interpretation:

- The hard-lane method works as intended for the main scaling failure mode:
  all three parents route and emit GDS without expanding the Q4.10 lane
  internals.
- The remaining blocker is parent-level antenna cleanup on the glue/control
  routing, not detailed routing congestion and not lane-internal PC math.
- A first targeted-diode replay stayed DRT-clean but did not solve antenna:
  one diode per reported sink gave `30 pins / 20 nets`; two diodes gave
  `28 pins / 20 nets`. The next repair should target the new ARC nets with
  floorplan/pin-order/channel changes, not blindly add more diodes.
- Because antenna grows with `K`, the next parent generator revision should
  reduce long top-level glue routes and high-fanout control nets before pushing
  toward larger fan-in/fan-out shapes.
