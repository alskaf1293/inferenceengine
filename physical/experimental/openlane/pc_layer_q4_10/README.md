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
| `K=8,N=4,M=2,column,fixed_n4_m2` | `0h10m35s` | `0h2m29s` | `4.41 mm^2` | `508` | `0` | clean | `127 / 116` | `2554814 um` | `27175` | yes |

Run directories:

```text
/tmp/ol_pc_layer_q4_10_hardlane_k2_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k2_n4_m2_linear_drt16
/tmp/ol_pc_layer_q4_10_hardlane_k4_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k4_n4_m2_linear_drt16
/tmp/ol_pc_layer_q4_10_hardlane_k8_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k8_n4_m2_linear_drt16
/tmp/ol_pc_layer_q4_10_hardlane_k8_n4_m2_linear_column/runs/pc_layer_q4_10_hardlane_k8_n4_m2_linear_column_drt16
/tmp/ol_pc_layer_q4_10_hardlane_fixed_k8_n4_m2_linear/runs/pc_layer_q4_10_hardlane_fixed_k8_n4_m2_linear_drt16
```

Final GDS artifacts:

```text
/tmp/ol_pc_layer_q4_10_hardlane_k2_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k2_n4_m2_linear_drt16/results/final/gds/pc_layer_q4_10_hardlane_k2_n4_m2_linear.gds
/tmp/ol_pc_layer_q4_10_hardlane_k4_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k4_n4_m2_linear_drt16/results/final/gds/pc_layer_q4_10_hardlane_k4_n4_m2_linear.gds
/tmp/ol_pc_layer_q4_10_hardlane_k8_n4_m2_linear/runs/pc_layer_q4_10_hardlane_k8_n4_m2_linear_drt16/results/final/gds/pc_layer_q4_10_hardlane_k8_n4_m2_linear.gds
/tmp/ol_pc_layer_q4_10_hardlane_k8_n4_m2_linear_column/runs/pc_layer_q4_10_hardlane_k8_n4_m2_linear_column_drt16/results/final/gds/pc_layer_q4_10_hardlane_k8_n4_m2_linear.gds
/tmp/ol_pc_layer_q4_10_hardlane_fixed_k8_n4_m2_linear/runs/pc_layer_q4_10_hardlane_fixed_k8_n4_m2_linear_drt16/results/final/gds/pc_layer_q4_10_hardlane_k8_n4_m2_linear.gds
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
- Rebuilding the `K=8,N=4,M=2` vertical layer with the smaller
  `fixed_n4_m2` lane also route-closes and is LVS-clean. It cuts die area from
  `6.82 mm^2` to `4.41 mm^2` versus the older `700x550` lane column, while
  preserving independent non-shared PC lanes.
- The remaining blocker is parent-level antenna cleanup on the glue/control
  routing, not detailed routing congestion and not lane-internal PC math.
- The smaller-lane parent currently has worse ARC antenna count (`127 / 116`),
  so it is a routing/floorplan repair target rather than a frozen macro.
- A first targeted-diode replay stayed DRT-clean but did not solve antenna:
  one diode per reported sink gave `30 pins / 20 nets`; two diodes gave
  `28 pins / 20 nets`. The next repair should target the new ARC nets with
  floorplan/pin-order/channel changes, not blindly add more diodes.
- Because antenna grows with `K`, the next parent generator revision should
  reduce long top-level glue routes and high-fanout control nets before pushing
  toward larger fan-in/fan-out shapes.

## Wider Fan-In/Fan-Out Probe

The next scaling probe uses the existing `N=8,M=8` Q4.10 lane macro and builds
a vertical `K=8,N=8,M=8` parent layer. This tests larger per-neuron local
fan-in/backward fan-in without sharing arithmetic across logical PC lanes.

The first full-boundary attempts did not fail synthesis or placement, but
global-route overflow cleanup did not complete in a useful time. The issue was
the parent boundary: it exported both `back_matrix_kn_q_flat` and
`back_matrix_nk_q_flat`, which are duplicate physical orientations of the same
back-vector information. The generator now has:

```sh
BOUNDARY=compact
```

Compact boundary preserves the layer-to-layer `back_matrix_nk_q_flat` output
and removes the duplicate debug/export orientation. The PC lane math,
independent lane instances, mutable state, Q4.10 precision, and tick behavior
are unchanged.

Best current `K=8,N=8,M=8` compact-boundary probe:

```sh
K=8 N=8 M=8 ACT_KIND=0 PLACEMENT_STYLE=column BOUNDARY=compact \
  MARGIN_X=300 MARGIN_Y=300 SPACING_Y=600 PL_TARGET_DENSITY=0.04 \
  MACRO_NAME=neuron_core_single_back_q4_10_n8_m8_linear_lite \
  MACRO_LEF=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/lef/neuron_core_single_back_q4_10_n8_m8_linear_lite.lef \
  MACRO_GDS=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/gds/neuron_core_single_back_q4_10_n8_m8_linear_lite.gds \
  MACRO_LIB=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/lib/neuron_core_single_back_q4_10_n8_m8_linear_lite.lib \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_widech \
  RUN_TAG=pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_widech_drt24 \
  CPUS=2 MEMORY=8g DRT_OPT_ITERS=24 \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Measured result before stopping the slow Magic DRC step:

| Check | Result |
| --- | ---: |
| Parent shape | `K=8,N=8,M=8` |
| Lane logical fan-in values | `16` |
| Lane logical fan-out values | `9` |
| Boundary mode | `compact` |
| Die area | `21.6 mm^2` |
| Die dimensions | `1800 x 12000 um` |
| Global routing | completed |
| Detailed routing | completed |
| TritonRoute DRC | `1` met4 spacing violation |
| LVS | clean, `0` errors |
| Routed wire length | `9596733 um` |
| Vias | `73165` |
| GDS/LEF/LIB views | generated under `results/signoff/` |
| Magic DRC | stopped due runtime after route/GDS/LVS data were collected |

Remaining DRT violation:

```text
Metal Spacing
srcs: net:VGND net:net3953
bbox = (569.61, 6726.31) - (569.78, 6727.49) on Layer met4
```

Interpretation:

- The scalable layer boundary matters. Removing the duplicate exported
  back-matrix orientation let the `K=8,N=8,M=8` design get through global route
  and detailed route, while the full-boundary runs stalled in global-route
  overflow cleanup.
- This is not yet a signoff-clean macro because it has one DRT spacing
  violation and Magic DRC was stopped. It is a strong routing result: the
  wider fan-in/fan-out layer is no longer exploding.
- The next cleanup should target the single `met4` spacing violation with
  floorplan/pin/channel adjustment or a small post-route patch, then rerun
  antenna/Magic DRC to completion.

Follow-up route-clean attempts:

| Probe | Change | Result |
| --- | --- | --- |
| `compact_y800_noresizer` | Increased vertical spacing to `800 um`; skipped global-route resizers | Worse. DRT iteration 0 climbed past `1246` violations by 60%; stopped. |
| `compact_ctrlwest` | Kept the best `600 um` spacing; moved clock/reset/start/alpha/gamma pins to west | Worse. DRT iteration 0 climbed to `1392` violations by 90%; stopped. |

Conclusion:

- The best K8/N8/M8 physical baseline is still `compact_widech`.
- The lone DRT issue is local: `gamma_q[1]` / `net3953` brushes `VGND` on
  `met4` near `(569.61, 6726.31) - (569.78, 6727.49)`.
- Broad floorplan or pin-side perturbations make routing worse. The next fix
  should be a targeted local DRT/post-route repair or a very narrow pin-order
  tweak for `gamma_q` only, not a full reroute strategy change.

## Banded K16 Probe

The next physical scaling probe keeps the same `N=8,M=8` Q4.10 lane macro and
places `K=16` independent lanes as two vertical bands. This is still a physical
hierarchy experiment only: no shared arithmetic, no precision change, and no PC
equation change.

Best route-focused setup:

```sh
K=16 N=8 M=8 ACT_KIND=0 PLACEMENT_STYLE=grid PLACEMENT_COLS=2 BOUNDARY=compact \
  MARGIN_X=300 MARGIN_Y=300 SPACING_X=600 SPACING_Y=600 \
  GRT_REPAIR_ANTENNAS=0 GLB_RESIZER_DESIGN=0 GLB_RESIZER_TIMING=0 \
  PL_TARGET_DENSITY=0.035 DRT_OPT_ITERS=24 \
  MACRO_NAME=neuron_core_single_back_q4_10_n8_m8_linear_lite \
  MACRO_LEF=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/lef/neuron_core_single_back_q4_10_n8_m8_linear_lite.lef \
  MACRO_GDS=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/gds/neuron_core_single_back_q4_10_n8_m8_linear_lite.gds \
  MACRO_LIB=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/lib/neuron_core_single_back_q4_10_n8_m8_linear_lite.lib \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k16_n8_m8_linear_compact_2band_routefirst \
  RUN_TAG=pc_layer_q4_10_hardlane_k16_n8_m8_linear_compact_2band_routefirst_drt24 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Measured result before intentionally stopping the long DRT track-assignment
run:

| Check | Result |
| --- | ---: |
| Parent shape | `K=16,N=8,M=8` |
| Physical placement | `2` bands / columns |
| Boundary mode | `compact` |
| Die area | `43.2 mm^2` |
| Die dimensions | `3600 x 12000 um` |
| Global-route overflow | `0` |
| Global-route wire length | `24125118 um` |
| Global-route vias | `115738` |
| Routed nets | `17138` |
| Detailed routing | reached `Start track assignment` |
| DRT pin access | completed, peak `7029.30 MB` |
| Final DRT violations | not measured; run stopped before completion |

Interpretation:

- The `K=16,N=8,M=8` compact two-band layer does not hit a global-route
  congestion wall. Global route reports `0` overflow.
- The current wall is detailed-route runtime/resource cost at track assignment
  on a large macro-heavy parent, not PC dynamics and not full-boundary blowup.
- The next practical experiment should either run this same route-focused case
  with more DRT resources, or split the parent into smaller repeated layer
  tiles so each hardened block reaches completed DRT faster.
