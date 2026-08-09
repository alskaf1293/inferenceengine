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
| `compact_widech_obs_m4a` | Added a local `GRT_OBS='met4 568 6724 572 6730'` around the one failing marker | Worse. DRT iteration 0 ended with `5935` violations; stopped. |
| `compact_widech_param_east` | Moved all `alpha_q/gamma_q` scalar parameter pins to east | Worse than baseline. Final DRT had `2` met4 violations; stopped before signoff. |
| `compact_widech_gamma1_east` | Moved only `gamma_q[1]` to east | Worse than baseline. Late DRT plateaued at `2` met4 shorts; stopped before signoff. |
| `compact_hardparams` | Removed top-level `alpha_q/gamma_q` pins and hardcoded Q4.10 constants `alpha_q=51`, `gamma_q=102` in the parent | Better. DRT clean, LVS clean, GDS/LEF/SPICE/lib generated. Magic DRC was stopped due runtime. |

Conclusion:

## Compact-IO K8 Layer Target

The next boundary-reduction target is:

```text
pc_layer_q4_10_hardlane_k8_n8_m8_linear_compactio
```

This is not shared arithmetic and not lower precision. It still instantiates
eight independent Q4.10 PC lane macros. The change is only at the layer
boundary:

```text
old input boundary: back_from_down_q_flat[895:0]
new input boundary: back_sum_down_q_flat[111:0]
output boundary:    back_sum_up_q_flat[111:0]
```

The old 896-bit input represented eight M-slot backward vectors with only one
live summed slot per lane in the tiled parent. The compact-IO wrapper accepts
that summed value directly, then drives each lane's local `back_in_q_flat`
slot 0 while tying slots 1..7 to zero. The lane math and local PC tick behavior
are unchanged.

Prepare the compact-IO OpenLane target:

```sh
K=8 N=8 M=8 ACT_KIND=0 PLACEMENT_STYLE=column BOUNDARY=compact \
  COMPACT_BACK_SUM=1 COMPACT_BACK_INPUT=1 HARDCODE_PARAMS=1 \
  GRT_REPAIR_ANTENNAS=0 DRT_OPT_ITERS=64 \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_compactio_noant \
  RUN_TAG=pc_layer_q4_10_hardlane_k8_n8_m8_linear_compactio_noant_drt64 \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Current local gate:

- generated wrapper has `layer_back_input_bits = 112`
- generated pin order exposes `back_sum_down_q_flat.*`, not
  `back_from_down_q_flat.*`
- Verilator lint is clean against the Q4.10 lane blackbox

Corrected compact-IO hardening result:

```text
/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_compactio_noant/runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_compactio_noant_drt64
```

| Check | Result |
| --- | ---: |
| Macro size | `1600 x 9000 um` |
| LEF pins | `577` |
| Previous `_backsum` LEF pins | `1361` |
| TritonRoute DRC | clean, `drt.drc` is `0` bytes |
| LVS | clean, `Circuits match uniquely` |
| Devices/nets in LVS | `8141 / 10515` |
| Final views generated | GDS, KLayout GDS, LEF, lib, SPICE |
| Full Magic DRC | stopped during slow DRC tail; do not claim complete |

This is the first K8 `N=8,M=8` macro that removes both the exported backward
matrix and the old wide backward input bus while preserving independent Q4.10
lane macros.

## Packet-IO K8 Layer Target

The wrapper-shim packet probe reduced the parent-facing pins but still failed
internally because it had to route wide local buses into an already-hardened
compact-IO child macro. The fixed architecture is generated directly by the
layer generator:

```text
pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio
```

This target still instantiates eight independent Q4.10 lane macros. It does
not share arithmetic, lower precision, or change PC equations. The change is
that the K8 layer top-level boundary is packetized directly:

```text
rx_data_i[63:0], rx_kind_i[3:0], rx_index_i[7:0], rx_valid_i/rx_ready_o
tx_data_o[63:0], tx_kind_o[3:0], tx_index_o[7:0], tx_valid_o/tx_ready_i
```

Run:

```sh
K=8 N=8 M=8 ACT_KIND=0 PACKET_IO=1 HARDCODE_PARAMS=1 \
  COMPACT_BACK_SUM=1 COMPACT_BACK_INPUT=1 \
  GRT_REPAIR_ANTENNAS=0 DRT_OPT_ITERS=24 \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio \
  RUN_TAG=pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio_drt24 \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Current result:

```text
/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio/runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio_drt24
```

| Check | Result |
| --- | ---: |
| Macro size | `1100 x 6200 um` |
| LEF pins | `163` |
| Previous compact-IO pins | `577` |
| TritonRoute DRC | clean, `drt.drc` is `0` bytes |
| LVS | clean, `Circuits match uniquely` |
| Final views generated | GDS, KLayout GDS, LEF, lib, SPICE |
| Full Magic DRC | stopped during slow DRC tail; do not claim complete |

This is the real version of the fake packet-parent experiment: the macro now
actually exposes only the packet boundary, with no hidden wrapper-to-child
compact-IO boundary inside it.

Parent-integration warning:

The standalone packet macro shape is too tall for the parent router. Later
fake-only diagnostics showed that a `1100 x 6200 um` fake macro stalls DRT at
`Start pin access` even with one macro, no scheduler, no CTS, no OBS, and only
8 pins. The same fake route is DRT-clean when shortened to `1100 x 1200 um`.

Do not use the `1100 x 6200 um` packet macro as the repeated parent primitive.
For network routing, rebuild/split the K8 layer into shorter/squatter hard
blocks so the parent never has to route around a 6.2 mm-tall macro.

### Squat Packet-IO K8 Result

The packet K8 layer was rerun as a squat grid instead of a tall column. This is
the current route-clean packet primitive for parent/network work.

```sh
K=8 N=8 M=8 ACT_KIND=0 PACKET_IO=1 HARDCODE_PARAMS=1 \
  COMPACT_BACK_SUM=1 COMPACT_BACK_INPUT=1 \
  PLACEMENT_STYLE=grid PLACEMENT_COLS=4 \
  MARGIN_X=300 MARGIN_Y=300 SPACING_X=600 SPACING_Y=600 \
  PL_TARGET_DENSITY=0.035 GRT_REPAIR_ANTENNAS=0 DRT_OPT_ITERS=24 \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio_grid4_mem16 \
  RUN_TAG=pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio_grid4_mem16_drt24 \
  CPUS=2 MEMORY=16g \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Measured result:

| Check | Result |
| --- | ---: |
| Parent shape | `K=8,N=8,M=8` |
| Boundary mode | packet IO |
| Physical placement | `4 x 2` lane grid |
| Die area | `11.96 mm^2` |
| Die dimensions | `5200 x 2300 um` |
| DRT pin access | completed |
| Detailed routing | completed |
| TritonRoute DRC | clean, `drt.drc` is `0` bytes |
| Magic DRC | not clean, `102566` entries |
| LVS | clean, `Total errors = 0` |
| Routed wire length | `867100 um` |
| Vias | `44199` |
| DRT peak memory | `9662 MB` |
| Views generated | GDS, KLayout GDS, Magic GDS, LEF, DEF |
| Antenna check | failed to run after `/tmp` cleanup removed the child lane LIB path |

Important: this result fixes the tall-macro DRT/pin-access bug for the
standalone packet macro. It is not a frozen production macro: Magic DRC, antenna
replay with preserved child artifacts, and timing still need cleanup.

Also important: this run used the preserved `n4_m2` lane macro as the physical
child while the packet wrapper was shaped as `K=8,N=8,M=8`. Treat it as a
packet/floorplan routing primitive result, not final proof of full `N=8,M=8`
lane semantics. The full semantic rerun must regenerate and use the real
`neuron_core_single_back_q4_10_n8_m8_linear_lite` child LEF/GDS/LIB.

- The best K8/N8/M8 physical baseline is still `compact_widech`.
- The lone DRT issue is local: `gamma_q[1]` / `net3953` brushes `VGND` on
  `met4` near `(569.61, 6726.31) - (569.78, 6727.49)`.
- Broad floorplan, pin-side, and coarse obstruction perturbations make routing
  worse. The next fix should be a targeted local DRT/post-route ECO on the
  known-best routed view, or a structural scalar-control distribution change
  inside the layer parent. Do not keep spending long runs on broad reroute
  sweeps for this marker.
- A hand ECO probe shifted the `net3953` `met4` jog from x=`569.020um` to the
  neighboring track x=`568.100um` in a copied DEF at
  `/tmp/pc_layer_q4_10_hardlane_k8_n8_m8_linear_eco_shift_net3953.def`.
  OpenROAD's batch `check_drc` path was not usable in this build, and invoking
  `detailed_route` on the patched DEF rerouted the design instead of simply
  checking geometry, so this probe is not signoff evidence yet.

Useful route-control knobs now supported by the generator/runner:

- `GRT_OBS`: optional global-route obstruction string in microns.
- `PARAM_SIDE`: moves all `alpha_q/gamma_q` scalar parameter pins.
- `GAMMA1_SIDE`: moves only `gamma_q[1]` for localized DRT repair probes.
- `HARDCODE_PARAMS=1`: removes `alpha_q/gamma_q` from the parent boundary and
  drives lane macros from local constants. Use `ALPHA_Q` and `GAMMA_Q` to choose
  the signed Q4.10 values.

### K8/N8/M8 Hardcoded-Parameter Result

This is the best K8/N8/M8 parent result so far. It keeps the same independent
lane macros and PC equations, but removes the scalar parameter pins from the
parent boundary for a product-style fixed-rate build.

```sh
K=8 N=8 M=8 ACT_KIND=0 PLACEMENT_STYLE=column BOUNDARY=compact \
  HARDCODE_PARAMS=1 ALPHA_Q=51 GAMMA_Q=102 \
  MARGIN_X=300 MARGIN_Y=300 SPACING_Y=600 PL_TARGET_DENSITY=0.04 \
  MACRO_NAME=neuron_core_single_back_q4_10_n8_m8_linear_lite \
  MACRO_LEF=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/lef/neuron_core_single_back_q4_10_n8_m8_linear_lite.lef \
  MACRO_GDS=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/gds/neuron_core_single_back_q4_10_n8_m8_linear_lite.gds \
  MACRO_LIB=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/lib/neuron_core_single_back_q4_10_n8_m8_linear_lite.lib \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams \
  RUN_TAG=pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams_drt24 \
  CPUS=2 MEMORY=8g DRT_OPT_ITERS=24 \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Measured result:

| Check | Result |
| --- | ---: |
| Parent shape | `K=8,N=8,M=8` |
| Boundary mode | `compact` |
| Hardcoded params | `alpha_q=51`, `gamma_q=102` |
| Top-level `alpha_q/gamma_q` pins | removed |
| Die area | `21.6 mm^2` |
| Die dimensions | `1800 x 12000 um` |
| Global routing | completed |
| Detailed routing | completed |
| TritonRoute DRC | `0` violations |
| LVS | clean, `0` errors |
| Routed wire length | `9153130 um` |
| Vias | `71209` |
| GDS/LEF/SPICE/lib views | generated under `results/signoff/` |
| Magic DRC | stopped due runtime after GDS/LVS data were collected |

Key artifact paths:

- `/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams/runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams_drt24/results/routing/pc_layer_q4_10_hardlane_k8_n8_m8_linear.def`
- `/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams/runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams_drt24/results/signoff/pc_layer_q4_10_hardlane_k8_n8_m8_linear.gds`
- `/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams/runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams_drt24/results/signoff/pc_layer_q4_10_hardlane_k8_n8_m8_linear.klayout.gds`
- `/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams/runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_compact_hardparams_drt24/results/signoff/pc_layer_q4_10_hardlane_k8_n8_m8_linear.lef`

Interpretation:

- The scalar parameter boundary was the route-clean blocker for this parent.
  Removing `alpha_q/gamma_q` from the parent pins eliminated the `gamma_q[1]`
  met4 issue and reduced routed wire/via burden versus the previous
  `compact_widech` baseline.
- This preserves the lane macro and PC update equations for fixed-rate product
  builds. It gives up runtime programmability of `alpha_q/gamma_q` at this
  parent boundary.

## Banded K16 Probe

The next physical scaling probe keeps the same `N=8,M=8` Q4.10 lane macro and
places `K=16` independent lanes as two vertical bands. This is still a physical
hierarchy experiment only: no shared arithmetic, no precision change, and no PC
equation change.

Best route-focused setup:

```sh
K=16 N=8 M=8 ACT_KIND=0 PLACEMENT_STYLE=grid PLACEMENT_COLS=2 BOUNDARY=compact \
  HARDCODE_PARAMS=1 ALPHA_Q=51 GAMMA_Q=102 \
  MARGIN_X=300 MARGIN_Y=300 SPACING_X=600 SPACING_Y=600 \
  GRT_REPAIR_ANTENNAS=0 GLB_RESIZER_DESIGN=0 GLB_RESIZER_TIMING=0 \
  PL_TARGET_DENSITY=0.035 DRT_OPT_ITERS=24 \
  MACRO_NAME=neuron_core_single_back_q4_10_n8_m8_linear_lite \
  MACRO_LEF=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/lef/neuron_core_single_back_q4_10_n8_m8_linear_lite.lef \
  MACRO_GDS=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/gds/neuron_core_single_back_q4_10_n8_m8_linear_lite.gds \
  MACRO_LIB=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/lib/neuron_core_single_back_q4_10_n8_m8_linear_lite.lib \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k16_n8_m8_linear_compact_hardparams_2band_routefirst_24g \
  RUN_TAG=pc_layer_q4_10_hardlane_k16_n8_m8_linear_compact_hardparams_2band_routefirst_24g_drt24 \
  CPUS=2 MEMORY=24g \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Measured result:

| Check | Result |
| --- | ---: |
| Parent shape | `K=16,N=8,M=8` |
| Physical placement | `2` bands / columns |
| Boundary mode | `compact` |
| Hardcoded params | `alpha_q=51`, `gamma_q=102` |
| Top-level `alpha_q/gamma_q` pins | removed |
| Die area | `43.2 mm^2` |
| Die dimensions | `3600 x 12000 um` |
| Global-route overflow | `0` |
| Detailed routing | completed |
| DRT pin access | completed, peak `14228.51 MB` |
| DRT peak memory | `16304.67 MB` |
| Routed wire length | `22330437 um` |
| Vias | `111363` |
| Final DRT violations | `13` met4 violations |
| Violation summary | `10` shorts, `3` metal-spacing |

The first `8g` route-first hardcoded-parameter run died at DRT track assignment
with `child killed: kill signal` after peaking near `7025 MB`; rerunning with
`MEMORY=24g` passed track assignment and completed detailed routing.

Rejected cleanup probes:

| Probe | Change | Result |
| --- | --- | --- |
| `met4bodyobs` | Added met4 global-route obstructions over each lane body and widened `SPACING_X` to `900 um` | Worse. DRT iteration 0 reached `1865` violations by 50%; stopped. |
| `spotobs` | Added small met4 global-route obstructions around the 13 failing coordinates | Worse. DRT iteration 0 reached `2796` violations by 60%; stopped. |

Interpretation:

- The `K=16,N=8,M=8` compact two-band hardcoded layer does not hit a
  global-route congestion wall and does complete detailed routing with enough
  memory.
- The remaining blocker is last-mile met4 cleanup in the macro-heavy parent.
  Broad or spot `GRT_OBS` keep-outs are empirically the wrong lever.
- The currently signoff-clean reusable layer primitive is still
  `K=8,N=8,M=8` with hardcoded `alpha_q/gamma_q`.

## Packet16 K8/N8/M8 Layer Macro

This run keeps the same independent Q4.10 PC lane macros and PC equations, but
narrows the packet boundary from 32 bits to 16 bits:

```sh
K=8 N=8 M=8 ACT_KIND=0 PACKET_IO=1 PACKET_DATA_BITS=16 \
  HARDCODE_PARAMS=1 COMPACT_BACK_SUM=1 COMPACT_BACK_INPUT=1 \
  PLACEMENT_STYLE=grid PLACEMENT_COLS=4 \
  MARGIN_X=300 MARGIN_Y=300 SPACING_X=600 SPACING_Y=600 \
  PL_TARGET_DENSITY=0.035 GRT_REPAIR_ANTENNAS=0 DRT_OPT_ITERS=24 \
  MACRO_NAME=neuron_core_single_back_q4_10_n8_m8_linear_lite \
  MACRO_LEF=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/signoff/neuron_core_single_back_q4_10_n8_m8_linear_lite.lef \
  MACRO_GDS=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/signoff/neuron_core_single_back_q4_10_n8_m8_linear_lite.gds \
  MACRO_LIB=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/signoff/neuron_core_single_back_q4_10_n8_m8_linear_lite.lib \
  WORK_DIR=/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio16_grid4_realn8m8 \
  RUN_TAG=pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio16_grid4_realn8m8_drt24 \
  CPUS=2 MEMORY=16g \
  physical/experimental/openlane/pc_layer_q4_10/scripts/run_q4_10_hard_lane_layer.sh
```

Measured result:

| Check | Result |
| --- | ---: |
| Parent shape | `K=8,N=8,M=8` |
| Packet data width | `16` bits |
| Top-level terminals | `67` |
| Detailed routing | completed |
| TritonRoute DRC | `0` violations |
| LVS | clean, `0` errors |
| Routed wire length | `2712850 um` |
| Vias | `60239` |
| Signoff LEF/GDS/lib | generated under `results/signoff/` |
| Magic DRC | stopped after DRT/LVS artifacts were collected |

Interpretation:

- Packet16 preserves the local PC compute story: no shared arithmetic, no
  precision change, no removed fan-in/fan-out terms.
- It reduces physical packet pins and pays for that with more packet beats at
  the layer boundary.
- The K8 packet16 layer macro itself is DRT-clean and LVS-clean.
