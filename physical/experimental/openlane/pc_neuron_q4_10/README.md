# Q4.10 PC Neuron Tile Hardening

This directory contains the Q4.10 fixed-point version of the compact PC neuron
tile flow. Q4.10 is the current safe compact baseline from the fresh hidden=8
full-AIF validation:

```text
runs/qformat_validation/README.md
Q4.10: pass on seed_101 and seed_202 hidden=8 full-AIF artifacts
zero clipping
```

Q4.10 is the active precision target. Older Q4.12 and narrower Q3/Q2 flows are
kept only as validation evidence under `runs/`; their runnable RTL/physical
flows were removed to keep the tapeout path readable.

```text
Q4.10: signed 14-bit, 10 fractional bits
```

## N=8,M=1 ReLU Neuron

Command:

```sh
N=8 M=1 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_neuron_core_single_back_q4_10_n8_m1_relu_compact_700x550 \
  RUN_TAG=neuron_core_single_back_q4_10_n8_m1_relu_compact_700x550_drt16 \
  CPUS=2 MEMORY=8g \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_core_single_back_q4_10_n8_m1_relu_compact_700x550/runs/neuron_core_single_back_q4_10_n8_m1_relu_compact_700x550_drt16
```

Final GDS:

```text
/tmp/ol_neuron_core_single_back_q4_10_n8_m1_relu_compact_700x550/runs/neuron_core_single_back_q4_10_n8_m1_relu_compact_700x550_drt16/results/final/gds/neuron_core_single_back_q4_10_n8_m1_relu.gds
```

OpenLane status:

```text
[SUCCESS]: Flow complete.
```

Key metrics:

| Metric | Q4.10 N8/M1 ReLU |
| --- | ---: |
| Die area | `0.385 mm^2` |
| Die dimensions | `700 x 550 um` |
| Runtime | `0h5m26s` |
| Routed runtime | `0h3m33s` |
| Synthesis cells | `6249` |
| Synthesis area | `54215.747200 um^2` |
| TritonRoute violations | `0` |
| Wire length | `234977 um` |
| Vias | `41366` |
| Critical path | `1.45 ns` |
| Magic DRC metrics violations | `3007` |
| Magic DRC manufacturability total | `12027` |
| Antenna pins/nets | `41 / 38` |
| Typical setup/hold | clean |
| LEF LVS log | clean |

Historical numeric/physical comparison:

| Metric | Compact Q4.12 | Q4.10 | Q3.7 |
| --- | ---: | ---: | ---: |
| Dynamics status | reference | safe compact baseline | failed fresh hidden=8 full-AIF |
| Datapath bits | `16` | `14` | `10` |
| Synthesis cells | `7533` | `6249` | `4028` |
| Synthesis area | `64421.785600 um^2` | `54215.747200 um^2` | `36014.540800 um^2` |
| Wire length | `287261 um` | `234977 um` | `164113 um` |
| Vias | `50573` | `41366` | `27517` |
| Critical path | `1.31 ns` | `1.45 ns` | `1.82 ns` |
| Antenna pins/nets | `49 / 46` | `41 / 38` | `31 / 30` |

Measured Q4.10 reduction versus the historical compact Q4.12 run:

```text
Synthesis cells: 7533 -> 6249 = 17.0% fewer
Synthesis area:  64421.785600 -> 54215.747200 um^2 = 15.8% smaller
Wire length:     287261 -> 234977 um = 18.2% shorter
Vias:            50573 -> 41366 = 18.2% fewer
```

Interpretation:

- Q4.10 does not buy the huge compaction of Q3.7/Q2.7, but it is the first
  compact format that survived the stronger hidden=8 full-AIF validation.
- Larger network and CartPole layer work should continue from Q4.10 first.
- Further compaction below Q4.10 needs a broader dynamics study before it
  should be trusted as a product path.

## Wide Fan-In/Fan-Out Probes

The wide probes keep the Q4.10 `lite` PC lane RTL and scale `N,M` without
sharing arithmetic across logical neurons. These runs test whether a single
lane can physically carry wider forward/backward vectors before we build
larger hierarchical layer macros.

### N=16,M=16 Linear Lite

Command:

```sh
N=16 M=16 ACT_KIND=0 CORE_VARIANT=lite \
  WORK_DIR=/tmp/ol_neuron_q4_10_n16_m16_linear_lite \
  RUN_TAG=neuron_core_single_back_q4_10_n16_m16_linear_lite_drt16 \
  CPUS=2 MEMORY=8g DRT_OPT_ITERS=16 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_q4_10_n16_m16_linear_lite/runs/neuron_core_single_back_q4_10_n16_m16_linear_lite_drt16
```

Final macro artifacts:

```text
/tmp/ol_neuron_q4_10_n16_m16_linear_lite/runs/neuron_core_single_back_q4_10_n16_m16_linear_lite_drt16/results/final/gds/neuron_core_single_back_q4_10_n16_m16_linear_lite.gds
/tmp/ol_neuron_q4_10_n16_m16_linear_lite/runs/neuron_core_single_back_q4_10_n16_m16_linear_lite_drt16/results/final/lef/neuron_core_single_back_q4_10_n16_m16_linear_lite.lef
/tmp/ol_neuron_q4_10_n16_m16_linear_lite/runs/neuron_core_single_back_q4_10_n16_m16_linear_lite_drt16/results/final/def/neuron_core_single_back_q4_10_n16_m16_linear_lite.def
/tmp/ol_neuron_q4_10_n16_m16_linear_lite/runs/neuron_core_single_back_q4_10_n16_m16_linear_lite_drt16/results/final/lib/neuron_core_single_back_q4_10_n16_m16_linear_lite.lib
```

Key metrics:

| Metric | Q4.10 N16/M16 linear lite |
| --- | ---: |
| Flow status | `flow completed` |
| Die area | `6.46 mm^2` |
| Runtime | `0h17m48s` |
| Routed runtime | `0h6m46s` |
| Peak memory | `1601.77 MB` |
| Synthesis cells | `11122` |
| Global-route overflow | `0` |
| TritonRoute violations | `0` |
| Wire length | `1086855 um` |
| Vias | `80550` |
| Setup WNS | `0.0` |
| Critical path | `62.29 ns` |
| Magic DRC metrics violations | `7078` |
| Antenna pins/nets | `504 / 301` |
| LEF LVS errors | `6223` |

Interpretation:

- `N=16,M=16` is the first successful wide fan-in/fan-out Q4.10 lane probe.
  It globally routes with `0` overflow and detailed-routes with `0` TritonRoute
  violations.
- This is not a frozen signoff macro yet. Antenna, Magic DRC noise, and LEF-LVS
  are still dirty because this was a route-first scaling probe.
- The useful result is that widening one non-shared Q4.10 lane from `N=8,M=8`
  to `N=16,M=16` did not cause the BF16-style physical explosion.

### N=32,M=32 Linear Lite

Command:

```sh
N=32 M=32 ACT_KIND=0 CORE_VARIANT=lite \
  WORK_DIR=/tmp/ol_neuron_q4_10_n32_m32_linear_lite \
  RUN_TAG=neuron_core_single_back_q4_10_n32_m32_linear_lite_drt16 \
  CPUS=2 MEMORY=8g DRT_OPT_ITERS=16 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_q4_10_n32_m32_linear_lite/runs/neuron_core_single_back_q4_10_n32_m32_linear_lite_drt16
```

Routed artifacts:

```text
/tmp/ol_neuron_q4_10_n32_m32_linear_lite/runs/neuron_core_single_back_q4_10_n32_m32_linear_lite_drt16/results/routing/neuron_core_single_back_q4_10_n32_m32_linear_lite.odb
/tmp/ol_neuron_q4_10_n32_m32_linear_lite/runs/neuron_core_single_back_q4_10_n32_m32_linear_lite_drt16/results/routing/neuron_core_single_back_q4_10_n32_m32_linear_lite.def
/tmp/ol_neuron_q4_10_n32_m32_linear_lite/runs/neuron_core_single_back_q4_10_n32_m32_linear_lite_drt16/results/routing/neuron_core_single_back_q4_10_n32_m32_linear_lite.nl.v
```

Key route-first metrics:

| Metric | Q4.10 N32/M32 linear lite |
| --- | ---: |
| Flow status | stopped during signoff after clean routing |
| Die area | `12.96 mm^2` |
| Die dimensions | `4800 x 2700 um` |
| Synthesis cells | `18670` |
| Synthesis mapped area | `164387.660800 um^2` |
| Global-route overflow | `0` |
| Global-route wire length | `2649372 um` |
| Global-route vias | `73019` |
| Routed nets | `19820` |
| TritonRoute violations | `0` |
| DRT runtime | `0h7m58s` |
| DRT peak memory | `2480.60 MB` |
| DRT wire length | `2285606 um` |
| DRT vias | `140370` |
| Final GDS/LEF/LIB | not generated; signoff stopped after routing |

Interpretation:

- `N=32,M=32` also globally routes with `0` overflow and detailed-routes to
  `0` TritonRoute violations.
- The run was intentionally stopped during signoff extraction/STA to avoid
  spending time after the route-closure question was answered. It has routed
  DEF/ODB/netlist artifacts, but not final streamed GDS/LEF/LIB views.
- This is stronger evidence that the Q4.10 wide-lane path can push fan-in and
  fan-out without changing precision, sharing arithmetic, or changing PC
  dynamics.

### N=64,M=64 Linear Lite

Command:

```sh
N=64 M=64 ACT_KIND=0 CORE_VARIANT=lite \
  WORK_DIR=/tmp/ol_neuron_q4_10_n64_m64_linear_lite \
  RUN_TAG=neuron_core_single_back_q4_10_n64_m64_linear_lite_drt16 \
  CPUS=2 MEMORY=8g DRT_OPT_ITERS=16 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_q4_10_n64_m64_linear_lite/runs/neuron_core_single_back_q4_10_n64_m64_linear_lite_drt16
```

Routed artifacts:

```text
/tmp/ol_neuron_q4_10_n64_m64_linear_lite/runs/neuron_core_single_back_q4_10_n64_m64_linear_lite_drt16/results/routing/neuron_core_single_back_q4_10_n64_m64_linear_lite.odb
/tmp/ol_neuron_q4_10_n64_m64_linear_lite/runs/neuron_core_single_back_q4_10_n64_m64_linear_lite_drt16/results/routing/neuron_core_single_back_q4_10_n64_m64_linear_lite.def
/tmp/ol_neuron_q4_10_n64_m64_linear_lite/runs/neuron_core_single_back_q4_10_n64_m64_linear_lite_drt16/results/routing/neuron_core_single_back_q4_10_n64_m64_linear_lite.nl.v
```

Key route-first metrics:

| Metric | Q4.10 N64/M64 linear lite |
| --- | ---: |
| Flow status | stopped during signoff after clean routing |
| Die area | `25.84 mm^2` |
| Die dimensions | `6800 x 3800 um` |
| Synthesis cells | `32352` |
| Synthesis mapped area | `289258.672000 um^2` |
| Global-route overflow | `0` |
| Global-route wire length | `5883919 um` |
| Global-route vias | `130581` |
| Routed nets | `34564` |
| TritonRoute violations | `0` |
| DRT runtime | `0h14m38s` |
| DRT peak memory | `3516.74 MB` |
| DRT wire length | `5221150 um` |
| DRT vias | `251644` |
| Final GDS/LEF/LIB | not generated; signoff stopped after routing |

Interpretation:

- `N=64,M=64` also globally routes with `0` overflow and detailed-routes to
  `0` TritonRoute violations.
- The router initially saw `24611` violations after iteration 0, then
  converged to `0` by iteration 5. This is heavier than `N=32,M=32`, but still
  not a routing explosion under the route-first box.
- The run was intentionally stopped during signoff extraction/STA after routed
  DEF/ODB/netlist artifacts were written.

Architecture direction from this result:

- Use `N=64,M=64` as the current bounded-degree physical target for the
  inference engine.
- Do not treat success as dense all-to-all connectivity. The intended graph is
  adjacent-layer local connectivity: each neuron in layer `l` connects to its
  closest `N` neurons in layer `l-1` and closest `M` neurons in layer `l+1`.
- This keeps PC dynamics and independent Q4.10 neuron lanes, while avoiding the
  dense boundary/routing model that made larger all-to-all layers physically
  hostile.

### N=128,M=128 Linear Lite Checkpoint

Command:

```sh
N=128 M=128 ACT_KIND=0 CORE_VARIANT=lite \
  WORK_DIR=/tmp/ol_neuron_q4_10_n128_m128_linear_lite \
  RUN_TAG=neuron_core_single_back_q4_10_n128_m128_linear_lite_drt16 \
  CPUS=2 MEMORY=8g DRT_OPT_ITERS=16 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_q4_10_n128_m128_linear_lite/runs/neuron_core_single_back_q4_10_n128_m128_linear_lite_drt16
```

Generated/lowered RTL checkpoint:

```text
wrapper SystemVerilog: 572 lines
sv2v raw Verilog:      898 lines
yosys-lowered Verilog: 898 lines
estimated DIE_AREA:    0 0 9600 5400
estimated die area:    51.84 mm^2
```

Post-CTS artifacts:

```text
/tmp/ol_neuron_q4_10_n128_m128_linear_lite/runs/neuron_core_single_back_q4_10_n128_m128_linear_lite_drt16/results/cts/neuron_core_single_back_q4_10_n128_m128_linear_lite.odb
/tmp/ol_neuron_q4_10_n128_m128_linear_lite/runs/neuron_core_single_back_q4_10_n128_m128_linear_lite_drt16/results/cts/neuron_core_single_back_q4_10_n128_m128_linear_lite.def
/tmp/ol_neuron_q4_10_n128_m128_linear_lite/runs/neuron_core_single_back_q4_10_n128_m128_linear_lite_drt16/results/placement/neuron_core_single_back_q4_10_n128_m128_linear_lite.odb
/tmp/ol_neuron_q4_10_n128_m128_linear_lite/runs/neuron_core_single_back_q4_10_n128_m128_linear_lite_drt16/results/placement/neuron_core_single_back_q4_10_n128_m128_linear_lite.def
```

Key checkpoint metrics:

| Metric | Q4.10 N128/M128 linear lite |
| --- | ---: |
| Flow status | stopped in post-CTS STA before routing |
| Estimated die area | `51.84 mm^2` |
| Die dimensions | `9600 x 5400 um` |
| Floorplanned core | `9479.68 x 5276.8 um` |
| Synthesis cells | `60196` |
| Synthesis mapped area | `518355.894400 um^2` |
| Global placement instances | `60196` |
| Global placement nets | `63827` |
| Global placement pins | `193880` |
| Global placement utilization | `1.06%` |
| Global placement final overflow | `0.1097` at iter 410 |
| CTS clock sinks | `5480` |
| CTS buffers | `761` |
| Post-CTS setup WNS | `54.82 ns` |
| Post-CTS hold WNS | `0.17 ns` |
| Post-CTS slew/fanout/cap violations | `18770 / 200 / 771` |
| Post-CTS power estimate | `15.6 mW` |
| Routing artifacts | not generated |

Interpretation:

- `N=128,M=128` generated, synthesized, floorplanned, globally placed, detailed
  placed, and completed CTS without changing Q4.10 precision, sharing
  arithmetic, or changing PC dynamics.
- This run was intentionally stopped after post-CTS STA spent several minutes
  in OpenROAD report/model generation and before routing logs were created.
- The checkpoint is useful, but not a route result. `N=64,M=64` remains the
  largest measured clean detailed-routing point in this route-first sweep.
- The `N=128,M=128` pressure point is now electrical/reporting scale and
  post-CTS cleanup, not RTL generation or initial placement collapse.

Route-push notes:

```sh
N=128 M=128 ACT_KIND=0 CORE_VARIANT=lite \
  WORK_DIR=/tmp/ol_neuron_q4_10_n128_m128_linear_lite_routeprobe \
  RUN_TAG=neuron_core_single_back_q4_10_n128_m128_linear_lite_routeprobe_drt16 \
  CPUS=2 MEMORY=8g DRT_OPT_ITERS=16 CTS_REPORT_TIMING=0 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

This routing-focused replay disables `CTS_REPORT_TIMING`, which skips the
expensive post-CTS timing report that blocked the first N128 attempt. It reached
global routing successfully:

```text
Global routing started.
GRT adjustment: 30%
clock nets: 767
maximum net degree: 31
blockages: 4042794
```

The run was stopped after about `7m32s` inside `groute.tcl` with no congestion
summary emitted yet. A larger `12000 x 7000 um` / `GRT_ADJUSTMENT=0.15` replay
was also tried, but PDN became the bottleneck and was stopped before placement.

Interpretation:

- The `CTS_REPORT_TIMING=0` knob is useful and should stay for large routing
  probes.
- Simply making the N128 die much larger is not the right next move because PDN
  runtime grows hard before routing can even be measured.
- The next N128 route-clean attempt should tune a moderate box and routing
  resources, then let global routing finish to an actual overflow report.

Follow-up route push:

- Added large-run probe knobs to the generator/runner: `CTS_REPORT_TIMING`,
  `FP_TAPCELL_DIST`, `FP_PDN_CHECK_NODES`, `GRT_OVERFLOW_ITERS`,
  `GRT_ALLOW_CONGESTION`, and `ROUTING_CORES`.
- Added `run_q4_10_route_from_cts.sh` plus `route_from_cts.tcl` so routing can
  be replayed from an existing CTS checkpoint instead of rerunning
  synthesis/floorplan/place/CTS.
- Replayed routing from the saved N128 CTS checkpoint with
  `GRT_ADJUSTMENT=0.2`, `GRT_OVERFLOW_ITERS=120`, and `GRT_ALLOW_CONGESTION=0`.
  Global routing reached `0` overflow:

```text
Global-route total overflow: 0
Global-route wire length:    13100774 um
Routed nets:                 64593
```

The original N128 floorplan then stalled in detailed-router pin access because
the router saw `778527` components, including `717565` fixed instances. A
tap-density probe reduced that fixed-instance burden:

```sh
N=128 M=128 ACT_KIND=0 CORE_VARIANT=lite \
  WORK_DIR=/tmp/ol_neuron_q4_10_n128_m128_linear_lite_tap100_strict_routeprobe \
  RUN_TAG=neuron_core_single_back_q4_10_n128_m128_linear_lite_tap100_strict_routeprobe_drt24 \
  CPUS=2 MEMORY=8g CTS_REPORT_TIMING=0 \
  FP_TAPCELL_DIST=100 FP_PDN_CHECK_NODES=0 \
  GRT_ADJUSTMENT=0.2 GRT_OVERFLOW_ITERS=120 GRT_ALLOW_CONGESTION=0 \
  DRT_OPT_ITERS=24 ROUTING_CORES=2 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Tap100 route-probe metrics:

| Metric | Q4.10 N128/M128 tap100 strict route probe |
| --- | ---: |
| Fixed instances | `95154` |
| DRT components | `156104` |
| Global-route total overflow | `0` |
| Global-route wire length | `13047410 um` |
| Global-route vias | `276419` |
| Routed nets | `64581` |
| DRT iteration 0 violations | `74761` |
| DRT iteration 0 wire length | `11709341 um` |
| DRT iteration 0 vias | `502244` |

Interpretation:

- N128/M128 global route-clean is now proven under the route-probe setup.
- N128/M128 detailed route-clean is not close under this physical style:
  iteration 0 ended at `74761` DRT violations.
- The high DRT count is dominated by detailed shorts/spacing, not global-route
  overflow. The next real route-clean path is more physical regularity or
  partitioning, not just more global-routing iterations.
- `FP_TAPCELL_DIST=100` and `FP_PDN_CHECK_NODES=0` are route-probe shortcuts,
  not final signoff settings.

## N=4,M=2 Linear Lite Lane Variants

The runner supports compact core variants through `CORE_VARIANT`:

```text
original    Original Q4.10 one-multiplier FSM.
lite        Behavior-preserving saturated compact FSM.
lite_nosat  Non-saturating physical density probe; not the safe dynamics path.
fixed_n4_m2 Explicit fixed-shape N=4,M=2 linear probe.
```

Behavior-preserving saturated lite command:

```sh
N=4 M=2 ACT_KIND=0 CORE_VARIANT=lite \
  WORK_DIR=/tmp/ol_neuron_q4_10_n4_m2_linear_lite_700x550 \
  RUN_TAG=neuron_core_single_back_q4_10_n4_m2_linear_lite_700x550_drt16 \
  CPUS=2 MEMORY=8g \
  DIE_AREA='0 0 700 550' CORE_AREA='45 45 655 505' \
  PL_TARGET_DENSITY=0.28 GRT_ADJUSTMENT=0.25 DRT_OPT_ITERS=16 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

OpenLane status:

```text
[SUCCESS]: Flow complete.
```

Final macro artifacts:

```text
/tmp/ol_neuron_q4_10_n4_m2_linear_lite_700x550/runs/neuron_core_single_back_q4_10_n4_m2_linear_lite_700x550_drt16/results/final/gds/neuron_core_single_back_q4_10_n4_m2_linear_lite.gds
/tmp/ol_neuron_q4_10_n4_m2_linear_lite_700x550/runs/neuron_core_single_back_q4_10_n4_m2_linear_lite_700x550_drt16/results/final/lef/neuron_core_single_back_q4_10_n4_m2_linear_lite.lef
/tmp/ol_neuron_q4_10_n4_m2_linear_lite_700x550/runs/neuron_core_single_back_q4_10_n4_m2_linear_lite_700x550_drt16/results/final/def/neuron_core_single_back_q4_10_n4_m2_linear_lite.def
/tmp/ol_neuron_q4_10_n4_m2_linear_lite_700x550/runs/neuron_core_single_back_q4_10_n4_m2_linear_lite_700x550_drt16/results/final/lib/neuron_core_single_back_q4_10_n4_m2_linear_lite.lib
```

Key metrics:

| Metric | Q4.10 N4/M2 linear lite |
| --- | ---: |
| Die area | `0.385 mm^2` |
| Die dimensions | `700 x 550 um` |
| Runtime | `0h5m40s` |
| Routed runtime | `0h2m58s` |
| Synthesis cells | `5284` |
| TritonRoute violations | `0` |
| Wire length | `200278 um` |
| Vias | `34466` |
| Critical path | `1.40 ns` |
| Antenna pins/nets | `48 / 43` |
| Typical setup/hold | clean |
| LEF LVS | mismatch in OpenLane LEF-LVS path |

### Targeted antenna-zero replay

The broad antenna-repair run leaves one marginal ARC violation:

```text
Net: back_vec_q_flat[44]
Pin: _09688_/A0
Layer: met1
```

The replay script inserts one targeted diode into the pre-route
`15-diodes_legalized.odb`, reroutes, checks ARC, and streams the exact repaired
DEF to GDS:

```sh
physical/experimental/openlane/pc_neuron_q4_10/scripts/repair_lite_n4_m2_antenna_zero.sh
```

Zero-antenna repaired artifacts:

```text
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.odb
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.def
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.lef
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.nl.v
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.klayout.gds
```

Replay signoff checks:

| Check | Result |
| --- | ---: |
| TritonRoute DRC report | `0 bytes` |
| OpenROAD ARC antenna pins/nets | `0 / 0` |
| Routed wire length | `203816 um` |
| Routed vias | `38542` |

DEF-derived LVS confidence was also run against the zero-antenna routed
netlist:

```text
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.def_lvs.spice
/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.def_lvs.log
```

Result:

```text
Circuit 1 contains 5819 devices, Circuit 2 contains 5819 devices.
Device classes are equivalent.
Cell pin lists are equivalent.
Netlists do not match: schematic has two extra _noconnect_* nets.
```

Interpretation: the physical connectivity now matches at the device-class and
pin-list level, with the remaining formal LVS delta isolated to schematic-only
unconnected nets. This is not a formal clean LVS signoff yet, but it is no
longer a large connectivity unknown.

### Fixed-shape non-shared lane

`CORE_VARIANT=fixed_n4_m2` is the valid fixed-shape area-cut path for the
current `N=4,M=2,linear` lane:

```text
Q4.10 stays unchanged.
N=4,M=2 stays unchanged.
PC update equations stay unchanged.
The lane remains one independent logical PC neuron/lane.
No arithmetic is shared or serialized across multiple logical neurons.
```

RTL equivalence:

```sh
VERILATOR_MDIR=obj_dir \
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_q4_10_fixed_n4_m2_equiv.sv \
  tb_q4_10_fixed_n4_m2_equiv \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/nc_neuralcomputer_q4_10_fixed_n4_m2.sv
```

Result:

```text
PASS tb_q4_10_fixed_n4_m2_equiv x=23 back0=-7
```

Shrunk fixed-shape run:

```sh
N=4 M=2 ACT_KIND=0 CORE_VARIANT=fixed_n4_m2 \
  WORK_DIR=/tmp/ol_neuron_q4_10_n4_m2_linear_fixed_n4_m2_620x500 \
  RUN_TAG=neuron_core_q4_10_fixed_n4_m2_linear_620x500_drt20 \
  CPUS=2 MEMORY=8g \
  DIE_AREA='0 0 620 500' CORE_AREA='40 40 580 460' \
  PL_TARGET_DENSITY=0.30 GRT_ADJUSTMENT=0.25 DRT_OPT_ITERS=20 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Tighter fixed-shape run:

```sh
N=4 M=2 ACT_KIND=0 CORE_VARIANT=fixed_n4_m2 \
  WORK_DIR=/tmp/ol_neuron_q4_10_n4_m2_linear_fixed_n4_m2_580x470 \
  RUN_TAG=neuron_core_q4_10_fixed_n4_m2_linear_580x470_drt24 \
  CPUS=2 MEMORY=8g \
  DIE_AREA='0 0 580 470' CORE_AREA='38 38 542 432' \
  PL_TARGET_DENSITY=0.31 GRT_ADJUSTMENT=0.23 DRT_OPT_ITERS=24 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Current best tighter fixed-shape run:

```sh
N=4 M=2 ACT_KIND=0 CORE_VARIANT=fixed_n4_m2 \
  WORK_DIR=/tmp/ol_neuron_q4_10_n4_m2_linear_fixed_n4_m2_480x390 \
  RUN_TAG=neuron_core_q4_10_fixed_n4_m2_linear_480x390_drt40 \
  CPUS=2 MEMORY=8g \
  DIE_AREA='0 0 480 390' CORE_AREA='32 32 448 358' \
  PL_TARGET_DENSITY=0.37 GRT_ADJUSTMENT=0.16 DRT_OPT_ITERS=40 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Key metrics for the current best valid macro:

| Metric | Q4.10 fixed_n4_m2 480x390 |
| --- | ---: |
| OpenLane flow | `SUCCESS` |
| Die area | `0.1872 mm^2` |
| Die dimensions | `480 x 390 um` |
| Runtime | `0h5m20s` |
| Routed runtime | `0h2m48s` |
| Synthesis cells | `5345` |
| TritonRoute violations | `0` |
| Wire length | `162062 um` |
| Vias | `33112` |
| Critical path | `1.07 ns` |
| Antenna pins/nets | `11 / 11` |
| Typical setup/hold | clean |
| LEF LVS | mismatch in OpenLane LEF-LVS path |

Final macro artifacts:

```text
/tmp/ol_neuron_q4_10_n4_m2_linear_fixed_n4_m2_480x390/runs/neuron_core_q4_10_fixed_n4_m2_linear_480x390_drt40/results/final/gds/neuron_core_single_back_q4_10_n4_m2_linear_fixed_n4_m2.gds
/tmp/ol_neuron_q4_10_n4_m2_linear_fixed_n4_m2_480x390/runs/neuron_core_q4_10_fixed_n4_m2_linear_480x390_drt40/results/final/lef/neuron_core_single_back_q4_10_n4_m2_linear_fixed_n4_m2.lef
/tmp/ol_neuron_q4_10_n4_m2_linear_fixed_n4_m2_480x390/runs/neuron_core_q4_10_fixed_n4_m2_linear_480x390_drt40/results/final/def/neuron_core_single_back_q4_10_n4_m2_linear_fixed_n4_m2.def
/tmp/ol_neuron_q4_10_n4_m2_linear_fixed_n4_m2_480x390/runs/neuron_core_q4_10_fixed_n4_m2_linear_480x390_drt40/results/final/lib/neuron_core_single_back_q4_10_n4_m2_linear_fixed_n4_m2.lib
```

Area comparison against the previous valid `lite` lane:

```text
Die area:    0.385 -> 0.1872 mm^2 = 51.4% smaller
Wire length: 200278 -> 162062 um = 19.1% shorter
Vias:        34466 -> 33112 = 3.9% fewer
Antenna:     48 / 43 -> 11 / 11
Cells:       5284 -> 5345 = 1.2% more
```

Interpretation:

- Fixed-shape non-shared RTL did not reduce mapped cell count; it slightly
  increased it.
- It did improve routability enough to shrink the physical macro from
  `0.385 mm^2` to `0.1872 mm^2` while keeping DRT at `0`.
- This is the first real area cut under the locked product constraints.
- Remaining cleanup is antenna and LVS, not PC semantics or precision.

## N=8,M=8 Linear Lite Fan-In/Fan-Out Probe

This run tests a wider local lane: `N=8` forward inputs and `M=8` backward
inputs. It is the first Q4.10 lane in this flow with larger local fan-in and
larger local back-vector fan-out than the clean `N=4,M=2` baseline.

Command:

```sh
N=8 M=8 ACT_KIND=0 CORE_VARIANT=lite \
  WORK_DIR=/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900 \
  RUN_TAG=neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24 \
  CPUS=2 MEMORY=8g \
  DIE_AREA='0 0 1200 900' CORE_AREA='60 60 1140 840' \
  PL_TARGET_DENSITY=0.22 GRT_ADJUSTMENT=0.22 DRT_OPT_ITERS=24 \
  GRT_REPAIR_ANTENNAS=1 GRT_MAX_DIODE_INS_ITERS=8 \
  RUN_HEURISTIC_DIODE_INSERTION=1 DIODE_ON_PORTS=in DIODE_PADDING=4 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Run directory:

```text
/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24
```

Final GDS:

```text
/tmp/ol_neuron_q4_10_n8_m8_linear_lite_1200x900/runs/neuron_core_single_back_q4_10_n8_m8_linear_lite_1200x900_drt24/results/final/gds/neuron_core_single_back_q4_10_n8_m8_linear_lite.gds
```

Measured status:

| Check | Result |
| --- | ---: |
| OpenLane flow | `SUCCESS` |
| Runtime | `0h10m12s` |
| Routed runtime | `0h4m28s` |
| Die area | `1.08 mm^2` |
| Synthesis cells | `7477` |
| TritonRoute DRC | `0` |
| Antenna | `2 pins / 2 nets` |
| LEF LVS | not clean, `6599` total errors |
| Wire length | `416819 um` |
| Vias | `60418` |
| Critical path | `1.95 ns` |
| Setup/hold | clean |

Interpretation:

- Larger local fan-in/fan-out can route in Q4.10 without DRT collapse.
- The immediate cleanup is small antenna repair plus the LEF-LVS mismatch,
  which appears to be a pin/net extraction issue on the widened macro boundary.
- This run is not yet a frozen reusable hard macro, but it is a positive
  physical result for increasing `N`/`M`.

Non-saturating density-probe command:

```sh
N=4 M=2 ACT_KIND=0 CORE_VARIANT=lite_nosat \
  WORK_DIR=/tmp/ol_neuron_q4_10_n4_m2_linear_lite_nosat_700x550 \
  RUN_TAG=neuron_core_single_back_q4_10_n4_m2_linear_lite_nosat_700x550_drt16 \
  CPUS=2 MEMORY=8g \
  DIE_AREA='0 0 700 550' CORE_AREA='45 45 655 505' \
  PL_TARGET_DENSITY=0.28 GRT_ADJUSTMENT=0.25 DRT_OPT_ITERS=16 \
  physical/experimental/openlane/pc_neuron_q4_10/scripts/run_q4_10_neuron.sh
```

Key metrics:

| Metric | Q4.10 N4/M2 linear lite_nosat |
| --- | ---: |
| Die area | `0.385 mm^2` |
| Die dimensions | `700 x 550 um` |
| Runtime | `0h5m15s` |
| Routed runtime | `0h2m50s` |
| Synthesis cells | `5026` |
| TritonRoute violations | `0` |
| Wire length | `199451 um` |
| Vias | `33217` |
| Critical path | `1.44 ns` |
| Antenna pins/nets | `33 / 27` |
| Typical setup/hold | clean |
| LEF LVS | mismatch in OpenLane LEF-LVS path |

Interpretation:

- The behavior-preserving `lite` lane routes. This is the current honest lane
  macro baseline for hierarchical GPU-like placement.
- The `lite_nosat` lane is smaller and has fewer antenna violations, but it is
  only a physical density probe until full PC dynamics equivalence is proven.
- These runs prove that the next scaling step should harden lanes as real
  reusable macros, then compose parent tiles from LEF/GDS/lib views. They do
  not yet prove a signoff-clean repeated fabric because antenna and LVS still
  need the same targeted treatment used on the earlier clean tile work.
