# Q4.10 PC Tile OpenLane Flow

This flow hardens baked-weight `pc_tile_q4_10` wrappers generated from the
CartPole online-PC artifact. It is the physical probe for the boundary-reduced
tile path: weights, biases, local state, and per-neuron `back_vec` stay inside
the tile instead of becoming parent-level buses.

## Generator

```sh
physical/experimental/openlane/pc_tile_q4_10/scripts/generate_q4_10_tile.py \
  --kernel value \
  --layer 0 \
  --work-dir /tmp/ol_cartpole_value_l0_tile_q4_10
```

## Run

```sh
KERNEL=value LAYER=0 \
WORK_DIR=/tmp/ol_cartpole_value_l0_tile_q4_10 \
RUN_TAG=cartpole_value_l0_tile_q4_10_drt16 \
physical/experimental/openlane/pc_tile_q4_10/scripts/run_q4_10_tile.sh
```

## Current Result: `cartpole_value_l0_tile_q4_10`

Shape:

```text
kernel=value
layer=0
K=2,N=8,M=1
numeric=Q4.10
```

Final GDS:

```text
/tmp/ol_cartpole_value_l0_tile_q4_10/runs/cartpole_value_l0_tile_q4_10_drt16/results/final/gds/cartpole_value_l0_tile_q4_10.gds
```

Metrics:

```text
flow_status: flow completed
total_runtime: 0h13m10s0ms
routed_runtime: 0h8m54s0ms
DIEAREA_mm^2: 1.62
CoreArea_um^2: 1208803.088
synth_cell_count: 15297
NonPhysCells: 15594
TotalCells: 33790
tritonRoute_violations: 0
wire_length: 703862
vias: 103381
wns: 0.0
tns: 0.0
critical_path_ns: 5.73
Magic_violations: 9253
pin_antenna_violations: 175
net_antenna_violations: 122
```

The manufacturability report says `Design is LVS clean`, although
`metrics.csv` still reports the known noisy `lvs_total_errors` counter pattern.

Interpretation:

```text
The boundary-reduced generated tile reaches final GDS with 0 TritonRoute
violations. Remaining work is antenna/electrical cleanup, not the old
parent-boundary routing explosion.
```

## Antenna Repair Experiments

Baseline route:

```text
run: /tmp/ol_cartpole_value_l0_tile_q4_10/runs/cartpole_value_l0_tile_q4_10_drt16
die: 1.62 mm^2
diodes: 319
tritonRoute_violations: 0
pin_antenna_violations: 175
net_antenna_violations: 122
```

Best full OpenLane route before manual topology repair:

```text
run: /tmp/ol_cartpole_value_l0_tile_q4_10_min_resizer_ant/runs/cartpole_value_l0_tile_q4_10_min_resizer_ant
settings:
  SIGNOFF_MINIMAL_IO=1
  ENABLE_RESIZERS=1
  DIE_AREA='0 0 2200 1100'
  CORE_AREA='100 100 2100 1000'
  PL_TARGET_DENSITY=0.18
  GRT_ADJUSTMENT=0.25
  GRT_MAX_DIODE_INS_ITERS=6
  RUN_HEURISTIC_DIODE_INSERTION=1
  DIODE_ON_PORTS=in
  DIODE_PADDING=4
die: 2.42 mm^2
diodes: 7961
tritonRoute_violations: 0
pin_antenna_violations: 1
net_antenna_violations: 1
wire_length: 650918
vias: 101640
critical_path_ns: 16.78
```

Zero-antenna route-level repair:

```text
base run:
  /tmp/ol_cartpole_value_l0_tile_q4_10_min_resizer_ant/runs/cartpole_value_l0_tile_q4_10_min_resizer_ant
repaired outputs:
  /tmp/cartpole_value_l0_tile_ant_targets/min_resizer_chain_22900_moved_route.odb
  /tmp/cartpole_value_l0_tile_ant_targets/min_resizer_chain_22900_moved_route.def
  /tmp/cartpole_value_l0_tile_ant_targets/min_resizer_chain_22900_moved_route.drc
  /tmp/cartpole_value_l0_tile_ant_targets/min_resizer_chain_22900_moved_route.antenna.openroad.log
TritonRoute DRC report: empty
ARC antenna: 0 net violations, 0 pin violations
```

Replay:

```sh
physical/experimental/openlane/pc_tile_q4_10/scripts/repair_value_l0_antenna_zero.sh
```

The repair first splits the original long `net44` with a short buffer chain,
then nudges the newly exposed near-threshold sink `_22900_` before detailed
routing. This is a route-level OpenROAD ODB/DEF repair on top of the clean
minimal/resizer OpenLane run; the next packaging step is to integrate this
repair stage into the generated flow or stream the repaired ODB to final GDS.

## Dense Lite Tile Probe: `value` Layer 1

This probe starts the density-architecture path directly:

```text
one macro = 8 logical PC neurons
shape = K=8,N=4,M=2
core = q4_10_lite
IO = minimal serial load/control/action ports
```

Unlike the hard-lane parent, this is not eight frozen child macros. It is one
tile where `x_mem`, `back_mem`, and accumulated `back_vec` stay internal.

Command:

```sh
CORE_VARIANT=lite SIGNOFF_MINIMAL_IO=1 \
KERNEL=value LAYER=1 \
WORK_DIR=/tmp/ol_cartpole_value_l1_tile_q4_10_lite_minio_2400x1300 \
RUN_TAG=cartpole_value_l1_tile_q4_10_lite_minio_2400x1300_drt24 \
CPUS=2 MEMORY=10g \
DIE_AREA='0 0 2400 1300' CORE_AREA='90 90 2310 1210' \
PL_TARGET_DENSITY=0.18 GRT_ADJUSTMENT=0.25 DRT_OPT_ITERS=24 \
GRT_REPAIR_ANTENNAS=1 GRT_MAX_DIODE_INS_ITERS=8 \
RUN_HEURISTIC_DIODE_INSERTION=1 DIODE_ON_PORTS=in DIODE_PADDING=4 \
ENABLE_RESIZERS=1 \
physical/experimental/openlane/pc_tile_q4_10/scripts/run_q4_10_tile.sh
```

Result:

```text
status: stopped during detailed routing after the first DRT iteration
first DRT iteration violations: 43941
dominant pressure: li1/met1 spacing and shorts
wire length at first iteration: 2068659 um
vias at first iteration: 322312
```

Interpretation:

- Moving `x_vec/back_vec` inside one tile helps the macro boundary, but it does
  not by itself create a dense routable fabric.
- The generic tile still instantiates generic neuron RTL and lets synthesis
  create a large internal standard-cell routing problem.
- The next density step should generate fixed-shape tile internals directly:
  explicit local banks, fixed lane schedule, and controlled Q4.10 datapaths.
  In other words, the next lever is not another wrapper; it is replacing the
  generic internal implementation style.
