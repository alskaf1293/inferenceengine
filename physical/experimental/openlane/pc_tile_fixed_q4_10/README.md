# Fixed-Shape Q4.10 PC Tile

## Status

```text
REJECTED AS PRODUCT ARCHITECTURE
```

This directory records a diagnostic experiment. It must not be promoted as the
CartPole product/tapeout path because it shares/serializes arithmetic across
logical PC neurons. That violates the project constraint documented in
`02_scripts/tapeout/README.md`: the product path must not become physically
tractable by sharing or serializing arithmetic.

The useful result from this experiment is diagnostic only: it showed that
routing pressure drops when generic RTL is replaced with fixed-shape generated
logic. The forward architecture must preserve independent PC neuron/lane
arithmetic while using fixed-shape placement, local banking, and internal
tile wiring to reduce routing overhead.

## Experiment

This flow implemented the CartPole value layer 1 tile as:

```text
K=8,N=4,M=2
numeric=Q4.10
activation=linear
implementation=fixed scalar FSM + one shared q_mul/q_add/q_sub datapath
top-level IO=minimal load/control/action pins for physical runs
```

It is not the generic `pc_tile_q4_10` wrapper and it does not instantiate eight
generic neuron cores. That was intentional for the experiment, but it is also
why this cannot be the scaling path for the PC efficiency story.

## RTL

Generator:

```sh
python3 02_scripts/tapeout/generate_pc_tile_fixed_q4_10.py
```

Generated RTL:

```text
03_rtl/generated/cartpole_value_l1_fixed_tile_q4_10.sv
```

Strict trace check:

```sh
VERILATOR_MDIR=obj_dir \
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_cartpole_value_l1_fixed_tile_q4_10.sv \
  tb_cartpole_value_l1_fixed_tile_q4_10 \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/generated/cartpole_value_l1_fixed_tile_q4_10.sv
```

Result:

```text
PASS tb_cartpole_value_l1_fixed_tile_q4_10 ticks=5 action=36 x0=28 backvec0=5
```

The checked trace matches the existing generic RTL for action, `x0`, and
`backvec0` over five autonomous PC ticks.

## Physical Probe

Run:

```sh
SIGNOFF_MINIMAL_IO=1 \
WORK_DIR=/tmp/ol_cartpole_value_l1_fixed_tile_q4_10_shared_minio_2400x1300 \
RUN_TAG=cartpole_value_l1_fixed_tile_q4_10_shared_minio_2400x1300_drt16 \
CPUS=2 MEMORY=10g \
DIE_AREA='0 0 2400 1300' CORE_AREA='90 90 2310 1210' \
PL_TARGET_DENSITY=0.18 GRT_ADJUSTMENT=0.25 DRT_OPT_ITERS=16 \
GRT_REPAIR_ANTENNAS=1 GRT_MAX_DIODE_INS_ITERS=6 \
RUN_HEURISTIC_DIODE_INSERTION=1 DIODE_ON_PORTS=in DIODE_PADDING=4 \
ENABLE_RESIZERS=1 \
physical/experimental/openlane/pc_tile_fixed_q4_10/scripts/run_fixed_q4_10_tile.sh
```

Observed before stopping:

```text
synthesis completed
placement completed
CTS completed
global routing completed
DRT first pass: 16048 violations
DRT after first optimization pass: 8592 violations
synth cells: 9771
synth chip area: 89164.265600 um^2
wire length after first optimization pass: 888224 um
vias after first optimization pass: 100748
```

Comparison to the previous dense generic-lite probe:

```text
generic dense-lite first DRT report: 43941 violations
fixed/shared first DRT report: 16048 violations
fixed/shared after one DRT optimization: 8592 violations
generic dense-lite wire length: 2068659 um
fixed/shared wire length: 888224 um
```

Interpretation:

- Fixed-shape generation improved routing pressure.
- The shared datapath invalidates this as a product architecture.
- It is not route-clean anyway.
- Simply making the floorplan roomier did not fix the topology; a 3600x2000,
  0.10-density probe still showed 2991 violations by 30% of the first DRT pass.
- The next valid density/routing change is fixed-shape replicated PC lanes:
  keep per-neuron/per-lane arithmetic, partition local state/weight banks near
  each lane, and route only local tile/layer wiring. Do not share one arithmetic
  datapath across multiple logical PC neurons.
