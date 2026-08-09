# Tapeout Script Layout

The implementation lives here so CartPole physical-flow helpers do not make
every entrypoint a long file.

The project target is learning hardware.  Do not add or restore fixed-weight
inference-only product generators here as the tapeout path.  Routing probes are
fine, but any source module promoted as product/tapeout automation must preserve
online PC learning: mutable weights, local prediction errors, and hardware
weight-update ticks.

Do not make the CartPole product path physically tractable by sharing or
serializing arithmetic, or by replacing the expanded behavior with compact
neuron/MAC-block inference tiles.  That route would reduce area and OpenLane
runtime, but it is not the architecture being pursued for this tapeout path.

The scalable inference-engine target is also not a dense all-to-all network.
Use sparse adjacent-layer connectivity: every neuron in layer `l` connects only
to its closest `N` neighbors in layer `l-1` and closest `M` neighbors in layer
`l+1`. Treat the Q4.10 `N=64,M=64` route-clean lane as the current physical
evidence for a sensible bounded-degree graph. Future Python masks, generated
RTL, and physical parents should preserve this local-neighborhood topology.

Current sparse software gates:

```sh
02_scripts/tapeout/sweep_adjacent_sparse_artifact.py \
  --degrees 2,4,8,16,32,64 \
  --kernels value policy \
  --numeric q4_10
```

Result on the current hidden-8 CartPole artifact:

- degree `2`: fails artifact tolerance after pruning layer-1 weights to 50%
  density.
- degree `4+`: passes; on hidden-8 this no longer prunes the current value and
  policy matrices.

Sparse online-training smoke:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  01_python_rtl/run_cartpole_millidge.py online \
  --episodes 2 \
  --max-steps-per-episode 200 \
  --device cpu \
  --hidden 8 \
  --pc-sparse-lower-to-upper 4 \
  --pc-sparse-upper-to-lower 4 \
  --out-csv python_runs/cartpole_online_sparse4_smoke.csv \
  --infotime 1 \
  --no-adaptive-inference
```

Result: executed end to end, `best=84`, `final_avg50=56.0`. This is a smoke
test only, not a performance claim.

Hidden-100 sparse64 sanity check:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  01_python_rtl/run_cartpole_millidge.py online \
  --episodes 20 \
  --max-steps-per-episode 500 \
  --device cpu \
  --hidden 100 \
  --pc-sparse-lower-to-upper 64 \
  --pc-sparse-upper-to-lower 64 \
  --out-csv python_runs/cartpole_online_sparse64_hidden100_20ep.csv \
  --infotime 5 \
  --no-adaptive-inference
```

Result: executed end to end, `best=21`, `final_avg50=11.5`. A dense hidden-100
control with the same settings produced the same result. Interpretation: this
does not yet test meaningful sparse pruning, because the current CartPole
value/policy shape is `2->100->4`; degree `64` covers all adjacent edges when
one side of each adjacency is width `2` or `4`. The actual sparse64 topology
becomes meaningful on wider adjacent layers such as `4->100->100->10`, where
the strict bounded-degree middle `100->100` adjacency has `5372` local edges
instead of `10000` dense edges, with max row degree `64` and max column degree
`64`.

Two-hidden sparse PC dynamics probe:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/probe_two_hidden_sparse_pc.py \
  --widths 4,100,100,10 \
  --degree 64 \
  --epochs 3 \
  --train-samples 128 \
  --test-samples 64 \
  --infer-ticks 20 \
  --learn-ticks 5 \
  --query-ticks 40 \
  --out-json runs/two_hidden_sparse_pc_probe.json \
  --out-md runs/two_hidden_sparse_pc_probe.md
```

Result on a synthetic CartPole-shaped teacher function:

- dense final MSE: `0.02501508102973863`
- sparse64 final MSE: `0.02529482759173019`
- sparse/dense ratio: `1.0111831163632448`
- strict middle `100->100` mask: `5372 / 10000` edges, max row/column degree
  `64 / 64`

## Modules

- `artifact_replay.py`: replays CartPole online-PC artifacts under reduced
  precision probes. It can also apply adjacent sparse layer masks with
  `--sparse-lower-to-upper` and `--sparse-upper-to-lower`.
- `fixed_point_sweep.py`: sweeps fixed-point formats against the CartPole
  online-PC artifact.
- `fixed_point_dynamics_audit.py`: audits fixed-point drift and clipping over
  generated artifacts.
- `generate_pc_tile_q4_10.py` / `generate_pc_layer_clustered_q4_10.py`:
  generate Q4.10 RTL wrappers for the active fixed-point path.
- `adjacent_sparse_topology.py`: emits the bounded adjacent-layer connectivity
  graph used by the sparse inference-engine path.
- `sweep_adjacent_sparse_artifact.py`: sweeps adjacent sparse degree caps
  through `artifact_replay.py` and writes a pass/fail table.
- `probe_two_hidden_sparse_pc.py`: compares dense and strict sparse64
  two-hidden PCNetNLayer dynamics on a CartPole-shaped teacher task.
- `generate_sparse_pc_network_q4_10.py`: emits strict adjacent-sparse
  Q4.10 RTL topology packages and JSON manifests for arbitrary layer-width
  lists. This is a wiring/topology generator only; it does not introduce shared
  arithmetic or serialized neuron execution as an area trick.
- `generate_sparse_pc_structural_q4_10.py`: emits structural sparse Q4.10 RTL
  from a topology JSON. It instantiates one independent Q4.10 lane per logical
  neuron. Current generated weights are deterministic smoke weights, not the
  final trained CartPole weights.
- `generate_sparse_pc_openlane_q4_10.py`: emits a flattened
  Yosys/OpenLane-friendly physical frontend view for the same sparse Q4.10
  network. It preserves one independent Q4.10 lane per logical neuron and does
  not share or serialize arithmetic.
- `export_sparse_pc_weights_q4_10.py`: trains/exports adjacent-sparse PC
  weights in the top-to-bottom orientation used by the structural RTL generator.
- `trace_sparse_pc_structural_q4_10.py`: simulates the generated structural
  sparse Q4.10 RTL tick semantics in Python and checks visible RTL trace
  outputs.
- `generate_tiled_k8_pc_network_q4_10.py`: emits a block-adjacent K8-tiled
  PC network using the compact-IO K8 hard macro boundary. Inter-tile backward
  traffic is carried as summed Q4.10 vectors, not full per-neuron back matrices.
  It preserves independent Q4.10 lane macros and does not share or serialize
  arithmetic.
- `pc_tile_q4_10_trace.py`: checks generated Q4.10 tile dynamics against the
  Python fixed-point trace.
- `sv2v_yosys.py`: patches assignment-pattern syntax that Yosys cannot read.
- `signoff.py`: summarizes OpenLane route, antenna, LVS, DRC, and view status.

## Removed Floating Backends

The abandoned parallel BF16 RTL/backend was removed from `03_rtl`, the
top-level behavior tapeout runner, and the run artifacts. The current product
direction is the Q4.10 fixed-point PC path documented under
`physical/experimental/openlane/pc_neuron_q4_10/`.

The old float32/HardFloat behavior tapeout path has also been retired. Keep new
physical work on the Q4.10 fixed-point learning path.

## Sparse RTL Generation Gate

Current generated CartPole-shaped sparse topology:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_network_q4_10.py \
  --widths 4,100,100,10 \
  --max-fanin 64 \
  --max-fanout 64 \
  --module cartpole_sparse_4_100_100_10_q4_10
```

Generated outputs:

- `03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_pkg.sv`
- `03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_topology.json`

Validation:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_cartpole_sparse_topology_pkg.sv \
  tb_cartpole_sparse_topology_pkg \
  03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_pkg.sv
```

Expected result:

```text
PASS tb_cartpole_sparse_topology_pkg
```

The generated package currently reports `6268 / 11400` active adjacent edges.
The middle `100->100` layer pair is `5372 / 10000`, with max source fanout
`64` and max destination fanin `64`.

Structural sparse RTL generation:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_structural_q4_10.py \
  --topology-json 03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_topology.json \
  --out-sv 03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10.sv
```

Current output:

- `03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10.sv`
- `214` independent Q4.10 neuron lanes
- `6268 / 11400` active sparse edges

Validation:

```sh
verilator --lint-only \
  -Wno-WIDTHEXPAND \
  -Wno-WIDTHTRUNC \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10.sv \
  --top-module cartpole_sparse_4_100_100_10_q4_10
```

Result: lint clean.

Small structural smoke target:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_network_q4_10.py \
  --widths 4,8,8,2 \
  --max-fanin 4 \
  --max-fanout 4 \
  --module pc_sparse_smoke_4_8_8_2_q4_10 \
  --out-sv 03_rtl/generated/pc_sparse_smoke_4_8_8_2_q4_10_pkg.sv \
  --out-json 03_rtl/generated/pc_sparse_smoke_4_8_8_2_q4_10_topology.json

/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_structural_q4_10.py \
  --topology-json 03_rtl/generated/pc_sparse_smoke_4_8_8_2_q4_10_topology.json \
  --out-sv 03_rtl/generated/pc_sparse_smoke_4_8_8_2_q4_10.sv

./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_pc_sparse_smoke_q4_10.sv \
  tb_pc_sparse_smoke_q4_10 \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/generated/pc_sparse_smoke_4_8_8_2_q4_10.sv
```

Expected result:

```text
PASS tb_pc_sparse_smoke_q4_10
```

Trained sparse `4->100->100->10` RTL instantiation:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/export_sparse_pc_weights_q4_10.py \
  --widths 4,100,100,10 \
  --degree 64 \
  --epochs 3 \
  --train-samples 128 \
  --test-samples 64 \
  --infer-ticks 20 \
  --learn-ticks 5 \
  --query-ticks 40 \
  --out-npz runs/cartpole_sparse_4_100_100_10_q4_10_weights.npz

/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_structural_q4_10.py \
  --topology-json 03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_topology.json \
  --weights-npz runs/cartpole_sparse_4_100_100_10_q4_10_weights.npz \
  --module cartpole_sparse_4_100_100_10_trained_q4_10 \
  --out-sv 03_rtl/generated/cartpole_sparse_4_100_100_10_trained_q4_10.sv
```

Current trained export result:

- final sparse MSE: `0.02529482759173019`
- generated RTL:
  `03_rtl/generated/cartpole_sparse_4_100_100_10_trained_q4_10.sv`
- `214` independent Q4.10 neuron lanes
- `6268 / 11400` active sparse edges

Validation:

```sh
verilator --lint-only \
  -Wno-WIDTHEXPAND \
  -Wno-WIDTHTRUNC \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/generated/cartpole_sparse_4_100_100_10_trained_q4_10.sv \
  --top-module cartpole_sparse_4_100_100_10_trained_q4_10

./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_cartpole_sparse_trained_q4_10.sv \
  tb_cartpole_sparse_trained_q4_10 \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/generated/cartpole_sparse_4_100_100_10_trained_q4_10.sv
```

Results:

- trained full RTL lint: clean
- trained full RTL exact smoke: `PASS tb_cartpole_sparse_trained_q4_10`
- exact RTL checked vector after two ticks:
  `[4, 15, 17, -19, 6, 6, 2, -5, -15, -13]`
- full smoke Verilator build time observed: about `233s`

Python-vs-RTL trace check:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/trace_sparse_pc_structural_q4_10.py \
  --topology-json 03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_topology.json \
  --weights-npz runs/cartpole_sparse_4_100_100_10_q4_10_weights.npz \
  --ticks 2 \
  --alpha-q 10 \
  --gamma-q 64 \
  --input-q 256,-128,96,48 \
  --expect-output-prefix 4,15,17 \
  --out-json runs/cartpole_sparse_4_100_100_10_q4_10_trace.json
```

Result:

```text
tick 2 output_state_q=[4, 15, 17, -18, 6, 6, 2, -5, -15, -13]
PASS output prefix [4, 15, 17]
```

This checks the Python Q4.10 structural model against the visible output prefix
printed by the full trained RTL smoke test. The RTL bench now checks all ten
output values directly. The standalone Python structural trace still differs by
one Q4.10 count on output index `3` (`-18` Python vs `-19` RTL), so the RTL bench
is the current executable truth for exact generated-lane semantics.

Physical frontend generation:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_openlane_q4_10.py \
  --topology-json 03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_topology.json \
  --weights-npz runs/cartpole_sparse_4_100_100_10_q4_10_weights.npz \
  --module cartpole_sparse_4_100_100_10_phys_q4_10 \
  --work-dir /tmp/ol_cartpole_sparse_4_100_100_10_phys_q4_10
```

Current physical frontend result:

- generated flat Verilog:
  `/tmp/ol_cartpole_sparse_4_100_100_10_phys_q4_10/src/cartpole_sparse_4_100_100_10_phys_q4_10.v`
- generated OpenLane config:
  `/tmp/ol_cartpole_sparse_4_100_100_10_phys_q4_10/config.json`
- Yosys/OpenLane frontend parse and opt: clean
- lanes: `214`
- active sparse edges: `6268 / 11400`
- generic optimized cells: `99656`
- arithmetic multipliers: `214`, i.e. one Q4.10 multiplier per logical PC lane
- mapped sky130 synthesis was tried but intentionally stopped before completion
  because top-level optimization was still running after several minutes; the
  next practical mapped-area step is to synthesize one representative flat64
  lane and multiply by lane count plus top-level wiring overhead, or run the
  full mapped top as an overnight job.

Representative mapped lane result:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_openlane_q4_10.py \
  --topology-json 03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_topology.json \
  --weights-npz runs/cartpole_sparse_4_100_100_10_q4_10_weights.npz \
  --module pc_lane64_l2n50_q4_10_phys \
  --work-dir /tmp/ol_pc_lane64_l2n50_q4_10_phys \
  --lane-only \
  --lane-layer 2 \
  --lane-neuron 50
```

Mapped through Yosys/ABC with
`sky130_fd_sc_hd__tt_025C_1v80.lib`:

- representative lane: hidden layer `2`, neuron `50`
- frontend cells: `464`
- frontend multipliers: `1`
- mapped sky130 cells: `12986`
- mapped flops: `2797` `sky130_fd_sc_hd__dfxtp_1`
- mapped chip area: `117727.910400 um^2`, about `0.1177 mm^2`
- scaled raw cell area for `214` lanes: about `25.19 mm^2`
- implied lane-logic die area before top-level overhead:
  about `50.39 mm^2` at 50% utilization, `83.98 mm^2` at 30% utilization

This is a mapped standard-cell estimate for the current flat64 lane RTL, not a
route-clean GDS result.

Representative embedded-lane physical result:

```sh
/home/gregoryv/miniconda3/envs/dsl2/bin/python \
  02_scripts/tapeout/generate_sparse_pc_openlane_q4_10.py \
  --topology-json 03_rtl/generated/cartpole_sparse_4_100_100_10_q4_10_topology.json \
  --weights-npz runs/cartpole_sparse_4_100_100_10_q4_10_weights.npz \
  --module pc_lane64_l2n50_embedded_q4_10_phys \
  --work-dir /tmp/ol_pc_lane64_l2n50_embedded_q4_10_phys \
  --embedded-lane-probe \
  --lane-layer 2 \
  --lane-neuron 50
```

This probe keeps the 64-wide `x_vec`, 64-wide `back_in`, and 64-wide
`back_vec` signals local to the wrapper instead of exposing them as top-level
pins. It still instantiates one independent Q4.10 lane core and does not share
or serialize arithmetic.

OpenLane run:

```sh
WORK_DIR=/tmp/ol_pc_lane64_l2n50_embedded_q4_10_phys \
RUN_TAG=embedded_lane64_l2n50_area3_density15_route_probe \
OPENLANE_DOCKER_ARGS='--memory 12g --cpus 4 --name ol_embedded_lane64_l2n50_nomagic_route_probe' \
physical/experimental/openlane/pc_network_shape/scripts/run_shape.sh
```

Result:

- flow status: completed
- synthesis completed with `AREA 3`, `SYNTH_SHARE_RESOURCES=false`
- exposed-bus lane failed IO placement earlier: `2752` IO pins exceeded `1704`
  available pin positions
- embedded-bus lane passed IO placement, placement, CTS, global route, and
  detailed route
- detailed route: `0` DRC violations; `reports/routing/drt.drc` is empty
- antenna repair: global route repaired down to `0` antenna violations, but
  final OpenROAD ARC still reports `334` pin and `291` net antenna violations
- LVS from LEF: `Circuits match uniquely`, `lvs_total_errors=0`
- timing: `wns=0.0`, `tns=0.0` at `CLOCK_PERIOD=100 ns`
- routed wire length: `1871649 um`
- vias: `220058`
- synthesized cells: `28788`
- total cells after physical insertion: `35033`
- pin antenna violations: `334`
- net antenna violations: `291`
- die area: `2.898766952625 mm^2`
- core area: `2838516.1119999997 um^2`

The generator disables `RUN_MAGIC_DRC` and `MAGIC_DRC_USE_GDS` for these
DEF/ODB route probes. For this probe, the meaningful result is router-clean
DEF/ODB plus LEF-based LVS, not full-GDS signoff.

Rejected antenna cleanup probe:

- enabling blanket heuristic diode insertion with threshold `30` inserted
  `28338` diodes before route
- first-pass DRT worsened from `16033` to `20815` violations
- the run was stopped; do not use blanket heuristic diode insertion as the next
  default

Targeted antenna cleanup:

- use `physical/experimental/openlane/pc_network_shape/scripts/routing_targeted_ant_diode_only_patch.tcl`
  with `TARGET_DIODE_PINS_FILE`; this inserts diodes only on named ARC
  violator pins and avoids the broader driver-cloning route patch
- baseline embedded-lane ARC: `334` pin / `291` net antenna violations
- targeted pass 1 from baseline `37-antenna_violators_pins.txt`: inserted
  `334` targeted diodes; final ARC improved to `113` pin / `104` net while
  keeping `DRT=0`, `LVS=0`, `wns=0.0`, `tns=0.0`
- residual-only pass 2 was rejected: using only the pass-1 residual list
  worsened ARC to `282` pin / `249` net
- cumulative pass from baseline plus pass-1 residual pins: inserted `407`
  targeted diodes; final ARC improved to `94` pin / `86` net with `DRT=0`,
  `LVS=0`, `wns=0.0`, `tns=0.0`
- cumulative pass 2 from baseline plus pass-1 plus cumulative residual pins:
  inserted `461` target pins; current best final ARC is `79` pin / `72` net
  with `DRT=0`, `LVS=0`, `wns=0.0`, `tns=0.0`
- cumulative pass 3 from `494` target pins completed route/LVS/timing clean
  but worsened ARC slightly to `81` pin / `74` net, so do not use it as the
  baseline
- duplicate-target support was added to `targeted_diodes.py`: repeating an
  `INST/PIN` line now creates additional diode instances on that same target
  with `_DUPn` suffixes
- residual-double pass from the cumulative-pass-2 baseline: `619` targeted
  diode placements; final ARC improved to `67` pin / `63` net with `DRT=0`,
  `LVS=0`, `wns=0.0`, `tns=0.0`
- residual-double pass 2: `753` targeted diode placements; current best
  diode-only final ARC is `62` pin / `55` net with `DRT=0`, `LVS=0`,
  `wns=0.0`, `tns=0.0`
- residual-double pass 3: `877` targeted diode placements; final ARC improved
  to `38` pin / `37` net with `DRT=0`, `LVS=0`, `wns=0.0`, `tns=0.0`, and
  no max-slew violations
- residual-double pass 4: `953` targeted diode placements; current best
  diode-only final ARC is `30` pin / `30` net with `DRT=0`, `LVS=0`,
  `wns=0.0`, `tns=0.0`, and no max-slew violations
- residual-double pass 5: `1013` targeted diode placements completed clean
  route/LVS/timing, but worsened ARC to `34` pin / `34` net; reject as the
  baseline
- residual-single pass 5: `983` targeted diode placements completed clean
  route/LVS/timing, but landed at `31` pin / `29` net; reject because it does
  not beat the `30` pin / `30` net clean baseline
- targeted clone-residual probe: cloned only the `62` residual drivers and
  inserted the same `753` targeted diodes; final ARC improved slightly to
  `58` pin / `54` net with `DRT=0`, `LVS=0`, `wns=0.0`, `tns=0.0`, but it
  introduced `22` max-slew violations, so it is not the current clean baseline
- targeted clone-residual-30 probe: cloned only the `30` residual drivers from
  the clean `30/30` baseline and inserted the same `953` targeted diodes; it
  worsened ARC to `51` pin / `42` net and introduced `1` max-slew violation,
  so reject this path for the current baseline
- fanout-6 topology probe from the `30/30` baseline is rejected: changing
  `MAX_FANOUT_CONSTRAINT` from `10` to `6` invalidated most existing diode
  targets and produced thousands of detailed-route violations before signoff
- weighted low-diode residual probe is rejected: adding `49` extra targeted
  diodes to low/zero-diode residual nets inserted `1002` diodes total but hit
  `15961` detailed-route violations after the first DRT iteration
- zero-only residual probe is rejected: adding only `8` extra targeted diodes
  to residual nets with zero targeted diodes still produced the same DRT
  congestion pattern, so the `30/30` last mile should not be attacked by
  simply adding more local sink diodes
- post-route targeted diode ECO is rejected for antenna closure: adding and
  legalizing `30` or `120` post-route diodes on the residual pins works after
  removing fillers, but final OpenROAD ARC still reports `30` pin / `30` net
  violations because the added diode pins are not physically routed into the
  signal wires
- rerouting from the diode-legalized pre-route ODB with `repair_antennas`
  reached `DRT=0`, but final ARC worsened to `117` pin / `108` net, so reject
  that route
- aggressive GRT antenna margin is rejected: `GRT_ANT_MARGIN=80` completed with
  `DRT=0`, `LVS=0`, and no setup/hold violations, but worsened final ARC to
  `51` pin / `50` net and introduced `66` max-slew violations
- moderate GRT antenna margin is rejected: `GRT_ANT_MARGIN=30` completed with
  `DRT=0`, `LVS=0`, and no setup/hold violations, but worsened final ARC to
  `32` pin / `31` net and introduced `4` max-slew violations
- met1 global-route derate probes are rejected for last-mile antenna closure:
  `GRT_LAYER_ADJUSTMENTS=0.99,0.3,0,0,0,0` reproduced the `30` pin / `30` net
  baseline exactly, while `0.99,0.5,0,0,0,0` worsened ARC to `63` pin / `60`
  net and `0.99,0.7,0,0,0,0` worsened ARC to `48` pin / `42` net
- zero-margin GRT antenna repair is rejected: `GRT_ANT_MARGIN=0`,
  `GRT_ANT_ITERS=40`, `GRT_MAX_DIODE_INS_ITERS=3` completed with `DRT=0`,
  `LVS=0`, and clean setup/hold, but worsened final ARC to `39` pin / `34`
  net
- longer baseline-margin GRT antenna repair does not help: `GRT_ANT_MARGIN=10`,
  `GRT_ANT_ITERS=40`, `GRT_MAX_DIODE_INS_ITERS=3` completed cleanly but
  reproduced the current `30` pin / `30` net baseline exactly
- residual split-buffer probe is rejected as a direct closure path: splitting
  the top `9` residual antenna nets before global route completed with
  `DRT=0`, `LVS=0`, and clean setup/hold, but worsened final ARC to `31` pin /
  `30` net
- residual split-buffer plus extra-diode probe is also rejected: keeping the
  same top-`9` split buffers and appending the split-run residual pins to the
  targeted diode list completed with `DRT=0`, `LVS=0`, and clean setup/hold,
  but worsened final ARC to `37` pin / `35` net
- sink-side residual split-buffer pass 1 improved the baseline: placing split
  buffers at `90%` toward the top-`9` residual sinks completed with `DRT=0`,
  `LVS=0`, and clean setup/hold, and improved final ARC to `28` pin / `27`
  net
- sink-side residual split-buffer pass 2 is the current best route-probe
  configuration: targeting the next top-`9` residual sinks at `90%` completed
  with `DRT=0`, `LVS=0`, and clean setup/hold, and improved final ARC to `27`
  pin / `25` net
- sink-side residual split-buffer pass 3 is rejected: targeting the next
  top-`9` residual sinks completed route/LVS/timing clean, but worsened final
  ARC to `37` pin / `35` net

Current best route-probe run:

```text
/tmp/ol_pc_lane64_l2n50_embedded_q4_10_phys/runs/embedded_lane64_l2n50_targetdiode_residual_double4_split_frac90_pass2_top9_route_probe
```

Current best route-probe metrics:

- detailed route: `tritonRoute_violations=0`; `reports/routing/drt.drc` is
  empty
- final ARC: `pin_antenna_violations=27`,
  `net_antenna_violations=25`
- LVS from LEF: `Circuits match uniquely`, `lvs_total_errors=0`
- timing: `wns=0.0`, `tns=0.0`, `spef_wns=0.0`, `spef_tns=0.0`
- diode cells: `1183`
- total cells: `306929`
- routed wire length: `1874258 um`
- vias: `221575`
- die area: `2.898766952625 mm^2`
- core area: `2838516.1119999997 um^2`
