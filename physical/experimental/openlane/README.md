# Experimental OpenLane hardening flows

This directory captures the scratch flow used to harden:

- `neuron_core_single_back_n3m3`: a `neuron_core_single_back` wrapper with `N=3`, `M=3`
- `pc_layer_grid_k3`: a physical-integration wrapper with three hardened neuron macros placed in a row
- `pc_layer_k3_n3_m3`: a real-layer `pc_layer`-style wrapper with `K=3`, `N=3`, `M=3` using the same three neuron macros
- `tiny_network_2_3_2`: a first multi-layer inference-engine demonstrator with seven neuron macros in a `{2,3,2}` physical grid
- `tiny_network_layers_3_3_3`: a layer-hierarchical full-PC demonstrator with three `pc_layer_k3_n3_m3` macros in a `{3,3,3}` physical grid, including the backward/update interface

The flow is intentionally experimental. It is here to make the current GDS/IR experiments reproducible without committing generated layout artifacts.

## Current frozen target

The minimal predictive-coding tapeout target is **one**
`pc_layer_k3_n3_m3` macro with the full backward/update matrix interface
preserved. Treat this as Tapeout A:

```sh
physical/experimental/openlane/run_tapeout_a.sh
```

The current antenna-repair route-clean candidate is reproducible with:

```sh
physical/experimental/openlane/run_tapeout_a_antrepair.sh
```

The full layer-hierarchical `{3,3,3}` parent remains a useful scalability probe,
but it is not the next tapeout target. The current parent-level blocker is
detailed-route pin-access scaling around large full-interface layer macros. Do
not work around that by pruning `back_matrix_kn_flat[*]` or
`back_matrix_nk_flat[*]`.

The next BF16 CartPole direction is a bounded-stream layer contract rather than
another full-interface top-level bus. See
`pc_layer_bf16/SCALABLE_LAYER_CONTRACT.md`. That contract keeps the PC tick
equations, mutable weights, and online learning target, but moves full internal
state/matrix ownership inside each layer macro so parent-level routing scales
with lane count instead of flattened matrix size.

Current RTL status for that direction: `pc_layer_bf16_stream_adapter` passes
toy query/learn equivalence and all three real CartPole layer shapes
`K,N,M = 2,8,1`, `8,4,2`, and `4,8,8`. The first three-layer parent scheduler,
`cartpole_bf16_stream_network`, passes query, nonzero-alpha learn, and
query-after-learn equivalence against the flat BF16 reference. The next gate is
physical lowering/OpenLane for the stream parent and/or stream layer macros.
The first stream-layer physical probe is documented in
`pc_layer_bf16/STREAM_LAYER_K2_N8_M1_COMPARE.md`: it cuts the `K=2,N=8,M=1`
macro boundary from roughly `1547` bits to `203` bits, but the standalone
stream macro synthesized larger and was stopped during detailed-route pin
access. That means the stream contract helps parent composition, while the BF16
layer internals still need physical compaction.

The BF16 neuron-tile correction has started under `pc_neuron_bf16/`. The first
fixed-shape tile, `neuron_core_single_back_bf16_n8_m1_relu`, completed OpenLane,
generated final `GDS/LEF/LIB/DEF/SPEF`, and reached `0` TritonRoute violations.
It is not signoff-clean yet: Magic DRC, antenna, timing electrical checks, and
explicit LVS audit remain. This is now the right base for a BF16 stream layer
built from hard neuron tiles instead of a flat BF16 arithmetic blob.

See `TAPEOUT_A.md` for the frozen contract, run recipe, and verification gates.
See `TAPEOUT_A_ARTIFACTS.md` for current run artifacts, checksums, and signoff
status.

## External assumptions

Defaults match the local setup used during exploration:

- OpenLane checkout: `/home/gregoryv/Documents/mortalcomputer/OpenLane`
- PDK root: `/home/gregoryv/.ciel`
- PDK: `sky130A`
- Docker image: `ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64`
- Generated scratch roots:
  - `/tmp/ol_neuron_core_single_back`
  - `/tmp/ol_pc_layer_grid_k3`
  - `/tmp/ol_pc_layer_k3_n3_m3`
  - `/tmp/ol_tiny_network_2_3_2_grid_targetblock`
  - `/tmp/ol_tiny_network_2_3_2_grid_allow_congestion`
  - `/tmp/ol_tiny_network_layers_3_3_3_*`

Override these with environment variables if needed:

```sh
export OPENLANE_ROOT=/path/to/OpenLane
export PDK_ROOT=/path/to/.ciel
export PDK=sky130A
export OPENLANE_IMAGE=ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64
```

## Overnight run

From the repo root:

```sh
physical/experimental/openlane/run_all.sh
```

This runs the neuron macro first, then prepares and runs the three-macro `pc_layer_grid_k3` wrapper against the generated neuron macro views.

To rebuild the full layer-hierarchical `{3,3,3}` stack after `/tmp` cleanup or a
crashed OpenLane session, for parent-level scalability debugging only:

```sh
physical/experimental/openlane/run_layers_3_3_3.sh
```

This runs the dependency chain used by the latest parent-level probe:

- `neuron_core_single_back_n3m3` into `/tmp/ol_neuron_core_single_back/runs/n3m3_macro_roomy`
- `pc_layer_k3_n3_m3` with the pin-ordered, congestion-allowed target-block recipe into `/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion/runs/pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16`
- `tiny_network_layers_3_3_3` with the wide/channelized/pin-ordered layer macro recipe into `/tmp/ol_tiny_network_layers_3_3_3_wide_layer_macro_channelized_pinordered/runs/tiny_network_layers_3_3_3_wide_layer_macro_channelized_pinordered_drt16`

## Individual runs

Neuron macro:

```sh
physical/experimental/openlane/neuron_core_single_back_n3m3/scripts/run.sh
```

PC layer grid:

```sh
physical/experimental/openlane/pc_layer_grid_k3/scripts/run.sh
```

Real `pc_layer K=3,N=3,M=3` wrapper:

```sh
physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run.sh
```

Wide-channel PC layer grid routing probe:

```sh
physical/experimental/openlane/pc_layer_grid_k3/scripts/run_wide_route.sh
```

This variant keeps the same three neuron macros, widens the row to a `10400um x 3400um`
die, and places the macros on a larger horizontal grid:

```text
u_core0 134.16 132.22 N
u_core1 3666.96 132.22 N
u_core2 7199.76 132.22 N
```

It disables IR reporting by default so it can be used as a faster route-cleanliness
experiment. Override route repair depth with:

```sh
DRT_OPT_ITERS=12 physical/experimental/openlane/pc_layer_grid_k3/scripts/run_wide_route.sh
```

Track-phase shifted wide-channel probe:

```sh
physical/experimental/openlane/pc_layer_grid_k3/scripts/run_wide_shift4p6.sh
```

This keeps the wide spacing but shifts all three macro origins by `4.6um` in X:

```text
u_core0 138.76 132.22 N
u_core1 3671.56 132.22 N
u_core2 7204.36 132.22 N
```

Banded macro-edge abstract probe:

```sh
physical/experimental/openlane/pc_layer_grid_k3/scripts/run_wide_edgebands.sh
```

This adds narrow left-edge `met4` obstructions only around the observed failing
pin-access bands:

```text
RECT 0.000 900.000 16.000 1250.000
RECT 0.000 2300.000 16.000 2550.000
```

Global antenna repair is disabled by default for this probe because the banded
abstract reached global-route antenna repair, then hit the same OpenROAD antenna
repair failure seen in other macro-heavy experiments. The point of this probe is
to test detailed-route cleanliness first.

To run the same recipe through signoff and default-source IR:

```sh
RUN_TAG=grid_k3_wide_edgebands_signoff_ir_drt16 RUN_IRDROP_REPORT=true \
  physical/experimental/openlane/pc_layer_grid_k3/scripts/run_wide_edgebands.sh
```

Real `pc_layer K=3,N=3,M=3` with the same wide/banded recipe:

```sh
physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_wide_edgebands.sh
```

Real `pc_layer K=3,N=3,M=3` with the targeted met4 blockage that closes the
remaining route short:

```sh
physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_wide_targetblock.sh
```

Real `pc_layer K=3,N=3,M=3` with explicit full-interface pin ordering:

```sh
physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_wide_targetblock_pinorder_allow_congestion.sh
```

This keeps the full PC layer interface, including `back_from_down_flat`,
`back_matrix_kn_flat`, and `back_matrix_nk_flat`. The pin order spreads major
bus families across macro edges so the layer can be reused as a parent-facing
macro instead of solving top-level routing by deleting backward/update signals.

Tiny `{2,3,2}` multi-layer network demonstrator:

```sh
physical/experimental/openlane/tiny_network_2_3_2/scripts/run_grid_targetblock.sh
```

This places seven `neuron_core_single_back_n3m3` macros in three physical
columns:

```text
u_l0_n0 134.16 132.22 N
u_l0_n1 134.16 3032.22 N
u_l1_n0 3666.96 132.22 N
u_l1_n1 3666.96 3032.22 N
u_l1_n2 3666.96 5932.22 N
u_l2_n0 7199.76 132.22 N
u_l2_n1 7199.76 3032.22 N
```

The stricter global router stops on small capacity-zero macro-edge congestion in
this target. To allow route guides through to detailed routing:

```sh
physical/experimental/openlane/tiny_network_2_3_2/scripts/run_grid_allow_congestion.sh
```

Collapsed parent-abstract and final-GDS probes:

```sh
physical/experimental/openlane/tiny_network_2_3_2/scripts/run_grid_collapsed_obs.sh
physical/experimental/openlane/tiny_network_2_3_2/scripts/run_grid_final_gds.sh
physical/experimental/openlane/tiny_network_2_3_2/scripts/run_grid_final_gds_met2.sh
```

These keep the same RTL and macro grid. The collapsed-OBS variants replace dense
lower-layer macro OBS shapes with coarse parent-level interior blockages while
preserving signal pins and met4 macro obstructions. The `final_gds` variant also
uses `ROUTING_CORES=8`; the `final_gds_met2` variant additionally tries
`RT_MIN_LAYER=met2`/`DRT_MIN_LAYER=met2`.

Layer-macro `{3,3,3}` network probes:

```sh
physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_grid_layer_macro.sh
physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_wide_layer_macro.sh
physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_wide_layer_macro_pins_only.sh
physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_wide_layer_macro_upper_over.sh
physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_wide_layer_macro_channelized.sh
physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_wide_layer_macro_channelized_pinordered.sh
physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_wide_layer_macro_boundary_pins.sh
physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_wide_layer_macro_channelized_pruned.sh
```

These use the `pc_layer_k3_n3_m3` signoff GDS/LEF/LIB from:

```text
/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock/runs/pc_layer_k3_n3_m3_wide_targetblock_drt16/results/signoff/
```

The layer macro is placed in three horizontal columns:

```text
u_layer0 134.16 132.22 N
u_layer1 14134.16 132.22 N
u_layer2 28134.16 132.22 N
```

Do not prune the backward/update matrix interface to make the parent route
easier. In particular, keep both `back_matrix_kn_flat[*]` and
`back_matrix_nk_flat[*]` present in the layer macro abstract. Those pins are not
decorative routing burden; they are part of the full predictive-coding/inference
engine contract. A parent-level hardening experiment that removes them is no
longer proving the real inference engine fabric.

This also applies when experimenting with serialized wrappers. Serialization may
reduce the number of wires exposed between hardened parent blocks, but it must
not delete the logical matrix state. A valid serial wrapper captures or emits
the full matrix over multiple cycles; an invalid one removes back-matrix
entries to make routing easier.

Valid pin-reduction work should happen at the neuron wrapper boundary, not by
removing the layer matrix contract. For a mortality/minimal neuron macro:

- It is valid to remove the parallel `theta_preset_ieee[*]` macro pins when the
  initial weights are fixed by localparams/ROM/config state. The neuron still
  stores and updates `theta[]` internally.
- It is valid to bake `alpha_ieee` and `gamma_ieee` into a physical macro variant
  for a fixed-learning-rate tapeout experiment.
- It is valid to use a hidden-neuron wrapper that ties `x_set_en=0` and
  `x_obs_ieee=0`, removing clamp/observation pins from neurons that are never
  externally observed.
- It is not valid to remove `x_vec_ieee`, `back_in_ieee`, `x_i_ieee`, or
  `back_vec_ieee` from a predictive-coding neuron macro; those are the local PC
  state and message-passing interface.

For the `N=3,M=3` physical wrapper, the current signal-pin counts excluding
power are:

```text
neuron_core_single_back_n3m3             520 pins
neuron_core_single_back_n3m3_mortality   360 pins  (-160)
neuron_core_single_back_n3m3_hidden_mortality 327 pins  (-193)
```

The `run_wide_layer_macro_channelized_pinordered.sh` variant uses the
full-interface pin-ordered `pc_layer_k3_n3_m3` macro by default:

```text
/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion/runs/pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16/results/signoff/
```

The `run_wide_layer_macro_boundary_pins.sh` variant keeps the same full
interface and same generated layer macro artifacts, but synthesizes a lighter
parent-only LEF abstract. Every signal port remains present; the abstract
replaces detailed signal-pin shapes with one simple boundary `met4` rectangle
per pin on the intended macro edge. This is meant to attack parent detailed-route
pin-access scaling without deleting any backward/update bus.

Serial32 wrapper status:

- `pc_layer_k3_n3_m3_mortality_serial32_wrapper` wraps the real mortality layer
  macro and presents narrow 32-bit data lanes to the parent while reconstructing
  the full internal layer buses.
- The baseline wrapper reconnaissance run completed detailed routing with 296
  TritonRoute violations. Global routing overflow was 8590.
- A larger wrapper floorplan with a lighter child abstract reduced global-route
  overflow from 8590 to 128, but detailed routing stalled during pin access
  after `Complete 1000 pins`.
- A fully collapsed child abstract preserved all 1164 logical child pins but
  blocked too much upper metal and stalled in global-route overflow cleanup.
- A channelized upper-metal child abstract preserved all 1164 logical child pins
  and reached detailed route. Global-route overflow was 1470, but detailed
  routing again stalled after `Complete 1000 pins`.
- A wrapper-level serial pin-order plan is now available at
  `tiny_network_layers_3_3_3/variants/wrapper_serial32/pin_order.cfg`, wired
  through `FP_PIN_ORDER_CFG` by
  `tiny_network_layers_3_3_3/scripts/run_serial32_wrapper_pinordered.sh`.
  Keeping the same small wrapper floorplan, this reduced detailed-route
  violations from 296 to 5 at `DRT_OPT_ITERS=16`, then to 2 at
  `DRT_OPT_ITERS=32` (`1` met1 short and `1` met2 short). The flow still fails
  at Magic GDS in route-only mode because child GDS is omitted for
  reconnaissance.
- Moving the child layer macro from `u_layer 100.00 100.00 N` to
  `u_layer 180.00 100.00 N` opens the west-side serial access channel and closes
  those last local shorts. The route-only run
  `pc_layer_k3_n3_m3_mortality_serial32_wrapper_pinordered_x180_drt32`
  completed with 0 TritonRoute violations and global-route overflow 137.
- The same clean route recipe with child GDS included,
  `pc_layer_k3_n3_m3_mortality_serial32_wrapper_pinordered_x180_gds_drt32`,
  also completed detailed routing with 0 TritonRoute violations and generated
  real signoff artifacts: GDS, KLayout GDS, LEF, LIB, SDF, and SPICE. LVS is not
  clean yet (`Total errors = 4571`, device count difference 0, net count
  difference 4229). Magic DRC was interrupted after stalling in `drc(full)`;
  `reports/signoff/drc.rpt` was still empty, so Magic DRC is not a completed
  result.
- The next useful cleanup is not matrix pruning. It is to make the serial32
  wrapper signoff-clean by fixing the LVS extraction/abstract mismatch, then
  completing Magic DRC and antenna checks.
- A real `{3,3,3}` parent RTL now exists at
  `tiny_network_layers_3_3_3/src/tiny_network_layers_3_3_3_mortality_serial32_wrapper.v`.
  It instantiates three real `pc_layer_k3_n3_m3_mortality_serial32_wrapper`
  macros and connects them with the narrow serial32 channels.
- Parent route probe
  `tiny_network_layers_3_3_3_mortality_serial32_wrapper_parent_drt32` accepts
  the real wrapper LEF/LIB and completes global route, but stalls in DRT pin
  access around `Complete 500 pins`.
- A synthesized parent-facing wrapper LEF,
  `/tmp/pc_layer_k3_n3_m3_mortality_serial32_wrapper.parent_boundary.lef`, keeps
  all 193 wrapper pins and replaces detailed internal pin/OBS geometry with
  simple boundary pins and coarse obstructions. With that LEF, parent DRT
  completes pin access and enters actual detailed routing. The first pass is not
  yet route-clean: it falls from 3782 violations to 1917 after one optimization
  pass, then bounces back into the thousands. This is now a route-convergence
  problem, not a parent pin-access wall.
- A wider parent placement reduced global-route overflow from 3756 to 678, but
  it regressed DRT pin access and stalled around `Complete 200 pins`. Forcing
  parent routing to `met3+` also reached global route, but stalled at the same
  pin-access point. Do not repeat those exact probes as-is.
- Additional parent-facing abstract probes added an edge-open upper-metal OBS
  mode and side-specific boundary-pin layer support in
  `pc_layer_grid_k3/scripts/make_met4_only_lef.py`. These probes preserve all
  193 serial32 wrapper pins; they only change parent abstract geometry.
  Results:
  - `parent_boundary_upperchannels`: met4/met5 channel OBS reduced region-query
    size but still stalled at `Complete 500 pins`; global-route overflow was
    1760.
  - `parent_boundary_edgeopen`: leaves simple edge corridors open on met4/met5.
    Global-route overflow was 1745, and DRT still stalled at `Complete 500 pins`.
  - `parent_boundary_edgeopen_met5pins`: moves all synthetic signal pins to
    met5. DRT no longer silently stalls, but fails pin access immediately on
    east/west pins, first `u_layer0/back_up_valid_o`.
  - `parent_boundary_edgeopen_met5pins_wide`: larger met5 pin rectangles still
    fail on the same east/west pin, so pure met5 is not the right edge-pin
    layer choice.
  - `parent_boundary_edgeopen_hybridpins`: keeps east/west pins on met4 and
    moves north/south pins to met5. It fails pin access on south observation
    pins, first `x_obs_data_i[0]`, while global-route overflow remains 1745.
  - `parent_boundary_edgeopen_met4rails`: keeps all signal pins on met4 and
    stretches each synthetic boundary pin into an 8.000um-deep pin-owned access
    rail. This preserves all 193 pins but still stalls at `Complete 500 pins`;
    global-route overflow remains 1745 on met4.
  - `parent_boundary_fullobs_met4rails`: combines full upper-metal interior OBS
    with 8.000um-deep met4 pin rails. It reduces met4/met5 region-query sizes
    but regresses global-route overflow to 3826, mostly on li1/met1/met2, and
    still stalls at `Complete 500 pins`.
  - `parent_boundary_fullobs_met4rails_moderate`: uses smaller 2.760um-deep
    met4 pin rails. It also preserves all 193 pins, reaches DRT, and stalls at
    `Complete 500 pins`; global-route overflow is 3745.
  Current conclusion: simply making met4 boundary pins larger/deeper is not the
  fix. It either leaves the edge-open pin-access stall unchanged or regresses the
  full-OBS route family. The next useful probe should change the parent
  integration topology, not just pin rectangle size: add a narrow real
  feedthrough/access shim or wrapper-side registered lane macro with a small
  legal OpenLane-generated abstract, while preserving every logical
  serial32/full-matrix signal over the wrapper contract.
- Role-specific serial32 shim probe:
  - Added RTL shims `pc_layer_k3_n3_m3_mortality_serial32_shim_l0`,
    `_shim_l1`, and `_shim_l2`. Each shim instantiates the full
    `pc_layer_k3_n3_m3_mortality_serial32_wrapper` internally, but exposes only
    the ports actually used by that layer role. This does not prune the internal
    full matrix/wrapper contract; it removes unused parent-facing pins from the
    physical parent interface.
  - Added `run_serial32_shim.sh`, role-specific pin-order files, and a shimmed
    parent RTL/top flow. The config renderer now supports explicit
    `EXTRA_LEFS`, `EXTRA_GDS_FILES`, and `EXTRA_LIBS` arrays for mixed hard
    macros.
  - Individual shim hardening results:
    - l0: 1 global-route overflow, then 0 final DRT violations. Generated GDS,
      KLayout GDS, LEF, and LIB under
      `/tmp/ol_pc_layer_k3_n3_mortality_serial32_shim_l0_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l0_drt32_gds/results/signoff/`.
    - l1: 0 global-route overflow and 0 final DRT violations. Generated GDS,
      KLayout GDS, LEF, and LIB under
      `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l1_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l1_drt32_gds/results/signoff/`.
    - l2: 0 global-route overflow and 0 final DRT violations. Generated GDS,
      KLayout GDS, LEF, and LIB under
      `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l2_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_drt32_gds/results/signoff/`.
    - All three shim runs were stopped at Magic DRC after route-clean artifacts
      were present, because Magic DRC entered the same slow `uses` loop seen in
      earlier macro runs.
  - Shimmed `{3,3,3}` parent probe:
    - `tiny_network_layers_3_3_3_mortality_serial32_shimmed_parent_drt32_gds`
      accepted all three shim macros and reached DRT. Global-route overflow was
      3632, concentrated on `li1`, and DRT stalled at `Complete 300 pins`.
    - `tiny_network_layers_3_3_3_mortality_serial32_shimmed_parent_met2_drt32`
      forced parent routing to start at `met2`. This moved the overflow to
      `met2` and worsened it to 3824; DRT still stalled at `Complete 300 pins`.
  Current shim conclusion: the topology change works locally, and the
  role-specific shims are route-clean hard macros. The remaining parent blocker
  is not the old raw-wrapper pin wall; it is parent-level routing through three
  large shim abstracts, with lower-layer overflow and DRT pin-access still
  stopping at 300 pins. Next parent experiment should either widen/space the
  three shim macros substantially or make the parent integration even narrower
  with explicit inter-shim feedthrough lanes/register slices between macros.
- Follow-up parent-spacing/lane probes:
  - Added `serial32_shimmed_parent_wide/macro_placement.cfg`, moving the three
    shim macros to `x=100`, `17500`, and `34900`, and ran a wider/taller parent
    area (`54500 x 6200`). This reduced global-route overflow from 3632 to 1210,
    still concentrated on `li1`, but DRT still stalled at `Complete 300 pins`.
    The larger die also increased met4/met5 shape-query sizes, so spacing alone
    is not enough.
  - Added `pc_serial32_lane_slice` and
    `tiny_network_layers_3_3_3_mortality_serial32_shimmed_lanes`, inserting one
    registered serial lane slice between l0/l1 and l1/l2 in each direction. This
    preserves the serial valid/index/data contract but adds one cycle per
    inter-layer hop.
  - The first lane-slice parent attempt failed because the lane slice is
    synthesizable RTL, not a hard macro; after adding `EXTRA_VERILOG_FILES`
    support to the renderer and letting the lane slices place as standard cells,
    the wide lane-sliced parent reached DRT but still stalled at `Complete 300
    pins`. Global overflow remained 1210 on `li1`, while DRT region-query size
    got worse because the parent now had hundreds of extra standard-cell shapes.
  Current lane conclusion: standard-cell feedthrough/register slices in the
  parent are not the right physical form. If we use feedthrough lanes, harden
  them as tiny macros with small legal abstracts, or otherwise keep parent-level
  standard-cell clutter away from the macro pin-access problem.
- Hard-lane macro probe:
  - Added a standalone OpenLane flow for `pc_serial32_lane_slice`:
    `tiny_network_layers_3_3_3/scripts/run_serial32_lane_slice.sh`,
    `config_lane_slice.json.in`, and
    `variants/serial32_lane_slice/pin_order.cfg`.
  - Run:
    `/tmp/ol_pc_serial32_lane_slice/runs/pc_serial32_lane_slice_drt32`.
    The flow completed in about 40 seconds and emitted usable signoff
    `pc_serial32_lane_slice.{lef,gds,lib}`. The macro is `1200 x 900 um`,
    with 73 synthesized flops and `0` final TritonRoute violations.
  - This first tiny macro is not signoff-clean yet: Magic reported 1704 DRC
    violations, LVS metrics reported 705 total errors, and OpenROAD antenna
    reported 75 net / 75 pin violations. Treat it as a route-topology probe
    artifact, not a final tapeout macro.
  - Added a hard-lane parent script:
    `tiny_network_layers_3_3_3/scripts/run_serial32_shimmed_hard_lanes_parent.sh`,
    with a combined shim/lane blackbox file and explicit macro placements for
    `u_lane01` and `u_lane12`.
  - Run:
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_shimmed_hard_lanes_parent/runs/tiny_network_layers_3_3_3_mortality_serial32_shimmed_hard_lanes_parent_drt32`.
    This accepted all five macros and improved global routing substantially:
    GRT overflow went from 1210 on the wide/stdcell-lane parent to `0`, routed
    nets were 414, and parent clock nets dropped from 185 in the stdcell-lane
    parent to 71.
  - DRT still did not converge. It moved past the old `Complete 300 pins` wall
    and reached `Complete 600 pins`, then stopped making progress in pin access
    and was manually stopped. This is progress, but the remaining blocker is
    still parent macro pin access, especially around the large shim abstracts.
  Current hard-lane conclusion: hardening feedthrough/register lanes is the
  right direction because it removes global overflow and parent stdcell clutter.
  The next physical fix should simplify the lane macro abstract/power geometry
  and reduce the shim LEF obstruction seen by DRT, rather than adding more loose
  parent stdcells.
- Flat hard-lane macro probe:
  - Added reproducible wrappers:
    `tiny_network_layers_3_3_3/scripts/run_serial32_lane_slice_flat.sh` and
    `tiny_network_layers_3_3_3/scripts/run_serial32_shimmed_flat_hard_lanes_parent.sh`.
  - Lane run:
    `/tmp/ol_pc_serial32_lane_slice_flat/runs/pc_serial32_lane_slice_flat_3000x500_drt32`.
    This used a `3000 x 500 um` macro instead of `1200 x 900 um`. It remained
    TritonRoute-clean with `0` final route violations and emitted LEF/GDS/LIB.
    The flatter shape improved several local signoff indicators but did not
    finish signoff cleanly:
    - Magic DRC metrics: `426 -> 97`; manufacturability total: `1704 -> 386`
    - LVS total errors: `705 -> 234`; manufacturability still says
      `Design is LVS clean`, but the detailed LVS log still has device/net
      mismatches, so keep treating it as not final.
    - Antenna: `75/75 -> 74/74` net/pin violations.
  - Parent run:
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_parent/runs/tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_parent_drt32`.
    GRT stayed clean with `0` overflow. Total global wirelength improved
    slightly from `4,406,622 um` to `4,372,971 um`, with 415 routed nets and 72
    clock nets.
  - DRT still stalled in pin access at `Complete 600 pins`, same as the
    non-flat hard-lane parent. Flattening the lane macro helped the lane macro
    quality but did not solve the parent route wall.
  Current flat-lane conclusion: the remaining blocker is dominated by the large
  shim macro abstracts / exposed pin-access geometry, not by lane-slice aspect
  ratio. Next experiment should generate reduced-obstruction route-facing LEFs
  for the three shim macros while preserving all logical serial32/full-matrix
  contract pins.
- Route-facing shim LEF probes:
  - Added `make_route_facing_lef.py` and `make_route_facing_shim_lefs.sh`.
    These preserve every `PIN` block verbatim and replace the detailed child
    `OBS` geometry with simple coarse keepouts. This does not prune any
    logical serial32/full-matrix functionality.
  - Lower-layer coarse OBS variant:
    `OBS_LAYERS=li1,met1,met2,met3`, output under
    `/tmp/pc_serial32_shim_route_lefs`.
    Pin counts were preserved exactly:
    - l0: 119 pins, rects `729 -> 333`
    - l1: 154 pins, rects `839 -> 368`
    - l2: 81 pins, rects `621 -> 295`
  - Parent run:
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_route_lefs_parent/runs/tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_route_lefs_parent_drt32`.
    GRT stayed clean with `0` overflow and improved total wirelength to
    `4,209,262 um`, but DRT still stalled at `Complete 600 pins`. Opening
    met4/met5 reduced global blockage pressure but increased DRT's upper-metal
    search space: met4/met5/via4 region-query sizes jumped to about
    `45908 / 44502 / 43962`.
  - All-metal coarse OBS variant:
    `OBS_LAYERS=li1,met1,met2,met3,met4,met5`, output under
    `/tmp/pc_serial32_shim_route_lefs_allmetal`.
    Pin counts were again preserved exactly, with rect counts:
    - l0: `729 -> 335`
    - l1: `839 -> 370`
    - l2: `621 -> 297`
  - Parent run:
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_route_lefs_allmetal_parent/runs/tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_route_lefs_allmetal_parent_drt32`.
    GRT stayed clean with `0` overflow and total wirelength `4,376,580 um`.
    DRT region-query sizes were lower than the open-top variant but still high
    on upper layers (`met4=23777`, `via4=20960`, `met5=21659`), and DRT again
    stalled at `Complete 600 pins`.
  Current route-facing LEF conclusion: coarse obstruction modeling improves
  global routing/resource pressure but does not break the DRT pin-access wall.
  The persistent `600 pins` stall now points less at congestion and more at
  pin-access enumeration on the large shim interfaces themselves. The next
  credible physical move is to stop exposing each large shim's many pins
  directly to parent DRT: split each role shim into smaller physical access
  tiles or harden direction-specific ingress/egress pad shims so the parent
  sees several smaller legal-pin macros instead of one giant pin-access problem.
- Split x/back lane macro probe:
  - Added `pc_serial32_x_lane_slice` and `pc_serial32_back_lane_slice`, plus
    flat hardening wrappers:
    `run_serial32_x_lane_slice_flat.sh` and
    `run_serial32_back_lane_slice_flat.sh`.
  - X-lane run:
    `/tmp/ol_pc_serial32_x_lane_slice_flat/runs/pc_serial32_x_lane_slice_flat_2200x420_drt32`.
    This is a `2200 x 420 um`, 35-flop hard macro with `0` final TritonRoute
    violations. It emitted LEF/GDS/LIB. It is not signoff-clean: Magic DRC
    metric 150, LVS metric 245, antenna 36 net / 36 pin.
  - Back-lane run:
    `/tmp/ol_pc_serial32_back_lane_slice_flat/runs/pc_serial32_back_lane_slice_flat_2400x420_drt32`.
    This is a `2400 x 420 um`, 38-flop hard macro with `0` final TritonRoute
    violations. It emitted LEF/GDS/LIB. It is not signoff-clean: Magic DRC
    metric 170, LVS metric 261, antenna 39 net / 39 pin.
  - Added split-lane parent:
    `tiny_network_layers_3_3_3_mortality_serial32_shimmed_split_lanes`, using
    four hard lane macros: `u_x_lane01`, `u_back_lane01`, `u_x_lane12`, and
    `u_back_lane12`.
  - Parent run:
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_shimmed_split_lanes_parent/runs/tiny_network_layers_3_3_3_mortality_serial32_shimmed_split_lanes_parent_drt32`.
    This accepted all seven macros and reached DRT, but it was worse than the
    two-lane hard parent: GRT overflow came back at 605 on `li1`, routed nets
    rose to 418, clock nets rose to 75, and DRT again stalled at
    `Complete 600 pins`.
  Current split-lane conclusion: splitting x/back lane macros does not solve
  the parent wall. It creates more macro obstruction and routing pressure while
  leaving the same shim pin-access stall. Do not keep pushing this branch unless
  the split lanes are absorbed inside a newly hardened shim wrapper.
- Parent-clean serial32 shim probe:
  - Added role wrappers
    `pc_layer_k3_n3_m3_mortality_serial32_shim_l{0,1,2}_parent_clean`.
    These keep the serial32/full-matrix contract but register the parent-facing
    serial lanes inside the layer wrapper, so the tiny parent instantiates only
    three layer-like macros instead of three large shims plus separate lane
    macros.
  - Individual wrapper hardening results:
    - l0:
      `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean_drt32`,
      DRT completed with 611 violations, wire length `126658 um`, vias `1312`.
    - l1:
      `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean_drt32`,
      DRT completed with 290 violations, wire length `138769 um`, vias `2097`.
    - l2:
      `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_drt32`,
      DRT completed with 0 violations, wire length `91607 um`, vias `1090`.
    All three flows then failed in Magic `gds_ptrs` with the same
    `Unknown cell ... parent_clean` MAGLEF pointer issue, after routed ODB,
    GDS, and LIB artifacts had been emitted.
  - Generated OpenROAD abstract LEFs from the routed ODBs:
    `/tmp/pc_layer_k3_n3_m3_mortality_serial32_shim_l{0,1,2}_parent_clean.openroad.lef`.
    Pin counts were preserved exactly: l0 `119`, l1 `154`, l2 `81`.
  - Added the three-macro parent
    `tiny_network_layers_3_3_3_mortality_serial32_parent_clean`, its
    blackboxes, placement, and run script
    `run_serial32_parent_clean_parent.sh`.
  - Parent with raw OpenROAD abstracts:
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_drt32`.
    It reached DRT, then stalled during pin access after `Complete 300 pins`.
    The DRT query sizes were dominated by upper-layer abstract geometry:
    about `met4=14390`, `via4=11920`, `met5=12868`.
  - Parent with stripped-OBS route-facing abstracts:
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean_route_lefs/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_route_lefs_drt32`.
    This preserved pin counts and reduced the LEF files to 19-32 KB, but still
    stalled at `Complete 300 pins`.
  - Parent with synthetic edge-pin abstracts:
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean_edge_lefs_grid/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_edge_lefs_grid_drt32`
    and
    `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean_edge_met3/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_edge_met3_drt32`.
    The first attempt exposed a manufacturing-grid bug in the generated pins;
    the generator now snaps all rectangles to the 5 nm grid. The grid-clean
    met4 and met3 variants still stalled at `Complete 300 pins`.
  Current parent-clean conclusion: putting lane registers inside the shim
  wrapper is the right topology direction and the individual wrappers route
  past the old local pin-access wall. The three-layer parent is still blocked
  by TritonRoute macro pin-access scaling, even with simplified abstracts. The
  next real move is not pruning matrix pins; it is making the parent-facing
  physical contract narrower in time, for example a true narrow ingress/egress
  lane-shell macro with fewer simultaneously visible parent pins while
  preserving the full logical back-matrix transfer over cycles.
  - Direct-fix byte-lane update:
    The existing `*_parent_clean` role wrappers were changed in place to expose
    byte lanes between parent macros instead of full 32-bit serial32 word buses.
    This is not a new wrapper family: the 32-bit/index serial32 streams are
    reconstructed inside the existing role boundary, and the full logical
    matrix transfer is preserved over four byte beats per word.
  - Smoke route:
    `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_byte/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_byte_drt32`.
    The modified `l2_parent_clean` reached DRT, passed pin access, and completed
    detailed routing. Final DRT count was 867 violations, with wire length
    `652641 um`, vias `18179`, synth cell count `1848`, and the same Magic
    `gds_ptrs` pointer failure afterward. This proves the direct boundary
    change breaks the pin-access freeze; the remaining problem is ordinary
    local congestion/placement area for the byte-lane state machines.
  - Congestion cleanup:
    `pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean` was simplified
    in place again. The byte-lane input no longer uses a 9-word dynamically
    indexed assembly array, and the output no longer uses a priority scan over
    pending words. The optimized compact rerun was
    `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_byte_opt/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_byte_opt_drt32`.
    It still completed DRT and hit the same Magic pointer failure afterward.
    Compared with the first byte-lane route, synth cell count dropped
    `1848 -> 823`, wire length dropped `652641 -> 511545 um`, and vias dropped
    `18179 -> 9261`. Final DRT count stayed in the same range
    (`867 -> 933`), so the logic bloat is largely fixed but route cleanup still
    needs a better physical recipe.
  - A naive roomier rerun with `DIE_AREA='0 0 16000 7000'` and
    `CORE_AREA='50 50 15950 6950'` was stopped after it stalled during pin
    access at `Complete 300 pins`. More canvas alone is not the fix; it expands
    the macro/search problem. The next physical cleanup should keep the compact
    optimized RTL and tune placement/pin bands/density around the existing
    child macro, rather than simply making the wrapper larger.
  - Pin-order cleanup:
    Added `variants/parent_clean_shim/pin_order_l2_byte.cfg` for the optimized
    byte-lane `l2_parent_clean` wrapper. This keeps back-byte inputs on west,
    x-state byte outputs on south, control pins on west/east, and power on
    north. The rerun was
    `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_byte_opt_pinorder/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_byte_opt_pinorder_drt32`.
    It reached and completed DRT with 0 final detailed-route violations.
    Compared with the compact optimized no-pinorder run:
    - GRT total overflow dropped `1812 -> 4`.
    - GRT wirelength dropped `552041 -> 359924 um`.
    - DRT wirelength dropped `511545 -> 326905 um`.
    - Final DRT violations dropped `933 -> 0`.
    - Synth cell count stayed `823`.
    Magic still failed afterward at the known `gds_ptrs` pointer step, so this
    is a route-clean result, not a full signoff-clean result.
  - Completed the same byte-lane/pin-order cleanup for `l0_parent_clean` and
    `l1_parent_clean`:
    - Added `variants/parent_clean_shim/pin_order_l0_byte.cfg` and
      `variants/parent_clean_shim/pin_order_l1_byte.cfg`.
    - Replaced dynamically indexed byte/pending arrays in `l0`/`l1` with
      fixed in-order byte assemblers and bounded output FIFOs. This preserves
      the full logical matrix transfer over byte beats; no matrix pins are
      pruned.
    - `l0` run:
      `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean_byte_opt_pinorder/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean_byte_opt_pinorder_drt32`.
      Final DRT violations `0`, synth cell count `1671`, DRT wire length
      `533300 um`, vias `16986`.
    - `l1` run:
      `/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean_byte_opt_pinorder/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean_byte_opt_pinorder_drt32`.
      Final DRT violations `0`, synth cell count `2436`, DRT wire length
      `848366 um`, vias `23908`.
    - Both `l0` and `l1` still fail afterward at the known Magic
      `gds_ptrs` pointer step, after route-clean ODB/DEF/netlist/GDS/LIB
      artifacts are written.
  - Parent reroutes with the three route-clean byte-lane layer views:
    - Raw OpenROAD abstracts:
      `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_pinorder/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_pinorder_drt32`.
      GRT completed with `0` total overflow, `171` routed nets, and
      `1,839,822 um` global wire length. DRT then stalled in pin access after
      `Complete 200 pins`. The raw child abstracts had `18877` blockages.
    - Lean route-facing abstracts made with
      `scripts/make_route_facing_lef.py`:
      `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_route_lefs/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_route_lefs_drt32`.
      The helper now inserts coarse OBS at `END <macro>` instead of accidentally
      matching `END UNITS`/pin endings. GRT again completed with `0` overflow,
      `171` routed nets, and `1,816,224 um` global wire length. DRT still
      stalled in pin access after `Complete 200 pins`.
    - Power-lean route-facing abstracts additionally use
      `--simplify-power-pins` to collapse `VPWR`/`VGND` to one met5 stripe each
      while leaving every signal pin intact:
      `/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_powerlean_lefs/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_powerlean_lefs_drt32`.
      GRT again completed with `0` overflow, `171` routed nets, and
      `1,816,224 um` global wire length. DRT still stalled in pin access after
      `Complete 200 pins`.
    - Direct DRT knob probes:
      - `DRT_MIN_LAYER=met2` reproduced the same DRT pin-access stall at
        `Complete 200 pins`.
      - Met4-promoted parent signal pins were generated with
        `scripts/make_route_facing_lef.py --promote-signal-pins met4`; this
        preserves every signal pin name/bit but replaces each parent-facing
        signal pin rectangle with a larger met4 edge rectangle. Parent GRT
        stayed clean with `0` overflow, but DRT stalled during pin access
        earlier, after `Complete 100 pins`.
      - `RT_MAX_LAYER=met4`/`DRT_MAX_LAYER=met4` with the power-lean abstracts
        kept GRT clean with `0` overflow and `1,822,165 um` global wire length,
        but DRT still initialized met5/via4 region queries and stalled after
        `Complete 200 pins`.
      - A custom OpenROAD DRT replay script,
        `scripts/droute_no_pin_access_from_run.tcl`, can start from an
        existing OpenLane run `config.tcl`/global-route ODB and pass detailed
        route options directly. `-no_pin_access` skips the old pin-access
        checkpoint but this OpenROAD build crashes later in `initRPin`, so it
        is not usable as a route-completion path.
      - The gentler custom DRT variants `-min_access_points 1` and met4
        `-via_in_pin_bottom_layer`/`-via_in_pin_top_layer` also stayed in the
        same pin-access stall.
    - Conclusion: the byte-lane physical contract fixes the huge parent GRT
      congestion and all three child role wrappers are individually
      route-clean. The remaining `{3,3,3}` blocker is inside this pinned
      OpenROAD/TritonRoute build's parent pin-access/RPin initialization around
      the three large hard macros, not missing RTL functionality, not global
      route congestion, and not a reason to prune the back matrix. The next
      credible route-completion path is either a different OpenROAD build /
      patched TritonRoute pin-access behavior, or a parent-only routing
      abstraction that removes these hard-macro RPin construction costs while
      preserving every logical byte-lane/back-matrix signal.
  - Parent DRT route closure:
    - Replayed the clean met4-capped global-route ODB with the locally
      available `efabless/openlane:latest` image, whose OpenROAD reports
      version `b16bda7e82721d10566ff7e2b68f1ff0be9f9e38`.
    - The newer OpenROAD build completed parent pin access immediately, then
      detailed-routed the same `{3,3,3}` parent to `0` final DRT violations.
      First detailed-route pass had `55` violations; the first optimization
      pass closed the last violation.
    - Successful replay artifacts:
      - ODB: `/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1.odb`
      - DEF: `/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1.def`
      - LEF: `/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1.lef`
      - DRT report: `/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1.drc`
        with `0` lines
      - Netlists:
        `/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1.nl.v` and
        `/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1.pnl.v`
      - KLayout GDS:
        `/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1.klayout.gds`
    - Route metrics from the successful DRT replay:
      - Total wire length: `1,811,647 um`
      - Total vias: `685`
      - Layer wire lengths: `li1=5904 um`, `met1=760398 um`,
        `met2=170477 um`, `met3=775919 um`, `met4=98947 um`, `met5=0 um`.
    - KLayout stream-out was generated inside `efabless/openlane:latest`
      because local KLayout `0.26.2` crashed and OpenLane's Python wrapper in
      the image was missing `click`. The repo-local
      `scripts/klayout_stream_out_direct.py` invokes KLayout's `pya` API
      directly and emits the parent GDS with the three child GDS files merged.
    - Reproducer:
      `scripts/replay_parent_drt_latest.sh`, assuming the child route-clean
      runs and met4-capped parent GRT run still exist under `/tmp`.
    - This is a route-complete `{3,3,3}` parent milestone, not final tapeout
      signoff. Remaining work is LVS/DRC/antenna and making the successful
      newer-router replay fully integrated into the normal OpenLane flow.

The `pc_layer_grid_k3` run expects the neuron macro final views to exist under:

```text
/tmp/ol_neuron_core_single_back/runs/n3m3_macro_roomy/results/final/
```

Override with:

```sh
export NEURON_RUN_DIR=/path/to/neuron/run
```

## Known state from the exploratory run

The best scratch run used:

- macro abstract: met4-only `VPWR`/`VGND` pins
- macro placement:
  - `u_core0 134.16 132.22 N`
  - `u_core1 3052.56 132.22 N`
  - `u_core2 5970.96 132.22 N`
- `FP_PDN_CHECK_NODES=1`
- `RUN_IRDROP_REPORT=true`

It reached IR and GDS generation. IR reported all `VPWR`/`VGND` PDN stripes connected, with rough default-source worst IR drop around `4e-4 V` to `5e-4 V`.

Remaining issues:

- `pc_layer_grid_k3` detailed route had 9 `met4` shorts.
- The wide-channel route probe improved this but did not yet close it:
  - `grid_k3_wide_met4only_route`: 5 remaining `met4` shorts after detailed route.
  - `grid_k3_wide_met4only_drt8`: 2 remaining `met4` shorts after detailed route.
  - `grid_k3_wide_met4only_drt16`: 1 remaining `met4` short after detailed route, `net4344` vs `net4377` near `u_core0`.
  - `grid_k3_wide_shift4p6_drt16`: 1 remaining `met4` short after detailed route, shifted to `net3687` vs `net3746`.
- The banded macro-edge abstract probe reached a clean detailed route:
  - `grid_k3_wide_edgebands_drt16`: 0 detailed-route violations.
  - Settings: `DRT_OPT_ITERS=16`, `GRT_REPAIR_ANTENNAS=false`, met4 edge bands at `x=0..16um`, `y=900..1250um` and `y=2300..2550um`.
- Signoff/IR probe on that same recipe:
  - `grid_k3_wide_edgebands_signoff_ir_drt16`: 0 final detailed-route violations.
  - Generated signoff GDS/LEF/LIB/SDF/SPICE artifacts under `/tmp/ol_pc_layer_grid_k3_wide_edgebands/runs/grid_k3_wide_edgebands_signoff_ir_drt16/results/signoff/`.
  - OpenROAD IR reported all `VPWR` and `VGND` PDN stripes connected.
  - Default-source IR numbers were very small: `VPWR` worst IR drop `4.51e-4 V`, `VGND` worst IR drop `4.63e-4 V`.
  - Abstract LVS passed with `Total errors = 0`.
  - Magic DRC was interrupted after it stopped making progress in `drc(full)`; `reports/signoff/drc.rpt` was still empty at interruption, so DRC is not yet a completed signoff result.
- First real-layer `pc_layer_k3_n3_m3` wide/banded run:
  - `pc_layer_k3_n3_m3_wide_edgebands_drt16`: completed detailed route, but with 1 remaining `met4` short.
  - It still generated GDS/LEF/LIB/SDF artifacts under `/tmp/ol_pc_layer_k3_n3_m3_wide_edgebands/runs/pc_layer_k3_n3_m3_wide_edgebands_drt16/results/signoff/`.
  - Main GDS: `pc_layer_k3_n3_m3.gds`; KLayout GDS: `pc_layer_k3_n3_m3.klayout.gds`.
  - This target implements the real layer control behavior: start-edge detection, latched per-core done, latched back-valid, KxN output, NxK transpose, and true `M x K` column wiring into each neuron macro.
  - IR/LVS/DRC were not completed on this first real-layer probe; the run was interrupted during Magic SPICE extraction after route/GDS/LEF artifacts were present.
- Targeted-block real-layer route probe:
  - `pc_layer_k3_n3_m3_wide_targetblock_drt16`: 0 final detailed-route violations.
  - The closed short was the previous `net4003`/`net4093` `met4` crossing at top-level bbox `(6052.99, 1273.15)-(6053.29, 1273.45)`.
  - This generated signoff GDS/LEF/LIB artifacts under `/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock/runs/pc_layer_k3_n3_m3_wide_targetblock_drt16/results/signoff/`.
- Full-interface pin-ordered real-layer route probe:
  - `pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16`: 0 final detailed-route violations.
  - The first detailed-route pass had 2139 violations, then optimization closed the last remaining `met4` short at iteration 13.
  - This is the current best parent-facing `pc_layer_k3_n3_m3` macro candidate because it preserves the full backward/update interface while giving the parent router a deliberate edge-pin layout.
  - Abstract LVS against the generated parent-facing LEF matched uniquely.
  - Generated parent-integration artifacts include `pc_layer_k3_n3_m3.gds`, `pc_layer_k3_n3_m3.lef`, and `pc_layer_k3_n3_m3.lib` under `/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion/runs/pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16/results/signoff/`.
- Full `{3,3,3}` layer-macro parent using the pin-ordered full-interface `pc_layer`:
  - `tiny_network_layers_3_3_3_wide_layer_macro_channelized_pinordered_drt16` accepted the generated full-interface layer macro artifacts.
  - PDN generation reported all `VPWR` stripes connected and proceeded through `VGND` checking.
  - Global placement, CTS, and main global route completed.
  - Detailed route reached pin access and progressed through `Complete 4000 pins`; the run was stopped after several minutes at that point with high CPU use and no additional DRT progress line.
  - Current parent-level blocker is therefore detailed-route pin-access scaling on the full three-layer macro parent, not missing backward/update wiring and not global route.
  - The fix adds one macro-local met4 obstruction through `MET4_CUSTOM_BLOCKAGES=2378.000:1132.000:2395.000:1155.000`, used together with the existing edge bands.
  - Clean-routed DEF and GDS were generated under `/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock/runs/pc_layer_k3_n3_m3_wide_targetblock_drt16/`.
  - Magic LEF generation was interrupted while the LEF file was still zero bytes, so this run is route/GDS-clean but not yet a complete parent-facing abstract/signoff run.
- Tiny `{2,3,2}` multi-layer network probe:
  - `tiny_network_2_3_2_grid_targetblock_drt16` completed synthesis, floorplan, manual macro placement, PDN, placement, CTS, and routing resizer, then stopped at global route with `GRT-0119` high congestion.
  - The congestion report was dominated by small capacity-zero overflow regions at macro-edge/pin locations, not broad whole-chip congestion.
  - `tiny_network_2_3_2_grid_allow_congestion_drt16` sets `GRT_ALLOW_CONGESTION=true` and passed global route, wrote route guides/ODB, completed fill insertion, and entered detailed route.
  - Detailed route stalled during pin access after reporting `Complete 1000 pins`; the run was stopped manually before a final DRC count or GDS result.
  - Useful checkpoint artifacts are under `/tmp/ol_tiny_network_2_3_2_grid_allow_congestion/runs/tiny_network_2_3_2_grid_allow_congestion_drt16/`, especially `tmp/routing/20-global.guide`, `tmp/routing/20-global.odb`, and `tmp/routing/23-fill.odb`.
  - `tiny_network_2_3_2_grid_collapsed_obs_drt16` used `COLLAPSE_OBS_FOR_PARENT=true`. The merged LEF did contain the collapsed macro OBS, but detailed route still stalled at the same `Complete 1000 pins` point.
  - `tiny_network_2_3_2_grid_final_gds_drt32` used the collapsed OBS plus `ROUTING_CORES=8` and `DRT_OPT_ITERS=32`. It again reached detailed route, then stalled at the same pin-access checkpoint before GDS.
  - `tiny_network_2_3_2_grid_final_gds_met2_drt32` used the collapsed OBS plus `RT_MIN_LAYER=met2`/`DRT_MIN_LAYER=met2`. It did not reach detailed route; global routing stayed in extra overflow-removal iterations after reporting zero `li1`/`met1` routing resources.
- Layer-macro `{3,3,3}` network probe:
  - `pc_layer_k3_n3_m3_wide_targetblock_drt16` now has populated reusable macro artifacts under `results/signoff/`: GDS, LEF, LIB, SDF, SPEF, and SPICE.
  - That layer macro has 0 final detailed-route violations and abstract LVS matches uniquely.
  - It is not clean signoff yet: Magic DRC reported `COUNT: 1021`, and OpenROAD antenna reported 1157 net violations / 1194 pin violations.
  - `tiny_network_layers_3_3_3_grid_layer_macro_drt16` accepted the three layer macros through floorplan, PDN, placement, CTS, and entered routing resizer, but stalled in global-route overflow-removal iterations.
  - `tiny_network_layers_3_3_3_wide_layer_macro_drt16` widened inter-layer channels; routing-resource reduction improved from roughly 85-88% to roughly 73-80%, but it still stalled in global-route overflow-removal iterations.
  - `tiny_network_layers_3_3_3_wide_layer_macro_pins_only_drt16` dropped detailed met4/met5 macro obstructions from the parent abstract, reducing blockages from 832 to 127, but still stalled in global-route overflow-removal because coarse full-interior upper-metal blockages dominated capacity.
  - `tiny_network_layers_3_3_3_wide_layer_macro_upper_over_drt16` blocks only lower layers inside layer macros and leaves met4/met5 available over the macro. It progressed farther inside routing optimization with active rerouting logs, but was still in routing resizer when stopped/left running during exploration.
  - `tiny_network_layers_3_3_3_wide_layer_macro_channelized_drt16` skips the global-routing resizer pre-passes and uses a channelized parent OBS: lower layers are blocked except for three horizontal routing corridors, while met4/met5 are left available over the layer macro. Main global route completed and detailed route passed the old 1000-pin stall, then stopped at `Complete 4000 pins`.
  - Do not use the old pruned parent-abstract idea that removed `back_matrix_nk_flat[*]`. That experiment is invalid for the inference-engine fabric because the backward/update matrix interface must remain physically present, even when a specific wrapper revision does not consume every output bit.
  - Do not prune back-matrix pins to make routing easier. That defeats the
    inference-engine fabric. Compression, serialization, or registered lane
    transfer is allowed only when it preserves the full logical matrix contract
    over time.
- Negative route-cleanliness probes:
  - Adding a broad met4 macro-body obstruction made global routing congestion too high.
  - Adding a full-height left-edge met4 obstruction, even narrowed to `16um`, also made global routing congestion too high.
  - Adding y-banded left-edge met4 obstructions passed global-route congestion, but global antenna repair failed before detailed route when antenna repair was enabled.
  - Capping global signal routing at `met3` required disabling global antenna repair to avoid an OpenROAD crash, but detailed routing became much worse and was stopped early.
- The neuron macro hardening still depends on an exploratory async-load flop techmap workaround.

Next physical-debug target:

- The 3-macro hand wrapper has a zero-violation detailed-route recipe, default-source IR, generated GDS, and abstract LVS. The real `pc_layer K=3,N=3,M=3` wrapper now has populated signoff artifacts and can be used as a reusable physical layer macro, though it still needs DRC/antenna cleanup. The raw `{2,3,2}` neuron-macro network reaches detailed route but stalls in pin access. The `{3,3,3}` layer-macro network now reaches main global route and detailed route with the channelized parent abstract, so global routing is no longer the first blocker. The remaining blocker is detailed-route macro pin access around the large full-interface layer macro pin set. Next, improve access geometry and parent-route scalability while preserving every `back_matrix_kn_flat[*]` and `back_matrix_nk_flat[*]` pin; valid options include track-aligned boundary pins, disabling pre-route fill during DRT experiments, widening parent channels, or interface shims that preserve the full logical/physical matrix contract.

## Important artifact policy

Do not commit generated `runs/`, GDS, LEF, LIB, SPEF, DEF, or OpenLane output directories from these experiments. Keep generated artifacts in `/tmp` or another external run area.

## BF16 CartPole layer macro bring-up

- Added a generated BF16 standalone layer-macro flow under
  `pc_layer_bf16/scripts/`.
- The first CartPole layer shape, `pc_layer_bf16_k2_n8_m1`, now generates a
  tapeout-style fixed-theta BF16 PC layer wrapper. The macro boundary preserves
  `x_obs_flat`, `x_up_flat`, `back_from_down_flat`, `x_state_flat`,
  `back_matrix_kn_flat`, and `back_matrix_nk_flat`; it does not expose the huge
  runtime theta preset bus by default.
- A runtime-theta experiment reached DRT but was physically the wrong target:
  the dynamic theta boundary inflated the layer to roughly `497k` detailed-route
  components for only two neurons.
- Fixed-theta run:
  `/tmp/ol_pc_layer_bf16_k2_n8_m1_fixed/runs/pc_layer_bf16_k2_n8_m1_fixed_drt16`.
  It completed OpenLane and generated final `GDS`, `LEF`, `LIB`, `DEF`, `SDF`,
  `SPEF`, and gate-level Verilog views.
- Useful metrics from that run:
  - synthesis cells: `27181`
  - synthesis area: `222046.710400 um^2`
  - TritonRoute violations: `0`
  - final GDS: `results/final/gds/pc_layer_bf16_k2_n8_m1.gds`
  - final LEF: `results/final/lef/pc_layer_bf16_k2_n8_m1.lef`
- This is not signoff clean yet:
  - Magic DRC reports `85866`
  - OpenROAD antenna reports `673` net violations / `1005` pin violations
  - LEF LVS does not match yet
  - post-route STA has setup/hold and electrical violations
- Current conclusion: the BF16 layer-macro direction is real enough to continue,
  because the smallest CartPole BF16 layer route-closed. The next useful work is
  BF16 layer-macro signoff cleanup and then the harder CartPole shapes
  `k8_n4_m2` and `k4_n8_m8`; do not return to flat monolithic BF16 CartPole
  routing as the primary tapeout path.
