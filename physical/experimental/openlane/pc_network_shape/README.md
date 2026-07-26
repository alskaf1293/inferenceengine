# PC Network Shape RTL-to-GDS Flow

This flow turns a predictive-coding network shape into an OpenLane design
directory. It is intentionally separate from the signed-off fixed
`tiny_aif_5net_3_3_3` hard-macro flow.

Two entry points are supported:

- Shape mode: generate an OpenLane-ready physical backend for any layer shape.
- Generic RTL mode: package explicit RTL files and a top module into an
  OpenLane work directory.

Shape mode example:

```sh
physical/experimental/openlane/pc_network_shape/scripts/generate_shape_design.py \
  --shape 3,3,3 \
  --work-dir /tmp/ol_pc_shape_3_3_3
```

The default shape backend is `flat-synth`, which emits Verilog-compatible RTL
with scalar ports and explicit shaped state so the available OpenLane/Yosys
frontend can elaborate it directly. The older `pc-network-sv` backend is still
available for experiments with `pc_network_nlayer`, but it requires a
SystemVerilog lowering/frontend path that is not present in the local OpenLane
container.

Shape mode has two top-level IO profiles:

- `full-state`: exposes all padded layer state and observation bits. This is
  useful for physical-flow debugging, but larger shapes can become IO-bound.
- `query`: exposes a compact controller-style interface:
  `obs_top_flat` in, `action_bottom_flat` out, plus clock/control/scalar
  tuning ports. For CartPole, `--shape 2,16,4 --io-profile query` gives a
  four-value observation input and two-value action-logit output instead of
  exporting every internal state bit.
- `query-scalar`: the same compact logical interface as `query`, but with
  scalar bit ports such as `obs_top_flat_0` instead of bracketed bus pins. Use
  this when LVS/extraction tooling is sensitive to top-level bus pin names.

CartPole compact-shell example:

```sh
physical/experimental/openlane/pc_network_shape/scripts/generate_shape_design.py \
  --shape 2,16,4 \
  --top-module cartpole_pc_demo \
  --io-profile query-scalar \
  --work-dir /tmp/ol_cartpole_pc_demo_query_scalar
```

Run OpenLane:

```sh
WORK_DIR=/tmp/ol_pc_shape_3_3_3 \
physical/experimental/openlane/pc_network_shape/scripts/run_shape.sh
```

Run targeted antenna repair on a completed run:

```sh
RUN_DIR=/tmp/ol_pc_shape_3_3_3/runs/shape_run \
physical/experimental/openlane/pc_network_shape/scripts/repair_targeted_antenna_from_run.sh
```

Summarize the result:

```sh
physical/experimental/openlane/pc_network_shape/scripts/summarize_run.py \
  /tmp/ol_pc_shape_3_3_3/runs/shape_run
```

The summary script has explicit quality gates:

- `--strict artifact`: the OpenLane flow completed and emitted final GDS.
- `--strict routing`: artifact gate plus clean detailed-router DRC.
- `--strict signoff`: routing gate plus clean LVS, Magic DRC, and antenna.

Generic RTL mode example:

```sh
physical/experimental/openlane/pc_network_shape/scripts/generate_shape_design.py \
  --top-module my_top \
  --rtl-file path/to/my_top.v \
  --work-dir /tmp/ol_my_top
```

The generated work directory contains:

- `src/`: generated wrapper or copied RTL.
- `config.json`: OpenLane config.
- `pin_order.cfg`: generated pin groups.
- `manifest.json`: reproducible description of inputs and generated settings.

The first supported physical target is flat standard-cell implementation. The
existing `{3,3,3}` hard-macro signoff bundle remains the reference for a
manually hardened macro-array flow.

## Frontend Status

Generic RTL mode is the direct RTL-to-GDS path for explicit
Verilog-compatible RTL.

Shape mode now defaults to a Verilog-compatible generated backend. The
`pc-network-sv` backend still packages the simulator-facing
`pc_network_nlayer`, but that source uses SystemVerilog parameter arrays that
the available OpenLane/Yosys frontend does not parse directly. That path needs
an `sv2v` preprocessing step or a stronger SystemVerilog frontend.

The compact query IO profiles are currently supported only by the `flat-synth`
backend. They are the right shells for product-demo physical runs, while
`full-state` remains the debug shell.

This is a frontend/elaboration boundary, not a physical-flow boundary.
`run_shape.sh` is the OpenLane driver for GDS generation once the work
directory has been generated.

## Current Signoff Behavior

The generated shape flow is automated through final GDS and currently passes
the artifact and routing gates for `{3,3,3}`:

- OpenLane flow completes and emits final GDS.
- LVS report text is clean.
- Detailed-router DRC is clean.
- Setup timing is clean at the generated clock.

The strict signoff gate is still held by one remaining OpenROAD antenna
violation on the tested `{3,3,3}` runs. The included targeted repair hook can
read the generated `antenna_violators_pins.txt` file and insert real antenna
diodes near the violating sinks, but post-route insertion alone does not change
ARC unless the new diode connections are included in a routed physical view.

Full-GDS Magic DRC in this OpenLane/PDK setup reports large std-cell/well/tap
noise even when detailed-router DRC is empty. The summary script reports both
router DRC and full-GDS Magic DRC separately so automation can gate on the
intended physical quality level.
