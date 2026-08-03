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

## Modules

- `artifact_replay.py`: replays CartPole online-PC artifacts under reduced
  precision probes.
- `fixed_point_sweep.py`: sweeps fixed-point formats against the CartPole
  online-PC artifact.
- `fixed_point_dynamics_audit.py`: audits fixed-point drift and clipping over
  generated artifacts.
- `generate_pc_tile_q4_10.py` / `generate_pc_layer_clustered_q4_10.py`:
  generate Q4.10 RTL wrappers for the active fixed-point path.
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
