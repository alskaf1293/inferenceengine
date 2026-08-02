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

## Human-Facing Commands

```sh
02_scripts/run_cartpole_behavior_tapeout_flow.py prepare ...
02_scripts/run_cartpole_behavior_tapeout_flow.py lower ...
02_scripts/run_cartpole_behavior_tapeout_flow.py postprocess-sv2v ...
```

## Modules

- `behavior_cartpole.py`: prepares the behavior-faithful float32 CartPole
  OpenLane work directory.
- `lower_behavior_cartpole.py`: lowers that work directory with `sv2v`.
- `sv2v_yosys.py`: patches assignment-pattern syntax that Yosys cannot read.
- `signoff.py`: summarizes OpenLane route, antenna, LVS, DRC, and view status.

## Removed BF16 Backend

The abandoned parallel BF16 RTL/backend was removed from `03_rtl`, the
top-level behavior tapeout runner, and the run artifacts. The current product
direction is the Q4.10 fixed-point PC path documented under
`physical/experimental/openlane/pc_neuron_q4_10/`.
