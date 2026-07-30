# CartPole Tapeout Demo Roadmap

## Product Wedge

CartPole is the first product-demo target: a tiny silicon controller that takes
four CartPole state values and returns two action logits. The demo loop can run
chip-in-the-loop first, with the CartPole plant in software and the controller
in silicon or gate-level simulation.

## Demo Target

- External interface: `observation[4] -> action_logits[2]`.
- PC/OpenLane shape, bottom-to-top: `2,8,4`.
- Required silicon behavior: online PC learning, including mutable weights,
  local prediction errors, and local hardware weight updates.  A fixed-weight
  inference-only controller is not a valid tapeout target for this project.
- First pass transport: host-driven batch or streaming interface.
- Pass/fail behavior metric: action agreement and reward over fixed CartPole
  seeds, then domain-randomized CartPole variants.
- Physical shell: `--shape 2,8,4 --io-profile query-scalar`, mapping the four
  top-layer observation values to two bottom-layer action-logit values while
  avoiding bracketed top-level bus pin names in LVS.

## Do Not Regress To Fixed Inference

The CartPole wedge exists to prove a learning-capable predictive-coding
substrate in a small environment.  The demo may start with host-driven
observations and actions, but the silicon-side controller must retain the
ability to learn online through PC ticks.

Do not replace the project target with a fixed-point, fixed-weight, inference-
only policy block.  Such a block can be mentioned only as a discarded routing
probe: it may show that a tiny inference datapath can route, but it does not
advance the learning-hardware claim and must not be promoted as the product
path.  This constraint is intentionally permanent.

## Current Evidence

- CartPole PC value kernel matches the PCNet oracle in
  `runs/pc_kernel_bridge/summary.csv`.
- CartPole value RTL kernel max absolute error is tracked in
  `runs/pc_kernel_bridge/rtl_summary.csv`.
- CartPole value TD and policy AIF batch RTL traces pass in
  `runs/rtl_runner_batch_trace_summary.csv`.
- The product-style chip-facing value wrapper
  `03_rtl/cartpole_pc_chip_top.sv` now drives the real
  `pc_network_nlayer` datapath through top-level chip pins:
  `observation[4]`, optional bottom clamp, start/tick controls, and
  `action_logits[2]` output.
- `02_scripts/rtl_sweep.py --suite cartpole-chip-value-trace` temporarily installs the
  CartPole value theta from `runs/cartpole_online_ops/cartpole_online_ops.npz`,
  runs the chip wrapper in Verilator, compares against the Python artifact,
  restores the original theta package, and writes
  `runs/cartpole_online_ops/value_ops_chip_compare.json`.
- The current chip-wrapper value trace passes:
  `runs/cartpole_online_ops/value_ops_chip_compare.json` reports `0`
  mismatches and `0.0` max absolute error versus the checked-in RTL golden CSV;
  the artifact checker reports `1.25880489e-07` max absolute error versus the
  Python CartPole op artifact at `5e-4` tolerance.
- `02_scripts/prepare_cartpole_chip_openlane.py` now emits a behavior-RTL
  OpenLane work directory with scalar top-level pins and a local CartPole value
  theta package. The generated target is
  `/tmp/ol_cartpole_pc_chip_value`, top module
  `cartpole_pc_chip_scalar_top`.
- The behavior-RTL physical frontend check now passes through a reproducible
  lowering step: `02_scripts/lower_cartpole_chip_openlane.py` runs `sv2v`,
  applies the local Yosys assignment-pattern postprocess, emits
  `/tmp/ol_cartpole_pc_chip_value_lowered`, and OpenLane container Yosys
  elaborates `cartpole_pc_chip_scalar_top` through the real `pc_network_nlayer`
  and HardFloat hierarchy.
- The full OpenLane behavior run on the lowered behavior block is recorded in
  `runs/cartpole_chip_openlane_run.json`. With generated no-share synthesis,
  the patched OpenLane antenna routing script, and Docker capped at `24g`/`4`
  CPUs, the flow now passes synthesis, placement, CTS, diode insertion, and
  global routing. Global route completed with `667129` routed nets,
  `49192528 um` wirelength, `43.14%` usage, and `0` overflow. The old antenna
  Tcl crash is fixed.
- The current behavior-run blocker is detailed routing, not frontend or ABC:
  the first DRT pass ended with `977506` violations and the first optimization
  pass still ended with `747957` violations, dominated by shorts and metal
  spacing. This proves the monolithic float32 behavior datapath is physically
  route-hostile in the `4000 x 4000 um`, density `0.35` configuration.
- The route-relief behavior run proved that this is architectural, not just a
  floorplan-size issue. With an `8000 x 8000 um` die, `0.18` placement density,
  and global-placement utilization down to `8.14%`, the flow still reached
  `159398` detailed-route violations by the 30% checkpoint of the 0th pass. The
  run was stopped deliberately under the Docker `24g` / `4` CPU cap to avoid
  wasting compute.
- The generalized OpenLane shape flow can produce final GDS for generated
  shapes and has explicit artifact/routing/signoff gates.
- A full-state `2,8,4` shell is IO-bound because it exports every padded
  internal state bit. The product-demo path should use the compact `query`
  shell instead.
- Compact-shell bus-pin physical smoke result:
  `/tmp/ol_cartpole_pc_demo_query/runs/cartpole_pc_demo_query` completed
  OpenLane and emitted final GDS/DEF in `0h5m34s0ms`; router DRC is clean with
  `0` detailed-router DRC items and setup WNS is `0.0`.
- That compact-shell smoke run is not signoff-clean yet: netgen LVS reports
  `7812` total errors, Magic full-GDS DRC reports std-cell/well/tap-class
  noise, and antenna reports `2` violating pins on `2` nets.
- Scalarizing the compact shell does not fix the LVS class by itself:
  `/tmp/ol_cartpole_pc_demo_query_scalar/runs/cartpole_pc_demo_query_scalar`
  also completed OpenLane and emitted final GDS/DEF in `0h5m31s0ms` with
  `0` detailed-router DRC items and setup WNS `0.0`, but netgen LVS reports
  `7836` total errors and antenna reports `5` pins on `5` nets. The next LVS
  fix should therefore target the abstract extraction/netlist comparison path,
  not only bus-pin spelling.
- DEF-vs-post-route-Verilog signal connectivity for the scalar compact shell
  is clean after normalizing DEF/Verilog escaped net names and ignoring PG
  pins:
  `runs/cartpole_query_scalar_def_vs_verilog_signal.json` reports `0`
  mismatches. This is the accepted routed-connectivity confidence check while
  the full Magic/netgen std-cell extraction path remains noisy.
- A compact fixed-weight q10 policy block was explored as a routing probe and
  rejected as a project target because it does not learn.  It should not be
  restored as the product path.  The next physical target must preserve
  mutable synapses and PC learning/update ticks.

Regenerate the scoreboard:

```sh
02_scripts/cartpole_demo_readiness.py
```

## Roadmap

1. Freeze the CartPole demo contract.
   Lock the observation/action format, shape `2,8,4`, numeric format, tick
   budget, trained weights, reset behavior, and host protocol.

2. Promote golden vectors.
   Extend the fixed demo vector set from the current HIDDEN=8 value proof to
   value/policy traces: state input, action logits, chosen action, and
   tolerance.

3. Generate physical-ready behavior RTL.
   Convert or elaborate `cartpole_pc_chip_top.sv` plus the CartPole theta into
   synthesis/OpenLane-compatible Verilog for the exact `2,8,4` product target.
   The generated lowering path now proves packaging, pin scalarizing, and
   OpenLane/Yosys frontend compatibility.

4. Run equivalence.
   Check Python model vs simulator-facing RTL vs flattened generated RTL on the
   same vectors. Gate on action agreement and bounded numeric error.

5. Harden the CartPole block.
   Harden a learning-capable PC block, not a fixed inference shortcut.  Do not
   make the product path tractable by sharing/serializing arithmetic or swapping
   the expanded behavior for compact neuron/MAC-block inference tiles.  Next
   hardening work should reduce the route-hostile float32/HardFloat geometry
   without deleting learning semantics or changing that architectural decision.

6. Build the demo harness.
   A host loop sends CartPole state to the block, reads action logits, steps the
   environment, and records reward plus latency.

7. Package the story.
   Show a low-latency sensorimotor controller first; then show generalization
   under pole length, mass, friction, timestep, and sensor-noise perturbations.

## Current Gap

The physical automation path is real, and the behavior-faithful monolithic
float32 CartPole value wrapper proved why the current fully parallel geometry
is difficult to route.  The remaining gap is not “can we build any small
controller”; the gap is a physically tractable controller that still learns.
The next product block must preserve online PC learning while attacking routing
without using shared/serialized arithmetic or compact neuron/MAC replacement
tiles, and without removing mutable synapses.
