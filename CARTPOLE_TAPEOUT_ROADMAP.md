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

- The active product direction is the generated Q4.10 tile path:
  `03_rtl/core/pc_tile_q4_10.sv` plus generated CartPole value/policy wrappers under
  `03_rtl/generated_cartpole/`.
- `02_scripts/tapeout/pc_tile_q4_10_trace.py` checks generated tile dynamics
  against the Python fixed-point trace. The current value-l0 trace is recorded
  in `runs/cartpole_tile_q4_10_trace/value_l0_trace.json`.
- The compact CartPole op artifact remains checked in at
  `runs/cartpole_online_ops/cartpole_online_ops.npz` with CSV/trace companions
  for regenerating Q4.10 wrappers.
- Fixed-point q-format validation evidence is retained under
  `runs/qformat_validation/`.
- Q4.10 synthesis area attribution summaries are retained under
  `runs/synth/q4_10_area_attribution/`.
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
- A compact fixed-weight q10 policy block was explored as a routing probe and
  rejected as a project target because it does not learn.  It should not be
  restored as the product path.  The next physical target must preserve
  mutable synapses and PC learning/update ticks.

Regenerate the scoreboard:

```sh
02_scripts/rtl_sweep.py --suite cartpole-demo-readiness
```

## Roadmap

1. Freeze the CartPole demo contract.
   Lock the observation/action format, shape `2,8,4`, numeric format, tick
   budget, trained weights, reset behavior, and host protocol.

2. Promote golden vectors.
   Extend the fixed demo vector set from the current HIDDEN=8 value proof to
   value/policy traces: state input, action logits, chosen action, and
   tolerance.

3. Generate physical-ready fixed-point RTL.
   Emit synthesis/OpenLane-compatible Q4.10 value/policy tile wrappers for the
   exact `2,8,4` product target. The generated path should preserve mutable
   tile state, local prediction errors, and explicit learning ticks.

4. Run equivalence.
   Check Python model vs simulator-facing RTL vs flattened generated RTL on the
   same vectors. Gate on action agreement and bounded numeric error.

5. Harden the CartPole block.
   Harden a learning-capable fixed-point PC block, not a fixed inference
   shortcut. The active route is Q4.10-style local PC hardware with mutable
   state/weights and explicit learning ticks.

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
