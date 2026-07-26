# CartPole Tapeout Demo Roadmap

## Product Wedge

CartPole is the first product-demo target: a tiny silicon controller that takes
four CartPole state values and returns two action logits. The demo loop can run
chip-in-the-loop first, with the CartPole plant in software and the controller
in silicon or gate-level simulation.

## Demo Target

- External interface: `observation[4] -> action_logits[2]`.
- PC/OpenLane shape, bottom-to-top: `2,16,4`.
- First pass transport: host-driven batch or streaming interface.
- Pass/fail behavior metric: action agreement and reward over fixed CartPole
  seeds, then domain-randomized CartPole variants.
- Physical shell: `--shape 2,16,4 --io-profile query-scalar`, mapping the four
  top-layer observation values to two bottom-layer action-logit values while
  avoiding bracketed top-level bus pin names in LVS.

## Current Evidence

- CartPole PC value kernel matches the PCNet oracle in
  `runs/pc_kernel_bridge/summary.csv`.
- CartPole value RTL kernel max absolute error is tracked in
  `runs/pc_kernel_bridge/rtl_summary.csv`.
- CartPole value TD and policy AIF batch RTL traces pass in
  `runs/rtl_runner_batch_trace_summary.csv`.
- The generalized OpenLane shape flow can produce final GDS for generated
  shapes and has explicit artifact/routing/signoff gates.
- A full-state `2,16,4` shell is IO-bound because it exports every padded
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

Regenerate the scoreboard:

```sh
02_scripts/cartpole_demo_readiness.py
```

## Roadmap

1. Freeze the CartPole demo contract.
   Lock the observation/action format, shape `2,16,4`, numeric format, tick
   budget, trained weights, reset behavior, and host protocol.

2. Promote golden vectors.
   Turn the existing CartPole value/policy traces into a fixed demo vector set:
   state input, action logits, chosen action, and tolerance.

3. Generate behavior-faithful RTL.
   Replace the current physical-shape placeholder backend with flattened
   Verilog that implements the actual CartPole PC update equations and weight
   initialization.

4. Run equivalence.
   Check Python model vs simulator-facing RTL vs flattened generated RTL on the
   same vectors. Gate on action agreement and bounded numeric error.

5. Harden the CartPole block.
   Generate `--shape 2,16,4`, run OpenLane, keep artifact/routing/signoff
   summaries, keep the DEF-vs-Verilog signal audit clean, fix or policy-gate
   the Magic/netgen std-cell extraction mismatch, and close the remaining
   antenna policy.

6. Build the demo harness.
   A host loop sends CartPole state to the block, reads action logits, steps the
   environment, and records reward plus latency.

7. Package the story.
   Show a low-latency sensorimotor controller first; then show generalization
   under pole length, mass, friction, timestep, and sensor-noise perturbations.

## Current Gap

The physical automation path is real. The core remaining product gap is making
the arbitrary-shape physical backend behavior-faithful to the CartPole PC
controller and then closing the final antenna/signoff loop for that generated
CartPole block.
