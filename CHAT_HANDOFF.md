# Inference Engine Handoff

## Current Direction

The project has moved from a replay/history-centered Millidge CartPole
experiment toward a reusable streaming online predictive-coding inference
engine.

The tapeout target is not a hardcoded CartPole or Gym learner. It is an online
PC network substrate that can run query, inference, and learning through:

- top/input clamps
- optional bottom/output target clamps
- local prediction errors
- local weight updates
- tick dynamics
- hardware-shaped operation streams

Do not center the hardware design around:

- replay buffers
- episode-end learning
- `History` batches
- TD replay batches
- batch optimizers as the core abstraction

Those remain useful for understanding the Millidge/DeepActiveInference lineage,
but they are not the inference-engine hardware substrate.

## Core Software Reference

The current software reference is:

```text
01_python_rtl/online_pc_engine.py
```

It defines:

- `OnlinePCOp`: one hardware-shaped operation packet
- `OnlinePCEngine`: a streaming wrapper around `PCNetNLayer`

The operation fields are the intended RTL contract:

```text
name
ticks
alpha
gamma
top vector
bottom vector
clamp_top
clamp_bottom
reset_state
```

The engine deliberately wraps the existing verifier:

```text
OnlinePCEngine
  -> PCNetNLayer
  -> Layer.tick
  -> tick_parallel boundary semantics
```

Do not invent a disconnected simulator. Keep `01_python_rtl/pc_network.py` as
the golden behavioral reference for the RTL substrate.

Generate deterministic online traces with:

```sh
python3 01_python_rtl/online_pc_engine.py --suite all --out-dir runs/online_engine
```

## Existing RTL Substrate

The main RTL substrate is already present:

```text
03_rtl/nc_neuralcomputer.sv
  pc_network_nlayer
  pc_layer
  neuron_core_single_back
```

Relevant support files:

```text
03_rtl/activation_relu32.sv
03_rtl/hf_mac32.sv
03_rtl/fp_add32_hf.sv
03_rtl/includes/theta_init_pkg.sv
03_rtl/synth_pcnet_256_top.sv
03_rtl/tb/online/tb_online_engine_trace.sv
03_rtl/tb/online/tb_cartpole_online_value_ops.sv
02_scripts/rtl_sweep.py
02_scripts/check_rtl_trace.py
```

The RTL already has an N-layer PC network, trace tests, and a first clean
online engine wrapper/controller around `pc_network_nlayer`:

```text
03_rtl/online_pc_engine_top.sv
```

## Immediate RTL Next Steps

These are the next milestones for getting actual inference-engine RTL:

1. Extend `online_pc_engine_top.sv` beyond the first smoke test.

   The wrapper now exists and wraps `pc_network_nlayer` rather than replacing
   it. The next step is to make the wrapper trace/checker path as strong as the
   lower-level `tb_online_engine_trace.sv` path.

2. Give `online_pc_engine_top.sv` one-operation controls matching
   `OnlinePCOp`:

   ```text
   alpha_ieee
   gamma_ieee
   top vector load
   bottom vector load
   clamp_top
   clamp_bottom
   reset_state
   tick_count
   start
   busy/done
   bottom readback
   ```

3. Internally run `tick_count` PC ticks.

   The wrapper should pulse `start_tick` into `pc_network_nlayer`, count
   completions, and raise `done` after the requested number of ticks.

4. Return the bottom-layer output.

   The first readback target is the bottom state, matching
   `OnlinePCEngine.read_bottom()`.

5. Pass Python `OnlinePCEngine` traces through a wrapper-level checker.

   Use the deterministic suites:

   ```text
   query-only
   clamped-learn
   alternating query/learn
   ```

6. Pass `CartPoleOnlineTrace` value and policy op replay.

   The wrapper should be able to execute the same operation stream exported by:

   ```sh
   python3 01_python_rtl/run_cartpole_millidge.py online \
     --export-op-artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
     --export-op-csv runs/cartpole_online_ops/cartpole_online_ops.csv
   ```

7. Keep the RTL generic.

   The wrapper should know about vectors, clamps, rates, ticks, and readback.
   It should not know about CartPole, values, policies, rewards, replay, or Gym.

Once those pass, it is fair to say the project has inference-engine RTL rather
than just a PC network RTL substrate.

## Desired Verification Bridge

The active bridge should be:

```text
OnlinePCOp stream
  -> OnlinePCEngine / PCNetNLayer
  -> golden software traces
  -> online_pc_engine_top.sv
  -> pc_network_nlayer RTL
  -> RTL trace comparison
```

Important checks:

- `PCNetNLayer` direct query equals `OnlinePCEngine` query
- `OnlinePCEngine` query equals RTL query
- `OnlinePCEngine` clamped infer/learn equals RTL clamped infer/learn
- value-kernel CartPole ops replay correctly
- policy-kernel CartPole ops replay correctly

The first existing RTL online trace is:

```text
03_rtl/tb/online/tb_online_engine_trace.sv
```

Run it with:

```sh
python3 02_scripts/legacy/rtl_sweep_legacy.py --suite online-engine
```

Check it with:

```sh
python3 02_scripts/legacy/check_rtl_trace_legacy.py --kind online-engine --csv runs/online_engine/online_engine_trace.csv
```

## CartPole Online Path

The current software version of the desired hardware-facing loop is:

```sh
python3 01_python_rtl/run_cartpole_millidge.py online
```

The loop is:

```text
observe state
query policy PC ticks
emit action
step environment
compute immediate value and policy targets
learn value PC ticks
learn policy PC ticks
repeat
```

This loop is Millidge-derived, but it is not a literal reproduction of the
paper/Julia experiment machinery. It deliberately avoids replay memory,
history batches, target networks, and episode-end learning so that the outer
loop matches the intended streaming hardware control pattern.

`CartPoleOnlineTrace` records this loop as hardware-shaped ops:

```text
cartpole_policy_query
cartpole_value_query_current
cartpole_value_query_next
cartpole_policy_query_next
cartpole_value_infer
cartpole_value_learn
cartpole_value_query_after_value_learn
cartpole_policy_query_before_learn
cartpole_policy_infer
cartpole_policy_learn
```

The trace artifact freezes the initial value/policy weights and records the
operation stream so RTL can replay the same workload from the same starting
point.

Useful commands:

```sh
python3 01_python_rtl/run_cartpole_millidge.py online-check
python3 01_python_rtl/run_cartpole_millidge.py online
python3 01_python_rtl/run_cartpole_millidge.py online --export-op-artifact runs/cartpole_online_ops/cartpole_online_ops.npz --export-op-csv runs/cartpole_online_ops/cartpole_online_ops.csv
python3 02_scripts/check_rtl_trace.py --kind cartpole-online-ops --artifact runs/cartpole_online_ops/cartpole_online_ops.npz
python3 02_scripts/legacy/rtl_sweep_legacy.py --suite cartpole-online-value --generate
```

## Algorithm 1 RTL Story

The target RTL story should follow Millidge Algorithm 1 directly, with every
learned network represented as a mortal online PC subnetwork:

```text
Q_theta(s | o)       observation encoder / state inference PC network
p_theta(o | s)       observation decoder / likelihood PC network
p_phi(s' | s, a)     transition PC network
Q_xi(a | s)          policy PC network
G_psi(s, a)          bootstrapped EFE PC network
```

The engine should not be described as a host-programmed accelerator that loads
weights and runs a model. The Algorithm 1 version is an embodied online PC
machine:

```text
observation/reward boundary conditions
  -> clamp/query relevant PC subnetworks
  -> act
  -> clamp/query next observation/state
  -> compute local scalar targets/terms outside or at the boundary controller
  -> learn each PC subnetwork through clamped online PC ticks
  -> keep local theta/bias synapses alive across environment steps
```

Current implementation status:

```text
Q_theta(s | o):       PC encoder first version present for CartPole
p_theta(o | s):       PC decoder first version present for CartPole
p_phi(s' | s, a):     PCTransitionModel first version present
Q_xi(a | s):          PCPolicyModel present
G_psi(s, a):          PCValueModel used as EFE/value proxy
Algorithm 1 target:   first named scalar target builder present
RTL scalar terms:     transition/decoder/bootstrap/EFE target block present
Algorithm 1 losses:   VFE/policy gradient still approximate
RTL replay:           tiny aif_engine_top encoder/decoder/value/policy/transition PC op replay passes
```

So the current RTL story now has all five Algorithm 1 network roles represented
as online PC subnetworks. It is still not the complete paper algorithm because
the EFE/VFE term construction remains approximate.

Remaining path to Algorithm-1-shaped inference-engine RTL:

```text
PCTransitionModel:                         first version present
transition op tracing:                     first version present
full-aif op artifact:                      first version present
wrapper-level checker:                     first tiny value/policy/transition replay present
CartPole value+policy+transition replay:   first tiny replay present
state-only reset semantics:                first version present
mortal local-weight story:                 current framing; keep it
Q_theta encoder PC kernel:                 first version present
p_theta decoder PC kernel:                 first version present
exact bootstrapped EFE target:             first named term-builder present
RTL scalar term datapath:                  first version present
full VFE term construction:                medium/large
mixed Algorithm 1 op stream replay:        first one-build five-engine replay present
aif_engine_top.sv:                         first synthesizable dispatcher present
```

Next implementation order:

```text
1. Add an explicit Algorithm-1 target builder in run_cartpole_millidge.py.
   First version present. It computes named scalar terms instead of hiding
   everything inside value_target:
     reward_term
     transition_error / epistemic proxy
     decoder reconstruction error / ambiguity proxy
     bootstrapped future G
     efe_target

2. Replace the current full-aif value/EFE proxy update with that target builder.
   First version present behind:
     --aif-target-mode legacy
     --aif-target-mode algorithm1

3. Add op artifact fields for the scalar Algorithm-1 terms.
   First version present as meta_json["aif_terms"]. The checker now has:
     --kind cartpole-aif-terms

4. Add a synthesizable aif_engine_top.sv controller.
   First version present. It consumes the same boundary vectors/op controls as
   the mixed testbench, but the five PC subnetworks now live behind a
   synthesizable RTL dispatch boundary.

5. Move scalar glue math into RTL one term at a time:
     transition error                 first version present
     decoder reconstruction error      first version present
     bootstrapped future G             first version present
     EFE target assembly               first version present
     action selection / policy readout
     policy target / preference transform

6. Prove mortality:
     state-reset clears activity/scratch
     theta/bias local synapses persist
     learn op changes theta locally
     later query consumes the changed theta
     no architectural host weight write port
```

Smoke command:

```sh
python3 01_python_rtl/run_cartpole_millidge.py full-aif --episodes 2 --max-steps-per-episode 20 --device cpu
```

Tiny all-PC smoke command:

```sh
python3 01_python_rtl/run_cartpole_millidge.py full-aif --episodes 1 --max-steps-per-episode 3 --device cpu --value-backend pc --policy-backend pc --transition-backend pc --pc-value-substrate online --pc-policy-substrate online --pc-transition-substrate online --pc-optimizer online --pc-query 2 --pc-infer 2 --pc-learn 1 --no-adaptive-inference --hidden 4
```

Tiny all-PC op artifact command:

```sh
python3 01_python_rtl/run_cartpole_millidge.py full-aif --episodes 1 --max-steps-per-episode 2 --infotime 1 --device cpu --value-backend pc --policy-backend pc --transition-backend pc --pc-value-substrate online --pc-policy-substrate online --pc-transition-substrate online --pc-optimizer online --pc-query 2 --pc-infer 2 --pc-learn 1 --no-adaptive-inference --continuous-pc-state --hidden 4 --export-op-artifact runs/full_aif_ops/full_aif_ops.npz --export-op-csv runs/full_aif_ops/full_aif_ops.csv --out-csv runs/full_aif_ops/full_aif_trace.csv
```

Tiny all-PC RTL wrapper replay:

```sh
python3 02_scripts/legacy/rtl_sweep_legacy.py --suite online-engine-top-ops --generate --steps 2 --hidden 4 --artifact runs/full_aif_five_ops/full_aif_ops.npz --out-dir runs/full_aif_five_ops
```

Tiny mixed all-PC RTL wrapper replay:

```sh
python3 02_scripts/legacy/rtl_sweep_legacy.py --suite online-engine-top-mixed --generate --steps 2 --hidden 4 --artifact runs/full_aif_mixed_ops/full_aif_ops.npz --out-dir runs/full_aif_mixed_ops
```

Tiny Algorithm-1 target artifact:

```sh
python3 01_python_rtl/run_cartpole_millidge.py full-aif --episodes 1 --max-steps-per-episode 2 --infotime 1 --device cpu --value-backend pc --policy-backend pc --transition-backend pc --observation-backend pc --pc-value-substrate online --pc-policy-substrate online --pc-transition-substrate online --pc-observation-substrate online --pc-optimizer online --pc-query 2 --pc-infer 2 --pc-learn 1 --no-adaptive-inference --continuous-pc-state --hidden 4 --aif-target-mode algorithm1 --aif-ambiguity-scale 0.01 --export-op-artifact runs/full_aif_algorithm1_ops/full_aif_ops.npz --export-op-csv runs/full_aif_algorithm1_ops/full_aif_ops.csv --out-csv runs/full_aif_algorithm1_ops/full_aif_trace.csv
python3 02_scripts/check_rtl_trace.py --kind cartpole-online-ops --artifact runs/full_aif_algorithm1_ops/full_aif_ops.npz --tol 5e-09
python3 02_scripts/check_rtl_trace.py --kind cartpole-aif-terms --artifact runs/full_aif_algorithm1_ops/full_aif_ops.npz --tol 1e-09
```

Tiny aif_engine_top RTL replay:

```sh
python3 02_scripts/rtl_sweep.py --suite aif-engine-top --artifact runs/full_aif_algorithm1_ops/full_aif_ops.npz --out-dir runs/full_aif_algorithm1_ops --tol 0.002
```

Tiny AIF scalar RTL replay:

```sh
python3 02_scripts/rtl_sweep.py --suite aif-scalar-terms --artifact runs/full_aif_algorithm1_ops/full_aif_ops.npz --out-dir runs/full_aif_algorithm1_ops --tol 2e-05
```

Latest local result:

```text
Python artifact replay: ops=50 max_abs_error=0
online_pc_engine_top encoder replay:    rows=12 max_abs_error=0.00134894445
online_pc_engine_top decoder replay:    rows=12 max_abs_error=0.000150737289
online_pc_engine_top value replay:      rows=10 max_abs_error=3.85031924e-08
online_pc_engine_top policy replay:     rows=10 max_abs_error=7.64064099e-08
online_pc_engine_top transition replay: rows=6  max_abs_error=0.000227808394
mixed online_pc_engine_top replay:      rows=50 max_abs_error=0.00134894445
Algorithm-1 target artifact replay:     ops=50 max_abs_error=0
Algorithm-1 scalar term check:          aif_terms=2 max_abs_error=0
aif_engine_top RTL replay:              rows=50 max_abs_error=0.00134894445
AIF scalar RTL replay:                  rows=2  max_abs_error=9.74807484e-08
```

Continuous-learning / episode map:

```text
environment episode reset:
  resets Gym/CartPole world state
  does not reset learned value/policy/transition weights

engine learned memory:
  theta/bias weights
  should persist across steps and episodes as local synaptic state

engine transient activity:
  x_state, local prediction-error scratch, backflow scratch
  may be continuous across adjacent sensorimotor ops
  may be state-reset between ops/episodes while weights persist
```

`online_pc_engine_top.sv` now has first-version state-only reset. The signal
threads:

```text
online_pc_engine_top.reset_state_i
  -> pc_network_nlayer.state_reset_i
  -> pc_layer.state_reset_i
  -> neuron_core_single_back.state_reset_i
```

The reset clears transient neuron state/scratch and returns neurons to idle,
but intentionally does not rewrite `theta`.

Mortal-computation boundary:

```text
Do not turn the learning substrate into a conventional host-programmed
accelerator with a normal runtime weight write port.

The paper's framing is:
  each neural core owns its scalar state, prediction error, and synaptic weights
  weights are local physical state, not centralized parameter memory
  learning happens by local update dynamics under clamping/rate boundary conditions
  task structure is imposed through connectivity, parameters, and boundary conditions
```

Compile-time theta presets and generated testbench data are verification scaffolding.
They are not the intended architectural interface. If observability is needed, prefer
simulation/debug-only probes or behavioral replay checks over a normal software-visible
weight programming API.

Tiny resetful RTL wrapper replay:

```sh
python3 01_python_rtl/run_cartpole_millidge.py full-aif --episodes 1 --max-steps-per-episode 2 --infotime 1 --device cpu --value-backend pc --policy-backend pc --transition-backend pc --pc-value-substrate online --pc-policy-substrate online --pc-transition-substrate online --pc-optimizer online --pc-query 2 --pc-infer 2 --pc-learn 1 --no-adaptive-inference --hidden 4 --export-op-artifact runs/full_aif_ops_reset/full_aif_ops.npz --export-op-csv runs/full_aif_ops_reset/full_aif_ops.csv --out-csv runs/full_aif_ops_reset/full_aif_trace.csv
python3 02_scripts/legacy/rtl_sweep_legacy.py --suite online-engine-top-ops --artifact runs/full_aif_ops_reset/full_aif_ops.npz --out-dir runs/full_aif_ops_reset
```

Latest resetful result:

```text
Python artifact replay: ops=26 max_abs_error=0
online_pc_engine_top value replay:      rows=10 max_abs_error=5.65142357e-08
online_pc_engine_top policy replay:     rows=10 max_abs_error=5.30553133e-08
online_pc_engine_top transition replay: rows=6  max_abs_error=4.29128104e-05
```

## Legacy Millidge Bridge Context

The older `main()` / `hybrid` paths in
`01_python_rtl/run_cartpole_millidge.py` are still useful for comparison, but
they are not the hardware target.

That path was built to reproduce and diagnose the Millidge-style CartPole
setup:

- `bp`: direct Python backprop reference for the Julia baseline
- `hybrid`: independently swappable value/policy backends
- `pc/bp` and `pc/pc` bridge experiments
- gradient alignment diagnostics
- Torch/CUDA fast paths for long sweeps

Most important result from that line:

- the BP reference reaches the expected CartPole regime
- PC value/policy replacements can be made structurally equivalent in bridge
  modes
- tick-faithful PC paths are stable enough for diagnosis
- the remaining gap in the legacy loop is mostly critic/query/TD dynamics, not
  whether the online PC substrate can execute query/learn operations

Use the legacy bridge to understand behavior. Use the online path to build
hardware.

## Current Status

Rough status:

```text
PC math substrate RTL:        mostly present
N-layer network RTL:          present
online software API:          present
tiny online RTL trace:        present
CartPole op export path:      present
online engine RTL wrapper:    first version present
hardware command interface:   first one-op version present
```

The current concrete RTL wrapper is:

```text
03_rtl/online_pc_engine_top.sv
```

It is small, boring, and faithful to the `OnlinePCEngine.run_op()` shape:
one command, stable vectors/rates/clamps, `tick_count` internal network ticks,
`busy/done`, and bottom-state readback. The next concrete work is wrapper-level
golden checking and CartPole operation replay.

## Scaling Note

The fully parallel PC fabric has an attractive sensorimotor property: tick
latency is tied to the worst local layer/neuron schedule rather than to a whole
batch-style neural-network pass. In the current model, cycles per tick are
roughly a function of fan-in and fan-out, not total episode history.

That is promising for low-latency sensorimotor control, but large practical
systems will need a deliberate memory/load/control strategy. Keep the first RTL
engine focused on proving the operation contract before trying to scale the
fabric aggressively.

## Removed/Inactive Direction

The old MuJoCo TD3/AIF runner and sweep harness are no longer part of the
active tree. Use CartPole-derived online streams as the representative workload
source while the hardware path is being built.

## Latest RTL Verification: Long Algorithm-1 Replay

Added a longer seeded replay regression:

```text
python3 02_scripts/rtl_sweep.py --suite aif-long-replay
```

Default coverage is intentionally MacBook-sized:

- 2 episodes
- 3 steps per episode
- seeds 42 and 43
- hidden=4
- one Verilator build/sim job at a time

The suite generates fresh full-AIF Algorithm-1 op artifacts, checks the Python
artifact replay, checks scalar AIF terms, runs the environment-loop RTL, and
runs the five-kernel PC learning audit with post-learn probes.

This regression caught and fixed three real reset/terminal-path issues:

- exported full-AIF terms now carry `done`
- capped episode boundaries are treated as state-reset boundaries
- `aif_environment_loop_top.sv` now applies post-done state reset once per
  local PC kernel, after the completed transition update rather than during it
- terminal scalar targets no longer bootstrap from `next_G`

Latest passing default result:

```text
seed=42: env rows=150 max=0.00137783569, audit rows=192 max=0.000487035318
seed=43: env rows=150 max=0.004097906,   audit rows=192 max=0.00198830694
PASS long Algorithm-1 replay sweep
```

## Machine Trace Artifact Format

The full-AIF exporter now writes a cleaner machine-level trace beside the old
op replay files:

```text
full_aif_ops.npz                 legacy/raw op replay plus embedded machine_trace
full_aif_ops.csv                 legacy/raw micro-op CSV
full_aif_machine_trace.json      clean machine trace
full_aif_machine_trace.csv       compact machine trace index/checksum view
```

The machine trace format is:

```text
cartpole_machine_trace_v1
```

Each step records:

```text
episode, step
observation, next_observation
reward, action, done
reset_before_step
scalar_terms
kernel_outputs
reset_markers
learned_weight_checksums
```

Top-level trace metadata records initial/final checksums for every local PC
kernel:

```text
encoder
decoder
transition
value / G_psi
policy
```

Validation command:

```sh
python3 02_scripts/check_rtl_trace.py --kind cartpole-machine-trace --artifact runs/full_aif_long_replay/seed_42/full_aif_ops.npz --json runs/full_aif_long_replay/seed_42/full_aif_machine_trace.json
```

The long replay suite now runs this check automatically before RTL replay. Latest
result for both default seeds:

```text
machine_trace_steps=6 done_steps=2 reset_before_steps=1
changed_kernels=decoder,encoder,policy,transition,value
PASS CartPole machine trace format is complete and internally consistent
```

## Synthesis Sanity

Added first synthesis sanity suite:

```sh
python3 02_scripts/rtl_sweep.py --suite synth-sanity
```

What it does today:

```text
Verilator lint/elaboration on aif_environment_loop_top
  top: aif_environment_loop_top
  params: HIDDEN=4, MAX_K=8
  sources: HardFloat + PC network + online/aif RTL
  define: SYNTH_SANITY_ZERO_THETA
  theta package is bypassed for synthesis-surface sanity only

sv2v conversion
  output: runs/synth/aif_environment_loop_sv2v.v
  proves the current SystemVerilog surface can be normalized to Verilog

Optional full Yosys check/stat
  command: python3 02_scripts/rtl_sweep.py --suite synth-sanity --full-yosys
  installed Yosys: /opt/homebrew/bin/yosys, version 0.66
  default skipped because HardFloat-heavy elaboration is slow on a MacBook
```

Current result:

```text
Verilator lint: PASS
sv2v conversion: PASS
Yosys check/stat: SKIP: pass --full-yosys for slow Yosys elaboration
summary: runs/synth/aif_environment_loop_synth_sanity.md
```

The synthesis sanity work exposed and cleaned up:

```text
03_rtl/online_pc_engine_top.sv: explicit THETA_L2_WIDTH, no K_LUT[3] on 3-layer nets
03_rtl/nc_neuralcomputer.sv: same L2 theta shape cleanup; redundant zero theta fallback override removed
03_rtl/aif_engine_top.sv: SYNTH_SANITY_ZERO_THETA local zero-theta path
03_rtl/activation_relu32.sv: synthesis-sanity table expansion for sv2v/Yosys compatibility
```

Small post-cleanup behavioral check also passes:

```sh
python3 02_scripts/rtl_sweep.py --suite aif-long-replay --seeds 42 --episodes 1 --steps 2
```

Result:

```text
PASS environment-loop RTL
PASS PC learn audit for encoder/decoder/transition/policy/value
PASS long Algorithm-1 replay sweep
```

## June 21 Claim Boundary: What Is Now Proven

We can now make this claim:

```text
We replaced the backprop networks in Algorithm 1 with PC networks,
including encoder/decoder/transition/policy/G, with mortality-style local
learning and reset semantics, and we can show it running in RTL on CartPole.
```

This is the clean engineering milestone. It does not mean every mathematical
term in the Millidge paper is implemented exactly. It means the learned network
roles in the Algorithm-1 loop are represented by local predictive-coding
subnetworks, and the CartPole hardware path can run the observe/infer/act/update
cycle through RTL.

The five Algorithm-1 roles represented as PC subnetworks are:

```text
Q_theta(s | o)       encoder PC network
p_theta(o | s)       decoder PC network
p_phi(s' | s, a)     transition PC network
Q_xi(a | s)          policy PC network
G_psi(s, a)          EFE/value PC network
```

The current proof stack covers:

```text
PC op replay against Python OnlinePCEngine
Algorithm-1 scalar term formula
machine trace completeness
environment-facing RTL loop
autonomous Algorithm-1 step-controller RTL replay
five-kernel PC learning audit with post-learn probes
```

Latest compact proof commands:

```sh
python3 02_scripts/rtl_sweep.py --suite aif-algorithm1-step --artifact runs/full_aif_algorithm1_ops/full_aif_ops.npz --out-dir runs/full_aif_algorithm1_ops --tol 0.003
python3 02_scripts/rtl_sweep.py --suite aif-environment-loop --artifact runs/full_aif_algorithm1_ops/full_aif_ops.npz --out-dir runs/full_aif_algorithm1_ops --tol 0.005
python3 02_scripts/rtl_sweep.py --suite aif-long-replay --seeds 42 --episodes 1 --steps 2
```

Latest compact results:

```text
PASS CartPole online op artifact replays through OnlinePCEngine
PASS CartPole AIF scalar terms match artifact formula
PASS mixed online engine top RTL ops match op artifact
PASS environment-loop RTL owns argmax policy probabilities and matches non-value kernels
PASS CartPole machine trace format is complete and internally consistent
PASS PC learn audit: all five kernels update behavior and RTL matches Python audit probes
PASS long Algorithm-1 replay sweep
```

The learning audit is the most important mortality-style evidence. The latest
compact seed-42 run showed every local PC kernel changes behavior after its
learn operation:

```text
encoder    learn_probes=4 max_learn_delta=0.0235009107
decoder    learn_probes=4 max_learn_delta=0.00994913857
transition learn_probes=2 max_learn_delta=0.00989427512
policy     learn_probes=2 max_learn_delta=0.0131462655
value/G    learn_probes=2 max_learn_delta=0.00918927147
```

Generated proof artifacts from the compact run:

```text
runs/full_aif_algorithm1_ops/aif_algorithm1_step_rtl.csv
runs/full_aif_algorithm1_ops/aif_environment_loop_rtl.csv
runs/full_aif_long_replay/summary.csv
runs/full_aif_long_replay/seed_42/aif_learning_audit_rtl.csv
```

## June 21 Harness Fixes

Two small harness fixes made the proof path green.

First, `cartpole_online_write_aif_algorithm1_steps()` in
`02_scripts/rtl_sweep.py` had an undefined `policy_next` variable. The function
builds compact per-environment-step rows for `aif_algorithm1_step_top.sv`.
Those rows need the next-step policy probabilities consumed by the bootstrapped
EFE term. The intended source is the exported
`cartpole_policy_query_next` op for the same `(episode, step)`.

The relevant code now does:

```text
policy_next = ops_by_key[(episode, step, "cartpole_policy_query_next")]
next_policy_probs = softmax(policy_next["output"])
```

Without this, the Python harness crashed before Verilator could run the
Algorithm-1 step-controller RTL test. After the fix, `aif-algorithm1-step`
passes.

Second, `aif_long_replay_rtl_main()` now writes the mixed five-kernel theta
package immediately before compiling the audit RTL. The long replay already
wrote theta before the environment-loop compile, but the later audit compile can
also require the generated five-kernel symbols:

```text
ENCODER_THETA_L0 / L1
DECODER_THETA_L0 / L1
VALUE_THETA_L0 / L1
POLICY_THETA_L0 / L1
TRANSITION_THETA_L0 / L1
```

The added call is:

```text
cartpole_online_write_mixed_theta(arrays)
```

placed after `cartpole_online_generate_learning_audit(...)` and immediately
before the audit `run_test.sh` invocation. This makes the long replay robust:
environment-loop RTL and five-kernel learning audit now both compile against the
same generated artifact weights.

## What The Claim Does Not Yet Mean

This is not yet a fully paper-faithful Millidge implementation.

The current Algorithm-1 target is intentionally practical and hardware-shaped:

```text
epistemic term  ~= transition prediction error
ambiguity term  ~= decoder reconstruction error
G target        ~= reward + epistemic - ambiguity + discounted future G
policy update   ~= target-logit / clamp-style PC learning
```

The paper's full variational free-energy expression contains log observation
likelihood, KL terms between predicted and inferred state distributions, action
posterior/precision terms, and policy entropy terms. The current engine exposes
and verifies a named scalar approximation of those roles, not the exact full
distributional math.

This is also not yet a general mortal Algorithm-1 engine.

The current engine is still CartPole-shaped:

```text
state/observation width = 4
action width = 2
small hidden widths in the proof artifacts
fixed five-kernel schedule
generated theta package used as verification scaffolding
RTL trace formats specialized to the current loop
```

Clean status framing:

```text
Done:
  CartPole Algorithm-1 PC inference-engine demonstrator in RTL.

Not fully done:
  Mathematically exact Millidge Algorithm 1 implementation.

Further out:
  General mortal Algorithm-1 hardware engine.
```
