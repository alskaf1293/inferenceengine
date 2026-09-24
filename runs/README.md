# Run Ledger

`runs/` contains retained evidence and inputs, not a permanent build cache.
Large Verilator object trees and OpenLane intermediates are reproducible and
should be deleted after their result is recorded.

## Current Full-Engine Run

The canonical adaptive deployment artifact is:

```text
runs/golden_walker_integration/walker2d_continuous_adapted_q4_10.npz
```

It represents one uninterrupted `Walker2d-v5` rollout with:

```text
fixed:   policy, value/G
plastic: encoder, decoder, transition
update:  batch 1, memory 1, current transition only
format:  Q4.10
locality: encoder/decoder/transition/value degree 4, policy degree 8
perturbation: actuator scale 1.0 -> 0.8 at step 100, no reset
PC update: 4 settle ticks, one pulse every 8 environment steps
alpha: 1/1024
gamma: 52/1024
```

Retained evidence:

```text
runs/golden_walker_integration/adapted_artifact_audit.json
runs/golden_walker_integration/continuous_adaptation_q4_10.{csv,json}
runs/golden_walker_integration/continuous_five_seed_evidence.json
runs/golden_walker_integration/adapted_rtl_sources.tar.gz
```

`adapted_rtl_sources.tar.gz` contains the generated RTL, testbenches, and role
topology manifests; extract it only when those generated sources need direct
inspection. The artifact audit passes. Exact-artifact reference roles, local-core roles,
learning checks, role comparisons, and the five-role engine comparison pass in
Verilator. The paired five-seed decoded next-state MSE improved on all five
seeds (`1.4864477013 -> 1.4759764548`). Exact-artifact hard local-core macros,
role composition, and parent GDS are the next uncompleted stage.

Regenerate the adaptive artifact:

```bash
python3 01_python_rtl/adaptive_aif_sim.py --closed-loop-engine-sim \
  --render-artifact runs/walker2d_fixed_g_h64_online_ops/walker2d_recovered_local_d8_online_ops.npz \
  --steps 500 --seed 2007 --render-format none \
  --closed-loop-online-update --closed-loop-perturb-step 100 \
  --closed-loop-action-scale 0.8 --closed-loop-update-ticks 4 \
  --closed-loop-update-interval 8 --closed-loop-alpha 0.0009765625 \
  --closed-loop-gamma 0.05078125 --closed-loop-quantized \
  --closed-loop-export-artifact runs/golden_walker_integration/walker2d_continuous_adapted_q4_10.npz
```

Audit and regenerate RTL:

```bash
python3 02_scripts/verify_deployment_artifact.py \
  runs/golden_walker_integration/walker2d_continuous_adapted_q4_10.npz \
  --report runs/golden_walker_integration/adapted_artifact_audit.json

python3 02_scripts/main_flow.py \
  --artifact runs/golden_walker_integration/walker2d_continuous_adapted_q4_10.npz \
  --out-dir runs/golden_walker_integration/adapted_rtl_flow
```

Run the exact-artifact physical flow:

```bash
python3 02_scripts/main_flow.py \
  --artifact runs/golden_walker_integration/walker2d_continuous_adapted_q4_10.npz \
  --out-dir runs/golden_walker_integration/adapted_rtl_flow \
  --prepare-openlane --run-openlane --prepare-role-parent --run-role-parent
```

## Inputs To Preserve

```text
runs/walker2d_fixed_g_h64_online_ops/walker2d_recovered_local_d8_online_ops.npz
    sparse Walker source needed to regenerate the golden artifact

runs/walker2d_behavior_source/{walker2d_fixed_g.pt,walker2d_source_policy.pt}
    source checkpoints named by the golden artifact provenance contract

runs/golden_walker_integration/
    golden artifact, audit, continuous evidence, and compact RTL source archive

runs/cartpole_online_ops/cartpole_online_ops.npz
    small smoke-test artifact for the generic five-role RTL flow

runs/demo_videos/walker2d_local_engine_acquisition_start_to_finish.mp4{,.json}
    one representative acquisition demonstration and its metadata
```

All other run output is an ignored local cache. Superseded checkpoints,
mixed-precision captures, duplicate videos, and historical acquisition archives
remain recoverable from Git history; their conclusions are recorded in
`EXPERIMENT_RESULTS.md`.

## Lessons Applied

- Preserve local graph and local physical neuron compute. A centralized state
  bank/scanner is not the target architecture.
- Freeze the known-good policy and G for the current deployment claim. Keep
  encoder, decoder, and transition plastic; do not claim online policy recovery.
- Quantize all parameters before step zero. Otherwise deployment conversion is
  incorrectly counted as learning.
- Q4.10 local updates were too aggressive every environment step. Four settling
  ticks and one current-transition update every eight steps stabilized them
  without replay or minibatches.
- When the encoder is plastic, latent MSE compares moving coordinate systems.
  Gate the deployed world model using decoded sensor-state next-state MSE.
- Walker observation preprocessing must match the source policy. The retained
  source uses unit observation scaling; older hand scaling damaged behavior.
- Locality is per role, not one fabricated global degree. Preserve the masks and
  declared degrees from the artifact.
- An `.npz` is not sufficient evidence. Require artifact audit, closed-loop Gym,
  local-core equivalence, full-engine equivalence, then GDS/signoff.
- Verilator `*_obj` directories and OpenLane working trees are caches. Preserve
  generated RTL, testbench source, compact reports, LEF/GDS, and signoff metrics.

## Failed Paths Not To Repeat

- Learning G directly from the live reward stream was too brittle for the
  current hardware claim.
- Ungated online policy adaptation damaged an already working gait.
- Latent-space MSE was a misleading adaptation gate with a plastic encoder.
- Updating quantized roles every environment step caused drift.
- Replay, minibatches, teacher actions, and outer reward-search loops do not
  satisfy the final batch-1/memory-1 deployment contract.
- Tiny K8 macro hierarchies and wide parent buses caused routing blowups.
- Centralized sequential state-bank/scanner RTL violated the local-compute
  architecture even when functionally equivalent.
- Treating neuron/synapse modules as ordinary RTL hierarchy is not enough for
  the physical flow. OpenLane's final synthesis pass flattens that hierarchy;
  the Walker policy reached about 11.3 million primitive cells and was killed
  during flatten. Reusable neuron/synapse cores must be hardened as physical
  macros before role composition.
- Hardening the four concrete neuron/synapse variants works and produces routed
  GDS, but one generic multiplier-rich macro per edge is too large. Use one
  local fan-in compute core per neuron, with local degree-4/8 weights, before
  attempting role composition.

Detailed historical evidence remains in `EXPERIMENT_RESULTS.md`; the required
claim/evidence chain remains in `GOLDEN_WALKER_VERIFICATION.md`.
