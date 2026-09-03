# Experiment Results Ledger

This file preserves the useful outcome history before local `runs/` artifacts
are purged. Raw checkpoints, CSVs, GIFs, and OpenLane run folders are not source
of truth.

## Cleanup Notes

```text
2026-09-03 cleanup:
  removed Verilator obj dirs under runs/
  removed OpenLane tmp/log/object/non-signoff result stages where writable
  kept final signoff GDS, LEF, metrics, manifests, source checkpoints, and .npz artifacts
  runs/ reduced from about 46G to about 9G
```

## Preserved Software Flow

```text
Python task/artifact
-> 02_scripts/main_flow.py
-> generated local Q4.10 RTL
-> generated Verilator testbench
-> optional OpenLane/GDS
```

Keep:

```text
01_python_rtl/
02_scripts/
tools/sv2v
runs/cartpole_online_ops/cartpole_online_ops.npz
runs/cartpole_online_ops/cartpole_online_ops.csv
runs/cartpole_online_ops/cartpole_online_trace.csv
```

## Hardware Flow Status

```text
Active ladder:
  CartPole
  Pendulum
  Reacher
  HalfCheetah
  Walker2d
  Humanoid

Legacy side tasks:
  MountainCarContinuous
  Acrobot
  LunarLanderContinuous
```

Current regenerated full-flow lock:

```text
2026-08-26 CartPole clean lock
artifact: runs/cartpole_online_ops/cartpole_online_ops.npz
artifact status: PASS
flow: 02_scripts/main_flow.py --engine artifact --rtl-style sequential
Verilator: full five-role engine wrapper PASS
OpenLane: flow complete
GDS: /tmp/ol_cartpole_engine_lock/runs/cartpole_engine_lock_route/results/signoff/cartpole_engine_local_q4_10.klayout.gds
timing: setup PASS, hold PASS
route DRC: tritonRoute_violations = 0
caveat: antenna violations remain; max slew warning remains
```

Small-GDS anchors:

```text
Pendulum h16: route-clean GDS, DRC/timing clean after wrapper fix.
Reacher h16: route-clean GDS after wrapper fix.
```

Current fixed-G artifact lock:

```text
2026-08-26 Pendulum fixed-G h64 artifact
source policy: PASS, mean -120.36 / -250
fixed G fit: PASS
fixed-G robustness: PASS with --freeze-policy
  batch_size = 1
  memory_size = 1
  G fixed
  policy fixed
  encoder/decoder/transition learn online
  action_scale_after = 0.9
  post_perturb_final_mean_return = -127.81 / -250
artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
flow: 02_scripts/main_flow.py --engine artifact --rtl-style sequential
Verilator: all five roles PASS; full five-role engine wrapper PASS
OpenLane/GDS: not locked for this h64 artifact
  reason: synthesis reached the same Yosys opt pass 36 shiftx point as h128
  action: either use a smaller physical artifact or change generated RTL so
          learned weight/state storage does not explode into huge mux/dff logic
physical export fix attempted:
  fixed roles auto-detected from artifact metadata
  value/G and policy weights/biases synthesize as constants, not registers
  encoder/decoder/transition remain plastic
  Verilator result: PASS for roles and wrapper
  OpenLane result: still stalls in h64 synthesis, so the remaining bottleneck
                   is plastic role logic/storage, not fixed G/policy registers
known fix from history:
  older K8/local-neighbor physical runs scaled by hardening local blocks/layers
  first, then routing a five-network parent wrapper around those macros.
  The current flat h64 path should be replaced by that hierarchical physical
  export strategy, while preserving the current artifact/Verilator front end.
role-level hierarchy probe:
  --openlane-hierarchy roles prepares one OpenLane child design per role
  Verilator remains PASS for all roles and the full wrapper
  policy child OpenLane still stalls in Yosys synthesis around techmap/shiftx
  conclusion: whole-role macros are not deep enough for h64. The scalable
              physical export needs K8/layer tiling inside each role.
K8 tile physical anchor:
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  generated K8 tile plans cover every local edge for all five h64 roles
  per-role tile count: 38 active tiles
  tested tile: policy pair 2, lower tile 0, upper tile 0
  tile Verilator: PASS
  tile OpenLane: flow complete
  GDS: /tmp/ol_pendulum_h64_policy_tile_p2_lt0_ut0_splitpins/runs/tile_route_splitpins/results/signoff/pendulum_v1_engine_local_q4_10_policy_p2_lt0_ut0.klayout.gds
  DRT violations: 0
  setup/hold: 0/0
  antenna: 55 pin / 51 net
  note: this proves the artifact-derived K8 physical primitive path gets
        through GDS; next missing piece is composing tile RTL into a full role.
K8 tiled-role equivalence anchor:
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  command: 02_scripts/main_flow.py --engine artifact --rtl-style sequential --skip-learn --emit-tiled-role-rtl
  result: Verilator PASS for all five roles and the full engine wrapper
  roles checked:
    encoder
    transition
    decoder
    policy
    value
  meaning: each role's K8 tile plan can be split and rebuilt without changing
           the generated role behavior.
  caveat: this is not yet final tile-module composition. It proves the K8
          partition is lossless before replacing rebuilt edges with physical
          edge-compute tile modules.
K8 tile-module equivalence anchor:
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  command: 02_scripts/main_flow.py --engine artifact --rtl-style sequential --skip-learn --emit-tile-module-role-rtl
  result: Verilator PASS
  checked:
    original encoder role == K8 tile-module encoder role
    original transition role == K8 tile-module transition role
    original decoder role == K8 tile-module decoder role
    original policy role == K8 tile-module policy role
    original value role == K8 tile-module value role
    original five-role engine == five-role engine built from K8 tile-module roles
  meaning: the K8 modules preserve the local PC inference dynamics and the
           five-role wrapper behavior for this h64 artifact.
  caveat: this tile-module RTL currently proves inference behavior
          with learn_enable_i disabled. Weight/bias learning inside tile
          modules is still a later physical-export step.

K8 tile-module OpenLane anchor:
  date: 2026-08-26
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  command shape: 02_scripts/main_flow.py --engine artifact --rtl-style sequential
                 --skip-learn --skip-verilator --emit-tile-module-role-rtl
                 --run-openlane --openlane-hierarchy tiles
                 --openlane-target tilemod --openlane-roles all --openlane-tiles first
                 --openlane-heuristic-diodes --openlane-diode-on-ports both
  result:
    encoder representative K8 tile:    OpenLane PASS, GDS produced
    transition representative K8 tile: OpenLane PASS, GDS produced
    decoder representative K8 tile:    OpenLane PASS, GDS produced
    policy representative K8 tile:     OpenLane PASS, GDS produced
    value representative K8 tile:      OpenLane PASS, GDS produced
    TritonRoute violations: 0 for all five
    typical setup/hold violations: 0 for all five
    antenna remains nonzero:
      encoder 2/2, transition 4/4, decoder 3/3, policy 5/5, value 5/5
  meaning: the physical unit should be the K8 edge-compute tile, not the whole
           h64 role. Whole-role tilemod OpenLane still blows up in Yosys.
  next: harden tile variants/macros, compose role wrappers from hardened tiles,
        then compose the five-role engine wrapper.

K8 policy all-tile OpenLane anchor:
  date: 2026-08-26
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  command shape: 02_scripts/main_flow.py --engine artifact --rtl-style sequential
                 --skip-learn --skip-verilator --emit-tile-module-role-rtl
                 --run-openlane --openlane-hierarchy tiles
                 --openlane-target tilemod --openlane-roles policy --openlane-tiles all
                 --openlane-heuristic-diodes --openlane-diode-on-ports both
  result:
    policy K8 tiles hardened: 38 / 38
    GDS produced: 38 / 38
    TritonRoute violations: 0 total
    typical setup/hold violations: 0 / 0
    max slew/fanout/cap violations: 0
    antenna remains nonzero: max 5 pin / 5 net
  meaning: all generated K8 tile-module variants for the h64 policy role can
           get through OpenLane as independent physical blocks. This is the
           stronger evidence that the K8 physical boundary scales beyond one
           representative tile.
  next: run all generated K8 tiles for all five roles, then build role and
        five-role wrappers around hardened tile macros.

K8 all-role all-tile OpenLane anchor:
  date: 2026-08-26
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  command shape:
    policy: 02_scripts/main_flow.py ... --openlane-roles policy --openlane-tiles all
    remaining: 02_scripts/main_flow.py ... --openlane-roles encoder,transition,decoder,value --openlane-tiles all
  result:
    total K8 tile modules hardened: 190 / 190
    per role: encoder 38, transition 38, decoder 38, policy 38, value 38
    GDS produced: 190 / 190
    TritonRoute violations: 0 total
    typical setup/hold violations: 0 / 0
    antenna remains nonzero:
      encoder max 5/5
      transition max 12/11
      decoder max 5/5
      policy max 5/5
      value max 8/7
  meaning: every generated K8 edge-compute tile variant for the h64 five-role
           Pendulum fixed-G artifact can be independently hardened through
           OpenLane. This confirms the physical primitive boundary scales
           across the whole inference-engine role set.
  caveat: this is tile hardening, not yet macro assembly. The remaining GDS
          work is to compose hardened K8 tiles into role wrappers and compose
          the five role wrappers into the engine parent.

K8 macro-composition staging anchor:
  date: 2026-08-27
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  manifest: runs/pendulum_fixed_g_h64_tile_openlane/macro_composition/k8_macro_composition.json
  inputs:
    /tmp/ol_pendulum_h64_k8_policy_all_tiles_diode
    /tmp/ol_pendulum_h64_k8_remaining_roles_all_tiles_diode
  result:
    expected K8 tile macros: 190
    found hardened K8 tile macros: 190
    hardened GDS/DEF/netlist triplets: 190
    per role: encoder 38, transition 38, decoder 38, policy 38, value 38
    status: macro_inputs_staged_needs_lef_export
  meaning: hardened K8 tile outputs are now mapped into role wrappers and the
           five-role engine parent.
  next: export per-tile LEF abstracts so OpenLane can route parent role
        wrappers with the K8 tiles as hard macros.

K8 policy role macro attempt:
  date: 2026-08-27
  compact policy tile inputs: 38/38 hardened GDS/DEF/netlists
  LEF export: 38/38 compact LEFs produced
  bug fixed: stale old 3000x2200 LEFs were being reused; export now overwrites
             LEFs from the selected compact ODBs
  role wrapper with 38 hard macros:
    synthesis/STA: reached
    floorplan/manual macro placement: reached
    global placement/CTS: reached
    global routing: stalled in extra congestion iterations; run stopped
  status: policy role macro GDS not complete yet
  simplified parent LEF attempt:
    one sample tile LEF dropped from 63029 lines to 1950 lines
    routing blockages dropped from 348719 to 252222
    global routing still stalled in extra congestion iterations; run stopped
  next: reduce parent-level routing pressure/top-level tile pin traffic, then
        rerun policy role macro before attempting all roles.

2026-08-26 Pendulum fixed-G h32 attempt
source policy distillation: FAIL, mean -455.58 / -250
status: too small under the tested distillation settings; do not use as the
        behavior-preserving fixed-G artifact yet.

2026-08-26 Pendulum fixed-G h128 artifact
source policy: PASS, mean -120.56 / -250
fixed G fit: PASS
fixed-G robustness: PASS with --freeze-policy
  batch_size = 1
  memory_size = 1
  G fixed
  policy fixed
  encoder/decoder/transition learn online
  action_scale_after = 0.9
  post_perturb_final_mean_return = -128.39 / -250
artifact: runs/pendulum_fixed_g_online_ops/pendulum_fixed_g_online_ops.npz
flow: 02_scripts/main_flow.py --engine artifact --rtl-style sequential
Verilator: all five roles PASS; full five-role engine wrapper PASS
OpenLane/GDS: not locked for this h128 artifact
  reason: synthesis reached Yosys opt pass 36, then stopped advancing
  action: use smaller export or optimize generated RTL before claiming GDS
caveat: direct policy extraction from fixed G failed on Pendulum; use the
        solved source policy as the fixed policy circuit for this lock.
```

## Behavioral Results

## Physical Macro Composition

Pendulum h64 fixed-G local engine:

```text
K8 tile macro inputs:
  old full set: 190/190 hardened tile GDS/DEF/netlists exist
  LEF export: works via OpenROAD write_abstract_lef

policy role with old 3000x2200 tiles:
  got through LEF staging, synthesis/STA, floorplan, and manual macro placement
  blocked by oversized parent geometry / heavy placement

compact K8 tile setting:
  tile floorplan: about 1200x900
  policy tile smoke: GDS PASS, setup/hold PASS
  policy all-tile compact run: 38/38 GDS PASS
  6/38 tile synthesis reports contain max slew/fanout warning text
  tile OpenLane runs are resumable and skip completed GDS outputs

next gate:
  route policy role using compact K8 hard macros, then repeat for all five
  roles.
```

Pendulum source/fixed-G robustness:

```text
Pendulum-v1 source policy: PASS, mean ~= -130 / -250
fixed G fit: PASS
batch1/memory1 fixed-G robustness, action scale 0.9:
  seed42 ~= -214 / -250 PASS
  seed7  ~= -165 / -250 PASS
  seed13 ~= -148 / -250 PASS
```

Reacher source/fixed-G robustness:

```text
Reacher-v5 source policy: PASS, mean ~= -3.7 / -10
fixed G fit: PASS
batch1/memory1 fixed-G robustness, action scale 0.9:
  seed42 ~= -3.8 / -10 PASS
  seed7  ~= -4.0 / -10 PASS
  seed13 ~= -3.3 / -10 PASS
```

HalfCheetah:

```text
PPO-shaped continuous AIF / source policy path produced locomotion.
fixed G + plastic actor:
  batch16 / large memory: PASS, final mean ~= 3307 / 1000
  batch1 / memory1: FAIL in the older direct policy-adaptation setup
fixed G + preserved policy robustness at 0.9 action scale: PASS across tested seeds
```

Walker2d:

```text
fixed G from solved policy: good G exists
extracted policy solves
batch1/memory1 online world/sensor learning with policy preserved: PASS
transition-through-G policy recovery under 0.8 actuator scale:
  seed42 ~= 345 / 300 PASS
  seed7  ~= 343 / 300 PASS
  seed13 ~= 347 / 300 PASS
```

Humanoid:

```text
learned policy can produce gait.
policy preserved + 0.9 actuator scale: PASS across tested seeds.
online world/sensor learning runs.
policy-adaptive recovery: FAIL / not seed-stable.
Do not claim Humanoid adaptive recovery yet.
```

Legacy non-ladder notes:

MountainCarContinuous:

```text
source policy attempts did not solve cleanly.
No clean fixed-G-ready checkpoint yet.
```

LunarLanderContinuous:

```text
training had a transient solved eval, but direct/source/distilled results were
not stable enough.
No clean fixed-G-ready checkpoint yet.
```

## Physical Macro Composition

```text
Pendulum h64 fixed-G five-role role-macro parent:
  date: 2026-08-30
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz

  RTL:
    original role RTL == statebank role RTL: PASS
    original five-role engine == statebank five-role engine: PASS

  role hardening:
    encoder/transition/decoder/policy/value: 5/5 GDS/LEF hardened

  parent hardening:
    5 hardened h64 role macros -> one five-role engine parent
    OpenLane flow: PASS
    parent GDS:
      runs/pendulum_fixed_g_h64_role_parent_origlef_noant/engine_parent/runs/pendulum_fixed_g_h64_parent_origlef_role_macro_parent/results/signoff/pendulum_fixed_g_h64_engine_local_q4_10_statebank.klayout.gds

  final parent metrics:
    TritonRoute violations: 0
    short violations: 0
    metal spacing violations: 0
    setup violations: 0
    hold violations: 0
    remaining antenna: 52 pin / 44 net
    remaining warning: max fanout

  antenna-repair rerun:
    run:
      runs/pendulum_fixed_g_h64_role_parent_origlef_ant32/engine_parent/runs/pendulum_fixed_g_h64_parent_origlef_ant32_role_macro_parent
    OpenLane flow: PASS
    TritonRoute violations: 0
    short violations: 0
    metal spacing violations: 0
    setup violations: 0
    hold violations: 0
    max fanout violations: 0
    remaining antenna: 21 pin / 8 net
    parent GDS:
      runs/pendulum_fixed_g_h64_role_parent_origlef_ant32/engine_parent/runs/pendulum_fixed_g_h64_parent_origlef_ant32_role_macro_parent/results/signoff/pendulum_fixed_g_h64_engine_local_q4_10_statebank.klayout.gds

  lesson:
    use OpenROAD-exported role LEF obstructions and prune unused pins.
    Do not replace role LEFs with the simplified obstruction model for the
    role-macro parent; that caused severe detailed-routing shorts.

K8 scalar/no-wup policy tile test:
  date: 2026-08-27
  artifact: runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz
  change:
    K8 tile macros expose only current-edge scalar lower_x/upper_eps operands.
    dead learn_delta/wup tile ports were removed from the tile-module path.

  RTL equivalence:
    original five-role engine == scalar/no-wup tile-module five-role engine
    result: PASS

  tile hardening:
    policy K8 tiles: 38/38 GDS
    timing: no setup/hold violations reported per completed tile flow

  role macro attempt:
    policy role wrapper using 38 hardened K8 tile macros still stalled
    during OpenLane global placement.
    observed parent size:
      NumPlaceInstances ~= 113k
      NumNets ~= 115k
      NumPins ~= 388k
      Nesterov overflow ~= 0.89 after many iterations

  conclusion:
    K8 tile math is correct and hardens, but 38 tiny macros per role are too
    fine-grained for this parent wrapper. Next physical structure should use
    larger grouped/layer macros.

Walker2d h64 fixed-G behavioral source:
  date: 2026-08-30
  source policy:
    env: Walker2d-v5
    method: SAC source policy distilled to local AIF checkpoint
    eval mean: 665.33 / threshold 300
    checkpoint: runs/walker2d_behavior_source/walker2d_source_policy.pt

  fixed G:
    fit from solved source-policy rollouts
    source rollout mean: 879.72
    final G loss: 0.0469
    checkpoint: runs/walker2d_behavior_source/walker2d_fixed_g.pt

  hardware-style robustness:
    batch_size = 1
    memory_size = 1
    fixed: G and policy
    plastic online: encoder, decoder, transition/world model
    perturbation: action_scale_after = 0.8 after episode 20
    post_perturb_final_mean_return: 612.04 / threshold 300
    artifact: runs/walker2d_fixed_g_h64_online_ops/walker2d_fixed_g_h64_online_ops.npz

  RTL:
    original role RTL == statebank role RTL: PASS
    original five-role engine == statebank five-role engine: PASS

  role-macro physical flow:
    5/5 h64 role GDS produced:
      encoder, transition, decoder, policy, value
    parent composition:
      5 hardened role macros -> one five-role Walker2d engine parent
    OpenLane flow: PASS
    parent GDS:
      runs/walker2d_fixed_g_h64_gds_milestone/parent_gds/walker2d_fixed_g_h64_engine_local_q4_10_statebank.klayout.gds
    compact archive:
      runs/walker2d_fixed_g_h64_gds_milestone/

  final parent metrics:
    TritonRoute violations: 0
    short violations: 0
    metal spacing violations: 0
    setup violations: 0
    hold violations: 0
    max slew/fanout/cap violations: 0
    remaining antenna: 51 pin / 41 net

  note:
    value role reached GDS but failed its standalone antenna-check step because
    OpenLane could not open its CTS SDC during ARC. The routed ODB/GDS existed
    and was used for role LEF export and parent composition.

  caveat:
    fixed G alone did not synthesize a good policy. The current working story
    is fixed G + fixed source policy + online adaptive world/sensor models.

Walker2d slow/gated policy-adaptation check:
  date: 2026-08-31
  setup:
    fixed G: runs/walker2d_behavior_source/walker2d_fixed_g.pt
    initial policy: runs/walker2d_behavior_source/walker2d_source_policy.pt
    batch_size = 1
    memory_size = 1
    plastic online: encoder, decoder, transition/world model
    policy update: transition-through-G with state-delta transition
    perturbation: action_scale_after = 0.8 after episode 20

  bad gate:
    no gate:
      seed42 final: 23.64 / threshold 300 FAIL
    in-episode return floor 300:
      seed42 final: 20.10 / threshold 300 FAIL
    lesson:
      gating on current in-episode return is not safe because every episode
      starts below the floor, so the policy still updates during good behavior.

  previous-episode collapse gate:
    policy_adapt_prev_return_floor = 100:
      seed42 final: 761.24 / threshold 300 PASS
      seed7 final: 694.91 / threshold 300 PASS
      seed13 final: 637.40 / threshold 300 PASS
    interpretation:
      this avoids damaging the gait, but it mostly keeps policy plasticity off
      because the fixed policy does not collapse under this perturbation.

  less strict previous-episode gate:
    policy_adapt_prev_return_floor = 300:
      seed42 final: 829.76 / threshold 300 PASS
      seed7 final: 694.91 / threshold 300 PASS
      seed13 final: 593.65 / threshold 300 PASS
    interpretation:
      still passes, but seed13 is worse than frozen policy, so this is not the
      locked safe default.

  stronger perturbation probe:
    action_scale_after = 0.5, seed42:
      frozen policy final: 563.76 / threshold 300 PASS
      previous-return floor 300 final: 509.70 / threshold 300 PASS
    interpretation:
      the fixed policy is already robust here. Policy adaptation did not help.

  current software conclusion:
    freeze policy by default for the hardware-facing story. If policy
    plasticity is enabled, gate it on completed previous-episode collapse, not
    the current partial episode return. Do not claim policy adaptation improves
    Walker2d yet; claim it can be prevented from damaging behavior under the
    tested gate.

Walker2d fixed-G policy-adaptive recovery:
  date: 2026-08-31
  setup:
    fixed G: runs/walker2d_behavior_source/walker2d_fixed_g.pt
    initial policy: runs/walker2d_behavior_source/walker2d_source_policy.pt
    batch_size = 1
    memory_size = 1
    plastic online: encoder, decoder, transition/world model, gated policy
    policy update: local_perturb_g
    perturbation: action_scale_after = 0.3 after episode 20
    gate: policy_adapt_prev_return_floor = 300
    score: fixed G scores the actual post-perturbation actuator action

  frozen baseline:
    seed42 final: 227.39 / threshold 300 FAIL

  adaptive result, 80 episodes:
    seed42 final: 345.42 / threshold 300 PASS
    seed7 final: 327.79 / threshold 300 PASS
    seed13 final: 331.71 / threshold 300 PASS

  lesson:
    raw G-gradient policy updates damage the gait. Local fixed-G action ranking
    around the current action gives a bounded policy update that can recover a
    weakened Walker2d actuator case without replay or minibatches.

Pendulum fixed-G policy-adaptive recovery:
  date: 2026-08-31
  setup:
    fixed G: runs/pendulum_fixed_g_h64/pendulum_fixed_g.pt
    initial policy: runs/pendulum_fixed_g_h64/pendulum_source_policy.pt
    batch_size = 1
    memory_size = 1
    plastic online: encoder, decoder, transition/world model, gated policy
    policy update: local_perturb_g
    perturbation: action_scale_after = 0.7 after episode 20
    gate: policy_adapt_prev_return_floor = -250
    trust: policy_trust_coef = 1.0
    local action perturbation sigma = 0.05

  frozen baseline:
    seed42 final: -264.12 / threshold -250 FAIL

  adaptive result, 100 episodes:
    seed42 final: -146.80 / threshold -250 PASS
    seed7 final: -233.77 / threshold -250 PASS
    seed13 final: -241.66 / threshold -250 PASS

  lesson:
    Pendulum can use the same fixed-G local policy-adaptation pattern, but it
    needs a smaller policy step and stronger trust than Walker2d.

  policy-adaptation implementation note:
    added scalar safety controls:
      policy_adapt_prev_return_patience
      policy_adapt_max_episodes
    These bound policy plasticity so it can respond to collapse without
    rewriting a working policy indefinitely.

Reacher fixed-G source refresh and robustness:
  date: 2026-08-31
  source policy:
    command path: 02_scripts/train_sb3_source_policy.py
    env: Reacher-v5
    algo: SAC
    total_timesteps: 100000
    exported policy: runs/reacher_fixed_g_h64/reacher_source_policy.pt
    exported source checkpoint: runs/reacher_fixed_g_h64/reacher_source_ppo.pt
    distilled eval: -5.83 / threshold -10 PASS

  fixed G:
    checkpoint: runs/reacher_fixed_g_h64/reacher_fixed_g.pt
    fit samples: 4000
    source rollout mean: -5.89

  robustness:
    action scaling does not meaningfully break the source policy; frozen policy
    passes even at action_scale_after = 0.3.
    sensor_noise_after = 0.1 passes frozen on seed13.
    sensor_noise_after = 0.25/0.3 is not seed-stable; seed13 can fail even with
    policy frozen.

  caveat:
    Reacher has a good regenerated source policy and fixed G, but policy-
    adaptive recovery is not locked as a three-seed result. The stable Reacher
    software story is fixed policy + fixed G + online sensor/world adaptation.

Reacher policy-adaptation follow-up:
  date: 2026-08-31
  improved source:
    redistilled from runs/reacher_fixed_g_h64/reacher_sac_best_selected.zip
    samples: 50000
    epochs: 80
    eval: -4.06 / threshold -10 PASS
    policy: runs/reacher_fixed_g_h64/reacher_source_policy_redistill.pt

  improved fixed G:
    checkpoint: runs/reacher_fixed_g_h64/reacher_fixed_g_redistill.pt
    source rollout mean: -4.03
    final G loss: 0.012

  result:
    redistillation improves the clean source policy and G fit, but does not
    make sensor_noise_after = 0.25/0.3 seed-stable.

  lesson:
    Reacher's hard case is observation corruption, not actuator weakening.
    Local policy plasticity is not the right fix for corrupted state input.
    For Reacher, keep policy fixed unless testing an actuator perturbation.

Reacher sensor-filter robustness:
  date: 2026-08-31
  change:
    added hardware-plausible per-state low-pass filtering before policy/model
    use: --sensor-filter-alpha 0.7

  setup:
    fixed G: runs/reacher_fixed_g_h64/reacher_fixed_g_redistill.pt
    fixed policy: runs/reacher_fixed_g_h64/reacher_source_policy_redistill.pt
    batch_size = 1
    memory_size = 1
    sensor_noise_after = 0.3
    solved_return = -10

  3-seed result:
    seed42: post_perturb_final_mean_return = -8.24 PASS
    seed7:  post_perturb_final_mean_return = -8.52 PASS
    seed13: post_perturb_final_mean_return = -7.79 PASS

  meaning:
    Reacher now has a seed-stable fixed-G/fixed-policy robustness result under
    observation noise. Encoder/decoder/transition remain online-adaptive; the
    policy is preserved because policy plasticity was not the failure mode.
```

## Do Not Overclaim

```text
Do not call fixed-G extraction "from-scratch Algorithm 1."
Do not claim strict reward-only batch1/memory1 solves all tasks.
Do not claim Humanoid policy-adaptive recovery.
Do not use raw artifact fitting as behavioral solve evidence.
```

## Humanoid H256 Software Lock

```text
date: 2026-08-31

source policy:
  runs/humanoid_fixed_g_source_ppo_2m_lr3e4_ent001_best.pt
  best eval: 5867.08

fixed G:
  runs/humanoid_fixed_g_h256_g.pt
  fitted from 40 solved source-policy rollouts
  mean rollout return: 5894.34

batch1/memory1 robustness:
  fixed G = true
  fixed policy = true
  online encoder/decoder/transition = true
  perturbation: actuator scale 0.8 after episode 20

3-seed result:
  seed42 post-final mean: 4841.73 PASS
  seed7  post-final mean: 4292.74 PASS
  seed13 post-final mean: 5970.90 PASS
  gate: 1000

exported artifact:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz

important negative result:
  extracting a policy directly from fixed G failed:
  runs/humanoid_fixed_g_h256_policy_from_g.json
  final eval: 85.57

claim:
  Humanoid software side is locked for fixed-G/fixed-policy robustness with
  online world/sensor adaptation.
  Do not claim policy recovery from G or policy-adaptive recovery yet.
```

## Humanoid H256 Hardware Attempt

```text
date: 2026-09-01

artifact:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz

RTL:
  h256 local/statebank five-role engine
  role equivalence: PASS
  original engine vs statebank engine: PASS

physical:
  first role attempted: encoder
  encoder OpenLane reached CTS/global routing
  stopped after multi-hour global routing on the first role
  no Humanoid h256 role GDS/LEF lock yet

lesson:
  Humanoid h256 is much larger than Walker2d h64/HalfCheetah h128 in this
  physical form. The current statebank role can verify in RTL, but physical
  hardening needs a smaller/more hierarchical role implementation before
  claiming Humanoid h256 GDS.
```

## Humanoid H256 Statebank Slice Probe

```text
date: 2026-09-01
artifact:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz

change:
  added physical-only statebank slice hardening mode
  removed full hidden-state debug bus from physical statebank macro boundary

probe:
  encoder layer 0, neurons 0..15
  slice width: 16

physical:
  OpenLane flow completed
  GDS:
    runs/humanoid_h256_statebank_slice16_openlane_probe/statebank_slices/humanoid_v5_engine_local_q4_10_encoder_statebank_state_bank_l0_s0_16/runs/humanoid_h256_statebank_slice16_probe_encoder_l0_s0/results/signoff/humanoid_v5_engine_local_q4_10_encoder_statebank_state_bank_l0_s0_16.klayout.gds

signoff snapshot:
  runtime: 2m54s
  TritonRoute violations: 0
  Short/MetSpc/OffGrid/MinHole/Other violations: 0
  WNS/TNS: 0.0 / 0.0
  remaining antenna: 104 pin / 81 net
  remaining warning: max slew

lesson:
  Whole h256 roles are too large for useful iteration.
  Whole 348-neuron statebank layers are still too dense.
  16-neuron statebank slices route quickly and cleanly, so Humanoid h256
  physical hierarchy should be built as:
    statebank slices -> layer/role wrappers -> five-role parent
```

## Humanoid H256 Reusable Statebank Slice Macro

```text
date: 2026-09-01

macro:
  pc_state_bank_slice16_q4_10

change:
  created one reusable 16-neuron Q4.10 statebank slice macro
  init bias is supplied through a port instead of baked into the macro
  this avoids hardening hundreds of unique per-layer/per-offset slices

physical:
  OpenLane flow completed
  GDS:
    runs/humanoid_h256_generic_statebank_slice16_openlane/statebank_slices/pc_state_bank_slice16_q4_10/runs/humanoid_h256_generic_statebank_slice16_generic/results/signoff/pc_state_bank_slice16_q4_10.klayout.gds

signoff snapshot:
  runtime: 1m41s
  TritonRoute violations: 0
  Short/MetSpc/OffGrid/MinHole/Other violations: 0
  WNS/TNS: 0.0 / 0.0
  remaining antenna: 90 pin / 74 net
  remaining warning: max fanout

lesson:
  Do not harden 341 unique Humanoid statebank slices.
  Use one hardened reusable slice macro, then compose:
    reusable statebank slice macro -> layer/role wrappers -> five-role parent
```

## HalfCheetah H128 Role-Macro GDS

```text
date: 2026-08-31
artifact:
  runs/halfcheetah_fixed_g_h128_online_ops/halfcheetah_fixed_g_h128_online_ops.npz

software source:
  fixed G source: runs/halfcheetah_fixed_g_source.pt
  fixed policy source: runs/halfcheetah_fixed_g_policy_batch16.pt
  exported artifact metadata:
    fixed_g = true
    policy_adaptation = frozen
    online encoder/decoder/transition = true
    batch_size = 1
    memory_size = 1

RTL:
  h128 local/statebank five-role engine
  role equivalence: PASS
  original engine vs statebank engine: PASS

physical:
  5/5 role GDS/LEF hardened
  role LEFs exported
  five-role parent OpenLane flow completed with --openlane-memory 64g
  parent GDS:
    runs/halfcheetah_v5_engine_local_q4_10_flow/role_macro_composition/engine_parent/runs/halfcheetah_fixed_g_h128_roles_flatten_mem64_role_macro_parent/results/signoff/halfcheetah_v5_engine_local_q4_10_statebank.klayout.gds

signoff snapshot:
  TritonRoute violations: 0
  Short/MetSpc/OffGrid/MinHole/Other violations: 0
  WNS/TNS: 0.0 / 0.0
  remaining antenna: 10 pin / 5 net

lesson:
  h128 role macros need the higher parent Docker memory cap.
  statebank role OpenLane needed --openlane-flatten-statebank because the
  non-flattened encoder produced malformed Yosys output.
```

## CartPole + Reacher Role-Macro Hardware Locks

```text
date: 2026-08-31

CartPole h8:
  artifact: runs/cartpole_online_ops/cartpole_online_ops.npz
  RTL/statebank equivalence: PASS
  5/5 role GDS/LEF hardened
  parent GDS PASS:
    runs/cartpole_h8_role_macro_lock/role_macro_composition/engine_parent/runs/cartpole_h8_role_macro_dens20_role_macro_parent/results/signoff/cartpole_engine_local_q4_10_statebank.klayout.gds
  routing/timing:
    TritonRoute violations: 0
    Short/MetSpc/OffGrid/MinHole/Other violations: 0
    WNS/TNS: 0.0 / 0.0
  remaining antenna: 22 pin / 15 net
  note: first OpenLane attempt needed higher placement density; dens20 passed.

Reacher h64:
  artifact: runs/reacher_fixed_g_h64_online_ops/reacher_fixed_g_h64_online_ops.npz
  RTL/statebank equivalence: PASS
  5/5 role GDS/LEF hardened
  parent GDS PASS:
    runs/reacher_h64_role_macro_lock/role_macro_composition/engine_parent/runs/reacher_h64_role_macro_role_macro_parent/results/signoff/reacher_v5_engine_local_q4_10_statebank.klayout.gds
  routing/timing:
    TritonRoute violations: 0
    Short/MetSpc/OffGrid/MinHole/Other violations: 0
    WNS/TNS: 0.0 / 0.0
  remaining antenna: 14 pin / 12 net
```

## Humanoid H256 Sliced Statebank RTL

```text
date: 2026-09-01
artifact:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz

new generated RTL path:
  original role RTL
  -> sliced statebank role RTL using 16-neuron reusable statebank slices
  -> sliced five-role engine wrapper

verification:
  CartPole h8 sliced-statebank smoke: PASS
  Humanoid h256 individual role equivalence: PASS
  Humanoid h256 full five-role engine equivalence: PASS

meaning:
  The state storage/update part can be split into reusable 16-neuron slices
  without changing RTL behavior.

next physical step:
  Use the already hardened pc_state_bank_slice16_q4_10 GDS/LEF as a hard
  macro inside layer/role wrappers, then compose the five-role Humanoid parent.
```

## Humanoid H256 Hybrid Policy Role Macro Probe

```text
date: 2026-09-01

goal:
  avoid h256 role synthesis/routing blowup by using both macro types:
  hardened pair-compute macros + reusable statebank slice macro.

policy pair macros:
  p0/p1/p2 GDS/LEF hardened: PASS

pair-only policy role parent:
  timed out in synthesis after 20 min.
  lesson: pair macros alone leave too much state/parameter mux logic in parent.

hybrid policy role parent:
  statebank slice16 macro + pair p0/p1/p2 macros
  OpenLane flow completed: PASS
  GDS:
    runs/humanoid_h256_pair_macro_policy_openlane/hybrid_macro_roles/humanoid_v5_engine_local_q4_10_policy_statebank_slice16_phys/runs/humanoid_h256_pair_macro_policy_policy_hybrid_macro_role/results/signoff/humanoid_v5_engine_local_q4_10_policy_statebank_slice16_phys.klayout.gds

signoff snapshot:
  TritonRoute violations: 6
  WNS/TNS: 0.0 / 0.0
  antenna: 4003 pin / 3430 net
  max slew/fanout warnings remain

lesson:
  hybrid macroization is the right physical direction for Humanoid h256.
  next: clean routing/antenna, then repeat hybrid role flow for all five roles.
```

## Humanoid H256 Hybrid Role Macro Status

```text
date: 2026-09-01
artifact:
  runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz

role macro status:
  encoder:    OpenLane PASS, TritonRoute violations 0, WNS/TNS 0.0/0.0
  transition: OpenLane PASS, TritonRoute violations 0, WNS/TNS 0.0/0.0
  decoder:    OpenLane PASS, TritonRoute violations 0, WNS/TNS 0.0/0.0
  policy:     OpenLane PASS, TritonRoute violations 0, WNS/TNS 0.0/0.0
  value:      OpenLane PASS, TritonRoute violations 0, WNS/TNS 0.0/0.0

role composition fixes:
  role macro discovery now prefers hardened *_statebank_slice16_phys artifacts
  parent RTL now instantiates the actual hardened role macro module names
  role LEF export now simplifies OBS geometry for parent routing
  parent OpenLane uses lightweight placement for the mostly-macro wrapper

parent status:
  5/5 role LEFs exported
  parent synthesis/floorplan/macro placement/CTS/global route reached
  detailed parent route is not clean yet

current blocker:
  Humanoid h256 parent detailed routing still produces very high violation
  counts with the current five huge role macro placement/guide setup.

do not overclaim:
  Humanoid h256 has 5 route-clean role GDS/LEF macros.
  Humanoid h256 final five-role parent GDS is not locked yet.
```

## Humanoid H256 Parent Serial-Policy Routing Probe

```text
date: 2026-09-01

change:
  policy role parent interface changed from wide final_x_flat_q_o to serial
  readout:
    action_read_index_i -> action_value_q_o

policy role result:
  OpenLane PASS
  TritonRoute violations: 0
  WNS/TNS: 0.0 / 0.0
  remaining: antenna warnings and max fanout warning

parent attempts:
  baseline serial-policy parent:
    reached global route
    failed/killed during antenna diode repair

  serial-policy parent, antenna repair off:
    reached detailed route
    first detailed-route marker: 48659 violations at 10%
    stopped; too high to wait out

  3mm parent channels, GRT adjustment 0, antenna repair off:
    global route still overflowed on met4
    detailed route improved but still high:
      22624 violations at 10%
    stopped; still structural routing pressure

  12mm parent channels:
    killed during detailed placement
    too large/heavy for this OpenLane setup

lesson:
  serializing policy readout helps and should be preserved.
  spacing/router knobs alone do not lock the Humanoid h256 five-role parent.
  next fix should target role macro pin/LEF abstracts or further parent
  protocol narrowing before rerunning long parent routes.
```

## Humanoid H256 Parent Routing Attempts

```text
date: 2026-09-02

preserve:
  serialized role-access parent
  policy LEF pin pruning fix
  bottom-row FS macro orientation

attempts:
  serialized role access, 3mm channels:
    global route overflow: 96898
    detailed route: 19324 violations at 10%
    stopped

  value-only narrowed parent:
    global route overflow: 156804
    worse than serialized role access

  one-row placement:
    global route overflow: 331990
    worse than two-row placement

  4mm two-row channels:
    killed during detailed placement

  wider macro LEF routing ring:
    global route overflow: 85288
    detailed route: 16728 violations at 10%, 48830 at 20%
    best global-route result, but detailed route did not converge

  breakout/direct role pins:
    max net degree improved to 6
    global routing stalled in overflow removal
    stopped

  west-side role input pin order, policy role probe:
    pair macros p0/p1/p2 routed
    policy role global route overflow: 0
    detailed route climbed to 7604 violations by 80% of first pass
    stopped; not a good direction

current best direction:
  keep serialized role-access parent
  keep wider role LEF abstract
  next fix should target cleaner role macro pin abstracts/pin access, not just
  moving all role inputs to the west side.
```

## Humanoid H256 Role-Local Parent Routing

```text
date: 2026-09-02

preserve:
  role-local parent interface
    each role has its own narrow load/read/tick pins
    old shared role_sel_i parent bus is removed
  parent LEF pruning
    only value exposes final_x_flat_q_o
  parent LEF top-layer routing abstract
    li1/met1/met2/met3 blocked over role macros
    met4/met5 left open for parent routing
  parent CTS disabled
    clock tree dropped from 101 routed clock nets to 1 clock net
  widened parent abstract pins
    skinny boundary pins expanded for parent pin access
  pin-inset retry
    widened boundary pins were moved 1um inside the parent LEF abstract

best result:
  run: runs/humanoid_h256_rolelocal_topmetal_role_parent
  parent synthesis/floorplan/macro placement: PASS
  detailed placement: PASS
  global routing: PASS
    overflow: 0
    routed nets: 380
    max net degree: 6
    blockages: 0
  pin-inset retry:
    run: runs/humanoid_h256_rolelocal_pininset_role_parent
    global routing: PASS
    overflow: 0
    routed nets: 380
    detailed routing: same TritonRoute crash
  latest-image retry:
    run: runs/humanoid_h256_rolelocal_latest_role_parent
    image: ghcr.io/the-openroad-project/openlane:latest
    actual OpenLane: v1.0.2 ff5509f65b17bfa4068d5336495ab1718987ff69
    global routing: PASS
    overflow: 0
    routed nets: 380
    detailed routing: same TritonRoute crash

remaining blocker:
  pinned OpenLane TritonRoute detailed routing crashes before DRC:
    Wrong number of arguments :utl::warn tool id msg argument 2
  This is not a normal congestion failure. No detailed-route DRC is emitted.

do not overclaim:
  pinned OpenLane full-flow final detailed-routed parent GDS is not locked.
```

## Humanoid H256 Direct ORFS Parent Route

```text
date: 2026-09-02

input:
  same Humanoid h256 role-local parent
  same 5 hardened role macros
  same clean global-route DEF/guide from pinned OpenLane

tool workaround:
  detailed route was run directly with openroad/orfs:latest
  OpenROAD version: 26Q3-1860-g0b54bb3203
  direct route reads:
    tmp/merged.nom.lef
    tmp/routing/11-global.def
    tmp/routing/11-global.guide

result:
  detailed routing: PASS
  detailed-route DRC file: empty
  final detailed-route violations: 0
  routed DEF:
    runs/humanoid_h256_rolelocal_droute_novrb_role_parent/role_macro_composition/engine_parent/runs/humanoid_h256_rolelocal_droute_novrb_role_macro_parent/tmp/routing/direct_orfs.def
  streamed GDS:
    runs/humanoid_h256_rolelocal_droute_novrb_role_parent/role_macro_composition/engine_parent/runs/humanoid_h256_rolelocal_droute_novrb_role_macro_parent/results/signoff/humanoid_v5_engine_local_q4_10.direct_orfs.klayout.gds

status:
  Humanoid h256 role-macro parent GDS exists.
  main_flow.py now supports --orfs-direct-droute-parent to run this workaround
  after parent global routing and stream out the final GDS.
```
