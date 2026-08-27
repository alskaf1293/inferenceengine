# Experiment Results Ledger

This file preserves the useful outcome history before local `runs/` artifacts
are purged. Raw checkpoints, CSVs, GIFs, and OpenLane run folders are not source
of truth.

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
CartPole/Pendulum/MountainCar/Acrobot/LunarLander/Reacher artifacts
-> five-role local PC RTL
-> full-engine Verilator equivalence PASS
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

## Do Not Overclaim

```text
Do not call fixed-G extraction "from-scratch Algorithm 1."
Do not claim strict reward-only batch1/memory1 solves all tasks.
Do not claim Humanoid policy-adaptive recovery.
Do not use raw artifact fitting as behavioral solve evidence.
```
