# PC K8 Layer Chain Q4.10

Canonical arbitrary-depth parent flow for the frozen packet16 K8 Q4.10 PC layer
macro.

## Baseline Preservation Rule

Do not delete, rewrite, or silently mutate this working K8 chain flow when
exploring local-neighbor wiring. This directory is the current routed baseline:

- arbitrary layer count is generated with `LAYERS=N`;
- the repeated K8 packet layer macro is treated as a frozen hard block;
- DRT, antenna, Magic DRC, and parent-signal LVS have clean checkpoints for the
  accepted layer-chain contract;
- the five-network inference-engine body reuses this chain macro.

Local-neighbor PC wiring is a new architecture branch. It should be generated
beside this baseline, compared against it, and only promoted after Python
dynamics, RTL behavior, and physical routing evidence agree.

This replaces the one-off pair/three/four-layer hardening path with one repeated
contract:

```text
K8_LAYER_MACRO -> channel -> K8_LAYER_MACRO -> channel -> ...
```

The generated parent turns parent PDN rails/macros-grid off by default. That is
intentional: the previous four-layer DRC blowup came from parent low-metal
followpin geometry being visible through hard macro interiors in full-GDS
checking. This flow starts from the safer contract where the parent shell does
not smear M1 rails through macro bodies.

## Generate Only

```sh
LAYERS=4 DRY_RUN=1 \
physical/experimental/openlane/pc_k8_layer_chain_q4_10/scripts/run_openlane.sh
```

## Route Probe

```sh
LAYERS=4 \
WORK_DIR=/tmp/ol_pc_k8_layer_chain_q4_10_l4 \
RUN_TAG=pc_k8_layer_chain_q4_10_l4_routeonly \
physical/experimental/openlane/pc_k8_layer_chain_q4_10/scripts/run_openlane.sh
```

## Parent-Signal Full Signoff

Use this for the modular chain signoff gate:

```sh
LAYERS=4 \
OMIT_SUPPLY_PORTS=1 \
INCLUDE_MACRO_GDS=1 \
RUN_MAGIC=1 \
RUN_MAGIC_DRC=1 \
RUN_LVS=1 \
RUN_PARENT_SIGNAL_LVS=1 \
DRT_OPT_ITERS=24 \
WORK_DIR=/tmp/ol_pc_k8_layer_chain_q4_10_l4_fullsignoff_contract \
RUN_TAG=pc_k8_layer_chain_q4_10_l4_fullsignoff_contract \
physical/experimental/openlane/pc_k8_layer_chain_q4_10/scripts/run_openlane.sh
```

This does two LVS checks:

- OpenLane's normal Magic/netgen LVS, for the standard signoff report.
- `parent_signal_lvs`, which strips only the intentionally-unused top-level
  supply pins from copied SPICE/Verilog netlists and reruns netgen. This is the
  accepted LVS check for the modular parent signal contract when child macro
  supply pins are blackboxed out of the parent interface.

## Current Route Evidence

Known useful contract:

- `PARENT_LEF_MODE=synthetic`
- `PIN_LAYER=met5`
- `SPACING_X=500`
- parent PDN/fill/tap/decap off
- macro GDS omitted for fast route probes, included only for stream/signoff probes

This fixed the old parent pin-access stall:

```text
Complete pin access
#macroNoAp = 0
```

and it also avoids the previous full-GDS M1 blowup by keeping parent `li1/met1`
routing at zero:

```text
Total wire length on LAYER li1 = 0
Total wire length on LAYER met1 = 0
```

Rejected probes:

- source/signoff LEF in the parent: stalls around macro pin access.
- `SPACING_X=1000`: worse DRT convergence than the 500um channel.
- `PIN_LAYER=met4`: pin access succeeds, but first DRT pass is much worse than
  the `met5` baseline.

Accepted route sweep checkpoints:

All use the same command family:
`DRT_OPT_ITERS=24 INCLUDE_MACRO_GDS=1`.

| Layers | Run suffix | DRT | Antenna | Parent li1/met1 |
| --- | --- | --- | --- | --- |
| 2 | `l2_synthlef_met5_gds_route` | 0 | 0/0 | 0/0 |
| 3 | `l3_synthlef_met5_gds_route` | 0 | 0/0 | 0/0 |
| 4 | `l4_synthlef_met5_gds_route` | 0 | 0/0 | 0/0 |
| 5 | `l5_synthlef_met5_gds_route` | 0 | 0/0 | 0/0 |

Example GDS outputs:

- `/tmp/ol_pc_k8_layer_chain_q4_10_l4_synthlef_met5_gds/runs/pc_k8_layer_chain_q4_10_l4_synthlef_met5_gds_route/results/signoff/pc_k8_layer_chain4_q4_10.klayout.gds`
- `/tmp/ol_pc_k8_layer_chain_q4_10_l5_synthlef_met5_gds/runs/pc_k8_layer_chain_q4_10_l5_synthlef_met5_gds_route/results/signoff/pc_k8_layer_chain5_q4_10.klayout.gds`

This is the first accepted arbitrary-depth chain contract: layer count changes
come from `LAYERS=N`, with no pair/three/four-layer special casing.

Full parent-signal signoff checkpoints:

| Layers | Run tag | DRT | Magic DRC | Antenna | Parent-signal LVS |
| --- | --- | --- | --- | --- | --- |
| 2 | `pc_k8_layer_chain_q4_10_l2_fullsignoff_omit_macro_supply` | 0 | 0 | 0/0 | clean |
| 3 | `pc_k8_layer_chain_q4_10_l3_fullsignoff_omit_macro_supply` | 0 | 0 | 0/0 | clean |
| 4 | `pc_k8_layer_chain_q4_10_l4_fullsignoff_contract` | 0 | 0 | 0/0 | clean |

Remaining caveat:

- `OMIT_SUPPLY_PORTS=1` is a parent signal-contract mode. It proves the repeated
  layer-to-layer packet/control connectivity while treating each K8 macro as a
  hard blackbox. Chip-level macro power hookup remains a separate integration
  contract for the final top-level chip wrapper.

## Sweep Goal

The signoff contract is not accepted until the same generator/settings pass:

```text
LAYERS=2
LAYERS=3
LAYERS=4
LAYERS=5
```

without manual per-layer special casing.

## Local-Neighbor Reform Branch

The next density/scaling branch is a geometric local-neighbor PC graph. The
PC equations are unchanged, but the edge set is constrained so neuron `i` in one
layer connects only to a centered local window in the adjacent layers.

Current Python evidence from `02_scripts/tapeout/artifact_replay.py`:

| Local degree | CartPole value/policy Q4.10 artifact replay |
| ---: | --- |
| 1 | fail |
| 2 | fail |
| 4 | pass |
| 8 | pass |

So the first local-neighbor physical target should use `LOCAL_DEGREE=4`, not a
narrower window.

The local-neighbor branch must preserve:

- Q4.10 arithmetic;
- independent parallel PC neuron/layer updates;
- mutable local state and parameter update paths;
- no shared arithmetic/MAC serialization;
- geometric placement where graph-near neurons are physically near neurons.

The branch starts by generating an explicit topology manifest:

```sh
physical/experimental/openlane/pc_k8_layer_chain_q4_10/scripts/generate_local_neighbor_topology.py \
  --widths 8,8,8,8 \
  --degree 4 \
  --networks 5 \
  --out-json runs/local_neighbor_k8_chain4_degree4_topology.json \
  --out-md runs/local_neighbor_k8_chain4_degree4_topology.md
```

That manifest is the contract for the later local-neighbor RTL and GDS flow.
The existing K8 chain GDS remains the baseline proof-of-existence while this
new branch is developed.
