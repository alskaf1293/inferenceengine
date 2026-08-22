# PC Local-Neighbor Q4.10

Route-first OpenLane flow for the main local-neighbor predictive-coding RTL
path.

Shortest story:

```text
.npz artifact
  -> local topology manifest
  -> generated local RTL
  -> Verilator equivalence
  -> this OpenLane flow
  -> GDS
```

## First Physical Target

The first target is deliberately small:

```text
NETWORKS=1
WIDTHS=8,8,8,8
LOCAL_DEGREE=4
ACT_KIND=1
```

That gives:

```text
32 logical PC neurons
114 active local-neighbor edges per network
192 possible adjacent-layer edges per network
0.59375 edge density
```

The graph is wired like a layer-adjacent neural network: only neighboring
layer-pair local windows are connected. Internal `x_state`, `eps`, `weight`, and
`bias` arrays are not exported as top-level pins. The final layer `x_state`
vector is exported as the neural-network output, so synthesis must preserve the
actual PC computation cone.

## Route-First Lessons Applied

Use the previous OpenLane lessons selectively:

- start with one network, not the five-network body;
- no debug/trace ports;
- no giant state/weight export;
- final-layer neural output pins only;
- no hard-macro parent pin-access problem in this first flat target;
- roomy die and low placement density;
- no fill/signoff on the first route probe;
- no antenna work until DRT is clean;
- preserve `SYNTH_SHARE_RESOURCES=false`.

Unlike the K8-chain parent, this target is flat standard-cell RTL, so normal
standard-cell PDN/tap behavior remains enabled for the first route probe.

## Generate Only

```sh
DRY_RUN=1 \
02_scripts/physical/openlane/pc_local_neighbor_q4_10/run_openlane.sh
```

To use a manifest that was generated from a Python artifact:

```sh
DRY_RUN=1 \
TOPOLOGY_JSON=runs/cartpole_online_ops/cartpole_policy_local_topology.json \
02_scripts/physical/openlane/pc_local_neighbor_q4_10/run_openlane.sh
```

## Current Wrapper-Proven Result

Run:

```sh
python3 02_scripts/run_local_flow.py \
  --run-openlane \
  --openlane-work-dir /tmp/ol_cartpole_policy_local_q4_10_flow \
  --openlane-run-tag cartpole_policy_local_flow_route
```

Result:

```text
flow_status: flow completed
tritonRoute_violations: 0
synth_cell_count: 362959
total_runtime: 0h57m19s0ms
Peak_Memory_Usage_MB: 11382.18
```

GDS:

```text
/tmp/ol_cartpole_policy_local_q4_10_flow/runs/cartpole_policy_local_flow_route/results/signoff/cartpole_policy_local_q4_10.klayout.gds
```

Known caveats:

```text
max slew violations remain
pin_antenna_violations: 9108
net_antenna_violations: 6079
```

## First Route Probe

```sh
NETWORKS=1 \
WIDTHS=8,8,8,8 \
LOCAL_DEGREE=4 \
ACT_KIND=1 \
CPUS=4 \
MEMORY=16g \
DRT_OPT_ITERS=8 \
RTL_STYLE=structural \
WORK_DIR=/tmp/ol_pc_local_neighbor_k8_chain4_degree4_n1_q4_10 \
RUN_TAG=pc_local_neighbor_k8_chain4_degree4_n1_q4_10_route \
02_scripts/physical/openlane/pc_local_neighbor_q4_10/run_openlane.sh
```

First acceptance gate:

```text
synthesis completes
global route overflow is sane
TritonRoute DRT violations reach 0
```

DRC/LVS/antenna are later gates after basic route feasibility.

## First Physical Probe Result

The initial generic physical probe exposed no real neural output and was optimized by
Yosys to a dummy 68-cell design. That result is invalid.

After adding `final_x_flat_q_o` as the final-layer neural output, the corrected
generic `NETWORKS=1`, `WIDTHS=8,8,8,8`, `LOCAL_DEGREE=4` run reached synthesis
and extracted:

```text
758122 pre-ABC gates
760669 wires
2545 ABC inputs
2526 ABC outputs
736165 mapped cells after ABC
```

The run was intentionally stopped after synthesis scale became clear, before
placement/routing. Do not rerun this exact flat no-sharing generic RTL as a long
route job unless the goal is specifically to measure how bad the flat
implementation is. The result says the topology is right, but the flat generic
implementation style is still too large for the first physical route target.

The next physical target is `RTL_STYLE=structural`, which bakes the local graph
into constant-index PC equations instead of synthesizing runtime `EDGES[...]`
and `EDGE_COUNTS` selectors.

Structural synthesis was tried on the same first target. It preserves the PC
dynamics in Python-vs-RTL tests, but the synthesis scale barely improves:

```text
generic corrected pre-ABC gates:    758122
structural constant-index gates:    744940
improvement:                        about 1.7%
```

Conclusion: the dynamic topology selectors were not the main physical wall. The
main wall is the fully parallel mutable Q4.10 arithmetic itself: prediction,
back-sum, state update, and learning update logic are all visible in one
combinational tick.

## Smaller Diagnostic Ladder

Two smaller structural probes were generated and checked against the Python
Q4.10 PC reference:

```text
4->1->4 degree4 structural:
  logical neurons: 9
  active edges: 8
  Python-vs-RTL inference equivalence: PASS
  synthesis cells: 88939
  synthesis cell area: 687396.768001 um^2
  placement result: failed at GPL because the 1200x1000 um die was too small

8->8 degree4 structural:
  logical neurons: 16
  active edges: 38
  Python-vs-RTL inference equivalence: PASS
  pre-ABC gates: 269119
  mapped cells before final area report: 264269
  run stopped before placement/routing
```

This isolates the blowup: even the smallest meaningful mutable PC diagnostic is
large. The scaling is coming from per-edge and per-neuron Q4.10 arithmetic, not
from full-network wiring alone.

### Learning-Path Split

The `4->1->4 degree4` diagnostic was rerun with learning hardware selectively
removed:

```text
full learning:
  cells: 88939
  area: 687396.768001 um^2
  placement suggested density in 1200x1000 um die: 0.81

bias-only learning:
  cells: 40150
  area: 310188.745600 um^2
  placement suggested density in 1200x1000 um die: 0.37

no learning hardware:
  cells: 23572
  area: 181290.121600 um^2
  placement suggested density in 1200x1000 um die: 0.22
```

Diagnosis: weight-learning hardware is the largest extra cost. The inference
path is still nontrivial, but full mutable weight updates add roughly 3.8x over
the no-learning diagnostic for this tiny topology.

## Sequenced Local-Neighbor RTL

The old working Q4.10 PC neurons did learn, but they did it through a
phase-scheduled state machine. They reused one bounded Q4.10 multiply datapath
across prediction, error, back-vector, weight update, and state update phases.

The local-neighbor branch now has the same implementation option:

```sh
RTL_STYLE=sequential
LEARN_MODE=full
```

This keeps the local-neighbor topology and the mutable PC equations, but it does
not emit every edge prediction/back/weight-update multiply as parallel hardware
in one combinational tick. Instead, one PC tick runs over multiple clock cycles
and raises `tick_o` when the tick is complete.

Validated so far:

```text
4->1->4 degree4 sequential:
  logical neurons: 9
  active edges: 8
  inference-only Python-vs-RTL equivalence: PASS, 3 ticks
  learning-enabled Python-vs-RTL equivalence: PASS, 3 ticks
  OpenLane prepare/sv2v/lowered-config dry run: PASS

8->8 degree4 sequential:
  logical neurons: 16
  active edges: 38
  learning-enabled Python-vs-RTL equivalence: PASS, 3 ticks
  OpenLane prepare/sv2v/lowered-config dry run: PASS
  direct sky130 Yosys estimate: 9807 cells, 87860.515200 um^2
  OpenLane route-first probe: flow completed, DRT 0
  route-first antenna: 133 pin / 127 net violations

8->8->8->8 degree4 sequential:
  logical neurons: 32
  active edges: 114
  learning-enabled Python-vs-RTL equivalence: PASS, 3 ticks
  OpenLane prepare/sv2v/lowered-config dry run: PASS
  direct sky130 Yosys estimate: 20225 cells, 184583.280000 um^2
  OpenLane route-first probe: flow completed, DRT 0
  route-first antenna: 496 pin / 401 net violations
```

The equivalence testbench now waits for `tick_o`, so it supports both one-cycle
parallel RTL and multi-cycle sequenced RTL without adding physical debug pins.

Important tradeoff:

```text
parallel structural RTL:
  more spatial parallelism
  huge area from all edge arithmetic being live at once

sequential RTL:
  same PC equations and mutable weights
  lower arithmetic area pressure
  more cycles per PC tick
```

Route-first OpenLane probes above use `GRT_REPAIR_ANTENNAS=false`,
`RUN_HEURISTIC_DIODE_INSERTION=false`, and no Magic/LVS. They answer the
physical feasibility question first: can the sequenced local-neighbor designs
place and detailed-route without DRT violations? For the tested fixed-degree
shapes, yes. Antenna cleanup remains a separate signoff step.
