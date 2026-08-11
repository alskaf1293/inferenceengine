# PC Local-Neighbor Macro Chain Q4.10

Parent-shell experiments for reusing the frozen local-neighbor layer-pair macro:

```text
artifacts/hardened/pc_local_neighbor_8x8_degree4_seq_q4_10/
```

The first smoke target instantiates two fixed `8->8 degree4` sequenced macros
side by side. This checks whether the frozen macro package can be reused by a
parent without re-synthesizing or re-routing the macro internals.

This is a physical modularity probe, not the final multi-layer scheduler yet.
The macro outputs are exposed independently so parent routing can be tested with
minimal extra glue logic.

## Two-Macro Smoke Result

Run:

```text
RUN_TAG=pc_local_neighbor_2macro_smoke_route
```

Result:

```text
flow status: completed
macro instances: 2
parent synthesized cells: 8
TritonRoute DRT violations: 0
parent antenna: 6 pin / 4 net violations
die area: 11.84 mm^2
wire length: 697877 um
vias: 2670
```

Generated GDS:

```text
physical/experimental/openlane/pc_local_neighbor_macro_chain_q4_10/runs/pc_local_neighbor_2macro_smoke_route/results/signoff/pc_local_neighbor_2macro_smoke.klayout.gds
```

This proves the frozen `8->8 degree4` macro can be instantiated more than once
in a parent shell and detailed-routed with DRT 0 without reopening the child
macro internals. Antenna cleanup remains separate.

## Two-Macro Direct Parent Antenna-Clean Result

Run:

```text
RUN_TAG=pc_local_neighbor_2macro_smoke_direct_nocts_ant
```

Result:

```text
flow status: completed
macro instances: 2
parent synthesized cells: 4
TritonRoute DRT violations: 0
parent antenna: 0 pin / 0 net violations
die area: 11.84 mm^2
wire length: 696534 um
vias: 2578
```

Generated GDS:

```text
physical/experimental/openlane/pc_local_neighbor_macro_chain_q4_10/runs/pc_local_neighbor_2macro_smoke_direct_nocts_ant/results/signoff/pc_local_neighbor_2macro_smoke.klayout.gds
```

What changed versus the original smoke:

```text
load_x_0_i drives macro 0 directly
load_x_1_i drives macro 1 directly
no parent load_x_i/load_macro_i selector gates
RUN_CTS=false because the parent wrapper has no internal sequential cells
GRT_REPAIR_ANTENNAS=true
DIODE_ON_PORTS=none
RUN_HEURISTIC_DIODE_INSERTION=false
```

Why this matters:

```text
The previous antenna violations were parent-wrapper artifacts:
  synthesized selector logic on load_x_i/load_macro_i
  a parent clock-tree input buffer

The direct parent removes those antenna-prone glue gates instead of trying to
repair them after routing. This is the preferred parent-shell pattern for
stitching frozen local-neighbor macros.

## Frozen Two-Macro Package

Package:

```text
artifacts/hardened/pc_local_neighbor_2macro_direct_q4_10/
```

The package keeps the hardened cell name from the OpenLane run:

```text
pc_local_neighbor_2macro_smoke
```

The final package removes the remaining parent constants:

```text
load_x_0_i drives macro 0 directly
load_x_1_i drives macro 1 directly
load_network_i is a real parent input
no selector gates
no constant-tie conb cells
RUN_CTS=false
```

Physical-valid full-signoff run:

```text
RUN_TAG=pc_local_neighbor_2macro_smoke_direct_noconb_fullsignoff
flow status: completed
parent synthesized cells: 2
TritonRoute DRT violations: 0
Magic DRC violations: 0
antenna: 0 pin / 0 net
LVS: tap/decap representation mismatch remains
```

Connectivity LVS isolation run:

```text
RUN_TAG=pc_local_neighbor_2macro_smoke_direct_noconb_lvs_label_iso
LVS total errors: 0
devices: 2 vs 2
nets: 410 vs 410
```

Interpretation:

```text
Use the fullsignoff run as the physical GDS/LEF source.
Use the isolated LVS run as the parent macro-connectivity proof.
The remaining fullsignoff LVS mismatch is physical filler/tap/decap bookkeeping,
not a mismatch in the two PC macro instances or parent signal wiring.
```
```
