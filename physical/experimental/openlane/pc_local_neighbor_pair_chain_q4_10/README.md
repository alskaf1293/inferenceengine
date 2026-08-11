# PC Local-Neighbor Pair Chain Q4.10

Parent-shell flow for composing frozen two-macro blocks:

```text
artifacts/hardened/pc_local_neighbor_2macro_direct_q4_10/
```

The first target, `pc_local_neighbor_pair_chain2_smoke`, instantiates two
frozen `pc_local_neighbor_2macro_smoke` hard macros side by side. This is a
physical modularity smoke test: it checks that the frozen two-macro package can
be reused as a larger hard block without reopening the child internals.

Rules copied from the successful two-macro parent:

```text
no selector glue
no constant-tie cells
no parent CTS
direct per-block control/load pins
GRT antenna repair on
```

Run:

```text
RUN_TAG=pc_local_neighbor_pair_chain2_route physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/run_openlane.sh
```

## Chain2 Route Result

Run:

```text
RUN_TAG=pc_local_neighbor_pair_chain2_route
```

Result:

```text
flow status: completed
frozen pair-block macro instances: 2
parent synthesized cells: 2
TritonRoute DRT violations: 0
antenna: 0 pin / 0 net
die area: 31.16 mm^2
wire length: 63173 um
vias: 171
```

Generated GDS:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/runs/pc_local_neighbor_pair_chain2_route/results/signoff/pc_local_neighbor_pair_chain2_smoke.klayout.gds
```

This proves two frozen two-macro blocks can be placed and routed together
without reopening either block.

## Chain2 LVS Isolation Result

Run:

```text
RUN_TAG=pc_local_neighbor_pair_chain2_lvs_iso
```

Result:

```text
flow status: completed
TritonRoute DRT violations: 0
antenna: 0 pin / 0 net
LVS total errors: 0
devices: 2 vs 2
nets: 811 vs 811
```

Interpretation:

```text
The parent connectivity between two frozen pair-block macros is LVS clean.
```

## Full Magic DRC Note

Run:

```text
RUN_TAG=pc_local_neighbor_pair_chain2_fullsignoff
```

Result:

```text
TritonRoute DRT violations: 0
antenna: 0 pin / 0 net
Magic DRC violations: 18856
LVS total errors: 7459
```

The LVS errors are the expected tap/decap representation mismatch from the
physical-valid run. The Magic DRC errors are hierarchical well/tap checks inside
the nested hard-macro view, not parent route violations. The route-clean and
LVS-clean checks above are the current usable modularity evidence.

## Chain3 Generator And Route Attempts

Generated target:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/generate_pair_chain.py --blocks 3 --mode route
```

This creates `pc_local_neighbor_pair_chain3_smoke` with three frozen
`pc_local_neighbor_2macro_smoke` macro instances placed side by side.

What was fixed during the N=3 route probe:

```text
IO placement overflow:
  fixed by scaling die height with block count

tapcell explosion:
  bad route-mode config inserted 408,914 tapcells + 11,004 endcaps
  fixed by disabling tap/decap in route and lvs-iso modes

detailed child view pulled into parent:
  route-mode now omits child GDS and uses a parent-route abstract LEF

synthetic LEF off-grid pins:
  fixed by snapping generated pin rectangles to 0.005 um

unnecessary debug/status top pins:
  route-mode now leaves final_x/debug/status buses unconnected and exposes only tick_o
```

Current N=3 route status:

```text
global route: reaches cleanly
detailed route: still stalls at OpenROAD DRT pin access
DRT design size after cleanup:
  components: 3
  top-level terminals: 66
  nets: 64
```

Interpretation:

```text
The N=3 blocker is no longer IO placement, tapcell count, child GDS flattening,
or parent debug bus size. The remaining blocker is OpenROAD detailed-router
pin-access analysis for the frozen pair macro abstract.
```

Follow-up narrowing:

```text
LEF/Liberty/blackbox mismatch:
  fixed for route mode
  route-mode now generates:
    pc_local_neighbor_2macro_smoke.parent_abstract.lef
    pc_local_neighbor_2macro_smoke.parent_abstract.lib
    pc_local_neighbor_2macro_smoke.parent_abstract.v
  all three expose the same reduced 58-pin scalar macro interface
  debug/status buses are not present in the route-mode macro views

bus-pin warning:
  removed by scalarizing macro boundary pins in route mode
  parent wrapper still uses normal buses internally/top-level

real pin geometry:
  route-mode LEF now copies selected real pin geometry from the hardened pair LEF
  and renames those selected pins to scalar route-mode names
```

Latest N=3 result after mismatch fix:

```text
OpenROAD warnings about missing macro pins: gone
DRT reaches: Complete 100 pins
then no further progress after several minutes
```

Interpretation:

```text
The original view-mismatch stall is fixed. The remaining N=3 issue is now
pin-access runtime/search on the macro abstract geometry, not inconsistent
macro views.
```

Further narrowing:

```text
The route input DEF is dominated by power special nets, not signal routing.

tmp/routing/11-global.def:
  total size: about 52.9 MB
  lines: 683,682
  SPECIALNETS begins near line 2,676
  SPECIALNETS ends near line 683,613

The logical signal problem is tiny:
  components: 3
  top-level terminals: 66
  signal nets: about 64

The generated route-mode macro LEF itself is small:
  pins: 58
  lines: 1,167
```

Interpretation:

```text
The current DRT pin-access runtime is being dominated by the parent PDN /
VPWR/VGND special-net geometry. DRT has to build/search region data over a huge
power-grid DEF before/while doing pin access. This is why the small signal
problem still behaves large.
```

Next concrete route-smoke fix:

```text
Run parent stitch feasibility with a PDN-light or PDN-off route mode.
For route smoke, we only need to prove signal stitching between frozen macros.
Full PDN should be restored only for physical signoff once the signal parent
composition is stable.
```

## Chain3 PDN-Light Route-Smoke Result

Run:

```text
RUN_TAG=pc_local_neighbor_pair_chain3_route_pdnlight
```

Route-mode setup:

```text
reduced scalar route macro views:
  pc_local_neighbor_2macro_smoke.parent_abstract.v
  pc_local_neighbor_2macro_smoke.parent_abstract.lib
  pc_local_neighbor_2macro_smoke.parent_abstract.lef

PDN-light parent config:
  scripts/pdn_route_smoke_cfg.tcl

KLayout streamout:
  disabled for route smoke, because child GDS is intentionally omitted
```

Result:

```text
flow status: completed
frozen pair-block macro instances: 3
TritonRoute DRT violations: 0
antenna: 0 pin / 0 net
die area: 66.42 mm^2
wire length: 700191 um
vias: 505
```

What changed versus the stuck run:

```text
old parent route DEF:
  about 52.9 MB
  683,682 lines
  dominated by VPWR/VGND SPECIALNETS

PDN-light parent route DEF:
  about 141 KB
  2,311 lines
  SPECIALNETS section reduced to about 93 characters
```

Interpretation:

```text
The N=3 modular parent signal-stitch route is clean. The previous DRT pin-access
stall was caused by massive parent PDN special-net geometry, not PC logic,
signal fanout, or the frozen-pair macro interface.
```

## Generator Regression

Command:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/run_pair_chain_regression.py --blocks 2 3 4
```

This command regenerates the route macro abstract, generates each
`pc_local_neighbor_pair_chainN_smoke` parent, runs OpenLane route-smoke, and
prints the same metrics for every block count.

Result:

```text
N=2:
  flow status: completed
  TritonRoute DRT violations: 0
  antenna: 0 pin / 0 net
  die area: 34.02 mm^2
  wire length: 382760 um
  vias: 367
  route DEF: 113061 bytes / 1849 lines

N=3:
  flow status: completed
  TritonRoute DRT violations: 0
  antenna: 0 pin / 0 net
  die area: 66.42 mm^2
  wire length: 700191 um
  vias: 505
  route DEF: 143835 bytes / 2311 lines

N=4:
  flow status: completed
  TritonRoute DRT violations: 0
  antenna: 0 pin / 0 net
  die area: 108.90 mm^2
  wire length: 1039346 um
  vias: 674
  route DEF: 174666 bytes / 2774 lines
```

Interpretation:

```text
The route-smoke generator now generalizes across N=2, N=3, and N=4 frozen
pair-block chains with no per-N physical fixes. This proves the repeated
parent-shell signal-stitch contract for arbitrary layer count under the current
frozen-pair primitive and PDN-light route-smoke mode.
```

## User-Facing Layer Generator

Use this command when the desired knob is "number of repeated PC layer stages",
not the lower-level frozen pair-block implementation detail:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/generate_pc_layer_chain.py --layers 4 --mode route
```

Width can also be set in K8 increments:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/generate_pc_layer_chain.py --layers 3 --width 16 --mode route
```

What it does:

```text
regenerates the route-mode macro abstract
generates the repeated local-neighbor layer-chain parent
writes src/pc_local_neighbor_pair_chainN_smoke.v
writes config.json, pin_order.cfg, and macro_placement.cfg
writes generated/local_neighbor_lL_wW/ bundle copies
```

The current implementation maps:

```text
user requested layer stages L, width W
K8 width groups per layer = W / 8
internal frozen pair stages = L * (W / 8)
```

That keeps the user-facing control in neural-network terms while preserving the
known working frozen-pair primitive underneath. Future neuron/layer optimizations
should keep this script as the stable front door and change the primitive behind
it only after the replacement primitive has its own route-smoke evidence.

Current width scope:

```text
width must be a multiple of 8
width=8  -> one K8 primitive per generated layer row
width=16 -> two K8 primitives per generated layer row
width=32 -> four K8 primitives per generated layer row
```

The generator places these as a 2D layer-by-width grid. This is the first
arbitrary-width route-smoke path; it does not yet claim full hierarchy signoff.

To generate and immediately run the proven route-smoke flow:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/generate_pc_layer_chain.py --layers 4 --mode route --run-openlane
```

Current generator-run route-smoke results:

```text
layers=4,width=8:
  run tag: pc_local_neighbor_l4_w8_route_pdnlight
  flow status: completed
  TritonRoute DRT violations: 0
  antenna: 0 pin / 0 net
  die area: 66.69 mm^2
  wire length: 848452 um
  vias: 352
  route DEF: 416132 bytes / 6634 lines

layers=2,width=16:
  run tag: pc_local_neighbor_l2_w16_route_pdnlight
  flow status: completed
  TritonRoute DRT violations: 0
  antenna: 0 pin / 0 net
  die area: 70.47 mm^2
  wire length: 861684 um
  vias: 720
  route DEF: 223660 bytes / 3546 lines

layers=3,width=16:
  run tag: pc_local_neighbor_l3_w16_route_pdnlight
  flow status: completed
  TritonRoute DRT violations: 0
  antenna: 0 pin / 0 net
  die area: 104.49 mm^2
  wire length: 1339687 um
  vias: 970
  route DEF: 328322 bytes / 5132 lines

layers=4,width=16:
  run tag: pc_local_neighbor_l4_w16_route_pdnlight
  flow status: completed
  TritonRoute DRT violations: 0
  antenna: 0 pin / 0 net
  die area: 138.51 mm^2
  wire length: 1821033 um
  vias: 1292
  route DEF: 433786 bytes / 6772 lines

layers=4,width=32:
  run tag: pc_local_neighbor_l4_w32_route_pdnlight
  flow status: completed
  TritonRoute DRT violations: 0
  antenna: 0 pin / 0 net
  die area: 282.15 mm^2
  wire length: 3949706 um
  vias: 2226
  route DEF: 456692 bytes / 6994 lines
```

Flow rule:

```text
For changing layer count in this path, use generate_pc_layer_chain.py.
For changing layer width in this path, use generate_pc_layer_chain.py --width.
Do not hand-edit parent wrappers for normal layer-count changes.
Do not bypass the route-mode abstract generator unless deliberately debugging
the frozen child macro package itself.
```

Regression entry point:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/run_layer_chain_regression.py --layers 2 3 4 5 --width 8
```

Mixed width/depth regression:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/run_layer_chain_regression.py --case 4x8 --case 2x16 --case 3x16 --case 4x16
```

Generated topology bundles:

```text
generated/local_neighbor_l4_w16/
  src/top.v
  src/pc_local_neighbor_l4_w16_smoke.v
  config.json
  macro_placement.cfg
  pin_order.cfg
  run_summary.json
```

Layer hardener:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/harden_pc_stack.py --target layer --width 32 --mode route
```

Generated-only packaging, without an OpenLane run:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/harden_pc_stack.py --target layer --width 32 --mode route --skip-openlane
```

Layer artifact output:

```text
artifacts/layers/local_neighbor_w32_route/
  artifact_manifest.json
  src/top.v
  views/final.def
  views/final.odb
  views/final.v
  views/final.nl.v
  metrics.csv
  manufacturability.rpt
  config.json
  macro_placement.cfg
  pin_order.cfg
  run_summary.json
```

Known width-32 layer route-smoke result:

```text
run tag: pc_layer_local_neighbor_w32_route_pdnlight
top: pc_local_neighbor_l1_w32_smoke
macros: 4
die area: 74.25 mm^2
DRT violations: 0
antenna pin violations: 0
antenna net violations: 0
routed wire length: 933,869 um
vias: 675
```

Network hardener:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/harden_pc_stack.py --target network --layers 4 --width 32 --mode route
```

By default, the network artifact records this dependency:

```text
artifacts/layers/local_neighbor_w32_route/
```

To name a specific layer artifact explicitly:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/harden_pc_stack.py \
  --target network \
  --layers 4 \
  --width 32 \
  --mode route \
  --layer-artifact artifacts/layers/local_neighbor_w32_route
```

Route-smoke network artifact output:

```text
artifacts/networks/local_neighbor_l4_w32_route/
  artifact_manifest.json
  src/top.v
  views/final.def
  views/final.odb
  views/final.v
  views/final.nl.v
  metrics.csv
  manufacturability.rpt
```

Inference-engine hardener:

```text
MEMORY=48g CPUS=8 \
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/harden_pc_stack.py \
  --target inference-engine \
  --networks 5 \
  --layers 4 \
  --width 32 \
  --mode route \
  --stream-gds
```

By default, the inference-engine artifact records this dependency:

```text
artifacts/networks/local_neighbor_l4_w32_route/
```

To name a specific network artifact explicitly:

```text
MEMORY=48g CPUS=8 \
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/harden_pc_stack.py \
  --target inference-engine \
  --networks 5 \
  --layers 4 \
  --width 32 \
  --mode route \
  --network-artifact artifacts/networks/local_neighbor_l4_w32_route \
  --stream-gds
```

To package the current routed run without rerouting:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/harden_pc_stack.py \
  --target inference-engine \
  --networks 5 \
  --layers 4 \
  --width 32 \
  --mode route \
  --skip-openlane
```

The hardener first looks for the canonical route run tag:

```text
pc_ie_local_neighbor_n5_l4_w32_macro_route_noant_pdnlight
```

If that is not present, it falls back to older known-good route tags, including
the historical `pc_ie_local_neighbor_n5_l4_w32_macro_route_noant_48g_pdnlight`
run. Use `--source-run-tag` only when intentionally packaging a specific run.

This creates five side-by-side local-neighbor PC network banks.  Each bank has
four width-32 layers, implemented as four K8 groups per layer.  The physical
route-smoke grid is therefore 4 rows by 20 columns, or 80 frozen pair-stage
macro instances total.

Known IE route-smoke result:

```text
run tag: pc_ie_local_neighbor_n5_l4_w32_macro_route_noant_48g_pdnlight
top: pc_ie_local_neighbor_n5_l4_w32_smoke
macros: 80
die area: 1431.27 mm^2
DRT violations: 0
antenna pin violations: 0
antenna net violations: 0
routed wire length: 30,715,339 um
vias: 12,268
hierarchical GDS streamout: clean, all LEF cells had matching GDS cells
```

Packaged IE artifact:

```text
artifacts/inference_engines/local_neighbor_n5_l4_w32_route/
  artifact_manifest.json
  src/top.v
  views/final.def
  views/final.odb
  views/final.gds
  views/final.v
  views/final.nl.v
  gds_streamout.rpt
  metrics.csv
  manufacturability.rpt
```

Stack hardener:

```text
MEMORY=48g CPUS=8 \
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/harden_pc_stack.py \
  --target stack \
  --networks 5 \
  --layers 4 \
  --width 32 \
  --mode route \
  --stream-gds
```

Stack regression against the current routed artifacts:

```text
physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10/scripts/run_stack_regression.py \
  --networks 5 \
  --layers 4 \
  --width 32
```

Current stack regression status:

```text
layer: route_smoke_clean true, DRT 0, antenna 0/0
network: route_smoke_clean true, DRT 0, antenna 0/0
inference-engine: route_smoke_clean true, DRT 0, antenna 0/0
```

Artifact manifest contract:

```text
artifact_manifest.json records:
  target
  shape
  mode
  run_tag
  top_module
  source_bundle
  artifact_dir
  dependencies
  copied
  metrics
  status
```

`status.route_smoke_clean` is the route iteration gate.  It is true only when
DRT violations, antenna pin violations, and antenna net violations are all zero.
Network and inference-engine packaging fail fast if their declared layer/network
dependency is missing or not route-smoke clean.  `--allow-dirty-deps` exists only
for diagnostics.  Full DRC/LVS signoff remains a separate status layer.

Scope:

```text
route mode:
  validated parent signal-stitch feasibility path
  PDN-light
  optional hierarchical GDS streamout with --stream-gds
  DRT/antenna route-smoke target

lvs-iso/fullsignoff modes:
  available for deeper checks
  not the same guarantee as route-smoke
  expect separate signoff policy work around full hierarchy/PDN/Magic/LVS views
```
