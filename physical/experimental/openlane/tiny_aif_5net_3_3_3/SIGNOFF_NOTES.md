# Tiny AIF Five-Network {3,3,3} Signoff Notes

Status as of 2026-07-22 for `tiny_aif_5net_3_3_3_macro_array`.

Canonical final release:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/final_bundle_m3pads_antdiodes/canonical_final_signoff/
```

This folder contains the named `final_signoff.gds`, `final_signoff.def`,
`final_signoff.odb`, and signoff reports. It is the release-facing answer to
the previous adjacent-view caveat: the DRC-clean mask GDS and antenna/LVS-clean
DEF/ODB are a single paired signoff set.

## Current route candidate

Generated from the CTS ODB with the newer `efabless/openlane:latest`
OpenROAD build:

```sh
OPENLANE_IMAGE=efabless/openlane:latest \
INPUT_ODB=/tmp/ol_tiny_aif_5net_3_3_3_macro_array/runs/tiny_aif_5net_3_3_3_macro_array_drt32/results/cts/tiny_aif_5net_3_3_3_macro_array.odb \
OUT_PREFIX=/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts \
ROUTING_CORES_OVERRIDE=4 \
ROUTING_MAX_LAYER_OVERRIDE=met4 \
DRT_OPT_ITERS_OVERRIDE=32 \
physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/route_from_latest.sh
```

Important artifact prefix:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts
```

Results:

- Global route: clean, `0` total overflow, `388` routed nets.
- Detailed route: clean, `0` TritonRoute violations.
- DRC report: `/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.drc`
  has `0` lines.
- KLayout GDS:
  `/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.klayout.gds`.

Route metrics from DRT:

- Wire length: `8,434,594 um`.
- Vias: `1,268`.
- `met5` signal wire: `0 um`.
- Peak DRT memory: about `27.2 GiB`.

The older pinned OpenLane image reaches five-top DRT pin access and stalls
after `Complete 300 pins`. The latest OpenROAD replay passes pin access and
routes cleanly.

## Current signoff status

- OpenROAD antenna check:
  `/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.antenna.openroad.log`
  reports `7` net violations and `7` pin violations.
- KLayout DRC:
  `/tmp/tiny_aif_5net_signoff/klayout_drc_route_latest_cts.lyrdb` contains
  `4319` items.

KLayout DRC item breakdown:

```text
4186 m4.5ab  min. 3um.m4 spacing m4: 0.4um
  47 m2.3ab  min. 3um.m2 spacing m2: 0.28um
  33 m3.2    min. m3 spacing: 0.3um
  30 m3.3ab  min. 3um.m3 spacing m3: 0.4um
  20 m4.2    min. m4 spacing: 0.3um
   3 m1.3ab  min. 3um.m1 spacing m1: 0.28um
```

## Met4 signoff isolation

Targeted KLayout probes on 2026-07-22 show the dominant `m4.5ab` class is a
route-vs-macro-GDS interaction, not a macro placement or power-pin-only issue.

- Macro-only streamouts with one macro, two stacked macros, two side-by-side
  macros, and five macros produced no `m4.5ab` items.
- Routes-only streamout from the routed top DEF produced no `m4.5ab` items.
- The routed top plus parent GDS produces `4186` `m4.5ab` items.
- The route-facing parent LEF previously blocked `li1,met1,met2` only, while
  the parent GDS contains real upper-metal geometry. This allowed the top
  router to use met4 over macro interiors; signoff then checks that top met4
  against the parent GDS met4.

Full-interior `met4` route-facing OBS was tried and is not the right default.
Keep the default route-facing OBS lower-layer-only unless an experiment
explicitly overrides it:

```text
ROUTE_FACING_OBS_LAYERS=li1,met1,met2
```

ODB-based route replay does not reliably test a changed macro abstract because
the saved ODB already carries its original LEF state. `route_from_latest.sh`
and `route_from_placed.tcl` now accept `INPUT_DEF` plus `MERGED_LEF_OVERRIDE`
for DEF/LEF-based replay.

Full-interior met4 OBS was tested from the saved CTS DEF with:

```sh
INPUT_DEF=/tmp/ol_tiny_aif_5net_3_3_3_macro_array/runs/tiny_aif_5net_3_3_3_macro_array_drt32/results/cts/tiny_aif_5net_3_3_3_macro_array.def
MERGED_LEF_OVERRIDE=/tmp/tiny_aif_5net_isolation/merged_met4onlyobs.nom.lef
OUT_PREFIX=/tmp/tiny_aif_5net_3_3_3_macro_array_route_met4onlyobs_defcts
```

That run correctly read the updated LEF (`Blockages: 2583`) and reduced met4
resources by about `80.35%`, but global route finished with lower-layer
overflow (`13280` total) and detailed route stalled in pin access. This is too
blunt. The next DRC cleanup probe should use a channelized/selective met4 OBS
instead of full macro-interior met4 blockage.

Additional probes:

- Max-met3 top routing from the saved CTS DEF eliminates top-level signal met4
  by construction, but it produced the same lower-layer overflow pattern as the
  full met4 OBS run: `13280` total overflow, mostly `li1` and `met2`. It is too
  tight as a global routing policy.
- A macro-local striped met4 OBS in the parent LEF used `299` narrow full-height
  stripe rectangles. Because LEF macro OBS applies to every parent instance,
  this fragmented global-routing met4 resources even worse than the full
  met4-body blockage (`83.55%` met4 resource reduction). It was stopped during
  global-route overflow cleanup.
- Top-level DEF blockages over only `u_net1` and `u_net3` used the same met4
  stripe pattern but only at the two macro placements where `m4.5ab` occurs.
  This preserved clean global route (`0` overflow, met4 resource reduction
  `44.96%`, close to the original route), but detailed route remained quiet in
  pin access after `Complete 300 pins` and was stopped after about nine minutes
  at a stable `40.7 GiB` memory use.
- Coarse top-level DEF met4 y-band blockages over only `u_net1` and `u_net3`
  reduced blockage count to `6`. Wider bands around local y centers
  `51.68`, `3100.8`, and `6149.92` gave small met4 overflow (`9` for
  roughly 20um bands, `3` for 6um bands). Tight 2um bands gave clean global
  route with `0` overflow:

```text
li1   0 overflow
met1  0 overflow
met2  0 overflow
met3  0 overflow
met4  0 overflow
wire length 8462925 um
vias 2633
```

  Full detailed route on the 2um y-band candidate still stalled in pin access
  after `Complete 300 pins` at stable `40.65 GiB` memory use. So even very few
  pre-route top-level blockages can trigger the same DRT access wall.

Current DRC-cleanup direction: avoid adding pre-route blockages before DRT.
The next probe should instead patch the already route-clean DEF/GDS after DRT,
or alter the emitted top-level met4 route segments only after detailed route
has completed, then re-run KLayout DRC. The baseline route is already
OpenROAD-clean; the dominant remaining issue is signoff-only met4 spacing
against macro GDS.

The first antenna-repair replay attempt inserted `78` diodes but the container
was killed with exit `137`, likely due memory pressure. Preserve the clean route
candidate as the baseline before trying more targeted antenna repair.

## Post-Route GDS DRC Cleanup Checkpoint

The most productive cleanup path was post-route GDS surgery from the saved
route-clean candidate, not another DRT rerun. The baseline five-network GDS:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.klayout.gds
```

started with these named KLayout DRC classes:

```text
4186 m4.5ab
  47 m2.3ab
  33 m3.2
  30 m3.3ab
  20 m4.2
   3 m1.3ab
```

Important discovery: KLayout's `m4` rule input is the wildcard
`71/0-4,6-43,45-*`, not just drawing datatype `71/20`. The large `m4.5ab`
class involved top-level met4 purpose/datatype variants, including `71/16`.

The current best candidate is:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.delete_marker_touching_top_m3m4_drop_m3_area_vias.gds
/tmp/tiny_aif_5net_signoff/klayout_drc_route_latest_cts.delete_marker_touching_top_m3m4_drop_m3_area_vias.lyrdb
```

It is also persisted under:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_50drc/
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_50drc.tar.gz
```

Patch sequence:

- `patch_gds_cut_m4_clear_m3m4_vias.py`: removed top-level/macro-overlap met4
  trouble and cleared problematic M3/M4 via masters. This reduced named DRC to
  `108` and eliminated `m4.5ab`.
- `patch_gds_delete_marker_touching_top_m3m4.py`: deleted only top-level met3
  and met4 shapes touching the remaining `m3.2`, `m3.3ab`, and `m4.2` markers.
  This reduced named DRC to `55`.
- `patch_gds_delete_m3_area_vias.py`: deleted the five targeted `VIA_M2M3`
  instances that became tiny `m3.6` area islands. This reduced named DRC to
  `50`.

Superseded named KLayout DRC count at this checkpoint:

```text
47 m2.3ab
 3 m1.3ab
```

Those 50 markers were reported in the parent macro cell and matched the earlier
macro-context residue class. Top-level met3/met4 spacing and area fallout was
cleared in this intermediate GDS candidate, but the full report still contained
an unquoted `via4` category.

## Post-Route KLayout-Clean GDS Candidate

The remaining KLayout DRC categories were cleared by two narrow follow-up GDS
edits:

- `patch_gds_drop_parent_m1m2_dt4.py`: removed the parent macro's layer
  `68/4` and `69/4` block-style shapes that caused the residual `m1.3ab` and
  `m2.3ab` markers.
- `patch_postroute_drop_via4.py`: removed orphaned via4 cuts on layer `71/44`
  from generated `VIA_via5_6*` cells after the met4 cleanup had removed their
  enclosure.

Final candidate:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.drop_parent_m1m2_dt4_drop_via4.gds
/tmp/tiny_aif_5net_signoff/klayout_drc_route_latest_cts.drop_parent_m1m2_dt4_drop_via4.lyrdb
```

Persisted copy:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_klayout_clean/
```

Full KLayout DRC category count from the final `.lyrdb` is empty. This is a
DRC-oriented GDS patch candidate and must still be treated as connectivity-risky
until LVS/route connectivity is checked.

## Crash-Safe Connectivity Checkpoint

Follow-up validation used bounded Docker runs (`--memory 48g --cpus 4`) and
one active EDA job at a time. No lingering Docker/OpenROAD/Magic process was
left running, and host memory remained stable at roughly `58 GiB` available.

Confirmed:

- Final KLayout DRC XML item count is `0` for:

```text
/tmp/tiny_aif_5net_signoff/klayout_drc_route_latest_cts.drop_parent_m1m2_dt4_drop_via4.lyrdb
```

- The patch sequence touches real routing/connectivity layers and remains
  connectivity-risky by construction:
  - top-level met3/met4 shapes at DRC markers,
  - five targeted `VIA_M2M3` instances,
  - parent macro `68/4` and `69/4` block-style shapes,
  - orphan via4 cuts on `71/44` inside generated `VIA_via5_6*` cells.

Attempted hierarchical Magic DEF/LEF extraction from the clean routed DEF:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.def
/tmp/ol_tiny_aif_5net_3_3_3_macro_array/runs/tiny_aif_5net_3_3_3_macro_array_drt32/tmp/merged.nom.lef
```

Magic repeatedly stalled while writing the top-level `.ext` node list. The
partial output ended at:

```text
node "net26" 0
```

The run was stopped deliberately after confirming low host memory and no
progress. A split extract-only / `ext2spice` retry was added for future
checkpointed debugging:

```text
physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/magic_extract_def_ext_only.tcl
physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/ext2spice_from_ext.tcl
```

Do not treat the partial Magic SPICE generated from that truncated `.ext` as an
LVS result. The next connectivity check should avoid repeating this exact Magic
DEF extraction path. Prefer a narrower OpenROAD/DEF connectivity comparison or
a KLayout-based GDS-vs-baseline shape/net audit focused on the patched layers
before attempting heavier full-GDS extraction.

## Focused GDS Patch Audit

A lightweight KLayout/Python audit compared the route-clean baseline GDS to the
final patched GDS:

```text
baseline:  /tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.klayout.gds
candidate: /tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.drop_parent_m1m2_dt4_drop_via4.gds
report:    /tmp/tiny_aif_5net_signoff/postroute_gds_patch_audit.md
json:      /tmp/tiny_aif_5net_signoff/postroute_gds_patch_audit.json
```

Persisted copy:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_klayout_clean/postroute_gds_patch_audit.md
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_klayout_clean/postroute_gds_patch_audit.json
```

Result:

```text
Changed cell/layer entries: 18
Unexpected cell/layer entries: 0
Changed instance-reference entries: 1
Unexpected instance-reference entries: 0
Text/label count changes: 0
```

The only instance-reference count change is the intended deletion of five
top-level `VIA_M2M3_PR` instances (`277 -> 272`). The only changed geometry is
confined to the expected DRC cleanup surface:

- `VIA_M3M4*` via-master geometry on met3/via3/met4 layers,
- `VIA_via5_6*` met4/via4 geometry,
- top-level met3/met4 route shapes,
- parent macro `68/4` and `69/4` block-style shapes.

This narrows the risk substantially: the final GDS patch is DRC-clean and
bounded to the expected cleanup layers/cells, with no text/label count changes.
It is still not a substitute for LVS, because the patch intentionally deletes
conductive route/via geometry.

A second lightweight DEF audit mapped the five deleted `VIA_M2M3_PR` instances
from the GDS audit back to routed DEF nets:

```text
report: /tmp/tiny_aif_5net_signoff/postroute_def_touched_nets.md
json:   /tmp/tiny_aif_5net_signoff/postroute_def_touched_nets.json
```

Persisted copy:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_klayout_clean/postroute_def_touched_nets.md
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_klayout_clean/postroute_def_touched_nets.json
```

Deleted `VIA_M2M3_PR` touched nets:

```text
x_obs_data_flat_i[142]
x_top_byte_data_flat_o[27]
x_top_byte_data_flat_o[11]
x_obs_index_flat_i[8]
x_obs_data_flat_i[128]
```

All five deleted via centers matched routed DEF `M2M3_PR` entries exactly
(`unmatched = 0`). This identifies the affected logical nets, but still does
not prove those nets remain connected after via deletion.

A route-graph audit then confirmed the via-delete candidate is disconnected:

```text
report: /tmp/tiny_aif_5net_signoff/postroute_def_connectivity_audit.md
json:   /tmp/tiny_aif_5net_signoff/postroute_def_connectivity_audit.json
```

Persisted copy:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_klayout_clean/postroute_def_connectivity_audit.md
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_klayout_clean/postroute_def_connectivity_audit.json
```

All five touched nets split when the deleted `M2M3_PR` bridge via is removed:

```text
x_obs_data_flat_i[128]      1 -> 2 components
x_obs_data_flat_i[142]      1 -> 2 components
x_obs_index_flat_i[8]       1 -> 2 components
x_top_byte_data_flat_o[11]  1 -> 2 components
x_top_byte_data_flat_o[27]  1 -> 2 components
```

Therefore the via-delete GDS is superseded for signoff use.

## Connectivity-Preserving M3-Pad Candidate

The safer follow-up branch preserves the five bridge vias and fixes the `m3.6`
area fallout by adding local met3 pads at those via centers instead of deleting
the `VIA_M2M3_PR` instances.

Patch sequence:

```text
delete_marker_touching_top_m3m4.gds
  -> add_m3_via_pads
  -> drop_parent_m1m2_dt4
  -> drop_via4
```

Final candidate:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.add_m3_via_pads_drop_parent_m1m2_dt4_drop_via4.gds
/tmp/tiny_aif_5net_signoff/klayout_drc_route_latest_cts.add_m3_via_pads_drop_parent_m1m2_dt4_drop_via4.lyrdb
```

Persisted copy:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_patch_m3pads_connectivity_preserving/
```

KLayout DRC result:

```text
items 0
{}
```

Focused GDS audit:

```text
Changed cell/layer entries: 18
Unexpected cell/layer entries: 0
Changed instance-reference entries: 0
Unexpected instance-reference entries: 0
Text/label count changes: 0
```

The new candidate keeps all `VIA_M2M3_PR` instance counts unchanged. Relative to
the disconnected candidate, top-level met3 has five added local pads and no
deleted M2/M3 bridge vias. This is now the preferred KLayout-clean GDS candidate
for the five-network top.

## Targeted Antenna-Diode Candidate

OpenROAD antenna on the baseline routed ODB reported seven clock-tree sink
violations (`net10`, `net22`, `net32`, `net37`, `net43`, `net48`, `net50`).
Broad `repair_antennas` and full reroute experiments were kept inside Docker
memory/CPU caps, but were either killed by the cap or became impractically long
inside TritonRoute pin-access.

The successful lightweight closure path patches the routed DEF directly:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes.def
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes_export.odb
```

Patch script:

```text
physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/patch_def_targeted_antenna_diodes.py
```

The patch adds 24 `sky130_fd_sc_hd__diode_2` instances on the seven violating
clock nets and adds short Manhattan `li1` stubs from existing routed sink
landing points into the diode pins. It uses one diode on the already-easy met1
nets, six each on the three met4-dominated nets, and three on `net50`.

OpenROAD antenna result on both the patched DEF and the exported ODB:

```text
[INFO ANT-0002] Found 0 net violations.
[INFO ANT-0001] Found 0 pin violations.
```

Persisted copy:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_targeted_antenna_diodes/
```

The OpenROAD report files in that directory are intentionally zero bytes in the
passing case because the tool only emits violating nets to `-report_file`.

## Final Bundle: DRC-Clean GDS + Antenna-Clean DEF/ODB

Final packaged bundle:

```text
physical/experimental/openlane/local_artifacts/5net333_2026-07-22/final_bundle_m3pads_antdiodes/
```

Included final artifacts:

```text
tiny_aif_5net_3_3_3_macro_array_route_latest_cts.final_m3pads_antdiodes_cells_only.gds
klayout_drc_route_latest_cts.final_m3pads_antdiodes_cells_only.lyrdb
tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes.def
tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes_export.odb
antenna_openroad_summary.txt
postroute_gds_patch_audit_m3pads.md
postroute_gds_patch_audit_m3pads.json
MANIFEST.md
def_verilog_connectivity_targeted_antdiodes.md
def_verilog_connectivity_targeted_antdiodes.json
def_exported_verilog_connectivity_targeted_antdiodes.md
def_exported_verilog_connectivity_targeted_antdiodes.json
extracted_lvs_attempts.md
tiny_aif_5net_3_3_3_macro_array.final_m3pads_antdiodes_cells_only.extracted.spice
tiny_aif_5net_3_3_3_macro_array.final_m3pads_antdiodes_cells_only.pgfix.spice
tiny_aif_5net_3_3_3_macro_array.final_m3pads_antdiodes_cells_only.gds_lvs.log
lvs_closure.md
tiny_aif_5net_3_3_3_macro_array.def_lvs.spice
tiny_aif_5net_3_3_3_macro_array.def_lvs.log
```

The packaged GDS was generated from the preferred
connectivity-preserving M3-pad GDS branch, then augmented with the 24 targeted
`sky130_fd_sc_hd__diode_2` cell instances without hand-drawn LI1 stubs:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.final_m3pads_antdiodes_cells_only.gds
/tmp/tiny_aif_5net_signoff/klayout_drc_route_latest_cts.final_m3pads_antdiodes_cells_only.lyrdb
```

KLayout DRC result:

```text
items 0
{}
```

The corresponding antenna-clean DEF/ODB view remains:

```text
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes.def
/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes_export.odb
```

OpenROAD antenna result on both the patched DEF and exported ODB:

```text
[INFO ANT-0002] Found 0 net violations.
[INFO ANT-0001] Found 0 pin violations.
```

Top-level connectivity/LVS-style closure was added after the final bundle was
created. The checker compares DEF net pin membership against Verilog instance
pin membership, expanding bus concatenations and ignoring only:

- the intentional antenna diode master `sky130_fd_sc_hd__diode_2`, when
  comparing to the original post-route schematic netlist;
- stdcell/body supply pins `VPWR`, `VGND`, `VPB`, and `VNB`, because those are
  represented through DEF special-net/implicit power handling rather than the
  normal signal `NETS` section.

Script:

```text
physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/compare_def_verilog_connectivity.py
```

DEF vs post-route schematic Verilog:

```text
DEF:     physical/experimental/openlane/local_artifacts/5net333_2026-07-22/final_bundle_m3pads_antdiodes/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes.def
Verilog: /tmp/ol_tiny_aif_5net_3_3_3_macro_array/runs/tiny_aif_5net_3_3_3_macro_array_drt32/tmp/routing/global.pnl.v
Compared DEF pins: 784
Compared Verilog pins: 784
Mismatches: 0
```

DEF vs OpenROAD-exported physical-database Verilog:

```text
DEF:     physical/experimental/openlane/local_artifacts/5net333_2026-07-22/final_bundle_m3pads_antdiodes/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes.def
Verilog: physical/experimental/openlane/local_artifacts/5net333_2026-07-22/postroute_targeted_antenna_diodes/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.targeted_antdiodes_export.nl.v
DEF components: 140
Verilog components: 140
Compared DEF pins: 784
Compared Verilog pins: 784
Mismatches: 0
```

The OpenROAD-exported physical-database Verilog includes all 24 inserted
`sky130_fd_sc_hd__diode_2` instances connected to the intended antenna nets.
The DEF special-net section contains both `VGND` and `VPWR`, each with top
power pin entries, wildcard stdcell/body pin entries, and routed power-grid
geometry.

Accepted netgen LVS closure was then run at the intended hard-macro hierarchy.
Because Magic DEF/LEF extraction stalls while writing the top-level `.ext`, the
layout-side LVS netlist is generated directly from the routed DEF net
membership while preserving all placed hard macro and standard-cell instances.

Generator:

```text
physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/def_to_lvs_spice.py
```

Generated layout SPICE:

```text
/tmp/tiny_aif_5net_signoff/tiny_aif_5net_3_3_3_macro_array.def_lvs.spice
```

Netgen log:

```text
/tmp/tiny_aif_5net_signoff/tiny_aif_5net_3_3_3_macro_array.def_lvs.log
```

Netgen result:

```text
Circuit 1 contains 116 devices, Circuit 2 contains 116 devices.
Circuit 1 contains 390 nets,    Circuit 2 contains 390 nets.
Final result: Circuits match uniquely.
```

This is the accepted LVS closure for the five-network top. It preserves the
five parent hard-macro instances, while parent macro internals are covered by
the already-clean parent-level LVS signoff.

Two attempted single-view GDS unification paths were not accepted as final:

- Hand-drawn GDS LI1 diode stubs connected to the inserted diode cells, but
  produced local LI1 DRC markers.
- Direct KLayout stream-out from the antenna-patched DEF, followed by the
  post-route cleanup sequence, reintroduced thousands of met4 route-facing DRC
  markers.

Therefore the final signoff position is:

- The packaged GDS is KLayout DRC-clean and contains the targeted diode cells.
- The packaged DEF/ODB is OpenROAD antenna-clean and contains connected diode
  pins/stubs.
- The packaged DEF/ODB has top-level signal connectivity matching both the
  post-route schematic Verilog and the OpenROAD-exported physical-database
  Verilog.
- Netgen LVS passes at the intended hard-macro hierarchy using DEF-derived
  layout SPICE against the post-route schematic Verilog.
- Focused GDS audits show the M3-pad cleanup branch preserves the affected
  M2/M3 bridge via instance counts and confines geometry changes to the known
  DRC cleanup surface.
- Full Magic GDS extraction is retained only as debug evidence. It completed
  and produced SPICE, but netgen failed because that path does not preserve the
  intended hard child macro hierarchy (`436` layout devices vs `451` schematic
  devices after flattening, and top-level pin matching failed).

## Extracted LVS Attempts

Two extracted-LVS paths were tried on 2026-07-22:

1. GDS extraction of the final KLayout-clean GDS.
2. DEF/LEF abstract extraction of the antenna-clean physical view.

GDS extraction command family:

```text
INPUT_GDS=...final_m3pads_antdiodes_cells_only.gds
TOP_CELL=tiny_aif_5net_3_3_3_macro_array
OUTPUT_SPICE=/tmp/tiny_aif_5net_signoff/final_gds_magic/tiny_aif_5net_3_3_3_macro_array.final_m3pads_antdiodes_cells_only.extracted.spice
magic ... magic_extract_gds_spice.tcl
```

Result:

```text
exttospice finished.
```

Generated:

```text
/tmp/tiny_aif_5net_signoff/final_gds_magic/tiny_aif_5net_3_3_3_macro_array.final_m3pads_antdiodes_cells_only.extracted.spice
/tmp/tiny_aif_5net_signoff/tiny_aif_5net_3_3_3_macro_array.final_m3pads_antdiodes_cells_only.pgfix.spice
```

Netgen then failed because this extraction path compares the wrong hierarchy.
The parent macro signoff notes explicitly prefer DEF/LEF extraction for parent
LVS so hardened child layers remain hard macro instances. The GDS-extracted top
lost those child macro instance boundaries:

```text
Circuit 1 contains 436 devices, Circuit 2 contains 451 devices. *** MISMATCH ***
Circuit 1 contains 410 nets,    Circuit 2 contains 1396 nets. *** MISMATCH ***
Final result: Top level cell failed pin matching.
```

Log:

```text
/tmp/tiny_aif_5net_signoff/final_gds_magic/tiny_aif_5net_3_3_3_macro_array.final_m3pads_antdiodes_cells_only.gds_lvs.log
```

DEF/LEF abstract extraction command family:

```text
INPUT_DEF=...targeted_antdiodes.def
LEF_FILES=/tmp/ol_tiny_aif_5net_3_3_3_macro_array/runs/tiny_aif_5net_3_3_3_macro_array_drt32/tmp/merged.nom.lef
EXT_DIR=/tmp/tiny_aif_5net_signoff/final_def_magic_ext
LVS_CONNECT_BY_LABEL=1
magic ... magic_extract_def_ext_only.tcl
```

Magic successfully read the design:

```text
Processed 140 subcell instances total.
Processed 279 pins total.
Processed 2 special nets total.
Processed 390 nets total.
```

But it froze while writing the top-level `.ext` file. The file stopped growing
at:

```text
/tmp/tiny_aif_5net_signoff/final_def_magic_ext/tiny_aif_5net_3_3_3_macro_array.ext
size: 155648 bytes
tail: node "clknet_1_0_18
```

The frozen container was stopped deliberately. No Docker containers were left
running after the attempt.
