# Tapeout A Artifact Manifest

This file records the current reusable `pc_layer_k3_n3_m3` physical candidates.
Generated layout views are intentionally kept outside git because the GDS/ODB
files are hundreds of megabytes.

## Baseline Parent-Facing Candidate

Run:

```text
/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion/runs/pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16
```

Recipe:

```sh
physical/experimental/openlane/run_tapeout_a.sh
```

Status:

- Full layer interface preserved, including `back_matrix_kn_flat[*]` and
  `back_matrix_nk_flat[*]`.
- Detailed routing: clean, `reports/routing/drt.drc` has 0 lines.
- Abstract LVS: clean, `Total errors = 0`.
- Parent-facing views exist: `pc_layer_k3_n3_m3.gds`,
  `pc_layer_k3_n3_m3.lef`, `pc_layer_k3_n3_m3.lib`.
- Final standalone ARC antenna audit: not clean, 1058 net violations / 1099 pin
  violations.
- Magic DRC: not completed; the run stalls in `drc(full)` and leaves an empty
  `reports/signoff/drc.rpt`.

## Antenna-Repair Route-Clean Candidate

Run:

```text
/tmp/ol_pc_layer_k3_n3_m3_tapeout_a_antrepair_blocked/runs/pc_layer_k3_n3_m3_tapeout_a_antrepair_blocked_drt16
```

Recipe:

```sh
physical/experimental/openlane/run_tapeout_a_antrepair.sh
```

Differences from the baseline:

- `GRT_REPAIR_ANTENNAS=true`
- Extra local `met4` blockage near the prior one-short location:
  `2558.000:1670.000:2572.000:1686.000`
- Original target blockage is still present:
  `2378.000:1132.000:2395.000:1155.000`

Status:

- Full layer interface preserved.
- Global-route antenna repair reduced ARC to 0 before detailed routing.
- Detailed routing: clean, `reports/routing/drt.drc` has 0 lines.
- Final standalone ARC after detailed routing: improved but not clean,
  399 net violations / 416 pin violations.
- Magic DRC: not completed; standalone DEF/LEF DRC reaches `drc(full)` and
  stalls without producing a count.
- Signoff GDS/LIB/SDF were written before interrupting the slow Magic LEF path.
  The generated LEF for this candidate is zero bytes; use the baseline
  parent-facing abstract until this LEF generation issue is solved.

Key artifact checksums:

```text
c7b0435f1063492dc27816c0e4bcdbc9da31f39970e047ffae47e67c484567fe  results/routing/pc_layer_k3_n3_m3.def
b41fd4a7cf0ec17f3389879633903a3cc82acd1405c29dc6f549108ddbd12673  results/routing/pc_layer_k3_n3_m3.odb
26d00f5126111f6215973fcde3114d0cf2704d1aff87b5d26413081fcefd7278  results/signoff/pc_layer_k3_n3_m3.gds
4a6e59de27d4449c2b3db444e9ed9b871e7d03f620e1c186fcbbfae72359bda1  results/signoff/pc_layer_k3_n3_m3.lib
ace75af33105252d48f763695987a6847fdf2cc2975fd9e6dd8185558f52bfe2  results/signoff/pc_layer_k3_n3_m3.sdf
```

Approximate artifact sizes:

```text
results/routing/pc_layer_k3_n3_m3.def   130M
results/routing/pc_layer_k3_n3_m3.odb   479M
results/signoff/pc_layer_k3_n3_m3.gds   299M
results/signoff/pc_layer_k3_n3_m3.lib   2.4M
results/signoff/pc_layer_k3_n3_m3.sdf   1.9M
```

## Next Cleanup Target

The remaining signoff work is antenna, Magic DRC, and robust abstract view
generation, not routing and not the back-matrix interface.

## Mortality Neuron Boundary Candidate

Neuron run:

```text
/tmp/ol_neuron_core_single_back_mortality_drt16_fixed/runs/n3m3_mortality_macro_roomy_drt16_fixed
```

Recipe:

```sh
WORK_DIR=/tmp/ol_neuron_core_single_back_mortality_drt16_fixed \
RUN_TAG=n3m3_mortality_macro_roomy_drt16_fixed \
DRT_OPT_ITERS=16 \
physical/experimental/openlane/neuron_core_single_back_n3m3/scripts/run_mortality.sh
```

Status:

- Removes neuron-boundary `theta_preset_ieee[*]`, `alpha_ieee`, and
  `gamma_ieee` pins by using the mortality physical wrapper.
- Keeps runtime learned `theta[]` internal to the neuron.
- Synthesis area: 281411.145600 um^2 and 30406 cells.
- Previous exposed-theta neuron area: 378075.104000 um^2 and 40803 cells.
- Area reduction from boundary mortality: about 25.6%.
- Detailed routing: clean, `reports/routing/drt.drc` has 0 lines.
- DRT needed the config fix that makes `DRT_OPT_ITERS=16` reach the generated
  OpenLane config; it converged to 0 violations at optimization iteration 8.
- Signoff GDS/LIB/SDF were written. Magic eventually produced a lean
  `results/signoff/neuron_core_single_back_n3m3_mortality.lef` abstract
  (~104 KB). An earlier OpenROAD fallback LEF was much larger (~55 MB) and
  should not be used for parent routing.

Layer mortality attempt:

```text
/tmp/ol_pc_layer_k3_n3_m3_mortality_magic_lef/runs/pc_layer_k3_n3_m3_mortality_magic_lef_drt16
```

Status:

- The mortality layer source preserves `back_matrix_kn_flat[*]` and
  `back_matrix_nk_flat[*]`.
- The run consumed the cleaned mortality neuron macro through the lean
  Magic-generated neuron LEF.
- Detailed routing: clean, `reports/routing/drt.drc` has 0 lines.
- DRT converged `1116 -> 100 -> 66 -> 1 -> 0` by optimization iteration 4.
- Signoff GDS/LIB/SDF were written before stopping the slow Magic layer-LEF
  path. The layer LEF itself was still zero bytes at stop time.
- Standalone ARC after detailed routing: 939 net violations / 986 pin
  violations.
- Compared with the baseline parent-facing candidate, mortality-only improved
  ARC from 1058/1099 to 939/986. It does not yet match the separate
  antenna-repair candidate at 399/416.

Mortality plus antenna repair:

```text
/tmp/ol_pc_layer_k3_n3_m3_mortality_antrepair_magic_lef/runs/pc_layer_k3_n3_m3_mortality_antrepair_magic_lef_drt16
```

Status:

- `GRT_REPAIR_ANTENNAS=true`
- Custom met4 blockage:
  `2378.000:1132.000:2395.000:1155.000`
- Global-route antenna repair converged `572 -> 21 -> 3 -> 0`.
- Inserted 8754 total diodes during global-route repair.
- Detailed routing: clean, `reports/routing/drt.drc` has 0 lines.
- DRT converged `1563 -> 146 -> 114 -> 3 -> 1 -> 1 -> 1 -> 0`.
- Signoff GDS/LIB/SDF were written before stopping the slow Magic layer-LEF
  path. The layer LEF itself was still zero bytes at stop time.
- Standalone ARC after detailed routing: 413 net violations / 428 pin
  violations.

Mortality plus antenna repair with the two-blockage recipe from the previous
best antenna-repair run:

```text
/tmp/ol_pc_layer_k3_n3_m3_mortality_antrepair_blocked_magic_lef/runs/pc_layer_k3_n3_m3_mortality_antrepair_blocked_magic_lef_drt16
```

Status:

- `GRT_REPAIR_ANTENNAS=true`
- Custom met4 blockages:
  `2378.000:1132.000:2395.000:1155.000`,
  `2558.000:1670.000:2572.000:1686.000`
- Global-route antenna repair converged `587 -> 13 -> 4 -> 0`.
- Inserted 8754 total diodes during global-route repair.
- Detailed routing: clean, `reports/routing/drt.drc` has 0 lines.
- DRT converged `1456 -> 146 -> 86 -> 3 -> 0`.
- Signoff GDS/LIB/SDF were written before stopping the slow Magic layer-LEF
  path. The layer LEF itself was still zero bytes at stop time.
- Standalone ARC after detailed routing: 421 net violations / 439 pin
  violations.

Current ARC ranking:

```text
baseline exposed-theta layer:             1058 net / 1099 pin
mortality only:                            939 net /  986 pin
antenna repair only, two-blockage recipe:  399 net /  416 pin
mortality + repair, one blockage:          413 net /  428 pin
mortality + repair, two blockages:         421 net /  439 pin
```

The current best ARC count is still the non-mortality antenna-repair-only
candidate, but mortality plus repair is close while keeping the 25.6% smaller
neuron macro boundary.

## Layer Parent LEF Workaround

Layer-level Magic LEF generation still stalls with a zero-byte
`results/signoff/pc_layer_k3_n3_m3_mortality.lef`. A usable parent-facing
abstract can be generated from the routed ODB and reduced with the existing
parent-LEF reducer:

```sh
INPUT_ODB=/tmp/ol_pc_layer_k3_n3_m3_mortality_antrepair_magic_lef/runs/pc_layer_k3_n3_m3_mortality_antrepair_magic_lef_drt16/results/routing/pc_layer_k3_n3_m3_mortality.odb \
RAW_LEF=/tmp/pc_layer_k3_n3_m3_mortality.openroad.lef \
OUT_LEF=/tmp/pc_layer_k3_n3_m3_mortality.parent.lef \
physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/generate_parent_lef.sh
```

Validated generated LEF:

```text
/tmp/pc_layer_k3_n3_m3_mortality.parent.lef
size: 219442 bytes
back_matrix_kn_flat pins: 288
back_matrix_nk_flat pins: 288
back_from_down_flat pins: 288
x_up_flat pins: 96
x_state_flat pins: 96
x_obs_flat pins: 96
x_set_en_vec pins: 3
theta_flat pins: 0
VPWR/VGND pins: present
```

OpenROAD parse check with the Sky130 tech LEF succeeds:

```sh
TECH_LEF=/home/gregoryv/.ciel/sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef \
INPUT_LEF=/tmp/pc_layer_k3_n3_m3_mortality.parent.lef \
docker run --rm \
  -v /tmp:/tmp \
  -v "$PWD:$PWD" \
  -v /home/gregoryv/.ciel:/home/gregoryv/.ciel \
  -e TECH_LEF \
  -e INPUT_LEF \
  ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64 \
  openroad -exit "$PWD/physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/check_lef_parse.tcl"
```
