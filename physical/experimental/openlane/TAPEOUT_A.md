# Tapeout A: Minimal Predictive-Coding Layer Macro

Tapeout A is frozen around one reusable predictive-coding layer macro:

```text
pc_layer_k3_n3_m3
K=3, N=3, M=3
```

This is the current minimal physical target because it exercises the real layer
control and message-passing behavior while staying below the parent-level
pin-access wall seen in full multi-layer experiments.

## Contract

The layer macro must preserve the full predictive-coding interface:

- `x_in_flat`
- `back_from_down_flat`
- `x_out_flat`
- `back_out_flat`
- `back_matrix_kn_flat`
- `back_matrix_nk_flat`

Do not prune `back_matrix_kn_flat[*]` or `back_matrix_nk_flat[*]`. Those ports
are part of the inference-engine fabric, not optional debug wiring.

Valid mortality/minimal reductions are limited to neuron-wrapper boundaries:

- fixed/localparam theta initialization instead of parallel `theta_preset_ieee`
  macro pins
- fixed or shared-config `alpha_ieee` and `gamma_ieee`
- hidden-neuron wrappers that tie off external clamp/observe pins

## Frozen Physical Recipe

Run from the repo root:

```sh
physical/experimental/openlane/run_tapeout_a.sh
```

For the antenna-repair route-clean candidate:

```sh
physical/experimental/openlane/run_tapeout_a_antrepair.sh
```

For the neuron-boundary mortality experiment:

```sh
physical/experimental/openlane/neuron_core_single_back_n3m3/scripts/run_mortality.sh
physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_mortality_wide_targetblock_pinorder_allow_congestion.sh
```

This runs:

1. `neuron_core_single_back_n3m3`
2. `pc_layer_k3_n3_m3/scripts/run_wide_targetblock_pinorder_allow_congestion.sh`

Default scratch locations:

```text
/tmp/ol_neuron_core_single_back/runs/n3m3_macro_roomy
/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion/runs/pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16
```

The known-good exploratory run for the layer macro reached:

- 0 final detailed-route violations
- full parent-facing pin order
- generated signoff `GDS`, `LEF`, and `LIB`
- uniquely matched abstract LVS

It is not yet final signoff-clean. Remaining physical work is DRC and antenna
cleanup on this layer macro, not pruning the matrix interface and not chasing
the full `{3,3,3}` parent as the next tapeout target.

The best current antenna-repair candidate reaches 0 detailed-route violations
with diode insertion enabled, but final standalone ARC still reports antenna
violations. See `TAPEOUT_A_ARTIFACTS.md`.

The mortality path removes `theta_preset_ieee[*]`, `alpha_ieee`, and
`gamma_ieee` from the neuron macro boundary only. It must not remove
`back_matrix_kn_flat[*]` or `back_matrix_nk_flat[*]` from the layer boundary.

## Verification Before Treating A Run As Useful

For RTL sanity:

```sh
physical/experimental/openlane/check_tapeout_a_contract.sh
./02_scripts/run_test.sh 03_rtl/tb/neuralcomputer/tb_neuron_contract_trace.sv tb_neuron_contract_trace -GN=3 -GM=3 -GACT_ID=0
./02_scripts/run_test.sh 03_rtl/tb/neuralcomputer/tb_layer_contract_trace.sv tb_layer_contract_trace -GK=3 -GN=3 -GM=3 -GACT_ID=0
./02_scripts/run_test.sh 03_rtl/tb/neuralcomputer/tb_neuron_fixed_equiv.sv tb_neuron_fixed_equiv
```

For physical usefulness, check the layer run reports and artifacts under:

```text
results/signoff/
reports/routing/
reports/signoff/
```

Do not promote a run unless the full layer interface is present in the generated
abstract and the detailed-route, LVS, DRC, and antenna status are recorded.

Standalone signoff audits for an existing layer run:

```sh
SIGNOFF_AUDIT_MODE=antenna physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_signoff_audit.sh
SIGNOFF_AUDIT_MODE=magic_drc_def physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_signoff_audit.sh
```

`magic_drc_def` runs Magic DRC against the routed DEF/LEF view. Use
`SIGNOFF_AUDIT_MODE=magic_drc_gds` only when you specifically want the slower
GDS-level Magic DRC.
