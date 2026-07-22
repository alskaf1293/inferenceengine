#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${OUT_DIR:-/tmp/pc_serial32_shim_route_lefs}"
INSET="${INSET:-250}"
OBS_LAYERS="${OBS_LAYERS:-li1,met1,met2,met3}"

SHIM_L0_RUN_DIR="${SHIM_L0_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l0_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l0_drt32_gds}"
SHIM_L1_RUN_DIR="${SHIM_L1_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l1_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l1_drt32_gds}"
SHIM_L2_RUN_DIR="${SHIM_L2_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l2_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_drt32_gds}"

REPO_ROOT="$(git rev-parse --show-toplevel)"
SCRIPT="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/make_route_facing_lef.py"

mkdir -p "$OUT_DIR"

for role in l0 l1 l2; do
  var="SHIM_${role^^}_RUN_DIR"
  run_dir="${!var}"
  macro="pc_layer_k3_n3_m3_mortality_serial32_shim_${role}"
  in_lef="$run_dir/results/signoff/$macro.lef"
  out_lef="$OUT_DIR/$macro.lef"
  if [[ ! -f "$in_lef" ]]; then
    echo "Missing shim LEF: $in_lef" >&2
    exit 1
  fi
  "$SCRIPT" "$in_lef" "$out_lef" --inset "$INSET" --obs-layers "$OBS_LAYERS"
  echo "$out_lef"
done
