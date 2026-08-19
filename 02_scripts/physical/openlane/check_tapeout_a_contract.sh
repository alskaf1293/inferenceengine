#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
LAYER_SRCS=(
  "$ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/src/pc_layer_k3_n3_m3.v"
  "$ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/src/pc_layer_k3_n3_m3_mortality.v"
)
PIN_ORDERS=(
  "$ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/variants/full_if_pin_order.cfg"
  "$ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/variants/mortality_full_if_pin_order.cfg"
)

require_pattern() {
  local pattern="$1"
  local file="$2"

  if ! grep -Eq "$pattern" "$file"; then
    echo "Tapeout A contract violation: missing '$pattern' in $file" >&2
    return 1
  fi
}

for layer_src in "${LAYER_SRCS[@]}"; do
  require_pattern "output[[:space:]]+wire[[:space:]]+\\[287:0\\][[:space:]]+back_matrix_kn_flat" "$layer_src"
  require_pattern "output[[:space:]]+wire[[:space:]]+\\[287:0\\][[:space:]]+back_matrix_nk_flat" "$layer_src"
  require_pattern "assign[[:space:]]+back_matrix_kn_flat\\[" "$layer_src"
  require_pattern "assign[[:space:]]+back_matrix_nk_flat\\[" "$layer_src"
done

for pin_order in "${PIN_ORDERS[@]}"; do
  require_pattern "^back_matrix_kn_flat\\.\\*" "$pin_order"
  require_pattern "^back_matrix_nk_flat\\.\\*" "$pin_order"
done

echo "Tapeout A contract OK: full back-matrix layer interface is present."
