#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export WORK_DIR="${WORK_DIR:-/tmp/ol_neuron_core_single_back_mortality}"
export RUN_TAG="${RUN_TAG:-n3m3_mortality_macro_roomy}"
export DESIGN_NAME="${DESIGN_NAME:-neuron_core_single_back_n3m3_mortality}"
export WRAPPER_FILE="${WRAPPER_FILE:-neuron_core_single_back_n3m3_mortality_wrapper.v}"

exec "$SCRIPT_DIR/run.sh"
