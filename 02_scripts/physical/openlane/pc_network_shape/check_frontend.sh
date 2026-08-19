#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/tmp/ol_pc_network_shape}"
TOP="${TOP:-}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-efabless/openlane:latest}"

if [[ ! -f "$WORK_DIR/config.json" ]]; then
  echo "Missing generated OpenLane config: $WORK_DIR/config.json" >&2
  exit 1
fi

if [[ -z "$TOP" ]]; then
  TOP="$(python3 - "$WORK_DIR/config.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["DESIGN_NAME"])
PY
)"
fi

docker run --rm \
  --memory 8g \
  --cpus 2 \
  -v /tmp:/tmp \
  -v "$(git rev-parse --show-toplevel):$(git rev-parse --show-toplevel)" \
  -w "$(git rev-parse --show-toplevel)" \
  "$OPENLANE_IMAGE" \
  bash -lc "python3 - <<'PY'
import json
cfg=json.load(open('$WORK_DIR/config.json'))
files=' '.join(cfg['VERILOG_FILES'])
incs=' '.join('-I'+d for d in cfg.get('VERILOG_INCLUDE_DIRS', []))
defs=cfg.get('SYNTH_DEFINES', '')
defs=' '.join('-D'+d for d in defs.split()) if isinstance(defs, str) else ''
print(f\"read_verilog -sv {defs} {incs} {files}; hierarchy -check -top $TOP; proc; check; stat -top $TOP\")
PY" > "$WORK_DIR/frontend_check.ys"

docker run --rm \
  --memory 8g \
  --cpus 2 \
  -v /tmp:/tmp \
  -v "$(git rev-parse --show-toplevel):$(git rev-parse --show-toplevel)" \
  -w "$(git rev-parse --show-toplevel)" \
  "$OPENLANE_IMAGE" \
  yosys -s "$WORK_DIR/frontend_check.ys"
