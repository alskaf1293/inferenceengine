#!/usr/bin/env python3
import sys
import os
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 5:
        print("usage: render_config.py TEMPLATE OUT WORK_DIR NEURON_RUN_DIR", file=sys.stderr)
        return 2

    template = Path(sys.argv[1])
    out = Path(sys.argv[2])
    work_dir = sys.argv[3]
    neuron_run_dir = sys.argv[4]

    text = template.read_text()
    text = text.replace("@WORK_DIR@", work_dir)
    text = text.replace("@NEURON_RUN_DIR@", neuron_run_dir)
    text = text.replace("@DIE_AREA@", os.environ.get("DIE_AREA", "0 0 8800 3400"))
    text = text.replace("@CORE_AREA@", os.environ.get("CORE_AREA", "100 100 8700 3300"))
    text = text.replace("@RUN_IRDROP_REPORT@", os.environ.get("RUN_IRDROP_REPORT", "true"))
    text = text.replace("@DRT_OPT_ITERS@", os.environ.get("DRT_OPT_ITERS", "4"))
    text = text.replace("@RT_MAX_LAYER@", os.environ.get("RT_MAX_LAYER", "met5"))
    text = text.replace("@RT_CLOCK_MAX_LAYER@", os.environ.get("RT_CLOCK_MAX_LAYER", "met5"))
    text = text.replace("@DRT_MAX_LAYER@", os.environ.get("DRT_MAX_LAYER", os.environ.get("RT_MAX_LAYER", "met5")))
    text = text.replace("@GRT_REPAIR_ANTENNAS@", os.environ.get("GRT_REPAIR_ANTENNAS", "true"))
    out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
