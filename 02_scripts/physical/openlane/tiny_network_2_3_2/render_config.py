#!/usr/bin/env python3
import os
import sys


def main() -> int:
    if len(sys.argv) != 5:
        print("usage: render_config.py TEMPLATE OUT WORK_DIR NEURON_RUN_DIR", file=sys.stderr)
        return 2

    template, out, work_dir, neuron_run_dir = sys.argv[1:]
    with open(template, "r", encoding="utf-8") as f:
        text = f.read()

    replacements = {
        "@WORK_DIR@": work_dir,
        "@NEURON_RUN_DIR@": neuron_run_dir,
        "@DIE_AREA@": os.environ.get("DIE_AREA", "0 0 10400 9200"),
        "@CORE_AREA@": os.environ.get("CORE_AREA", "100 100 10300 9100"),
        "@RUN_IRDROP_REPORT@": os.environ.get("RUN_IRDROP_REPORT", "false"),
        "@DRT_OPT_ITERS@": os.environ.get("DRT_OPT_ITERS", "16"),
        "@RT_MIN_LAYER@": os.environ.get("RT_MIN_LAYER", "met1"),
        "@RT_MAX_LAYER@": os.environ.get("RT_MAX_LAYER", "met5"),
        "@RT_CLOCK_MAX_LAYER@": os.environ.get("RT_CLOCK_MAX_LAYER", os.environ.get("RT_MAX_LAYER", "met5")),
        "@DRT_MIN_LAYER@": os.environ.get("DRT_MIN_LAYER", os.environ.get("RT_MIN_LAYER", "met1")),
        "@DRT_MAX_LAYER@": os.environ.get("DRT_MAX_LAYER", os.environ.get("RT_MAX_LAYER", "met5")),
        "@ROUTING_CORES@": os.environ.get("ROUTING_CORES", "2"),
        "@GRT_ALLOW_CONGESTION@": os.environ.get("GRT_ALLOW_CONGESTION", "false"),
        "@GRT_REPAIR_ANTENNAS@": os.environ.get("GRT_REPAIR_ANTENNAS", "false"),
    }

    for needle, value in replacements.items():
        text = text.replace(needle, value)

    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
