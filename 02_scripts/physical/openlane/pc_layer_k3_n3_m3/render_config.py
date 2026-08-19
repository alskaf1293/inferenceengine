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

    pin_order = os.environ.get("FP_PIN_ORDER_CFG", "")
    pin_order_line = f'"FP_PIN_ORDER_CFG": "{pin_order}",' if pin_order else ""

    replacements = {
        "@WORK_DIR@": work_dir,
        "@NEURON_RUN_DIR@": neuron_run_dir,
        "@NEURON_GDS@": os.environ.get("NEURON_GDS", f"{neuron_run_dir}/results/final/gds/{os.environ.get('NEURON_MACRO_NAME', 'neuron_core_single_back_n3m3')}.gds"),
        "@NEURON_LIB@": os.environ.get("NEURON_LIB", f"{neuron_run_dir}/results/final/lib/{os.environ.get('NEURON_MACRO_NAME', 'neuron_core_single_back_n3m3')}.lib"),
        "@FP_PIN_ORDER_CFG_LINE@": pin_order_line,
        "@DESIGN_NAME@": os.environ.get("DESIGN_NAME", "pc_layer_k3_n3_m3"),
        "@LAYER_SRC_FILE@": os.environ.get("LAYER_SRC_FILE", "pc_layer_k3_n3_m3.v"),
        "@NEURON_BLACKBOX_FILE@": os.environ.get("NEURON_BLACKBOX_FILE", "neuron_core_single_back_n3m3_blackbox.v"),
        "@NEURON_MACRO_NAME@": os.environ.get("NEURON_MACRO_NAME", "neuron_core_single_back_n3m3"),
        "@DIE_AREA@": os.environ.get("DIE_AREA", "0 0 7400 3400"),
        "@CORE_AREA@": os.environ.get("CORE_AREA", "100 100 7300 3300"),
        "@RUN_IRDROP_REPORT@": os.environ.get("RUN_IRDROP_REPORT", "false"),
        "@DRT_OPT_ITERS@": os.environ.get("DRT_OPT_ITERS", "4"),
        "@RT_MAX_LAYER@": os.environ.get("RT_MAX_LAYER", "met5"),
        "@RT_CLOCK_MAX_LAYER@": os.environ.get("RT_CLOCK_MAX_LAYER", os.environ.get("RT_MAX_LAYER", "met5")),
        "@DRT_MAX_LAYER@": os.environ.get("DRT_MAX_LAYER", os.environ.get("RT_MAX_LAYER", "met5")),
        "@GRT_ALLOW_CONGESTION@": os.environ.get("GRT_ALLOW_CONGESTION", "false"),
        "@GRT_REPAIR_ANTENNAS@": os.environ.get("GRT_REPAIR_ANTENNAS", "true"),
    }

    for needle, value in replacements.items():
        text = text.replace(needle, value)

    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
