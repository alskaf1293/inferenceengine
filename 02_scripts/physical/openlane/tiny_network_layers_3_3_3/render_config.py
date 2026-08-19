#!/usr/bin/env python3
import os
import sys


def main() -> int:
    if len(sys.argv) != 5:
        print("usage: render_config.py TEMPLATE OUT WORK_DIR PC_LAYER_RUN_DIR", file=sys.stderr)
        return 2

    template, out, work_dir, pc_layer_run_dir = sys.argv[1:]
    with open(template, "r", encoding="utf-8") as f:
        text = f.read()

    pc_layer_macro_name = os.environ.get("PC_LAYER_MACRO_NAME", "pc_layer_k3_n3_m3")
    pc_layer_gds = os.environ.get(
        "PC_LAYER_GDS",
        f"{pc_layer_run_dir}/results/signoff/{pc_layer_macro_name}.gds",
    )
    pc_layer_lib = os.environ.get(
        "PC_LAYER_LIB",
        f"{pc_layer_run_dir}/results/signoff/{pc_layer_macro_name}.lib",
    )
    if "EXTRA_GDS_FILES" in os.environ:
        extra_gds_files = os.environ["EXTRA_GDS_FILES"]
    elif os.environ.get("OMIT_EXTRA_GDS", "false").lower() in {"1", "true", "yes"}:
        extra_gds_files = "[]"
    else:
        extra_gds_files = f'["{pc_layer_gds}"]'
    extra_lefs = os.environ.get("EXTRA_LEFS", f'["{work_dir}/pc_layer_k3_n3_m3_parent.lef"]')
    extra_libs = os.environ.get("EXTRA_LIBS", f'["{pc_layer_lib}"]')
    pin_order = os.environ.get("FP_PIN_ORDER_CFG", "")
    pin_order_line = f'"FP_PIN_ORDER_CFG": "{pin_order}",' if pin_order else ""
    top_verilog = os.environ.get("TOP_VERILOG", "tiny_network_layers_3_3_3.v")
    extra_verilog_files = [
        item.strip()
        for item in os.environ.get("EXTRA_VERILOG_FILES", "").split(",")
        if item.strip()
    ]
    verilog_files = [f"{work_dir}/src/{top_verilog}"]
    verilog_files.extend(f"{work_dir}/src/{item}" for item in extra_verilog_files)
    verilog_files_json = "[" + ",".join(f'"{item}"' for item in verilog_files) + "]"

    replacements = {
        "@DESIGN_NAME@": os.environ.get("DESIGN_NAME", "tiny_network_layers_3_3_3"),
        "@TOP_VERILOG@": top_verilog,
        "@VERILOG_FILES@": verilog_files_json,
        "@BLACKBOX_VERILOG@": os.environ.get("BLACKBOX_VERILOG", "pc_layer_k3_n3_m3_blackbox.v"),
        "@WORK_DIR@": work_dir,
        "@PC_LAYER_RUN_DIR@": pc_layer_run_dir,
        "@EXTRA_LEFS@": extra_lefs,
        "@PC_LAYER_GDS@": pc_layer_gds,
        "@EXTRA_GDS_FILES@": extra_gds_files,
        "@PC_LAYER_LIB@": pc_layer_lib,
        "@EXTRA_LIBS@": extra_libs,
        "@FP_PIN_ORDER_CFG_LINE@": pin_order_line,
        "@DIE_AREA@": os.environ.get("DIE_AREA", "0 0 33400 4000"),
        "@CORE_AREA@": os.environ.get("CORE_AREA", "100 100 33300 3900"),
        "@RUN_IRDROP_REPORT@": os.environ.get("RUN_IRDROP_REPORT", "false"),
        "@RUN_TAP_DECAP_INSERTION@": os.environ.get("RUN_TAP_DECAP_INSERTION", "true"),
        "@PL_RESIZER_DESIGN_OPTIMIZATIONS@": os.environ.get("PL_RESIZER_DESIGN_OPTIMIZATIONS", "1"),
        "@PL_RESIZER_TIMING_OPTIMIZATIONS@": os.environ.get("PL_RESIZER_TIMING_OPTIMIZATIONS", "1"),
        "@DRT_OPT_ITERS@": os.environ.get("DRT_OPT_ITERS", "16"),
        "@RT_MAX_LAYER@": os.environ.get("RT_MAX_LAYER", "met5"),
        "@RT_MIN_LAYER@": os.environ.get("RT_MIN_LAYER", "li1"),
        "@RT_CLOCK_MAX_LAYER@": os.environ.get("RT_CLOCK_MAX_LAYER", os.environ.get("RT_MAX_LAYER", "met5")),
        "@RT_CLOCK_MIN_LAYER@": os.environ.get("RT_CLOCK_MIN_LAYER", os.environ.get("RT_MIN_LAYER", "li1")),
        "@DRT_MAX_LAYER@": os.environ.get("DRT_MAX_LAYER", os.environ.get("RT_MAX_LAYER", "met5")),
        "@DRT_MIN_LAYER@": os.environ.get("DRT_MIN_LAYER", os.environ.get("RT_MIN_LAYER", "li1")),
        "@ROUTING_CORES@": os.environ.get("ROUTING_CORES", "4"),
        "@GRT_ALLOW_CONGESTION@": os.environ.get("GRT_ALLOW_CONGESTION", "true"),
        "@GRT_OVERFLOW_ITERS@": os.environ.get("GRT_OVERFLOW_ITERS", "50"),
        "@GRT_REPAIR_ANTENNAS@": os.environ.get("GRT_REPAIR_ANTENNAS", "false"),
        "@RUN_PDN@": os.environ.get("RUN_PDN", "true"),
        "@FP_PDN_CORE_RING@": os.environ.get("FP_PDN_CORE_RING", "1"),
        "@FP_PDN_ENABLE_MACROS_GRID@": os.environ.get("FP_PDN_ENABLE_MACROS_GRID", "1"),
        "@FP_PDN_ENABLE_RAILS@": os.environ.get("FP_PDN_ENABLE_RAILS", "1"),
        "@FP_PDN_CHECK_NODES@": os.environ.get("FP_PDN_CHECK_NODES", "1"),
        "@GLB_RESIZER_DESIGN_OPTIMIZATIONS@": os.environ.get("GLB_RESIZER_DESIGN_OPTIMIZATIONS", "1"),
        "@GLB_RESIZER_TIMING_OPTIMIZATIONS@": os.environ.get("GLB_RESIZER_TIMING_OPTIMIZATIONS", "1"),
        "@RUN_FILL_INSERTION@": os.environ.get("RUN_FILL_INSERTION", "true"),
    }

    for needle, value in replacements.items():
        text = text.replace(needle, value)

    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
