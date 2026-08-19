#!/usr/bin/env python3
import sys
import os
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 5:
        print("usage: render_config.py TEMPLATE OUT REPO_ROOT WORK_DIR", file=sys.stderr)
        return 2

    template = Path(sys.argv[1])
    out = Path(sys.argv[2])
    repo_root = sys.argv[3]
    work_dir = sys.argv[4]

    text = template.read_text()
    text = text.replace("@REPO_ROOT@", repo_root)
    text = text.replace("@WORK_DIR@", work_dir)
    replacements = {
        "@DESIGN_NAME@": os.environ.get("DESIGN_NAME", "neuron_core_single_back_n3m3"),
        "@WRAPPER_FILE@": os.environ.get("WRAPPER_FILE", "neuron_core_single_back_n3m3_wrapper.v"),
        "@DRT_OPT_ITERS@": os.environ.get("DRT_OPT_ITERS", "4"),
        "@PL_RESIZER_DESIGN_OPTIMIZATIONS@": os.environ.get("PL_RESIZER_DESIGN_OPTIMIZATIONS", "1"),
        "@PL_RESIZER_TIMING_OPTIMIZATIONS@": os.environ.get("PL_RESIZER_TIMING_OPTIMIZATIONS", "0"),
        "@GLB_RESIZER_DESIGN_OPTIMIZATIONS@": os.environ.get("GLB_RESIZER_DESIGN_OPTIMIZATIONS", "0"),
        "@GLB_RESIZER_TIMING_OPTIMIZATIONS@": os.environ.get("GLB_RESIZER_TIMING_OPTIMIZATIONS", "0"),
    }
    for needle, value in replacements.items():
        text = text.replace(needle, value)
    out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
