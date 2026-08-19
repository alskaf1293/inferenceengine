#!/usr/bin/env python3
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: patch_synth_for_aldffe.py IN_TCL OUT_TCL MAP_FILE", file=sys.stderr)
        return 2

    in_tcl = Path(sys.argv[1])
    out_tcl = Path(sys.argv[2])
    map_file = Path(sys.argv[3])

    text = in_tcl.read_text()
    needle = "dfflibmap -liberty $dfflib"
    insert = (
        "# Experimental mapping for Yosys async-load flops in neuron_core_single_back.\n"
        f"techmap -map {map_file}\n"
        "simplemap\n"
        "opt_clean -purge\n\n"
    )

    if str(map_file) in text:
        patched = text
    elif needle in text:
        patched = text.replace(needle, insert + needle, 1)
    else:
        print(f"could not find insertion point: {needle}", file=sys.stderr)
        return 1

    out_tcl.write_text(patched)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
