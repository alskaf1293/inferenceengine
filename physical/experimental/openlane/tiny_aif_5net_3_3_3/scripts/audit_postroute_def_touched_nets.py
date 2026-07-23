#!/usr/bin/env python3
"""Map deleted GDS via instances from the patch audit back to routed DEF nets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


NET_RE = re.compile(r"^\s*-\s+(.+?)\s+\(")
VIA_RE = re.compile(r"\bNEW\s+met2\s+\(\s+(\d+)\s+(\d+)\s+\)\s+M2M3_PR\b")


def bbox_center(box: list[int]) -> tuple[int, int]:
    return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)


def parse_def_vias(def_path: Path) -> dict[tuple[int, int], list[str]]:
    coord_to_nets: dict[tuple[int, int], list[str]] = {}
    in_nets = False
    current_net: str | None = None
    for line in def_path.read_text(encoding="ascii", errors="ignore").splitlines():
        if line.startswith("NETS "):
            in_nets = True
            continue
        if line.startswith("END NETS"):
            break
        if not in_nets:
            continue
        match = NET_RE.match(line)
        if match:
            current_net = match.group(1)
        if current_net is None:
            continue
        for via_match in VIA_RE.finditer(line):
            coord = (int(via_match.group(1)), int(via_match.group(2)))
            coord_to_nets.setdefault(coord, []).append(current_net)
        if line.rstrip().endswith(";"):
            current_net = None
    return coord_to_nets


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-json", required=True)
    parser.add_argument("--def-file", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--md-out", required=True)
    args = parser.parse_args()

    audit = json.loads(Path(args.audit_json).read_text(encoding="ascii"))
    coord_to_nets = parse_def_vias(Path(args.def_file))

    touched = []
    for item in audit["changed_inst_refs"]:
        if item["child_cell"] != "VIA_M2M3_PR":
            continue
        for box in item.get("removed_bbox_samples", []):
            coord = bbox_center(box)
            touched.append({
                "child_cell": item["child_cell"],
                "bbox": box,
                "center": list(coord),
                "def_nets": coord_to_nets.get(coord, []),
            })

    unmatched = [item for item in touched if not item["def_nets"]]
    out = {
        "audit_json": args.audit_json,
        "def_file": args.def_file,
        "deleted_via_count": len(touched),
        "unmatched_deleted_via_count": len(unmatched),
        "deleted_vias": touched,
    }
    Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="ascii")

    lines = [
        "# Post-Route DEF Touched Nets Audit",
        "",
        f"GDS audit: `{args.audit_json}`",
        f"DEF: `{args.def_file}`",
        "",
        f"- Deleted `VIA_M2M3_PR` instances: `{len(touched)}`",
        f"- Unmatched deleted vias: `{len(unmatched)}`",
        "",
        "| Center | DEF Net(s) | BBox |",
        "| --- | --- | --- |",
    ]
    for item in touched:
        center = item["center"]
        nets = ", ".join(f"`{net}`" for net in item["def_nets"]) or "-"
        box = item["bbox"]
        lines.append(
            f"| `({center[0]}, {center[1]})` | {nets} | "
            f"`({box[0]}, {box[1]})-({box[2]}, {box[3]})` |"
        )
    lines.append("")
    Path(args.md_out).write_text("\n".join(lines), encoding="ascii")
    print(args.md_out)
    print(args.json_out)
    print(f"deleted_vias {len(touched)}")
    print(f"unmatched {len(unmatched)}")
    return 0 if not unmatched else 1


if __name__ == "__main__":
    raise SystemExit(main())
