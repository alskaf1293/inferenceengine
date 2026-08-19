#!/usr/bin/env python3
"""Audit the five-network post-route GDS patch against its baseline GDS.

This is intentionally narrower than LVS. It checks whether layout differences
are confined to the cells/layers the DRC cleanup patches were expected to edit,
and emits machine-readable JSON plus a short Markdown report.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pya


TOP = "tiny_aif_5net_3_3_3_macro_array"
PARENT = "tiny_network_layers_3_3_3_mortality_serial32_parent_clean"


def layer_key(info: pya.LayerInfo) -> str:
    return f"{info.layer}/{info.datatype}"


def bbox_tuple(box: pya.Box) -> tuple[int, int, int, int]:
    return (box.left, box.bottom, box.right, box.top)


def bbox_union(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int] | None:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def bbox_area(box: tuple[int, int, int, int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def fmt_box(box: tuple[int, int, int, int] | None, dbu: float) -> str:
    if box is None:
        return "-"
    return (
        f"({box[0] * dbu:.3f},{box[1] * dbu:.3f})-"
        f"({box[2] * dbu:.3f},{box[3] * dbu:.3f})"
    )


def collect(layout: pya.Layout) -> dict:
    cells: dict[str, dict] = {}
    for cell in layout.each_cell():
        layer_stats: dict[str, dict] = {}
        for li in layout.layer_indices():
            shapes = cell.shapes(li)
            info = layout.get_info(li)
            boxes: list[tuple[int, int, int, int]] = []
            text_count = 0
            for shape in shapes.each():
                if shape.is_text():
                    text_count += 1
                    continue
                box = bbox_tuple(shape.bbox())
                if box[2] > box[0] and box[3] > box[1]:
                    boxes.append(box)
            if boxes or text_count:
                counts = Counter(boxes)
                layer_stats[layer_key(info)] = {
                    "shape_count": len(boxes),
                    "text_count": text_count,
                    "bbox_area_sum_dbu2": sum(bbox_area(b) for b in boxes),
                    "bbox_union": bbox_union(boxes),
                    "bbox_counter": counts,
                }
        inst_refs = Counter()
        inst_boxes = Counter()
        for inst in cell.each_inst():
            child_name = inst.cell.name
            inst_refs[child_name] += 1
            inst_boxes[child_name, bbox_tuple(inst.bbox())] += 1
        cells[cell.name] = {
            "layers": layer_stats,
            "inst_refs": dict(inst_refs),
            "inst_boxes": inst_boxes,
        }
    return cells


def allowed_layer_change(cell: str, layer: str) -> bool:
    if cell == TOP and layer.startswith(("70/", "71/")):
        return layer not in {"70/5", "70/44", "71/5", "71/44"}
    if cell == PARENT and layer in {"68/4", "69/4"}:
        return True
    if cell.startswith("VIA_M3M4"):
        return True
    if cell.startswith("VIA_via5_6") and layer in {"71/20", "71/44"}:
        return True
    return False


def allowed_inst_change(parent_cell: str, child_cell: str, before: int, after: int) -> bool:
    if parent_cell == TOP and child_cell.startswith("VIA_M2M3") and after <= before:
        return True
    return False


def layer_diff(before: dict, after: dict) -> dict:
    before_boxes = before.get("bbox_counter", Counter())
    after_boxes = after.get("bbox_counter", Counter())
    removed = list((before_boxes - after_boxes).elements())
    added = list((after_boxes - before_boxes).elements())
    out = {
        "before_shape_count": before.get("shape_count", 0),
        "after_shape_count": after.get("shape_count", 0),
        "before_text_count": before.get("text_count", 0),
        "after_text_count": after.get("text_count", 0),
        "before_bbox_area_sum_dbu2": before.get("bbox_area_sum_dbu2", 0),
        "after_bbox_area_sum_dbu2": after.get("bbox_area_sum_dbu2", 0),
        "before_bbox_union": before.get("bbox_union"),
        "after_bbox_union": after.get("bbox_union"),
        "removed_bbox_count": len(removed),
        "added_bbox_count": len(added),
        "removed_bbox_samples": removed[:8],
        "added_bbox_samples": added[:8],
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-gds", required=True)
    parser.add_argument("--candidate-gds", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--md-out", required=True)
    args = parser.parse_args()

    baseline = pya.Layout()
    candidate = pya.Layout()
    baseline.read(args.baseline_gds)
    candidate.read(args.candidate_gds)
    if baseline.dbu != candidate.dbu:
        raise SystemExit(f"DBU mismatch: {baseline.dbu} vs {candidate.dbu}")

    before = collect(baseline)
    after = collect(candidate)
    dbu = baseline.dbu

    changed_layers = []
    unexpected_layers = []
    all_cells = sorted(set(before) | set(after))
    for cell in all_cells:
        before_layers = before.get(cell, {}).get("layers", {})
        after_layers = after.get(cell, {}).get("layers", {})
        for layer in sorted(set(before_layers) | set(after_layers)):
            b = before_layers.get(layer, {})
            a = after_layers.get(layer, {})
            diff = layer_diff(b, a)
            if (
                diff["before_shape_count"] == diff["after_shape_count"]
                and diff["before_text_count"] == diff["after_text_count"]
                and diff["before_bbox_area_sum_dbu2"] == diff["after_bbox_area_sum_dbu2"]
                and diff["removed_bbox_count"] == 0
                and diff["added_bbox_count"] == 0
            ):
                continue
            diff["cell"] = cell
            diff["layer"] = layer
            diff["allowed"] = allowed_layer_change(cell, layer)
            changed_layers.append(diff)
            if not diff["allowed"]:
                unexpected_layers.append(diff)

    changed_insts = []
    unexpected_insts = []
    for cell in all_cells:
        before_refs = Counter(before.get(cell, {}).get("inst_refs", {}))
        after_refs = Counter(after.get(cell, {}).get("inst_refs", {}))
        before_boxes = Counter(before.get(cell, {}).get("inst_boxes", {}))
        after_boxes = Counter(after.get(cell, {}).get("inst_boxes", {}))
        for child in sorted(set(before_refs) | set(after_refs)):
            b = before_refs.get(child, 0)
            a = after_refs.get(child, 0)
            if b == a:
                continue
            removed_boxes = [
                box for (name, box), count in (before_boxes - after_boxes).items()
                if name == child
                for _ in range(count)
            ]
            added_boxes = [
                box for (name, box), count in (after_boxes - before_boxes).items()
                if name == child
                for _ in range(count)
            ]
            item = {
                "parent_cell": cell,
                "child_cell": child,
                "before": b,
                "after": a,
                "allowed": allowed_inst_change(cell, child, b, a),
                "removed_bbox_count": len(removed_boxes),
                "added_bbox_count": len(added_boxes),
                "removed_bbox_samples": removed_boxes[:8],
                "added_bbox_samples": added_boxes[:8],
            }
            changed_insts.append(item)
            if not item["allowed"]:
                unexpected_insts.append(item)

    text_changes = [
        d for d in changed_layers
        if d["before_text_count"] != d["after_text_count"]
    ]

    report = {
        "baseline_gds": args.baseline_gds,
        "candidate_gds": args.candidate_gds,
        "dbu": dbu,
        "changed_layer_count": len(changed_layers),
        "unexpected_layer_count": len(unexpected_layers),
        "changed_inst_ref_count": len(changed_insts),
        "unexpected_inst_ref_count": len(unexpected_insts),
        "text_change_count": len(text_changes),
        "changed_layers": changed_layers,
        "unexpected_layers": unexpected_layers,
        "changed_inst_refs": changed_insts,
        "unexpected_inst_refs": unexpected_insts,
        "text_changes": text_changes,
    }

    Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="ascii")

    lines = [
        "# Post-Route GDS Patch Audit",
        "",
        f"Baseline: `{args.baseline_gds}`",
        f"Candidate: `{args.candidate_gds}`",
        "",
        "## Summary",
        "",
        f"- Changed cell/layer entries: `{len(changed_layers)}`",
        f"- Unexpected cell/layer entries: `{len(unexpected_layers)}`",
        f"- Changed instance-reference entries: `{len(changed_insts)}`",
        f"- Unexpected instance-reference entries: `{len(unexpected_insts)}`",
        f"- Text/label count changes: `{len(text_changes)}`",
        "",
        "## Changed Layers",
        "",
        "| Allowed | Cell | Layer | Shapes | BBox Area | Removed BBoxes | Added BBoxes | Union Before | Union After |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for item in changed_layers:
        shape_delta = item["after_shape_count"] - item["before_shape_count"]
        area_delta = item["after_bbox_area_sum_dbu2"] - item["before_bbox_area_sum_dbu2"]
        lines.append(
            f"| {item['allowed']} | `{item['cell']}` | `{item['layer']}` | "
            f"{shape_delta:+d} | {area_delta:+d} | {item['removed_bbox_count']} | "
            f"{item['added_bbox_count']} | {fmt_box(item['before_bbox_union'], dbu)} | "
            f"{fmt_box(item['after_bbox_union'], dbu)} |"
        )
    lines.extend(["", "## Changed Instance References", ""])
    if changed_insts:
        lines.extend([
        "| Allowed | Parent | Child | Before | After | Removed BBox Samples |",
        "| --- | --- | --- | ---: | ---: | --- |",
        ])
        for item in changed_insts:
            sample = ", ".join(fmt_box(box, dbu) for box in item["removed_bbox_samples"])
            lines.append(
                f"| {item['allowed']} | `{item['parent_cell']}` | "
                f"`{item['child_cell']}` | {item['before']} | {item['after']} | {sample} |"
            )
    else:
        lines.append("No instance-reference count changes.")
    lines.extend(["", "## Unexpected", ""])
    if unexpected_layers or unexpected_insts or text_changes:
        lines.append("Unexpected changes were found; inspect the JSON report.")
    else:
        lines.append("No unexpected layer, instance-reference, or text/label count changes found.")
    lines.append("")
    Path(args.md_out).write_text("\n".join(lines), encoding="ascii")
    print(args.md_out)
    print(args.json_out)
    print(f"unexpected_layers {len(unexpected_layers)}")
    print(f"unexpected_inst_refs {len(unexpected_insts)}")
    print(f"text_changes {len(text_changes)}")
    return 0 if not unexpected_layers and not unexpected_insts and not text_changes else 1


if __name__ == "__main__":
    raise SystemExit(main())
