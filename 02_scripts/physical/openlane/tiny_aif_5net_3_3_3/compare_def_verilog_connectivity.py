#!/usr/bin/env python3
"""Compare top-level DEF net pin membership against a Verilog netlist.

This is a lightweight LVS-style check for hardened macro-array signoff.  It
does not extract devices from GDS; it verifies that the routed DEF connectivity
matches the post-CTS/post-route Verilog instance pin connectivity.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


DEF_NET_RE = re.compile(r"^\s*-\s+(\S+)(.*?)(?:\+|;)", re.S)
DEF_PIN_RE = re.compile(r"\(\s+(\S+)\s+([^)]+?)\s+\)")
INST_RE = re.compile(r"^\s*(\S+)\s+(\S+)\s*\((.*?)\)\s*;", re.S | re.M)
CONN_RE = re.compile(r"\.(\S+?)\s*\((.*?)\)\s*(?:,|$)", re.S)
DECL_RE = re.compile(r"\b(?:input|output|inout)\s+(?:\[[^\]]+\]\s+)?([^;]+);")
RANGE_RE = re.compile(r"\[(\d+)\s*:\s*(\d+)\]")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text


def split_csv(text: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "," and depth == 0:
            item = "".join(cur).strip()
            if item:
                out.append(item)
            cur = []
        else:
            cur.append(ch)
    item = "".join(cur).strip()
    if item:
        out.append(item)
    return out


def normalize_net_name(name: str | None) -> str | None:
    if name is None:
        return None
    cleaned = name.strip()
    if cleaned.startswith("\\"):
        cleaned = cleaned[1:]
    return cleaned.replace("\\[", "[").replace("\\]", "]")


def parse_def(def_path: Path) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    text = def_path.read_text(encoding="ascii", errors="ignore")

    components: dict[str, str] = {}
    comp_match = re.search(r"\nCOMPONENTS\s+\d+\s*;(.*?)\nEND COMPONENTS", text, re.S)
    if comp_match:
        for line in comp_match.group(1).splitlines():
            match = re.match(r"\s*-\s+(\S+)\s+(\S+)\b", line)
            if match:
                components[match.group(1)] = match.group(2)

    nets: dict[tuple[str, str], str] = {}
    nets_match = re.search(r"\nNETS\s+\d+\s*;(.*?)\nEND NETS", text, re.S)
    if not nets_match:
        raise SystemExit(f"Missing NETS section in {def_path}")
    for block in re.split(r"\n\s*-\s+", "\n" + nets_match.group(1)):
        block = block.strip()
        if not block:
            continue
        if not block.startswith("-"):
            block = "- " + block
        header = block.split("+", 1)[0].split(";", 1)[0]
        match = re.match(r"-\s+(\S+)\s+(.*)", header, re.S)
        if not match:
            continue
        net = normalize_net_name(match.group(1))
        for inst, pin in DEF_PIN_RE.findall(match.group(2)):
            nets[(inst, " ".join(pin.split()))] = net
    return nets, components


def parse_top_ports(verilog_text: str) -> set[str]:
    ports: set[str] = set()
    for decl in DECL_RE.finditer(verilog_text):
        full = decl.group(0)
        names = decl.group(1)
        range_match = RANGE_RE.search(full)
        for raw_name in names.split(","):
            name = raw_name.strip()
            if not name:
                continue
            name = name.split("=")[0].strip()
            if range_match:
                left, right = map(int, range_match.groups())
                step = 1 if right >= left else -1
                for idx in range(left, right + step, step):
                    ports.add(f"{name}[{idx}]")
            else:
                ports.add(name)
    return ports


def parse_expr(expr: str) -> list[str]:
    expr = " ".join(expr.strip().split())
    if expr.startswith("{") and expr.endswith("}"):
        inner = expr[1:-1].strip()
        out: list[str] = []
        for item in split_csv(inner):
            out.extend(parse_expr(item))
        return out
    if not expr or expr in {"1'b0", "1'b1"}:
        return []
    return [normalize_net_name(expr.replace(" ", "")) or ""]


def verilog_pin_names(port: str, nets: list[str]) -> list[str]:
    if len(nets) <= 1:
        return [port]
    return [f"{port}[{idx}]" for idx in range(len(nets) - 1, -1, -1)]


def parse_verilog(verilog_path: Path) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    text = strip_comments(verilog_path.read_text(encoding="ascii", errors="ignore"))
    expected: dict[tuple[str, str], str] = {}
    inst_masters: dict[str, str] = {}

    for port in parse_top_ports(text):
        expected[("PIN", port)] = port

    for match in INST_RE.finditer(text):
        master, inst, body = match.groups()
        if master == "module":
            continue
        inst_masters[inst] = master
        for port, expr in CONN_RE.findall(body):
            nets = parse_expr(expr)
            pins = verilog_pin_names(port, nets)
            for pin, net in zip(pins, nets):
                expected[(inst, pin)] = net
    return expected, inst_masters


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--def-file", required=True)
    parser.add_argument("--verilog", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--md-out", required=True)
    parser.add_argument("--ignore-master", action="append", default=[])
    parser.add_argument("--ignore-pin", action="append", default=[])
    args = parser.parse_args()

    def_nets, def_components = parse_def(Path(args.def_file))
    verilog_nets, verilog_components = parse_verilog(Path(args.verilog))
    ignored_masters = set(args.ignore_master)
    ignored_pins = set(args.ignore_pin)

    def_filtered = {
        key: net
        for key, net in def_nets.items()
        if key[0] == "PIN" or def_components.get(key[0]) not in ignored_masters
    }
    verilog_filtered = {
        key: net
        for key, net in verilog_nets.items()
        if (
            key[1] not in ignored_pins
            and (key[0] == "PIN" or verilog_components.get(key[0]) not in ignored_masters)
        )
    }
    def_filtered = {
        key: net
        for key, net in def_filtered.items()
        if key[1] not in ignored_pins
    }

    mismatches = []
    for key in sorted(set(def_filtered) | set(verilog_filtered)):
        dnet = def_filtered.get(key)
        vnet = verilog_filtered.get(key)
        if dnet != vnet:
            mismatches.append({
                "instance": key[0],
                "pin": key[1],
                "def_net": dnet,
                "verilog_net": vnet,
            })

    def_only_components = sorted(set(def_components) - set(verilog_components))
    verilog_only_components = sorted(set(verilog_components) - set(def_components))
    ignored_components = sorted(
        name for name, master in def_components.items() if master in ignored_masters
    )

    out = {
        "def_file": args.def_file,
        "verilog": args.verilog,
        "ignored_masters": sorted(ignored_masters),
        "ignored_pins": sorted(ignored_pins),
        "ignored_components": ignored_components,
        "def_component_count": len(def_components),
        "verilog_component_count": len(verilog_components),
        "compared_def_pin_count": len(def_filtered),
        "compared_verilog_pin_count": len(verilog_filtered),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "def_only_components": def_only_components,
        "verilog_only_components": verilog_only_components,
    }
    Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="ascii")

    lines = [
        "# DEF vs Verilog Connectivity Compare",
        "",
        f"DEF: `{args.def_file}`",
        f"Verilog: `{args.verilog}`",
        "",
        f"- Ignored masters: `{', '.join(sorted(ignored_masters)) or 'none'}`",
        f"- Ignored pins: `{', '.join(sorted(ignored_pins)) or 'none'}`",
        f"- Ignored components: `{len(ignored_components)}`",
        f"- DEF components: `{len(def_components)}`",
        f"- Verilog components: `{len(verilog_components)}`",
        f"- Compared DEF pins: `{len(def_filtered)}`",
        f"- Compared Verilog pins: `{len(verilog_filtered)}`",
        f"- Mismatches: `{len(mismatches)}`",
        "",
    ]
    if mismatches:
        lines.extend([
            "| Instance | Pin | DEF Net | Verilog Net |",
            "| --- | --- | --- | --- |",
        ])
        for item in mismatches[:200]:
            lines.append(
                f"| `{item['instance']}` | `{item['pin']}` | "
                f"`{item['def_net']}` | `{item['verilog_net']}` |"
            )
    else:
        lines.append("All compared DEF pin connections match the Verilog netlist.")
    Path(args.md_out).write_text("\n".join(lines), encoding="ascii")

    print(args.md_out)
    print(args.json_out)
    print(f"mismatches {len(mismatches)}")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
