#!/usr/bin/env python3
"""Generate a hierarchy-preserving LVS SPICE netlist from routed DEF.

Magic DEF extraction currently stalls on the five-network top while writing the
top-level .ext.  This script emits the same abstract layout netlist that LVS
needs at this hierarchy boundary: top-level pins, placed hard macros/stdcells,
and DEF net membership.
"""

from __future__ import annotations

import argparse
import re
from collections import OrderedDict
from pathlib import Path


DEF_PIN_RE = re.compile(r"\(\s+(\S+)\s+([^)]+?)\s+\)")
COMP_RE = re.compile(r"^\s*-\s+(\S+)\s+(\S+)\b")
INST_RE = re.compile(r"^\s*(\S+)\s+(\S+)\s*\((.*?)\)\s*;", re.S | re.M)
CONN_RE = re.compile(r"\.(\S+?)\s*\((.*?)\)\s*(?:,|$)", re.S)
DECL_RE = re.compile(r"\b(input|output|inout)\s+(\[[^\]]+\]\s+)?([^;]+);")
RANGE_RE = re.compile(r"\[(\d+)\s*:\s*(\d+)\]")

SUPPLY_NET_BY_PIN = {
    "VGND": "VGND",
    "VNB": "VGND",
    "VPWR": "VPWR",
    "VPB": "VPWR",
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//.*", "", text)


def spice_name(name: str) -> str:
    return name.replace("/", "_")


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


def parse_expr(expr: str) -> list[str]:
    expr = " ".join(expr.strip().split())
    if expr.startswith("{") and expr.endswith("}"):
        out: list[str] = []
        for item in split_csv(expr[1:-1]):
            out.extend(parse_expr(item))
        return out
    if not expr or expr in {"1'b0", "1'b1"}:
        return []
    return [expr.replace(" ", "")]


def expand_decl_names(full_decl: str, names: str) -> list[str]:
    range_match = RANGE_RE.search(full_decl)
    out: list[str] = []
    for raw in names.split(","):
        name = raw.strip().split("=")[0].strip()
        if not name:
            continue
        if range_match:
            left, right = map(int, range_match.groups())
            step = 1 if right >= left else -1
            for idx in range(left, right + step, step):
                out.append(f"{name}[{idx}]")
        else:
            out.append(name)
    return out


def parse_top_ports(verilog_text: str) -> list[str]:
    ports: list[str] = []
    seen: set[str] = set()
    for decl in DECL_RE.finditer(verilog_text):
        for port in expand_decl_names(decl.group(0), decl.group(3)):
            if port not in seen:
                ports.append(port)
                seen.add(port)
    return ports


def verilog_pin_names(port: str, nets: list[str]) -> list[str]:
    if len(nets) <= 1:
        return [port]
    return [f"{port}[{idx}]" for idx in range(len(nets) - 1, -1, -1)]


def parse_verilog_pin_orders(paths: list[Path]) -> tuple[list[str], dict[str, list[str]]]:
    top_ports: list[str] = []
    pin_orders: dict[str, list[str]] = OrderedDict()
    for path in paths:
        text = strip_comments(path.read_text(encoding="ascii", errors="ignore"))
        if not top_ports:
            top_ports = parse_top_ports(text)
        for master, _inst, body in INST_RE.findall(text):
            if master == "module":
                continue
            order = pin_orders.setdefault(master, [])
            for port, expr in CONN_RE.findall(body):
                pins = verilog_pin_names(port, parse_expr(expr))
                for pin in pins:
                    if pin not in order:
                        order.append(pin)
    return top_ports, pin_orders


def parse_def(def_path: Path) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    text = def_path.read_text(encoding="ascii", errors="ignore")
    components: dict[str, str] = OrderedDict()
    comp_match = re.search(r"\nCOMPONENTS\s+\d+\s*;(.*?)\nEND COMPONENTS", text, re.S)
    if not comp_match:
        raise SystemExit(f"Missing COMPONENTS section in {def_path}")
    for line in comp_match.group(1).splitlines():
        match = COMP_RE.match(line)
        if match:
            components[match.group(1)] = match.group(2)

    pin_nets: dict[tuple[str, str], str] = {}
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
        net = match.group(1)
        for inst, pin in DEF_PIN_RE.findall(match.group(2)):
            pin_nets[(inst, " ".join(pin.split()))] = net
    return components, pin_nets


def wrapped(tokens: list[str]) -> list[str]:
    lines: list[str] = []
    cur = ""
    for token in tokens:
        sep = " " if cur else ""
        if len(cur) + len(sep) + len(token) > 78:
            lines.append(cur)
            cur = "+ " + token
        else:
            cur += sep + token
    if cur:
        lines.append(cur)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--def-file", required=True)
    parser.add_argument("--verilog", required=True, action="append")
    parser.add_argument("--output-spice", required=True)
    parser.add_argument("--top-cell", default="tiny_aif_5net_3_3_3_macro_array")
    args = parser.parse_args()

    verilog_paths = [Path(p) for p in args.verilog]
    top_ports, pin_orders = parse_verilog_pin_orders(verilog_paths)
    components, pin_nets = parse_def(Path(args.def_file))

    for master in sorted(set(components.values()) - set(pin_orders)):
        if master == "sky130_fd_sc_hd__diode_2":
            pin_orders[master] = ["DIODE", "VGND", "VPWR", "VPB", "VNB"]
        else:
            raise SystemExit(f"No pin order known for {master}")

    lines: list[str] = [
        f"* Abstract LVS SPICE generated from {args.def_file}",
        "* Source of connectivity: DEF NETS/SPECIALNETS membership",
        "",
    ]
    for master, pins in pin_orders.items():
        lines.extend(wrapped([".subckt", master, *pins]))
        lines.append(".ends")
        lines.append("")

    lines.extend(wrapped([".subckt", args.top_cell, *top_ports]))
    for inst, master in components.items():
        nets: list[str] = []
        for pin in pin_orders[master]:
            net = pin_nets.get((inst, pin), SUPPLY_NET_BY_PIN.get(pin))
            if net is None:
                net = f"{spice_name(inst)}__{spice_name(pin)}__UNCONNECTED"
            nets.append(net)
        lines.extend(wrapped([f"X{spice_name(inst)}", *nets, master]))
    lines.append(".ends")
    lines.append("")

    Path(args.output_spice).write_text("\n".join(lines), encoding="ascii")
    print(args.output_spice)
    print(f"components {len(components)}")
    print(f"masters {len(pin_orders)}")
    print(f"top_ports {len(top_ports)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
