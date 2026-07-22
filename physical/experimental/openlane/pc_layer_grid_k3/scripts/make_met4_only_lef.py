#!/usr/bin/env python3
"""Create a parent-integration LEF abstract for the neuron macro.

The hardened neuron LEF exports many internal VPWR/VGND met4/met5 stripe shapes.
At the pc_layer parent level, OpenROAD treated those as disconnected PDN islands
during IR setup. The working parent model exposes only the first met4 vertical
VPWR/VGND stripe as the macro power pins, matching OpenLane's macro-PDN pattern:
parent met5 straps cross the macro and via down to macro met4 straps.

The parent detailed router can still try to use exposed met4 space near the
macro edge for ordinary signal routes. For this integration experiment, add a
small left-edge met4 keepout before the two exported power-pin stripes.
"""

import re
import sys
import os
from pathlib import Path


PIN_RE = re.compile(r"  PIN (VGND|VPWR)\n.*?  END \1\n", re.S)
MET4_PORT_RE = re.compile(
    r"    PORT\n"
    r"      LAYER met4 ;\n"
    r"        RECT [^;]+ ;\n"
    r"    END\n",
    re.S,
)
MET4_LAYER_RE = re.compile(
    r"      LAYER met4 ;\n"
    r"(?P<rects>(?:        RECT [^;]+ ;\n)+)",
    re.S,
)
OBS_RE = re.compile(r"  OBS\n", re.S)
OBS_BLOCK_RE = re.compile(r"  OBS\n(?P<body>.*?)  END\nEND (?P<macro>[^\s]+)\n", re.S)
OBS_LAYER_RE = re.compile(
    r"      LAYER (?P<layer>[^ ]+) ;\n"
    r"(?P<rects>(?:        RECT [^;]+ ;\n)+)",
    re.S,
)
SIZE_RE = re.compile(r"  SIZE (?P<w>[0-9.]+) BY (?P<h>[0-9.]+) ;")
MACRO_RE = re.compile(r"\bMACRO (?P<macro>[^\s]+)\b")
PIN_BLOCK_RE = re.compile(r"  PIN (?P<pin>[^\n]+)\n.*?  END (?P=pin)\n", re.S)
PIN_DIRECTION_RE = re.compile(r"    DIRECTION (?P<direction>[^;]+) ;")
PIN_USE_RE = re.compile(r"    USE (?P<use>[^;]+) ;")

DEFAULT_MET4_EDGE_BLOCKAGE_WIDTH = "16.000"

DEFAULT_BOUNDARY_PIN_GROUPS = {
    "N": ["theta_flat"],
    "S": ["x_obs_flat", "x_set_en_vec"],
    "E": [
        "x_state_flat",
        "back_matrix_kn_flat",
        "back_matrix_nk_flat",
        "busy_o",
        "done_o",
        "back_up_valid_o",
    ],
    "W": [
        "x_up_flat",
        "back_from_down_flat",
        "alpha_ieee",
        "gamma_ieee",
        "clk",
        "rst_n",
        "start_tick",
        "state_reset_i",
    ],
}

DEFAULT_BOUNDARY_PIN_BANDS = {
    "W": [
        ("back_from_down_flat", 20.0, 1850.0),
        ("x_up_flat", 2420.0, 3380.0),
        ("clk", 1960.0, 1960.0),
        ("rst_n", 2070.0, 2070.0),
        ("start_tick", 2180.0, 2180.0),
        ("state_reset_i", 2290.0, 2290.0),
        ("alpha_ieee", 1960.0, 2180.0),
        ("gamma_ieee", 2180.0, 2400.0),
    ],
    "E": [
        ("back_matrix_kn_flat", 20.0, 1260.0),
        ("back_matrix_nk_flat", 1500.0, 2740.0),
        ("x_state_flat", 2940.0, 3380.0),
        ("busy_o", 2810.0, 2810.0),
        ("done_o", 2860.0, 2860.0),
        ("back_up_valid_o", 2910.0, 2910.0),
    ],
    "S": [
        ("x_obs_flat", 20.0, 8200.0),
        ("x_set_en_vec", 8800.0, 9800.0),
    ],
    "N": [
        ("theta_flat", 20.0, 10380.0),
    ],
}


def met4_edge_blockage() -> str:
    width = os.environ.get("MET4_EDGE_BLOCKAGE_WIDTH", DEFAULT_MET4_EDGE_BLOCKAGE_WIDTH)
    float(width)
    return (
        "      LAYER met4 ;\n"
        f"        RECT 0.000 0.000 {width} 2600.000 ;\n"
    )


def met4_edge_band_blockage() -> str:
    width = os.environ.get("MET4_EDGE_BLOCKAGE_WIDTH", DEFAULT_MET4_EDGE_BLOCKAGE_WIDTH)
    bands = os.environ.get("MET4_EDGE_BLOCKAGE_BANDS", "900.000:1250.000,2300.000:2550.000")
    float(width)
    lines = ["      LAYER met4 ;\n"]
    for band in bands.split(","):
        y0, y1 = band.split(":", 1)
        float(y0)
        float(y1)
        lines.append(f"        RECT 0.000 {y0} {width} {y1} ;\n")
    return "".join(lines)


def met4_custom_blockages() -> str:
    rects = os.environ.get("MET4_CUSTOM_BLOCKAGES", "")
    lines = ["      LAYER met4 ;\n"]
    for rect in rects.split(","):
        rect = rect.strip()
        if not rect:
            continue
        fields = rect.split(":")
        if len(fields) != 4:
            raise ValueError("MET4_CUSTOM_BLOCKAGES entries must be x0:y0:x1:y1")
        x0, y0, x1, y1 = fields
        float(x0)
        float(y0)
        float(x1)
        float(y1)
        lines.append(f"        RECT {x0} {y0} {x1} {y1} ;\n")
    return "".join(lines) if len(lines) > 1 else ""


def parse_ranges(value: str) -> list[tuple[float, float]]:
    ranges = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        lo, hi = item.split(":", 1)
        lo_f = float(lo)
        hi_f = float(hi)
        if hi_f <= lo_f:
            raise ValueError("channel ranges must be lo:hi with hi > lo")
        ranges.append((lo_f, hi_f))
    return ranges


def clipped_ranges(
    ranges: list[tuple[float, float]], lo: float, hi: float
) -> list[tuple[float, float]]:
    clipped = []
    for r_lo, r_hi in ranges:
        r_lo = max(lo, r_lo)
        r_hi = min(hi, r_hi)
        if r_hi > r_lo:
            clipped.append((r_lo, r_hi))
    return clipped


def channelized_rects(
    layer: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    vertical_channels: list[tuple[float, float]],
    horizontal_channels: list[tuple[float, float]],
) -> list[str]:
    xs = [x0, x1]
    ys = [y0, y1]
    for lo, hi in vertical_channels:
        xs.extend([lo, hi])
    for lo, hi in horizontal_channels:
        ys.extend([lo, hi])
    xs = sorted(set(v for v in xs if x0 <= v <= x1))
    ys = sorted(set(v for v in ys if y0 <= v <= y1))

    lines = [f"      LAYER {layer} ;\n"]
    for xa, xb in zip(xs, xs[1:]):
        if xb <= xa:
            continue
        xc = (xa + xb) / 2
        in_vertical = any(lo <= xc <= hi for lo, hi in vertical_channels)
        for ya, yb in zip(ys, ys[1:]):
            if yb <= ya:
                continue
            yc = (ya + yb) / 2
            in_horizontal = any(lo <= yc <= hi for lo, hi in horizontal_channels)
            if in_vertical or in_horizontal:
                continue
            lines.append(f"        RECT {xa:.3f} {ya:.3f} {xb:.3f} {yb:.3f} ;\n")
    return lines


def edge_open_rects(
    layer: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    edge_keepout: float,
) -> list[str]:
    """Block only macro-center routing while leaving simple edge corridors open."""

    if edge_keepout <= 0:
        raise ValueError("OBS_EDGE_OPEN_KEEP_OUT must be positive")
    if edge_keepout * 2 >= (x1 - x0) or edge_keepout * 2 >= (y1 - y0):
        raise ValueError("OBS_EDGE_OPEN_KEEP_OUT leaves no central blockage")
    return [
        f"      LAYER {layer} ;\n",
        f"        RECT {x0 + edge_keepout:.3f} {y0 + edge_keepout:.3f} "
        f"{x1 - edge_keepout:.3f} {y1 - edge_keepout:.3f} ;\n",
    ]


def collapsed_parent_obs(text: str) -> str:
    """Replace dense internal OBS with coarse parent-routing blockages.

    Magic-generated macro abstracts can expose thousands of internal lower-layer
    shapes. At a parent level with many macro instances, detailed route spends a
    long time expanding and querying those shapes even though all we need is:
    keep parent routes out of the macro interior, keep boundary signal pins
    accessible, and preserve selected macro metal obstructions such as met4 PDN.
    """

    size_match = SIZE_RE.search(text)
    if not size_match:
        raise ValueError("missing macro SIZE")
    width = float(size_match.group("w"))
    height = float(size_match.group("h"))
    inset = float(os.environ.get("OBS_COLLAPSE_INSET", "8.000"))
    if inset <= 0 or inset * 2 >= width or inset * 2 >= height:
        raise ValueError("OBS_COLLAPSE_INSET must leave a positive interior")

    collapse_layers = [
        layer.strip()
        for layer in os.environ.get(
            "OBS_COLLAPSE_LAYERS",
            "li1,mcon,met1,via,met2,via2,met3,via3",
        ).split(",")
        if layer.strip()
    ]
    preserve_layers = {
        layer.strip()
        for layer in os.environ.get("OBS_PRESERVE_LAYERS", "met4").split(",")
        if layer.strip()
    }
    channel_layers = {
        layer.strip()
        for layer in os.environ.get("OBS_CHANNEL_LAYERS", "").split(",")
        if layer.strip()
    }
    edge_open_layers = {
        layer.strip()
        for layer in os.environ.get("OBS_EDGE_OPEN_LAYERS", "").split(",")
        if layer.strip()
    }
    edge_keepout = float(os.environ.get("OBS_EDGE_OPEN_KEEP_OUT", "900.000"))
    vertical_channels = clipped_ranges(
        parse_ranges(os.environ.get("OBS_VERTICAL_CHANNELS", "")),
        inset,
        width - inset,
    )
    horizontal_channels = clipped_ranges(
        parse_ranges(os.environ.get("OBS_HORIZONTAL_CHANNELS", "")),
        inset,
        height - inset,
    )

    def repl(match: re.Match[str]) -> str:
        body = match.group("body")
        preserved = []
        for layer_match in OBS_LAYER_RE.finditer(body):
            if layer_match.group("layer") in preserve_layers:
                preserved.append(layer_match.group(0))

        lines = ["  OBS\n"]
        for layer in collapse_layers:
            if layer in edge_open_layers:
                lines.extend(
                    edge_open_rects(
                        layer,
                        inset,
                        inset,
                        width - inset,
                        height - inset,
                        edge_keepout,
                    )
                )
            elif layer in channel_layers:
                lines.extend(
                    channelized_rects(
                        layer,
                        inset,
                        inset,
                        width - inset,
                        height - inset,
                        vertical_channels,
                        horizontal_channels,
                    )
                )
            else:
                lines.append(f"      LAYER {layer} ;\n")
                lines.append(
                    f"        RECT {inset:.3f} {inset:.3f} "
                    f"{width - inset:.3f} {height - inset:.3f} ;\n"
                )
        lines.extend(preserved)
        lines.append("  END\n")
        lines.append(f"END {match.group('macro')}\n")
        return "".join(lines)

    text, count = OBS_BLOCK_RE.subn(repl, text, count=1)
    if count != 1:
        raise ValueError("missing OBS block")
    return text


def pin_sort_key(pin: str) -> tuple[str, int, str]:
    match = re.fullmatch(r"(?P<base>[^\[]+)\[(?P<idx>[0-9]+)\]", pin)
    if match:
        return (match.group("base"), int(match.group("idx")), "")
    return (pin, -1, pin)


def pin_matches_group(pin: str, group: str) -> bool:
    return pin == group or pin.startswith(f"{group}[")


def group_side_overrides() -> dict[str, str]:
    overrides: dict[str, str] = {}
    value = os.environ.get("BOUNDARY_PIN_GROUP_SIDE_OVERRIDES", "")
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        group, side = item.split(":", 1)
        side = side.strip().upper()
        if side not in DEFAULT_BOUNDARY_PIN_GROUPS:
            raise ValueError("BOUNDARY_PIN_GROUP_SIDE_OVERRIDES side must be N/S/E/W")
        overrides[group.strip()] = side
    return overrides


def snap(value: float) -> float:
    grid = float(os.environ.get("BOUNDARY_PIN_GRID", "0.005"))
    return round(value / grid) * grid


def snap_track(value: float, axis: str, layer: str) -> float:
    """Snap a coordinate to an approximate routing track.

    OpenLane/OpenROAD's detailed router is much happier when macro boundary pins
    are centered on routing tracks. These defaults match the coarse SKY130 upper
    metal pitch used by this experiment, and can be overridden per run.
    """

    if os.environ.get("BOUNDARY_PIN_TRACK_SNAP", "false").lower() not in {"1", "true", "yes"}:
        return snap(value)
    layer_key = layer.upper()
    axis_key = axis.upper()
    pitch = float(
        os.environ.get(
            f"BOUNDARY_PIN_{layer_key}_{axis_key}_TRACK_PITCH",
            os.environ.get(f"BOUNDARY_PIN_{axis_key}_TRACK_PITCH", "0.920"),
        )
    )
    offset = float(
        os.environ.get(
            f"BOUNDARY_PIN_{layer_key}_{axis_key}_TRACK_OFFSET",
            os.environ.get(f"BOUNDARY_PIN_{axis_key}_TRACK_OFFSET", "0.460"),
        )
    )
    if pitch <= 0:
        raise ValueError("track pitch must be positive")
    return snap(offset + round((value - offset) / pitch) * pitch)


def boundary_pin_layer(side: str) -> str:
    return os.environ.get(f"BOUNDARY_PIN_{side}_LAYER", os.environ.get("BOUNDARY_PIN_LAYER", "met4"))


def track_snapped_span(center: float, span: float, lo: float, hi: float, axis: str, layer: str) -> tuple[float, float]:
    center = max(lo, min(hi, snap_track(center, axis, layer)))
    half = span / 2
    a = center - half
    b = center + half
    if a < lo:
        b = min(hi, b + (lo - a))
        a = lo
    if b > hi:
        a = max(lo, a - (b - hi))
        b = hi
    return snap(a), snap(b)


def boundary_pin_port(side: str, index: int, count: int, width: float, height: float) -> str:
    layer = boundary_pin_layer(side)
    pin_width = float(os.environ.get("BOUNDARY_PIN_WIDTH", "0.280"))
    pin_depth = float(os.environ.get("BOUNDARY_PIN_DEPTH", "0.480"))
    margin = float(os.environ.get("BOUNDARY_PIN_MARGIN", "20.000"))
    if count <= 1:
        fraction = 0.5
    else:
        fraction = index / (count - 1)

    if side in {"N", "S"}:
        x = margin + fraction * (width - 2 * margin)
        x0, x1 = track_snapped_span(x, pin_width, 0.0, width, "x", layer)
        if side == "N":
            y0, y1 = height - pin_depth, height
        else:
            y0, y1 = 0.0, pin_depth
    else:
        y = margin + fraction * (height - 2 * margin)
        y0, y1 = track_snapped_span(y, pin_width, 0.0, height, "y", layer)
        if side == "E":
            x0, x1 = width - pin_depth, width
        else:
            x0, x1 = 0.0, pin_depth

    x0 = snap(x0)
    y0 = snap(y0)
    x1 = snap(x1)
    y1 = snap(y1)
    return (
        "    PORT\n"
        f"      LAYER {layer} ;\n"
        f"        RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;\n"
        "    END\n"
    )


def boundary_pin_port_at(side: str, coord: float, width: float, height: float) -> str:
    layer = boundary_pin_layer(side)
    pin_width = float(os.environ.get("BOUNDARY_PIN_WIDTH", "0.920"))
    pin_depth = float(os.environ.get("BOUNDARY_PIN_DEPTH", "0.920"))

    if side in {"N", "S"}:
        x = coord
        x0, x1 = track_snapped_span(x, pin_width, 0.0, width, "x", layer)
        if side == "N":
            y0, y1 = height - pin_depth, height
        else:
            y0, y1 = 0.0, pin_depth
    else:
        y = coord
        y0, y1 = track_snapped_span(y, pin_width, 0.0, height, "y", layer)
        if side == "E":
            x0, x1 = width - pin_depth, width
        else:
            x0, x1 = 0.0, pin_depth

    x0 = snap(x0)
    y0 = snap(y0)
    x1 = snap(x1)
    y1 = snap(y1)
    return (
        "    PORT\n"
        f"      LAYER {layer} ;\n"
        f"        RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;\n"
        "    END\n"
    )


def band_coordinate(index: int, count: int, lo: float, hi: float, limit: float) -> float:
    lo = max(0.0, min(limit, lo))
    hi = max(0.0, min(limit, hi))
    if count <= 1 or hi <= lo:
        return (lo + hi) / 2
    return lo + (index / (count - 1)) * (hi - lo)


def pin_band_map(pin_sides: dict[str, str], width: float, height: float) -> dict[str, tuple[str, float]]:
    side_pins = {
        side: [pin for pin, pin_side in pin_sides.items() if pin_side == side]
        for side in DEFAULT_BOUNDARY_PIN_GROUPS
    }
    pin_locations: dict[str, tuple[str, float]] = {}
    for side, bands in DEFAULT_BOUNDARY_PIN_BANDS.items():
        side_limit = width if side in {"N", "S"} else height
        remaining = set(side_pins.get(side, []))
        for group, lo, hi in bands:
            pins_for_group = sorted(
                [pin for pin in remaining if pin_matches_group(pin, group)],
                key=pin_sort_key,
            )
            for index, pin in enumerate(pins_for_group):
                pin_locations[pin] = (
                    side,
                    band_coordinate(index, len(pins_for_group), lo, hi, side_limit),
                )
            remaining.difference_update(pins_for_group)
        if remaining:
            fallback_lo = float(os.environ.get("BOUNDARY_PIN_MARGIN", "20.000"))
            fallback_hi = side_limit - fallback_lo
            for index, pin in enumerate(sorted(remaining, key=pin_sort_key)):
                pin_locations[pin] = (
                    side,
                    band_coordinate(index, len(remaining), fallback_lo, fallback_hi, side_limit),
                )
    return pin_locations


def synthesize_boundary_signal_pins(text: str) -> str:
    """Replace signal pin geometry with one simple edge pin per port.

    This is a parent-routing abstract only. It preserves every logical port but
    removes Magic/OpenROAD's detailed internal pin shapes from the parent view.
    The default grouping matches pc_layer_k3_n3_m3's full predictive-coding
    interface: forward/update buses on west/east, observations on south, and
    theta on north.
    """

    size_match = SIZE_RE.search(text)
    if not size_match:
        raise ValueError("missing macro SIZE")
    width = float(size_match.group("w"))
    height = float(size_match.group("h"))

    pins: dict[str, re.Match[str]] = {}
    pin_sides: dict[str, str] = {}
    for match in PIN_BLOCK_RE.finditer(text):
        pin = match.group("pin")
        pins[pin] = match
        if pin in {"VGND", "VPWR"}:
            continue
        overrides = group_side_overrides()
        for group, side in overrides.items():
            if pin_matches_group(pin, group):
                pin_sides[pin] = side
                break
        if pin in pin_sides:
            continue
        for side, groups in DEFAULT_BOUNDARY_PIN_GROUPS.items():
            if any(pin_matches_group(pin, group) for group in groups):
                pin_sides[pin] = side
                break

    missing = sorted(pin for pin in pins if pin not in {"VGND", "VPWR"} and pin not in pin_sides)
    if missing:
        raise ValueError(f"unassigned boundary pins: {missing[:8]}")

    banded_layout = os.environ.get("BOUNDARY_PIN_LAYOUT", "").lower() in {"banded", "bands"}
    if banded_layout:
        pin_locations = pin_band_map(pin_sides, width, height)
    else:
        side_pins = {
            side: sorted(
                [pin for pin, pin_side in pin_sides.items() if pin_side == side],
                key=pin_sort_key,
            )
            for side in DEFAULT_BOUNDARY_PIN_GROUPS
        }
        side_index = {
            pin: (side, index, len(side_pins[side]))
            for side, pins_for_side in side_pins.items()
            for index, pin in enumerate(pins_for_side)
        }

    def repl(match: re.Match[str]) -> str:
        pin = match.group("pin")
        if pin in {"VGND", "VPWR"}:
            return match.group(0)
        direction_match = PIN_DIRECTION_RE.search(match.group(0))
        direction = direction_match.group("direction") if direction_match else "INOUT"
        use_match = PIN_USE_RE.search(match.group(0))
        use = use_match.group("use") if use_match else "SIGNAL"
        if banded_layout:
            side, coord = pin_locations[pin]
            port = boundary_pin_port_at(side, coord, width, height)
        else:
            side, index, count = side_index[pin]
            port = boundary_pin_port(side, index, count, width, height)
        return (
            f"  PIN {pin}\n"
            f"    DIRECTION {direction} ;\n"
            f"    USE {use} ;\n"
            f"{port}"
            f"  END {pin}\n"
        )

    return PIN_BLOCK_RE.sub(repl, text)


def reduce_pin(match: re.Match[str]) -> str:
    pin = match.group(1)
    block = match.group(0)
    if os.environ.get("SYNTHESIZE_SIMPLE_POWER_PINS", "false").lower() in {"1", "true", "yes"}:
        rect = os.environ.get(
            f"{pin}_SIMPLE_POWER_PIN_RECT",
            "0.000 0.000 0.920 0.920" if pin == "VGND" else "1.840 0.000 2.760 0.920",
        )
        fields = rect.split()
        if len(fields) != 4:
            raise ValueError(f"{pin}_SIMPLE_POWER_PIN_RECT must contain x0 y0 x1 y1")
        for field in fields:
            float(field)
        port_text = (
            "    PORT\n"
            "      LAYER met4 ;\n"
            f"        RECT {rect} ;\n"
            "    END\n"
        )
    else:
        port_match = MET4_PORT_RE.search(block)
        if port_match:
            port_text = port_match.group(0)
        else:
            port_text = ""

    if not port_text:
        layer_match = MET4_LAYER_RE.search(block)
        if layer_match:
            port_text = (
                "    PORT\n"
                "      LAYER met4 ;\n"
                f"{layer_match.group('rects')}"
                "    END\n"
            )
    if not port_text:
        raise ValueError(f"no met4 port found for {pin}")
    use = "GROUND" if pin == "VGND" else "POWER"
    return (
        f"  PIN {pin}\n"
        "    DIRECTION INOUT ;\n"
        f"    USE {use} ;\n"
        f"{port_text}"
        f"  END {pin}\n"
    )


def remove_matching_pins(text: str) -> str:
    pattern = os.environ.get("REMOVE_PINS_REGEX", "")
    if not pattern:
        return text
    pin_re = re.compile(pattern)

    def repl(match: re.Match[str]) -> str:
        pin = match.group("pin")
        if pin_re.fullmatch(pin) or pin_re.search(pin):
            return ""
        return match.group(0)

    return PIN_BLOCK_RE.sub(repl, text)


def rename_macro(text: str) -> str:
    new_name = os.environ.get("RENAME_MACRO", "")
    if not new_name:
        return text
    match = MACRO_RE.search(text)
    if not match:
        raise ValueError("missing MACRO declaration")
    old_name = match.group("macro")
    text = re.sub(rf"\bMACRO {re.escape(old_name)}\b", f"MACRO {new_name}", text, count=1)
    text = re.sub(rf"\bEND {re.escape(old_name)}\b", f"END {new_name}", text, count=1)
    return text


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: make_met4_only_lef.py IN.lef OUT.lef", file=sys.stderr)
        return 2

    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])

    text = src.read_text()
    seen = set()

    def repl(match: re.Match[str]) -> str:
        seen.add(match.group(1))
        return reduce_pin(match)

    text = PIN_RE.sub(repl, text)
    missing = {"VGND", "VPWR"} - seen
    if missing:
        print(f"missing power pins in {src}: {sorted(missing)}", file=sys.stderr)
        return 1
    text = remove_matching_pins(text)
    if os.environ.get("SYNTHESIZE_BOUNDARY_SIGNAL_PINS", "false").lower() in {"1", "true", "yes"}:
        try:
            text = synthesize_boundary_signal_pins(text)
        except ValueError as exc:
            print(f"failed to synthesize boundary signal pins in {src}: {exc}", file=sys.stderr)
            return 1
    if os.environ.get("COLLAPSE_OBS_FOR_PARENT", "false").lower() in {"1", "true", "yes"}:
        try:
            text = collapsed_parent_obs(text)
        except ValueError as exc:
            print(f"failed to collapse OBS in {src}: {exc}", file=sys.stderr)
            return 1
    if os.environ.get("ADD_MET4_EDGE_BLOCKAGE", "false").lower() in {"1", "true", "yes"}:
        text, count = OBS_RE.subn(lambda match: match.group(0) + met4_edge_blockage(), text, count=1)
        if count != 1:
            print(f"missing OBS block in {src}", file=sys.stderr)
            return 1
    if os.environ.get("ADD_MET4_EDGE_BAND_BLOCKAGES", "false").lower() in {"1", "true", "yes"}:
        text, count = OBS_RE.subn(lambda match: match.group(0) + met4_edge_band_blockage(), text, count=1)
        if count != 1:
            print(f"missing OBS block in {src}", file=sys.stderr)
            return 1
    if os.environ.get("MET4_CUSTOM_BLOCKAGES", ""):
        text, count = OBS_RE.subn(lambda match: match.group(0) + met4_custom_blockages(), text, count=1)
        if count != 1:
            print(f"missing OBS block in {src}", file=sys.stderr)
            return 1
    try:
        text = rename_macro(text)
    except ValueError as exc:
        print(f"failed to rename macro in {src}: {exc}", file=sys.stderr)
        return 1

    dst.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
