#!/usr/bin/env python3
"""Q4.10 physical flow: prepare one neuron or compose hardened neuron macros.

The circuit and layer generators are recovered from revision 2037093.
Preparation writes Verilog and config.json; --run starts OpenLane in Docker.
No AVG learner, integer reference or optimizer is used by this flow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
Q_BITS = 14

def emit_slice(name: str, index: int) -> str:
    return f"{name}[{Q_BITS * index + Q_BITS - 1}:{Q_BITS * index}]"

def emit_wrapper(module: str, n: int, m: int, act: int, clamp_hard: bool, core_variant: str) -> str:
    if core_variant not in {'original', 'lite'}:
        raise ValueError('Choose original or lite')
    if core_variant == 'original':
        inst_header = [
            '    neuron_core_single_back_q4_10 #(',
            f"        .CLAMP_HARD(1'b{int(clamp_hard)}),",
            f'        .ACT_KIND({act}),', f'        .N({n}),',
            f'        .M({m})', '    ) u_core (',
        ]
    else:
        inst_header = [
            '    neuron_core_single_back_q4_10_lite #(',
            f"        .CLAMP_HARD(1'b{int(clamp_hard)}),",
            f'        .ACT_KIND({act}),', f'        .N({n}),',
            f'        .M({m}),', "        .SATURATING(1'b1)", '    ) u_core (',
        ]

    lines: list[str] = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "import q4_10_pkg::*;",
        "",
        f"module {module} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    output wire busy_o,",
        "    output wire done_o,",
        "    input wire signed [13:0] alpha_q,",
        "    input wire signed [13:0] gamma_q,",
        "    input wire x_set_en,",
        "    input wire signed [13:0] x_obs_q,",
        f"    input wire [{Q_BITS * n - 1}:0] x_vec_q_flat,",
        f"    input wire [{Q_BITS * max(m, 1) - 1}:0] back_in_q_flat,",
        "    output wire signed [13:0] x_i_q,",
        "    output wire back_vec_valid_o,",
        f"    output wire [{Q_BITS * n - 1}:0] back_vec_q_flat",
        ");",
        "",
        f"    wire signed [13:0] theta_preset_q [{n}];",
        f"    wire signed [13:0] x_vec_q [{n}];",
        f"    wire signed [13:0] back_in_q [{max(m, 1)}];",
        f"    wire signed [13:0] back_vec_q [{n}];",
        "",
    ]
    for i in range(n):
        lines.append(f"    assign theta_preset_q[{i}] = 14'sd0;")
        lines.append(f"    assign x_vec_q[{i}] = {emit_slice('x_vec_q_flat', i)};")
        lines.append(f"    assign {emit_slice('back_vec_q_flat', i)} = back_vec_q[{i}];")
    for i in range(max(m, 1)):
        lines.append(f"    assign back_in_q[{i}] = {emit_slice('back_in_q_flat', i)};")

    lines.extend(
        [
            "",
            *inst_header,
            "        .clk(clk),",
            "        .rst_n(rst_n),",
            "        .theta_preset_q(theta_preset_q),",
            "        .start_tick(start_tick),",
            "        .state_reset_i(state_reset_i),",
            "        .busy_o(busy_o),",
            "        .done_o(done_o),",
            "        .alpha_q(alpha_q),",
            "        .gamma_q(gamma_q),",
            "        .x_set_en(x_set_en),",
            "        .x_obs_q(x_obs_q),",
            "        .x_vec_q(x_vec_q),",
            "        .back_in_q(back_in_q),",
            "        .x_i_q(x_i_q),",
            "        .back_vec_valid_o(back_vec_valid_o),",
            "        .back_vec_q(back_vec_q)",
            "    );",
            "",
            "    wire _unused = &{1'b0, VPWR, VGND};",
            "endmodule",
            "",
            "`default_nettype wire",
            "",
        ]
    )
    return "\n".join(lines)

def estimate_floorplan(n: int, m: int) -> tuple[str, str, float]:
    if (n, m) in {(8, 1), (4, 2)}:
        return "0 0 700 550", "45 45 655 505", 0.32

    scale = max(1.0, (n + max(m, 1)) / 9.0)
    width = int(math.ceil(1800 * math.sqrt(scale) / 100.0) * 100)
    height = int(math.ceil(1000 * math.sqrt(scale) / 100.0) * 100)
    return f"0 0 {width} {height}", f"60 60 {width - 60} {height - 60}", 0.18

def write_neuron_pin_order(path: Path) -> None:
    groups = [
        ("#S", ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
        ("#W", ["x_set_en", "x_obs_q.*", "x_vec_q_flat.*"]),
        ("#E", ["back_in_q_flat.*"]),
        ("#N", ["busy_o", "done_o", "x_i_q.*", "back_vec_valid_o", "back_vec_q_flat.*"]),
    ]
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")

def bits(width: int) -> str:
    return f"[{width - 1}:0]"

def sl(name: str, index: int) -> str:
    return f"{name}[{Q_BITS * index + Q_BITS - 1}:{Q_BITS * index}]"

def read_lef_size(path: Path, macro: str) -> tuple[float, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(
        rf"MACRO\s+{re.escape(macro)}.*?SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;",
        text,
        flags=re.S,
    )
    if not match:
        raise SystemExit(f"could not read SIZE for {macro} from {path}")
    return float(match.group(1)), float(match.group(2))

def derive_floorplan(k: int, macro_w: float, macro_h: float, placement_style: str) -> tuple[str, str, list[str]]:
    if placement_style == "column":
        cols = 1
    elif placement_style == "grid":
        cols = min(4, k)
    else:
        raise ValueError(f"unsupported placement style: {placement_style}")
    rows = int(math.ceil(k / cols))
    margin_x = 180.0
    margin_y = 180.0
    spacing_x = 180.0
    spacing_y = 200.0
    placements: list[str] = []
    for i in range(k):
        col = i % cols
        row = i // cols
        x = margin_x + col * (macro_w + spacing_x)
        y = margin_y + row * (macro_h + spacing_y)
        placements.append(f"u_core{i} {x:.3f} {y:.3f} N")

    used_w = margin_x * 2.0 + cols * macro_w + max(cols - 1, 0) * spacing_x
    used_h = margin_y * 2.0 + rows * macro_h + max(rows - 1, 0) * spacing_y
    die_w = int(math.ceil(used_w / 100.0) * 100)
    die_h = int(math.ceil(used_h / 100.0) * 100)
    core_margin = 90
    return (
        f"0 0 {die_w} {die_h}",
        f"{core_margin} {core_margin} {die_w - core_margin} {die_h - core_margin}",
        placements,
    )

def emit_blackbox(macro: str, n: int, m: int) -> str:
    return f"""\
/// sta-blackbox
module {macro} (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    output wire busy_o,
    output wire done_o,
    input wire signed [13:0] alpha_q,
    input wire signed [13:0] gamma_q,
    input wire x_set_en,
    input wire signed [13:0] x_obs_q,
    input wire {bits(Q_BITS * n)} x_vec_q_flat,
    input wire {bits(Q_BITS * m)} back_in_q_flat,
    output wire signed [13:0] x_i_q,
    output wire back_vec_valid_o,
    output wire {bits(Q_BITS * n)} back_vec_q_flat
);
endmodule
"""

def emit_parent(design: str, macro: str, k: int, n: int, m: int) -> str:
    x_obs_w = Q_BITS * k
    x_up_w = Q_BITS * n
    back_down_w = Q_BITS * m * k
    x_state_w = Q_BITS * k
    matrix_w = Q_BITS * k * n
    lines: list[str] = [
        "`default_nettype none",
        f"module {design} (",
        "    input wire VPWR,",
        "    input wire VGND,",
        "    input wire clk,",
        "    input wire rst_n,",
        "    input wire start_tick,",
        "    input wire state_reset_i,",
        "    input wire signed [13:0] alpha_q,",
        "    input wire signed [13:0] gamma_q,",
        f"    input wire {bits(k)} x_set_en_vec,",
        f"    input wire {bits(x_obs_w)} x_obs_q_flat,",
        f"    input wire {bits(x_up_w)} x_up_q_flat,",
        f"    input wire {bits(back_down_w)} back_from_down_q_flat,",
        "    output wire busy_o,",
        "    output wire done_o,",
        "    output wire back_up_valid_o,",
        f"    output wire {bits(x_state_w)} x_state_q_flat,",
        f"    output wire {bits(matrix_w)} back_matrix_kn_q_flat,",
        f"    output wire {bits(matrix_w)} back_matrix_nk_q_flat",
        ");",
        "",
        f"    wire {bits(k)} busy_vec;",
        f"    wire {bits(k)} done_vec;",
        f"    wire {bits(k)} back_valid_vec;",
    ]
    for i in range(k):
        lines.append(f"    wire {bits(x_up_w)} back_vec_{i};")

    lines.extend(
        [
            "",
            "    reg start_q;",
            "    wire start_edge = start_tick & ~start_q;",
            "",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) start_q <= 1'b0;",
            "        else start_q <= start_tick;",
            "    end",
            "",
            f"    reg {bits(k)} done_latched;",
            f"    reg {bits(k)} back_valid_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            f"            done_latched <= {k}'b0;",
            f"            back_valid_latched <= {k}'b0;",
            "        end else if (start_edge) begin",
            f"            done_latched <= {k}'b0;",
            f"            back_valid_latched <= {k}'b0;",
            "        end else begin",
            "            done_latched <= done_latched | done_vec;",
            "            back_valid_latched <= back_valid_latched | back_valid_vec;",
            "        end",
            "    end",
            "",
            "    reg done_all_q;",
            "    wire done_all_now = &done_latched;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) done_all_q <= 1'b0;",
            "        else done_all_q <= done_all_now;",
            "    end",
            "",
            "    assign busy_o = |busy_vec;",
            "    assign done_o = done_all_now & ~done_all_q;",
            "    assign back_up_valid_o = &back_valid_latched;",
            "",
        ]
    )

    for i in range(k):
        lines.extend(
            [
                f"    {macro} u_core{i} (",
                "        .VPWR(VPWR),",
                "        .VGND(VGND),",
                "        .clk(clk),",
                "        .rst_n(rst_n),",
                "        .start_tick(start_tick),",
                "        .state_reset_i(state_reset_i),",
                f"        .busy_o(busy_vec[{i}]),",
                f"        .done_o(done_vec[{i}]),",
                "        .alpha_q(alpha_q),",
                "        .gamma_q(gamma_q),",
                f"        .x_set_en(x_set_en_vec[{i}]),",
                f"        .x_obs_q({sl('x_obs_q_flat', i)}),",
                "        .x_vec_q_flat(x_up_q_flat),",
                f"        .back_in_q_flat(back_from_down_q_flat[{Q_BITS * m * i + Q_BITS * m - 1}:{Q_BITS * m * i}]),",
                f"        .x_i_q({sl('x_state_q_flat', i)}),",
                f"        .back_vec_valid_o(back_valid_vec[{i}]),",
                f"        .back_vec_q_flat(back_vec_{i})",
                "    );",
                "",
            ]
        )

    for k_idx in range(k):
        lines.append(
            f"    assign back_matrix_kn_q_flat[{Q_BITS * n * k_idx + Q_BITS * n - 1}:{Q_BITS * n * k_idx}] = back_vec_{k_idx};"
        )
    lines.append("")
    for n_idx in range(n):
        for k_idx in range(k):
            src = f"back_vec_{k_idx}[{Q_BITS * n_idx + Q_BITS - 1}:{Q_BITS * n_idx}]"
            dst_index = n_idx * k + k_idx
            lines.append(f"    assign {sl('back_matrix_nk_q_flat', dst_index)} = {src};")

    lines.extend(["endmodule", "`default_nettype wire", ""])
    return "\n".join(lines)

def write_layer_pin_order(path: Path, placement_style: str, *, k: int, n: int) -> None:
    if placement_style == "column":
        matrix_bits = Q_BITS * k * n
        split = matrix_bits // 2
        groups = [
            ("#S", ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
            (
                "#W",
                [
                    "x_set_en_vec.*",
                    "x_obs_q_flat.*",
                    "x_up_q_flat.*",
                    *[f"back_matrix_nk_q_flat\\[{bit}\\]" for bit in range(split)],
                ],
            ),
            (
                "#E",
                [
                    "back_from_down_q_flat.*",
                    "x_state_q_flat.*",
                    "back_matrix_kn_q_flat.*",
                    *[f"back_matrix_nk_q_flat\\[{bit}\\]" for bit in range(split, matrix_bits)],
                ],
            ),
            ("#N", ["busy_o", "done_o", "back_up_valid_o"]),
        ]
    else:
        groups = [
            ("#S", ["VPWR", "VGND", "clk", "rst_n", "start_tick", "state_reset_i", "alpha_q.*", "gamma_q.*"]),
            ("#W", ["x_set_en_vec.*", "x_obs_q_flat.*", "x_up_q_flat.*"]),
            ("#E", ["back_from_down_q_flat.*"]),
            ("#N", ["busy_o", "done_o", "back_up_valid_o", "x_state_q_flat.*", "back_matrix_kn_q_flat.*", "back_matrix_nk_q_flat.*"]),
        ]
    lines: list[str] = []
    for side, pins in groups:
        lines.append(side)
        lines.append("@min_distance=1.0")
        lines.extend(pins)
        lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def lower_verilog(sources, top, output):
    """Translate the original SystemVerilog for the OpenLane Yosys frontend."""
    converter = shutil.which('sv2v')
    if converter is None:
        raise RuntimeError('sv2v is required on PATH')
    result = subprocess.run([converter, '--top=' + top, *map(str, sources)],
                            capture_output=True, text=True, check=True, timeout=60)
    # Historical sv2v output can retain packed, labeled assignment patterns.
    pattern = r"(localparam\s+\[[^\n]+?\]\s+\w+\s*=\s*)'\{\n(.*?)\n\s*\};"
    def packed(match):
        values = re.findall(r'\d+:\s*([^,\n]+)', match[2])
        return match[1] + '{' + ', '.join(reversed(values)) + '};' if values else match[0]
    output.write_text(re.sub(pattern, packed, result.stdout, flags=re.S))
    output.with_suffix('.log').write_text(result.stderr)


def base_config(design, verilog, period, density):
    """Exploratory physical run; completion alone does not establish signoff."""
    return {
        'DESIGN_NAME': design, 'VERILOG_FILES': [str(verilog)],
        'CLOCK_PORT': 'clk', 'CLOCK_PERIOD': period,
        'FP_SIZING': 'absolute', 'PL_TARGET_DENSITY': density,
        'RUN_LINTER': False, 'RUN_CVC': False, 'RUN_IRDROP_REPORT': False,
        'RUN_KLAYOUT_XOR': False, 'SYNTH_SHARE_RESOURCES': False,
        'SYNTH_STRATEGY': 'AREA 3', 'ROUTING_CORES': 1,
        'QUIT_ON_SYNTH_CHECKS': False, 'QUIT_ON_TIMING_VIOLATIONS': False,
        'QUIT_ON_HOLD_VIOLATIONS': False, 'QUIT_ON_SETUP_VIOLATIONS': False,
        'QUIT_ON_MAGIC_DRC': False, 'QUIT_ON_LVS_ERROR': False,
        'QUIT_ON_TR_DRC': False, 'QUIT_ON_UNMAPPED_CELLS': 0,
        'RT_MAX_LAYER': 'met5', 'DRT_MAX_LAYER': 'met5', 'DRT_OPT_ITERS': 16,
        'GRT_ALLOW_CONGESTION': True,
    }


def prepare_neuron(output, n=4, m=2, activation=0, variant='lite', period=100.):
    """Prepare the historical N-input/M-back-input learning neuron."""
    from main_flow import emit_rtl, REVISION
    output = Path(output).resolve()
    if (output / 'manifest.json').exists():
        raise FileExistsError('Choose a fresh output directory, or use --prepared')
    sources = emit_rtl(output / 'src')
    act = 'relu' if activation == 1 else 'linear'
    suffix = '' if variant == 'original' else '_lite'
    design = f'neuron_core_single_back_q4_10_n{n}_m{m}_{act}{suffix}'
    wrapper = output / 'src' / (design + '.sv')
    wrapper.write_text(emit_wrapper(design, n, m, activation, True, variant))
    verilog = output / 'src' / (design + '.v')
    lower_verilog([*sources, wrapper], design, verilog)
    write_neuron_pin_order(output / 'pin_order.cfg')
    die, core, density = estimate_floorplan(n, m)
    config = base_config(design, verilog, period, density)
    config.update({
        'FP_PIN_ORDER_CFG': str(output / 'pin_order.cfg'),
        'DIE_AREA': die, 'CORE_AREA': core, 'FP_CORE_UTIL': 12,
        'RT_MIN_LAYER': 'li1', 'DRT_MIN_LAYER': 'li1',
        'PL_RESIZER_TIMING_OPTIMIZATIONS': False,
        'PL_RESIZER_DESIGN_OPTIMIZATIONS': False,
        'GLB_RESIZER_DESIGN_OPTIMIZATIONS': False,
        'GLB_RESIZER_TIMING_OPTIMIZATIONS': False,
        'GRT_ADJUSTMENT': .30, 'GRT_REPAIR_ANTENNAS': False,
        'GRT_MAX_DIODE_INS_ITERS': 3, 'RUN_HEURISTIC_DIODE_INSERTION': False,
        'DIODE_ON_PORTS': 'none', 'RUN_FILL_INSERTION': False,
    })
    write_json(output / 'config.json', config)
    manifest = {'kind': 'neuron', 'design': design, 'n': n, 'm': m,
                'activation': activation, 'variant': variant, 'source_revision': REVISION,
                'fraction_bits': 10, 'value_bits': 14, 'clock_period_ns': period,
                'verilog_sha256': hashlib.sha256(verilog.read_bytes()).hexdigest()}
    write_json(output / 'manifest.json', manifest)
    return manifest


def parent_power_lef(source, destination):
    """Use the original parent's first-met4 power-pin routing abstract."""
    seen = set()
    def reduce(match):
        pin = match[1]
        seen.add(pin)
        port = re.search(r'    PORT\n      LAYER met4 ;\n        RECT [^;]+ ;\n    END\n', match[0])
        if port is None:
            raise ValueError('No met4 power port for ' + pin)
        use = 'GROUND' if pin == 'VGND' else 'POWER'
        return f'  PIN {pin}\n    DIRECTION INOUT ;\n    USE {use} ;\n{port[0]}  END {pin}\n'
    text = re.sub(r'  PIN (VGND|VPWR)\n.*?  END \1\n', reduce, source.read_text(), flags=re.S)
    if seen != {'VPWR', 'VGND'}:
        raise ValueError('Neuron LEF must contain VPWR and VGND')
    destination.write_text(text)


def prepare_layer(output, neuron_dir, neurons=2, period=100., placement='column'):
    """Compose actual hardened neuron LEF/GDS/Liberty views into a layer."""
    output = Path(output).resolve()
    if (output / 'manifest.json').exists():
        raise FileExistsError('Choose a fresh output directory, or use --prepared')
    neuron_dir = Path(neuron_dir).resolve()
    child = json.loads((neuron_dir / 'manifest.json').read_text())
    if child['kind'] != 'neuron':
        raise ValueError('--neuron-dir must be a prepared Q4.10 neuron')
    macro = child['design']
    final = neuron_dir / 'runs' / child.get('run_tag', 'q410') / 'results/final'
    artifacts = {kind: final / kind / (macro + '.' + kind) for kind in ('lef', 'gds', 'lib')}
    for kind, path in artifacts.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'Missing hardened neuron {kind}: {path}')
    n, m = child['n'], child['m']
    design = f'pc_layer_q4_10_hardlane_k{neurons}_n{n}_m{m}'
    src = output / 'src'
    src.mkdir(parents=True, exist_ok=True)
    verilog = src / (design + '.v')
    verilog.write_text(emit_parent(design, macro, neurons, n, m))
    blackbox = src / (macro + '_blackbox.v')
    blackbox.write_text(emit_blackbox(macro, n, m))
    abstract = output / (macro + '_parent.lef')
    parent_power_lef(artifacts['lef'], abstract)
    width, height = read_lef_size(abstract, macro)
    die, core, positions = derive_floorplan(neurons, width, height, placement)
    (output / 'macro_placement.cfg').write_text('\n'.join(positions) + '\n')
    write_layer_pin_order(output / 'pin_order.cfg', placement, k=neurons, n=n)
    config = base_config(design, verilog, period, .08)
    config.update({
        'VERILOG_FILES_BLACKBOX': [str(blackbox)], 'EXTRA_LEFS': [str(abstract)],
        'EXTRA_GDS_FILES': [str(artifacts['gds'])], 'EXTRA_LIBS': [str(artifacts['lib'])],
        'MACRO_PLACEMENT_CFG': str(output / 'macro_placement.cfg'),
        'FP_PIN_ORDER_CFG': str(output / 'pin_order.cfg'),
        'DIE_AREA': die, 'CORE_AREA': core, 'FP_CORE_UTIL': 8,
        'SYNTH_READ_BLACKBOX_LIB': True, 'VDD_NETS': ['VPWR'], 'GND_NETS': ['VGND'],
        'RT_CLOCK_MAX_LAYER': 'met5', 'FP_PDN_VDD_NET': 'VPWR', 'FP_PDN_GND_NET': 'VGND',
        'FP_PDN_ENABLE_GLOBAL_CONNECTIONS': 1, 'FP_PDN_CORE_RING': 1,
        'FP_PDN_ENABLE_MACROS_GRID': 1, 'FP_PDN_CHECK_NODES': 1, 'FP_PDN_SKIPTRIM': 0,
        'FP_PDN_MACRO_HOOKS': ', '.join(f'u_core{i} VPWR VGND VPWR VGND' for i in range(neurons)),
        'GRT_MACRO_EXTENSION': 2, 'GRT_REPAIR_ANTENNAS': True,
    })
    write_json(output / 'config.json', config)
    manifest = {'kind': 'layer', 'design': design, 'neurons': neurons, 'n': n, 'm': m,
                'neuron_dir': str(neuron_dir), 'clock_period_ns': period,
                'verilog_sha256': hashlib.sha256(verilog.read_bytes()).hexdigest(),
                'macro_sha256': {kind: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for kind, path in artifacts.items()}}
    write_json(output / 'manifest.json', manifest)
    return manifest


def run_openlane(output, pdk_root, image, stage='gds', timeout=900, cpus=2, memory='4g'):
    """Run the original OpenLane 1 flow; record completion separately from signoff."""
    output, pdk_root = Path(output).resolve(), Path(pdk_root).resolve()
    if not (pdk_root / 'sky130A/libs.tech/openlane/config.tcl').exists():
        raise FileNotFoundError('Expected Sky130 PDK under ' + str(pdk_root))
    manifest = json.loads((output / 'manifest.json').read_text())
    design = manifest['design']
    verilog = Path(json.loads((output / 'config.json').read_text())['VERILOG_FILES'][0])
    if hashlib.sha256(verilog.read_bytes()).hexdigest() != manifest['verilog_sha256']:
        raise ValueError('Prepared Verilog changed')
    tag = 'q410'
    if (output / 'runs' / tag).exists():
        raise FileExistsError('Run already exists; choose a fresh output directory')
    manifest['run_tag'] = tag
    write_json(output / 'manifest.json', manifest)
    command = ['docker', 'run', '--rm', '--name', 'q410-physical', '--cpus', str(cpus),
               '--memory', memory, '-v', f'{ROOT}:{ROOT}', '-v', f'{output}:{output}',
               '-v', f'{pdk_root}:{pdk_root}:ro', '-e', f'PDK_ROOT={pdk_root}',
               '-e', 'PDK=sky130A', image, '/openlane/flow.tcl']
    if manifest['kind'] == 'layer':
        child_dir = manifest['neuron_dir']
        command[2:2] = ['-v', f'{child_dir}:{child_dir}:ro']
    if stage == 'gds':
        command += ['-design', str(output), '-tag', tag]
    else:
        phases = ['synthesis', 'floorplan', 'placement', 'cts', 'routing']
        script = output / 'run.tcl'
        lines = ['package require openlane', f'prep -design {{{output}}} -tag {tag}']
        lines += ['run_' + name for name in phases[:phases.index(stage) + 1]]
        script.write_text('\n'.join(lines) + '\n')
        command += ['-interactive', '-file', str(script)]
    try:
        with (output / 'flow.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        report = {'completed': result.returncode == 0, 'returncode': result.returncode}
    except subprocess.TimeoutExpired:
        subprocess.run(['docker', 'stop', '-t', '5', 'q410-physical'], capture_output=True)
        report = {'completed': False, 'timeout_seconds': timeout}
    report.update(stage=stage, command=command, signoff_passed=None,
                  gds=[str(p) for p in (output / 'runs' / tag).glob('results/final/gds/*.gds')])
    write_json(output / 'attempt.json', report)
    return report


def layer_test(output, neurons=2):
    """Exercise the historical parent wiring against original reference neurons."""
    from main_flow import emit_rtl, simulate
    output = Path(output).resolve()
    sources = emit_rtl(output / 'sources')
    macro, design = 'q410_test_neuron', 'q410_test_layer'
    wrapper = output / (macro + '.sv')
    wrapper.write_text(emit_wrapper(macro, 4, 2, 0, True, 'lite'))
    parent = output / (design + '.v')
    parent.write_text(emit_parent(design, macro, neurons, 4, 2))
    k = neurons
    lines = [f'''`timescale 1ns/1ps
module tb_layer;
  import q4_10_pkg::*;
  logic clk=0,rst_n=0,start_tick=0,state_reset_i=0;
  always #5 clk=~clk;
  logic signed[13:0] alpha_q=51,gamma_q=102;
  logic [{k-1}:0] x_set_en_vec='1;
  logic [{14*k-1}:0] x_obs_q_flat=0;
  logic [55:0] x_up_q_flat=0;
  logic [{28*k-1}:0] back_from_down_q_flat=0;
  wire busy_o,done_o,back_up_valid_o;
  wire [{14*k-1}:0] x_state_q_flat;
  wire [{56*k-1}:0] back_matrix_kn_q_flat,back_matrix_nk_q_flat;
  q410_test_layer dut(.VPWR(1'b1),.VGND(1'b0),.*);
  wire signed[13:0] pre[4];
  wire signed[13:0] theta[4];
  for(genvar j=0;j<4;j++) begin
    assign pre[j]=x_up_q_flat[j*14+:14];
    assign theta[j]=0;
  end
  integer cycles,checks=0;
''']
    for i in range(k):
        lines.append(f'''wire signed[13:0] state_{i},back_{i}[4],bottom_{i}[2];
  wire busy_{i},done_{i},valid_{i};
  assign bottom_{i}[0]=back_from_down_q_flat[{28*i}+:14];
  assign bottom_{i}[1]=back_from_down_q_flat[{28*i+14}+:14];
  neuron_core_single_back_q4_10 #(.N(4),.M(2),.ACT_KIND(0)) ref_{i}(
    .clk,.rst_n,.theta_preset_q(theta),.start_tick,.state_reset_i,
    .busy_o(busy_{i}),.done_o(done_{i}),.alpha_q,.gamma_q,
    .x_set_en(x_set_en_vec[{i}]),.x_obs_q(x_obs_q_flat[{14*i}+:14]),
    .x_vec_q(pre),.back_in_q(bottom_{i}),.x_i_q(state_{i}),
    .back_vec_valid_o(valid_{i}),.back_vec_q(back_{i}));''')
    lines.append('initial begin repeat(3)@(negedge clk);rst_n=1;')
    lines.append('for(integer step=0;step<16;step++)begin')
    lines.append('for(integer j=0;j<4;j++)x_up_q_flat[j*14+:14]=(j+1)*32;')
    for i in range(k):
        lines.append(f'x_obs_q_flat[{14*i}+:14]=((step%2)?-1:1)*{64*(i+1)};')
        lines.append(f'back_from_down_q_flat[{28*i}+:28]=0;')
    lines += ['@(negedge clk);start_tick=1;@(negedge clk);start_tick=0;cycles=0;',
              'while(!done_o)begin @(negedge clk);cycles++;if(cycles>200)$fatal(1,"layer timeout");end',
              'if(busy_o || !back_up_valid_o)$fatal(1,"layer handshake");checks+=2;']
    for i in range(k):
        lines.append(f'if(x_state_q_flat[{14*i}+:14]!==state_{i})$fatal(1,"state {i}");checks++;')
        for j in range(4):
            lines.append(f'if(back_matrix_kn_q_flat[{14*(4*i+j)}+:14]!==back_{i}[{j}])$fatal(1,"back KN");checks++;')
            lines.append(f'if(back_matrix_nk_q_flat[{14*(j*k+i)}+:14]!==back_{i}[{j}])$fatal(1,"back NK");checks++;')
        for j in range(5):
            lines.append(f'if(dut.u_core{i}.u_core.theta[{j}]!==ref_{i}.theta[{j}])$fatal(1,"weight {i}/{j}");checks++;')
    lines += ['@(negedge clk);end', '$display("PASS Q4.10 layer checks=%0d",checks);$finish;end endmodule']
    report = simulate(output, 'tb_layer', [*sources, wrapper, parent], '\n'.join(lines) + '\n')
    report.update(neurons=k, ticks=16, checks=16*(14*k+2))
    write_json(output / 'audit.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('topology', choices=['neuron', 'layer'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepared', action='store_true')
    parser.add_argument('--n', type=int, default=4, help='Inputs per neuron')
    parser.add_argument('--m', type=int, default=2, help='Backward contributions per neuron')
    parser.add_argument('--activation', type=int, choices=[0, 1], default=0, help='0=linear, 1=ReLU')
    parser.add_argument('--variant', choices=['original', 'lite'], default='lite')
    parser.add_argument('--neurons', type=int, choices=[2, 4, 8], default=2)
    parser.add_argument('--neuron-dir', type=Path, help='Hardened neuron work directory for a layer')
    parser.add_argument('--placement', choices=['column', 'grid'], default='column')
    parser.add_argument('--clock-period-ns', type=float, default=100.)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--to', choices=['synthesis','floorplan','placement','cts','routing','gds'], default='gds')
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--cpus', type=int, default=2)
    parser.add_argument('--memory', default='4g')
    parser.add_argument('--pdk-root', type=Path, default=Path(os.environ.get('PDK_ROOT', str(Path.home()/'.ciel'))))
    architecture = 'arm64v8' if platform.machine() == 'arm64' else 'amd64'
    image = 'ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-' + architecture
    parser.add_argument('--image', default=os.environ.get('OPENLANE_IMAGE', image))
    args = parser.parse_args()
    if min(args.n, args.m, args.timeout, args.cpus) < 1 or args.clock_period_ns <= 0:
        parser.error('Dimensions, clock period and resource limits must be positive')
    if not args.prepared:
        if args.topology == 'neuron':
            report = prepare_neuron(args.output, args.n, args.m, args.activation,
                                    args.variant, args.clock_period_ns)
        else:
            if args.neuron_dir is None:
                parser.error('Layer preparation needs --neuron-dir')
            report = prepare_layer(args.output, args.neuron_dir, args.neurons,
                                   args.clock_period_ns, args.placement)
    else:
        report = json.loads((args.output / 'manifest.json').read_text())
        if report['kind'] != args.topology:
            parser.error('Prepared topology differs')
    if args.run:
        report = run_openlane(args.output, args.pdk_root, args.image, args.to,
                              args.timeout, args.cpus, args.memory)
    print(json.dumps(report, indent=2))
    return 0 if report.get('completed', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
