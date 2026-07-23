#!/usr/bin/env python3
import os
from pathlib import Path


SCALAR_PINS = [
    ("VPWR", "input"),
    ("VGND", "input"),
    ("clk", "input"),
    ("rst_n", "input"),
    ("start_tick", "input"),
    ("state_reset_i", "input"),
    ("x_obs_valid_i", "input"),
    ("busy_o", "output"),
    ("done_o", "output"),
    ("x_top_valid_o", "output"),
]

BUS_PINS = [
    ("x_obs_index_i", 2, "input"),
    ("x_obs_data_i", 32, "input"),
    ("x_set_en_vec", 3, "input"),
    ("x_top_index_o", 2, "output"),
    ("x_top_byte_sel_o", 2, "output"),
    ("x_top_byte_data_o", 8, "output"),
]


def main() -> int:
    out = Path(os.environ.get(
        "BLACKBOX_LIB_OUT",
        "/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1_pre_sink_ant.blackbox.lib",
    ))
    lines = [
        'library("tiny333_parent_blackbox") {',
        "  delay_model : table_lookup;",
        '  time_unit : "1ns";',
        '  voltage_unit : "1V";',
        '  current_unit : "1mA";',
        '  pulling_resistance_unit : "1kohm";',
        '  leakage_power_unit : "1nW";',
        '  capacitive_load_unit (1, "pf");',
        "  input_threshold_pct_rise : 50.0;",
        "  input_threshold_pct_fall : 50.0;",
        "  output_threshold_pct_rise : 50.0;",
        "  output_threshold_pct_fall : 50.0;",
        "  slew_lower_threshold_pct_rise : 20.0;",
        "  slew_upper_threshold_pct_rise : 80.0;",
        "  slew_lower_threshold_pct_fall : 20.0;",
        "  slew_upper_threshold_pct_fall : 80.0;",
        "  type(bus2) {",
        "    base_type : array;",
        "    data_type : bit;",
        "    bit_width : 2;",
        "    bit_from : 1;",
        "    bit_to : 0;",
        "    downto : true;",
        "  }",
        "  type(bus3) {",
        "    base_type : array;",
        "    data_type : bit;",
        "    bit_width : 3;",
        "    bit_from : 2;",
        "    bit_to : 0;",
        "    downto : true;",
        "  }",
        "  type(bus8) {",
        "    base_type : array;",
        "    data_type : bit;",
        "    bit_width : 8;",
        "    bit_from : 7;",
        "    bit_to : 0;",
        "    downto : true;",
        "  }",
        "  type(bus32) {",
        "    base_type : array;",
        "    data_type : bit;",
        "    bit_width : 32;",
        "    bit_from : 31;",
        "    bit_to : 0;",
        "    downto : true;",
        "  }",
        '  cell("tiny_network_layers_3_3_3_mortality_serial32_parent_clean") {',
        "    area : 285200.0;",
    ]
    for name, direction in SCALAR_PINS:
        lines.extend([
            f'    pin("{name}") {{',
            f"      direction : {direction};",
            "      capacitance : 0.001;",
            "    }",
        ])
    for name, width, direction in BUS_PINS:
        lines.extend([
            f"    bus({name}) {{",
            f"      bus_type : bus{width};",
            f"      direction : {direction};",
            f"      pin({name}[{width - 1}:0]) {{",
            "        capacitance : 0.001;",
            "      }",
            "    }",
        ])
    lines.extend(["  }", "}"])
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
