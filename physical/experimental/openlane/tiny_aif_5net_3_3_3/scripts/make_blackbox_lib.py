#!/usr/bin/env python3
from pathlib import Path


PINS = [
    ("VPWR", "input"),
    ("VGND", "input"),
    ("clk", "input"),
    ("rst_n", "input"),
    ("start_tick", "input"),
    ("state_reset_i", "input"),
    ("x_obs_valid_i", "input"),
    ("x_obs_index_i[0]", "input"),
    ("x_obs_index_i[1]", "input"),
    *[(f"x_obs_data_i[{i}]", "input") for i in range(32)],
    ("x_set_en_vec[0]", "input"),
    ("x_set_en_vec[1]", "input"),
    ("x_set_en_vec[2]", "input"),
    ("busy_o", "output"),
    ("done_o", "output"),
    ("x_top_valid_o", "output"),
    ("x_top_index_o[0]", "output"),
    ("x_top_index_o[1]", "output"),
    ("x_top_byte_sel_o[0]", "output"),
    ("x_top_byte_sel_o[1]", "output"),
    *[(f"x_top_byte_data_o[{i}]", "output") for i in range(8)],
]


def main() -> int:
    out = Path("/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1_pre_sink_ant.blackbox.lib")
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
        '  cell("tiny_network_layers_3_3_3_mortality_serial32_parent_clean") {',
        "    area : 285200.0;",
    ]
    for name, direction in PINS:
        lines.extend([
            f'    pin("{name}") {{',
            f"      direction : {direction};",
            "      capacitance : 0.001;",
            "    }",
        ])
    lines.extend(["  }", "}"])
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
