if {![info exists ::env(LAYOUT_SPICE)]} {
    puts stderr "LAYOUT_SPICE is required"
    exit 2
}
if {![info exists ::env(SCHEMATIC_VERILOG)]} {
    puts stderr "SCHEMATIC_VERILOG is required"
    exit 2
}
if {![info exists ::env(TOP_CELL)]} {
    puts stderr "TOP_CELL is required"
    exit 2
}
if {![info exists ::env(SETUP_FILE)]} {
    puts stderr "SETUP_FILE is required"
    exit 2
}
if {![info exists ::env(OUTPUT_LOG)]} {
    puts stderr "OUTPUT_LOG is required"
    exit 2
}

if {[info exists ::env(STDCELL_SPICE)] && $::env(STDCELL_SPICE) ne ""} {
    puts "Reading standard-cell SPICE $::env(STDCELL_SPICE)"
    readnet spice $::env(STDCELL_SPICE) 1
}

if {[info exists ::env(EXTRA_GATE_LEVEL_VERILOG)] && $::env(EXTRA_GATE_LEVEL_VERILOG) ne ""} {
    foreach lib_file $::env(EXTRA_GATE_LEVEL_VERILOG) {
        puts "Reading extra gate-level Verilog $lib_file"
        readnet verilog $lib_file 1
    }
}

lvs \
    "$::env(LAYOUT_SPICE) $::env(TOP_CELL)" \
    "$::env(SCHEMATIC_VERILOG) $::env(TOP_CELL)" \
    $::env(SETUP_FILE) \
    $::env(OUTPUT_LOG) \
    -json
