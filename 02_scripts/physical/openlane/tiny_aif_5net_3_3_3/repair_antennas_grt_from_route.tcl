if {![info exists ::env(RUN_CONFIG)]} {
    puts stderr "RUN_CONFIG is required"
    exit 2
}
if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(OUT_PREFIX)]} {
    puts stderr "OUT_PREFIX is required"
    exit 2
}
if {![info exists ::env(DIODE_CELL)] || $::env(DIODE_CELL) eq ""} {
    set ::env(DIODE_CELL) sky130_fd_sc_hd__diode_2
}
if {![info exists ::env(DRT_ANTENNA_REPAIR_ITERS)] || $::env(DRT_ANTENNA_REPAIR_ITERS) eq ""} {
    set ::env(DRT_ANTENNA_REPAIR_ITERS) 1
}

source $::env(RUN_CONFIG)
set ::env(CURRENT_ODB) $::env(INPUT_ODB)
source $::env(SCRIPTS_DIR)/openroad/common/io.tcl

read
set_thread_count $::env(ROUTING_CORES)
set_propagated_clock [all_clocks]

source $::env(SCRIPTS_DIR)/openroad/common/set_routing_layers.tcl
set_macro_extension $::env(GRT_MACRO_EXTENSION)
if {![info exists ::env(TECH_METAL_LAYERS)] || $::env(TECH_METAL_LAYERS) eq ""} {
    set ::env(TECH_METAL_LAYERS) [list li1 met1 met2 met3 met4 met5]
}
source $::env(SCRIPTS_DIR)/openroad/common/set_layer_adjustments.tcl

set congestion_report_file $::env(OUT_PREFIX).grt.congestion.rpt
set grt_args [list]
lappend grt_args -congestion_iterations $::env(GRT_OVERFLOW_ITERS)
lappend grt_args -verbose
lappend grt_args -congestion_report_file $congestion_report_file
if {$::env(GRT_ALLOW_CONGESTION) == 1} {
    lappend grt_args -allow_congestion
}

global_route {*}$grt_args

set antenna_args [list $::env(DIODE_CELL)]
lappend antenna_args -iterations $::env(DRT_ANTENNA_REPAIR_ITERS)
if {[info exists ::env(DRT_ANTENNA_RATIO_MARGIN)] && $::env(DRT_ANTENNA_RATIO_MARGIN) ne ""} {
    lappend antenna_args -ratio_margin $::env(DRT_ANTENNA_RATIO_MARGIN)
}

repair_antennas {*}$antenna_args
check_placement
check_antennas -report_violating_nets -report_file $::env(OUT_PREFIX).antenna.openroad.log

write_guides $::env(OUT_PREFIX).guide
write_db $::env(OUT_PREFIX).odb
write_def $::env(OUT_PREFIX).def
write_verilog $::env(OUT_PREFIX).nl.v
