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

source $::env(RUN_CONFIG)
if {[info exists ::env(GRT_OVERFLOW_ITERS_OVERRIDE)] && $::env(GRT_OVERFLOW_ITERS_OVERRIDE) ne ""} {
    set ::env(GRT_OVERFLOW_ITERS) $::env(GRT_OVERFLOW_ITERS_OVERRIDE)
}
if {[info exists ::env(DRT_OPT_ITERS_OVERRIDE)] && $::env(DRT_OPT_ITERS_OVERRIDE) ne ""} {
    set ::env(DRT_OPT_ITERS) $::env(DRT_OPT_ITERS_OVERRIDE)
}
if {[info exists ::env(ROUTING_CORES_OVERRIDE)] && $::env(ROUTING_CORES_OVERRIDE) ne ""} {
    set ::env(ROUTING_CORES) $::env(ROUTING_CORES_OVERRIDE)
}
if {[info exists ::env(ROUTING_MAX_LAYER_OVERRIDE)] && $::env(ROUTING_MAX_LAYER_OVERRIDE) ne ""} {
    set ::env(RT_MAX_LAYER) $::env(ROUTING_MAX_LAYER_OVERRIDE)
    set ::env(RT_CLOCK_MAX_LAYER) $::env(ROUTING_MAX_LAYER_OVERRIDE)
    set ::env(DRT_MAX_LAYER) $::env(ROUTING_MAX_LAYER_OVERRIDE)
}
set ::env(CURRENT_ODB) $::env(INPUT_ODB)
if {[info exists ::env(INPUT_DEF)] && $::env(INPUT_DEF) ne ""} {
    set ::env(IO_READ_DEF) 1
    set ::env(CURRENT_DEF) $::env(INPUT_DEF)
    if {[info exists ::env(MERGED_LEF_OVERRIDE)] && $::env(MERGED_LEF_OVERRIDE) ne ""} {
        set ::env(MERGED_LEF) $::env(MERGED_LEF_OVERRIDE)
    }
}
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
if {[info exists ::env(ROUTE_REPAIR_ANTENNAS)] && $::env(ROUTE_REPAIR_ANTENNAS)} {
    set antenna_args [list $::env(DIODE_CELL)]
    if {[info exists ::env(DRT_ANTENNA_REPAIR_ITERS)] && $::env(DRT_ANTENNA_REPAIR_ITERS) ne ""} {
        lappend antenna_args -iterations $::env(DRT_ANTENNA_REPAIR_ITERS)
    }
    if {[info exists ::env(DRT_ANTENNA_RATIO_MARGIN)] && $::env(DRT_ANTENNA_RATIO_MARGIN) ne ""} {
        lappend antenna_args -ratio_margin $::env(DRT_ANTENNA_RATIO_MARGIN)
    }
    if {[catch {repair_antennas {*}$antenna_args} repair_error]} {
        if {[info exists ::env(DRT_ALLOW_REPAIR_ANTENNA_ERROR)] && $::env(DRT_ALLOW_REPAIR_ANTENNA_ERROR)} {
            puts stderr "repair_antennas failed; continuing because DRT_ALLOW_REPAIR_ANTENNA_ERROR=1: $repair_error"
        } else {
            error $repair_error
        }
    }
}
write_guides $::env(OUT_PREFIX).guide
if {[info exists ::env(GRT_ONLY)] && $::env(GRT_ONLY)} {
    exit 0
}

set min_layer $::env(RT_MIN_LAYER)
if {[info exists ::env(DRT_MIN_LAYER)]} {
    set min_layer $::env(DRT_MIN_LAYER)
}

set max_layer $::env(RT_MAX_LAYER)
if {[info exists ::env(DRT_MAX_LAYER)]} {
    set max_layer $::env(DRT_MAX_LAYER)
}

read_guides $::env(OUT_PREFIX).guide
detailed_route \
    -bottom_routing_layer $min_layer \
    -top_routing_layer $max_layer \
    -output_maze $::env(OUT_PREFIX)_maze.log \
    -output_drc $::env(OUT_PREFIX).drc \
    -droute_end_iter $::env(DRT_OPT_ITERS) \
    -or_seed 42 \
    -verbose 1 \
    -min_access_points 1

write_db $::env(OUT_PREFIX).odb
write_def $::env(OUT_PREFIX).def
write_verilog $::env(OUT_PREFIX).nl.v
write_abstract_lef $::env(OUT_PREFIX).lef
