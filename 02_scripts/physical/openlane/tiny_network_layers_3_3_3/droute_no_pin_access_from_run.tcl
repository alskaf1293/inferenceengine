if {![info exists ::env(RUN_CONFIG)]} {
    puts stderr "RUN_CONFIG is required"
    exit 2
}
if {![info exists ::env(OUT_PREFIX)]} {
    puts stderr "OUT_PREFIX is required"
    exit 2
}

source $::env(RUN_CONFIG)
if {[info exists ::env(DRT_INPUT_ODB)] && $::env(DRT_INPUT_ODB) ne ""} {
    set ::env(CURRENT_ODB) $::env(DRT_INPUT_ODB)
}
if {[info exists ::env(DRT_INPUT_GUIDE)] && $::env(DRT_INPUT_GUIDE) ne ""} {
    set ::env(CURRENT_GUIDE) $::env(DRT_INPUT_GUIDE)
}
source $::env(SCRIPTS_DIR)/openroad/common/io.tcl

read
set_thread_count $::env(ROUTING_CORES)

if {[info exists ::env(DRT_REPAIR_ANTENNAS)] && $::env(DRT_REPAIR_ANTENNAS)} {
    set diode_cell $::env(DIODE_CELL)
    if {[info exists ::env(DRT_ANTENNA_DIODE_CELL)] && $::env(DRT_ANTENNA_DIODE_CELL) ne ""} {
        set diode_cell $::env(DRT_ANTENNA_DIODE_CELL)
    }
    set antenna_args [list $diode_cell]
    if {[info exists ::env(DRT_ANTENNA_REPAIR_ITERS)] && $::env(DRT_ANTENNA_REPAIR_ITERS) ne ""} {
        lappend antenna_args -iterations $::env(DRT_ANTENNA_REPAIR_ITERS)
    }
    if {[info exists ::env(DRT_ANTENNA_RATIO_MARGIN)] && $::env(DRT_ANTENNA_RATIO_MARGIN) ne ""} {
        lappend antenna_args -ratio_margin $::env(DRT_ANTENNA_RATIO_MARGIN)
    }
    if {[catch {repair_antennas {*}$antenna_args} repair_error]} {
        if {[info exists ::env(DRT_ALLOW_REPAIR_ANTENNA_ERROR)] && $::env(DRT_ALLOW_REPAIR_ANTENNA_ERROR)} {
            puts stderr "repair_antennas failed after attempting insertion; continuing because DRT_ALLOW_REPAIR_ANTENNA_ERROR=1: $repair_error"
        } else {
            error $repair_error
        }
    }
}

read_guides $::env(CURRENT_GUIDE)

set min_layer $::env(RT_MIN_LAYER)
if {[info exists ::env(DRT_MIN_LAYER)]} {
    set min_layer $::env(DRT_MIN_LAYER)
}

set max_layer $::env(RT_MAX_LAYER)
if {[info exists ::env(DRT_MAX_LAYER)]} {
    set max_layer $::env(DRT_MAX_LAYER)
}

set extra_args [list]
if {[info exists ::env(DRT_NO_PIN_ACCESS)] && $::env(DRT_NO_PIN_ACCESS)} {
    lappend extra_args -no_pin_access
}
if {[info exists ::env(DRT_MIN_ACCESS_POINTS)]} {
    lappend extra_args -min_access_points $::env(DRT_MIN_ACCESS_POINTS)
}
if {[info exists ::env(DRT_VIA_IN_PIN_BOTTOM_LAYER)]} {
    lappend extra_args -via_in_pin_bottom_layer $::env(DRT_VIA_IN_PIN_BOTTOM_LAYER)
}
if {[info exists ::env(DRT_VIA_IN_PIN_TOP_LAYER)]} {
    lappend extra_args -via_in_pin_top_layer $::env(DRT_VIA_IN_PIN_TOP_LAYER)
}

detailed_route \
    -bottom_routing_layer $min_layer \
    -top_routing_layer $max_layer \
    -output_maze $::env(OUT_PREFIX)_maze.log \
    -output_drc $::env(OUT_PREFIX).drc \
    -droute_end_iter $::env(DRT_OPT_ITERS) \
    -or_seed 42 \
    -verbose 1 \
    {*}$extra_args

set ::env(SAVE_ODB) $::env(OUT_PREFIX).odb
set ::env(SAVE_DEF) $::env(OUT_PREFIX).def
set ::env(SAVE_NETLIST) $::env(OUT_PREFIX).nl.v
set ::env(SAVE_POWERED_NETLIST) $::env(OUT_PREFIX).pnl.v
write
