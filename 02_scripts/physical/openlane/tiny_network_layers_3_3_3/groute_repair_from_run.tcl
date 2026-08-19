if {![info exists ::env(RUN_CONFIG)]} {
    puts stderr "RUN_CONFIG is required"
    exit 2
}
if {![info exists ::env(OUT_PREFIX)]} {
    puts stderr "OUT_PREFIX is required"
    exit 2
}

source $::env(RUN_CONFIG)
source $::env(SCRIPTS_DIR)/openroad/common/io.tcl

read
set_thread_count $::env(ROUTING_CORES)
set_propagated_clock [all_clocks]
set_placement_padding -masters $::env(DIODE_CELL) -left $::env(DIODE_PADDING)

proc preinsert_sink_diodes {} {
    set block [[[::ord::get_db] getChip] getBlock]
    set diode_master [[::ord::get_db] findMaster $::env(DIODE_CELL)]
    set diode_pin $::env(DIODE_CELL_PIN)
    set count 0

    foreach net [$block getNets] {
        set net_name [$net getName]
        if {$net_name eq $::env(VDD_PIN) || $net_name eq $::env(GND_PIN)} {
            continue
        }

        foreach iterm [$net getITerms] {
            if {![$iterm isInputSignal]} {
                continue
            }

            set inst [$iterm getInst]
            set master_name [[$inst getMaster] getName]
            if {[string match "pc_layer_*" $master_name] || [string match "ANTENNA_*" [$inst getName]]} {
                continue
            }

            set pin_name [[$iterm getMTerm] getConstName]
            set diode_name ANTENNA_PRE_${count}
            set diode_inst [odb::dbInst_create $block $diode_master $diode_name]
            set diode_iterm [$diode_inst findITerm $diode_pin]

            foreach {ok x y} [$iterm getAvgXY] {}
            if {!$ok} {
                foreach {x y} [$inst getLocation] {}
            }

            $diode_inst setLocation $x $y
            $diode_inst setOrient [$inst getOrient]
            $diode_inst setPlacementStatus PLACED
            $diode_iterm connect $net
            incr count
        }
    }

    puts "Preinserted $count sink antenna diodes before global routing."
    if {$count > 0} {
        set_placement_padding -masters $::env(DIODE_CELL) -left $::env(DIODE_PADDING)
        detailed_placement
    }
}

if {[info exists ::env(DRT_PREINSERT_SINK_DIODES)] && $::env(DRT_PREINSERT_SINK_DIODES)} {
    preinsert_sink_diodes
    check_placement
}

source $::env(SCRIPTS_DIR)/openroad/common/set_routing_layers.tcl
set_macro_extension $::env(GRT_MACRO_EXTENSION)
if {![info exists ::env(TECH_METAL_LAYERS)] || $::env(TECH_METAL_LAYERS) eq ""} {
    set ::env(TECH_METAL_LAYERS) [list li1 met1 met2 met3 met4 met5]
}
source $::env(SCRIPTS_DIR)/openroad/common/set_layer_adjustments.tcl

set congestion_report_file $::env(OUT_PREFIX).grt.congestion.rpt
set arg_list [list]
lappend arg_list -congestion_iterations $::env(GRT_OVERFLOW_ITERS)
lappend arg_list -verbose
lappend arg_list -congestion_report_file $congestion_report_file
if {$::env(GRT_ALLOW_CONGESTION) == 1} {
    lappend arg_list -allow_congestion
}

global_route {*}$arg_list

set antenna_args [list $::env(DIODE_CELL)]
if {[info exists ::env(DRT_ANTENNA_REPAIR_ITERS)] && $::env(DRT_ANTENNA_REPAIR_ITERS) ne ""} {
    lappend antenna_args -iterations $::env(DRT_ANTENNA_REPAIR_ITERS)
} else {
    lappend antenna_args -iterations $::env(GRT_ANT_ITERS)
}
if {[info exists ::env(DRT_ANTENNA_RATIO_MARGIN)] && $::env(DRT_ANTENNA_RATIO_MARGIN) ne ""} {
    lappend antenna_args -ratio_margin $::env(DRT_ANTENNA_RATIO_MARGIN)
} else {
    lappend antenna_args -ratio_margin $::env(GRT_ANT_MARGIN)
}

if {[catch {repair_antennas {*}$antenna_args} repair_error]} {
    if {[info exists ::env(DRT_ALLOW_REPAIR_ANTENNA_ERROR)] && $::env(DRT_ALLOW_REPAIR_ANTENNA_ERROR)} {
        puts stderr "repair_antennas failed after attempting insertion; continuing because DRT_ALLOW_REPAIR_ANTENNA_ERROR=1: $repair_error"
    } else {
        error $repair_error
    }
}

check_placement

set ::env(SAVE_ODB) $::env(OUT_PREFIX).grt_ant.odb
set ::env(SAVE_DEF) $::env(OUT_PREFIX).grt_ant.def
set ::env(SAVE_GUIDE) $::env(OUT_PREFIX).grt_ant.guide
set ::env(SAVE_NETLIST) $::env(OUT_PREFIX).grt_ant.nl.v
set ::env(SAVE_POWERED_NETLIST) $::env(OUT_PREFIX).grt_ant.pnl.v
write
