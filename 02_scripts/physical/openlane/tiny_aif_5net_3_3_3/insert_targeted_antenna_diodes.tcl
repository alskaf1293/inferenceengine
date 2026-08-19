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
if {![info exists ::env(DIODE_CELL_PIN)] || $::env(DIODE_CELL_PIN) eq ""} {
    set ::env(DIODE_CELL_PIN) DIODE
}

source $::env(RUN_CONFIG)
set ::env(CURRENT_ODB) $::env(INPUT_ODB)
source $::env(SCRIPTS_DIR)/openroad/common/io.tcl

read

set block [[[::ord::get_db] getChip] getBlock]
set diode_master [[::ord::get_db] findMaster $::env(DIODE_CELL)]
if {$diode_master == "NULL"} {
    puts stderr "Could not find diode master $::env(DIODE_CELL)"
    exit 2
}

set targets {
    net10 wire9 A
    net22 wire21 A
    net32 wire31 A
    net37 wire36 A
    net43 wire42 A
    net48 wire47 A
    net50 wire49 A
}

set power_nets [dict create \
    VPWR [list VPWR VPB] \
    VGND [list VGND VNB]]

set count 0
foreach {net_name sink_inst_name sink_pin_name} $targets {
    set net [$block findNet $net_name]
    if {$net == "NULL"} {
        puts stderr "Missing target net $net_name"
        exit 2
    }
    set sink_inst [$block findInst $sink_inst_name]
    if {$sink_inst == "NULL"} {
        puts stderr "Missing sink instance $sink_inst_name"
        exit 2
    }
    set sink_iterm [$sink_inst findITerm $sink_pin_name]
    if {$sink_iterm == "NULL"} {
        puts stderr "Missing sink pin $sink_inst_name/$sink_pin_name"
        exit 2
    }

    set diode_name ANTENNA_TARGET_${net_name}_${sink_inst_name}
    if {[$block findInst $diode_name] != "NULL"} {
        puts stderr "Target diode already exists: $diode_name"
        exit 2
    }

    set diode_inst [odb::dbInst_create $block $diode_master $diode_name]
    set diode_iterm [$diode_inst findITerm $::env(DIODE_CELL_PIN)]
    if {$diode_iterm == "NULL"} {
        puts stderr "Missing diode signal pin $::env(DIODE_CELL_PIN)"
        exit 2
    }

    if {[info exists ::env(DIODE_PLACEMENT_MODE)] && $::env(DIODE_PLACEMENT_MODE) eq "right_of_sink_inst"} {
        foreach {sink_x sink_y} [$sink_inst getLocation] {}
        set sink_master [$sink_inst getMaster]
        set x [expr {$sink_x + [$sink_master getWidth]}]
        set y $sink_y
    } else {
        foreach {ok x y} [$sink_iterm getAvgXY] {}
        if {!$ok} {
            foreach {x y} [$sink_inst getLocation] {}
        }
    }

    $diode_inst setLocation $x $y
    $diode_inst setOrient [$sink_inst getOrient]
    $diode_inst setPlacementStatus PLACED
    $diode_iterm connect $net

    foreach rail_net_name [dict keys $power_nets] {
        set rail_net [$block findNet $rail_net_name]
        if {$rail_net == "NULL"} {
            puts stderr "Missing rail net $rail_net_name"
            exit 2
        }
        foreach rail_pin [dict get $power_nets $rail_net_name] {
            set rail_iterm [$diode_inst findITerm $rail_pin]
            if {$rail_iterm != "NULL"} {
                $rail_iterm connect $rail_net
            }
        }
    }

    puts "Inserted $diode_name on $net_name near $sink_inst_name/$sink_pin_name at $x $y"
    incr count
}

puts "Inserted $count targeted antenna diodes."

if {[info exists ::env(RUN_DETAILED_PLACEMENT)] && $::env(RUN_DETAILED_PLACEMENT)} {
    detailed_placement -max_displacement {200 200}
    check_placement
}

if {![info exists ::env(SKIP_ANTENNA_CHECK)] || !$::env(SKIP_ANTENNA_CHECK)} {
    check_antennas -report_violating_nets -report_file $::env(OUT_PREFIX).antenna.openroad.log
}
write_db $::env(OUT_PREFIX).odb
write_def $::env(OUT_PREFIX).def
write_verilog $::env(OUT_PREFIX).nl.v
