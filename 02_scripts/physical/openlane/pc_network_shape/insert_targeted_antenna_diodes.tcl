if {![info exists ::env(RUN_CONFIG)]} {
    puts stderr "RUN_CONFIG is required"
    exit 2
}
if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(TARGET_PINS_FILE)]} {
    puts stderr "TARGET_PINS_FILE is required"
    exit 2
}
if {![info exists ::env(OUT_PREFIX)]} {
    puts stderr "OUT_PREFIX is required"
    exit 2
}

set ::env(CURRENT_ODB) $::env(INPUT_ODB)
source $::env(RUN_CONFIG)
set ::env(CURRENT_ODB) $::env(INPUT_ODB)

puts "\[INFO\]: Reading ODB at '$::env(CURRENT_ODB)'..."
read_db $::env(CURRENT_ODB)
if {[info exists ::env(LIB_TYPICAL)]} {
    define_corners Typical
    read_liberty -corner Typical $::env(LIB_TYPICAL)
}
if {[info exists ::env(CURRENT_SDC)] && [file exists $::env(CURRENT_SDC)]} {
    read_sdc $::env(CURRENT_SDC)
}

if {![info exists ::env(DIODE_CELL)] || $::env(DIODE_CELL) eq ""} {
    set ::env(DIODE_CELL) sky130_fd_sc_hd__diode_2
}
if {![info exists ::env(DIODE_CELL_PIN)] || $::env(DIODE_CELL_PIN) eq ""} {
    set ::env(DIODE_CELL_PIN) DIODE
}
if {![info exists ::env(TARGET_DIODE_COUNT)] || $::env(TARGET_DIODE_COUNT) eq ""} {
    set ::env(TARGET_DIODE_COUNT) 1
}
if {![info exists ::env(TARGET_DIODE_STEP_X)] || $::env(TARGET_DIODE_STEP_X) eq ""} {
    set ::env(TARGET_DIODE_STEP_X) 920
}
if {![info exists ::env(TARGET_DIODE_OFFSET_X)] || $::env(TARGET_DIODE_OFFSET_X) eq ""} {
    set ::env(TARGET_DIODE_OFFSET_X) 0
}
if {![info exists ::env(TARGET_DIODE_OFFSET_Y)] || $::env(TARGET_DIODE_OFFSET_Y) eq ""} {
    set ::env(TARGET_DIODE_OFFSET_Y) 0
}

set block [[[::ord::get_db] getChip] getBlock]
set diode_master [[::ord::get_db] findMaster $::env(DIODE_CELL)]
if {$diode_master == "NULL"} {
    puts stderr "Could not find diode master $::env(DIODE_CELL)"
    exit 2
}

set fh [open $::env(TARGET_PINS_FILE) r]
set pin_text [read $fh]
close $fh

set power_nets [dict create \
    VPWR [list VPWR VPB] \
    VGND [list VGND VNB]]

set count 0
foreach raw_line [split $pin_text "\n"] {
    set line [string trim $raw_line]
    if {$line eq "" || [string match "#*" $line]} {
        continue
    }
    if {![regexp {^([^/]+)/(.+)$} $line -> inst_name pin_name]} {
        puts stderr "Ignoring malformed target pin '$line'"
        continue
    }

    set sink_inst [$block findInst $inst_name]
    if {$sink_inst == "NULL"} {
        puts stderr "Missing sink instance $inst_name"
        exit 2
    }
    set sink_iterm [$sink_inst findITerm $pin_name]
    if {$sink_iterm == "NULL"} {
        puts stderr "Missing sink pin $inst_name/$pin_name"
        exit 2
    }
    set net [$sink_iterm getNet]
    if {$net == "NULL"} {
        puts stderr "Sink pin has no net $inst_name/$pin_name"
        exit 2
    }

    foreach {ok x y} [$sink_iterm getAvgXY] {}
    if {!$ok} {
        foreach {x y} [$sink_inst getLocation] {}
    }
    set orient [$sink_inst getOrient]

    for {set idx 0} {$idx < $::env(TARGET_DIODE_COUNT)} {incr idx} {
        set diode_name "ANTENNA_TARGET_${inst_name}_${pin_name}_${idx}"
        regsub -all {[^A-Za-z0-9_]} $diode_name "_" diode_name
        while {[$block findInst $diode_name] != "NULL"} {
            set diode_name "${diode_name}_x"
        }

        set diode_inst [odb::dbInst_create $block $diode_master $diode_name]
        set diode_iterm [$diode_inst findITerm $::env(DIODE_CELL_PIN)]
        if {$diode_iterm == "NULL"} {
            puts stderr "Missing diode signal pin $::env(DIODE_CELL_PIN)"
            exit 2
        }

        $diode_inst setLocation \
            [expr {$x + $::env(TARGET_DIODE_OFFSET_X) + $idx * $::env(TARGET_DIODE_STEP_X)}] \
            [expr {$y + $::env(TARGET_DIODE_OFFSET_Y)}]
        $diode_inst setOrient $orient
        $diode_inst setPlacementStatus PLACED
        $diode_iterm connect $net

        foreach rail_net_name [dict keys $power_nets] {
            set rail_net [$block findNet $rail_net_name]
            if {$rail_net == "NULL"} {
                puts stderr "Missing rail net $rail_net_name"
                exit 2
            }
            if {$rail_net_name eq "VPWR"} {
                $rail_net setSigType POWER
            } elseif {$rail_net_name eq "VGND"} {
                $rail_net setSigType GROUND
            }
            foreach rail_pin [dict get $power_nets $rail_net_name] {
                set rail_iterm [$diode_inst findITerm $rail_pin]
                if {$rail_iterm != "NULL"} {
                    $rail_iterm connect $rail_net
                }
            }
        }
        puts "Inserted $diode_name on [$net getName] near $inst_name/$pin_name at $x $y"
        incr count
    }
}

puts "Inserted $count targeted antenna diodes."

if {[info exists ::env(RUN_DETAILED_PLACEMENT)] && $::env(RUN_DETAILED_PLACEMENT)} {
    if {[info exists ::env(REMOVE_FILLERS_BEFORE_DPL)] && $::env(REMOVE_FILLERS_BEFORE_DPL)} {
        remove_fillers
    }
    detailed_placement -max_displacement {200 200}
    check_placement
}

if {![info exists ::env(SKIP_ANTENNA_CHECK)] || !$::env(SKIP_ANTENNA_CHECK)} {
    check_antennas -report_violating_nets -report_file $::env(OUT_PREFIX).antenna.openroad.log
}
write_db $::env(OUT_PREFIX).odb
write_def $::env(OUT_PREFIX).def
write_verilog $::env(OUT_PREFIX).nl.v
