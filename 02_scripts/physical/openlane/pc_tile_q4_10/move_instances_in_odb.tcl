if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(OUT_ODB)]} {
    puts stderr "OUT_ODB is required"
    exit 2
}
if {![info exists ::env(MOVE_INSTANCES)]} {
    puts stderr "MOVE_INSTANCES is required: inst:x:y[,inst:x:y...]"
    exit 2
}

read_db $::env(INPUT_ODB)
set block [[[::ord::get_db] getChip] getBlock]

foreach item [split $::env(MOVE_INSTANCES) ","] {
    set fields [split $item ":"]
    if {[llength $fields] != 3} {
        puts stderr "Bad MOVE_INSTANCES item '$item'"
        exit 2
    }
    set inst_name [lindex $fields 0]
    set x [lindex $fields 1]
    set y [lindex $fields 2]
    set inst [$block findInst $inst_name]
    if {$inst == "NULL"} {
        puts stderr "Missing instance '$inst_name'"
        exit 2
    }
    puts "Moving $inst_name to $x $y"
    $inst setLocation $x $y
    $inst setPlacementStatus PLACED
}

if {[info exists ::env(RUN_DETAILED_PLACEMENT)] && $::env(RUN_DETAILED_PLACEMENT)} {
    detailed_placement -max_displacement {500 500}
    check_placement
}

write_db $::env(OUT_ODB)
