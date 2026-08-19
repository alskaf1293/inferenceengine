if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(OUT_ODB)]} {
    puts stderr "OUT_ODB is required"
    exit 2
}
if {![info exists ::env(DRIVER_PIN)]} {
    puts stderr "DRIVER_PIN is required: inst/pin"
    exit 2
}
if {![info exists ::env(LOAD_PINS)]} {
    puts stderr "LOAD_PINS is required: inst/pin[,inst/pin...]"
    exit 2
}
if {![info exists ::env(BUFFER_POINTS)]} {
    puts stderr "BUFFER_POINTS is required: x:y[,x:y...]"
    exit 2
}
if {![info exists ::env(BUFFER_CELL)] || $::env(BUFFER_CELL) eq ""} {
    set ::env(BUFFER_CELL) sky130_fd_sc_hd__buf_4
}
if {![info exists ::env(BUFFER_A_PIN)] || $::env(BUFFER_A_PIN) eq ""} {
    set ::env(BUFFER_A_PIN) A
}
if {![info exists ::env(BUFFER_X_PIN)] || $::env(BUFFER_X_PIN) eq ""} {
    set ::env(BUFFER_X_PIN) X
}

proc find_iterm {block pin_spec} {
    if {![regexp {^([^/]+)/(.+)$} $pin_spec -> inst_name pin_name]} {
        puts stderr "Bad pin spec '$pin_spec'"
        exit 2
    }
    set inst [$block findInst $inst_name]
    if {$inst == "NULL"} {
        puts stderr "Missing instance '$inst_name'"
        exit 2
    }
    set iterm [$inst findITerm $pin_name]
    if {$iterm == "NULL"} {
        puts stderr "Missing pin '$pin_spec'"
        exit 2
    }
    return $iterm
}

read_db $::env(INPUT_ODB)
set block [[[::ord::get_db] getChip] getBlock]
set master [[::ord::get_db] findMaster $::env(BUFFER_CELL)]
if {$master == "NULL"} {
    puts stderr "Missing buffer master $::env(BUFFER_CELL)"
    exit 2
}

set driver_iterm [find_iterm $block $::env(DRIVER_PIN)]
set first_net [$driver_iterm getNet]
if {$first_net == "NULL"} {
    puts stderr "Driver has no net: $::env(DRIVER_PIN)"
    exit 2
}

set load_iterms [list]
foreach load_pin [split $::env(LOAD_PINS) ","] {
    lappend load_iterms [find_iterm $block $load_pin]
}

set points [split $::env(BUFFER_POINTS) ","]
set prev_net $first_net
set idx 0
foreach point $points {
    set xy [split $point ":"]
    if {[llength $xy] != 2} {
        puts stderr "Bad BUFFER_POINTS item '$point'"
        exit 2
    }
    set x [lindex $xy 0]
    set y [lindex $xy 1]
    set inst_name "ANT_SPLIT_BUF_${idx}"
    while {[$block findInst $inst_name] != "NULL"} {
        set inst_name "${inst_name}_x"
    }
    set next_net [odb::dbNet_create $block "ANT_SPLIT_NET_${idx}"]
    set buf [odb::dbInst_create $block $master $inst_name]
    set a_iterm [$buf findITerm $::env(BUFFER_A_PIN)]
    set x_iterm [$buf findITerm $::env(BUFFER_X_PIN)]
    if {$a_iterm == "NULL" || $x_iterm == "NULL"} {
        puts stderr "Buffer pins not found on $::env(BUFFER_CELL)"
        exit 2
    }
    $a_iterm connect $prev_net
    $x_iterm connect $next_net
    $buf setLocation $x $y
    $buf setOrient N
    $buf setPlacementStatus PLACED
    puts "Inserted $inst_name at $x $y"
    set prev_net $next_net
    incr idx
}

foreach load_iterm $load_iterms {
    $load_iterm disconnect
    $load_iterm connect $prev_net
}

foreach rail_net_name {VPWR VGND} {
    set rail_net [$block findNet $rail_net_name]
    if {$rail_net == "NULL"} {
        continue
    }
    foreach inst [$block getInsts] {
        if {![string match "ANT_SPLIT_BUF_*" [$inst getName]]} {
            continue
        }
        foreach rail_pin {VPWR VPB VGND VNB} {
            set rail_iterm [$inst findITerm $rail_pin]
            if {$rail_iterm == "NULL"} {
                continue
            }
            if {$rail_pin in {VPWR VPB} && $rail_net_name eq "VPWR"} {
                $rail_iterm connect $rail_net
            }
            if {$rail_pin in {VGND VNB} && $rail_net_name eq "VGND"} {
                $rail_iterm connect $rail_net
            }
        }
    }
}

if {[info exists ::env(RUN_DETAILED_PLACEMENT)] && $::env(RUN_DETAILED_PLACEMENT)} {
    detailed_placement -max_displacement {1000 1000}
    check_placement
}

write_db $::env(OUT_ODB)
