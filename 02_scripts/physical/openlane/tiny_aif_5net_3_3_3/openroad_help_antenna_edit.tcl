foreach cmd {
    repair_antennas
    check_antennas
    create_inst
    odb::dbInst_create
    make_instance
    connect_pin
    place_inst
    write_db
    write_def
    detailed_placement
    filler_placement
} {
    puts "\n==== $cmd ===="
    if {[catch {help $cmd} msg]} {
        puts $msg
    } else {
        puts $msg
    }
}
