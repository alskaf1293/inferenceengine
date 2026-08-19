if {![info exists ::env(RUN_CONFIG)]} {
    puts stderr "RUN_CONFIG is required"
    exit 2
}
if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(INPUT_DEF)]} {
    puts stderr "INPUT_DEF is required"
    exit 2
}
if {![info exists ::env(OUTPUT_LOG)]} {
    puts stderr "OUTPUT_LOG is required"
    exit 2
}

source $::env(RUN_CONFIG)
set ::env(CURRENT_ODB) $::env(INPUT_ODB)
set ::env(IO_READ_DEF) 1
set ::env(CURRENT_DEF) $::env(INPUT_DEF)
source $::env(SCRIPTS_DIR)/openroad/common/io.tcl

read
check_antennas -report_violating_nets -report_file $::env(OUTPUT_LOG)
