if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(OUTPUT_PREFIX)]} {
    puts stderr "OUTPUT_PREFIX is required"
    exit 2
}

read_db $::env(INPUT_ODB)
write_def $::env(OUTPUT_PREFIX).def
write_abstract_lef $::env(OUTPUT_PREFIX).lef
if {[llength [info commands write_gds]]} {
    write_gds $::env(OUTPUT_PREFIX).gds
} else {
    puts stderr "write_gds is not available in this OpenROAD build"
}
