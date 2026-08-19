if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(OUTPUT_LIB)]} {
    puts stderr "OUTPUT_LIB is required"
    exit 2
}

read_db $::env(INPUT_ODB)
write_timing_model $::env(OUTPUT_LIB)
