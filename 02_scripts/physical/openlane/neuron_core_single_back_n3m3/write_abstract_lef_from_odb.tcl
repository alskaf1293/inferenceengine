if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(OUTPUT_LEF)]} {
    puts stderr "OUTPUT_LEF is required"
    exit 2
}

read_db $::env(INPUT_ODB)
write_abstract_lef $::env(OUTPUT_LEF)
