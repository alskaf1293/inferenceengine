if {![info exists ::env(RUN_CONFIG)]} {
    puts stderr "RUN_CONFIG is required"
    exit 2
}
if {![info exists ::env(INPUT_DEF)]} {
    puts stderr "INPUT_DEF is required"
    exit 2
}
if {![info exists ::env(OUT_PREFIX)]} {
    puts stderr "OUT_PREFIX is required"
    exit 2
}
if {![info exists ::env(MERGED_LEF)]} {
    puts stderr "MERGED_LEF is required"
    exit 2
}

source $::env(RUN_CONFIG)
set ::env(IO_READ_DEF) 1
set ::env(CURRENT_DEF) $::env(INPUT_DEF)
source $::env(SCRIPTS_DIR)/openroad/common/io.tcl

read
write_db $::env(OUT_PREFIX).odb
write_def $::env(OUT_PREFIX).def
write_verilog $::env(OUT_PREFIX).nl.v
