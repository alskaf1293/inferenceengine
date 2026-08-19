if {![info exists ::env(EXT_DIR)]} {
    puts stderr "EXT_DIR is required"
    exit 2
}
if {![info exists ::env(TOP_CELL)]} {
    puts stderr "TOP_CELL is required"
    exit 2
}
if {![info exists ::env(OUTPUT_SPICE)]} {
    puts stderr "OUTPUT_SPICE is required"
    exit 2
}

cd $::env(EXT_DIR)
ext2spice lvs
ext2spice -o $::env(OUTPUT_SPICE) $::env(TOP_CELL).ext
quit -noprompt
