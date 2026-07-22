if {![info exists ::env(INPUT_GDS)]} {
    puts stderr "INPUT_GDS is required"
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

gds read $::env(INPUT_GDS)
load $::env(TOP_CELL) -dereference

set extdir [file dirname $::env(OUTPUT_SPICE)]/magic_ext
file mkdir $extdir
cd $extdir

extract do local
extract no capacitance
extract no coupling
extract no resistance
extract no adjust
extract unique
extract

ext2spice lvs
ext2spice -o $::env(OUTPUT_SPICE) $::env(TOP_CELL).ext
quit -noprompt
