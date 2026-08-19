if {![info exists ::env(INPUT_DEF)]} {
    puts stderr "INPUT_DEF is required"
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
if {![info exists ::env(LEF_FILES)] || $::env(LEF_FILES) eq ""} {
    puts stderr "LEF_FILES is required"
    exit 2
}

foreach lef_file $::env(LEF_FILES) {
    lef read $lef_file
}

def read $::env(INPUT_DEF) -labels
load $::env(TOP_CELL) -dereference

set extdir [file dirname $::env(OUTPUT_SPICE)]/magic_def_ext
file mkdir $extdir
cd $extdir

extract do local
extract no capacitance
extract no coupling
extract no resistance
extract no adjust
if {![info exists ::env(LVS_CONNECT_BY_LABEL)] || !$::env(LVS_CONNECT_BY_LABEL)} {
    extract unique
}
extract

ext2spice lvs
ext2spice -o $::env(OUTPUT_SPICE) $::env(TOP_CELL).ext
quit -noprompt
