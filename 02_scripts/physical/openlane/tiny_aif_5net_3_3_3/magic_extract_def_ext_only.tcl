if {![info exists ::env(INPUT_DEF)]} {
    puts stderr "INPUT_DEF is required"
    exit 2
}
if {![info exists ::env(TOP_CELL)]} {
    puts stderr "TOP_CELL is required"
    exit 2
}
if {![info exists ::env(EXT_DIR)]} {
    puts stderr "EXT_DIR is required"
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

file mkdir $::env(EXT_DIR)
cd $::env(EXT_DIR)

extract do local
extract no capacitance
extract no coupling
extract no resistance
extract no adjust
if {![info exists ::env(LVS_CONNECT_BY_LABEL)] || !$::env(LVS_CONNECT_BY_LABEL)} {
    extract unique
}
extract
quit -noprompt
