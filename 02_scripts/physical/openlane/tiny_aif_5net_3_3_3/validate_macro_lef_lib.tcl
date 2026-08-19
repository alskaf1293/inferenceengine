if {![info exists ::env(INPUT_LEF)]} {
    puts stderr "INPUT_LEF is required"
    exit 2
}
if {![info exists ::env(INPUT_LIB)]} {
    puts stderr "INPUT_LIB is required"
    exit 2
}

if {[info exists ::env(TECH_LEF_FILES)] && $::env(TECH_LEF_FILES) ne ""} {
    foreach lef_file $::env(TECH_LEF_FILES) {
        read_lef $lef_file
    }
}
read_lef $::env(INPUT_LEF)
read_liberty $::env(INPUT_LIB)
puts "LEF/LIB parse OK"
