if {![info exists ::env(INPUT_LEF)]} {
    puts stderr "INPUT_LEF is required"
    exit 2
}

if {[info exists ::env(TECH_LEF)]} {
    read_lef $::env(TECH_LEF)
}
read_lef $::env(INPUT_LEF)
