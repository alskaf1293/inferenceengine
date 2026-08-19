if {![info exists ::env(INPUT_LEF)]} {
    puts stderr "INPUT_LEF is required"
    exit 2
}
if {![info exists ::env(MACRO_NAME)]} {
    puts stderr "MACRO_NAME is required"
    exit 2
}

if {[info exists ::env(TECH_LEF_FILES)] && $::env(TECH_LEF_FILES) ne ""} {
    foreach lef_file $::env(TECH_LEF_FILES) {
        read_lef $lef_file
    }
}
read_lef $::env(INPUT_LEF)

set master [[ord::get_db] findMaster $::env(MACRO_NAME)]
if {$master == "NULL"} {
    puts stderr "Could not find macro named $::env(MACRO_NAME)"
    exit 3
}

set pins {}
foreach pin [$master getMTerms] {
    lappend pins [$pin getName]
}
foreach pin [lsort $pins] {
    puts $pin
}
