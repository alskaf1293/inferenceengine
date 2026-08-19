if {![info exists ::env(SETUP_BASE_FILE)]} {
    puts stderr "SETUP_BASE_FILE is required"
    exit 2
}

source $::env(SETUP_BASE_FILE)

ignore class "-circuit1 sky130_fd_sc_hd__diode_2"
ignore class "-circuit2 sky130_fd_sc_hd__diode_2"
