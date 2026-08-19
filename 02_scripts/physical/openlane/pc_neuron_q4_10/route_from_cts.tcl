set ::env(OPENLANE_ROOT) /openlane
if { [file exists $::env(OPENLANE_ROOT)/install/env.tcl] } {
    source $::env(OPENLANE_ROOT)/install/env.tcl
}
if { ! [info exists ::env(OPENROAD_BIN)] } {
    set ::env(OPENROAD_BIN) openroad
}
if { [info exists ::env(TCL8_5_TM_PATH)] } {
    set ::env(TCL8_5_TM_PATH) "$::env(OPENLANE_ROOT)/scripts:$::env(TCL8_5_TM_PATH)"
} else {
    set ::env(TCL8_5_TM_PATH) "$::env(OPENLANE_ROOT)/scripts"
}
package require openlane

set run_dir "$::env(WORK_DIR)/runs/$::env(RUN_TAG)"
foreach {name value} {
    GRT_ADJUSTMENT {}
    GRT_OVERFLOW_ITERS {}
    GRT_ALLOW_CONGESTION {}
    DRT_OPT_ITERS {}
    ROUTING_CORES {}
} {
    if { [info exists ::env($name)] && $::env($name) ne "" } {
        set override($name) $::env($name)
    }
}

source "$run_dir/config.tcl"

set ::env(TECH_METAL_LAYERS) "li1 met1 met2 met3 met4 met5"
set ::env(MAX_METAL_LAYER) 6
set_if_unset ::env(GRT_ALLOW_CONGESTION) 0
set_if_unset ::env(GRT_REPAIR_ANTENNAS) 0
set_if_unset ::env(GRT_ANT_ITERS) 15
set_if_unset ::env(GRT_ANT_MARGIN) 10
set_if_unset ::env(GRT_MACRO_EXTENSION) 0
set_if_unset ::env(GRT_LAYER_ADJUSTMENTS) "0.99,0,0,0,0,0"
set_if_unset ::env(GRT_CONGESTION_REPORT_FILE) "$::env(routing_tmpfiles)/groute-congestion.rpt"
set_if_unset ::env(RUN_DRT) 1
set_if_unset ::env(RUN_FILL_INSERTION) 0
set_if_unset ::env(ROUTING_CORES) 1

foreach name [array names override] {
    set ::env($name) $override($name)
}

foreach name [array names override] {
    set ::env($name) $override($name)
}

set ::env(CURRENT_DEF) "$::env(cts_results)/$::env(DESIGN_NAME).def"
set ::env(CURRENT_ODB) "$::env(cts_results)/$::env(DESIGN_NAME).odb"
set ::env(CURRENT_SDC) "$::env(cts_results)/$::env(DESIGN_NAME).sdc"
set ::env(ROUTING_CURRENT_DEF) $::env(CURRENT_DEF)

puts "\[route_from_cts\] DESIGN_NAME=$::env(DESIGN_NAME)"
puts "\[route_from_cts\] CURRENT_DEF=$::env(CURRENT_DEF)"
puts "\[route_from_cts\] GRT_ADJUSTMENT=$::env(GRT_ADJUSTMENT)"
puts "\[route_from_cts\] GRT_OVERFLOW_ITERS=$::env(GRT_OVERFLOW_ITERS)"
puts "\[route_from_cts\] DRT_OPT_ITERS=$::env(DRT_OPT_ITERS)"

run_routing
