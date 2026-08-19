if {![info exists ::env(RUN_CONFIG)]} {
    puts stderr "RUN_CONFIG is required"
    exit 2
}
if {![info exists ::env(INPUT_ODB)]} {
    puts stderr "INPUT_ODB is required"
    exit 2
}
if {![info exists ::env(INPUT_GUIDE)]} {
    puts stderr "INPUT_GUIDE is required"
    exit 2
}
if {![info exists ::env(OUT_PREFIX)]} {
    puts stderr "OUT_PREFIX is required"
    exit 2
}

source $::env(RUN_CONFIG)
if {[info exists ::env(DRT_OPT_ITERS_OVERRIDE)] && $::env(DRT_OPT_ITERS_OVERRIDE) ne ""} {
    set ::env(DRT_OPT_ITERS) $::env(DRT_OPT_ITERS_OVERRIDE)
}
if {[info exists ::env(ROUTING_CORES_OVERRIDE)] && $::env(ROUTING_CORES_OVERRIDE) ne ""} {
    set ::env(ROUTING_CORES) $::env(ROUTING_CORES_OVERRIDE)
}
set ::env(CURRENT_ODB) $::env(INPUT_ODB)
source $::env(SCRIPTS_DIR)/openroad/common/io.tcl

read
set_thread_count $::env(ROUTING_CORES)
read_guides $::env(INPUT_GUIDE)

set min_layer $::env(RT_MIN_LAYER)
if {[info exists ::env(DRT_MIN_LAYER)]} {
    set min_layer $::env(DRT_MIN_LAYER)
}

set max_layer $::env(RT_MAX_LAYER)
if {[info exists ::env(DRT_MAX_LAYER)]} {
    set max_layer $::env(DRT_MAX_LAYER)
}

set extra_args [list]
if {[info exists ::env(DRT_NO_PIN_ACCESS)] && $::env(DRT_NO_PIN_ACCESS)} {
    lappend extra_args -no_pin_access
}
if {[info exists ::env(DRT_MIN_ACCESS_POINTS)] && $::env(DRT_MIN_ACCESS_POINTS) ne ""} {
    lappend extra_args -min_access_points $::env(DRT_MIN_ACCESS_POINTS)
}

detailed_route \
    -bottom_routing_layer $min_layer \
    -top_routing_layer $max_layer \
    -output_maze $::env(OUT_PREFIX)_maze.log \
    -output_drc $::env(OUT_PREFIX).drc \
    -droute_end_iter $::env(DRT_OPT_ITERS) \
    -or_seed 42 \
    -verbose 1 \
    {*}$extra_args

write_db $::env(OUT_PREFIX).odb
write_def $::env(OUT_PREFIX).def
write_verilog $::env(OUT_PREFIX).nl.v
write_abstract_lef $::env(OUT_PREFIX).lef
