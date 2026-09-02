# Local compatibility override for the pinned OpenLane/OpenROAD pair used here.
# The stock script passes "-verbose 1" to detailed_route; this OpenROAD build
# rejects that argument form.
source $::env(SCRIPTS_DIR)/openroad/common/io.tcl
read

set_thread_count $::env(ROUTING_CORES)

set min_layer $::env(RT_MIN_LAYER)
if { [info exists ::env(DRT_MIN_LAYER)] } {
    set min_layer $::env(DRT_MIN_LAYER)
}

set max_layer $::env(RT_MAX_LAYER)
if { [info exists ::env(DRT_MAX_LAYER)] } {
    set max_layer $::env(DRT_MAX_LAYER)
}

read_guides $::env(CURRENT_GUIDE)

detailed_route\
    -bottom_routing_layer $min_layer\
    -top_routing_layer $max_layer

write
