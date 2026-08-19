package require openlane

if {![info exists ::env(PC_LAYER_RUN_DIR)]} {
    puts stderr "PC_LAYER_RUN_DIR is required"
    exit 2
}

set run_dir [file normalize $::env(PC_LAYER_RUN_DIR)]
set config_tcl "$run_dir/config.tcl"
if {![file exists $config_tcl]} {
    puts stderr "Missing OpenLane run config: $config_tcl"
    exit 2
}

source $config_tcl

if {![info exists ::env(DESIGN_NAME)]} {
    set design_config "$run_dir/config.json"
    if {[info exists ::env(DESIGN_CONFIG)] && [file exists $::env(DESIGN_CONFIG)]} {
        set design_config $::env(DESIGN_CONFIG)
    }
    if {[file exists $design_config]} {
        set fh [open $design_config r]
        set config_text [read $fh]
        close $fh
        if {[regexp {\"DESIGN_NAME\"[[:space:]]*:[[:space:]]*\"([^\"]+)\"} $config_text -> design_name]} {
            set ::env(DESIGN_NAME) $design_name
        }
    }
}

if {![info exists ::env(DESIGN_NAME)]} {
    puts stderr "DESIGN_NAME is missing from sourced config and config.json"
    exit 2
}

set ::env(RUN_DIR) $run_dir
set ::env(CURRENT_DEF) "$run_dir/results/routing/$::env(DESIGN_NAME).def"
set ::env(CURRENT_ODB) "$run_dir/results/routing/$::env(DESIGN_NAME).odb"
set ::env(CURRENT_GDS) "$run_dir/results/signoff/$::env(DESIGN_NAME).gds"
set ::env(CURRENT_GUIDE) "$run_dir/tmp/routing/20-global.guide"

set mode "summary"
if {[info exists ::env(SIGNOFF_AUDIT_MODE)]} {
    set mode $::env(SIGNOFF_AUDIT_MODE)
}

file mkdir $::env(signoff_logs)
file mkdir $::env(signoff_reports)

if {$mode eq "antenna"} {
    set ::env(USE_ARC_ANTENNA_CHECK) 1
    run_antenna_check
} elseif {$mode eq "magic_drc_def"} {
    set ::env(MAGIC_DRC_USE_GDS) 0
    set ::env(drc_prefix) "$::env(signoff_reports)/drc_deflef"
    run_magic_drc
} elseif {$mode eq "magic_drc_gds"} {
    set ::env(MAGIC_DRC_USE_GDS) 1
    set ::env(drc_prefix) "$::env(signoff_reports)/drc_gds"
    run_magic_drc
} else {
    puts "PC_LAYER_RUN_DIR=$run_dir"
    puts "CURRENT_DEF=$::env(CURRENT_DEF)"
    puts "CURRENT_GDS=$::env(CURRENT_GDS)"
}
