source $::env(SCRIPTS_DIR)/tcl_commands/routing_base.tcl

proc targeted_diode_insertion {args} {
    if { ! [info exists ::env(TARGET_DIODE_PINS_FILE)] } {
        puts_info "Skipping targeted diode insertion: TARGET_DIODE_PINS_FILE is not set."
        return
    }
    if { ! [file exists $::env(TARGET_DIODE_PINS_FILE)] } {
        puts_info "Skipping targeted diode insertion: $::env(TARGET_DIODE_PINS_FILE) does not exist."
        return
    }

    increment_index
    TIMER::timer_start
    set log [index_file $::env(routing_logs)/targeted_diodes.log]
    puts_info "Running targeted diode insertion (log: [relpath . $log])..."

    set save_def [index_file $::env(routing_tmpfiles)/targeted_diodes.def]
    set save_odb [index_file $::env(routing_tmpfiles)/targeted_diodes.odb]

    manipulate_layout $::env(PWD)/physical/experimental/openlane/pc_network_shape/scripts/targeted_diodes.py place\
        -indexed_log $log\
        -output $save_odb\
        -output_def $save_def\
        --targets $::env(TARGET_DIODE_PINS_FILE)\
        --diode-cell $::env(DIODE_CELL)\
        --diode-pin $::env(DIODE_CELL_PIN)\
        --prefix TARGETDIODE\
        --allow-duplicate-net-diode

    set_def $save_def
    set_odb $save_odb

    detailed_placement_or\
        -outdir $::env(routing_tmpfiles)\
        -log $::env(routing_logs)/targeted_diode_legalization.log\
        -name [index_file targeted_diodes_legalized]

    TIMER::timer_stop
    exec echo "[TIMER::get_runtime]" | python3 $::env(SCRIPTS_DIR)/write_runtime.py "targeted diode insertion - openlane"
}

proc targeted_driver_clone {args} {
    if { ! [info exists ::env(TARGET_DRIVER_CLONE_PINS_FILE)] } {
        puts_info "Skipping targeted driver cloning: TARGET_DRIVER_CLONE_PINS_FILE is not set."
        return
    }
    if { ! [file exists $::env(TARGET_DRIVER_CLONE_PINS_FILE)] } {
        puts_info "Skipping targeted driver cloning: $::env(TARGET_DRIVER_CLONE_PINS_FILE) does not exist."
        return
    }

    increment_index
    TIMER::timer_start
    set log [index_file $::env(routing_logs)/targeted_driver_clone.log]
    puts_info "Running targeted driver cloning (log: [relpath . $log])..."

    set save_def [index_file $::env(routing_tmpfiles)/targeted_driver_clone.def]
    set save_odb [index_file $::env(routing_tmpfiles)/targeted_driver_clone.odb]

    manipulate_layout $::env(PWD)/physical/experimental/openlane/pc_network_shape/scripts/targeted_diodes.py clone-drivers\
        -indexed_log $log\
        -output $save_odb\
        -output_def $save_def\
        --targets $::env(TARGET_DRIVER_CLONE_PINS_FILE)\
        --prefix TARGETCLONE

    set_def $save_def
    set_odb $save_odb

    detailed_placement_or\
        -outdir $::env(routing_tmpfiles)\
        -log $::env(routing_logs)/targeted_driver_clone_legalization.log\
        -name [index_file targeted_driver_clone_legalized]

    TIMER::timer_stop
    exec echo "[TIMER::get_runtime]" | python3 $::env(SCRIPTS_DIR)/write_runtime.py "targeted driver cloning - openlane"
}

proc targeted_net_split {args} {
    if { ! [info exists ::env(TARGET_SPLIT_PINS_FILE)] } {
        puts_info "Skipping targeted net split: TARGET_SPLIT_PINS_FILE is not set."
        return
    }
    if { ! [file exists $::env(TARGET_SPLIT_PINS_FILE)] } {
        puts_info "Skipping targeted net split: $::env(TARGET_SPLIT_PINS_FILE) does not exist."
        return
    }

    increment_index
    TIMER::timer_start
    set log [index_file $::env(routing_logs)/targeted_net_split.log]
    puts_info "Running targeted net splitting (log: [relpath . $log])..."

    set save_def [index_file $::env(routing_tmpfiles)/targeted_net_split.def]
    set save_odb [index_file $::env(routing_tmpfiles)/targeted_net_split.odb]

    set split_args [list]
    if { [info exists ::env(TARGET_SPLIT_MAX_TARGETS)] && ($::env(TARGET_SPLIT_MAX_TARGETS) ne "") } {
        lappend split_args --max-targets $::env(TARGET_SPLIT_MAX_TARGETS)
    }
    if { [info exists ::env(TARGET_SPLIT_FRACTION_PCT)] && ($::env(TARGET_SPLIT_FRACTION_PCT) ne "") } {
        lappend split_args --fraction-pct $::env(TARGET_SPLIT_FRACTION_PCT)
    }

    manipulate_layout $::env(PWD)/physical/experimental/openlane/pc_network_shape/scripts/targeted_diodes.py split-nets\
        -indexed_log $log\
        -output $save_odb\
        -output_def $save_def\
        --targets $::env(TARGET_SPLIT_PINS_FILE)\
        --prefix TARGETSPLIT\
        {*}$split_args

    set_def $save_def
    set_odb $save_odb

    detailed_placement_or\
        -outdir $::env(routing_tmpfiles)\
        -log $::env(routing_logs)/targeted_net_split_legalization.log\
        -name [index_file targeted_net_split_legalized]

    TIMER::timer_stop
    exec echo "[TIMER::get_runtime]" | python3 $::env(SCRIPTS_DIR)/write_runtime.py "targeted net splitting - openlane"
}

proc run_routing {args} {
    puts_verbose "Starting routing process..."

    run_resizer_design_routing
    run_resizer_timing_routing

    if { [info exists ::env(DIODE_CELL)] && ($::env(DIODE_CELL) ne "") } {
        if { $::env(DIODE_ON_PORTS) ne "none" } {
            io_diode_insertion
        }
        if { $::env(RUN_HEURISTIC_DIODE_INSERTION) } {
            heuristic_diode_insertion
        }
        targeted_driver_clone
        targeted_diode_insertion
        targeted_net_split
    }

    add_route_obs
    global_routing

    if { $::env(RUN_FILL_INSERTION) } {
        ins_fill_cells
    }

    if { $::env(RUN_DRT) } {
        detailed_routing
    }

    check_wire_lengths
    scrot_klayout -layout $::env(CURRENT_DEF) -log $::env(routing_logs)/screenshot.log
    set ::env(timer_routed) [clock seconds]
}
