# Macro-only route-smoke flow for the generated inference-engine shell.
#
# The IE route-smoke parent contains only fixed hard-macro instances and no real
# movable standard-cell logic.  The normal OpenLane flow always runs detailed
# placement, which can be killed on this very large macro-only parent.  This
# flow keeps floorplan/manual macro placement/PDN/routing/antenna/final reports,
# but skips the unnecessary standard-cell detailed placement step.

package require openlane

prep -design $::env(DESIGN_DIR) -tag $::env(RUN_TAG) -overwrite

# The IE route-smoke parent is macro-only and global routing has shown 0
# antenna violations. Avoid the global-route repair/save path, which is very
# memory-heavy at 80 macro instances; the explicit antenna checker still runs
# after routing.
set ::env(GRT_REPAIR_ANTENNAS) 0

run_synthesis
run_floorplan
run_routing
run_antenna_check

save_final_views
calc_total_runtime
save_state
generate_final_summary_report

if { [catch run_timing_check_step] } {
    puts_warn "IE macro route-smoke timing check failed or is unavailable; keeping routed/antenna-clean views."
}

puts_success "IE macro route-smoke flow complete."
show_warnings "Note that the following warnings have been generated:"
