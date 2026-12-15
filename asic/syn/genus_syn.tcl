# genus_syn.tcl - logic synthesis of one v3 chip with Cadence Genus.
# Run from asic/syn:   genus -files genus_syn.tcl -log logs/genus
# Edit config.tcl first (library paths).

source config.tcl
file mkdir reports/$RUN out/$RUN logs

# ---- 1. Libraries ------------------------------------------------------------------------------------
set_db init_lib_search_path $LIB_DIRS
read_libs $LIB_FILES

# ---- 2. Read and elaborate the RTL -------------------------------------------------------------
set_db init_hdl_search_path $RTL_DIR
catch { set_db hdl_error_on_blackbox true }
read_hdl $RTL_FILES
elaborate $TOP
check_design -unresolved > reports/$RUN/check_design.rpt
check_design -all       >> reports/$RUN/check_design.rpt

# Keep the module hierarchy, so area and power can be reported per block.
set_db auto_ungroup none

# ---- 3. Constraints ------------------------------------------------------------------------------
read_sdc emg_top.sdc
catch { check_timing_intent > reports/$RUN/check_timing_intent.rpt }

if {$CLOCK_GATING} {
    set_db lp_insert_clock_gating true
}

# ---- 4. Synthesis ----------------------------------------------------------------------------------
set_db syn_generic_effort medium
set_db syn_map_effort     medium
set_db syn_opt_effort     medium
syn_generic
syn_map
syn_opt

# ---- 5. Reports ----------------------------------------------------------------------------------------
report_qor    > reports/$RUN/qor.rpt
report_area   > reports/$RUN/area.rpt
catch { report_area -depth 2 > reports/$RUN/area_by_block.rpt }
report_gates  > reports/$RUN/gates.rpt
report_timing > reports/$RUN/timing.rpt
catch { report_timing -max_paths 10 > reports/$RUN/timing_10.rpt }
report_power  > reports/$RUN/power.rpt
catch { report_power -by_hierarchy -levels 2 > reports/$RUN/power_by_block.rpt }
catch { report_clock_gating > reports/$RUN/clock_gating.rpt }
report_messages > reports/$RUN/messages.rpt

# ---- 6. Outputs (netlist and constraints for Innovus) -------------------------------------------------
write_hdl > out/$RUN/${TOP}_netlist.v
write_sdc > out/$RUN/${TOP}.sdc
catch { write_sdf -timescale ns > out/$RUN/${TOP}.sdf }
# (Innovus reads the netlist, the SDC and the libraries directly; write_design -innovus is gone in Genus 23)

puts "SYNTHESIS DONE: reports in reports/$RUN, netlist in out/$RUN"
exit
