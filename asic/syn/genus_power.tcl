# genus_power.tcl - power reports from a netlist that genus_syn.tcl already made (no new synthesis).
# Run from asic/syn:   genus -files genus_power.tcl -log logs/genus_power
# Uses RUN from config.tcl (the library and CLOCK_GATING decide which netlist is read).
# With real switching activity (a SAIF file from RTL_v3/tb/activity_v3.py + vcd2saif.py, real EMG):
#   SAIF=../power/emg_top_fors_s1_2s.saif genus -files genus_power.tcl -log logs/genus_power_saif
# The 10 MHz worst case (after CLOCK_MHZ=10 genus -files genus_syn.tcl), with the activity played 10x faster:
#   CLOCK_MHZ=10 SAIF=../power/emg_top_fors_s1_2s_memcg_10MHz.saif genus -files genus_power.tcl -log logs/genus_power_10MHz

source config.tcl
set NETLIST out/$RUN/${TOP}_netlist.v
set PRUN    ${RUN}_power
file mkdir reports/$PRUN

set_db init_lib_search_path $LIB_DIRS
read_libs $LIB_FILES
read_netlist $NETLIST
read_sdc [run_sdc]

if {[info exists env(SAIF)]} { set SAIF $env(SAIF) }
if {[info exists SAIF] && $SAIF ne ""} {
    set PRUN ${PRUN}_saif
    file mkdir reports/$PRUN
    # the SAIF holds one instance, tb/u_top = emg_top
    if {[catch {read_saif -instance tb/u_top $SAIF} err]} {
        puts "read_saif did not work: $err"
        if {[catch {read_stimulus -file $SAIF -format saif -dut_instance /tb/u_top} err2]} {
            puts "read_stimulus did not work either: $err2"
        }
    }
}

report_power > reports/$PRUN/power.rpt
# Per-block power (Genus 23, Joules engine): -by_hierarchy, two levels deep
catch { report_power -by_hierarchy -levels 2 > reports/$PRUN/power_by_block.rpt }
puts "POWER REPORTS DONE: reports/$PRUN"
exit
