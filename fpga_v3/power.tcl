# power.tcl - Vivado power estimate of the v3 bench at 10 MHz (the build clock, the worst case) and at 1 MHz
# (the chip's real clock). Run after build.tcl, on the implemented design (no new build):
#   GUI (Tcl console):  cd C:/BTP/btp_fpga/BTP-Project/fpga_v3   then   source power.tcl
#   command line:       cd fpga_v3 ; vivado -mode batch -source power.tcl
# Output in fpga_v3/out/: power_10MHz.txt and power_1MHz.txt. In each, look at:
#   - "Dynamic (W)" in the summary: the whole board design, mostly the Zynq processor (PS7), not our chip;
#   - the "By Hierarchy" table: the row of one v3 chip (u_bench/brd[0].u_chip, as in utilization_hier.txt).
# The switching activity is Vivado's default (no simulation file): 12.5 % of clocks on inputs and registers,
# a rough estimate (Vivado marks it "Low" confidence). The ASIC numbers (asic/) use the real EMG activity.
# Static power (leakage of the whole Zynq chip) does not depend on our design.
set here [file dirname [file normalize [info script]]]
set proj $here/vivado_proj
set out  $here/out
file mkdir $out

open_project $proj/emg_v3.xpr
open_run impl_1

# 1) as built: FCLK0 = 10 MHz (100 ns), the clock in the Zynq constraints
report_power -file $out/power_10MHz.txt -hierarchical_depth 8
puts "clocks used for power_10MHz.txt:"
report_clocks

# 2) the chip's real clock, 1 MHz (1000 ns): the same clock pin, new period. Only this power estimate changes;
#    nothing is saved to the project.
set fclk [get_pins -hierarchical -regexp {.*PS7_i/FCLKCLK\[0\]}]
if {[llength $fclk] != 1} { error "FCLK0 pin not found (got: $fclk)" }
create_clock -name clk_fpga_0 -period 1000.0 $fclk
report_power -file $out/power_1MHz.txt -hierarchical_depth 8
puts "clocks used for power_1MHz.txt:"
report_clocks

close_project
puts "Done: $out/power_10MHz.txt and $out/power_1MHz.txt"
