# build.tcl - Vivado project + block design (Zynq PS + emg_axi_v3) + bitstream for the v3 bench (Phase 5)
#   GUI (Tcl console):  cd C:/BTP/btp_fpga/BTP-Project/fpga_v3   then   source build.tcl
#   command line:       cd fpga_v3 ; vivado -mode batch -source build.tcl
# Output in fpga_v3/out/: emg_v3.bit and emg_v3.hwh (copy BOTH to the PYNQ, same folder), timing.txt,
# utilization.txt and utilization_hier.txt (per module: the cost of one v3 chip, u_bench/brd[0].u_chip).
set here [file dirname [file normalize [info script]]]
set proj $here/vivado_proj
set out  $here/out
file mkdir $out

create_project emg_v3 $proj -part xc7z020clg400-1 -force
add_files [glob $here/../RTL_v3/emg_*.v]
add_files $here/../RTL_v3/rst_sync.v
add_files [glob $here/rtl/*.v]
# FPGA build: no clock gate in front of the memories (RTL_v3/emg_clk_gate.v), the clock stays on the clock network
set_property verilog_define {EMG_FPGA} [current_fileset]
add_files -fileset constrs_1 $here/constraints/pynq.xdc
update_compile_order -fileset sources_1

# ---- block design: Zynq PS, FCLK0 10 MHz (run_v3.py sets 1 or 10 MHz at run time), M_AXI_GP0 -> emg_axi_v3
create_bd_design emg
set ps [create_bd_cell -type ip -vlnv [get_ipdefs -filter {NAME == processing_system7}] ps7]
set_property -dict [list \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
    CONFIG.PCW_EN_RST0_PORT {1} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {10}] $ps
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} $ps

create_bd_cell -type module -reference emg_axi_v3 emg
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/ps7/M_AXI_GP0} Slave {/emg/s_axi} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins emg/s_axi]

create_bd_port -dir O -from 3 -to 0 led
connect_bd_net [get_bd_pins emg/led] [get_bd_ports led]

assign_bd_address
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data]] {
    set_property range  512K       $seg
    set_property offset 0x40000000 $seg
}
validate_bd_design
save_bd_design

set wrapper [make_wrapper -files [get_files emg.bd] -top]
add_files -norecurse $wrapper
set_property top emg_wrapper [current_fileset]
update_compile_order -fileset sources_1

# ---- synthesis, implementation, bitstream
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    error "implementation failed, see the Messages tab / $proj/emg_v3.runs/impl_1/runme.log"
}
open_run impl_1
report_utilization                    -file $out/utilization.txt
report_utilization -hierarchical      -file $out/utilization_hier.txt
report_timing_summary                 -file $out/timing.txt

file copy -force [lindex [glob $proj/emg_v3.runs/impl_1/*.bit] 0] $out/emg_v3.bit
set hwh [glob -nocomplain $proj/emg_v3.gen/sources_1/bd/emg/hw_handoff/emg.hwh \
                           $proj/emg_v3.srcs/sources_1/bd/emg/hw_handoff/emg.hwh]
file copy -force [lindex $hwh 0] $out/emg_v3.hwh
puts "Done: $out/emg_v3.bit and $out/emg_v3.hwh"
