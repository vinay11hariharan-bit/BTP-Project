// lec_rtl_vs_pnr_tsmc65hvt.do - TSMC 65 nm GP high-Vt version of lec_rtl_vs_pnr.do. Cadence Conformal LEC: is the placed-and-routed netlist logically identical to the RTL?
// Golden = the verified RTL (RTL_v3/*.v); revised = the Innovus netlist (clock gating, clock tree, buffers,
// hold fixes, antenna diodes). Run from asic/lec:   lec -xl -nogui -dofile lec_rtl_vs_pnr_tsmc65hvt.do
// The library is on the lab server only (TSMC NDA); this dofile, the logs and reports stay there too.
// If check_tsmc65.sh used the other kit folder (/vlsi/pdk/tsmc/TSMC_Shalabh_Feb26_2014/...), change the library line.
set log file lec_rtl_vs_pnr_tsmc65hvt.log -replace
set dofile abort exit
usage -auto

// ---- the cell library (both sides use it; cells without a function, e.g. diodes, become black boxes)
set undefined cell black_box -noascend -both
read library -liberty -both /vlsi/pdk/tsmc_gp_65_stdio/tcbn65gplushvt_200a/TSMCHOME/digital/Front_End/timing_power_noise/NLDM/tcbn65gplushvt_200a/tcbn65gplushvttc.lib

// ---- golden: the RTL; revised: the routed netlist
read design -verilog2k -golden -sensitive -root emg_top \
    ../../RTL_v3/rst_sync.v ../../RTL_v3/emg_clk_gate.v ../../RTL_v3/emg_tp_ram.v ../../RTL_v3/emg_spi_adc.v ../../RTL_v3/emg_filter.v \
    ../../RTL_v3/emg_feat_alu.v ../../RTL_v3/emg_mitchell_sq.v ../../RTL_v3/emg_feat_accum.v \
    ../../RTL_v3/emg_shift_norm.v ../../RTL_v3/emg_lda_mac.v ../../RTL_v3/emg_chain_link.v \
    ../../RTL_v3/emg_head_decide.v ../../RTL_v3/emg_spi_slave.v ../../RTL_v3/emg_cfg_regs.v \
    ../../RTL_v3/emg_core_ctrl.v ../../RTL_v3/emg_top.v
read design -verilog -revised -sensitive -root emg_top ../pnr/out/tsmc65hvt_typ_1MHz_cg1_memcg/emg_top_pnr.v

// ---- modelling: clock gates inserted by Genus, registers that synthesis found constant
set flatten model -gated_clock
set flatten model -seq_constant
set analyze option -auto

// ---- map the registers and compare every output and register input
set system mode lec
analyze datapath -merge
add compared points -all
compare

// ---- results
report compare data -class nonequivalent -class abort -class notcompared
report unmapped points -summary
report statistics
report verification
report verification > lec_verification_tsmc65hvt.rpt
exit -force
