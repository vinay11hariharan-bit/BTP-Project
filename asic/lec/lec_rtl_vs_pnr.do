// lec_rtl_vs_pnr.do - Cadence Conformal LEC: is the placed-and-routed netlist logically identical to the RTL?
// Golden = the verified RTL (RTL_v3/*.v); revised = the Innovus netlist (clock gating, clock tree, buffers,
// hold fixes, antenna diodes). Run from asic/lec:   lec -xl -nogui -dofile lec_rtl_vs_pnr.do
// (the run and library below are the SkyWater 130 nm ones; change both lines for another library)
// Result (16 Dec 2026, first design, before the memory clock gates): PASS, 14,824 flip-flops + 18 outputs equivalent, 0 aborts; about 28 minutes CPU.
// The 12 hard points in the filter's shared multiplier are resolved by Conformal's automatic abort analysis.
set log file lec_rtl_vs_pnr.log -replace
set dofile abort exit
usage -auto

// ---- the cell library (both sides use it; cells without a function, e.g. diodes, become black boxes)
set undefined cell black_box -noascend -both
read library -liberty -both ../../libs/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib

// ---- golden: the RTL; revised: the routed netlist
read design -verilog2k -golden -sensitive -root emg_top \
    ../../RTL_v3/rst_sync.v ../../RTL_v3/emg_clk_gate.v ../../RTL_v3/emg_tp_ram.v ../../RTL_v3/emg_spi_adc.v ../../RTL_v3/emg_filter.v \
    ../../RTL_v3/emg_feat_alu.v ../../RTL_v3/emg_mitchell_sq.v ../../RTL_v3/emg_feat_accum.v \
    ../../RTL_v3/emg_shift_norm.v ../../RTL_v3/emg_lda_mac.v ../../RTL_v3/emg_chain_link.v \
    ../../RTL_v3/emg_head_decide.v ../../RTL_v3/emg_spi_slave.v ../../RTL_v3/emg_cfg_regs.v \
    ../../RTL_v3/emg_core_ctrl.v ../../RTL_v3/emg_top.v
read design -verilog -revised -sensitive -root emg_top ../pnr/out/sky130_typ_1MHz_cg1_memcg/emg_top_pnr.v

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
report verification > lec_verification.rpt
exit -force
