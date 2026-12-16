# config.tcl - the only file you edit before running Genus.

# ---- Which library: sky130 | gpdk045 | tsmc65 ------------------------------------------------------
#   sky130  : SkyWater 130 nm, a real open-source process (Apache 2.0). Its files are not on the lab
#             server: copy sky130_fd_sc_hd_btp.tar.gz to ~/btp_semg/libs and unpack it there.
#   gpdk045 : Cadence's generic 45 nm teaching kit (not a real process), inside the Innovus install.
#   tsmc65  : TSMC 65 nm GP. Needs membership of the tsmc65 group; fill in the path when you have it.
set LIBRARY sky130

switch $LIBRARY {
    sky130 {
        set LIB_DIRS  [list [file normalize ../../libs/sky130_fd_sc_hd/lib]]
        set LIB_FILES [list sky130_fd_sc_hd__tt_025C_1v80.lib]     ;# typical: 1.8 V, 25 C
    }
    gpdk045 {
        set LIB_DIRS  [list /vlsi/cad/cadence/DDI2316/INNOVUS231/share/FoundationFlows/EXAMPLES/INNOVUS/DESIGN/GPDK/LIBS/GPDK045/timing]
        set LIB_FILES [list typical.lib]
    }
    tsmc65 {
        set LIB_DIRS  [list /REPLACE/WITH/THE/DIRECTORY/OF/THE/TSMC/LIB/FILES]
        set LIB_FILES [list tcbn65gplustc.lib]                      ;# typical: 1.0 V, 25 C
    }
    default { error "LIBRARY must be sky130, gpdk045 or tsmc65" }
}

# ---- The design ------------------------------------------------------------------------------
set TOP      emg_top
set RTL_DIR  ../../RTL_v3
set RTL_FILES [list \
    rst_sync.v emg_clk_gate.v emg_tp_ram.v \
    emg_spi_adc.v emg_filter.v emg_feat_alu.v emg_mitchell_sq.v emg_feat_accum.v emg_shift_norm.v \
    emg_lda_mac.v emg_chain_link.v emg_head_decide.v \
    emg_spi_slave.v emg_cfg_regs.v emg_core_ctrl.v emg_top.v]
# The clock gate in front of each memory: the library's own clock-gating cell where a wrapper exists
# (asic/syn/emg_clk_gate_<library>.v), otherwise the RTL model (a latch and an AND gate)
set CG_CELL_FILE [file normalize emg_clk_gate_$LIBRARY.v]
if {[file exists $CG_CELL_FILE]} {
    set RTL_FILES [lreplace $RTL_FILES 1 1 $CG_CELL_FILE]
}

# ---- Options ------------------------------------------------------------------------------------
# 1 = let Genus insert clock gating on enabled registers (lower power; the Phase 6 runs use 1).
set CLOCK_GATING 1
# Name of this run: reports go to reports/$RUN, the netlist to out/$RUN
# (_memcg: the design with one clock gate in front of each memory, 16 Dec 2026; the first runs, without it,
#  were ${LIBRARY}_typ_1MHz_cg0 and _cg1)
set RUN ${LIBRARY}_typ_1MHz_cg${CLOCK_GATING}_memcg
