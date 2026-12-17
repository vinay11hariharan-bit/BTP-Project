# config.tcl - the only file you edit before running Genus.

# ---- Which library: sky130 | gpdk045 | tsmc65 | tsmc65hvt ---------------------------------------------
#   sky130  : SkyWater 130 nm, a real open-source process (Apache 2.0). Its files are not on the lab
#             server: copy sky130_fd_sc_hd_btp.tar.gz to ~/btp_semg/libs and unpack it there.
#   gpdk045 : Cadence's generic 45 nm teaching kit (not a real process), inside the Innovus install.
#   tsmc65hvt : TSMC 65 nm GP, high-Vt cells (tcbn65gplushvt): low leakage, the main 65 nm numbers.
#   tsmc65    : TSMC 65 nm GP, standard-Vt cells (tcbn65gplus): fast but leaky, kept for comparison.
#             Both on the lab server only (groups tsmc65 and tsmc_gp_65_stdio). Their files, and every netlist and
#             report made with them, stay on the server (NDA).
# Set it here, or in front of the command:   LIBRARY=tsmc65hvt genus -files genus_syn.tcl -log logs/genus_tsmc65hvt
set LIBRARY sky130
if {[info exists env(LIBRARY)]} { set LIBRARY $env(LIBRARY) }

# TSMC 65 nm GP: where the kits are and their cell names (asic/tsmc65_paths.tcl, also read by Innovus)
source [file normalize ../tsmc65_paths.tcl]

switch $LIBRARY {
    sky130 {
        set LIB_DIRS  [list [file normalize ../../libs/sky130_fd_sc_hd/lib]]
        set LIB_FILES [list sky130_fd_sc_hd__tt_025C_1v80.lib]     ;# typical: 1.8 V, 25 C
    }
    gpdk045 {
        set LIB_DIRS  [list /vlsi/cad/cadence/DDI2316/INNOVUS231/share/FoundationFlows/EXAMPLES/INNOVUS/DESIGN/GPDK/LIBS/GPDK045/timing]
        set LIB_FILES [list typical.lib]
    }
    tsmc65 - tsmc65hvt {
        set TSMC_KIT  [tsmc_kit $LIBRARY]
        set TSMC_LIB  [tsmc_lib $TSMC_KIT tc]                       ;# typical: 1.0 V, 25 C
        set LIB_DIRS  [list [file dirname $TSMC_LIB]]
        set LIB_FILES [list [file tail $TSMC_LIB]]
        set TSMC_SFX  [tsmc_suffix $TSMC_LIB]
        puts "TSMC kit $TSMC_KIT: cell names end in '$TSMC_SFX' (e.g. CKLNQD1$TSMC_SFX)"
    }
    default { error "LIBRARY must be sky130, gpdk045, tsmc65 or tsmc65hvt" }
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
# (asic/syn/emg_clk_gate_<library>.v; for TSMC written to gen/ with the kit's cell name), otherwise the RTL
# model (a latch and an AND gate)
if {[string match tsmc65* $LIBRARY]} {
    set CG_CELL_FILE [tsmc_cg_wrapper $LIBRARY $TSMC_SFX]
} else {
    set CG_CELL_FILE [file normalize emg_clk_gate_$LIBRARY.v]
}
if {[file exists $CG_CELL_FILE]} {
    set RTL_FILES [lreplace $RTL_FILES 1 1 $CG_CELL_FILE]
}

# ---- Options ------------------------------------------------------------------------------------
# 1 = let Genus insert clock gating on enabled registers (lower power; the Phase 6 runs use 1).
set CLOCK_GATING 1
# Clock in MHz: 1 = the chip's real clock. 10 = the worst-case run (the same design clocked 10x faster, as the
# FPGA bench runs it; area under a 100 ns constraint, power with the real-EMG activity played 10x faster).
# Set it here, or in front of the command:   CLOCK_MHZ=10 genus -files genus_syn.tcl -log logs/genus_10MHz
set CLOCK_MHZ 1
if {[info exists env(CLOCK_MHZ)]} { set CLOCK_MHZ $env(CLOCK_MHZ) }
# Name of this run: reports go to reports/$RUN, the netlist to out/$RUN
# (_memcg: the design with one clock gate in front of each memory, 16 Dec 2026; the first runs, without it,
#  were ${LIBRARY}_typ_1MHz_cg0 and _cg1)
set RUN ${LIBRARY}_typ_${CLOCK_MHZ}MHz_cg${CLOCK_GATING}_memcg

# The constraints for this clock: emg_top.sdc with its period set to 1000 / CLOCK_MHZ ns (the input and output
# delays are 30 % of the period, so they scale with it). Written next to the reports and read from there.
proc run_sdc {} {
    global CLOCK_MHZ RUN
    set period [format %.1f [expr {1000.0 / $CLOCK_MHZ}]]
    set f [open emg_top.sdc r]; set txt [read $f]; close $f
    if {![regsub {set PERIOD [0-9.]+} $txt "set PERIOD $period" txt]} { error "emg_top.sdc: no 'set PERIOD' line" }
    file mkdir reports/$RUN
    set out reports/$RUN/emg_top_${CLOCK_MHZ}MHz.sdc
    set f [open $out w]; puts -nonewline $f $txt; close $f
    puts "CONSTRAINTS: $out (clock period $period ns)"
    return $out
}
