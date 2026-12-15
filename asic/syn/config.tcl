# config.tcl - the only file you edit before running Genus.
# Fill in the library paths printed by find_libs.sh.

# ---- Standard-cell library (TSMC 65 nm GP) -------------------------------------------------
# The directory that holds the .lib files, and the typical-corner file name.
# Typical corner (tc: 1.0 V, 25 C) is what we report area and power at.
set LIB_DIRS  [list /REPLACE/WITH/THE/DIRECTORY/OF/THE/LIB/FILES]
set LIB_FILES [list tcbn65gplustc.lib]

# ---- The design ------------------------------------------------------------------------------
set TOP      emg_top
set RTL_DIR  ../../RTL_v3
set RTL_FILES [list \
    rst_sync.v emg_tp_ram.v \
    emg_spi_adc.v emg_filter.v emg_feat_alu.v emg_mitchell_sq.v emg_feat_accum.v emg_shift_norm.v \
    emg_lda_mac.v emg_chain_link.v emg_head_decide.v \
    emg_spi_slave.v emg_cfg_regs.v emg_core_ctrl.v emg_top.v]

# ---- Options ------------------------------------------------------------------------------------
# 1 = let Genus insert clock gating on enabled registers (lower power). Start with 0, then try 1.
set CLOCK_GATING 0
# Name of this run: reports go to reports/$RUN, the netlist to out/$RUN
set RUN tc_1MHz_cg$CLOCK_GATING
