# innovus_pnr.tcl - place and route of one v3 chip (emg_top) with Cadence Innovus, SkyWater 130 nm or TSMC 65 nm GP.
# Run from asic/pnr:    innovus -nowin -files innovus_pnr.tcl -log logs/innovus
# Input: the clock-gated Genus netlist and its SDC (asic/syn/out/$RUN), the sky130 library (~/btp_semg/libs).
# Flow: floorplan -> power ring, stripes, rails -> well taps -> place -> CTS -> route -> hold/setup fixes
#       -> fillers -> checks (DRC, connectivity, antenna) -> timing, area, power (real EMG activity) -> outputs.
# To look at the layout afterwards (as in EE671 Assignment 4):
#       innovus          then at the prompt:   restoreDesign out/sky130_typ_1MHz_cg1_memcg/emg_top_done.enc.dat emg_top
#       (the 10 MHz run: out/sky130_typ_10MHz_cg1_memcg/...)

# Library: LIBRARY=sky130 (default), tsmc65hvt, tsmc65 or gpdk045 in front of the innovus command, e.g.
#   LIBRARY=tsmc65hvt innovus -nowin -files innovus_pnr.tcl -log logs/innovus_tsmc65hvt
set LIBRARY sky130
if {[info exists env(LIBRARY)]} { set LIBRARY $env(LIBRARY) }
set TAP_INTERVAL 14     ;# um between well taps in a row
set CAP_TT ""; set CAP_SS ""   ;# capacitance tables (none: wire parasitics from the technology LEF)
switch $LIBRARY {
    sky130 {      ;# SkyWater 130 nm, sky130_fd_sc_hd (real, open source), from ~/btp_semg/libs
        set LIBDIR   [file normalize ../../libs/sky130_fd_sc_hd]
        set LEFS     [list $LIBDIR/lef/sky130_fd_sc_hd__nom.tlef $LIBDIR/lef/sky130_fd_sc_hd.lef]
        set LIB_TT   $LIBDIR/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
        set LIB_SS   $LIBDIR/lib/sky130_fd_sc_hd__ss_100C_1v60.lib
        set NODE 130; set SITE unithd; set PWR VPWR; set GND VGND; set BODY {VPB VNB}
        set RING_H met5; set RING_V met4; set STRIPE met4; set RING_W 5; set STRIPE_W 1.6
        set WELLTAP sky130_fd_sc_hd__tapvpwrvgnd_1
        set FILLERS {sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_1}
        set CLKBUF  {sky130_fd_sc_hd__clkbuf_2 sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8 sky130_fd_sc_hd__clkbuf_16}
        set CLKINV  {sky130_fd_sc_hd__clkinv_2 sky130_fd_sc_hd__clkinv_4 sky130_fd_sc_hd__clkinv_8 sky130_fd_sc_hd__clkinv_16}
        set DIODE   sky130_fd_sc_hd__diode_2
    }
    gpdk045 {     ;# Cadence generic 45 nm (gsclib045, a teaching process, not a real foundry), inside Innovus
        set LIBDIR   /vlsi/cad/cadence/DDI2316/INNOVUS231/share/FoundationFlows/EXAMPLES/INNOVUS/DESIGN/GPDK/LIBS/GPDK045
        set LEFS     [list $LIBDIR/gsclib045.lef]
        set LIB_TT   $LIBDIR/timing/typical.lib
        set LIB_SS   $LIBDIR/timing/slow.lib
        set NODE 45; set SITE CoreSite; set PWR VDD; set GND VSS; set BODY {}
        set RING_H Metal9; set RING_V Metal8; set STRIPE Metal8; set RING_W 2; set STRIPE_W 1
        set WELLTAP {}
        set FILLERS {FILL64 FILL32 FILL16 FILL8 FILL4 FILL2 FILL1}
        set CLKBUF  {CLKBUFX2 CLKBUFX4 CLKBUFX8 CLKBUFX12 CLKBUFX16}
        set CLKINV  {CLKINVX2 CLKINVX4 CLKINVX8 CLKINVX12 CLKINVX16}
        set DIODE   ANTENNA
    }
    tsmc65 - tsmc65hvt {   ;# TSMC 65 nm GP: tcbn65gplushvt (high Vt) or tcbn65gplus (standard Vt); 6 metal layers;
                           ;# on the lab server only (NDA)
        source ../tsmc65_paths.tcl   ;# where the kits are, and their cell-name suffix
        set KIT      [tsmc_kit $LIBRARY]
        set TSMC     [tsmc_home $KIT]
        set LEFS     [list $TSMC/Back_End/lef/${KIT}_200a/lef/${KIT}_6lmT2.lef]
        set LIB_TT   [tsmc_lib $KIT tc]  ;# 1.0 V, 25 C
        set LIB_SS   [tsmc_lib $KIT wc]  ;# 0.9 V, 125 C
        set SFX      [tsmc_suffix $LIB_TT]
        # capacitance tables belong to the process (metal stack), the same for every Vt: from the standard-Vt kit
        set CAPDIR   [tsmc_home tcbn65gplus]/Back_End/lef/tcbn65gplus_200a/techfiles/captable
        set CAP_TT   $CAPDIR/cln65g+_1p06m+alrdl_typical_top2.captable
        set CAP_SS   $CAPDIR/cln65g+_1p06m+alrdl_rcworst_top2.captable
        set NODE 65; set SITE core; set PWR VDD; set GND VSS; set BODY {}
        set RING_H M5; set RING_V M6; set STRIPE M6; set RING_W 2; set STRIPE_W 1
        set WELLTAP {}       ;# none: the tcbn65gplus cells carry their own well taps (no TAP* cell)
        set FILLERS auto     ;# the plain fillers FILL<n>[suffix] of the LEF, not the special N-well ones
                             ;# (FILL_NW_*, FILL1_LL) that the LEF also holds
        set DIODE   auto     ;# ANTENNA[suffix]
        set CLKBUF  {}; foreach n {CKBD2 CKBD4 CKBD8 CKBD12 CKBD16} { lappend CLKBUF $n$SFX }
        set CLKINV  {}; foreach n {CKND2 CKND4 CKND8 CKND12 CKND16} { lappend CLKINV $n$SFX }
    }
    default { error "LIBRARY must be sky130, tsmc65hvt, tsmc65 or gpdk045" }
}
# Clock: CLOCK_MHZ=1 (default, the real chip) or CLOCK_MHZ=10 (the worst case: the same chip clocked 10x faster,
# with the real-EMG activity played 10x faster), e.g.
#   CLOCK_MHZ=10 innovus -nowin -files innovus_pnr.tcl -log logs/innovus_10MHz
# Run Genus with the same CLOCK_MHZ first: its SDC (in ../syn/out/$RUN) carries the clock period.
set CLOCK_MHZ 1
if {[info exists env(CLOCK_MHZ)]} { set CLOCK_MHZ $env(CLOCK_MHZ) }
set RUN     ${LIBRARY}_typ_${CLOCK_MHZ}MHz_cg1_memcg    ;# must match RUN in ../syn/config.tcl
set TOP     emg_top
set NETLIST [file normalize ../syn/out/$RUN/${TOP}_netlist.v]
set SDC     [file normalize ../syn/out/$RUN/${TOP}.sdc]
if {$CLOCK_MHZ == 1} {
    set SAIF [file normalize ../power/emg_top_fors_s1_2s_memcg.saif]
} else {
    set SAIF [file normalize ../power/emg_top_fors_s1_2s_memcg_${CLOCK_MHZ}MHz.saif]   ;# from ../power/scale_saif.py
}
if {[info exists env(SAIF)]} { set SAIF [file normalize $env(SAIF)] }   ;# D22: the _cmd activity files
if {![file exists $NETLIST]} { error "no netlist $NETLIST: run Genus with CLOCK_MHZ=$CLOCK_MHZ first" }
if {![file exists $SAIF]}    { error "no activity file $SAIF: make it with ../power/scale_saif.py" }
puts "RUN $RUN   clock $CLOCK_MHZ MHz   SAIF $SAIF"
set UTIL    0.60                ;# core utilisation: cells / core area
set OUT     out/$RUN
set REP     reports/$RUN
file mkdir $OUT $REP logs

setMultiCpuUsage -localCpu 8

# ---- 1. Read the design ----------------------------------------------------------------------------------
set init_verilog   $NETLIST
set init_top_cell  $TOP
set init_lef_file  $LEFS
set init_mmmc_file mmmc.tcl
set init_pwr_net   $PWR
set init_gnd_net   $GND
init_design
setDesignMode -process $NODE

globalNetConnect $PWR -type pgpin -pin $PWR -all
globalNetConnect $GND -type pgpin -pin $GND -all
if {[llength $BODY]} {               ;# sky130 body pins: N-well to power, P-well to ground
    globalNetConnect $PWR -type pgpin -pin [lindex $BODY 0] -all
    globalNetConnect $GND -type pgpin -pin [lindex $BODY 1] -all
}
globalNetConnect $PWR -type tiehi -all
globalNetConnect $GND -type tielo -all

# cells found in the LEF by name (TSMC: fillers and the antenna diode are physical-only, not in the .lib),
# widest first
proc lib_cells {regex} {
    set out {}
    foreach c [dbGet head.libCells] {
        set n [dbGet $c.name]
        if {[regexp $regex $n]} { lappend out [list $n [dbGet $c.size_x]] }
    }
    set names {}
    foreach c [lsort -real -decreasing -index 1 $out] { lappend names [lindex $c 0] }
    return $names
}
if {$FILLERS eq "auto"} { set FILLERS [lib_cells {^FILL[0-9]+[A-Z]*$}] }
if {$WELLTAP eq "auto"} { set WELLTAP [lindex [lib_cells {^TAPCELL}] 0] }
if {$DIODE   eq "auto"} { set DIODE   [lindex [lib_cells {^ANTENNA[A-Z]*$}] 0] }
puts "FILLERS: $FILLERS"
puts "WELLTAP: [expr {$WELLTAP eq {} ? {none (the cells have their own well taps)} : $WELLTAP}]"
puts "DIODE: $DIODE   CLKBUF: $CLKBUF   CLKINV: $CLKINV"
if {![llength $FILLERS]} { error "no filler cells found in the LEF" }

# ---- 2. Floorplan: a square core at 60 % utilisation, 20 um margin for the power ring -----------------------
floorPlan -site $SITE -r 1.0 $UTIL 20 20 20 20

# ---- 3. Power: ring on the two top metals, vertical stripes, cell rails ---------------------------------------
addRing -nets [list $PWR $GND] -type core_rings -layer [list top $RING_H bottom $RING_H left $RING_V right $RING_V] \
        -width $RING_W -spacing 2 -offset 2
addStripe -nets [list $PWR $GND] -layer $STRIPE -direction vertical -width $STRIPE_W -spacing 1.7 \
        -set_to_set_distance 80 -start_from left -start_offset 20
sroute -connect {corePin} -nets [list $PWR $GND]

# ---- 4. Well taps (sky130 hd cells have no taps of their own: one every 14 um; TSMC: every 25 um if the kit has a tap cell) --
if {$WELLTAP ne ""} { addWellTap -cell $WELLTAP -cellInterval $TAP_INTERVAL -prefix WELLTAP }

# ---- 5. Place (the pins are placed around the edge automatically) ------------------------------------------
catch { setPlaceMode -place_global_place_io_pins true }
placeDesign
optDesign -preCTS -outDir $REP/preCTS

# ---- 6. Clock tree ------------------------------------------------------------------------------------------
catch { set_ccopt_property buffer_cells   $CLKBUF }
catch { set_ccopt_property inverter_cells $CLKINV }
clock_opt_design         ;# Innovus 23: the place_opt_design flow needs clock_opt_design (ccopt_design is refused)
optDesign -postCTS -outDir $REP/postCTS
setOptMode -holdTargetSlack 0.05          ;# fix hold with 50 ps to spare (first run ended at -0.000 ns, 1 path)
optDesign -postCTS -hold -outDir $REP/postCTS_hold

# ---- 7. Route (with antenna diodes where a long wire needs one; first run: 1 violation on mcu_mosi) -----------
setNanoRouteMode -drouteFixAntenna true
catch { setNanoRouteMode -routeInsertAntennaDiode true -routeAntennaCellName $DIODE }
routeDesign
setAnalysisMode -analysisType onChipVariation
optDesign -postRoute -outDir $REP/postRoute
optDesign -postRoute -hold -outDir $REP/postRoute_hold

# ---- 8. Fillers ---------------------------------------------------------------------------------------------
addFiller -cell $FILLERS -prefix FILL
catch { ecoRoute }
# repair what the router left (the 10 MHz run ended with 1 DRC violation); a no-op on a clean layout
catch { ecoRoute -fix_drc }

# ---- 9. Checks: DRC, connectivity, antenna (the Assignment 4 report wants 0 violations) ---------------------
if {[catch { verify_drc -report $REP/drc.rpt }]} { catch { verifyGeometry -report $REP/drc.rpt } }
# signal nets and power nets checked separately (as in EE671 Assignment 4). sky130 cells also have body pins
# VNB / VPB: they connect through the wells and the well-tap cells, not through metal, so the power check lists
# them as "unconnected"; count the others with:  grep "unconnected terminal" connectivity_power.rpt | grep -v "/VNB;\|/VPB;"
verifyConnectivity -type regular -error 1000000 -report $REP/connectivity_signal.rpt
verifyConnectivity -type special -error 1000000 -report $REP/connectivity_power.rpt
catch { verifyProcessAntenna -report $REP/antenna.rpt }

# ---- 10. Reports: timing, area, power ------------------------------------------------------------------------
timeDesign -postRoute -outDir $REP/timing_setup
timeDesign -postRoute -hold -outDir $REP/timing_hold
catch { report_area > $REP/area.rpt }
catch { summaryReport -noHtml -outfile $REP/summary.rpt }
# power at the typical corner, with the switching activity of the simulation on real FORS-EMG
set_power_analysis_mode -method static -analysis_view view_tt
catch { read_activity_file -reset }
if {[catch { read_activity_file -format SAIF -scope tb/u_top $SAIF } err]} { puts "SAIF NOT READ: $err" }
report_power -outfile $REP/power.rpt
catch { report_power -hierarchy all -outfile $REP/power_by_block.rpt }

# ---- 11. Outputs -------------------------------------------------------------------------------------------
saveNetlist $OUT/${TOP}_pnr.v
catch { write_sdf $OUT/${TOP}_pnr.sdf }
catch { defOut -floorplan -netlist -routing $OUT/${TOP}.def }
saveDesign $OUT/${TOP}_done.enc

puts "PLACE AND ROUTE DONE: reports in $REP, design in $OUT/${TOP}_done.enc.dat"
exit
