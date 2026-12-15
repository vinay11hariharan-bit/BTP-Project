# innovus_pnr.tcl - place and route of one v3 chip (emg_top) with Cadence Innovus, SkyWater 130 nm.
# Run from asic/pnr:    innovus -nowin -files innovus_pnr.tcl -log logs/innovus
# Input: the clock-gated Genus netlist and its SDC (asic/syn/out/$RUN), the sky130 library (~/btp_semg/libs).
# Flow: floorplan -> power ring, stripes, rails -> well taps -> place -> CTS -> route -> hold/setup fixes
#       -> fillers -> checks (DRC, connectivity, antenna) -> timing, area, power (real EMG activity) -> outputs.
# To look at the layout afterwards (as in EE671 Assignment 4):
#       innovus          then at the prompt:   restoreDesign out/sky130_typ_1MHz_cg1/emg_top_done.enc.dat emg_top

set RUN     sky130_typ_1MHz_cg1
set TOP     emg_top
set LIBDIR  [file normalize ../../libs/sky130_fd_sc_hd]
set NETLIST [file normalize ../syn/out/$RUN/${TOP}_netlist.v]
set SDC     [file normalize ../syn/out/$RUN/${TOP}.sdc]
set SAIF    [file normalize ../power/emg_top_fors_s1_2s.saif]
set UTIL    0.60                ;# core utilisation: cells / core area
set OUT     out/$RUN
set REP     reports/$RUN
file mkdir $OUT $REP logs

setMultiCpuUsage -localCpu 8

# ---- 1. Read the design ----------------------------------------------------------------------------------
set init_verilog   $NETLIST
set init_top_cell  $TOP
set init_lef_file  [list $LIBDIR/lef/sky130_fd_sc_hd__nom.tlef $LIBDIR/lef/sky130_fd_sc_hd.lef]
set init_mmmc_file mmmc.tcl
set init_pwr_net   {VPWR}
set init_gnd_net   {VGND}
init_design
setDesignMode -process 130

globalNetConnect VPWR -type pgpin -pin VPWR -all
globalNetConnect VPWR -type pgpin -pin VPB  -all
globalNetConnect VGND -type pgpin -pin VGND -all
globalNetConnect VGND -type pgpin -pin VNB  -all
globalNetConnect VPWR -type tiehi -all
globalNetConnect VGND -type tielo -all

# ---- 2. Floorplan: a square core at 60 % utilisation, 20 um margin for the power ring -----------------------
floorPlan -site unithd -r 1.0 $UTIL 20 20 20 20

# ---- 3. Power: ring on met4/met5, vertical stripes on met4, cell rails on met1 -----------------------------
addRing -nets {VPWR VGND} -type core_rings -layer {top met5 bottom met5 left met4 right met4} \
        -width 5 -spacing 2 -offset 2
addStripe -nets {VPWR VGND} -layer met4 -direction vertical -width 1.6 -spacing 1.7 \
        -set_to_set_distance 80 -start_from left -start_offset 20
sroute -connect {corePin} -nets {VPWR VGND}

# ---- 4. Well taps: sky130 hd cells have no taps of their own; one every 14 um ------------------------------
addWellTap -cell sky130_fd_sc_hd__tapvpwrvgnd_1 -cellInterval 14 -prefix WELLTAP

# ---- 5. Place (the pins are placed around the edge automatically) ------------------------------------------
catch { setPlaceMode -place_global_place_io_pins true }
placeDesign
optDesign -preCTS -outDir $REP/preCTS

# ---- 6. Clock tree ------------------------------------------------------------------------------------------
catch { set_ccopt_property buffer_cells   {sky130_fd_sc_hd__clkbuf_2 sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8 sky130_fd_sc_hd__clkbuf_16} }
catch { set_ccopt_property inverter_cells {sky130_fd_sc_hd__clkinv_2 sky130_fd_sc_hd__clkinv_4 sky130_fd_sc_hd__clkinv_8 sky130_fd_sc_hd__clkinv_16} }
clock_opt_design         ;# Innovus 23: the place_opt_design flow needs clock_opt_design (ccopt_design is refused)
optDesign -postCTS -outDir $REP/postCTS
setOptMode -holdTargetSlack 0.05          ;# fix hold with 50 ps to spare (first run ended at -0.000 ns, 1 path)
optDesign -postCTS -hold -outDir $REP/postCTS_hold

# ---- 7. Route (with antenna diodes where a long wire needs one; first run: 1 violation on mcu_mosi) -----------
setNanoRouteMode -drouteFixAntenna true
catch { setNanoRouteMode -routeInsertAntennaDiode true -routeAntennaCellName sky130_fd_sc_hd__diode_2 }
routeDesign
setAnalysisMode -analysisType onChipVariation
optDesign -postRoute -outDir $REP/postRoute
optDesign -postRoute -hold -outDir $REP/postRoute_hold

# ---- 8. Fillers ---------------------------------------------------------------------------------------------
addFiller -cell {sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_1} -prefix FILL
catch { ecoRoute }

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
