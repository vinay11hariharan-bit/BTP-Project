# mmmc.tcl - timing corners for Innovus. Read by innovus_pnr.tcl, which sets LIB_TT and LIB_SS for the library.
#   setup is checked at the slow corner (1.60 V, 100 C) and the typical corner; hold at the typical corner.
#   Power is reported at the typical corner (1.80 V, 25 C), like the Genus runs.
# Wire resistance and capacitance come from the technology LEF (no separate extraction file for sky130).
create_library_set -name lib_tt -timing [list $LIB_TT]
create_library_set -name lib_ss -timing [list $LIB_SS]
create_rc_corner   -name rc_nom
create_delay_corner -name dc_tt -library_set lib_tt -rc_corner rc_nom
create_delay_corner -name dc_ss -library_set lib_ss -rc_corner rc_nom
create_constraint_mode -name cm_func -sdc_files [list $SDC]
create_analysis_view -name view_tt -constraint_mode cm_func -delay_corner dc_tt
create_analysis_view -name view_ss -constraint_mode cm_func -delay_corner dc_ss
set_analysis_view -setup [list view_ss view_tt] -hold [list view_tt]
