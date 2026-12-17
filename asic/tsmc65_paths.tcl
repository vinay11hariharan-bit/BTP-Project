# tsmc65_paths.tcl - where the TSMC 65 nm GP standard-cell kit is on the lab server. Read by
# syn/config.tcl (Genus) and pnr/innovus_pnr.tcl. The kit and everything made with it stay on the server (NDA).
# tsmc_home: the kit's 'digital' folder, the first readable one below (TSMC_HOME=/path overrides)
proc tsmc_home {} {
    global env
    set cands [list /vlsi/pdk/tsmc_gp_65_stdio/tcbn65gplus_200a/TSMCHOME/digital \
                    /vlsi/pdk/tsmc/TSMC_Shalabh_Feb26_2014/TSMCHOME/digital]
    if {[info exists env(TSMC_HOME)]} { set cands [list $env(TSMC_HOME)] }
    foreach d $cands {
        if {[file readable $d/Front_End/timing_power_noise/NLDM/tcbn65gplus_200a/tcbn65gplustc.lib]} { return $d }
    }
    error "TSMC 65 nm library not readable in: $cands (check 'id -nG' shows tsmc65; log in again after a group change)"
}
