# tsmc65_paths.tcl - where the TSMC 65 nm GP standard-cell kits are on the lab server, and the names of their
# cells. Read by syn/config.tcl (Genus) and pnr/innovus_pnr.tcl. The kits and everything made with them stay on
# the server (NDA).
#   LIBRARY tsmc65    -> kit tcbn65gplus     (standard Vt: fast, leaky; the comparison run)
#   LIBRARY tsmc65hvt -> kit tcbn65gplushvt  (high Vt: slower, much lower leakage; the main 65 nm numbers)

proc tsmc_kit {library} {
    switch $library {
        tsmc65    { return tcbn65gplus }
        tsmc65hvt { return tcbn65gplushvt }
        default   { error "not a TSMC library: $library" }
    }
}

# the kit's 'digital' folder: the first readable one below (TSMC_HOME=/path is tried first)
proc tsmc_home {{kit tcbn65gplus}} {
    global env
    set cands [list /vlsi/pdk/tsmc_gp_65_stdio/${kit}_200a/TSMCHOME/digital \
                    /vlsi/pdk/tsmc/TSMC_Shalabh_Feb26_2014/TSMCHOME/digital]
    if {[info exists env(TSMC_HOME)]} { set cands [linsert $cands 0 $env(TSMC_HOME)] }
    foreach d $cands {
        if {[file readable $d/Front_End/timing_power_noise/NLDM/${kit}_200a/${kit}tc.lib]} { return $d }
    }
    error "TSMC kit $kit not readable in: $cands (check 'id -nG' shows tsmc65; log in again after a group change)"
}

# a corner's timing library: tc = typical 1.0 V 25 C, wc = slow 0.9 V 125 C
proc tsmc_lib {kit corner} {
    return [tsmc_home $kit]/Front_End/timing_power_noise/NLDM/${kit}_200a/${kit}${corner}.lib
}

# what the kit adds to every cell name ("" in tcbn65gplus; read from the library's clock-gating cell CKLNQD1)
proc tsmc_suffix {lib} {
    if {[catch {exec grep -m1 -oE {cell *\( *"?CKLNQD1[A-Za-z]*"? *\)} $lib} hit]} {
        error "no CKLNQD1 cell found in $lib"
    }
    regexp {CKLNQD1([A-Za-z]*)} $hit -> sfx
    return $sfx
}

# the clock gate in front of each memory as the kit's clock-gating cell; written to gen/ (not in git)
proc tsmc_cg_wrapper {library sfx} {
    file mkdir gen
    set path [file normalize gen/emg_clk_gate_${library}.v]
    set f [open $path w]
    puts $f "// emg_clk_gate for TSMC 65 nm ($library), written by tsmc65_paths.tcl: the kit's integrated clock-gating"
    puts $f "// cell (latch + AND in one cell; TE = scan test enable, tied off). Same ports and function as RTL_v3/emg_clk_gate.v."
    puts $f "module emg_clk_gate (input wire clk, input wire en, output wire gclk);"
    puts $f "    CKLNQD1${sfx} u_icg (.CP(clk), .E(en), .TE(1'b0), .Q(gclk));"
    puts $f "endmodule"
    close $f
    return $path
}
