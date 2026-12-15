`timescale 1ns/1ps
// dump_activity - records the switching activity of chip 0 (tb.brd[0].u_top) for power analysis (Phase 6).
// Recording starts at START pulse number dump_from and stops at dump_to (one START per 1 ms of EMG,
// counted from arming), so the SPI configuration and the warm-up are left out. Used by tb/activity_v3.py;
// the VCD it writes is turned into a SAIF file by tb/vcd2saif.py.
module dump_activity;
    integer n, n0, n1, i;
    initial begin
        n = 0;
        if (!$value$plusargs("dump_from=%d", n0)) n0 = 2000;
        if (!$value$plusargs("dump_to=%d", n1))   n1 = 4000;
        $dumpfile("activity.vcd");
        $dumpvars(0, tb.brd[0].u_top);
        // register arrays are not recorded by $dumpvars(0, ...): name every word (memories inside
        // emg_tp_ram are rebuilt from their write ports by vcd2saif.py instead)
        for (i = 0; i < 4; i = i + 1) begin
            $dumpvars(0, tb.brd[0].u_top.u_filt.y1s[i]);
            $dumpvars(0, tb.brd[0].u_top.u_filt.y2s[i]);
            $dumpvars(0, tb.brd[0].u_top.u_accum.bank_chg[i]);
        end
        for (i = 0; i < 13; i = i + 1) begin
            $dumpvars(0, tb.brd[0].u_top.u_link.part[i]);
            $dumpvars(0, tb.brd[0].u_top.u_cfg.row_tab[i]);
        end
        for (i = 0; i < 17; i = i + 1)
            $dumpvars(0, tb.brd[0].u_top.u_cfg.coef[i]);
        $dumpoff;
    end
    always @(posedge tb.convst0) begin
        n = n + 1;
        if (n == n0) $dumpon;
        if (n == n1) $dumpoff;
    end
endmodule
