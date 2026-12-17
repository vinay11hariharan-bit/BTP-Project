// emg_clk_gate for TSMC 65 nm GP (tcbn65gplus): the library's integrated clock-gating cell CKLNQD1
// (latch + AND, one cell; TE is the scan test enable, tied off). Genus and Innovus read it in place of
// RTL_v3/emg_clk_gate.v (asic/syn/config.tcl), as emg_clk_gate_sky130.v does for SkyWater 130 nm.
module emg_clk_gate (
    input  wire clk,
    input  wire en,
    output wire gclk
);
    CKLNQD1 u_icg (.CP(clk), .E(en), .TE(1'b0), .Q(gclk));
endmodule
