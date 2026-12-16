// emg_clk_gate for SkyWater 130 nm: the library's integrated clock-gating cell (latch + AND, one cell).
// Genus and Innovus read it in place of RTL_v3/emg_clk_gate.v (asic/syn/config.tcl), so timing checks the
// enable against the clock and the clock tree treats the cell as a clock gate. Same ports, same function.
module emg_clk_gate (
    input  wire clk,
    input  wire en,
    output wire gclk
);
    sky130_fd_sc_hd__dlclkp_1 u_icg (.CLK(clk), .GATE(en), .GCLK(gclk));
endmodule
