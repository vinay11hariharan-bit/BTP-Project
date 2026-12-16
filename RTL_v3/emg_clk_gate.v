`default_nettype none

// emg_clk_gate - one clock gate in front of a memory (Phase 6, ASIC power).
// gclk = clk while en was 1 just before the rising edge, otherwise held low: the memory's storage sees a
// clock edge only in the cycles it is written. Its writes are already conditioned on the same enable, so
// gating changes no result, only where the clock goes (proved by the regression with the gate in, and by
// Conformal LEC on the routed netlist).
//   Simulation (default): a latch open while clk is low, then an AND, the textbook integrated clock gate.
//   FPGA (EMG_FPGA defined, fpga_v3/build.tcl): no gate, gclk = clk; FPGAs must keep the clock on the
//     clock network, and the write enable alone gives the same behaviour.
//   ASIC: asic/syn/emg_clk_gate_<library>.v replaces this file with the library's integrated clock-gating
//     cell (sky130: sky130_fd_sc_hd__dlclkp_1), so timing and the clock tree treat it as a clock gate.
module emg_clk_gate (
    input  wire clk,
    input  wire en,
    output wire gclk
);
`ifdef EMG_FPGA
    assign gclk = clk;
`else
    reg en_l;
    always @(*) begin
        if (!clk) en_l = en;          // transparent while the clock is low, holds while it is high
    end
    assign gclk = clk & en_l;
`endif
endmodule

`default_nettype wire
