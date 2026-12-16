`default_nettype none

// emg_tp_ram - two-port memory (one write port, one registered read port), one clock.
// The storage is clocked through a clock gate (emg_clk_gate) that opens only in the cycles with we = 1:
// most memories are written rarely (the weights only at calibration, the feature copies once per window),
// so their storage registers and the clock gates Genus adds per word no longer see every clock edge.
// The read register stays on clk (Genus gates it with re).
module emg_tp_ram #(
    parameter W     = 64,
    parameter DEPTH = 24,
    parameter AW    = 5
) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] waddr,
    input  wire [W-1:0]  wdata,
    input  wire          re,
    input  wire [AW-1:0] raddr,
    output reg  [W-1:0]  rdata
);

    reg [W-1:0] mem [0:DEPTH-1];
    wire wclk;

    emg_clk_gate u_cg (.clk(clk), .en(we), .gclk(wclk));

    always @(posedge wclk) begin
        if (we) begin
            mem[waddr] <= wdata;
        end
    end

// no read-write collisions possible
    always @(posedge clk) begin
        if (re) begin
            rdata <= mem[raddr];
        end
    end

endmodule

`default_nettype wire
