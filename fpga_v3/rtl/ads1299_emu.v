`timescale 1ns/1ps
// ads1299_emu - synthesizable stand-in for one TI ADS1299 (8 electrodes), for the FPGA bench (Phase 5).
// Test fixture only. It behaves like RTL_v3/tb/ads1299_model.v, but on the chip's own clock:
//
//   START rise   latch sample_in (8 x 24-bit codes), DRDY_N high, start the conversion
//   CONV_CYC     clock cycles later (504 = 504 us at 1 MHz: tSETTLE at the 8 kSPS setting) load the output
//                register {status 24'hC00000, ch1 .. ch8} (216 bits, MSB first) and pull DRDY_N low
//   SPI mode 1   the first SCLK rise after CS_N falls puts out the MSB, every later rise the next bit.
//                The chip samples DOUT at its SCLK falling edge, ONE clock after the rise. A registered
//                DOUT would come one clock late, so DOUT is combinational: in the cycle where SCLK has just
//                risen it already shows the new bit (the real device needs 17 ns, the chip waits 1 us).
//   DIN          every byte the chip sends before the first START (its setup commands: SDATAC, WREG ...,
//                RDATAC) is logged (up to 64 bytes) so the host can check them; later bytes are the 00h of
//                the data reads and are not logged.
// Lead-off is not emulated (status = 1100 0000 0000 0000 0000 0000).
module ads1299_emu #(
    parameter integer CONV_CYC = 504
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire         cs_n,
    input  wire         sclk,
    input  wire         din,
    output wire         dout,
    output reg          drdy_n,
    input  wire [191:0] sample_in,          // electrode c at [24c +: 24]
    output reg  [511:0] cmd_log,            // byte i at [8i +: 8]
    output reg  [6:0]   cmd_count
);
    reg [215:0] sr;
    reg [191:0] held;
    reg [9:0]   conv_cnt;
    reg         start_d, sclk_d, cs_d, first, started;
    reg [7:0]   in_sr;
    reg [2:0]   in_bits;
    integer     i;

    wire rise = ~cs_n & sclk & ~sclk_d;
    wire fall = ~cs_n & ~sclk & sclk_d;

    // the bit on DOUT: the MSB at the first rise, then the next bit at every later rise
    assign dout = (rise && !first) ? sr[214] : sr[215];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sr <= 216'd0; held <= 192'd0; conv_cnt <= 10'd0; drdy_n <= 1'b1;
            start_d <= 1'b0; sclk_d <= 1'b0; cs_d <= 1'b1; first <= 1'b1; started <= 1'b0;
            in_sr <= 8'd0; in_bits <= 3'd0; cmd_log <= 512'd0; cmd_count <= 7'd0;
        end else begin
            start_d <= start;
            sclk_d  <= sclk;
            cs_d    <= cs_n;
            if (start && !start_d) begin                        // conversion starts
                held     <= sample_in;
                drdy_n   <= 1'b1;
                conv_cnt <= CONV_CYC[9:0];
                started  <= 1'b1;
            end else if (conv_cnt != 10'd0) begin
                conv_cnt <= conv_cnt - 10'd1;
                if (conv_cnt == 10'd1) begin                    // conversion done
                    sr[215:192] <= 24'hC00000;
                    for (i = 0; i < 8; i = i + 1)
                        sr[191 - 24*i -: 24] <= held[24*i +: 24];
                    drdy_n <= 1'b0;
                end
            end
            if (cs_n && !cs_d) begin                            // CS_N rose: end of a transfer
                in_bits <= 3'd0;
            end
            if (!cs_n && cs_d) first <= 1'b1;                   // CS_N fell
            if (rise) begin
                if (first) first <= 1'b0;
                else       sr    <= {sr[214:0], 1'b0};
            end
            if (fall) begin                                     // DIN latched on SCLK falling edges
                in_sr   <= {in_sr[6:0], din};
                in_bits <= in_bits + 3'd1;
                if (in_bits == 3'd7 && !started && cmd_count < 7'd64) begin
                    cmd_log[8*cmd_count +: 8] <= {in_sr[6:0], din};
                    cmd_count <= cmd_count + 7'd1;
                end
            end
        end
    end
endmodule
