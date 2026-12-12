`timescale 1ns/1ps
// mcu_spi_master - the microcontroller's SPI master for the FPGA bench (Phase 5). Test fixture only.
// The same timing as RTL_v3/tb/mcu_model.py (the master every chip test uses), counted in chip clocks
// (1 cycle = 1 us at the chip's 1 MHz):
//   CS_N low, CS_SETUP cycles; per bit: MOSI out, HALF cycles, sample MISO, SCLK high, HALF cycles,
//   SCLK low; after the last bit CS_HOLD cycles, CS_N high, GAP cycles before the next transfer.
//   SPI mode 0, MSB first. HALF = 2: SCLK = clock / 4 (250 kHz at 1 MHz), the fastest the chip allows.
// One CS line per board (cs_n[board]); up to 255 bytes per transfer (Phase 5d: the raw frame is 15C + 7
// bytes). Bytes 0-15 of tx / rx at [127-8i -: 8]; later tx bytes are 0; every received byte is also put out
// on rx_we / rx_idx / rx_byte (the AXI wrapper keeps them in its RX memory).
module mcu_spi_master #(
    parameter integer CS_SETUP = 4,
    parameter integer HALF     = 2,
    parameter integer CS_HOLD  = 2,
    parameter integer GAP      = 4
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,              // 1-cycle pulse (ignored while busy)
    input  wire [7:0]   nbytes,             // 1..255
    input  wire [1:0]   board,
    input  wire [127:0] tx,
    output reg  [127:0] rx,
    output reg          rx_we,              // a byte is complete (1 cycle)
    output reg  [7:0]   rx_idx,
    output reg  [7:0]   rx_byte,
    output wire         busy,
    output reg          done,               // 1-cycle pulse at the end of a transfer
    output reg          sclk,
    output reg          mosi,
    output reg  [2:0]   cs_n,
    input  wire         miso
);
    localparam [2:0] S_IDLE = 3'd0, S_SETUP = 3'd1, S_LOW = 3'd2, S_HIGH = 3'd3, S_HOLD = 3'd4, S_GAP = 3'd5;
    reg [2:0]   state;
    reg [7:0]   cnt;
    reg [10:0]  bit_i;                      // bit being sent, 0 = MSB of byte 0
    reg [10:0]  last_bit;
    reg [127:0] txs;                        // shifted left one bit per bit sent (0s come in)
    reg [6:0]   rsh;                        // bits of the byte coming in
    assign busy = (state != S_IDLE);
    wire [10:0] nbits_m1 = {nbytes, 3'b000} - 11'd1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; cnt <= 8'd0; bit_i <= 11'd0; last_bit <= 11'd0; txs <= 128'd0; rx <= 128'd0;
            done <= 1'b0; sclk <= 1'b0; mosi <= 1'b0; cs_n <= 3'b111;
            rsh <= 7'd0; rx_we <= 1'b0; rx_idx <= 8'd0; rx_byte <= 8'd0;
        end else begin
            done  <= 1'b0;
            rx_we <= 1'b0;
            case (state)
            S_IDLE:
                if (start) begin
                    txs      <= tx;
                    rx       <= 128'd0;
                    last_bit <= nbits_m1;                       // 8 * nbytes - 1 (up to 2039)
                    bit_i    <= 11'd0;
                    cs_n     <= ~(3'b001 << board);
                    cnt      <= CS_SETUP[7:0];
                    state    <= S_SETUP;
                end
            S_SETUP:
                if (cnt <= 8'd1) begin
                    mosi  <= txs[127];
                    cnt   <= HALF[7:0];
                    state <= S_LOW;
                end else cnt <= cnt - 8'd1;
            S_LOW:                                              // MOSI is out; SCLK low
                if (cnt <= 8'd1) begin
                    if (bit_i < 11'd128) rx[127 - bit_i[6:0]] <= miso;   // sampled at the rising edge
                    rsh <= {rsh[5:0], miso};
                    if (bit_i[2:0] == 3'd7) begin
                        rx_we   <= 1'b1;
                        rx_idx  <= bit_i[10:3];
                        rx_byte <= {rsh, miso};
                    end
                    sclk  <= 1'b1;
                    cnt   <= HALF[7:0];
                    state <= S_HIGH;
                end else cnt <= cnt - 8'd1;
            S_HIGH:
                if (cnt <= 8'd1) begin
                    sclk <= 1'b0;
                    if (bit_i == last_bit) begin
                        cnt   <= CS_HOLD[7:0];
                        state <= S_HOLD;
                        mosi  <= 1'b0;
                    end else begin
                        bit_i <= bit_i + 11'd1;
                        txs   <= {txs[126:0], 1'b0};
                        mosi  <= txs[126];
                        cnt   <= HALF[7:0];
                        state <= S_LOW;
                    end
                end else cnt <= cnt - 8'd1;
            S_HOLD:
                if (cnt <= 8'd1) begin
                    cs_n  <= 3'b111;
                    cnt   <= GAP[7:0];
                    state <= S_GAP;
                end else cnt <= cnt - 8'd1;
            S_GAP:
                if (cnt <= 8'd1) begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end else cnt <= cnt - 8'd1;
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
