`timescale 1ns/1ps
// emg_axi_v3 - the v3 FPGA bench (emg_bench_v3: 1-3 unmodified v3 chips + ADS1299 emulators + the MCU's
// SPI master) behind an AXI4-Lite port, so the Zynq's ARM (Python on the PYNQ) can play the
// microcontroller, feed the samples and read the decisions. Test fixture only (Phase 5).
// Everything runs on s_axi_aclk (FCLK0): 1 MHz = real time, 10 MHz = 10x real time.
//
// Byte addresses (32-bit accesses):
//   0x00000 CTRL    rw  [0] run (0 = chips and emulators in reset)  [2:1] nb, boards 1-3  [3] auto_dec
//                       (read 0x7E8 of the head after every decision into the log)  [4] last (every sample
//                       has been written: repeat the last one instead of flagging an underrun)
//   0x00004 STATUS  r   [0] underrun (sticky)  [1] SPI busy  [2] run  [3] done (last and every sample
//                       played)  [4] decision overlap (a decision came while the last was being read)
//   0x00008 AVAIL   rw  samples written so far (24 bits)
//   0x0000C IDX     r   samples played so far (24 bits)
//   0x00010 NDEC    r   decisions logged so far (20 bits)
//   0x00014 ID      r   0x454D4733 ("EMG3")
//   0x00018 SPI     w   [7:0] bytes (1-255)  [9:8] board  [16] start;   r: [0] busy
//   0x00020-0x0002C TX  rw  transfer bytes 0-15, byte 4i+k in word i bits [31-8k -: 8]; later bytes are 0
//   0x00030-0x0003C RX  r   the first 16 bytes received in the last host transfer, same layout
//   0x00040 RING    r   log2 of the ring buffer's samples (12: 4096)
//   0x00044 DRDY    r   [2:0] the chips' data-ready pins (a new read-out is published; cleared by a read)
//   0x03000 + 4i    r   (Phase 5d) every byte received in the last host transfer, bytes 4i..4i+3, byte 4i in
//                       bits 31:24 (up to 255 bytes: a raw frame, SPI command 0x04)
//   0x01000 + 0x100*j + 4i  r  emulator j's command log, bytes 4i..4i+3 (byte 4i in bits 31:24), i < 16
//   0x01080 + 0x100*j       r  emulator j's command count
//   0x02000 + 4i    r   decision log word i (i = decision number mod 1024), see emg_bench_v3
//   0x40000 + 64s + 4w  w  ring buffer: sample s (mod 4096), word w (0-11): electrode 2w in bits 31:16,
//                       2w+1 in bits 15:0 (the top 16 bits of the 24-bit ADS1299 codes)
// Change nb only while run = 0. Load the chips (SPI) after run = 1; they start sampling only when armed.
module emg_axi_v3 #(
    parameter integer RING_LOG2 = 12,
    parameter integer CONV_CYC  = 504
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 s_axi_aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi, ASSOCIATED_RESET s_axi_aresetn" *)
    input  wire        s_axi_aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 s_axi_aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        s_axi_aresetn,

    input  wire [18:0] s_axi_awaddr,
    input  wire [2:0]  s_axi_awprot,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output reg         s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [18:0] s_axi_araddr,
    input  wire [2:0]  s_axi_arprot,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output reg  [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready,

    output wire [3:0]  led                    // LD0 decision (toggles), LD1 SPI busy, LD2 run, LD3 underrun
);
    wire clk = s_axi_aclk;

    // ------------------------------------------------------------------ write channel
    reg        aw_ok, w_ok;
    reg [18:0] waddr;
    reg [31:0] wdata;
    wire       wr = aw_ok & w_ok;

    assign s_axi_awready = ~aw_ok & ~s_axi_bvalid;
    assign s_axi_wready  = ~w_ok  & ~s_axi_bvalid;
    assign s_axi_bresp   = 2'b00;

    always @(posedge clk) begin
        if (!s_axi_aresetn) begin
            aw_ok <= 1'b0; w_ok <= 1'b0; s_axi_bvalid <= 1'b0;
        end else begin
            if (s_axi_awvalid && s_axi_awready) begin waddr <= s_axi_awaddr; aw_ok <= 1'b1; end
            if (s_axi_wvalid  && s_axi_wready)  begin wdata <= s_axi_wdata;  w_ok  <= 1'b1; end
            if (wr)                                 begin aw_ok <= 1'b0; w_ok <= 1'b0; s_axi_bvalid <= 1'b1; end
            if (s_axi_bvalid && s_axi_bready)   s_axi_bvalid <= 1'b0;
        end
    end

    wire wr_reg = wr && waddr[18:12] == 7'd0;
    wire wr_smp = wr && waddr[18];

    // ------------------------------------------------------------------ registers
    reg         run, auto_dec, last, h_start;
    reg  [1:0]  nb;
    reg  [23:0] avail;
    reg  [7:0]  h_nbytes;
    reg  [1:0]  h_board;
    reg  [31:0] tx [0:3];

    always @(posedge clk) begin
        h_start <= 1'b0;
        if (!s_axi_aresetn) begin
            run <= 1'b0; auto_dec <= 1'b0; last <= 1'b0; nb <= 2'd2; avail <= 24'd0;
            h_nbytes <= 8'd0; h_board <= 2'd0;
        end else if (wr_reg) begin
            case (waddr[6:2])
                5'd0: begin
                    run      <= wdata[0];
                    nb       <= (wdata[2:1] == 2'd0) ? 2'd1 : wdata[2:1];
                    auto_dec <= wdata[3];
                    last     <= wdata[4];
                end
                5'd2: avail <= wdata[23:0];
                5'd6: begin
                    h_nbytes <= wdata[7:0];
                    h_board  <= wdata[9:8];
                    h_start  <= wdata[16];
                end
                5'd8, 5'd9, 5'd10, 5'd11: tx[waddr[3:2]] <= wdata;
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------ ring buffer and decision log (block RAM)
    localparam integer SWORDS = 1 << (RING_LOG2 + 4);
    reg  [31:0] smp_ram [0:SWORDS-1];
    reg  [31:0] smp_rdata;
    wire        smp_re;
    wire [RING_LOG2+3:0] smp_raddr;
    always @(posedge clk) begin
        if (wr_smp) smp_ram[waddr[RING_LOG2+5:2]] <= wdata;
        if (smp_re) smp_rdata <= smp_ram[smp_raddr];
    end

    wire        dec_we;
    wire [31:0] dec_word;
    wire [19:0] ndec;
    reg  [31:0] dec_ram [0:1023];
    wire [9:0]  dec_waddr = ndec[9:0] - 10'd1;              // ndec counts the word being written
    always @(posedge clk) if (dec_we) dec_ram[dec_waddr] <= dec_word;

    // ------------------------------------------------------------------ the bench
    wire [23:0]   idx;
    wire          underrun, spi_busy, dec_overlap, led_dec;
    wire [127:0]  h_rx;
    wire [1535:0] cmd_log;
    wire [20:0]   cmd_count;
    wire          hrx_we;
    wire [7:0]    hrx_idx, hrx_byte;
    wire [2:0]    drdy;

    // the host transfer's received bytes (Phase 5d: raw frames up to 255 bytes), 4 per word, byte 0 in 31:24
    reg  [31:0] rx_ram [0:63];
    reg  [31:0] rx_q;
    always @(posedge clk)
        if (hrx_we) rx_ram[hrx_idx[7:2]][31 - 8 * hrx_idx[1:0] -: 8] <= hrx_byte;
    integer ri;
    initial for (ri = 0; ri < 64; ri = ri + 1) rx_ram[ri] = 32'd0;    // a frame's last word may be partly written

    emg_bench_v3 #(
        .RING_LOG2 (RING_LOG2),
        .CONV_CYC  (CONV_CYC)
    ) u_bench (
        .clk(clk), .run(run & s_axi_aresetn), .nb(nb), .auto_dec(auto_dec),
        .smp_re(smp_re), .smp_raddr(smp_raddr), .smp_rdata(smp_rdata), .avail(avail), .last(last),
        .idx(idx), .underrun(underrun),
        .h_start(h_start), .h_nbytes(h_nbytes), .h_board(h_board),
        .h_tx({tx[0], tx[1], tx[2], tx[3]}), .h_rx(h_rx), .spi_busy(spi_busy),
        .hrx_we(hrx_we), .hrx_idx(hrx_idx), .hrx_byte(hrx_byte), .drdy(drdy),
        .dec_we(dec_we), .dec_word(dec_word), .ndec(ndec), .dec_overlap(dec_overlap), .led_dec(led_dec),
        .cmd_log(cmd_log), .cmd_count(cmd_count));

    assign led = {underrun, run, spi_busy, led_dec};
    wire done = last && (idx >= avail);

    // ------------------------------------------------------------------ read channel
    reg        r_pend;
    reg [18:0] raddr;
    reg [31:0] dec_q;

    assign s_axi_arready = ~r_pend & ~s_axi_rvalid;
    assign s_axi_rresp   = 2'b00;

    wire [1:0] lj = raddr[9:8];                             // emulator of the command log
    wire [3:0] li = raddr[5:2];

    always @(posedge clk) begin
        if (!s_axi_aresetn) begin
            r_pend <= 1'b0; s_axi_rvalid <= 1'b0;
        end else begin
            if (s_axi_arvalid && s_axi_arready) begin
                raddr  <= s_axi_araddr;
                dec_q  <= dec_ram[s_axi_araddr[11:2]];
                rx_q   <= rx_ram[s_axi_araddr[7:2]];
                r_pend <= 1'b1;
            end
            if (r_pend) begin
                r_pend       <= 1'b0;
                s_axi_rvalid <= 1'b1;
                if (raddr[18:12] == 7'd2)
                    s_axi_rdata <= dec_q;
                else if (raddr[18:12] == 7'd3)
                    s_axi_rdata <= rx_q;
                else if (raddr[18:12] == 7'd1) begin
                    if (lj == 2'd3)
                        s_axi_rdata <= 32'd0;
                    else if (raddr[7])
                        s_axi_rdata <= {25'd0, cmd_count[7*lj +: 7]};
                    else
                        s_axi_rdata <= {cmd_log[512*lj + 32*li +: 8], cmd_log[512*lj + 32*li + 8 +: 8],
                                        cmd_log[512*lj + 32*li + 16 +: 8], cmd_log[512*lj + 32*li + 24 +: 8]};
                end else case (raddr[6:2])
                    5'd0:  s_axi_rdata <= {27'd0, last, auto_dec, nb, run};
                    5'd1:  s_axi_rdata <= {27'd0, dec_overlap, done, run, spi_busy, underrun};
                    5'd2:  s_axi_rdata <= {8'd0, avail};
                    5'd3:  s_axi_rdata <= {8'd0, idx};
                    5'd4:  s_axi_rdata <= {12'd0, ndec};
                    5'd5:  s_axi_rdata <= 32'h454D4733;
                    5'd6:  s_axi_rdata <= {31'd0, spi_busy};
                    5'd8, 5'd9, 5'd10, 5'd11: s_axi_rdata <= tx[raddr[3:2]];
                    5'd12: s_axi_rdata <= h_rx[127:96];
                    5'd13: s_axi_rdata <= h_rx[95:64];
                    5'd14: s_axi_rdata <= h_rx[63:32];
                    5'd15: s_axi_rdata <= h_rx[31:0];
                    5'd16: s_axi_rdata <= RING_LOG2;
                    5'd17: s_axi_rdata <= {29'd0, drdy};
                    default: s_axi_rdata <= 32'd0;
                endcase
            end
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
        end
    end
endmodule
