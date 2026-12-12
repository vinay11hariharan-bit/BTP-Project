`timescale 1ns/1ps
// emg_bench_v3 - 1 to 3 v3 chips (RTL_v3/emg_top.v, UNMODIFIED) wired as a board chain, each with its own
// ADS1299 emulator, plus the microcontroller's SPI master and the sample feed. Test fixture only (Phase 5).
//
// One clock for everything (the chips, the emulators, this bench): 1 MHz = real time, 10 MHz = 10x real time.
// Every timing in the chips and the emulators is counted in cycles, so the decisions are the same at any clock.
//
//   chain     nb (1-3) boards; board 0 is the head. prs_up = 1 on boards 1.., prs_dn = 1 on boards up to
//             nb-2; ids and run ripple down; rdy is the AND of the active boards; the others are held in
//             reset and cut out (as on the boards when fewer are plugged in). Change nb only while run = 0.
//   samples   cur holds the next sample of all electrodes (24 x 16 bits: the top 16 bits of each 24-bit
//             code, which is all the chip's filter uses; the emulators send {code16, 8'h00}). Board j's
//             emulator gets electrodes 8j .. 8j+7. At every START of the head (all boards START together)
//             the emulators latch cur, idx counts it, and the next sample is fetched from the ring buffer
//             (12 words, slot idx mod 2^RING_LOG2, 16-word stride; electrode 2w in bits 31:16 of word w,
//             2w+1 in bits 15:0). avail = samples the host has written so far. If a sample is needed that
//             is not there yet: underrun (sticky) - unless last = 1 (the host has written everything),
//             then the last sample repeats.
//   SPI       one master, one CS per board (cs_n[j]); MISO from the board whose mcu_miso_oe is 1 (D10).
//             Works while run = 1 (the chips are out of reset; they are configured before they are armed).
//             Host transfers (h_*) and, with auto_dec = 1, an automatic read of the head's 0x7E8 after
//             every decision (what a real microcontroller does to get the decision); the automatic read
//             goes first.
//   decisions each automatic read gives one log word:
//             {1, conf_group pins [2:0], dec_rest pin, 0x7E8 [10:0] = {conf_group, rest, group, row}, idx[15:0]}
module emg_bench_v3 #(
    parameter integer RING_LOG2 = 12,
    parameter integer CONV_CYC  = 504
) (
    input  wire                      clk,
    input  wire                      run,          // 0 = chips and emulators in reset
    input  wire [1:0]                nb,           // boards in the chain, 1-3
    input  wire                      auto_dec,
    // sample ring buffer (block RAM in the AXI wrapper), read with 1 cycle of latency
    output reg                       smp_re,
    output reg  [RING_LOG2+3:0]      smp_raddr,
    input  wire [31:0]               smp_rdata,
    input  wire [23:0]               avail,
    input  wire                      last,
    output reg  [23:0]               idx,
    output reg                       underrun,
    // host SPI
    input  wire                      h_start,
    input  wire [7:0]                h_nbytes,     // 1..255 (Phase 5d: raw frames)
    input  wire [1:0]                h_board,
    input  wire [127:0]              h_tx,
    output reg  [127:0]              h_rx,
    output wire                      spi_busy,     // a host transfer may not start while 1
    output reg                       hrx_we,       // a byte of the host's transfer came in (Phase 5d)
    output reg  [7:0]                hrx_idx,
    output reg  [7:0]                hrx_byte,
    output wire [2:0]                drdy,         // the chips' data-ready pins (mcu_drdy), active boards
    // decisions
    output reg                       dec_we,
    output reg  [31:0]               dec_word,
    output reg  [19:0]               ndec,
    output reg                       dec_overlap,  // a decision came while the last one was still being read
    output reg                       led_dec,
    // emulators' command logs
    output wire [3*512-1:0]          cmd_log,
    output wire [3*7-1:0]            cmd_count
);
    // ------------------------------------------------------------------ the chips and their emulators
    wire [2:0] active  = (nb == 2'd3) ? 3'b111 : (nb == 2'd2) ? 3'b011 : 3'b001;
    wire [2:0] arst_n  = active & {3{run}};

    wire [2:0] convst, drdy_n, a_cs_n, a_sclk, a_miso, a_mosi;
    wire [2:0] m_miso, m_oe, m_drdy, dec_valid, dec_rest, rdy;
    wire [8:0] conf_group;
    wire [1:0] id_o [0:2];
    wire [2:0] run_o, dat_o, vld_o;
    wire [2:0] m_cs_n;
    wire       m_sclk, m_mosi;
    wire       all_rdy = &(rdy | ~active);
    reg  [383:0] cur;                                       // the next sample, 24 electrodes x 16 bits

    genvar j;
    generate for (j = 0; j < 3; j = j + 1) begin : brd
        wire [191:0] codes;
        genvar c;
        for (c = 0; c < 8; c = c + 1) begin : el
            assign codes[24*c +: 24] = {cur[16*(8*j + c) +: 16], 8'h00};
        end
        emg_top #(
            .CMAX       (8),
            .SAMPLE_DIV (1000)
        ) u_chip (
            .clk_sys     (clk),
            .arst_n      (arst_n[j]),
            .adc_convst  (convst[j]),
            .adc_drdy_n  (drdy_n[j]),
            .adc_cs_n    (a_cs_n[j]),
            .adc_sclk    (a_sclk[j]),
            .adc_miso    (a_miso[j]),
            .adc_mosi    (a_mosi[j]),
            .mcu_cs_n    (m_cs_n[j]),
            .mcu_sclk    (m_sclk),
            .mcu_mosi    (m_mosi),
            .mcu_miso    (m_miso[j]),
            .mcu_miso_oe (m_oe[j]),
            .mcu_drdy    (m_drdy[j]),
            .prs_up_i    (j > 0 ? 1'b1 : 1'b0),
            .prs_dn_i    (j + 1 < 3 ? active[(j + 1) % 3] : 1'b0),
            .id_i        (j > 0 ? id_o[(j + 2) % 3] : 2'd0),
            .id_o        (id_o[j]),
            .run_i       (j > 0 ? run_o[(j + 2) % 3] : 1'b0),
            .run_o       (run_o[j]),
            .rdy_o       (rdy[j]),
            .all_rdy_i   (all_rdy),
            .up_dat_i    (j + 1 < 3 ? (dat_o[(j + 1) % 3] & active[(j + 1) % 3]) : 1'b0),
            .up_vld_i    (j + 1 < 3 ? (vld_o[(j + 1) % 3] & active[(j + 1) % 3]) : 1'b0),
            .up_dat_o    (dat_o[j]),
            .up_vld_o    (vld_o[j]),
            .dec_valid   (dec_valid[j]),
            .dec_rest    (dec_rest[j]),
            .conf_group  (conf_group[3*j +: 3])
        );
        ads1299_emu #(
            .CONV_CYC (CONV_CYC)
        ) u_ads (
            .clk       (clk),
            .rst_n     (arst_n[j]),
            .start     (convst[j]),
            .cs_n      (a_cs_n[j]),
            .sclk      (a_sclk[j]),
            .din       (a_mosi[j]),
            .dout      (a_miso[j]),
            .drdy_n    (drdy_n[j]),
            .sample_in (codes),
            .cmd_log   (cmd_log[512*j +: 512]),
            .cmd_count (cmd_count[7*j +: 7])
        );
    end endgenerate

    wire miso = |(m_miso & m_oe & active);

    // ------------------------------------------------------------------ sample feed
    localparam [RING_LOG2-1:0] SLOT_MASK = {RING_LOG2{1'b1}};
    reg        convst0_d, have_cur, fetching, cap, cap2;
    reg [3:0]  w_cnt, w_cap, w_cap2;
    reg [23:0] fetch_idx;

    always @(posedge clk) begin
        if (!run) begin
            idx <= 24'd0; underrun <= 1'b0; convst0_d <= 1'b0; have_cur <= 1'b0; fetching <= 1'b0;
            cap <= 1'b0; cap2 <= 1'b0; smp_re <= 1'b0; w_cnt <= 4'd0; w_cap <= 4'd0; w_cap2 <= 4'd0;
            fetch_idx <= 24'd0;
            smp_raddr <= {(RING_LOG2+4){1'b0}};
        end else begin
            convst0_d <= convst[0];
            smp_re    <= 1'b0;
            cap       <= 1'b0;
            cap2      <= cap;                                   // the RAM answers one cycle after it sees
            w_cap2    <= w_cap;                                 // the (registered) request: 2 cycles in all
            if (convst[0] && !convst0_d) begin                  // the boards latch cur now
                if (have_cur) begin
                    idx      <= idx + 24'd1;
                    have_cur <= 1'b0;
                end else if (!(last && idx >= avail)) begin
                    underrun <= 1'b1;                           // the sample was not there in time
                end
            end else if (!have_cur && !fetching && idx < avail) begin
                fetching  <= 1'b1;                              // fetch sample idx (12 words)
                fetch_idx <= idx;
                w_cnt     <= 4'd0;
            end
            if (fetching) begin
                smp_re    <= 1'b1;
                smp_raddr <= {fetch_idx[RING_LOG2-1:0] & SLOT_MASK, w_cnt};
                cap       <= 1'b1;
                w_cap     <= w_cnt;
                if (w_cnt == 4'd11) fetching <= 1'b0;
                w_cnt <= w_cnt + 4'd1;
            end
            if (cap2) begin                                     // the word requested two cycles ago
                cur[32*w_cap2 +: 16]      <= smp_rdata[31:16];
                cur[32*w_cap2 + 16 +: 16] <= smp_rdata[15:0];
                if (w_cap2 == 4'd11) have_cur <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------ SPI: host transfers and decision reads
    reg          m_start, auto_req, auto_act, host_req, host_act;
    reg  [7:0]   m_nbytes;
    reg  [1:0]   m_board;
    reg  [127:0] m_tx;
    reg  [2:0]   pin_conf;
    reg          pin_rest;
    reg  [15:0]  dec_idx;
    wire [127:0] m_rx;
    wire         m_busy, m_done;
    wire         m_rx_we;
    wire [7:0]   m_rx_idx, m_rx_byte;
    assign spi_busy = m_busy | host_req | host_act;
    assign drdy = m_drdy & active;

    mcu_spi_master u_spi (
        .clk(clk), .rst_n(run), .start(m_start), .nbytes(m_nbytes), .board(m_board), .tx(m_tx), .rx(m_rx),
        .rx_we(m_rx_we), .rx_idx(m_rx_idx), .rx_byte(m_rx_byte),
        .busy(m_busy), .done(m_done), .sclk(m_sclk), .mosi(m_mosi), .cs_n(m_cs_n), .miso(miso));

    always @(posedge clk) begin
        m_start <= 1'b0;
        dec_we  <= 1'b0;
        hrx_we  <= m_rx_we & host_act;                          // the host's bytes, in order
        hrx_idx <= m_rx_idx;
        hrx_byte <= m_rx_byte;
        if (h_start && !spi_busy) host_req <= 1'b1;
        if (run && auto_dec && dec_valid[0]) begin              // the head decided: read 0x7E8
            if (auto_req || auto_act) dec_overlap <= 1'b1;
            auto_req <= 1'b1;
            pin_conf <= conf_group[2:0];
            pin_rest <= dec_rest[0];
            dec_idx  <= idx[15:0];
        end
        if (!m_busy && !m_start && !auto_act && !host_act) begin
            if (auto_req) begin
                m_tx     <= {8'h03, 8'h07, 8'hE8, 8'h00, 32'd0, 64'd0};
                m_nbytes <= 8'd8;
                m_board  <= 2'd0;
                m_start  <= 1'b1;
                auto_req <= 1'b0;
                auto_act <= 1'b1;
            end else if (host_req) begin
                m_tx     <= h_tx;
                m_nbytes <= h_nbytes;
                m_board  <= h_board;
                m_start  <= 1'b1;
                host_req <= 1'b0;
                host_act <= 1'b1;
            end
        end
        if (m_done && auto_act) begin
            auto_act <= 1'b0;
            dec_we   <= 1'b1;
            dec_word <= {1'b1, pin_conf, pin_rest, m_rx[74:64], dec_idx};   // m_rx[95:64] = the 32-bit value
            ndec     <= ndec + 20'd1;
            led_dec  <= ~led_dec;
        end
        if (m_done && host_act) begin
            host_act <= 1'b0;
            h_rx     <= m_rx;
        end
        if (!run) begin                                         // the master is in reset too: drop everything
            auto_req <= 1'b0; auto_act <= 1'b0; host_req <= 1'b0; host_act <= 1'b0;
            ndec <= 20'd0; dec_overlap <= 1'b0;
        end
    end

    initial begin
        m_start = 1'b0; auto_req = 1'b0; auto_act = 1'b0; host_req = 1'b0; host_act = 1'b0; dec_we = 1'b0;
        ndec = 20'd0; dec_overlap = 1'b0; led_dec = 1'b0; h_rx = 128'd0; dec_word = 32'd0; m_tx = 128'd0;
        m_nbytes = 8'd0; m_board = 2'd0; hrx_we = 1'b0; hrx_idx = 8'd0; hrx_byte = 8'd0; pin_conf = 3'd0; pin_rest = 1'b0; dec_idx = 16'd0;
    end
endmodule
