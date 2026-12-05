`timescale 1ns/1ps
// emg_bench - one to three emg_top boards in a chain (head, middle, tail) and everything around them.
// Test fixture only: the chips (RTL/emg_top.v) are instantiated unmodified.
//
// Runs on the chip clock. While rst_req is low:
//   1. waits 16 cycles (emg_top synchronises its reset), then sends the ncfg config writes,
//      one every 2 cycles, reading them from the cfg memory (cfg_idx -> cfg_word)
//   2. plays nsamp samples: at every CONVST of the head, sample smp_idx of every board's own
//      sample memory (smp_word0/1/2, that board's electrodes, first electrode in the top byte)
//      goes to that board's fpga_pod. Which electrodes a board gets is decided by the host when
//      it fills the memories - like plugging electrodes into a board. After the last sample the
//      last one is held.
//   3. writes the first nwant decisions of the head to the decision memory as
//      {samples converted so far, class}; done goes high after the last of them.
// nb (1-3) is the number of boards in the chain; the others are held in reset and cut out of
// the chain (presence pins, chain data, wired-AND ready). Change nb only while rst_req is high.
module emg_bench (
    input  wire        clk,
    input  wire        rst_req,               // asynchronous, high = hold everything in reset
    input  wire [1:0]  nb,                    // boards in the chain, 1-3
    input  wire [9:0]  ncfg,
    input  wire [15:0] nsamp,
    input  wire [9:0]  nwant,

    output wire [8:0]  cfg_idx,
    input  wire [45:0] cfg_word,              // {board[1:0], addr[11:0], data[31:0]}, read without a clock
    output reg  [14:0] smp_idx,
    input  wire [63:0] smp_word0,             // registered reads of smp_idx, one per board,
    input  wire [63:0] smp_word1,             // that board's first electrode in the top byte
    input  wire [63:0] smp_word2,

    output reg         dec_we,
    output reg  [9:0]  dec_idx,
    output reg  [31:0] dec_word,              // {sample index[15:0], 13'd0, class[2:0]}

    output reg         cfg_done,
    output reg         done,
    output reg         overrun,
    output reg  [9:0]  ndec,
    output reg         beat                   // toggles at every decision
);
    // ------------------------------------------------------------------ reset
    reg [4:0] rst_cnt;
    always @(posedge clk or posedge rst_req)
        if (rst_req)          rst_cnt <= 5'd0;
        else if (!rst_cnt[4]) rst_cnt <= rst_cnt + 1'b1;
    wire rst_n = rst_cnt[4];

    // ------------------------------------------------------------------ configuration
    reg [8:0]  ci;
    reg [4:0]  wait_cnt;
    reg        phase, cfg_we;
    reg [11:0] cfg_addr;
    reg [31:0] cfg_wdata;
    reg [1:0]  cfg_board;
    assign cfg_idx = ci;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ci <= 9'd0; wait_cnt <= 5'd0; phase <= 1'b0; cfg_we <= 1'b0; cfg_done <= 1'b0;
            cfg_addr <= 12'd0; cfg_wdata <= 32'd0; cfg_board <= 2'd0;
        end else if (!wait_cnt[4]) begin
            wait_cnt <= wait_cnt + 1'b1;
        end else if (!cfg_done) begin
            phase <= ~phase;
            if (!phase) begin
                {cfg_board, cfg_addr, cfg_wdata} <= cfg_word;
                cfg_we <= (ncfg != 10'd0);
            end else begin
                cfg_we <= 1'b0;
                if ({1'b0, ci} + 1'b1 >= ncfg) cfg_done <= 1'b1;
                else                   ci <= ci + 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------ the boards
    // present[j]: board j is in the chain. An absent board is held in reset, and its neighbours
    // see no board there (presence pin low, chain input 0, its ready line counts as 1).
    wire [2:0] present = (nb == 2'd3) ? 3'b111 : (nb == 2'd2) ? 3'b011 : 3'b001;
    wire [2:0] convst, cs_n, sclk, miso, drdy_n, cls_valid, primed, ovr, rdy;
    wire [2:0] cls0, cls1, cls2;
    wire [1:0] id1, id2, id3;
    wire       run1, run2, run3;
    wire [2:0] dat_o, vld_o;                  // chain output of each board, towards the head
    wire       all_rdy = &(rdy | ~present);   // the wired-AND of the boards that are there

    emg_top u_head (
        .clk_sys(clk), .arst_n(rst_n),
        .adc_convst(convst[0]), .adc_drdy_n(drdy_n[0]), .adc_cs_n(cs_n[0]), .adc_sclk(sclk[0]), .adc_miso(miso[0]),
        .cfg_we(cfg_we), .cfg_addr(cfg_addr), .cfg_wdata(cfg_wdata), .cfg_board(cfg_board),
        .prs_up_i(1'b0), .prs_dn_i(present[1]), .id_i(2'd0), .id_o(id1), .run_i(1'b0), .run_o(run1),
        .rdy_o(rdy[0]), .all_rdy_i(all_rdy),
        .up_dat_i(dat_o[1] & present[1]), .up_vld_i(vld_o[1] & present[1]), .up_dat_o(dat_o[0]), .up_vld_o(vld_o[0]),
        .class_valid(cls_valid[0]), .class_out(cls0), .primed(primed[0]), .overrun(ovr[0]));

    emg_top u_mid (
        .clk_sys(clk), .arst_n(rst_n & present[1]),
        .adc_convst(convst[1]), .adc_drdy_n(drdy_n[1]), .adc_cs_n(cs_n[1]), .adc_sclk(sclk[1]), .adc_miso(miso[1]),
        .cfg_we(cfg_we), .cfg_addr(cfg_addr), .cfg_wdata(cfg_wdata), .cfg_board(cfg_board),
        .prs_up_i(1'b1), .prs_dn_i(present[2]), .id_i(id1), .id_o(id2), .run_i(run1), .run_o(run2),
        .rdy_o(rdy[1]), .all_rdy_i(all_rdy),
        .up_dat_i(dat_o[2] & present[2]), .up_vld_i(vld_o[2] & present[2]), .up_dat_o(dat_o[1]), .up_vld_o(vld_o[1]),
        .class_valid(cls_valid[1]), .class_out(cls1), .primed(primed[1]), .overrun(ovr[1]));

    emg_top u_tail (
        .clk_sys(clk), .arst_n(rst_n & present[2]),
        .adc_convst(convst[2]), .adc_drdy_n(drdy_n[2]), .adc_cs_n(cs_n[2]), .adc_sclk(sclk[2]), .adc_miso(miso[2]),
        .cfg_we(cfg_we), .cfg_addr(cfg_addr), .cfg_wdata(cfg_wdata), .cfg_board(cfg_board),
        .prs_up_i(1'b1), .prs_dn_i(1'b0), .id_i(id2), .id_o(id3), .run_i(run2), .run_o(run3),
        .rdy_o(rdy[2]), .all_rdy_i(all_rdy),
        .up_dat_i(1'b0), .up_vld_i(1'b0), .up_dat_o(dat_o[2]), .up_vld_o(vld_o[2]),
        .class_valid(cls_valid[2]), .class_out(cls2), .primed(primed[2]), .overrun(ovr[2]));

    // ------------------------------------------------------------------ sample stream
    reg        convst_d;
    reg [15:0] nconv;                         // CONVSTs seen so far
    wire       conv_rise = convst[0] & ~convst_d;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            smp_idx <= 15'd0; convst_d <= 1'b0; nconv <= 16'd0;
        end else begin
            convst_d <= convst[0];
            if (conv_rise) begin              // the pods latch smp_word0..2 on this edge
                nconv <= nconv + 1'b1;
                if (smp_idx + 1'b1 < nsamp) smp_idx <= smp_idx + 1'b1;
            end
        end
    end

    fpga_pod u_pod0 (.clk(clk), .rst_n(rst_n), .convst(convst[0]), .cs_n(cs_n[0]), .sclk(sclk[0]),
                     .sdo(miso[0]), .drdy_n(drdy_n[0]), .sample_in(smp_word0));
    fpga_pod u_pod1 (.clk(clk), .rst_n(rst_n & present[1]), .convst(convst[1]), .cs_n(cs_n[1]), .sclk(sclk[1]),
                     .sdo(miso[1]), .drdy_n(drdy_n[1]), .sample_in(smp_word1));
    fpga_pod u_pod2 (.clk(clk), .rst_n(rst_n & present[2]), .convst(convst[2]), .cs_n(cs_n[2]), .sclk(sclk[2]),
                     .sdo(miso[2]), .drdy_n(drdy_n[2]), .sample_in(smp_word2));

    // ------------------------------------------------------------------ decisions
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dec_we <= 1'b0; dec_idx <= 10'd0; dec_word <= 32'd0;
            ndec <= 10'd0; done <= 1'b0; overrun <= 1'b0; beat <= 1'b0;
        end else begin
            dec_we <= 1'b0;
            if (|(ovr & present)) overrun <= 1'b1;
            if (cls_valid[0] && !done) begin
                dec_we   <= 1'b1;
                dec_idx  <= ndec;
                dec_word <= {nconv, 13'd0, cls0};
                ndec     <= ndec + 1'b1;
                beat     <= ~beat;
                if (ndec + 1'b1 >= nwant) done <= 1'b1;
            end
        end
    end
endmodule
