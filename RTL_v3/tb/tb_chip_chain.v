`timescale 1ns/1ps
// =============================================================================
// tb  -  v3 board chain: NB complete chips (emg_top), each with its own ADS1299 (tb/ads1299_model.v),
//        wired as the boards are (testbench top level for tb/test_chip_chain.py, Phase 3c)
//
//        board 0 (head)        board 1               board NB-1 (tail)
//        [emg_top]  <── dat ── [emg_top]  <── dat ── [emg_top]
//           │ id 0 ──────────────▶ id 1 ──────────────▶ ...
//           │ run ───────────────▶ run ──────────────▶ ...
//        rdy of every board ──▶ wired-AND ──▶ all_rdy of every board
//        ADS1299 #0             ADS1299 #1             ADS1299 #NB-1     (no ADC chaining)
//
//  * One clock for all boards (clk_sys, 1 MHz) and one reset, as on the boards.
//  * prs_up_i = 1 on every board but the head, prs_dn_i = 1 on every board but the tail: the chips
//    find their place themselves.
//  * The microcontroller: shared SCLK / MOSI / MISO and one CS line per board (mcu_cs_n[j]). MISO
//    is driven by the board whose mcu_miso_oe is 1; miso_clash counts times two boards drove it.
//  * Python writes each board's 8 electrode codes to codes[24*(8j + c) +: 24] before each START.
//  * The ADS1299 models read their timing as tb.t_clk etc. (as in tb/tb_chain.v).
// =============================================================================
`default_nettype none

module tb #(
    parameter integer NB         = 2,       // boards in the chain, 1..3
    parameter integer CMAX       = 8,
    parameter integer SAMPLE_DIV = 1000,
    parameter real    t_clk      = 488.28,
    parameter real    t_conv     = 504400.0,
    parameter real    t_h        = 10.0,
    parameter real    t_d        = 17.0,
    parameter real    t_csdod    = 20.0,
    parameter real    t_csdoz    = 10.0
) ();
    // ---------------------------------------------------------------- driven by Python
    reg                  clk_sys  = 1'b0;
    reg                  arst_n   = 1'b0;
    reg  [NB-1:0]        mcu_cs_n = {NB{1'b1}};
    reg                  mcu_sclk = 1'b0;
    reg                  mcu_mosi = 1'b0;
    reg  [24*8*NB-1:0]   codes    = {24*8*NB{1'b0}};

    // ---------------------------------------------------------------- per-board pins, seen from Python
    wire [NB-1:0]        adc_convst, mcu_drdy, mcu_oe, dec_valid, dec_rest, rdy;
    wire [3*NB-1:0]      conf_group;
    wire [3*NB-1:0]      cmd_group;                     // v3 Phase 6 (D22): the hand command
    wire [NB-1:0]        cmd_pwm;
    wire [NB-1:0]        miso_b;
    wire [32*NB-1:0]     pod_viol;
    wire [NB-1:0]        pod_rdatac;
    wire [NB-1:0]        xq_we;                         // each chip's Stage 2 feature writes (Phase 4 checks)
    wire [7*NB-1:0]      xq_addr;
    wire [8*NB-1:0]      xq_data;

    // shared MISO: the board whose CS is low drives it
    wire                 mcu_miso = |(miso_b & mcu_oe);
    integer              miso_clash = 0;
    always @(mcu_oe) if ((mcu_oe & (mcu_oe - 1'b1)) != 0) miso_clash = miso_clash + 1;

    // ---------------------------------------------------------------- the chain
    wire                 all_rdy = &rdy;                // wired-AND (open drain + pull-up on the boards)
    wire [1:0]           id   [0:NB];
    wire [NB:0]          run, dat, vld;
    assign id[0]   = 2'd0;
    assign run[0]  = 1'b0;                              // the head's run_i is not used
    assign dat[NB] = 1'b0;
    assign vld[NB] = 1'b0;

    genvar j;
    generate for (j = 0; j < NB; j = j + 1) begin : brd
        wire convst, drdy_n, cs_n, sclk, miso, mosi;
        emg_top #(
            .CMAX       (CMAX),
            .SAMPLE_DIV (SAMPLE_DIV)
        ) u_top (
            .clk_sys     (clk_sys),
            .arst_n      (arst_n),
            .adc_convst  (convst),
            .adc_drdy_n  (drdy_n),
            .adc_cs_n    (cs_n),
            .adc_sclk    (sclk),
            .adc_miso    (miso),
            .adc_mosi    (mosi),
            .mcu_cs_n    (mcu_cs_n[j]),
            .mcu_sclk    (mcu_sclk),
            .mcu_mosi    (mcu_mosi),
            .mcu_miso    (miso_b[j]),
            .mcu_miso_oe (mcu_oe[j]),
            .mcu_drdy    (mcu_drdy[j]),
            .prs_up_i    (j > 0 ? 1'b1 : 1'b0),
            .prs_dn_i    (j < NB - 1 ? 1'b1 : 1'b0),
            .id_i        (id[j]),
            .id_o        (id[j+1]),
            .run_i       (run[j]),
            .run_o       (run[j+1]),
            .rdy_o       (rdy[j]),
            .all_rdy_i   (all_rdy),
            .up_dat_i    (dat[j+1]),
            .up_vld_i    (vld[j+1]),
            .up_dat_o    (dat[j]),
            .up_vld_o    (vld[j]),
            .dec_valid   (dec_valid[j]),
            .dec_rest    (dec_rest[j]),
            .conf_group  (conf_group[3*j +: 3]),
            .cmd_group   (cmd_group[3*j +: 3]),
            .cmd_pwm     (cmd_pwm[j])
        );
        ads1299_model #(.NCH(8)) u_ads (
            .start    (convst),
            .cs_n     (cs_n),
            .sclk     (sclk),
            .din      (mosi),
            .daisy_in (1'b0),
            .dout     (miso),
            .drdy_n   (drdy_n),
            .codes_in (codes[24*8*j +: 24*8]),
            .loffp_in (8'd0),
            .loffn_in (8'd0)
        );
        assign adc_convst[j]        = convst;
        assign pod_viol[32*j +: 32] = u_ads.viol;
        assign pod_rdatac[j]        = u_ads.rdatac;
        assign xq_we[j]             = u_top.xq_we;
        assign xq_addr[7*j +: 7]    = u_top.xq_addr;
        assign xq_data[8*j +: 8]    = u_top.xq_data;
    end endgenerate

    // the head's START and its decision before confirm-M, as scalars for Python
    wire       convst0        = adc_convst[0];
    wire [3:0] head_dec_row   = brd[0].u_top.u_head.dec_row;
    wire [2:0] head_dec_group = brd[0].u_top.u_head.dec_group;
    wire [7:0] head_cmd_speed = brd[0].u_top.u_head.cmd_speed;
endmodule

`default_nettype wire
