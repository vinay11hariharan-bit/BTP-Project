// emg_top — M9: chip top level. Wiring only.
//
// Step 3 (1 Nov 2026): the chip extracts features; the gesture decision runs on the
// microcontroller. The on-chip LDA (Stage 3, emg_lda_mac) and the 45-pin settings bus are gone;
// the microcontroller reads frames and writes / reads settings over SPI (emg_spi_slave).
//
// Keep the ports, parameters AND these instance names; the testbenches look inside them:
//
//   u_rst_sys   rst_sync         reset
//   u_cfg       emg_cfg_regs     settings
//   u_adc       emg_spi_adc      ADS1299 link, pass CMAX, SAMPLE_DIV
//   u_filt      emg_filter       input filter (step 5): u_adc.rx16_flat -> x8_flat, when 0x7FC = 1
//   u_accum     emg_feat_accum   Stage 1: u_filt.x8_flat after u_filt.done (filter on), or
//                                u_adc.rx_flat after frame_start (filter off, the old direct path)
//   u_norm      emg_shift_norm   Stage 2
//   u_xq        emg_tp_ram       x_q RAM, 5*CMAX x 8 (40 x 8): written by u_norm, read by u_mcu for frames
//   u_ctrl      emg_core_ctrl    sequencing, skip rule, frame header, status
//   u_mcu       emg_spi_slave    microcontroller link (clk_sys)
//
// Step 5 (1 Nov 2026): the input filter (u_filt) between the ADC receiver and Stage 1, switched on
// by setting 0x7FC. A filter overrun (a frame while the filter is busy) counts as an overrun too.
//
// Step 4 (1 Nov 2026): rest flag (u_norm.rest_sum < T_REST, in u_ctrl) and the dead check on the
// 24-bit codes (u_adc.chg_flat -> u_accum.chg_win -> u_norm.dead_mask). chg_flat is stable with
// rx_flat, so it needs no synchroniser either.
//
// u_adc.lo_flat is ORed into u_ctrl.frame_lo and u_adc.hdr_err goes to u_ctrl.frame_hdr_err:
// like rx_flat, both are stable for ~1 ms after frame_start, so u_ctrl samples them at
// frame_start without a synchroniser.
//
// v3, Phase 3a (6 Dec 2026, DESIGN.md D2, D7, D8): ONE clock (clk_sys, 1 MHz) for the whole chip and
// ONE ADS1299 per board (CMAX = 8, no daisy chain; more electrodes = more boards in the board chain).
// clk_spi, its reset synchroniser and the two clock-domain crossings (u_cdc, u_cdc_miss) are gone:
// u_adc now hands over frame_start and frame_miss as 1-cycle pulses. Setting 0x7F2 (channels per
// ADS1299 device) is gone with the daisy chain. The frame to the microcontroller keeps its format
// (3 dead-mask bytes, the upper two always 0).
//
// v3, Phase 3c (7 Dec 2026, DESIGN.md D1, D5, D6, D9, D10, D12, points 1-5 of the 3c walkthrough): the
// classifier is on the chip. After Stage 2, every board computes its K row sums (u_mac, from its own
// copy of x_q, u_xq_mac), the board chain adds them over all boards with the strength sums (u_link,
// chain pins), and the head decides (u_head: row scales, argmax, strength gate, group, confirm-M) on
// the pins dec_valid / dec_rest / conf_group and in setting 0x7E8.
//   arming   a board runs only while it is armed (its core_en = 1) AND the chain's run is 1. The
//            microcontroller arms every other board first and the head last: the head's core_en
//            becomes run, which reaches every board on the same edge, so all sample timers start
//            together. A board with a bad setting cannot be armed (cfg_err refuses core_en).
//   stall    chain_stall (status bit 7): this board finished a read-out while still waiting for the
//            chain's previous transfer (some board is not armed or broken); cleared when stopped.
//   D9       Stage 2 always writes; u_xq (frames to the microcontroller) and u_xq_mac (the
//            classifier) are written together, so frame reads never disturb a decision.
//   D10      mcu_miso_oe = this chip's CS is low: the boards share one MISO line.
// New instances: u_xq_mac emg_tp_ram, u_mac emg_lda_mac, u_link emg_chain_link, u_head emg_head_decide.
//
// v3, Phase 5d (10 Dec 2026, DESIGN.md D18): u_xr emg_tp_ram (5*CMAX x 24) keeps the window sums raw_f
// of the last read-out, written with u_xq; the microcontroller reads them (and the strength sum) with
// SPI command 0x04 to calibrate exactly. Nothing else changes: decisions do not depend on u_xr.
//
// v3, Phase 6 (19 Dec 2026, DESIGN.md D22): u_head also gives the hand command after confirm-M (start and
// switch counts, speed from the strength sum with a ramp; settings 0x7E4) on the pins cmd_group / cmd_pwm
// and in 0x7E8 bits 21:11. Nothing before confirm-M changes.
`default_nettype none

module emg_top #(
    parameter CMAX       = 8,                  // electrodes of this board's ADS1299
    parameter SAMPLE_DIV = 1000                // clock cycles per sample: 1 MHz / 1000 = 1 kHz
) (
    // clock and reset
    input  wire        clk_sys,        // the chip's only clock, 1 MHz
    input  wire        arst_n,

    // this board's ADS1299 (SPI, chip = master)
    output wire        adc_convst,     // -> START
    input  wire        adc_drdy_n,
    output wire        adc_cs_n,
    output wire        adc_sclk,       // 500 kHz during a read or a command
    input  wire        adc_miso,       // <- DOUT
    output wire        adc_mosi,       // -> DIN (setup commands)

    // microcontroller (SPI, chip = slave)
    input  wire        mcu_cs_n,
    input  wire        mcu_sclk,
    input  wire        mcu_mosi,
    output wire        mcu_miso,
    output wire        mcu_miso_oe,    // v3: 1 = drive the MISO pad (this chip's CS is low)
    output wire        mcu_drdy,       // 1 = a new frame is ready (cleared when CS falls)

    // board chain (v3): neighbour-present pins, ids, the common run, ready (wired-AND on the boards),
    // and the bit-serial link towards the head. A single board: prs_* = 0, all_rdy_i = rdy_o.
    input  wire        prs_up_i,       // 1 = a board is connected upstream (we are not the head)
    input  wire        prs_dn_i,       // 1 = a board is connected downstream (we are not the tail)
    input  wire [1:0]  id_i,
    output wire [1:0]  id_o,
    input  wire        run_i,
    output wire        run_o,
    output wire        rdy_o,
    input  wire        all_rdy_i,
    input  wire        up_dat_i,
    input  wire        up_vld_i,
    output wire        up_dat_o,
    output wire        up_vld_o,

    // decision (v3, the head board's pins)
    output wire        dec_valid,      // 1-cycle pulse per decision (after the warm-up)
    output wire        dec_rest,       // the strength gate fired (Rest)
    output wire [2:0]  conf_group,     // confirmed gesture group 0..6 (6 = Rest), 7 = none yet
    // the hand command (v3 Phase 6, DESIGN.md D22; the head board's pins)
    output wire [2:0]  cmd_group,      // the group moving the hand 0..5, 6 = hold
    output wire        cmd_pwm         // its speed as a duty cycle (3.9 kHz at 1 MHz)
);

    // -------------------------------------------------------------------------
    // Reset synchronisers
    // -------------------------------------------------------------------------
    wire rst_sys_n;

    rst_sync u_rst_sys (.clk(clk_sys), .arst_n(arst_n), .rst_n(rst_sys_n));

    // -------------------------------------------------------------------------
    // Microcontroller link and settings (clk_sys)
    // -------------------------------------------------------------------------
    wire               cfg_we;
    wire        [11:0] cfg_addr;
    wire        [31:0] cfg_wdata;
    wire               rd_req;
    wire        [11:0] rd_addr;
    wire        [31:0] rd_data;
    wire        [4:0]  cfg_n_ch;
    wire               core_en;
    wire               run;                      // the chain's common run (from u_link)
    wire               en_run = core_en & run;   // this board runs: armed and the chain runs
    reg                chain_stall;              // status bit 7 (set below, by the board chain)
    wire               cfg_err;
    wire        [4:0]  cfg_shift;
    wire        [6:0]  cfg_bank_len;
    wire        [2:0]  cfg_n_banks;
    wire        [5:0]  cfg_warmup;
    wire        [31:0] cfg_t_rest;
    wire               cfg_dead_low8;
    wire               cfg_filt_on;
    wire   [17*16-1:0] coef_flat;
    wire        [20:0] f_rest_sum;
    wire        [7:0]  cmd_byte;
    wire               cmd_last;
    wire               cmd_tog;
    wire               norm_re;
    wire        [6:0]  norm_addr;
    wire        [23:0] norm_mu;
    wire signed [5:0]  norm_k;
    wire        [7:0]  status;
    wire        [3:0]  cfg_k;
    wire        [51:0] cfg_sh;
    wire        [38:0] cfg_group;
    wire        [3:0]  cfg_rest_row;
    wire        [2:0]  cfg_rest_group;
    wire               cfg_gate_en;
    wire        [3:0]  cfg_confirm_m;
    wire        [3:0]  cfg_cmd_start;
    wire        [3:0]  cfg_cmd_switch;
    wire        [4:0]  cfg_spd_sh;
    wire        [7:0]  cfg_spd_step;
    wire               w_re, b_re;
    wire        [9:0]  w_addr;
    wire        [3:0]  b_addr;
    wire        [7:0]  w_data;
    wire        [31:0] b_data;
    wire        [21:0] dec_info;
    wire        [3:0]  chain_pos;

    emg_cfg_regs #(
        .CMAX      (CMAX)
    ) u_cfg (
        .clk          (clk_sys),
        .rst_n        (rst_sys_n),
        .cfg_we       (cfg_we),
        .cfg_addr     (cfg_addr),
        .cfg_wdata    (cfg_wdata),
        .cfg_n_ch     (cfg_n_ch),
        .core_en      (core_en),
        .cfg_err      (cfg_err),
        .cfg_shift    (cfg_shift),
        .cfg_bank_len (cfg_bank_len),
        .cfg_n_banks  (cfg_n_banks),
        .cfg_warmup   (cfg_warmup),
        .cfg_t_rest   (cfg_t_rest),
        .cfg_dead_low8(cfg_dead_low8),
        .cfg_filt_on  (cfg_filt_on),
        .coef_flat    (coef_flat),
        .cmd_byte     (cmd_byte),
        .cmd_last     (cmd_last),
        .cmd_tog      (cmd_tog),
        .norm_re      (norm_re),
        .norm_addr    (norm_addr),
        .norm_mu      (norm_mu),
        .norm_k       (norm_k),
        .rd_req       (rd_req),
        .rd_addr      (rd_addr),
        .rd_data      (rd_data),
        .status       (status),
        .rest_sum     (f_rest_sum),
        // v3 Phase 3b / 3c: the classifier's settings, read by u_mac, u_link and u_head
        .cfg_lock      (core_en),
        .cfg_k         (cfg_k),
        .cfg_sh        (cfg_sh),
        .cfg_group     (cfg_group),
        .cfg_rest_row  (cfg_rest_row),
        .cfg_rest_group(cfg_rest_group),
        .cfg_gate_en   (cfg_gate_en),
        .cfg_confirm_m (cfg_confirm_m),
        .cfg_cmd_start (cfg_cmd_start),
        .cfg_cmd_switch(cfg_cmd_switch),
        .cfg_spd_sh    (cfg_spd_sh),
        .cfg_spd_step  (cfg_spd_step),
        .w_re          (w_re),
        .w_addr        (w_addr),
        .w_data        (w_data),
        .b_re          (b_re),
        .b_addr        (b_addr),
        .b_data        (b_data),
        .dec_info      (dec_info),
        .chain_pos     (chain_pos)
    );

    wire              cs_low;
    wire              frame_pub;
    wire              xq_we_raw;
    wire              xq_we_en;
    wire              xq_we = xq_we_raw & xq_we_en;    // v3: xq_we_en is always 1 (no skip rule)
    wire        [6:0] xq_addr;
    wire signed [7:0] xq_data;
    wire       [22:0] xr_data;
    wire              xq_re;
    wire        [6:0] xq_raddr;
    wire        [7:0] xq_q;
    wire              xr_re;
    wire        [6:0] xr_raddr;
    wire       [23:0] xr_q;
    wire        [7:0] f_count;
    wire        [7:0] f_flags;
    wire       [23:0] f_dead;

    emg_spi_slave u_mcu (
        .clk        (clk_sys),
        .rst_n      (rst_sys_n),
        .mcu_cs_n   (mcu_cs_n),
        .mcu_sclk   (mcu_sclk),
        .mcu_mosi   (mcu_mosi),
        .mcu_miso   (mcu_miso),
        .mcu_miso_oe(mcu_miso_oe),
        .mcu_drdy   (mcu_drdy),
        .cs_low     (cs_low),
        .cfg_n_ch   (cfg_n_ch),
        .frame_pub  (frame_pub),
        .xq_written (xq_we),
        .f_count    (f_count),
        .f_flags    (f_flags),
        .f_dead     (f_dead),
        .xq_re      (xq_re),
        .xq_raddr   (xq_raddr),
        .xq_q       (xq_q),
        .xr_re      (xr_re),
        .xr_raddr   (xr_raddr),
        .xr_q       (xr_q),
        .f_rest     (f_rest_sum),
        .cfg_we     (cfg_we),
        .cfg_addr   (cfg_addr),
        .cfg_wdata  (cfg_wdata),
        .rd_req     (rd_req),
        .rd_addr    (rd_addr),
        .rd_data    (rd_data)
    );

    // -------------------------------------------------------------------------
    // ADS1299 link (same clock: no crossing)
    // -------------------------------------------------------------------------
    wire [8*CMAX-1:0] rx_flat;
    wire [16*CMAX-1:0] rx16_flat;
    wire [CMAX-1:0]   lo_flat;
    wire [CMAX-1:0]   chg_flat;
    wire              hdr_err;
    wire              frame_start;
    wire              frame_miss;

    emg_spi_adc #(
        .CMAX       (CMAX),
        .SAMPLE_DIV (SAMPLE_DIV)
    ) u_adc (
        .clk        (clk_sys),
        .rst_n      (rst_sys_n),
        .cfg_n_ch   (cfg_n_ch),
        .cfg_shift  (cfg_shift),
        .cfg_dead_low8 (cfg_dead_low8),
        .core_en    (en_run),
        .cmd_byte   (cmd_byte),
        .cmd_last   (cmd_last),
        .cmd_tog    (cmd_tog),
        .adc_convst (adc_convst),
        .adc_drdy_n (adc_drdy_n),
        .adc_cs_n   (adc_cs_n),
        .adc_sclk   (adc_sclk),
        .adc_miso   (adc_miso),
        .adc_mosi   (adc_mosi),
        .rx_flat    (rx_flat),
        .rx16_flat  (rx16_flat),
        .lo_flat    (lo_flat),
        .chg_flat   (chg_flat),
        .hdr_err    (hdr_err),
        .frame_done (frame_start),
        .frame_miss (frame_miss)
    );

    // -------------------------------------------------------------------------
    // Input filter (step 5)
    // -------------------------------------------------------------------------
    wire              filt_busy;
    wire              filt_done;
    wire              filt_overrun;
    wire [8*CMAX-1:0] x8_flat;

    emg_filter #(
        .CMAX (CMAX)
    ) u_filt (
        .clk       (clk_sys),
        .rst_n     (rst_sys_n),
        .enable    (en_run & cfg_filt_on),
        .cfg_n_ch  (cfg_n_ch),
        .cfg_shift (cfg_shift),
        .coef_flat (coef_flat),
        .start     (frame_start & cfg_filt_on),
        .rx16_flat (rx16_flat),
        .busy      (filt_busy),
        .done      (filt_done),
        .overrun   (filt_overrun),
        .x8_flat   (x8_flat)
    );

    wire              s1_start = cfg_filt_on ? filt_done : frame_start;
    wire [8*CMAX-1:0] s1_x8    = cfg_filt_on ? x8_flat   : rx_flat;

    // -------------------------------------------------------------------------
    // Stage 1: feature accumulator
    // -------------------------------------------------------------------------
    wire        busy1;
    wire        sample_done;
    wire        stride_done;
    wire        overrun;
    wire        acc_overrun;
    assign      overrun = acc_overrun | filt_overrun;
    wire        swap;
    wire [1:0]  bank_ptr;
    wire [3:0]  bank_used;
    wire        s2_re;
    wire [4:0]  s2_addr;
    wire [63:0] s2_q0, s2_q1, s2_q2, s2_q3;
    wire [CMAX-1:0] chg_win;
    // banks that form the window: completed since reset and below N
    wire [3:0]  bank_use = bank_used & ((4'd1 << cfg_n_banks) - 4'd1);

    emg_feat_accum #(
        .CMAX (CMAX)
    ) u_accum (
        .clk         (clk_sys),
        .rst_n       (rst_sys_n),
        .cfg_n_ch    (cfg_n_ch),
        .cfg_bank_len(cfg_bank_len),
        .cfg_n_banks (cfg_n_banks),
        .frame_start (s1_start),
        .rx_flat     (s1_x8),
        .chg_flat    (chg_flat),
        .busy        (busy1),
        .sample_done (sample_done),
        .stride_done (stride_done),
        .overrun     (acc_overrun),
        .swap        (swap),
        .bank_ptr    (bank_ptr),
        .bank_used   (bank_used),
        .s2_re       (s2_re),
        .s2_addr     (s2_addr),
        .s2_q0       (s2_q0),
        .s2_q1       (s2_q1),
        .s2_q2       (s2_q2),
        .s2_q3       (s2_q3),
        .bank_use    (bank_use),
        .chg_win     (chg_win)
    );

    // -------------------------------------------------------------------------
    // Stage 2: shift normaliser -> x_q RAM
    // -------------------------------------------------------------------------
    wire            norm_start;
    wire            norm_busy;
    wire            norm_done;
    wire [CMAX-1:0] dead_mask;
    wire     [20:0] rest_sum;

    emg_shift_norm #(
        .CMAX (CMAX)
    ) u_norm (
        .clk       (clk_sys),
        .rst_n     (rst_sys_n),
        .cfg_n_ch  (cfg_n_ch),
        .start     (norm_start),
        .busy      (norm_busy),
        .done      (norm_done),
        .s2_re     (s2_re),
        .s2_addr   (s2_addr),
        .s2_q0     (s2_q0),
        .s2_q1     (s2_q1),
        .s2_q2     (s2_q2),
        .s2_q3     (s2_q3),
        .bank_use  (bank_use),
        .norm_re   (norm_re),
        .norm_addr (norm_addr),
        .norm_mu   (norm_mu),
        .norm_k    (norm_k),
        .xq_we     (xq_we_raw),
        .xq_addr   (xq_addr),
        .xq_data   (xq_data),
        .xr_data   (xr_data),
        .chg_win   (chg_win),
        .dead_mask (dead_mask),
        .rest_sum  (rest_sum)
    );

    emg_tp_ram #(
        .W     (8),
        .DEPTH (5*CMAX),
        .AW    (7)
    ) u_xq (
        .clk   (clk_sys),
        .we    (xq_we),
        .waddr (xq_addr),
        .wdata (xq_data),
        .re    (xq_re),
        .raddr (xq_raddr),
        .rdata (xq_q)
    );

    // v3 Phase 5d: the window sums of the last read-out, for the raw frame (SPI 0x04)
    emg_tp_ram #(
        .W     (24),
        .DEPTH (5*CMAX),
        .AW    (7)
    ) u_xr (
        .clk   (clk_sys),
        .we    (xq_we),
        .waddr (xq_addr),
        .wdata ({1'b0, xr_data}),
        .re    (xr_re),
        .raddr (xr_raddr),
        .rdata (xr_q)
    );

    // -------------------------------------------------------------------------
    // Core sequencer, skip rule, frame header
    // -------------------------------------------------------------------------
    emg_core_ctrl #(
        .CMAX (CMAX)
    ) u_ctrl (
        .clk           (clk_sys),
        .rst_n         (rst_sys_n),
        .cfg_warmup    (cfg_warmup),
        .cfg_err       (cfg_err),
        .cfg_t_rest    (cfg_t_rest),
        .rest_sum      (rest_sum),
        .overrun       (overrun),
        .cs_low        (cs_low),
        .chain_stall   (chain_stall),
        .stride_done   (stride_done),
        .norm_start    (norm_start),
        .norm_done     (norm_done),
        .swap          (swap),
        .xq_we_en      (xq_we_en),
        .dead_mask     (dead_mask),
        .frame_start   (frame_start),
        .frame_lo      (|lo_flat),
        .frame_hdr_err (hdr_err),
        .frame_miss    (frame_miss),
        .frame_pub     (frame_pub),
        .f_count       (f_count),
        .f_flags       (f_flags),
        .f_dead        (f_dead),
        .f_rest_sum    (f_rest_sum),
        .status        (status)
    );

    // -------------------------------------------------------------------------
    // Stage 3 (v3, Phase 3c): this board's K row sums, from its own copy of x_q
    // -------------------------------------------------------------------------
    wire              xqm_re;
    wire        [6:0] xqm_addr;
    wire        [7:0] xqm_q;

    emg_tp_ram #(
        .W     (8),
        .DEPTH (5*CMAX),
        .AW    (7)
    ) u_xq_mac (
        .clk   (clk_sys),
        .we    (xq_we),
        .waddr (xq_addr),
        .wdata (xq_data),
        .re    (xqm_re),
        .raddr (xqm_addr),
        .rdata (xqm_q)
    );

    wire              score_valid;
    wire        [3:0] score_row;
    wire       [31:0] score;
    wire              mac_done;
    wire              mac_busy;

    emg_lda_mac #(
        .KMAX (13)
    ) u_mac (
        .clk         (clk_sys),
        .rst_n       (rst_sys_n),
        .cfg_n_ch    (cfg_n_ch),
        .cfg_k       (cfg_k),
        .start       (norm_done & en_run),
        .busy        (mac_busy),
        .xq_re       (xqm_re),
        .xq_addr     (xqm_addr),
        .xq_data     (xqm_q),
        .w_re        (w_re),
        .w_addr      (w_addr),
        .w_data      (w_data),
        .b_re        (b_re),
        .b_addr      (b_addr),
        .b_data      (b_data),
        .score_valid (score_valid),
        .score_row   (score_row),
        .score       (score),
        .done        (mac_done)
    );

    // -------------------------------------------------------------------------
    // Board chain (v3): adds the row sums and strength sums of all boards
    // -------------------------------------------------------------------------
    wire              is_head, is_tail;
    wire        [1:0] my_id;
    wire              tot_valid, tot_last;
    wire        [3:0] tot_idx;
    wire       [31:0] tot_val;

    emg_chain_link #(
        .KMAX (13),
        .WB   (32)
    ) u_link (
        .clk         (clk_sys),
        .rst_n       (rst_sys_n),
        .prs_up_i    (prs_up_i),
        .prs_dn_i    (prs_dn_i),
        .is_head     (is_head),
        .is_tail     (is_tail),
        .id_i        (id_i),
        .id_o        (id_o),
        .my_id       (my_id),
        .core_en     (core_en),
        .run_i       (run_i),
        .run_o       (run_o),
        .run         (run),
        .cfg_k       (cfg_k),
        .score_valid (score_valid),
        .score_row   (score_row),
        .score       (score),
        .mac_done    (mac_done),
        .strength    ({11'd0, rest_sum}),           // Stage 2's sum, stable from norm_done
        .rdy_o       (rdy_o),
        .all_rdy_i   (all_rdy_i),
        .up_dat_i    (up_dat_i),
        .up_vld_i    (up_vld_i),
        .up_dat_o    (up_dat_o),
        .up_vld_o    (up_vld_o),
        .tot_valid   (tot_valid),
        .tot_idx     (tot_idx),
        .tot_val     (tot_val),
        .tot_last    (tot_last)
    );

    assign chain_pos = {is_head, is_tail, my_id};

    // chain stall: our Stage 3 finished again while our ready from the last read-out is still up
    // (the chain never took it); kept until the board is stopped
    always @(posedge clk_sys or negedge rst_sys_n)
        if (!rst_sys_n)                chain_stall <= 1'b0;
        else if (!en_run)              chain_stall <= 1'b0;
        else if (mac_done && rdy_o)    chain_stall <= 1'b1;

    // -------------------------------------------------------------------------
    // Decision (v3): used on the head; the same block sits idle on the other boards
    // -------------------------------------------------------------------------
    wire       [3:0] dec_row;
    wire       [2:0] dec_group;
    wire       [7:0] cmd_speed;

    emg_head_decide #(
        .KMAX (13),
        .WB   (32)
    ) u_head (
        .clk            (clk_sys),
        .rst_n          (rst_sys_n),
        .cfg_sh         (cfg_sh),
        .cfg_group      (cfg_group),
        .cfg_rest_row   (cfg_rest_row),
        .cfg_rest_group (cfg_rest_group),
        .cfg_gate_en    (cfg_gate_en),
        .cfg_t_rest     (cfg_t_rest),
        .cfg_confirm_m  (cfg_confirm_m),
        .cfg_cmd_start  (cfg_cmd_start),
        .cfg_cmd_switch (cfg_cmd_switch),
        .cfg_spd_sh     (cfg_spd_sh),
        .cfg_spd_step   (cfg_spd_step),
        .tot_valid      (tot_valid),
        .tot_idx        (tot_idx),
        .tot_val        (tot_val),
        .tot_last       (tot_last),
        .in_valid       (f_flags[5]),               // this read-out is past the warm-up (frame flag)
        .dec_valid      (dec_valid),
        .dec_row        (dec_row),
        .dec_group      (dec_group),
        .dec_rest       (dec_rest),
        .conf_group     (conf_group),
        .cmd_group      (cmd_group),
        .cmd_speed      (cmd_speed),
        .cmd_pwm        (cmd_pwm)
    );

    assign dec_info = {cmd_speed, cmd_group, conf_group, dec_rest, dec_group, dec_row};

endmodule

`default_nettype wire
