// emg_cfg_regs — M7: trained constants and configuration registers.
//
// Step 3 (1 Nov 2026): written and read over SPI by the microcontroller (emg_spi_slave turns a
// write-setting command into one cfg_we pulse, a read-setting command into one rd_req pulse).
// The LDA weight and bias memories (0x100-0x3CF, 0x400-0x405) are gone with the on-chip LDA.
// Address map, on cfg_we:
//   0x000 - 0x027   norm memory   mem[f]          <= cfg_wdata[29:0] = {k_f[5:0], mu_f[23:0]}
//                                 mu_f unsigned 24 bits, k_f signed 6 bits (-32..31); step 2, 1 Nov 2026
//                                 (was {mu_f[21:0], k_f[4:0]} with k_f 1..22)
//   0x7F0           cfg_n_ch      <= cfg_wdata[4:0]   (reset value 8)
//   0x7F1           core_en       <= cfg_wdata[0]     (reset value 0)
//   0x7F2           (gone in v3, Phase 3a: one ADS1299 per board, no daisy chain; writes ignored, reads 0)
//   0x7F3           cfg_shift     <= cfg_wdata[4:0]   24-bit code -> INT8 right shift, 0..16 (reset value 0)
//   0x7F4           ADC command   cmd_byte <= cfg_wdata[7:0], cmd_last <= cfg_wdata[8], cmd_tog flips:
//                                 emg_spi_adc sends the byte to this board's ADS1299 (core_en = 0 only,
//                                 wait >= 25 us between writes, see emg_spi_adc)
//   0x7F5           cfg_bank_len  <= cfg_wdata[6:0]   bank size B, 2..100 samples (reset value 98). v3 Phase
//                                                     3c: B = 1 is refused, a decision takes ~1030 cycles
//                                                     (Stage 2 + Stage 3 + chain) and B = 1 gives only 1000
//   0x7F6           cfg_n_banks   <= cfg_wdata[2:0]   banks per window N, 1..4     (reset value 2)
//   0x7F7           cfg_warmup    <= cfg_wdata[5:0]   read-outs not sent out after reset, 0..63
//                                                     (reset value 1; use >= N - 1)
//   0x7F8           cfg_t_rest    <= cfg_wdata[31:0]  T_REST (reset value 0 = never rest); step 4. v3 Phase 3b:
//                                                     32 bits (was 21): the head compares it with the strength
//                                                     sum of ALL boards; the frame's rest flag compares this
//                                                     board's own 21-bit sum with it, zero-extended
//   0x7F9           cfg_dead_low8 <= cfg_wdata[0]     dead-check rule: 0 = all 24 bits of the code,
//                                                     1 = low 8 bits only (reset value 0); step 4
//   0x7FA           status (read only): the live flags of emg_core_ctrl
//   0x7FC           cfg_filt_on   <= cfg_wdata[0]     1 = the filter feeds Stage 1 (reset value 0 = the old
//                                                     direct path, clip(code >>> cfg_shift)); step 5.
//                                                     With the filter on, 0x7F3 is the filter's output
//                                                     shift, 0..8 (above 8 acts as 8).
//   0x7C0 - 0x7D0   filter coefficients, signed 16 bits, 14 fractional bits (cfg_wdata[15:0]); step 5.
//                   0x7C0 + 3k + {0, 1, 2} = g, a1, a2 of section k = 0..3 (high-pass 0, 1; low-pass
//                   2, 3); 0x7CC - 0x7D0 = notch b0, b1, b2, a1, a2. Reset values = the designed
//                   filter at 1 kHz (golden_model.design_filter, "target"): band-pass 20-450 Hz,
//                   notch 50 Hz Q 30. Check any other set with golden_model.filter_widths first.
//   0x7FB           rest sum (read only) of the last published frame, for setting T_REST; step 4
//
// v3, Phase 3b (7 Dec 2026, DESIGN.md D11): the classifier's settings (emg_lda_mac, emg_chain_link,
// emg_head_decide). r = class row 0..12, f = feature of THIS board 0..D_j-1, D_j = 5 * C of this board.
// golden_model.board_writes() makes the exact list of writes for each board.
//   0x100 - 0x307   weight memory  W[r][f] at 0x100 + r * D_j + f  <= cfg_wdata[7:0] (INT8); 520 x 8
//                                  (the order emg_lda_mac reads in). Read through w_re / w_addr / w_data.
//   0x400 - 0x40C   bias memory    b[r] at 0x400 + r <= cfg_wdata[31:0] (the model's bias on the head
//                                  board, 0 on the others); 13 x 32. Read through b_re / b_addr / b_data.
//   0x410 - 0x41C   row table      row r: {group[2:0], shift[3:0]} <= cfg_wdata[6:0]: the row's power-of-2
//                                  scale (0..15) and its gesture group (0..6) (reset: 0, 0)
//   0x7E0           cfg_k          <= cfg_wdata[3:0]  K, class rows 1..13 (reset value 13)
//   0x7E1           Rest           {cfg_rest_group[2:0], cfg_rest_row[3:0]} <= cfg_wdata[6:0]: the row and
//                                  group reported when the strength gate fires; row 15 = the model has
//                                  no Rest row (reset value: group 6, row 15)
//   0x7E2           cfg_gate_en    <= cfg_wdata[0]    strength gate on (reset value 0 = off)
//   0x7E3           cfg_confirm_m  <= cfg_wdata[3:0]  confirm-M, 1..15; 0 acts as 1 (reset value 4)
//   0x7E4           command (v3 Phase 6, DESIGN.md D22) <= cfg_wdata[20:0] = {cfg_spd_step[7:0], cfg_spd_sh[4:0],
//                   cfg_cmd_switch[3:0], cfg_cmd_start[3:0]}: the hand command after confirm-M (emg_head_decide
//                   steps 6-8). Reset value: step 255, shift 0, switch 0, start 0 (the command follows
//                   confirm-M at once, at full speed)
//   0x7E8           decision (read only): {cmd_speed[7:0], cmd_group[2:0], conf_group[2:0], dec_rest,
//                   dec_group[2:0], dec_row[3:0]} of the last decision (dec_info, from emg_head_decide;
//                   bits 21:11 added in v3 Phase 6)
//   0x7E9           chain position (read only): {is_head, is_tail, id[1:0]} (chain_pos, from emg_chain_link)
// While cfg_lock = 1 (the core is running) writes to 0x100 - 0x41C and 0x7E0 - 0x7E4 are IGNORED (a
// write in the middle of Stage 3 would mix two models in one decision), and reads of the weight and
// bias memories return 0 (Stage 3 owns their read port). Range check: a write to 0x7E0 that is 0 or
// above 13 marks K bad (cfg_err, core_en off and refused), like C, B and N below.
//   any other address: ignored
// Read (rd_req, rd_data valid one cycle later): 0x000-0x027 (only while core_en = 0: Stage 2 has
// the memory's read port while the core runs), 0x100-0x307 and 0x400-0x40C (raw: the byte / word as
// written; only while cfg_lock = 0), 0x410-0x41C, 0x7E0-0x7E4, 0x7E8, 0x7E9, 0x7F0, 0x7F1, 0x7F3,
// 0x7F5-0x7FC, 0x7C0-0x7D0. Others read 0.
// Write the constants and 0x7F0, 0x7F3, 0x7F5 - 0x7F9, 0x7FC, 0x7C0 - 0x7D0 only while core_en = 0, before the first
// frame after reset. The reset values of 0x7F5 - 0x7F7 give the old behaviour (98 x 2, first
// decision masked); step 1 of the new design (31 Oct 2026) added them.
//
// Range check: a write to 0x7F0 whose full 32-bit value is 0 or above CMAX (8, one ADS1299), to 0x7F5 that
// is below 2 or above 100, or to 0x7F6 that is 0 or above 4, marks that setting bad. cfg_err (a chip
// pin) = 1 while any setting is bad, and a bad write turns core_en off. While cfg_err = 1,
// writing 1 to 0x7F1 is refused: core_en stays 0, so the core cannot start with a setting it
// cannot handle. Writing a valid value clears that setting's mark. The refused core_en write is
// not remembered: the host must write 1 to 0x7F1 again after fixing the setting.
//
// The norm memory is an emg_tp_ram of 5*CMAX words (40 for one ADS1299); its read port serves Stage 2 (norm_*) and, when Stage 2 is
// not reading, the settings read (1-cycle latency). norm_mu = word[23:0], norm_k = word[29:24].
`default_nettype none

module emg_cfg_regs #(
    parameter integer CMAX = 8,               // largest channel count the core can handle (one ADS1299)
    parameter integer KMAX = 13               // class rows (12 gestures + Rest)
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               cfg_we,
    input  wire [11:0]        cfg_addr,
    input  wire [31:0]        cfg_wdata,
    output reg  [4:0]         cfg_n_ch,
    output reg                core_en,
    output wire               cfg_err,     // 1 = C, B, N or K was last written out of range
    output reg  [4:0]         cfg_shift,   // ADC front end (emg_spi_adc), filter
    output reg  [6:0]         cfg_bank_len,
    output reg  [2:0]         cfg_n_banks,
    output reg  [5:0]         cfg_warmup,
    output reg  [31:0]        cfg_t_rest,  // T_REST, 32 bits (v3)
    output reg                cfg_dead_low8,
    output reg                cfg_filt_on,
    output wire [17*16-1:0]   coef_flat,   // filter coefficients, index i at [16i +: 16]
    output reg  [7:0]         cmd_byte,
    output reg                cmd_last,
    output reg                cmd_tog,
    input  wire               norm_re,     // Stage 2
    input  wire [6:0]         norm_addr,
    output wire [23:0]        norm_mu,
    output wire signed [5:0]  norm_k,
    input  wire               rd_req,      // settings read (SPI)
    input  wire [11:0]        rd_addr,
    output wire [31:0]        rd_data,     // valid the cycle after rd_req
    input  wire [7:0]         status,      // live flags (emg_core_ctrl), address 0x7FA
    input  wire [20:0]        rest_sum,    // last published rest sum (emg_core_ctrl), address 0x7FB

    // v3, Phase 3b: the classifier's settings
    input  wire               cfg_lock,    // 1 = the core runs: new settings ignored, memories busy
    output reg  [3:0]         cfg_k,       // K class rows
    output wire [4*KMAX-1:0]  cfg_sh,      // row r's shift at [4r +: 4]   (emg_head_decide)
    output wire [3*KMAX-1:0]  cfg_group,   // row r's group at [3r +: 3]   (emg_head_decide)
    output reg  [3:0]         cfg_rest_row,
    output reg  [2:0]         cfg_rest_group,
    output reg                cfg_gate_en,
    output reg  [3:0]         cfg_confirm_m,
    output reg  [3:0]         cfg_cmd_start,   // 0x7E4 (v3 Phase 6): the hand command (emg_head_decide)
    output reg  [3:0]         cfg_cmd_switch,
    output reg  [4:0]         cfg_spd_sh,
    output reg  [7:0]         cfg_spd_step,
    input  wire               w_re,        // weight memory read port (emg_lda_mac), 1-cycle latency
    input  wire [9:0]         w_addr,
    output wire [7:0]         w_data,
    input  wire               b_re,        // bias memory read port (emg_lda_mac), 1-cycle latency
    input  wire [3:0]         b_addr,
    output wire [31:0]        b_data,
    input  wire [21:0]        dec_info,    // last decision, read at 0x7E8
    input  wire [3:0]         chain_pos    // {is_head, is_tail, id}, read at 0x7E9
);
    localparam integer NW   = KMAX * 5 * CMAX;         // weights: 13 rows x 40 features = 520
    // ---------------------------------------------------------------- address decode
    localparam [6:0] NF = 5 * CMAX;                    // features: 40 for one ADS1299
    wire        sel_norm = (cfg_addr[11:7] == 5'd0)    && (cfg_addr[6:0] < NF);       // 0x000-0x027
    wire        rd_norm  = (rd_addr[11:7] == 5'd0)     && (rd_addr[6:0] < NF);

    // classifier settings (v3, Phase 3b)
    wire        in_w     = (cfg_addr >= 12'h100) && (cfg_addr < 12'h100 + NW);      // 0x100-0x307
    wire        in_b     = (cfg_addr >= 12'h400) && (cfg_addr < 12'h400 + KMAX);    // 0x400-0x40C
    wire        in_row   = (cfg_addr >= 12'h410) && (cfg_addr < 12'h410 + KMAX);    // 0x410-0x41C
    wire        rd_w     = (rd_addr  >= 12'h100) && (rd_addr  < 12'h100 + NW);
    wire        rd_b     = (rd_addr  >= 12'h400) && (rd_addr  < 12'h400 + KMAX);
    wire        rd_row   = (rd_addr  >= 12'h410) && (rd_addr  < 12'h410 + KMAX);
    wire        new_we   = cfg_we & ~cfg_lock;                                    // new settings: not while running
    wire [11:0] w_off    = cfg_addr - 12'h100;
    wire [11:0] w_roff   = rd_addr  - 12'h100;

    // ---------------------------------------------------------------- memories
    wire [29:0] norm_q;
    wire [7:0]  w_q;
    wire [31:0] b_q;

    emg_tp_ram #(.W(30), .DEPTH(5*CMAX), .AW(7)) u_norm_mem (
        .clk(clk), .we(cfg_we & sel_norm), .waddr(cfg_addr[6:0]), .wdata(cfg_wdata[29:0]),
        .re(norm_re | (rd_req & rd_norm)), .raddr(norm_re ? norm_addr : rd_addr[6:0]), .rdata(norm_q));

    // weights and biases: written over SPI while stopped; read by Stage 3 (emg_lda_mac) while running,
    // and by the settings read while stopped (the two never meet: Stage 3 only runs while cfg_lock = 1)
    emg_tp_ram #(.W(8), .DEPTH(NW), .AW(10)) u_w_mem (
        .clk(clk), .we(new_we & in_w), .waddr(w_off[9:0]), .wdata(cfg_wdata[7:0]),
        .re(w_re | (rd_req & rd_w & ~cfg_lock)), .raddr(w_re ? w_addr : w_roff[9:0]), .rdata(w_q));

    emg_tp_ram #(.W(32), .DEPTH(KMAX), .AW(4)) u_b_mem (
        .clk(clk), .we(new_we & in_b), .waddr(cfg_addr[3:0]), .wdata(cfg_wdata[31:0]),
        .re(b_re | (rd_req & rd_b & ~cfg_lock)), .raddr(b_re ? b_addr : rd_addr[3:0]), .rdata(b_q));

    assign w_data = w_q;
    assign b_data = b_q;

    // row table: {group, shift} per row, all visible at once (emg_head_decide picks by row number)
    reg  [6:0] row_tab [0:KMAX-1];
    wire [3:0] row_w   = cfg_addr[3:0];               // 0x410 + r: r = the low 4 address bits
    integer ri;
    genvar  gr;
    generate
        for (gr = 0; gr < KMAX; gr = gr + 1) begin : g_row
            assign cfg_sh[4*gr +: 4]    = row_tab[gr][3:0];
            assign cfg_group[3*gr +: 3] = row_tab[gr][6:4];
        end
    endgenerate
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (ri = 0; ri < KMAX; ri = ri + 1) row_tab[ri] <= 7'd0;
        end else if (new_we && in_row) begin
            row_tab[row_w] <= cfg_wdata[6:0];
        end
    end
    // ---------------------------------------------------------------- filter coefficients
    reg  signed [15:0] coef [0:16];
    wire        sel_coef = (cfg_addr >= 12'h7C0) && (cfg_addr <= 12'h7D0);
    wire        rd_coef  = (rd_addr  >= 12'h7C0) && (rd_addr  <= 12'h7D0);
    genvar gi;
    generate
        for (gi = 0; gi < 17; gi = gi + 1) begin : g_coef
            assign coef_flat[16*gi +: 16] = coef[gi];
        end
    endgenerate
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            coef[ 0] <= 16'sd16384;   // section 0 g
            coef[ 1] <= -16'sd29085;   // section 0 a1
            coef[ 2] <= 16'sd12941;   // section 0 a2
            coef[ 3] <= 16'sd16384;   // section 1 g
            coef[ 4] <= -16'sd31041;   // section 1 a1
            coef[ 5] <= 16'sd14905;   // section 1 a2
            coef[ 6] <= 16'sd9172;    // section 2 g
            coef[ 7] <= 16'sd24129;   // section 2 a1
            coef[ 8] <= 16'sd9031;    // section 2 a2
            coef[ 9] <= 16'sd16384;   // section 3 g
            coef[10] <= 16'sd27903;   // section 3 a1
            coef[11] <= 16'sd12963;   // section 3 a2
            coef[12] <= 16'sd16299;   // notch b0
            coef[13] <= -16'sd31002;   // notch b1
            coef[14] <= 16'sd16299;   // notch b2
            coef[15] <= -16'sd31002;   // notch a1
            coef[16] <= 16'sd16213;   // notch a2
        end else if (cfg_we && sel_coef) begin
            coef[cfg_addr[4:0]] <= cfg_wdata[15:0];
        end
    end

    // settings read: registers are captured at rd_req, the norm memory answers one cycle later
    reg        rd_was_norm, rd_was_w, rd_was_b;
    reg [31:0] rd_reg;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_was_norm <= 1'b0;
            rd_was_w    <= 1'b0;
            rd_was_b    <= 1'b0;
            rd_reg      <= 32'd0;
        end else if (rd_req) begin
            rd_was_norm <= rd_norm;
            rd_was_w    <= rd_w & ~cfg_lock;               // while running the memories read 0
            rd_was_b    <= rd_b & ~cfg_lock;
            case (rd_addr)
                12'h7E0: rd_reg <= {28'd0, cfg_k};
                12'h7E1: rd_reg <= {25'd0, cfg_rest_group, cfg_rest_row};
                12'h7E2: rd_reg <= {31'd0, cfg_gate_en};
                12'h7E3: rd_reg <= {28'd0, cfg_confirm_m};
                12'h7E4: rd_reg <= {11'd0, cfg_spd_step, cfg_spd_sh, cfg_cmd_switch, cfg_cmd_start};
                12'h7E8: rd_reg <= {10'd0, dec_info};
                12'h7E9: rd_reg <= {28'd0, chain_pos};
                12'h7F0: rd_reg <= {27'd0, cfg_n_ch};
                12'h7F1: rd_reg <= {31'd0, core_en};
                12'h7F3: rd_reg <= {27'd0, cfg_shift};
                12'h7F5: rd_reg <= {25'd0, cfg_bank_len};
                12'h7F6: rd_reg <= {29'd0, cfg_n_banks};
                12'h7F7: rd_reg <= {26'd0, cfg_warmup};
                12'h7F8: rd_reg <= cfg_t_rest;
                12'h7F9: rd_reg <= {31'd0, cfg_dead_low8};
                12'h7FA: rd_reg <= {24'd0, status};
                12'h7FB: rd_reg <= {11'd0, rest_sum};
                12'h7FC: rd_reg <= {31'd0, cfg_filt_on};
                default: rd_reg <= rd_coef ? {16'd0, coef[rd_addr[4:0]]} :
                                   rd_row  ? {25'd0, row_tab[rd_addr[3:0]]} : 32'd0;
            endcase
        end
    end
    assign rd_data = rd_was_norm ? {2'b00, norm_q} :
                     rd_was_w    ? {24'd0, w_q}     :
                     rd_was_b    ? b_q              : rd_reg;

    assign norm_mu = norm_q[23:0];
    assign norm_k  = norm_q[29:24];

    // ---------------------------------------------------------------- registers
    wire c_bad_w = (cfg_wdata == 32'd0) || (cfg_wdata > CMAX);    // C being written is unusable
    wire b_bad_w = (cfg_wdata < 32'd2)  || (cfg_wdata > 32'd100);  // B being written is unusable (v3: B >= 2)
    wire n_bad_w = (cfg_wdata == 32'd0) || (cfg_wdata > 32'd4);    // N being written is unusable
    wire k_bad_w = (cfg_wdata == 32'd0) || (cfg_wdata > 32'd13);   // K being written is unusable
    reg  c_bad, b_bad, n_bad, k_bad;
    assign cfg_err = c_bad | b_bad | n_bad | k_bad;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cfg_n_ch   <= 5'd8;
            core_en    <= 1'b0;
            c_bad      <= 1'b0;
            b_bad      <= 1'b0;
            n_bad      <= 1'b0;
            k_bad      <= 1'b0;
            cfg_k          <= 4'd13;
            cfg_rest_row   <= 4'd15;
            cfg_rest_group <= 3'd6;
            cfg_gate_en    <= 1'b0;
            cfg_confirm_m  <= 4'd4;
            cfg_cmd_start  <= 4'd0;
            cfg_cmd_switch <= 4'd0;
            cfg_spd_sh     <= 5'd0;
            cfg_spd_step   <= 8'd255;
            cfg_bank_len <= 7'd98;
            cfg_n_banks  <= 3'd2;
            cfg_warmup   <= 6'd1;
            cfg_t_rest   <= 32'd0;
            cfg_dead_low8 <= 1'b0;
            cfg_filt_on  <= 1'b0;
            cfg_shift  <= 5'd0;
            cmd_byte   <= 8'd0;
            cmd_last   <= 1'b0;
            cmd_tog    <= 1'b0;
        end else if (cfg_we) begin
            if (cfg_addr == 12'h7F0) begin
                cfg_n_ch <= cfg_wdata[4:0];
                c_bad    <= c_bad_w;
                if (c_bad_w) core_en <= 1'b0;            // stop the core at once
            end
            if (cfg_addr == 12'h7F5) begin
                cfg_bank_len <= cfg_wdata[6:0];
                b_bad        <= b_bad_w;
                if (b_bad_w) core_en <= 1'b0;
            end
            if (cfg_addr == 12'h7F6) begin
                cfg_n_banks <= cfg_wdata[2:0];
                n_bad       <= n_bad_w;
                if (n_bad_w) core_en <= 1'b0;
            end
            if (cfg_addr == 12'h7F7) cfg_warmup <= cfg_wdata[5:0];
            if (cfg_addr == 12'h7F8) cfg_t_rest <= cfg_wdata;
            if (!cfg_lock) begin                          // classifier settings: not while running
                if (cfg_addr == 12'h7E0) begin
                    cfg_k <= cfg_wdata[3:0];
                    k_bad <= k_bad_w;
                    if (k_bad_w) core_en <= 1'b0;
                end
                if (cfg_addr == 12'h7E1) begin
                    cfg_rest_row   <= cfg_wdata[3:0];
                    cfg_rest_group <= cfg_wdata[6:4];
                end
                if (cfg_addr == 12'h7E2) cfg_gate_en   <= cfg_wdata[0];
                if (cfg_addr == 12'h7E3) cfg_confirm_m <= cfg_wdata[3:0];
                if (cfg_addr == 12'h7E4) begin
                    cfg_cmd_start  <= cfg_wdata[3:0];
                    cfg_cmd_switch <= cfg_wdata[7:4];
                    cfg_spd_sh     <= cfg_wdata[12:8];
                    cfg_spd_step   <= cfg_wdata[20:13];
                end
            end
            if (cfg_addr == 12'h7F9) cfg_dead_low8 <= cfg_wdata[0];
            if (cfg_addr == 12'h7FC) cfg_filt_on   <= cfg_wdata[0];
            if (cfg_addr == 12'h7F1) core_en    <= cfg_wdata[0] & ~cfg_err;   // refused while a setting is bad
            if (cfg_addr == 12'h7F3) cfg_shift  <= cfg_wdata[4:0];
            if (cfg_addr == 12'h7F4) begin
                cmd_byte <= cfg_wdata[7:0];
                cmd_last <= cfg_wdata[8];
                cmd_tog  <= ~cmd_tog;
            end
        end
    end
endmodule

`default_nettype wire
