// emg_chain_link — the board chain: lets 1-4 boards act as one classifier.
//
// v3 (Phase 2c, DESIGN.md D1, D5): every board computes K class-row sums over its own features
// (emg_lda_mac) and has its own strength sum (Stage 2's rest sum: the SABS window sums of its
// electrodes). The chain adds them over all boards, word by word, as the bits travel to the head:
//     D_c = sum over boards of p_c        (c = 0 .. K-1, K class rows)
//     S   = sum over boards of strength   (word K, the last one)
// so K + 1 words of 32 bits cross per decision, whatever the number of electrodes. The head hands
// every finished total to its decision unit (emg_head_decide), which compares them; there is no
// decision in this block any more. Golden model: golden_model.chain_sum().
//
// The boards sit in a line. The one with nothing upstream is the head (id 0, it decides); the one
// with nothing downstream is the tail (it starts the transfer). The id ripples down, +1 per board.
//
// Every decision ("stride"):
//   - a board raises rdy when its Stage 3 is done. rdy is a wired-AND on the boards, so all_rdy goes
//     high only when the slowest board is done. On that edge ("go") every board drops rdy in the same
//     cycle and the tail starts shifting out its K + 1 words, 32 bits each, LSB first.
//   - every other board adds its own word to the incoming bits with one full adder and a carry
//     flip-flop, and passes the sum on a clock later. The head rebuilds each total in a shift register.
// rdy is cleared on the common edge, not on the board's own done: a board with fewer electrodes
// finishes early and would otherwise mix its new sums with an old transfer.
//
// Changes from the 4-class chain (RTL/emg_chain_link.v):
//   * K + 1 words (up to 14): word counter 4 bits; bits left at the tail up to 14 x 32 = 448 -> 9 bits
//   * the strength sum is the last word (latched from Stage 2 when Stage 3 is done)
//   * K comes from the settings (cfg_k, as emg_lda_mac); the word-count register is gone from here
//   * the head's argmax is gone: it outputs every total (tot_valid, tot_idx, tot_val, tot_last)
`default_nettype none

module emg_chain_link #(
    parameter KMAX = 13,    // class rows, at most
    parameter WB   = 32     // bits per word
) (
    input  wire               clk,
    input  wire               rst_n,

    // where we are in the chain (pins pulled high by a neighbour)
    input  wire               prs_up_i,
    input  wire               prs_dn_i,
    output wire               is_head,
    output wire               is_tail,
    input  wire        [1:0]  id_i,
    output wire        [1:0]  id_o,
    output wire        [1:0]  my_id,

    // start: the head's core_en runs every board
    input  wire               core_en,
    input  wire               run_i,
    output wire               run_o,
    output wire               run,

    input  wire        [3:0]  cfg_k,          // K class rows, 1..13 (0 is treated as 1), as emg_lda_mac

    // our own results: Stage 3 row sums, and the strength sum from Stage 2
    input  wire               score_valid,
    input  wire        [3:0]  score_row,
    input  wire signed [WB-1:0] score,
    input  wire               mac_done,       // Stage 3 finished (all K rows handed out)
    input  wire        [WB-1:0] strength,     // this board's strength sum, stable when mac_done pulses

    output reg                rdy_o,
    input  wire               all_rdy_i,

    // serial link towards the head
    input  wire               up_dat_i,
    input  wire               up_vld_i,
    output reg                up_dat_o,
    output reg                up_vld_o,

    // totals (head only): one pulse per word, in order 0 .. K (word K = the strength sum)
    output reg                tot_valid,
    output reg         [3:0]  tot_idx,
    output reg  signed [WB-1:0] tot_val,
    output reg                tot_last
);

    // ------------------------------------------------------------------ position and id
    assign is_head = ~prs_up_i;
    assign is_tail = ~prs_dn_i;
    assign my_id   = is_head ? 2'd0 : id_i;
    assign id_o    = my_id + 2'd1;

    // The head registers its enable once; everyone else just passes it on, so all boards see run
    // rise in the same cycle and their sample timers stay together.
    reg head_en;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) head_en <= 1'b0;
        else        head_en <= core_en;

    assign run   = is_head ? head_en : run_i;
    assign run_o = run;

    // ------------------------------------------------------------------ words per decision
    wire [3:0] nrows   = (cfg_k == 4'd0) ? 4'd1 : cfg_k;     // K
    wire [3:0] wlast   = nrows;                               // index of the last word (the strength)
    wire [8:0] nbits   = ({5'd0, nrows} + 9'd1) << 5;         // (K + 1) * 32, at most 448

    // ------------------------------------------------------------------ our own words
    reg [WB-1:0] part [0:KMAX-1];
    reg [WB-1:0] str_reg;
    integer i;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            for (i = 0; i < KMAX; i = i + 1) part[i] <= 0;
            str_reg <= 0;
        end else begin
            if (score_valid && score_row < KMAX)
                part[score_row] <= score;
            if (mac_done)
                str_reg <= strength;
        end

    // ------------------------------------------------------------------ wait for everyone
    reg all_rdy_d;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) all_rdy_d <= 1'b0;
        else        all_rdy_d <= all_rdy_i;

    wire go = all_rdy_i & ~all_rdy_d;

    always @(posedge clk or negedge rst_n)
        if (!rst_n)        rdy_o <= 1'b0;
        else if (go)       rdy_o <= 1'b0;
        else if (mac_done) rdy_o <= 1'b1;

    // ------------------------------------------------------------------ the tail makes its own valid
    reg [8:0] tail_left;                  // bits the tail still has to send: up to 448 -> 9 bits
    always @(posedge clk or negedge rst_n)
        if (!rst_n)               tail_left <= 9'd0;
        else if (go && is_tail)   tail_left <= nbits;
        else if (tail_left != 0)  tail_left <= tail_left - 9'd1;

    wire in_bit = is_tail ? 1'b0 : up_dat_i;
    wire in_vld = is_tail ? (tail_left != 0) : up_vld_i;

    // ------------------------------------------------------------------ serial add: one full adder
    reg [3:0] word;
    reg [4:0] bit_n;
    reg       carry;

    wire [WB-1:0] my_word = (word == wlast) ? str_reg : part[word];
    wire my_bit    = my_word[bit_n];
    wire sum       = in_bit ^ my_bit ^ carry;
    wire carry_nxt = (in_bit & my_bit) | (carry & (in_bit ^ my_bit));
    wire last_bit  = (bit_n == WB - 1);
    wire last_word = (word == wlast);

    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            word <= 4'd0; bit_n <= 5'd0; carry <= 1'b0;
            up_dat_o <= 1'b0; up_vld_o <= 1'b0;
        end else begin
            up_vld_o <= in_vld;
            up_dat_o <= in_vld & sum;

            if (go) begin
                word <= 4'd0; bit_n <= 5'd0; carry <= 1'b0;
            end else if (in_vld) begin
                bit_n <= bit_n + 5'd1;                     // wraps 31 -> 0 by itself
                carry <= last_bit ? 1'b0 : carry_nxt;      // each word starts with no carry
                if (last_bit)
                    word <= last_word ? 4'd0 : word + 4'd1;
            end
        end

    // ------------------------------------------------------------------ head: rebuild each total
    reg [WB-1:0] shreg;
    wire [WB-1:0] total = {sum, shreg[WB-1:1]};                // LSB first: shift in from the top

    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            shreg <= 0;
            tot_valid <= 1'b0; tot_idx <= 4'd0; tot_val <= 0; tot_last <= 1'b0;
        end else begin
            tot_valid <= 1'b0;
            tot_last  <= 1'b0;
            if (is_head && in_vld) begin
                shreg <= total;
                if (last_bit) begin
                    tot_valid <= 1'b1;
                    tot_idx   <= word;
                    tot_val   <= total;
                    tot_last  <= last_word;
                end
            end
        end

endmodule

`default_nettype wire
