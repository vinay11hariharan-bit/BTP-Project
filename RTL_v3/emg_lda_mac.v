// emg_lda_mac — Stage 3 of one board: K class-row sums over this board's features, one MAC.
//
// v3 (Phase 2b, DESIGN.md D1, D4, D5): the classifier runs on the chips, split over the board
// chain. Each board computes, for every class row c = 0 .. K-1, its share
//     p[c] = b[c] + sum_{f=0}^{D-1} W[c][f] * x_q[f]          (exact, 32 bits; D = 5C)
// and hands the K sums to the board chain (emg_chain_link). The bias memory holds the real biases
// on the head board and zeros on the others (written so by the microcontroller), so the chain's
// total is bias + all boards' products. The argmax is NOT here any more: only the totals can be
// compared, so it moves to the head's decision unit (emg_head_decide).
// Golden model: golden_model.board_partial().
//
// Changes from the 4-class chip (RTL/emg_lda_mac.v):
//   * K is a setting (cfg_k, 1..13), not a parameter: one chip runs 4-gesture or 13-row models
//   * row index 4 bits (13 rows), weight address 10 bits (13 x 40 = 520 weights)
//   * at most 8 channels per board (D <= 40, one ADS1299 per board: DESIGN.md D2)
//   * running argmax, class_valid and class_out removed; done pulses after the last row
//
// Timing: two pipeline stages because every memory answers one cycle after it is asked.
//   ISSUE  asks for b[c] (one cycle per row), then for x_q[f] and W[c][f] (one cycle per feature)
//   MAC    one cycle later: acc = b[c], then acc += x_q[f] * W[c][f]
// One row takes D + 1 cycles; done comes K * (D + 1) + 1 cycles after start (+1: the pipeline),
// e.g. 13 * 41 + 1 = 534 cycles for 13 rows and 8 channels (0.53 ms at 1 MHz).
// W[c][f] is at address c*D + f: one counter walks it, increasing on every feature (no c*D product).
`default_nettype none

module emg_lda_mac #(
    parameter KMAX = 13                      // rows the memories are sized for
) (
    input  wire               clk,
    input  wire               rst_n,         // asynchronous, active low
    input  wire [4:0]         cfg_n_ch,      // C, 1..8  ->  D = 5C (5..40)
    input  wire [3:0]         cfg_k,         // K, class rows, 1..13 (0 is treated as 1)

    input  wire               start,         // 1-cycle pulse (Stage 2 done); ignored while busy
    output reg                busy,

    // x_q register file (written by Stage 2)
    output wire               xq_re,
    output wire [6:0]         xq_addr,       // f
    input  wire signed [7:0]  xq_data,

    // weight memory, W[c][f] at c*D + f
    output wire               w_re,
    output wire [9:0]         w_addr,
    input  wire signed [7:0]  w_data,

    // bias memory (real biases on the head board, zeros on the others)
    output wire               b_re,
    output wire [3:0]         b_addr,        // c
    input  wire signed [31:0] b_data,

    // one row sum per row, in order 0, 1, .., K-1 (to emg_chain_link)
    output reg                score_valid,   // 1-cycle pulse per row
    output reg  [3:0]         score_row,
    output wire signed [31:0] score,

    output reg                done           // 1-cycle pulse after the last row
);
    wire [6:0] f_last   = {cfg_n_ch, 2'b00} + {2'b00, cfg_n_ch} - 7'd1;     // D - 1 = 5C - 1
    wire [3:0] row_last = (cfg_k == 4'd0) ? 4'd0 : cfg_k - 4'd1;           // K - 1

    // ------------------------------------------------------------------ issue stage
    reg        iss_active;
    reg        iss_bias;      // 1 = bias issue cycle, 0 = feature issue cycle
    reg  [3:0] c_row;         // 0 .. K-1
    reg  [6:0] c_feature;     // 0 .. D-1
    reg  [9:0] w_addr_cnt;    // 0 .. K*D-1 (at most 519)

    wire start_accept = start & ~busy;

    assign b_re    = iss_active & iss_bias;
    assign b_addr  = c_row;

    assign xq_re   = iss_active & ~iss_bias;     // x_q and W are read in the same cycle:
    assign xq_addr = c_feature;                  // they are multiplied together one cycle later

    assign w_re    = iss_active & ~iss_bias;
    assign w_addr  = w_addr_cnt;

    wire iss_last_f   = (c_feature == f_last);
    wire iss_last_row = (c_row == row_last);

    // ------------------------------------------------------------------ MAC stage
    reg               mac_bias;
    reg               mac_feat;
    reg               mac_last_f;
    reg               mac_last_row;
    reg  [3:0]        mac_row;

    reg  signed [31:0] acc;
    reg  signed [31:0] score_reg;

    wire signed [15:0] prod     = xq_data * w_data;                 // 8 x 8 -> 16 bits, signed
    wire signed [31:0] prod_32  = {{16{prod[15]}}, prod};           // sign-extended to 32 bits
    wire signed [31:0] next_acc = acc + prod_32;

    assign score = score_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy         <= 1'b0;
            iss_active   <= 1'b0;
            iss_bias     <= 1'b0;
            c_row        <= 4'd0;
            c_feature    <= 7'd0;
            w_addr_cnt   <= 10'd0;

            mac_bias     <= 1'b0;
            mac_feat     <= 1'b0;
            mac_last_f   <= 1'b0;
            mac_last_row <= 1'b0;
            mac_row      <= 4'd0;

            acc          <= 32'sd0;
            score_reg    <= 32'sd0;

            score_valid  <= 1'b0;
            score_row    <= 4'd0;
            done         <= 1'b0;
        end else begin
            score_valid <= 1'b0;
            done        <= 1'b0;

            // 1. Issue stage: walk rows and features
            if (start_accept) begin
                busy       <= 1'b1;
                iss_active <= 1'b1;
                iss_bias   <= 1'b1;
                c_row      <= 4'd0;
                c_feature  <= 7'd0;
                w_addr_cnt <= 10'd0;
            end else if (iss_active) begin
                if (iss_bias) begin
                    iss_bias  <= 1'b0;
                    c_feature <= 7'd0;
                end else begin
                    w_addr_cnt <= w_addr_cnt + 10'd1;
                    if (iss_last_f) begin
                        c_feature <= 7'd0;
                        if (iss_last_row) begin
                            iss_active <= 1'b0;
                        end else begin
                            c_row    <= c_row + 4'd1;
                            iss_bias <= 1'b1;
                        end
                    end else begin
                        c_feature <= c_feature + 7'd1;
                    end
                end
            end

            // 2. Issue -> MAC pipeline registers (the memories answer one cycle later)
            mac_bias     <= iss_active & iss_bias;
            mac_feat     <= iss_active & ~iss_bias;
            mac_last_f   <= iss_active & ~iss_bias & iss_last_f;
            mac_last_row <= iss_active & ~iss_bias & iss_last_f & iss_last_row;
            mac_row      <= c_row;

            // 3. Multiply-accumulate
            if (mac_bias) begin
                acc <= b_data;
            end else if (mac_feat) begin
                acc <= next_acc;
            end

            // 4. Row finished: hand its sum out; after the last row, done
            if (mac_last_f) begin
                score_valid <= 1'b1;
                score_row   <= mac_row;
                score_reg   <= next_acc;
                if (mac_last_row) begin
                    done <= 1'b1;
                    busy <= 1'b0;
                end
            end
        end
    end
endmodule

`default_nettype wire
