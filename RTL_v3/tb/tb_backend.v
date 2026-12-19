`timescale 1ns/1ps
// tb_backend — the whole v3 back end on NB boards, for tb/test_backend.py (Phase 2d):
//   every board: its features (x_q RAM), weights and biases -> emg_lda_mac -> emg_chain_link
//   the head (board 0): emg_head_decide on the chain's totals
// Each board's memories are plain arrays with a 1-cycle read, filled by cocotb through one write port
// (mem_board, mem_sel 0 = x_q, 1 = weights, 2 = biases, mem_addr, mem_data). The chain is wired as
// on the PCB: neighbour pins, the serial link and the wired-AND ready.
`default_nettype none
module tb_backend #(
    parameter NB = 2
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              core_en,
    input  wire [3:0]        cfg_k,
    input  wire [5*NB-1:0]   cfg_n_ch,          // C per board
    input  wire [NB-1:0]     start,             // Stage 2 done, per board
    input  wire [32*NB-1:0]  strength,          // strength sum per board
    // memory write port
    input  wire              mem_we,
    input  wire [1:0]        mem_board,
    input  wire [1:0]        mem_sel,
    input  wire [9:0]        mem_addr,
    input  wire [31:0]       mem_data,
    // head settings
    input  wire [51:0]       cfg_sh,
    input  wire [38:0]       cfg_group,
    input  wire [3:0]        cfg_rest_row,
    input  wire [2:0]        cfg_rest_group,
    input  wire              cfg_gate_en,
    input  wire [31:0]       cfg_t_rest,
    input  wire [3:0]        cfg_confirm_m,
    input  wire              in_valid,
    // decision
    output wire              dec_valid,
    output wire [3:0]        dec_row,
    output wire [2:0]        dec_group,
    output wire              dec_rest,
    output wire [2:0]        conf_group,
    output wire [NB-1:0]     busy
);
    wire [NB-1:0] rdy;
    wire all_rdy = &rdy;
    wire [1:0] id   [0:NB];
    wire       run  [0:NB];
    wire [NB:0] dat, vld;
    assign id[0] = 2'd0;  assign run[0] = 1'b0;
    assign dat[NB] = 1'b0; assign vld[NB] = 1'b0;
    wire        tv [0:NB-1];
    wire [3:0]  ti [0:NB-1];
    wire [31:0] tval [0:NB-1];
    wire        tl [0:NB-1];

    genvar j;
    generate for (j = 0; j < NB; j = j + 1) begin : brd
        reg signed [7:0]  xq_mem [0:39];
        reg signed [7:0]  w_mem  [0:519];
        reg signed [31:0] b_mem  [0:12];
        always @(posedge clk)
            if (mem_we && mem_board == j) begin
                if (mem_sel == 2'd0) xq_mem[mem_addr[5:0]] <= mem_data[7:0];
                if (mem_sel == 2'd1) w_mem[mem_addr]      <= mem_data[7:0];
                if (mem_sel == 2'd2) b_mem[mem_addr[3:0]] <= mem_data;
            end
        wire xq_re, w_re, b_re;
        wire [6:0] xq_addr;
        wire [9:0] w_addr;
        wire [3:0] b_addr;
        reg signed [7:0]  xq_q, w_q;
        reg signed [31:0] b_q;
        always @(posedge clk) begin                     // 1-cycle read latency
            if (xq_re) xq_q <= xq_mem[xq_addr[5:0]];
            if (w_re)  w_q  <= w_mem[w_addr];
            if (b_re)  b_q  <= b_mem[b_addr];
        end
        wire        sv, done;
        wire [3:0]  srow;
        wire [31:0] sc;
        emg_lda_mac u_mac (
            .clk(clk), .rst_n(rst_n), .cfg_n_ch(cfg_n_ch[5*j +: 5]), .cfg_k(cfg_k),
            .start(start[j]), .busy(busy[j]),
            .xq_re(xq_re), .xq_addr(xq_addr), .xq_data(xq_q),
            .w_re(w_re), .w_addr(w_addr), .w_data(w_q),
            .b_re(b_re), .b_addr(b_addr), .b_data(b_q),
            .score_valid(sv), .score_row(srow), .score(sc), .done(done));
        emg_chain_link u_link (
            .clk(clk), .rst_n(rst_n),
            .prs_up_i(j > 0), .prs_dn_i(j < NB - 1), .is_head(), .is_tail(),
            .id_i(id[j]), .id_o(id[j+1]), .my_id(),
            .core_en(j == 0 ? core_en : 1'b0), .run_i(run[j]), .run_o(run[j+1]), .run(),
            .cfg_k(cfg_k),
            .score_valid(sv), .score_row(srow), .score(sc), .mac_done(done), .strength(strength[32*j +: 32]),
            .rdy_o(rdy[j]), .all_rdy_i(all_rdy),
            .up_dat_i(dat[j+1]), .up_vld_i(vld[j+1]), .up_dat_o(dat[j]), .up_vld_o(vld[j]),
            .tot_valid(tv[j]), .tot_idx(ti[j]), .tot_val(tval[j]), .tot_last(tl[j]));
    end endgenerate

    emg_head_decide u_head (
        .clk(clk), .rst_n(rst_n),
        .cfg_sh(cfg_sh), .cfg_group(cfg_group), .cfg_rest_row(cfg_rest_row), .cfg_rest_group(cfg_rest_group),
        .cfg_gate_en(cfg_gate_en), .cfg_t_rest(cfg_t_rest), .cfg_confirm_m(cfg_confirm_m),
        .cfg_cmd_start(4'd0), .cfg_cmd_switch(4'd0), .cfg_spd_sh(5'd0), .cfg_spd_step(8'd255),   // v3 Phase 6
        .tot_valid(tv[0]), .tot_idx(ti[0]), .tot_val(tval[0]), .tot_last(tl[0]), .in_valid(in_valid),
        .dec_valid(dec_valid), .dec_row(dec_row), .dec_group(dec_group), .dec_rest(dec_rest),
        .conf_group(conf_group), .cmd_group(), .cmd_speed(), .cmd_pwm());
endmodule
`default_nettype wire
