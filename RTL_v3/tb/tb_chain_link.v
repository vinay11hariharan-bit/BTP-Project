`timescale 1ns/1ps
// tb_chain_link — NB copies of emg_chain_link wired as a board chain, for tb/test_chain_link.py.
//   board 0 = head (nothing upstream), board NB-1 = tail (nothing downstream)
//   rdy: wired-AND of the boards (all_rdy), as on the PCB
//   the per-board inputs (score_*, mac_done, strength) come from cocotb as flat vectors
`default_nettype none
module tb_chain_link #(
    parameter NB = 2
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              core_en,
    input  wire [3:0]        cfg_k,
    input  wire [NB-1:0]     score_valid,
    input  wire [4*NB-1:0]   score_row,
    input  wire [32*NB-1:0]  score,
    input  wire [NB-1:0]     mac_done,
    input  wire [32*NB-1:0]  strength,
    output wire [NB-1:0]     rdy,
    output wire [NB-1:0]     is_head_v,
    output wire [NB-1:0]     is_tail_v,
    output wire [2*NB-1:0]   ids,
    output wire [NB-1:0]     run_v,
    output wire              tot_valid,
    output wire [3:0]        tot_idx,
    output wire [31:0]       tot_val,
    output wire              tot_last
);
    wire all_rdy = &rdy;
    wire [1:0] id   [0:NB];
    wire       run  [0:NB];
    wire [NB:0] dat, vld;                  // dat[j] / vld[j]: from board j towards board j-1
    assign id[0] = 2'd0;  assign run[0] = 1'b0;
    assign dat[NB] = 1'b0; assign vld[NB] = 1'b0;
    wire [NB-1:0] tv, tl;
    wire [3:0]  ti [0:NB-1];
    wire [31:0] tval [0:NB-1];

    genvar j;
    generate for (j = 0; j < NB; j = j + 1) begin : brd
        emg_chain_link u_link (
            .clk(clk), .rst_n(rst_n),
            .prs_up_i(j > 0), .prs_dn_i(j < NB - 1),
            .is_head(is_head_v[j]), .is_tail(is_tail_v[j]),
            .id_i(id[j]), .id_o(id[j+1]), .my_id(ids[2*j +: 2]),
            .core_en(j == 0 ? core_en : 1'b0), .run_i(run[j]), .run_o(run[j+1]), .run(run_v[j]),
            .cfg_k(cfg_k),
            .score_valid(score_valid[j]), .score_row(score_row[4*j +: 4]), .score(score[32*j +: 32]),
            .mac_done(mac_done[j]), .strength(strength[32*j +: 32]),
            .rdy_o(rdy[j]), .all_rdy_i(all_rdy),
            .up_dat_i(dat[j+1]), .up_vld_i(vld[j+1]), .up_dat_o(dat[j]), .up_vld_o(vld[j]),
            .tot_valid(tv[j]), .tot_idx(ti[j]), .tot_val(tval[j]), .tot_last(tl[j]));
    end endgenerate

    assign tot_valid = tv[0];
    assign tot_idx   = ti[0];
    assign tot_val   = tval[0];
    assign tot_last  = tl[0];
endmodule
`default_nettype wire
