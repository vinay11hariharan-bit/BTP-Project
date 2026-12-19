"""
Mutation check: plant one bug at a time in a block, run its unit test, and require the test to FAIL.
A test that passes a planted bug would not catch that kind of mistake. Phase 2 (DESIGN.md).

    python3 tb/mutation_check.py lda_mac          (from RTL_v3/)

For each mutation: copy every RTL file to tb/mut/<name>/, replace one exact piece of code in the block
(it must occur exactly once), run the block's test on the copy with EMG_TRIALS=60, and print CAUGHT or
MISSED. (All files are copied because the ADS1299 link, spi_adc, is tested inside the whole chip.)
Ends with "ALL CAUGHT" or the list of missed mutations.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

TB = Path(__file__).resolve().parent
RTL = TB.parent

BLOCKS = {
    "lda_mac": ("emg_lda_mac.v", "test_lda_mac.py", [
        ("bias not loaded",
         "acc <= b_data;", "acc <= 32'sd0;"),
        ("product not sign-extended",
         "wire signed [31:0] prod_32  = {{16{prod[15]}}, prod};", "wire signed [31:0] prod_32  = {16'd0, prod};"),
        ("last feature of each row dropped",
         "+ {2'b00, cfg_n_ch} - 7'd1;", "+ {2'b00, cfg_n_ch} - 7'd2;"),
        ("one row too few",
         "cfg_k - 4'd1;", "cfg_k - 4'd2;"),
        ("row counter only 3 bits (K > 8 never ends)",
         "reg  [3:0] c_row;", "reg  [2:0] c_row;"),
        ("weight address does not advance at a row change",
         "c_row    <= c_row + 4'd1;", "c_row    <= c_row + 4'd1; w_addr_cnt <= w_addr_cnt;"),
        ("start not ignored while busy",
         "wire start_accept = start & ~busy;", "wire start_accept = start;"),
        ("row number taken from the issue stage (one row ahead)",
         "score_row   <= mac_row;", "score_row   <= c_row;"),
    ]),
    "chain_link": ("emg_chain_link.v", "test_chain_link.py", [
        ("carry not cleared between words",
         "carry <= last_bit ? 1'b0 : carry_nxt;", "carry <= carry_nxt;"),
        ("adder ignores the carry",
         "wire sum       = in_bit ^ my_bit ^ carry;", "wire sum       = in_bit ^ my_bit;"),
        ("bits-left counter at the tail only 7 bits",
         "reg [8:0] tail_left;", "reg [6:0] tail_left;"),
        ("strength sum not sent (a row sum instead)",
         "wire [WB-1:0] my_word = (word == wlast) ? str_reg : part[word];", "wire [WB-1:0] my_word = part[word];"),
        ("last word dropped",
         "wire [3:0] wlast   = nrows;", "wire [3:0] wlast   = nrows - 4'd1;"),
        ("rdy never cleared",
         "else if (go)       rdy_o <= 1'b0;", "else if (1'b0)     rdy_o <= 1'b0;"),
        ("ids not incremented",
         "assign id_o    = my_id + 2'd1;", "assign id_o    = my_id;"),
        ("strength latched at the wrong time",
         "if (mac_done)\n                str_reg <= strength;", "if (score_valid)\n                str_reg <= strength;"),
        ("total index off by one",
         "tot_idx   <= word;", "tot_idx   <= word + 4'd1;"),
    ]),
    # Phase 3a: the ADS1299 link on one 1 MHz clock, tested in the whole chip with the Verilog ADS1299
    # model (tb/test_emg_chain.py), which checks every datasheet timing rule
    "spi_adc": ("emg_spi_adc.v", "test_emg_chain.py", [
        ("CS_N raised 1 us after the last SCLK (needs >= 4 tCLK = 1.95 us)",
         "parameter integer CS_HOLD    = 3,", "parameter integer CS_HOLD    = 1,"),
        ("status word not skipped",
         "in_status  <= 1'b1;                // the frame starts", "in_status  <= 1'b0;                // the frame starts"),
        ("read stops one channel early",
         "if (ch == n_ch - 1'b1) begin", "if (ch == n_ch - 2'd2) begin"),
        ("code -> INT8 shift setting ignored",
         "sh         <= sh_eff;", "sh         <= 5'd0;"),
        ("command bytes not sent on DIN",
         "adc_mosi <= cmd_sr[7];", "adc_mosi <= 1'b0;"),
        ("dead check never armed (every channel dead)",
         "have_prev[ch]           <= 1'b1;", "have_prev[ch]           <= 1'b0;"),
        ("DRDY_N rising edge taken for the falling edge",
         "wire drdy_fall = drdy_d & ~drdy_s;", "wire drdy_fall = ~drdy_d & drdy_s;"),
    ]),
    # Phase 3b: the classifier's settings in emg_cfg_regs (tb/test_cfg_regs.py)
    "cfg_regs": ("emg_cfg_regs.v", "test_cfg_regs.py", [
        ("weights written while the core runs (lock ignored)",
         ".we(new_we & in_w)", ".we(cfg_we & in_w)"),
        ("K = 14 accepted",
         "(cfg_wdata > 32'd13)", "(cfg_wdata > 32'd14)"),
        ("weight address off by one",
         "wire [11:0] w_off    = cfg_addr - 12'h100;", "wire [11:0] w_off    = cfg_addr - 12'h0FF;"),
        ("bias kept to 16 bits",
         ".wdata(cfg_wdata[31:0])", ".wdata({16'd0, cfg_wdata[15:0]})"),
        ("row shift taken from the group field",
         "assign cfg_sh[4*gr +: 4]    = row_tab[gr][3:0];", "assign cfg_sh[4*gr +: 4]    = {1'b0, row_tab[gr][6:4]};"),
        ("Rest row taken from the group field",
         "cfg_rest_row   <= cfg_wdata[3:0];", "cfg_rest_row   <= {1'b0, cfg_wdata[6:4]};"),
        ("T_REST kept to 21 bits",
         "if (cfg_addr == 12'h7F8) cfg_t_rest <= cfg_wdata;", "if (cfg_addr == 12'h7F8) cfg_t_rest <= {11'd0, cfg_wdata[20:0]};"),
        ("weights readable over SPI while running",
         "rd_was_w    <= rd_w & ~cfg_lock;", "rd_was_w    <= rd_w;"),
        ("reset value of M is 0",
         "cfg_confirm_m  <= 4'd4;", "cfg_confirm_m  <= 4'd0;"),
        # v3 Phase 6 (D22): the command word 0x7E4
        ("command word written while the core runs",
         "                if (cfg_addr == 12'h7E4) begin\n", "            end\n            begin\n                if (cfg_addr == 12'h7E4) begin\n"),
        ("speed step taken one bit too low",
         "cfg_spd_step   <= cfg_wdata[20:13];", "cfg_spd_step   <= cfg_wdata[19:12];"),
        ("reset value of the speed step is 0",
         "cfg_spd_step   <= 8'd255;", "cfg_spd_step   <= 8'd0;"),
    ]),
    # Phase 3c: the classifier wired into the chip (emg_top), tested on one board (tb/test_emg_top.py:
    # every decision = chain_decide) ...
    "top": ("emg_top.v", "test_emg_top.py", [
        ("strength sum not sent down the chain",
         ".strength    ({11'd0, rest_sum}),", ".strength    (32'd0),"),
        ("warm-up read-outs give decisions",
         ".in_valid       (f_flags[5]),", ".in_valid       (1'b1),"),
        ("the classifier's copy of x_q never written",
         ") u_xq_mac (\n        .clk   (clk_sys),\n        .we    (xq_we),",
         ") u_xq_mac (\n        .clk   (clk_sys),\n        .we    (1'b0),"),
        ("Stage 3 never started",
         ".start       (norm_done & en_run),", ".start       (1'b0),"),
        ("chain_stall set on every read-out",
         "else if (mac_done && rdy_o)    chain_stall <= 1'b1;", "else if (mac_done)             chain_stall <= 1'b1;"),
        ("decision register 0x7E8 in the wrong order",
         "assign dec_info = {cmd_speed, cmd_group, conf_group, dec_rest, dec_group, dec_row};",
         "assign dec_info = {cmd_speed, cmd_group, conf_group, dec_group, dec_rest, dec_row};"),
        # v3 Phase 6 (D22): the hand command
        ("speed missing from 0x7E8",
         "assign dec_info = {cmd_speed, cmd_group, conf_group, dec_rest, dec_group, dec_row};",
         "assign dec_info = {8'd0, cmd_group, conf_group, dec_rest, dec_group, dec_row};"),
        ("command settings: start and switch swapped",
         ".cfg_cmd_start  (cfg_cmd_start),\n        .cfg_cmd_switch (cfg_cmd_switch),",
         ".cfg_cmd_start  (cfg_cmd_switch),\n        .cfg_cmd_switch (cfg_cmd_start),"),
    ]),
    # ... and on 2 and 3 chips (tb/test_chip_chain.py: arming, common start, places, chain stall)
    "top_chain": ("emg_top.v", "test_chip_chain.py", [
        ("a board runs without being armed",
         "wire               en_run = core_en & run;", "wire               en_run = run;"),
        ("each board starts on its own core_en (no common run)",
         "wire               en_run = core_en & run;", "wire               en_run = core_en;"),
        ("chain position register with head and tail swapped",
         "assign chain_pos = {is_head, is_tail, my_id};", "assign chain_pos = {is_tail, is_head, my_id};"),
    ]),
    "spi_slave": ("emg_spi_slave.v", "test_emg_top.py", [
        ("MISO pad driven while CS is high (would fight the other boards)",
         "assign mcu_miso_oe = ~mcu_cs_n;", "assign mcu_miso_oe = 1'b1;"),
        # v3 Phase 5d (D18): the raw frame, SPI 0x04
        ("raw frame: bytes of each sum in the wrong order",
         "(rsub == 2'd0) ? xr_q[23:16] : (rsub == 2'd1) ? xr_q[15:8] : xr_q[7:0]",
         "(rsub == 2'd0) ? xr_q[7:0] : (rsub == 2'd1) ? xr_q[15:8] : xr_q[23:16]"),
        ("raw frame: the next sum read one feature too late",
         "xr_raddr <= (ridx == 8'd4) ? 7'd0 : rfeat + 7'd1;",
         "xr_raddr <= (ridx == 8'd4) ? 7'd0 : rfeat;"),
        ("raw frame: strength sum loses its top bits",
         "rbyte = {3'd0, f_rest[20:16]};", "rbyte = 8'd0;"),
        ("raw frame: checksum not inverted when the frame changed",
         "else if (ridx == r_cks_idx) rbyte = dirty ? ~cks : cks;", "else if (ridx == r_cks_idx) rbyte = cks;"),
        ("raw frame: checksum counts the wrong bytes",
         "if (ridx < r_cks_idx) cks <= cks + rbyte;", "if (ridx < r_cks_idx && ridx != 8'd0) cks <= cks + rbyte;"),
    ]),
    "top_raw": ("emg_top.v", "test_emg_top.py", [
        ("raw sums kept from the wrong source (the 8-bit feature)",
         ".wdata ({1'b0, xr_data}),", ".wdata ({16'd0, xq_data}),"),
        # (the live strength sum instead of the published one is an equivalent change: the two differ only
        # while Stage 2 runs, and a read then gets an inverted checksum anyway)
        ("raw sums lose their lowest bit",
         ".wdata ({1'b0, xr_data}),", ".wdata ({1'b0, xr_data[22:1], 1'b0}),"),
    ]),
    "head_decide": ("emg_head_decide.v", "test_head_decide.py", [
        ("row shift ignored",
         "wire signed [XB-1:0] x      = x_ext <<< sh_cur;", "wire signed [XB-1:0] x      = x_ext;"),
        ("scores compared on 32 bits only",
         "(x > best)", "(x[WB-1:0] > best[WB-1:0])"),
        ("ties go to the higher row",
         "(x > best)", "(x >= best)"),
        ("row 0 does not restart the maximum",
         "(tot_idx == 4'd0) || (x > best)", "(x > best)"),
        ("scores compared as unsigned numbers",
         "reg  signed [XB-1:0] best;", "reg         [XB-1:0] best;"),
        ("strength gate fires at S = T_REST too",
         "(tot_val < $signed({1'b0, cfg_t_rest}))", "(tot_val <= $signed({1'b0, cfg_t_rest}))"),
        ("strength gate ignores its on/off setting",
         "wire       rest    = cfg_gate_en && (", "wire       rest    = 1'b1 && ("),
        ("the gate does not set the Rest group",
         "wire [2:0] grp_fin = rest ? cfg_rest_group : cfg_group[3*best_row +: 3];",
         "wire [2:0] grp_fin = cfg_group[3*best_row +: 3];"),
        ("confirm-M confirms one decision early",
         "run_nxt >= m_eff", "run_nxt + 4'd1 >= m_eff"),
        ("invalid read-outs decide and step confirm-M",
         "if (tot_valid && tot_last && in_valid) begin", "if (tot_valid && tot_last) begin"),
        # v3 Phase 6 (D22): the hand command and its speed
        ("switch counted from the output (lost while a group waits)",
         "(active == HOLD) ? cfg_cmd_start", "(cmd_group == HOLD) ? cfg_cmd_start"),
        ("a command one decision early",
         "pcnt_nxt > {1'b0, need}", "pcnt_nxt >= {1'b0, need}"),
        ("ramp not restarted on a change of command",
         "((cmd_nxt == cmd_group) ? r_up : cfg_spd_step)", "r_up"),
        ("speed saturates at 511 instead of 255",
         "(|s_sh[WB-1:8]) ? 8'd255", "(|s_sh[WB-1:9]) ? 8'd255"),
        ("a waiting group already counts as the moving one",
         "else if (go) active <= conf_nxt;", "else active <= conf_nxt;"),
        ("Rest does not stop the hand (a start after Rest counted as a switch)",
         "if (!is_cmd) active <= HOLD;", "if (!is_cmd) active <= active;"),
        ("PWM one cycle too long",
         "assign cmd_pwm = (pwm_cnt < cmd_speed);", "assign cmd_pwm = (pwm_cnt <= cmd_speed) && (cmd_speed != 8'd0);"),
    ]),
}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "lda_mac"
    src_name, test, muts = BLOCKS[name]
    src = (RTL / src_name).read_text()
    missed = []
    for i, (what, old, new) in enumerate(muts, 1):
        assert src.count(old) == 1, f"mutation '{what}': the code to replace occurs {src.count(old)} times"
        d = TB / "mut" / f"{name}_{i}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for f in RTL.glob("*.v"):
            shutil.copy(f, d / f.name)
        (d / src_name).write_text(src.replace(old, new))
        env = dict(os.environ, EMG_TRIALS="60")
        out = subprocess.run([sys.executable, str(TB / test), str(d)], cwd=RTL, env=env,
                             capture_output=True, text=True, timeout=900).stdout
        fails = [int(x) for x in re.findall(r"FAIL=(\d+)", out)]
        failed = any(f > 0 for f in fails) or not fails          # a failed run, or a build that never ran
        print(f"  {i}. {what:55s} {'CAUGHT' if failed else 'MISSED'}")
        if not failed:
            missed.append(what)
    shutil.rmtree(TB / "mut", ignore_errors=True)
    print("\nALL CAUGHT" if not missed else f"\nMISSED: {missed}")
    sys.exit(0 if not missed else 1)


if __name__ == "__main__":
    main()
