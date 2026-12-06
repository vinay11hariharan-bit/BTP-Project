"""
Mutation check: plant one bug at a time in a block, run its unit test, and require the test to FAIL.
A test that passes a planted bug would not catch that kind of mistake. Phase 2 (DESIGN.md).

    python3 tb/mutation_check.py lda_mac          (from RTL_v3/)

For each mutation: copy the block to tb/mut/<name>/, replace one exact piece of code (it must occur
exactly once), run the unit test on the copy with EMG_TRIALS=60, and print CAUGHT or MISSED.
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
