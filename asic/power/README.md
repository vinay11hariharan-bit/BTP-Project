# Switching activity on real EMG (Phase 6 power)

`emg_top_fors_s1_2s.saif`: the switching activity of one v3 chip (8 electrodes, the team's model, method C)
on FORS-EMG subject 1, trial 1 (public data), from 2.0 s to 4.0 s of EMG after arming: 0.5 s of rest and
1.5 s of gesture 1, past the warm-up, with the microcontroller silent (as in use). 40 decisions, all
bit-exact with the model.

Made with (from RTL_v3/):

    python3 tb/activity_v3.py tb/cases/fors_s1_t1.npz 2000 4000 activity.vcd
    python3 tb/vcd2saif.py activity.vcd ../asic/power/emg_top_fors_s1_2s.saif

Checks in the file: clk_sys 4.0 M toggles (1 MHz x 2 s), adc_convst 3,999 (one START per ms), adc_sclk 864,000
(216 bits per sample), dec_valid 80 (40 decisions), MCU pins 0. Memory contents (mem[addr][bit] of every
emg_tp_ram) are rebuilt from the write ports, since Icarus does not record memory arrays; every word is
listed, the ones never written in the window with 0 toggles. The other register arrays (filter y1s/y2s,
chain part, coef, row_tab, bank_chg) are recorded word by word (tb/dump_activity.v).

Used by asic/syn/genus_power.tcl:  SAIF=../power/emg_top_fors_s1_2s.saif genus -files genus_power.tcl ...

`emg_top_fors_s1_2s_memcg.saif` (16 Dec 2026): the same 2 s of the same recording, on the design with one clock
gate in front of each memory (DESIGN.md D20); used by the `*_memcg` runs (`innovus_pnr.tcl` reads it). Made with
the same two commands (output name `emg_top_fors_s1_2s_memcg.saif`); 40 decisions bit-exact. Clock edges reaching
each memory's storage in the 2 s (4,000,000 at the clock pin): weights, normalisation, biases 0; feature copies
and raw sums 3,200 each; feature banks about 10,400 each (bank 4 unused at N = 3); filter state and Mitchell
history 32,000 each (0.8 %).

`emg_top_fors_s1_2s_memcg_10MHz.saif` (17 Dec 2026): the 10 MHz worst case (`../README.md`). The same file as
`emg_top_fors_s1_2s_memcg.saif` played 10 times faster: the same toggle count on every net (TC, IG) in 0.2 s
instead of 2 s, and the time each net spends at 0, 1 and X (T0, T1, TX) divided by 10. Made with:

    python3 scale_saif.py emg_top_fors_s1_2s_memcg.saif emg_top_fors_s1_2s_memcg_10MHz.saif 10

Checks: duration 200,000,000 ns; T0 + T1 + TX equals the duration on every net; the toggle counts are the same
as in the 1 MHz file; clk_sys 20 M toggles per second (10 MHz), adc_sclk 4.32 M per second, dec_valid 400 per
second (200 decisions per second, one every 5 ms).

`emg_top_fors_s1_2s_cmd.saif` and `emg_top_fors_s1_2s_cmd_10MHz.saif` (to be made, D22, 19 Dec 2026): the same 2 s
of the same recording on the design with the hand command on the chip. `tb/test_chip_ninapro.py` now also writes the
command word 0x7E4 (start 4, switch 8, step 43, the speed shift from the slice's gesture strength) and checks the
hand command and speed against `golden_model.CommandState` on every decision, so the new registers and the PWM
counter switch as in use. Made with (from RTL_v3/, on the laptop, where the FORS-EMG case file is):

    python3 tb/activity_v3.py tb/cases/fors_s1_t1.npz 2000 4000 activity.vcd
    python3 tb/vcd2saif.py activity.vcd ../asic/power/emg_top_fors_s1_2s_cmd.saif
    python3 ../asic/power/scale_saif.py ../asic/power/emg_top_fors_s1_2s_cmd.saif ../asic/power/emg_top_fors_s1_2s_cmd_10MHz.saif 10

The older files stay for the numbers already in RESULTS.md; the runs after 19 Dec use the `_cmd` files.
