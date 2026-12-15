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
