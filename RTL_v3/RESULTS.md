# Chip v3: results for the paper

What the v3 chip achieves, as measured, with where each number comes from. `DESIGN.md` has the design
decisions and the full verification record; this file is the paper-facing summary. Every accuracy number
below is the chip's own integer arithmetic (golden model "target", which the RTL matches bit for bit), not a
float model on a PC. Status: **measured** = done; **pending** = planned phase.

## 1. The chip computes exactly the model (functional fidelity)

| Test | Data | Chips | Decisions compared | Mismatches | Status |
|---|---|---|---|---|---|
| Back end alone (Stage 3, chain, head) | synthetic, 13 classes | 1, 2, 3 (8 splits) | 320 | 0 | measured |
| Whole chip, ADS1299 model -> decision pins | synthetic | 1 | 8 | 0 | measured |
| Whole chip, chained | synthetic | 2 (8+4), 3 (4+4+4, 8+8+8, 8+2+2) | 40 | 0 | measured |
| Whole chip, chained, **real EMG** | NinaPro DB2, subject 1 | 2 (8+4), 3 (4+4+4) | 2 x 400 (+ 820 / 1,230 feature read-outs) | 0 | measured |
| Whole chip, **real EMG** | FORS-EMG, subject 6 trial 1 (12 gestures, no Rest row) | 1 (8), 2 (4+4) | 2 x 480 (+ 490 / 980 feature read-outs) | 0 | measured |
| FPGA bench (simulated): chips configured over SPI, ADS1299 emulators, real EMG | FORS-EMG s6 t1 (3 s), NinaPro s1 r3 (2 s) | 1 (8), 2 (4+4, 8+4), 3 (4+4+4) | 2 x 50 + 2 x 30 | 0 | measured |
| **FPGA hardware (PYNQ-Z2)**, real EMG, chips configured over SPI, 10 MHz and **1 MHz (real time)** | FORS-EMG s6 t1 (24.5 s, 12 gestures) | 1 (8), 2 (4+4) | 4 x 480 = 1,920 | 0 | measured on the board |
| **FPGA hardware, all 19 FORS-EMG subjects** (trial 1 slice, 24.5 s, 12 gestures, each subject's own calibrated model, share 0.9), 10 MHz | FORS-EMG | 1 (8), 2 (4+4) | 2 x 9,120 = **18,240** | **0** | measured on the board (19 of 19 PASS; groups 94.1 +/- 4.1 %, confirmed 91.5 +/- 4.3 % on these slices, identical on 1 and 2 chips) |
| **FPGA hardware, all 19 FORS-EMG subjects at 1 MHz (real time)** | FORS-EMG | 2 (4+4) | **9,120** | **0** | measured on the board (19 of 19 PASS; 24.5 s of EMG in 25.6 s each; same answers as at 10 MHz) |
| **FPGA hardware, all 40 NinaPro subjects** (rep. 3 slice, 20.5 s, 10 gestures + Rest, each subject's own model, share 0.8, gate D17) | NinaPro DB2 | 2 (8+4) and 3 (4+4+4) at 10 MHz; 3 (4+4+4) at **1 MHz real time** (20.5 s in 21.8 s) | 3 x 16,000 = **48,000** | **0** | measured on the board (40 of 40 PASS on every split and clock; repeated runs identical) |

In total **2,040 decisions and 3,520 feature read-outs on real EMG in RTL simulation, and 77,280 decisions on the FPGA hardware, 0 mismatches**: FORS-EMG, all 19 subjects on 1 chip and 2 chips at 10 MHz and on 2 chips at 1 MHz real time (27,360) plus subject 6 with share 0.8 (1,920); NinaPro, all 40 subjects on 2 and 3 chips at 10 MHz and on 3 chips at 1 MHz real time (48,000). Every subject's own calibrated model, every gesture, 1-3 chips, both clocks. Repeated runs (another 32,000 decisions) gave identical output.

The accuracy printed by the board on these slices is **not** the accuracy to quote; quote section 2 (every window of the full data, golden model = chip). The slices are chosen to exercise the chip, not to measure accuracy: the FORS-EMG slice (rest orientation, 2 s of each gesture) is easier than the full data (board: groups 94.1 +/- 4.1 % over 19 subjects, full data 90.7 %); the NinaPro slice is every gesture's first 1.5 s after 0.5 s of rest, i.e. almost only onsets, and is harder (board: groups 59.8 +/- 11.2 %, confirmed 49.1 +/- 11.6 % over 40 subjects; full data 73.3 %). For subject 1: whole test repetition 88.3 % groups, slice 68.5 %, slice gesture windows from 0.5 s after onset 81.5 %. The same electrodes split
over a different number of chips give **identical** decisions (NinaPro 8+4 = 4+4+4; FORS-EMG 8 = 4+4): the
split does not change the answer (exact integer sums). The FORS-EMG slice (24.5 s, 2 s of each gesture)
gives 77.5 % gestures / 90.8 % groups on the chips; the whole test trial gives 77.3 % / 88.7 %.

## 2. Accuracy of the chip (= the team's model, bit-exact)

### FORS-EMG (the team's main dataset): 19 subjects, leave one out, 12 gestures, 3 forearm orientations, 8 electrodes

| | 12 gestures | 6 groups (per window) | 6 groups (confirmed output) |
|---|---|---|---|
| New user, no calibration | 46.5 % +/- 5.4 | 70.6 % +/- 4.7 | 73.3 % +/- 4.8 |
| **After 1 calibration trial, all 3 orientations (36 recordings, 4.9 min of EMG), method C, share 0.9** | **78.6 % +/- 2.5** | **90.7 % +/- 1.4** | **92.8 % +/- 1.3** |
| After a short calibration: 1 trial, rest orientation only (12 recordings, 1.6 min), share 0.6 | 70.0 % +/- 3.5 | 86.1 % +/- 2.0 | 88.6 % +/- 2.0 |
| Short calibration, pronation only (1.6 min) | 68.0 % +/- 3.6 | 83.9 % +/- 2.4 | 86.3 % +/- 2.5 |
| Short calibration, supination only (1.6 min) | 68.7 % +/- 4.0 | 84.4 % +/- 3.0 | 86.8 % +/- 3.0 |
| Gain (full trial) | | +20.1 points, 19 of 19 subjects improve | |
| Gain (rest orientation only) | | +15.4 points, 19 of 19 subjects improve | |

+/- is the 95 % confidence interval over the 19 subjects (1.96 x standard error). The calibration trial is the
whole trial: 12 gestures x 3 forearm orientations x 8.1 s = 4.9 min of EMG (an earlier version of this file said
"~1.5 min", which was wrong). Calibrating on one orientation only (1.6 min, the user's natural arm position)
keeps most of the gain: 86.1 % groups, every subject still improves; the test always covers all 3 orientations.
The share (calibration weight) is chosen on the tuning trials in each case.

The team's slides (float/8-bit LDA study): 71.5 % -> 91.9 % groups, +20.1 [+15.5, +24.8], every person
improved. **The chip reproduces the study within about one point.** Source: `tb/fors_v3.py --summary`
(`--cal-orient rest|pronation|supination` for the short calibration).

### NinaPro DB2 (comparison with the literature): 40 subjects, leave one out, 10 gestures + Rest, 12 electrodes

| | No calibration | Method C, 1 repetition |
|---|---|---|
| Balanced accuracy (11 classes, every class equal) | 31.0 % +/- 2.2 | 55.9 % +/- 2.6 |
| Window accuracy | 44.9 % +/- 4.8 | 70.1 % +/- 3.3 |
| Group accuracy (6 + Rest, per window) | 50.9 % +/- 4.7 | 73.3 % +/- 3.0 |
| **Group accuracy, confirmed output, held** (the slides' "as it would ship" format; D17) | | **77.4 % +/- 2.9** |

Chance: 9.1 %. In the slides' format (groups, confirmed output, from 0.5 s into each gesture or rest) the
chip gives **77.4 %**, next to the slides' "as it would ship" 76.8-80.3 % (8 electrodes, confirm-3) and the
"about 80 % papers report". Cross-subject NinaPro is known to be hard; the slides' own LDA study gives 68.3 % for a new
user even with only 4 clean gestures. Source: `tb/make_case_v3.py --summary`.

### What the user experiences (confirmed output, NinaPro DB2, D17: gate on, confirm-4)

| Missed gestures | Gesture dropout to Rest | False activation during rest | Latency (median) |
|---|---|---|---|
| 0.12 % | 10.6 % | 13.9 % (19.2 % without the gate) | 469 ms from the labelled movement start |

The strength gate cuts unwanted movements by 28 % (the slides found "about a third" on GRABMyo / Effort /
TMR). Latency: the slides' estimate of the processing delay for 150 ms windows + confirm-4 is about 305 ms
(window half full ~75 ms, next decision ~25 ms, confirm-4 ~200 ms, filter ~5 ms); the measured 469 ms
counts from the dataset's movement-start label, so it also contains the user's own muscle activation
ramp. Source: `tb/make_case_v3.py --rest`.

### Latency, steadiness and the window (confirm sweep and window study, 13-14 Dec 2026)

**Definitions.** *Controller delay* (analytic, what the chip and its post-processing add): window/2 (the window
is half full of the new movement) + step/2 (average wait for the next decision) + 1 ms (compute) + the
decisions the post-processing waits for (M-1 steps for confirm-M, K//2 for a majority vote over K). Today
(150/50, confirm-4): 75 + 25 + 1 + 150 = **251 ms**. *Latency* (measured): labelled movement start
(NinaPro `restimulus`) -> first gesture group on the output. *Correct-group latency* (measured): movement start
-> first **correct** group. *Switches*: output changes per second while one gesture or rest is held (from 0.5 s).
All at the chip's output, 40 subjects LOSO, method C, gate on (D17).

**Confirm sweep** (`make_case_v3.py --rest --confirm-sweep`, 150/50):

| M | Latency | Correct-group latency | False activation | Held accuracy | Switches/s |
|---|---|---|---|---|---|
| 1 | 158 ms | 483 ms | 15.4 % | 75.0 % | 2.15 |
| 2 | 241 ms | 621 ms | 14.7 % | 75.9 % | 0.95 |
| 3 | 325 ms | 744 ms | 14.4 % | 76.6 % | 0.61 |
| **4 (D17)** | **469 ms** | **857 ms** | **13.9 %** | **77.4 %** | **0.39** |
| 6 | 722 ms | 1,055 ms | 14.8 % | 77.3 % | 0.26 |

Gate off: 34-105 ms faster, false activation 19.2-20.7 %. Without confirmation the output changes 2.15 times a
second while the user holds one gesture: the classifier's errors are scattered single windows (a window that
straddles a change in effort, a burst of noise, or a pattern between two gestures); confirm-4 cuts this 5.5x.

**Window study** (`make_case_v3.py --window-study`, NinaPro; `fors_v3.py --window-study`, FORS-EMG share 0.9).
Window B x N and step B are chip settings (registers 0x7F5, 0x7F6), so every row runs on the chip unchanged.
Selected rows (full tables: `window_study_v3.json`, `tb/fors_window_study_v3.json`):

| Window / step | Post | Ctrl delay | NinaPro held | False act. | Switches/s | Correct-grp lat. | FORS confirmed | FORS sw/s |
|---|---|---|---|---|---|---|---|---|
| 100 / 25 | M1 | 64 ms | 73.5 % | 17.3 % | 4.20 | 381 ms | 90.2 % | 1.97 |
| 100 / 25 | M4 | 138 ms | 75.6 % | 15.9 % | 0.84 | 651 ms | 92.1 % | 0.29 |
| 100 / 25 | M6 | 188 ms | 76.8 % | 14.7 % | 0.40 | 819 ms | 92.9 % | 0.13 |
| 100 / 50 | M3 | 176 ms | 75.2 % | 16.7 % | 0.53 | 749 ms | 92.5 % | 0.18 |
| 120 / 30 | M6 | 226 ms | 77.1 % | 14.6 % | 0.36 | 875 ms | 92.9 % | 0.12 |
| **150 / 50** | **M4** | **251 ms** | **77.4 %** | **13.9 %** | **0.39** | **857 ms** | **92.8 %** | **0.13** |
| 150 / 50 | vote7 | 251 ms | 77.1 % | 13.8 % | 0.52 | 797 ms | 92.6 % | 0.19 |
| 200 / 50 | M4 | 276 ms | 76.7 % | 14.7 % | 0.44 | 840 ms | 92.9 % | 0.15 |
| 300 / 75 | M3 | 338 ms | 77.3 % | 13.7 % | 0.42 | 881 ms | 93.2 % | 0.13 |
| 300 / 100 | M4 | 501 ms | 77.3 % | 14.4 % | 0.28 | 1,100 ms | 94.1 % | 0.10 |

Per-window accuracy (no post-processing), groups: NinaPro 71.0 % (100/25) - 72.2 % (150/50) - 73.1 % (300/100);
FORS-EMG 90.2 % - 90.7 % - 92.0 %; gestures on FORS-EMG 77.3 % - 78.6 % - 81.3 %.

**Rule fixed before the run** (NinaPro, relative to today): held accuracy >= 76.4 %, false activation <= 14.4 %,
switches <= 0.44/s; then the lowest correct-group latency. Result: **150/50 with confirm-4 (today)**, 857 ms; next
300/75 M3 (881 ms), 300/100 vote5 (927 ms). D16 and D17 stand; no chip or model change.

**What limits a shorter window.**

1. A floor that is not in the chip: even with the shortest controller delay of the study (100/25, M1, 64 ms)
   the correct group appears a median **381 ms** after the labelled movement start. The first few hundred
   ms of a movement do not look like the held gesture (the muscles are still ramping and changing pattern), and the
   classifier is trained on the gesture. The chip's compute is 1 ms of this.
2. Shorter windows are noisier. Raw accuracy falls only 1.2-2.2 points (NinaPro) and 0.5 points (FORS-EMG) from 150 to
   100 ms, but the output switches twice as often (4.20 vs 2.15/s at M1). To be as steady as today it needs
   confirm-6, and the extra confirmation uses up the gain: 100/25 M6 is 38 ms faster to the correct group, with
   0.8 points more false activation (14.7 %, just outside the rule) and 0.6 points less held accuracy. These
   differences are smaller than the spread between users (false activation +/- 2.4).
3. Longer windows help FORS-EMG accuracy (+1.3 points of groups at 300 ms) and steadiness, but on NinaPro they
   add little and are slower.

**Majority vote vs confirm-M.** At the same controller delay a vote over K reaches the correct group sooner
(150/50 vote7: 797 vs 857 ms) with the same false activation, but switches more (0.52 vs 0.39/s on NinaPro,
0.19 vs 0.13/s on FORS-EMG), so it fails the steadiness limit. Confirm-M stays (no change to `emg_head_decide`).

**Literature.** Smith, Hargrove, Lock & Kuiken (IEEE TNSRE 19(2):186-192, 2011) found the best window for
pattern-recognition control at 150-250 ms; Englehart & Hudgins (IEEE TBME 50(7):848-854, 2003) used windows up to
256 ms with majority voting. Farrell & Weir (IEEE TNSRE 15(1):111-118, 2007) put the optimal *controller delay*
at 100-125 ms, where the delay is about half the window plus processing. So window and delay ranges are
compatible: a 150 ms window gives 75 ms + 25 ms + 1 ms = 101 ms (our M1 row). Confirm-4 adds 150 ms on top,
the price of the steadiness and lower false activation chosen in D17. The slides estimate ~305 ms of processing
delay for 150 ms + confirm-4 (counting the confirmation as 4 decisions); the analytic 251 ms counts the 3 waits.

## 2b. Calibration on the microcontroller (Phase 5d, DESIGN.md D18, D19)

The chips classify on their own; the microcontroller calibrates. During a session it reads every chip's
**raw frame** (SPI 0x04: the 40 window sums before the 8-bit scaling and the strength sum, 126 bytes per
chip, 4 ms of every 50 ms) and runs method C in firmware (`mcu_fw/calib.c`, portable C, no dynamic memory).

| Check | Result |
|---|---|
| Raw frames = golden window sums (RTL, real EMG) | 295 raw frames on 2 and 3 chips (FORS-EMG 4+4, NinaPro 4+4+4) = ChipRef bit for bit, all checksums good; a read across a new read-out or during Stage 2 is flagged (inverted checksum) |
| Firmware = Python pipeline (FORS-EMG, every subject) | **19 of 19 subjects: identical settings** (every normalisation word, weight, bias, row, T_REST, on every chip of splits 8 and 4+4), full trial (4.9 min) and short calibration (1.6 min) |
| Firmware = Python pipeline (NinaPro, every subject) | **40 of 40 subjects: identical settings**, T_REST included (splits 8+4 and 4+4+4); 1,977-2,519 calibration windows, 355-453 KB stored, ~0.36 M double operations, ~0.6 s at 48 MHz (estimate) |
| **Firmware = Python pipeline, all 59 subjects** | **59 of 59 identical** (FORS-EMG 19, NinaPro 40), reproduced on a second machine (laptop) for FORS-EMG |
| Calibration in the loop, FPGA bench (simulation) | chips -> raw frames over SPI (90, 0 lost) -> firmware -> settings identical to the Python pipeline's -> test decisions 20 of 20 bit-exact |
| **Calibration in the loop, PYNQ-Z2 hardware, real time (1 MHz)** | **PASS on 1 chip (8) and 2 chips (4+4)**, FORS-EMG subject 6: 97.5 s of calibration EMG through the chips, all 1,949 raw frames read over SPI (0 lost), 1,674 labelled windows; the C firmware (run on the PYNQ's ARM) wrote settings identical to the Python pipeline's; the test recording then gave 480 of 480 decisions bit-exact (groups 95.9 %, confirmed 91.7 % on that slice). A calibration session takes 99 s: the 97.5 s of prompts, then ~1.7 s for the firmware and writing the chips |

**MCU budget** (reference MCU Ambiq Apollo3 Blue: Cortex-M4F, ~6 uA/MHz vendor figure, 384 KB SRAM, 1 MB flash):

| | 8 electrodes (1 chip) | 12 (2 chips) | 24 (3 chips) |
|---|---|---|---|
| Calibration pack, general model (flash) | 17 KB | 35 KB | 125 KB |
| Working RAM (`cal_state`) | 33 KB | 61 KB | 191 KB |
| Window store, per window | 124 B | 184 B | 364 B |
| Window store, FORS-EMG 1.6 min / 4.9 min | 221 KB / 663 KB | | |
| Code | 7 KB | 7 KB | 7 KB |
| Double-precision operations | ~0.15 M (8 electrodes) | | |
| Time at 48 MHz (estimate, software doubles) | ~0.25 s (1.6 min) to ~0.4 s (4.9 min) | | |
| Writing the model to a chip | ~0.13 s (551 SPI writes) | | |

The time is an estimate (60 cycles per software double operation assumed); it is to be measured on an
Apollo3 board. The 4.9-min store exceeds the SRAM and goes to flash; the 1.6-min calibration fits in SRAM.

## 3. Timing and throughput

| Quantity | Value | Status |
|---|---|---|
| Clock | one clock, 1 MHz | measured (simulation and FPGA) |
| Real time on the FPGA | 24.5 s of EMG classified in 25.6 s at 1 MHz (the extra 1.1 s is the host's SPI configuration before arming), 480 decisions bit-exact | measured (PYNQ-Z2) |
| ADS1299 read finished after START | 943 us of the 1 ms sample period (57 us spare); works down to an ADS1299 clock 11 % slow (datasheet internal clock: +-2.5 %) | measured |
| Decision compute after the window's last sample | ~1.03 ms (Stage 2 42 + Stage 3 534 + chain ~453 cycles, 13 rows, 3 chips) | measured |
| Decisions | every 50 ms (150 ms windows) | design |
| Classifier duty cycle | ~2 % (1.03 ms per 50 ms) | measured |
| Board-chain traffic | 448 bits per decision (14 words x 32), **independent of the number of electrodes** | design |

## 4. Scalability

| Quantity | Value |
|---|---|
| Electrodes | 1-8 per chip, 1-3 chips (up to 24), chips identical, place found from the wiring |
| Classes | 1-13 rows (12 gestures + Rest), a setting |
| What changes per chip with more electrodes | nothing: each chip holds only its own electrodes' weights (<= 520 bytes) |
| Accuracy cost of splitting | none (bit-identical decisions for any split) |

## 5. Robustness and verification

| Item | Value |
|---|---|
| Regression | 47 chip runs + 8 back-end groups, all pass (laptop and here) |
| Negative control on the FPGA hardware | one bias broken on the head: 457 of 480 decisions differ on 1 and on 2 chips |
| Negative control on the FPGA bench (simulation) | one bias broken on the head: 20 of 20 decisions differ (splits 8 and 4+4); the comparison is not blind |
| Planted bugs (mutation testing) | 60 of 60 caught: Stage 3 8, board chain 9, head decision 10, ADS1299 link 7, settings 9, chip wiring 6, MCU link 1, chain wiring 3, raw read-out for calibration 7 (Phase 5d) |
| ADS1299 datasheet rules | checked on every SPI edge in simulation; none broken |
| Faults reported | dead electrode, lead-off, lost sample, bad ADS1299 header, settings out of range, chain stall |

## 6. Cost (area, power, energy per decision)

| Quantity | Status |
|---|---|
| FPGA utilisation per chip (LUT, FF, BRAM, DSP) | measured (Phase 5b), table below |
| ASIC area (synthesis, SkyWater 130 nm) | measured (Phase 6, first run), table below |
| ASIC power and energy per decision | first estimate (no switching activity yet), below; final numbers need simulated activity on real EMG and clock gating |
| Comparison with published EMG classifier chips | table below ("Comparison with published chips"); Wei et al. cells still to check against the papers |

**19 Dec 2026 (D22, the hand command on the chip):** `emg_head_decide` gained the hand command (38 flip-flops, a
32-bit shifter, an 8-bit adder, small comparators), `emg_cfg_regs` the 21-bit register 0x7E4, and the chip 4 pins
(`cmd_group[2:0]`, `cmd_pwm`). Every ASIC number below (area, power, place and route, LEC, sky130 and TSMC 65 nm)
was made BEFORE this change and must be re-run on the lab server with a new activity file
(`asic/power/README.md`). The FPGA numbers too (`fpga_v3/build.tcl`; the bench leaves the new pins unconnected,
so Vivado may remove the logic: the FPGA figure would then not include it).

### ASIC synthesis, first run (Phase 6: Cadence Genus 23.17, SkyWater 130 nm `sky130_fd_sc_hd`, typical corner 1.8 V 25 C, 1 MHz, 15 Dec 2026)

One chip (`emg_top`, 8 electrodes), every memory built from flip-flops, no clock gating, before place and
route (`asic/syn`). Timing met with 398.7 ns of slack in the 1,000 ns period (the worst path is an
input-to-output pass-through with 30 % of the period reserved on each side).

| Block | Cells | Area (um2) | Share |
|---|---|---|---|
| **Whole chip** | **32,500 (14,824 sequential, 17,676 combinational)** | **521,425** | 100 % |
| Settings and model memories (`u_cfg`): weights 134,585, normalisation 38,680, biases 13,865 | 12,355 | 206,877 | 39.7 % |
| Filter (`u_filt`), of which its state memory 73,435 | 7,186 | 106,090 | 20.3 % |
| Stage 1 (`u_accum`), of which the 4 banks 70,292 | 4,576 | 79,681 | 15.3 % |
| Raw sums for calibration (`u_xr`) | 1,679 | 29,724 | 5.7 % |
| ADS1299 link (`u_adc`) | 1,489 | 26,682 | 5.1 % |
| Feature copies (`u_xq`, `u_xq_mac`) | 1,350 | 21,436 | 4.1 % |
| Board chain (`u_link`) | 1,047 | 19,774 | 3.8 % |
| MCU link, Stage 2, Stage 3, head, control, reset | 2,730 | 30,451 | 5.8 % |

The memories (all `emg_tp_ram` instances) are **384,882 um2, 73.8 % of the chip**; the classifier's logic
(Stage 3, chain, head) is 30,856 um2 (5.9 %), 34.4 % with its weights and biases. Yosys with the same library
gave 604,345 um2, so Genus is 14 % smaller.

**Power, first estimate** (Genus default switching activity, ideal clock): 798 uW, 99.98 % of it dynamic
(leakage 0.19 uW). 87 % is internal power of the registers: about 45 fJ per flip-flop per clock edge, i.e. the
clock reaching all 14,824 flip-flops every microsecond, although most of them (the memories) change only a
few times per 50 ms. Clock gating removes most of this and is the next run; the final power uses the switching
activity of a simulation on real EMG. As it stands: 798 uW x 50 ms = 40 uJ per decision.

**Second run, clock gating on** (`CLOCK_GATING 1`, otherwise the same): Genus inserted 897 integrated
clock-gating cells covering 14,733 of the 14,824 flip-flops (99.4 %; average toggle saving 96.8 %). Of the 91
ungated, 58 have an enable that is always on (counters, synchronisers) and 31 are in registers too narrow to
gate.

| | No clock gating | Clock gating |
|---|---|---|
| Cell area | 521,425 um2 | **441,049 um2** (−15.4 %: enable flip-flops become plain ones) |
| Cells | 32,500 | 32,146 (15,721 sequential incl. the 897 gating cells, 16,425 combinational) |
| Power, default activity | 798 uW | **126 uW** (6.3x less): registers 38.3, logic 48.7, clock gating and clock net 39.1; leakage 0.18 |
| Energy per decision (x 50 ms) | 40 uJ | 6.3 uJ |

Still Genus's default switching activity and an ideal clock (no clock tree yet), so 126 uW is not the final
figure.

**Power with real switching activity** (16 Dec 2026). One chip simulated on FORS-EMG subject 1, trial 1 (public
data), 2.0 s after arming: 0.5 s of rest and 1.5 s of gesture 1, past the warm-up, the microcontroller silent as in
use; 40 decisions, all bit-exact with the model (`RTL_v3/tb/activity_v3.py`, `vcd2saif.py`,
`asic/power/emg_top_fors_s1_2s.saif`). Genus 23 (Joules engine) read it onto the clock-gated netlist: pins
100 % and flip-flops 99.95 % annotated (14,918 of 14,924); the 897 clock-gating cells, which exist only after
synthesis, get their activity by propagation.

| | Default activity | **Real activity (FORS-EMG)** |
|---|---|---|
| Total power | 126.1 uW | **56.6 uW** |
| Registers / logic / clock | 38.3 / 48.7 / 39.1 uW | 8.2 / 12.2 / **36.2 uW (64 %)** |
| Leakage | 0.18 uW | 0.18 uW |
| **Energy per decision** (x 50 ms) | 6.3 uJ | **2.8 uJ** |

| Block | Power (uW) | Share |
|---|---|---|
| Settings and model memories (`u_cfg`), almost all clock | 16.85 | 29.8 % |
| Filter (`u_filt`) | 14.81 | 26.2 % |
| ADS1299 link (`u_adc`) | 3.88 | 6.9 % |
| Stage 1 (`u_accum`) | 2.47 | 4.4 % |
| Feature copies and raw sums (`u_xq`, `u_xq_mac`, `u_xr`) | 3.37 | 6.0 % |
| MCU link (`u_mcu`) | 1.15 | 2.0 % |
| Classifier: Stage 3, chain, head (`u_mac`, `u_link`, `u_head`) | 1.77 | 3.1 % |
| Stage 2, control, reset | 1.08 | 1.9 % |
| Top level (clock net and gating cells outside the blocks) | 11.21 | 19.8 % |

The listing of every memory word changed the total by 0.02 uW (first read: 56.57 uW with 44 % of the array bits
annotated), so the figure is stable. **Where the power goes: the clock.** Each of the 897 clock-gating cells
still sees every clock edge (about 27 nW each); about 520 of them sit on the weight memory, which is written only
at calibration. One gate in front of the whole configuration memory would stop them while the chip runs
(estimated -14 uW). Still before place and route: an ideal clock, no clock tree and no wires.

### Place and route (Phase 6: Cadence Innovus 23.17, SkyWater 130 nm, 16 Dec 2026)

`asic/pnr/innovus_pnr.tcl` on the clock-gated Genus netlist: square floorplan at 60 % utilisation, power ring
(met4/met5), met4 stripes every 80 um, met1 rails, well taps every 13.8 um, placement, clock tree
(`clock_opt_design`), routing with antenna diodes, hold fixing with 50 ps margin, fillers. Setup checked at the
slow corner (1.60 V, 100 C), hold and power at the typical corner (1.80 V, 25 C); wire parasitics from the
technology LEF (sky130 has no Cadence extraction file). Power with the real FORS-EMG activity (`asic/power`).

| Quantity (the EE671 Assignment 4 table) | Value |
|---|---|
| Clock frequency | 1 MHz |
| Worst setup slack (slow corner) | +398.44 ns (register to register +944.14 ns: the longest path is about 55 ns) |
| Worst hold slack (typical corner) | +0.049 ns, 0 violating paths |
| DRC / antenna | 0 / 0 violations |
| Cell area | **483,304 um2** (36,388 instances, density 68.0 %) |
| Core / die | 858 x 857 um (0.735 mm2) / 899 x 897 um (**0.806 mm2**) |
| Power, sequential | 8.51 uW |
| Power, combinational | 26.83 uW |
| Power, clock (clock tree and gating cells / flip-flop clock pins) | 38.60 / 24.80 uW |
| Total internal / switching / leakage | 55.88 / 42.66 / 0.20 uW |
| **Total power** | **98.7 uW** |
| **Energy per decision** (x 50 ms) | **4.9 uJ** |

Activity annotation in Innovus: inputs 100 %, flip-flop outputs 93 % (14,733 of 15,821, the rest the 897
clock-gating cells, whose outputs are propagated). Against Genus (56.6 uW, ideal clock, no wires) the registers
are unchanged (8.2 -> 8.5 uW); the increase is the real clock tree, which carries the clock to 897 gating cells
over 0.86 mm, and the wires (combinational 12.2 -> 26.8 uW). The clock is 64 % of the post-layout power.

Connectivity: every signal net is connected. The checks list only the ground and power nets at the cells' body
pins (VNB, VPB: 56,300 = 2 per logic cell, and one short VGND stub per cell, 27,910): sky130 cells connect their
bodies through the wells and the 19,845 well-tap cells, not through metal, so Innovus cannot trace them. No other
problem: `grep "unconnected terminal" connectivity_power.rpt | grep -v "/VNB;\|/VPB;"` is empty.

**The routed netlist computes exactly what the model computes** (gate-level simulation, 16 Dec 2026).
`RTL_v3/tb/gate_level_v3.py` runs the Phase 4 real-EMG test on the Innovus netlist (`emg_top_pnr.v`, 36,388
SkyWater cells, clock gating, clock tree, hold buffers, antenna diodes) with the sky130 cell models (FUNCTIONAL,
1 ns clock-to-output on every flip-flop and latch): the microcontroller model configures the chip over SPI, then
0.9 s of FORS-EMG subject 1: **18 feature read-outs, 8 decisions and 17 raw frames (SPI 0x04), all bit-exact with
the golden model** (ChipRef, chain_decide = processor_predict, ConfirmState; all checksums good). The filter's
shared multiplier did about 120,000 multiplications on real EMG in this run. 24 minutes of simulation (Icarus).

**The routed netlist is logically identical to the RTL** (formal equivalence, Cadence Conformal LEC 24.10, 16 Dec
2026; `asic/lec/lec_rtl_vs_pnr.do`). Golden = the 15 RTL files, revised = the Innovus netlist `emg_top_pnr.v`.
Verdict **PASS**: all 15 inputs, 18 outputs and 14,824 flip-flops mapped one to one; **14,824 flip-flops and
18 outputs equivalent, 0 non-equivalent, 0 aborted, 0 not compared**; "Incomplete verification: 0".
The first compare left 12 points aborted, all in the filter's shared 16 x 24 multiplier (`u_filt/mult_117`):
the abort analysis cut it into 251 internal points and proved every one equivalent (27 minutes CPU in all).
29 further registers that synthesis merged as duplicates were proven equivalent to the ones kept (24 + 5).
Not compared, and why that is correct: 82 RTL registers drive nothing (synthesis removed them; unreachable),
3 RTL registers were merged or constant; in the netlist, 897 latches are the latches inside Genus's clock gates
(modelled by `set flatten model -gated_clock`) and 12 black boxes are the antenna diodes (no logic).
Two independent checks therefore agree: the gate-level simulation on real EMG above and this proof over all inputs.
A second run of the same dofile gave the same result (`lec_verification.rpt`: compare results PASS, incomplete
verification 0).

### Flow check at 45 nm (Cadence GPDK045, 16 Dec 2026): NOT for the paper

GPDK045 is Cadence's generic 45 nm teaching kit (`gsclib045`, 1.2 V), shipped with Innovus. It is not a foundry
process: its cell sizes and leakage do not represent any real 45 nm technology, so its area and power must not be
quoted or compared with the SkyWater numbers. The run only shows that the flow (`LIBRARY=gpdk045` in
`asic/syn/config.tcl` and `innovus_pnr.tcl`) carries over to another library unchanged: Genus and Innovus
completed, setup and hold met (hold +0.006 ns, 0 violating paths), 1 DRC violation left unfixed.
The smaller-node point is the TSMC 65 nm GP run below.

### One clock gate in front of each memory (DESIGN.md D20, 16 Dec 2026)

The power analysis showed where the power goes: the clock (64 % in Genus). About 740 of Genus's 897 per-word
clock gates sit on memories that are written rarely (the 520 weight words only at calibration), yet each still
saw every clock edge. Each memory (`emg_tp_ram`) now clocks its storage through one more gate (`emg_clk_gate`)
that opens only in the cycles it is written: the sky130 gating cell in the ASIC, a latch and an AND in
simulation, no gate on the FPGA (`EMG_FPGA`). The writes were already conditioned on the same enable, so no
result can change; checked with the gate in:

| Check | Result |
|---|---|
| Front-end regression (blocks, whole chip, ADS1299 datasheet rules, 2 and 3 chips) | 47 runs pass, the 2 must-fail runs fail, 6 mutation groups all caught |
| FORS-EMG subject 6, 2 chips (4+4) and 3 chips (3+3+2), 24.7 s each | bit-exact: 980 / 1,470 feature read-outs, 480 decisions, 978 / 1,468 raw frames |
| FPGA bench in simulation (no gate), FORS-EMG subject 6, 1 and 2 chips | 50 of 50 decisions, 0 mismatches |
| Real-EMG activity, 2 s (`asic/power/emg_top_fors_s1_2s_memcg.saif`) | 40 decisions bit-exact; clock edges reaching the storage in 2 s: weights, normalisation, biases 0 (of 4,000,000), feature copies 3,200, filter state 32,000 |

**ASIC result** (same flow, same library, same real-EMG recording; runs `sky130_typ_1MHz_cg1_memcg`):

| | Before (Genus clock gating only) | **After (+ 12 memory clock gates)** |
|---|---|---|
| Genus: cell area | 441,049 um2 | 441,259 um2 (+210: the 12 gating cells) |
| Genus: power, real activity (registers / logic / clock) | 56.6 uW (8.2 / 12.2 / 36.2) | **28.1 uW** (8.1 / 12.2 / **7.8**) |
| Innovus: DRC / antenna | 0 / 0 | 0 / 0 |
| Innovus: core area (die) | 0.735 mm2 (0.806 mm2) | 0.735 mm2, unchanged (logic cells 65.8 % of the core) |
| Innovus: worst setup slack (slow corner) / hold slack | +398.44 / +0.049 ns | +398.28 / +0.049 ns, 0 violating paths |
| Innovus: cell area (instances) | 483,304 um2 (36,388) | 484,034 um2 (36,511), +0.15 % |
| Innovus: clock tree and gates / flip-flop clock pins | 38.60 / 24.80 uW | **12.24 / 4.90 uW** |
| Innovus: sequential / combinational / leakage | 8.51 / 26.83 / 0.20 uW | 8.53 / 27.40 / 0.20 uW |
| **Innovus: total power** | 98.7 uW | **53.1 uW (-46 %)** |
| **Energy per decision** (x 50 ms) | 4.9 uJ | **2.65 uJ** |
| Conformal LEC, RTL vs routed netlist | PASS | PASS (0 non-equivalent, 0 aborts, incomplete verification 0) |
| Gate-level simulation of the routed netlist, 0.9 s of FORS-EMG subject 1 (sky130 cell models) | bit-exact | bit-exact: 18 feature read-outs, 8 decisions, 17 raw frames (16 min) |

Only the clock changed: registers, logic and leakage are the same within 2 %. The clock power after layout fell
from 63.4 to 17.1 uW: the clock tree no longer carries every edge to the ~740 per-word gates and their flip-flops
on rarely written memories. Cost: 12 cells, 0.15 % of the area, no timing change. In Genus the filter is now the
largest block (14.6 of 28.1 uW, its arithmetic on every sample), the configuration memory almost nothing.
These are the chip's final figures for the paper (SkyWater 130 nm, typical corner, 1 MHz, real EMG).

### The 10 MHz worst case (Prof. Somappa's request: 10x the clock for worst-case area and power, 17 Dec 2026)

The same chip clocked at 10 MHz instead of 1 MHz, with the same 2 s of real FORS-EMG played 10 times faster
(`asic/power/emg_top_fors_s1_2s_memcg_10MHz.saif`, made by `asic/power/scale_saif.py`: the same toggles on every
net in 0.2 s). One decision every 5 ms instead of 50 ms. This is how the FPGA bench runs by default. Runs
`sky130_typ_10MHz_cg1_memcg` (Genus and Innovus with `CLOCK_MHZ=10`: a 100 ns clock, input and output delays
30 % of it), same library and corners as the 1 MHz run.

| | 1 MHz (the chip's clock) | **10 MHz (worst case)** | Ratio |
|---|---|---|---|
| Genus: cell area | 441,259 um2 | **441,252 um2** | 1.00 |
| Genus: worst slack | +398.7 ns of 1,000 (input-to-output pass-through) | +38.7 ns of 100 (the same pass-through, 1.3 ns) | |
| Genus: power, real activity (registers / logic / clock) | 28.1 uW (8.1 / 12.2 / 7.8) | **279.6 uW** (80.0 / 121.8 / 77.7) | 9.95 |
| Innovus: cell area (instances) | 484,034 um2 (36,511) | **482,964 um2** (36,328) | 1.00 (-0.2 %) |
| Innovus: setup slack, slow corner: all / register to register | +398.28 / +944 ns | **+37.97 / +43.17 ns**, 0 violating paths (longest register path about 57 ns) | |
| Innovus: hold slack | +0.049 ns | +0.048 ns, 0 violating paths | |
| Innovus: DRC / antenna | 0 / 0 | 0 / 0 after `ecoRoute -fix_drc` (the run ended with 1 short on li1 between a wire and a filler cell; the repair is now in `innovus_pnr.tcl`) | |
| Innovus: power (internal / switching / leakage) | 53.1 uW | **519.7 uW** (265.7 / 253.8 / 0.2) | 9.79 |
| Innovus: sequential / combinational / clock tree / flip-flop clock pins | | 78.9 / 263.0 / 129.1 / 48.7 uW | |
| **Energy per decision** | 53.1 uW x 50 ms = **2.65 uJ** | 519.7 uW x 5 ms = **2.60 uJ** | 0.98 |
| Conformal LEC, RTL vs routed netlist | PASS | **PASS** (18 Dec 2026: non-standard modelling 0, incomplete verification 0, user modification 0, design ambiguity 0; the one recommended clock-domain-crossing check is the clock-gate outputs seen as clocks, as in the TSMC runs) | |

What it shows: the area is the same (the longest path, about 57 ns at the slow corner, fits the 100 ns clock, so
no cell had to be made bigger); the power grows with the clock (about 10x, all dynamic; leakage 0.2 uW either
way); the energy per decision does not change. The chip needs only 1 MHz in use (it samples the ADS1299 at 1 kSPS); at the
slow corner it would still meet timing up to about 17 MHz (1 / 57 ns), ignoring the input and output budgets.

**FPGA power (Vivado report_power, PYNQ-Z2 build with 3 chips, `fpga_v3/power.tcl`).** Vivado's default activity
for the internal nets (no simulation file; confidence "Medium"), so a rough number:

| | 1 MHz | 10 MHz |
|---|---|---|
| Whole programmable logic (3 chips + AXI bench) | about 1 mW | 13 mW (clocks 3, logic 3, signals 4, block RAM 3) |
| One chip (`u_bench/brd[k].u_chip`) | under 1 mW (below the report's print limit) | 3 mW |
| Zynq processor (PS7: ARM, DDR) | 1,524 mW | 1,524 mW |
| Device static (whole XC7Z020) | 149 mW | 150 mW |

On the FPGA the chip logic is under 1 % of the board's power; the processor dominates. One chip at 10 MHz is
about 3 mW on the FPGA against 0.52 mW in the sky130 layout (about 6x less), with different activity models.

### TSMC 65 nm GP (17 Dec 2026)

The same design and flow in TSMC 65 nm GP (`tcbn65gplus`, standard-Vt cells, 6 metal layers): synthesis and
power at the typical corner (1.0 V, 25 C), setup at the slow corner (0.9 V, 125 C), hold at typical; wires from
the kit's capacitance tables (typical, worst RC); memory clock gates `CKLNQD1`; 1 MHz; power with the same 2 s of
real FORS-EMG (`emg_top_fors_s1_2s_memcg.saif`). Run `tsmc65_typ_1MHz_cg1_memcg`. The libraries, netlists and
reports stay on the lab server (TSMC NDA); only these summary numbers leave it.

| | SkyWater 130 nm (1.8 V) | **TSMC 65 nm GP (1.0 V)** | 65 / 130 |
|---|---|---|---|
| Genus: cell area (cells) | 441,259 um2 (32,500) | **151,073 um2** (31,368) | 0.34 |
| Genus: worst slack | +398.7 ns (input-to-output pass-through) | +398.9 ns (the same path) | |
| Genus: power, real activity | 28.1 uW (leakage 0.2) | 815.6 uW: **leakage 808.0**, dynamic 7.6 | 29 |
| Innovus: cell area (instances) | 484,034 um2 (36,511) | **181,457 um2** (37,426) | 0.37 |
| Innovus: core / die | 0.735 / 0.806 mm2 | **0.252 / 0.294 mm2** (251,801 / 293,545 um2) | 0.34 / 0.36 |
| Innovus: setup slack, slow corner: all / register to register | +398.28 / +944 ns | **+398.74 / +974.40 ns**, 0 violating paths (longest register path about 26 ns) | |
| Innovus: hold slack | +0.049 ns | +0.043 ns, 0 violating paths | |
| Innovus: DRC / antenna | 0 / 0 | **0 / 0** | |
| Innovus: dynamic power (internal + switching) | 52.9 uW | **16.7 uW** (10.9 + 5.8) | 0.32 |
| Innovus: leakage | 0.2 uW | **1,103.6 uW** (flip-flops 577.8, logic 492.3, clock 33.5) | about 5,500 |
| **Innovus: total power** | **53.1 uW** | **1,120.3 uW** | 21 |
| Energy per decision (x 50 ms) | 2.65 uJ | 56.0 uJ (dynamic alone 0.84 uJ) | 21 |
| Conformal LEC, RTL vs routed netlist | PASS | **PASS** (14,824 flip-flops mapped one to one; 0 non-equivalent, incomplete verification 0) | |

What it shows:
* **Area and switching scale as expected.** Cells are 2.7x smaller and the dynamic power 3.2x lower, about what
  the supply alone gives (1.8 V to 1.0 V is 3.2x in V^2). Timing has even more margin (longest register path
  about 26 ns of 1,000).
* **GP leaks.** TSMC's GP ("general purpose") process is built for speed: its standard-Vt transistors leak
  about 30 nW per cell at 25 C. With 37,000 cells, 14,824 of them flip-flops (11,496 hold the memories), leakage is
  1.1 mW, 98.5 % of the power. At a 1 MHz clock almost nothing switches, so leakage decides everything.
  SkyWater 130 nm leaks 5,500x less. Clock gating, which saved 46 % in sky130, cannot help with leakage.
* **Kept as the comparison.** The main 65 nm row is the high-Vt run below. TSMC 65 nm LP, what [W21] used, is not
  on the server.

### TSMC 65 nm GP, high-Vt cells (17 Dec 2026): the main 65 nm row

The same run with the high-Vt kit `tcbn65gplushvt` (`LIBRARY=tsmc65hvt`, run `tsmc65hvt_typ_1MHz_cg1_memcg`):
same corners, capacitance tables, activity and flow.

| | SkyWater 130 nm | TSMC 65 nm GP, standard Vt | **TSMC 65 nm GP, high Vt** |
|---|---|---|---|
| Genus: cell area | 441,259 um2 | 151,073 um2 | **151,160 um2** (31,392 cells) |
| Genus: power (leakage / dynamic) | 28.1 uW (0.2 / 27.9) | 815.6 uW (808.0 / 7.6) | 528.3 uW (520.9 / 7.4) |
| Innovus: cell area (instances) | 484,034 um2 (36,511) | 181,457 um2 (37,426) | **170,043 um2** (34,794) |
| Innovus: core / die | 0.735 / 0.806 mm2 | 0.252 / 0.294 mm2 | **0.252 / 0.294 mm2** |
| Innovus: setup slack, slow corner: all / register to register | +398.28 / +944 ns | +398.74 / +974.40 ns | **+398.59 / +975.47 ns**, 0 violating paths |
| Innovus: hold slack | +0.049 ns | +0.043 ns | +0.050 ns, 0 violating paths |
| Innovus: DRC / antenna | 0 / 0 | 0 / 0 | **0 / 0** |
| Innovus: dynamic power (internal + switching) | 52.9 uW | 16.7 uW | **15.7 uW** (10.6 + 5.1) |
| Innovus: leakage | 0.2 uW | 1,103.6 uW | **706.8 uW** (97.8 % of the total) |
| **Innovus: total power** | **53.1 uW** | 1,120.3 uW | **722.5 uW** |
| Energy per decision (x 50 ms) | **2.65 uJ** | 56.0 uJ | 36.1 uJ (dynamic alone 0.79 uJ) |
| Conformal LEC | PASS | PASS | **PASS** |

What it shows: high-Vt cells cut the leakage by only 36 % (1,104 to 707 uW), not the 10x hoped for. In 65 nm GP a
large part of the leakage does not depend on the threshold (gate and junction leakage of the thin-oxide GP
transistors), so it stays at about 20 nW per cell. Area, timing and switching power are as with standard Vt
(the routed design has 2,632 fewer instances, 0.170 against 0.181 mm2 of cells; the die is the same). Conclusion for the paper: **the power headline stays SkyWater 130 nm**
(53.1 uW, 2.65 uJ); the 65 nm row is quoted for area (0.29 mm2 die) and switching power (15.7 uW), with its
leakage stated and explained; a fair low-power 65 nm point needs TSMC 65 nm LP.

### TSMC 65 nm GP high Vt at 10 MHz (the worst case in 65 nm, 18 Dec 2026)

The 10 MHz worst case repeated with the high-Vt kit (`LIBRARY=tsmc65hvt CLOCK_MHZ=10`, run
`tsmc65hvt_typ_10MHz_cg1_memcg`, activity `emg_top_fors_s1_2s_memcg_10MHz.saif`), same flow as the 1 MHz run.

| | 1 MHz | **10 MHz (worst case)** | Ratio |
|---|---|---|---|
| Genus: cell area (cells) | 151,160 um2 (31,392) | **151,162 um2** (31,392) | 1.00 |
| Genus: worst slack | +398.8 ns of 1,000 | +38.8 ns of 100 (the input-to-output pass-through) | |
| Genus: power, real activity (leakage / internal / switching) | 528.3 uW (520.9 / 6.1 / 1.3) | 594.8 uW (520.9 / 61.0 / 12.9) | dynamic 10.0 |
| Innovus: cell area | 170,043 um2 | **170,087 um2** | 1.00 |
| Innovus: core / die | 0.252 / 0.294 mm2 | **0.252 / 0.294 mm2** | same |
| Innovus: setup slack, slow corner: all / register to register | +398.59 / +975.47 ns | **+38.67 / +75.98 ns**, 0 violating paths (longest register path about 24 ns) | |
| Innovus: hold slack | +0.050 ns | +0.050 ns, 0 violating paths | |
| Innovus: DRC / antenna | 0 / 0 | **0 / 0** | |
| Innovus: dynamic power (internal + switching) | 15.7 uW (10.6 + 5.1) | **154.3 uW** (103.8 + 50.5) | 9.8 |
| Innovus: leakage | 706.8 uW | 710.3 uW | 1.00 |
| **Innovus: total power** | 722.5 uW | **864.6 uW** | 1.20 |
| Energy per decision | 722.5 uW x 50 ms = 36.1 uJ | 864.6 uW x 5 ms = **4.3 uJ** | 0.12 |
| **Conformal LEC, RTL vs routed netlist** | PASS | **PASS** (non-standard modelling 0, incomplete verification 0, user modification 0, design ambiguity 0) | |

What it shows: as in SkyWater, the area is the same and the dynamic power grows 10x with the clock. Unlike
SkyWater, the total grows only 1.2x, because leakage (710 uW) does not depend on the clock and is 82 % of the
total even at 10 MHz. For the same reason the energy per decision falls 8x at 10 MHz: the leakage is paid over
5 ms per decision instead of 50. In GP, a faster clock with idle time switched off (power gating) would save
energy; in a low-leakage process (SkyWater, 65 nm LP) it would not.

LEC also lists one *recommended* clock-domain-crossing check ("multiple clocks in the design: yes"). It is a
recommendation, not a failure: the chip has one clock (`clk_sys`), and LEC sees the outputs of the clock-gating
cells (the 12 memory clock gates and those Genus adds) as further clocks. They are gated copies of the same clock,
so there is no real crossing; the asynchronous inputs (reset, ADS1299 DRDY, MCU SPI) go through 2-flip-flop
synchronisers in the RTL (`asic/syn/emg_top.sdc`).

### Comparison with published chips (for the paper; checked against the papers, 16 Dec 2026)

Sources (PDFs read): [W21] Y. Wei, Q. Cao, K. Otseidu, L. J. Hargrove, J. Gu, "A Gesture Classification SoC for
Rehabilitation With ADC-Less Mixed-Signal Feature Extraction and Training Capable Neural Network Classifier",
IEEE JSSC 56(3), Mar. 2021 (journal version of CICC 2020). [W22] Y. Wei, X. Chen, J. Gu, "A 65nm Implantable
Gesture Classification SoC for Rehabilitation ...", IEEE CICC 2022. "derived" = computed here from the
paper's figures (power x decision period), not stated in the paper.

| | **This work** | [W21] JSSC 2021 | [W22] CICC 2022 |
|---|---|---|---|
| Status | post-layout (formal equivalence, gate-level sim), FPGA real time | measured silicon | measured silicon |
| Use | wearable armband, 1-3 chips chained | wearable, multi-chip | implantable, wireless powered |
| Process, supply | 130 nm SkyWater, 1.8 V (also 65 nm GP high Vt, 1.0 V: see above) | 65 nm LP; 0.6 V digital, 1 V analog | 65 nm; 0.75 V digital, 1 / 1.8 V |
| Area | 0.484 mm2 cells, 0.806 mm2 die (no pads; digital only); 65 nm GP high Vt: 0.170 mm2 cells, 0.294 mm2 die | 3.28 mm2 (LNA, feature circuits, NN, 39 kB SRAM) | 3.4 mm2 (incl. coil, LNA, LDOs) |
| Clock | 1 MHz | 100 kHz - 3 MHz | 10 MHz |
| Channels | 8 per chip, 24 with 3 chips | 6 differential / 12 single-ended per chip, 36 with 3 chips | 6 |
| Front end | external ADS1299 (24-bit), digital band-pass 20-450 Hz + 50 Hz notch on chip | on-chip LNA + ADC-less mixed-signal features | on-chip LNA + ADC |
| Features | 5 per channel (MAV, WL, ZC, SSC, power), digital | 8 per channel (mean, variance, slope abs., ZC, 4 histograms), mixed-signal | 8 per channel (48 total) |
| Classifier | LDA, 13 rows (12 gestures + Rest), INT8; Rest gate + confirm-4 on chip | 8-bit NN, 4 layers (12-24-18 + 18 gait) | 3-layer NN (48/32/16) |
| Adaptation to the user | calibration on the MCU (method C), 1 trial | on-chip training (8-bit, stochastic rounding) | weights sent wirelessly |
| **Power** | **53.1 uW, digital only** (6.6 uW/ch), post-layout, real EMG; 65 nm GP high Vt: 15.7 uW dynamic + 707 uW leakage | **12.31 uW total incl. front end** (1.1 uW/ch; digital 9.6 uW at 0.6 V), duty-cycled average | **163 uW total** (digital 135, analog 18, LDO+IO 10) |
| Decision period | 50 ms (150 ms windows) | 100 ms (200 ms overlapped windows) | 100 ms |
| Energy per decision | 2.65 uJ | 1.23 uJ (derived) | 16.3 uJ (derived) |
| Compute latency after the window | ~1 ms (3 chips) | < 3 ms (3 chips), < 5 ms (1 chip) | 5 ms target |
| Multi-chip accuracy cost | **none: bit-identical decisions for any split** | ~2 % at 3 chips, ~4 % at 5 chips (local hidden layers) | single chip |
| Chain traffic per decision | 448 bits, independent of the number of chips | 192 bits per chip (576 for 3 chips) | - |
| Accuracy (protocol) | FORS-EMG, **19 subjects, leave one subject out**, 12 gestures: 78.6 %, 6 groups 90.7 % (confirmed 92.8 %), 1-trial calibration; NinaPro DB2, **40 subjects LOSO**, 10 gestures + Rest: 77.4 % groups confirmed. Every decision bit-exact on the chip | NinaPro, **single user**: 69 % (global model) -> 82 % after on-chip training; per-user results for 3 NinaPro and 3 Rehab users ~73-84 % (Fig. 20); gesture count not stated (18-neuron output layer) | **82 %, 5 gestures**, pre-recorded EMG |
| Post-processing and user metrics | Rest gate, confirm-4; false activation, dropout and latency measured on 40 subjects | not reported | not reported |
| Fault detection | lead-off, dead electrode, lost sample, bad ADC header, settings range, chain stall | not reported | not reported |

Software reference (not a chip, a different group): W. Wei et al. (Wentao Wei, Zhejiang Univ.), "Surface-EMG-based
gesture recognition by multi-view deep learning", IEEE TBME 66(10), 2019: multi-view CNN, NinaPro DB2 50 gestures
82.7 % (150 ms) / 83.7 % (200 ms), **intra-subject** (trained on the same person). Not comparable with
leave-one-subject-out; cite it only as the software state of the art.

Where this work stands (for the paper's discussion):
* **Not better: raw power and silicon.** [W21] draws 12.3 uW with its front end; this chip 53.1 uW without it,
  and the external ADS1299 costs milliwatts. The TSMC 65 nm GP run (17 Dec 2026) shows the node does cut the
  switching power: 15.7 uW dynamic at 1.0 V (high-Vt cells), within 2x of [W21]'s 9.6 uW for its whole digital
  part at 0.6 V. But GP leaks (707 uW even with high-Vt cells), so a fair 65 nm power comparison needs 65 nm LP,
  the process [W21] used.
  [W21] and [W22] are measured chips; this one is post-layout.
* **Better: exact multi-chip scaling.** Decisions are bit-identical for any split over 1-3 chips, with traffic
  fixed at 448 bits per decision; [W21]'s distributed network loses ~2 % at 3 chips and ~4 % at 5.
* **Better: evaluation.** Leave-one-subject-out on two public datasets (19 and 40 subjects), with every chip
  decision equal to the model, against single users or a few users in [W21] and [W22].
* **Better: latency and rate.** ~1 ms compute and a decision every 50 ms at a 1 MHz clock, against < 3-5 ms and
  every 100 ms.
* **Better: completeness for use.** Filtering with a mains notch, Rest gate, confirm-M and fault flags are on
  the chip, and the user-level behaviour (false activation, dropout, latency) is measured; neither paper reports it.
* **Better than [W22]** in power and energy per decision (53.1 vs 163 uW; 2.65 vs 16.3 uJ), but [W22] includes
  its front end and wireless power, so state this with that caveat.
* **Trade-off, not a win: adaptation.** [W21] trains on the chip (+13 points for one user); this work keeps
  calibration on the MCU (+20 points on FORS-EMG, every one of 19 subjects improves) and keeps the chip small.

### FPGA implementation (Phase 5b: Vivado 2026.2, XC7Z020-1 on the PYNQ-Z2, placed and routed, 8 Dec 2026)

One v3 chip (CMAX = 8, 13 rows), from the hierarchical utilisation report:

| Block | LUTs | FFs | Memory | DSP |
|---|---|---|---|---|
| ADS1299 link (`emg_spi_adc`) | 649 | 712 | | |
| 5-biquad filter (`emg_filter`) | 429 | 459 | 4 RAMB36 (filter state) | 1 |
| Feature banks (`emg_feat_accum`) | 564 (184 as RAM) | 333 | | |
| Normalisation (`emg_shift_norm`) | 31 | 57 | | |
| Settings and model memory (`emg_cfg_regs`: 520 weights, 13 biases, 40 {k, mu'}) | 539 | 521 | 2 RAMB18 | |
| MCU SPI (`emg_spi_slave`) | 230 | 153 | | |
| Control (`emg_core_ctrl`) | 28 | 62 | | |
| **Classifier: Stage 3 row sums (`emg_lda_mac`)** | **64** | **102** | | |
| **Classifier: board chain (`emg_chain_link`)** | **258** (161 off the head) | **528** (460) | | |
| **Classifier: head decision + confirm (`emg_head_decide`)** | **12** | **68** | | |
| Wiring and muxes in `emg_top` | 746 | 1 | | |
| **One chip, head** | **3,491** | **3,014** | 4 RAMB36 + 2 RAMB18 | 1 |
| One chip, not the head | 3,278 | 2,878 | 4 RAMB36 + 2 RAMB18 | 1 |

* **The classifier the team designed (row sums, chain, decision, confirm-M) costs 334 LUTs and 698 FFs on the
  head chip: about 10 % of the chip's LUTs** (plus the weight memory). The front end (ADS1299 link, filter,
  features) is most of the chip. Adding on-chip classification to an EMG front-end chip is cheap.
* Three chips (24 electrodes) use 10,042 LUTs, about 19 % of the XC7Z020. The whole bench (3 chips, 3 ADS1299
  emulators, MCU SPI, 4096-sample ring, AXI) uses 12,067 LUTs (22.7 %), 13,403 FFs (12.6 %), 80 of 140 BRAM
  tiles (57 %, mostly the test ring buffer, not the chip) and 3 DSPs.
* **Timing: met**, 0 failing endpoints. At the 10 MHz bench clock: worst setup slack +72.4 ns, worst hold
  slack +0.016 ns. The longest path is in the filter (multiply + accumulate + saturate, 25.8 ns, 20 logic
  levels), so this FPGA could clock the chip at about 36 MHz; the chip needs 1 MHz (**~36x margin**). Lower
  clocks only add setup slack, and hold does not depend on the clock period, so 1 MHz is met as well.
* Vivado methodology: 5 "LUT drives async reset" warnings: the reset inverter after each chip's reset
  synchroniser (`rst_sync`) and the bench's reset gate. Both are driven by flip-flops and released
  synchronously by `rst_sync`, so they are harmless; in an ASIC they are the reset buffer tree.

### FPGA cost of the raw read-out (Phase 5d rebuild, 12 Dec 2026)

Timing met again (setup slack +72.6 ns, hold +0.021 ns at 10 MHz, 0 failing endpoints).

| One chip (head) | Before 5d | With 5d | Change |
|---|---|---|---|
| LUTs | 3,491 | 3,600 | +109 (+3 %) |
| Flip-flops | 3,014 | 3,038 | +24 |
| Block RAM | 4 RAMB36 + 2 RAMB18 | 4 RAMB36 + 3 RAMB18 | +1 RAMB18 (the 40 x 24-bit raw-sum memory `u_xr`) |
| MCU SPI block (`emg_spi_slave`) | 230 LUTs | 310 LUTs | +80 (raw frame, command 0x04) |

A chip that is not the head: 3,386 LUTs, 2,902 FFs. Exact calibration support costs about 3 % of a chip;
the classifier is unchanged. Whole bench: 12,549 LUTs (23.6 %), 13,531 FFs, 97.5 of 140 BRAM tiles (most in
the test ring buffer and the bench's 256-byte SPI receive memory, not in the chips).

The firmware check also passes on the laptop (another machine, compiler and numpy): 19 of 19 FORS-EMG
subjects identical.

## Notes for writing

* Quote FORS-EMG as the headline accuracy (the team's dataset, its protocol, reproduced by the chip), and
  NinaPro DB2 as external validation and literature comparison, in the same format as the slides.
* The contribution is the hardware: bit-exact to the model on real EMG, scalable over chips with identical
  decisions, every real-time step on the chip, microsecond-level compute with a 2 % duty cycle.
* FORS-EMG units: the recordings are taken as millivolts (RMS 0.06-0.14); the filter output shift is
  calibrated on the data, so the scale matters little.
* ASIC numbers for the paper: SkyWater 130 nm (a real, open process; anyone can reproduce them). TSMC 65 nm GP
  high Vt for area and switching power, with its leakage (707 uW) stated; standard Vt (1.1 mW) only as a
  comparison. A low-power 65 nm point needs 65 nm LP. Do not quote the GPDK045 run: a teaching library, not a real process.
