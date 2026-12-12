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
| ASIC area and power (synthesis), energy per decision | pending (Phase 6) |
| Comparison with EMG chips (Wei et al. 2020: 65 nm, ~10 uW, 18 gestures ~82 % on NinaPro; Wei, Chen & Gu 2022: ~163 uW, 5 gestures 82 %) | pending (needs Phase 6 numbers) |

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
