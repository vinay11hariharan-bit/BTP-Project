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
| **After 1 calibration trial (~1.5 min), method C** | **78.6 % +/- 2.5** | **90.7 % +/- 1.4** | **92.8 % +/- 1.3** |
| Gain | | +20.1 points, 19 of 19 subjects improve | |

The team's slides (float/8-bit LDA study): 71.5 % -> 91.9 % groups, +20.1 [+15.5, +24.8], every person
improved. **The chip reproduces the study within about one point.** Source: `tb/fors_v3.py --summary`.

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
| Planted bugs (mutation testing) | 53 of 53 caught: Stage 3 8, board chain 9, head decision 10, ADS1299 link 7, settings 9, chip wiring 6, MCU link 1, chain wiring 3 |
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

## Notes for writing

* Quote FORS-EMG as the headline accuracy (the team's dataset, its protocol, reproduced by the chip), and
  NinaPro DB2 as external validation and literature comparison, in the same format as the slides.
* The contribution is the hardware: bit-exact to the model on real EMG, scalable over chips with identical
  decisions, every real-time step on the chip, microsecond-level compute with a 2 % duty cycle.
* FORS-EMG units: the recordings are taken as millivolts (RMS 0.06-0.14); the filter output shift is
  calibrated on the data, so the scale matters little.
