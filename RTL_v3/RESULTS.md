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
| FPGA (PYNQ-Z2), real EMG, 1 MHz and 10 MHz | NinaPro + FORS-EMG | 1-3 | all subjects' slices | - | pending (Phase 5c) |

In total **2,040 decisions and 3,520 feature read-outs on real EMG, 0 mismatches.** The same electrodes split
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
| Clock | one clock, 1 MHz | measured (simulation) |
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
| Negative control on the FPGA bench | one bias broken on the head: 20 of 20 decisions differ (splits 8 and 4+4); the comparison is not blind |
| Planted bugs (mutation testing) | 53 of 53 caught: Stage 3 8, board chain 9, head decision 10, ADS1299 link 7, settings 9, chip wiring 6, MCU link 1, chain wiring 3 |
| ADS1299 datasheet rules | checked on every SPI edge in simulation; none broken |
| Faults reported | dead electrode, lead-off, lost sample, bad ADS1299 header, settings out of range, chain stall |

## 6. Cost (area, power, energy per decision)

| Quantity | Status |
|---|---|
| FPGA utilisation (LUT, FF, BRAM, DSP) per chip | pending (Phase 5) |
| ASIC area and power (synthesis), energy per decision | pending (Phase 6) |
| Comparison with EMG chips (Wei et al. 2020: 65 nm, ~10 uW, 18 gestures ~82 % on NinaPro; Wei, Chen & Gu 2022: ~163 uW, 5 gestures 82 %) | pending (needs Phase 6 numbers) |

## Notes for writing

* Quote FORS-EMG as the headline accuracy (the team's dataset, its protocol, reproduced by the chip), and
  NinaPro DB2 as external validation and literature comparison, in the same format as the slides.
* The contribution is the hardware: bit-exact to the model on real EMG, scalable over chips with identical
  decisions, every real-time step on the chip, microsecond-level compute with a 2 % duty cycle.
* FORS-EMG units: the recordings are taken as millivolts (RMS 0.06-0.14); the filter output shift is
  calibrated on the data, so the scale matters little.
