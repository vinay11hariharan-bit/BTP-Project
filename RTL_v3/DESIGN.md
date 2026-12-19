# Chip v3: design record

The v3 chip is one board of a chain of 1-3 identical boards. Each board reads one ADS1299 (up to
8 electrodes), filters and extracts features as the `processor_flexibility` front end does, and
computes its share of a 13-class LDA. The board chain adds the shares; the head board decides.
A microcontroller is needed only for calibration (it reads features and writes the model over SPI).

This file records every design decision with its reason, the exact arithmetic, and the open items.
`tb/golden_model.py` is the bit-exact reference; every block below names the function that models it.

## Decisions

| # | Decision | Reason | Date / by |
|---|---|---|---|
| D1 | The classifier runs on the chips, split over the board chain (not on the microcontroller, "route (a)") | Keeps the scalable multi-board system; lowest system power; the microcontroller only calibrates | 6 Dec 2026, team |
| D2 | One ADS1299 per board (at most 8 electrodes); no ADC daisy chain; chaining only between boards | Professor's requirement; fixed 216-bit SPI frame per sample | 6 Dec 2026, professor |
| D3 | Front end = `processor_flexibility` (ADS1299 link, 5-biquad filter, N banks of B samples (150 ms every 50 ms), 24-bit mu', signed k, strength sum (the team's `rest_sum`), dead and lead-off flags, warm-up, SPI link) | The agreed "target" design of the golden model, already verified (39 regression runs) | golden model, target preset |
| D4 | 13 classes (12 gestures + Rest), one INT8 row each, one power-of-2 scale per row, 6-group table, Rest gate, confirm-M | Slides 39-40, 56-60: the evaluated design ("as it would ship") | ML study |
| D5 | The board chain carries all K row sums (no K-1 differences) plus the strength sum: K + 1 words per decision | The chip then equals `processor_predict` bit for bit; K-1 would save 1 word in 13 (7 %) but round the difference rows differently | 6 Dec 2026, team |
| D6 | Confirm-M acts on the group (not the gesture); M = 4 by default, a setting 1-15 | Slides 40, 57-58 | 6 Dec 2026, team |
| D7 | One clock for the whole chip, 1 MHz (no separate 8 MHz ADC clock); ADS1299 read at SCLK = 500 kHz, single-shot mode at the 8 kSPS setting | One clock wire along the board chain, no clock-domain crossings, the ADC link's switching power about 8x lower. Fits: the read ends 943 us after START (measured), 57 us before the next one; see "The ADS1299 link at 1 MHz" | 6 Dec 2026, team (Phase 3a) |
| D8 | Each chip reads only its own ADS1299 (C = 1-8, CMAX = 8); the multi-device (daisy-chain) logic and setting 0x7F2 are removed. More electrodes = more boards (12 = 2 boards, 24 = 3) | Follows D2. Reading 2-3 devices from one chip would not fit in 1 ms at 1 MHz, needs more pins and 3x memories, and repeats what the board chain does | 6 Dec 2026, team (Phase 3a) |
| D9 | Stage 2 always writes the features (the skip rule goes); the classifier reads them through its own port; a frame the MCU reads while it changes keeps its inverted checksum | A skipped read-out would be a lost decision; the MCU only calibrates | 6 Dec 2026, team (Phase 3c) |
| D10 | MCU link: shared SCLK / MOSI / MISO, one CS per board; MISO driven only while this board's CS is low (pin `mcu_miso_oe`); settings writes refused while `run` = 1 | Each board gets its own weight columns; no bus fight on MISO | 6 Dec 2026, team (Phase 3c) |
| D11 | New settings: W at 0x100 + r·D_j + f, bias at 0x400 + r, row table {group, shift} at 0x410 + r, K 0x7E0, {Rest group, Rest row} 0x7E1, gate 0x7E2, M 0x7E3, T_REST 0x7F8 widened to 32 bits (it gates the total strength); read only: decision 0x7E8, chain position 0x7E9 | All of the back end's settings reachable over SPI | 6 Dec 2026, team (Phase 3b) |
| D12 | Decision pins `dec_valid`, `conf_group[2:0]`, `dec_rest`; the decision also at 0x7E8 (not in the frame: the frame is published ~1 ms before its decision exists, so the team's frame format stays as it is) | A prosthesis can be driven straight from the head chip | 6-7 Dec 2026, team (Phase 3c) |
| D13 | Arming: a board runs only while armed (its `core_en` = 1) AND the chain's `run` = 1. The MCU arms every other board first, the head last; the head's `core_en` becomes `run`, which reaches all boards on one edge | All sample timers start on the same clock edge, so every board's windows cover the same milliseconds; a board with a bad setting cannot be armed | 7 Dec 2026, team (Phase 3c) |
| D14 | `chain_stall` (status and frame flag bit 7): a board's Stage 3 finished again while its ready from the previous read-out was still up; cleared when the board stops | A board that is not armed or broken would otherwise silently stop all decisions | 7 Dec 2026, team (Phase 3c) |
| D16 | The model configuration is fixed by the ML team's search (5 time-domain features, LDA, 150 ms windows every 50 ms, method C calibration with 1 repetition, share 0.8); the chip implements it bit-exactly and does not change it | The ML team's model search is complete; a better model would be new weights on the same chip | 7 Dec 2026, team |
| D17 | Operating point: **strength gate ON with the team's T_REST rule** (`calibrate_t_rest`, computed by the microcontroller at calibration) and **confirm-M with M = 4** (D6). Hysteresis towards Rest: rejected | Measured at the confirmed output on NinaPro DB2 (40 subjects): false activation during rest 19.2 % -> 13.9 % for gesture dropout 9.3 % -> 10.6 %; a gesture shown during rest is the more serious failure. Larger M is worse in every measure; hysteresis trades ~2.5 points of false activation per point of dropout. **Re-checked 14 Dec 2026** (confirm sweep M = 1-6, window study 100-300 ms x steps 25-100 ms x confirm-M / majority vote, NinaPro and FORS-EMG; rule fixed before the run): 150/50 with confirm-4 wins; kept | 7 Dec 2026, team; re-checked 14 Dec 2026 |
| D18 | Raw read-out for calibration: Stage 2's window sums F (before the 8-bit scaling) are kept in a 40 x 24-bit memory (`u_xr`, written with the features) and the strength sum of the published read-out; the MCU reads them with SPI command 0x04 (raw frame: counter, flags, strength sum, 5C sums of 3 bytes, checksum, inverted if the frame changed during the read); 15C + 6 bytes, 4 ms at 250 kHz | Method C re-centres every feature on the person's mean of F; the 8-bit features q of the 0x01 frame are already shifted and clipped with the general settings, so for a new person they lose exactly the information calibration needs. Cost: 960 bits of storage and the frame logic; decisions do not depend on it | 10 Dec 2026, team (Phase 5d) |
| D19 | Calibration on the microcontroller (`mcu_fw/calib.c`, portable C99, no dynamic memory, double precision): the session stores every labelled window (1 + 3 + 3D bytes), then computes method C exactly as the evaluated pipeline (mu', q by the chip's rule, the person's statistics in exact integers, blend with the general statistics, LDA, quantize_rows, the team's T_REST) and writes every chip's settings. Reference MCU: **Ambiq Apollo3 Blue** (Cortex-M4F, ~6 uA/MHz, 384 KB SRAM, 1 MB flash, BLE); the chip itself works with any MCU with a 250 kHz SPI master | Calibration stays off the chip (6-7 Dec decision: it would make the chip bigger); one firmware for every MCU; settings bit-identical to the Python pipeline (checked on every subject) | 10 Dec 2026, team (Phase 5d) |
| D15 | Bank size B >= 2 (B = 1 is a settings error) | A decision takes ~1,030 cycles (Stage 2 42 + Stage 3 534 + chain ~453); B = 1 gives only 1,000. The design value stays B = 50 (20 decisions/s, 2 % classifier duty) | 7 Dec 2026, team (Phase 3c) |
| D20 | Clock gating in the ASIC: Genus inserts integrated clock gates on every register with an enable, and each memory (`emg_tp_ram`) has one more gate in front of its storage that opens only in the cycles it is written (`emg_clk_gate`: the library's gating cell in the ASIC, a latch and an AND in simulation, no gate on the FPGA) | Real-EMG power (Genus, 56.6 uW) was 64 % clock; about 740 of the 897 per-word gates sit on memories written rarely (the weights only at calibration), and each still saw every clock edge. The writes were already conditioned on the same enable, so results do not change (regression, LEC) | 16 Dec 2026 (Phase 6) |
| D21 | ASIC numbers for the paper: SkyWater 130 nm `sky130_fd_sc_hd` (a real, open process: anyone can reproduce them), typical corner for power, slow corner for setup; TSMC 65 nm GP run on 17 Dec 2026 (area 0.37x, dynamic power 0.32x, but standard-Vt leakage 1.1 mW, 98.5 % of the power at 1 MHz): so a high-Vt run followed (`tcbn65gplushvt`, 17 Dec 2026): leakage only 36 % lower (707 uW). Decision: the power headline stays SkyWater 130 nm; the 65 nm row is high Vt, quoted for area (0.29 mm2 die) and switching power (15.7 uW) with its leakage stated; standard Vt kept as a comparison; a low-power 65 nm point needs TSMC 65 nm LP (to ask the advisor). Cadence's GPDK045 was run only to check that the flow carries over (a teaching library, not a real process: not quoted) | TSMC libraries are behind a group the account is not in yet; sky130 is real silicon and public | 16 Dec 2026 (Phase 6) |
| D22 | **The hand command is made on the chip** (`emg_head_decide` steps 6-8, 19 Dec 2026): after confirm-M, a new group moves the hand only after 4 more decisions from Rest (start +0.2 s) or 8 more while another group moves it (switch +0.4 s); Rest holds the hand at once; speed = min(ramp, strength >> shift), the ramp 43 per decision (full speed after 0.3 s); pins `cmd_group[2:0]` and `cmd_pwm` (speed as a 256-cycle PWM); settings word 0x7E4. **The microcontroller only calibrates** (`mcu_fw/calib.c` product calibration): the user's 3 groups (grip, opening and the other group recalled best on the calibration windows), method C on their classes, the weight shift whose chip decisions agree most with the float model, T_REST x 1.5, the speed shift from the median calibration gesture strength | The user-level study (switch-study 1-3, NinaPro DB2, 40 subjects) kept these rules; on the MCU they would make it part of every decision, and this is a chip project. Cost on the chip: 38 flip-flops in the head (state, counters, ramp, speed, PWM counter) and 21 for 0x7E4, a 32-bit right shifter, an 8-bit adder and three small comparators (ASIC area and power to be re-run). Rules dropped as too slow for the gain: opposite-movement delay, hold protection (0.3-0.6 s for about 1 point). The fixed target (>= 90 % clean movements, no user < 70 %, <= 0.25 s added, <= 0.5 rest moves/min) was not met by rules (83.0 % clean, 1 user < 60 %, 1.44 rest moves/min); rule tuning stopped there | 19 Dec 2026 (Phase 6) |

## The back end, block by block

```
 Board j (each)                         Board chain                     Head board
 q_j = its 5*C_j INT8 features   ──▶    D_c = Σ_j p_c(j)   (K words)   1. S_c = D_c << sh_c       per-row power-of-2 scale
 p_c(j) = Σ_f Wq[c,f] * q_f             R   = Σ_j R_j      (1 word)    2. row = argmax_c S_c      ties -> lower row
        (+ bq[c] on the head only)                                      3. if R < T_REST -> Rest     strength gate
 R_j = its strength sum (Σ SABS)                                          4. group = table[row]       12 gestures -> 6 groups + Rest
                                                                        5. confirm-M on the group   act after M equal groups
```

| Step | Integer rule | Golden model | RTL block |
|---|---|---|---|
| Board share | `p_c(j) = (head ? bq[c] : 0) + Σ_{f on board j} Wq[c,f] * q[f]`, one multiply-add per cycle, 32-bit accumulator; K (1-13) is a setting; done K·(D+1)+1 cycles after start (534 for 13 rows, 8 electrodes) | `board_partial` | `emg_lda_mac` (Phase 2b, done) |
| Board chain | word by word, tail first: `D_c += p_c(j)`, `R += R_j`; every running sum must fit 32 bits; K + 1 words, the strength sum last; the head outputs each total (`tot_valid`, `tot_idx`, `tot_val`, `tot_last`); last total (K+1)·32 + NB − 1 cycles after the common start edge (453 for 13 rows, 3 boards) | `chain_sum` | `emg_chain_link` (Phase 2c, done) |
| Scale + argmax | `S_c = D_c << sh_c` (sh_c = e_c - min e, 0..15), 47-bit signed compare as each total arrives; first largest S_c wins | `head_decide` | `emg_head_decide` (Phase 2d, done) |
| Strength gate | `S < T_REST` on the last word → row = Rest row (15 if the model has none), group = Rest group | `head_decide` | `emg_head_decide` |
| Group | `group = table[row]`, 13 entries x 3 bits | `head_decide` | `emg_head_decide` |
| Confirm-M | output changes to g only after M equal groups in a row (valid read-outs only); 7 = none yet; decision one cycle after the strength word | `ConfirmState` | `emg_head_decide` |

The model is `quantize_rows(model, 1.0)` of the ML pipeline, unchanged; `chip_back_end_model` turns it
into the numbers the microcontroller writes (Wq, bq, sh, group table, Rest row).

## Settings of the classifier (Phase 3b, D11)

Written by the microcontroller over SPI into `emg_cfg_regs`; `golden_model.board_writes(be, split, j,
t_rest)` makes the exact list of (address, value) for board j, so the map lives in one place (tests,
full-chip simulation, FPGA host).

| Address | Setting | Bits | Storage | Reset |
|---|---|---|---|---|
| 0x100 + r·D_j + f | W[r][f] of this board (D_j = 5 x its electrodes; the order `emg_lda_mac` reads) | 8 | memory 520 x 8 | - |
| 0x400 + r | bias b[r]: the model's on the head, 0 on the other boards | 32 | memory 13 x 32 | - |
| 0x410 + r | row r: {group[6:4], shift[3:0]} | 7 | 13 registers (the head reads any row in one cycle) | 0 |
| 0x7E0 | K, 1-13 (0 or above 13: settings error) | 4 | register | 13 |
| 0x7E1 | {Rest group[6:4], Rest row[3:0]}, row 15 = no Rest row | 7 | register | group 6, row 15 |
| 0x7E2 | strength gate on | 1 | register | 0 |
| 0x7E3 | M, 1-15 (0 acts as 1) | 4 | register | 4 |
| 0x7F8 | T_REST (the team's register, widened from 21 bits) | 32 | register | 0 |
| 0x7E4 | hand command (D22): {speed step[20:13], speed shift[12:8], switch[7:4], start[3:0]} | 21 | register | step 255, others 0 (the command follows confirm-M at full speed) |
| 0x7E8 | last decision {cmd_speed[21:14], cmd_group[13:11], conf_group, dec_rest, dec_group, dec_row}, read only | 22 | - (Phase 3c; bits 21:11 Phase 6) | - |
| 0x7E9 | chain position {is_head, is_tail, id}, read only | 4 | - (Phase 3c) | - |

* Every board gets the head's settings too (rows, Rest, gate, M, T_REST): which board is the head is
  set by the wiring, not by the model.
* While the core runs (`cfg_lock` = `core_en` now, the chain's `run` in 3c) writes to 0x100-0x41C and
  0x7E0-0x7E4 are ignored, so one decision never mixes two models; weights and biases then read 0 over
  SPI because Stage 3 owns the memories' read port. The team's settings keep their old behaviour.
* A full model is 551 writes on an 8-electrode board (520 weights + 13 biases + 13 rows + 5
  registers): about 0.13 s at ~230 us per SPI write. Packing 4 weights per write is a possible later
  saving.
* The frame's rest flag (bit 0) compares this board's own 21-bit strength sum with the 32-bit T_REST,
  zero-extended: the same result as before for every T_REST below 2^21.

## The chip (Phase 3c)

`emg_top` = front end + classifier. After Stage 2 every board starts Stage 3 (`u_mac`) on its own copy
of the 40 feature bytes (`u_xq_mac`, written together with the microcontroller's copy `u_xq`); the
board chain (`u_link`) adds the K row sums and the strength sums of all boards; the head (`u_head`)
decides. Every chip is the same; its place comes from the wiring.

| Pins | Count | Use |
|---|---|---|
| `clk_sys`, `arst_n` | 2 | one 1 MHz clock and reset, shared by all boards |
| `adc_convst`, `adc_drdy_n`, `adc_cs_n`, `adc_sclk`, `adc_miso`, `adc_mosi` | 6 | this board's ADS1299 |
| `mcu_cs_n`, `mcu_sclk`, `mcu_mosi`, `mcu_miso`, `mcu_miso_oe`, `mcu_drdy` | 6 | microcontroller: shared SCLK / MOSI / MISO, one CS per board; the MISO pad drives only while CS is low |
| `prs_up_i`, `prs_dn_i` | 2 | a neighbour is connected upstream / downstream (head: no upstream; tail: no downstream) |
| `id_i[1:0]`, `id_o[1:0]` | 4 | board number, +1 per board |
| `run_i`, `run_o` | 2 | the head's `core_en`, passed down the chain |
| `rdy_o`, `all_rdy_i` | 2 | ready, wired-AND on the boards (open drain + pull-up) |
| `up_dat_i`, `up_vld_i`, `up_dat_o`, `up_vld_o` | 4 | the bit-serial link towards the head |
| `dec_valid`, `dec_rest`, `conf_group[2:0]` | 5 | the decision (head) |
| `cmd_group[2:0]`, `cmd_pwm` | 4 | the hand command (head, D22): the group moving the hand (6 = hold) and its speed as a PWM (high cmd_speed of every 256 cycles) |
| **Total** | **37** | (14 before v3; 33 before Phase 6) |

Start-up, per board over its CS line: front-end settings, norm memory, ADS1299 setup commands,
`board_writes(be, split, j, T_REST)`; then `core_en` = 1 on boards NB-1 .. 1 (armed, waiting), then on
the head. Stop: `core_en` = 0 on the head.

Decision timing (13 rows, 8 electrodes per board, 3 boards): Stage 2 42 cycles + Stage 3 534 + chain
~453 = ~1.03 ms after the window's last sample, every B ms (50 ms).

## Real EMG: NinaPro DB2 (Phase 4)

Decisions (7 Dec 2026, team): **1a** the 10 DB2 exercise-B movements that match FORS gestures + Rest
(K = 11 rows: Thumb Up 1, Peace 2, Thumb Little 4, Hand Close 6, Index 7, Hand Open 8, Wrist
Flexion 13, Wrist Extension 14, Radial Deviation 15, Ulnar Deviation 16, Rest 0; the 6 groups + Rest
unchanged; DB2 labels 2 and 4 to be checked against the NinaPro paper); **2** method C with 1
calibration repetition; **3** a 20.5 s slice per subject in simulation, the whole test sets on the
FPGA (Phase 5).

| Step | Where | Tool | What |
|---|---|---|---|
| 4a | Colab (the dataset) | `tb/make_case_v3.py --summary` | every subject held out in turn: 2 kHz -> 1 kHz -> 24-bit codes -> the chip's filter, features, windows (golden "target") -> method C (re-centre mu' per person, one k, blend the class summaries, LDA, `quantize_rows`, T_REST from the user's rest) -> window accuracy of the chip's decision, no calibration vs method C, share chosen on validation repetitions |
| 4a | Colab | `tb/make_case_v3.py --test S --rep R` | case file: 0.5 s warm-up + 0.5 s rest and 1.5 s of each gesture of repetition R; codes, labels, mu', k, filter shift, T_REST, model, golden accuracy on the whole repetition |
| 4b | laptop | `tb/test_chip_ninapro.py` (`run_test_ninapro.sh`) | the case through 2 chips (8+4) and 3 chips (4+4+4): every chip's features = `ChipRef`, every decision = `chain_decide` = `processor_predict`, confirm-4; accuracy on the slice |

Results (7 Dec 2026):

| | Gestures (11 classes, window accuracy) | Groups (6 + Rest) |
|---|---|---|
| 40 subjects, LOSO, no calibration | 44.9 % +/- 4.8 | 50.9 % +/- 4.7 |
| 40 subjects, LOSO, method C, 1 repetition, share 0.8 (chosen on validation) | **70.1 % +/- 3.3** (38 of 40 users improve) | **73.3 % +/- 3.0** |
| Subject 1, whole test repetition 3, method C | 86.8 % | 88.3 % |
| Subject 1, the 20.5 s slice, on 2 chips (8+4) and on 3 chips (4+4+4) in simulation | 63.3 % (identical on both) | 68.5 % |

* The chips are **bit-exact on real EMG**: 820 (2 chips) and 1,230 (3 chips) feature read-outs = `ChipRef`,
  400 decisions on the head = `chain_decide` = `processor_predict`, confirm-4 = `ConfirmState`.
* The slice is lower than the whole repetition because it holds the first 1.5 s of every gesture (the
  onset, with 150 ms windows straddling rest and movement) and little steady state.
* **Finding: the strength gate is inactive with the team's T_REST rule** (`calibrate_t_rest`, OPEN-Q4):
  subject 1 gets T_REST = 15 while its rest windows have strength sums of median 167 and its gesture
  windows median 1,129; the gate catches 4 of 82 rest windows. The geometric mean is pulled down by
  near-zero calibration windows. Rest is still recognised by the model's Rest row. T_REST is computed by
  the microcontroller at calibration (decision 7 Dec 2026: calibration stays on the microcontroller, the
  chip is unchanged), so the rule is chosen by measurement: `make_case_v3.py --gates` compares 15 rules
  (team, off, geometric mean without zeros, mean x 0.5-3, median x 1-3, 90/95/99th percentile, midpoint
  rest / gestures) on all subjects, chosen on the validation repetitions by balanced accuracy, with
  confusion matrices. `--summary` now also reports balanced accuracy (every class counts equally:
  rest is about half of every DB2 session).

Gate, first look (7 Dec 2026, `--gates`, per window, chosen on validation by balanced accuracy): off was
marginally best per window. **Superseded by D17** after measuring at the confirmed output (below). Balanced accuracy: off 56.0 % +/- 2.5,
team rule 55.9 %, mean x 0.5 56.1 %; stronger gates raise window accuracy (up to 73.6 %) only by forcing
gestures into Rest (21-36 % of gesture windows), so balanced accuracy falls (down to 44.4 %). Rest is
recognised by the model's Rest row (80 % of rest windows). Main metric for the paper: balanced accuracy,
method C 55.9 % +/- 2.6 (no calibration 31.0 % +/- 2.2).

At the CONFIRMED output (`--rest`, 40 subjects, gate off, confirm-4 = today's settings): missed gestures
0.04 %, gesture dropout 9.3 % +/- 1.4, **false activation during rest 19.2 % +/- 4.0**, latency 403 ms
from the dataset's movement-start label (the slides estimate ~305 ms of processing delay for 150 ms windows
and confirm-4; the measured figure also contains the user's own activation ramp), correct group during a gesture 62.4 %. Hysteresis towards Rest (M_rest 6-12) was
measured and **rejected**: dropout 9.3 -> 4.6 % but false activation 19.2 -> 30.9 %; no chip change.
Operating point among the chip's own settings (`--rest`, 40 subjects, confirmed output):

| Gate | M | Dropout | Missed | False activation | Latency | Correct group | Held accuracy (slides' format) |
|---|---|---|---|---|---|---|---|
| off | 4 | 9.3 % +/- 1.4 | 0.04 % | 19.2 % +/- 4.0 | 403 ms | 62.4 % | 75.2 % |
| off | 8 | 7.4 % | 0.62 % | 21.6 % | 828 ms | 61.0 % | 74.3 % |
| **team rule** | **4** | **10.6 % +/- 1.7** | **0.12 %** | **13.9 % +/- 2.4** | **469 ms** | **61.3 %** | **77.4 % +/- 2.9** |
| team rule | 8 | 9.0 % | 1.04 % | 16.3 % | 948 ms | 59.8 % | 76.4 % |
| mean x 0.5 | 4 | 10.1 % | 0.04 % | 15.2 % | 452 ms | 61.7 % | 76.9 % |

Held accuracy: the confirmed output's group is right, over gestures and rest, from 0.5 s into each (the
slides' "as it would ship" format: 76.8-80.3 % with 8 electrodes and confirm-3). The rerun on 8 Dec 2026,
from a freshly built cache, reproduced every other number of the 7 Dec run exactly.

**D17: team rule, M = 4.** The gate helps most where false activation is worst (users 7: 44 -> 13 %,
12: 54 -> 20 %, 28: 31 -> 13 %); its cost is mostly small, but user 7's dropout rises 8.6 -> 26 %.

**D17 re-checked (13-14 Dec 2026): window, step and post-processing.** The confirm sweep (M = 1, 2, 3, 4, 6)
and the window study (9 window / step pairs from 100/25 to 300/100, each with confirm-M and majority votes over
3, 5, 7) were judged by a rule fixed before the run: NinaPro held accuracy within 1 point of today, false
activation at most 0.5 points above, switches at most 0.05/s above, then the lowest latency to the correct group.
**150/50 with confirm-4 (today) wins** (857 ms to the correct group; 381 ms is the floor even at 100/25 without
confirmation, set by the movement's onset, not by the chip). Shorter windows switch twice as often and need more
confirmation, which uses up their gain; majority votes are faster to the correct group but less steady; longer
windows add little on NinaPro. So the ML team's window (D16) and D17 stand, and `emg_head_decide` is unchanged.
Window B x N and step B are settings (0x7F5, 0x7F6), so a later model with another window needs no new chip.
Numbers: RESULTS.md, "Latency, steadiness and the window".

**Final numbers of the chip on NinaPro DB2** (40 subjects, LOSO, 10 gestures + Rest, 12 electrodes, method C
with 1 repetition, D17): balanced accuracy 55.9 % +/- 2.6, window accuracy 70.1 % +/- 3.3, group accuracy
73.3 % +/- 3.0 (no calibration: 31.0 / 44.9 / 50.9 %); at the confirmed output: false activation 13.9 %,
gesture dropout 10.6 %, missed gestures 0.12 %, latency 469 ms. The case file simulated bit-exactly on 2 and
3 chips (subject 1, repetition 3) was made with exactly these settings.

NinaPro needs registration: case files, the cache, `summary_v3.json`, `gates_v3.json` and `rest_v3.json`
stay out of git (`.gitignore`).
`tb/fake_db2.py` makes synthetic files in the DB2 format, so the whole path can be dry-run without
the dataset (`bash run_test_ninapro.sh dry`).

## Widths

| Quantity | Range | Bits |
|---|---|---|
| Feature q, weight Wq | -128 .. 127 (Wq may be -128) | 8 |
| One board's share, 8 electrodes, no bias | at most 40 x 128 x 128 = 655,360 | 21 |
| Board-chain word (3 full boards + bias) | 3 x 655,360 = 1,966,080 + bias; the bias must keep the sum inside 32 bits (checked at calibration) | 32 |
| Head score S_c = D_c << sh_c | sh_c <= 15 | 47 |
| Strength sum per board (8 electrodes, 4 banks of 100, \|x\| <= 128) | at most 409,600 | 19 (Stage 2 keeps 21) |
| Strength sum R on the chain (3 boards) | at most 1,228,800 | 32-bit word |

## The ADS1299 link at 1 MHz (Phase 3a, D7, D8)

One 1 ms sample period, C = 8, from the ADS1299 datasheet (SBAS499C, Jan 2017) and the measurement in
`tb/test_emg_chain.py` (Verilog ADS1299 model that checks every datasheet timing rule):

| Time after START | Event | Datasheet rule |
|---|---|---|
| 0-2 us | START high (CONVST_W = 2 cycles) | >= 2 tCLK = 0.98 us (1.33 us at the slowest 1.5 MHz clock) |
| 504.4 us | DRDY_N falls: single-shot conversion, DR = 001 (8 kSPS setting) | tSETTLE = 1033 tCLK (Table 7); tCLK = 488.28 ns at the internal 2.048 MHz |
| ~508 us | CS_N low (DRDY_N synchroniser + edge + CS_SETUP) | tCSSC >= 6 ns |
| 508-940 us | 216 bits (status + 8 x 24) at SCLK = 500 kHz, sampled 1 us after each rise | tSCLK >= 50 ns; DOUT valid 17 ns after the rise |
| 943 us | CS_N high (CS_HOLD = 3 cycles) - **measured** | tSCCS >= 4 tCLK = 1.95 us |
| 1000 us | next START | |

* Margin 57 us. The internal clock is +-0.5 % at 25 C and +-2.5 % over -40..85 C (Electrical
  Characteristics): at -2.5 % tSETTLE is 517 us and the read ends at ~956 us (test c23 passes).
* A read fits while tSETTLE <= ~561 us (test c24, 555 us, passes; c25, 565 us, must fail and does),
  i.e. the ADS1299 clock must be above ~1.85 MHz. The internal clock always is; an external clock
  (allowed 1.5-2.25 MHz) must be at least 1.85 MHz.
* Commands: a byte takes 16 us, far above tSDECODE = 4 tCLK; CS_N high >= 2 tCLK after a command
  (CMD_GAP = 3 us). The host waits >= 25 us between command writes; an SPI write takes ~230 us.
* CONFIG1 = D1h (daisy chain off, 8 kSPS), CONFIG4 = 0Ah (single-shot, lead-off comparators on).
* Single-shot mode keeps the chip's own timer as the sample clock: on a board chain every board
  starts its timer on the common `run` edge and counts the shared clock, so all boards sample
  together. (A free-running ADS1299 would follow its own crystal and drift between boards.)
* The rest of the front end already ran on the 1 MHz clock: the filter needs 20 cycles per
  channel (160 for 8 channels) and runs during the next conversion; Stage 2 takes 42 cycles.

## The FPGA bench (Phase 5, `../fpga_v3/`)

The FPGA holds 1-3 **unmodified** v3 chips (`emg_top.v` and its modules, the same files) and, around
each, what the real board has: an ADS1299 (`ads1299_emu.v`, synthesizable: single-shot conversion of
504 clocks, RDATA, 24-bit status + 8 channels, the chip's setup commands logged) and the
microcontroller's SPI (`mcu_spi_master.v`, one CS per chip, the timing of `tb/mcu_model.py`). The
Zynq's ARM core plays the microcontroller and the electrodes (`fpga_v3/host/fpga_host_v3.py`):

1. reset; set the number of chips; configure every chip over its own CS with exactly the writes the
   MCU will send (the trial's 500-600 writes per chip: front end, {k, mu'}, classifier, ADS1299 setup);
   read back C and K
2. stream real EMG (16-bit codes; the emulator sends {code, 00h}) into a 4096-sample ring buffer that
   feeds the head's START edges; an underrun (sample not there in time) is flagged, never hidden
3. arm the chips, the head last; after every `dec_valid` the bench itself reads 0x7E8 over SPI (as the
   MCU's interrupt routine would) and logs it with the decision pins and the sample index
4. compare every decision (row, group, rest, confirmed group) with the golden model
   (`make_fpga_trial.golden`: ChipRef per chip -> board_partial -> chain_sum -> head_decide ->
   ConfirmState), check the pins = the register, the ADS1299 setup bytes byte for byte, no overlap,
   no chain stall (0x7FA bit 7)

Everything runs on one clock (FCLK0): 1 MHz = real time, 10 MHz = 10x faster. A negative control
(`--control`, `EMG_CONTROL=1`) breaks one bias on the head and must produce mismatches, so a PASS
cannot come from a blind comparison. The same host code runs in simulation (cocotb AXI master,
`fpga_v3/sim/test_fpga_v3.py`, ring of 256 samples so the refill wraps many times) and on the board
(PYNQ MMIO, `fpga_v3/host/run_v3.py`). Transfer: serial console only (`fpga/host/send_serial.py`), files
kept on the board's SD card between claims.

## Calibration on the microcontroller (Phase 5d, D18, D19)

A session, as the MCU runs it:

1. The chips run (with the general model loaded); the user follows prompts: Rest and each gesture. FORS-EMG:
   one trial, 12 gestures x 3 orientations, 8.1 s each (4.9 min), or one orientation (1.6 min); NinaPro: one
   repetition of 10 gestures and the rests between them.
2. After every read-out (`mcu_drdy` on every chip) the MCU reads each chip's raw frame (SPI 0x04, 4 ms per
   chip), checks the checksum and the counter (all chips the same read-out), joins the chips' sums (board 0's
   features first), adds the strength sums, and labels the window from the prompt: a window that does not lie
   inside one prompt, or is in the warm-up, is not used (`fpga_host_v3.window_labels`).
3. `cal_finish()`: mu' = rint(mean over the labels of the class means of F); a second pass over the stored
   windows makes q = clip(round((F - mu') / 2^k)) (the chip's rule) and the person's class sums and
   sum(q q^T) in exact integers; blend with the general statistics (share 0.8 NinaPro, 0.9 or 0.6 FORS-EMG);
   sigma, ridge, LDA by LU with partial pivoting; INT8 rows with power-of-2 scales; T_REST by the team's rule.
4. `cal_board_writes()`: per chip, the normalisation words then `golden_model.board_writes`; the MCU stops
   the chips, writes them (0.13 s per chip) and arms the chips again (the head last).

The general model (the "calibration pack", made offline from other people, kept in flash): k per feature,
class counts, class sums and the class-summed second moments (D x D): 17 KB for 8 electrodes, 35 KB for 12,
125 KB for 24. Working RAM (`cal_state`): 33 KB for 8 electrodes, 61 KB for 12, 191 KB for 24. Window store:
124 bytes per window for 8 electrodes (1.6 min of FORS-EMG calibration: 1,824 windows, 221 KB; 4.9 min:
663 KB, in flash on a small MCU). Code: 7 KB. About 0.15 M double-precision operations and D(D+1)/2 integer
multiply-adds per window: ~0.25-0.4 s on a Cortex-M4F at 48 MHz with software doubles (estimate, 60 cycles
per double operation; to be measured on the board).

Checks: the firmware's settings are identical to the Python pipeline's for every subject: FORS-EMG 19 of
19 (full and short calibration) and NinaPro 40 of 40, T_REST included (`mcu_fw/test_calib.py`). On the FPGA bench the PYNQ's ARM
runs the same C code (compiled there) on the chips' raw frames ("calibration in the loop",
`run_v3.py --calibrate`).

## The hand command on the chip (Phase 6, D22)

After confirm-M the head turns the confirmed group into a hand command (`emg_head_decide` steps 6-8; golden
model `golden_model.CommandState`; the rules come from the user-level study, `make_case_v3.py --switch-study`
.. `--switch-study3`):

* **start**: after Rest a group moves the hand only once it has been confirmed for `start` + 1 decisions
  (4: +0.2 s); **switch**: while another group moves the hand, `switch` + 1 (8: +0.4 s); the hand holds meanwhile.
  Rest stops the hand at once. `cmd_group` = the group moving the hand (0-5) or 6 = hold.
* **speed**: `cmd_speed` = min(ramp, min(255, S >> shift)), S = the strength sum of the read-out; the ramp starts
  at `step` on a new command and adds `step` per decision (43: full speed after 0.3 s); 0 on hold. The shift puts
  full speed at about half the user's median calibration gesture strength.
* **PWM**: `cmd_pwm` is high for `cmd_speed` of every 256 clock cycles (3.9 kHz at 1 MHz), for a motor driver.
* The settings are one word, 0x7E4, locked while the chips run; reset values (start 0, switch 0, shift 0, step
  255) make the command follow confirm-M at once at full speed. The command and speed are also in 0x7E8.

The microcontroller only calibrates (`cal_finish` with `pack.n_groups` = 3; Python reference
`make_case_v3.product_calibration`):

1. method C with every class (as Phase 5d): the full model and T_REST by the team's rule;
2. the full model on the stored calibration windows, gate at T_REST: each other group's recall;
3. the groups: G1 grip and G2 opening, plus the other group recalled best (ties: group order);
4. method C again on only these groups' classes and Rest (the pack keeps the general second moments per group,
   so they can be summed for any choice); four ways to quantize the rows (shift none, midrange, mean, the Rest
   row): the one whose chip decisions agree most often with the float model on the calibration windows, among
   those whose row shifts fit 4 bits;
5. T_REST x 1.5 (rounded up); the speed shift = the power of 2 nearest (median gesture strength / 2) / 255;
   the 0x7E4 word (start 4, switch 8, step 43).

Cost on the MCU: the calibration pack holds 7 group triangles instead of one D x D matrix: 49 KB for 8
electrodes, 106 KB for 12, 410 KB for 24 (was 17, 35, 125 KB; keeping G1, G2 and Rest in one triangle would
bring 24 electrodes to about 290 KB); working RAM +3 to +8 KB; code about 9 KB (was 5, x86 -Os); three more
passes over the stored windows: about 1.8 s instead of 0.5 s for 660 windows of 12 electrodes on a Cortex-M4F
at 48 MHz (estimate, as before). The Phase 5d entry point (`cal_run_flat`, used by the FPGA bench) is unchanged.

User-level results (NinaPro DB2, 40 subjects, LOSO, 1 calibration repetition, 3 groups, simulated hand, as
recorded): 83.0 % of movements clean with the float model of the rules (switch-study3). `make_case_v3.py
--chip-control` repeats it with the chip's exact command and speed (over the whole recording, not restarted at
each movement) next to the float model; on NinaPro it is still to be run (laptop). Live testing with users is
not possible in this project.

## Board-chain traffic

K + 1 = 14 words x 32 bits = 448 bits per decision, every 50 ms, whatever the number of electrodes.
Optional later saving (exact, no rounding change): shrink the word to the width the trained model
needs (about 22-24 bits), checked at calibration: about 25 % fewer bits.

## Verification so far

| Phase | Test | Result |
|---|---|---|
| 0 | `processor_flexibility` baseline: test_shift_norm, test_filter, test_emg_top, test_emg_chain | all pass (run on the laptop, 6 Dec 2026) |
| 1 | `tb/test_backend_model.py`: chained boards = `processor_predict` for every split of 8, 12, 24 electrodes; rest gate edges; models without Rest or with 5 classes; ties; confirm-M; widths; shift range | all pass |
| 2b | `tb/test_lda_mac.py`: `emg_lda_mac` alone = `board_partial` on 300 trials (C 1-8, K 0-13, all INT8 values incl. -128, head and non-head biases, largest sums), rows in order, weight addresses, exact timing, start ignored while busy. `tb/mutation_check.py lda_mac`: 8 planted bugs, all caught | all pass |
| 2c | `tb/test_chain_link.py`: 1, 2, 3 and 4 chained boards (`tb/tb_chain_link.v`), 150 decisions each: ids, head / tail, common start; every total = `chain_sum` (random K 0-13, mixed signs, sums at the 32-bit limits, boards finishing at random times); ready cleared together; exact timing. `tb/mutation_check.py chain_link`: 9 planted bugs, all caught | all pass |
| 2d | `tb/test_head_decide.py`: `emg_head_decide` alone = `head_decide` + `ConfirmState` on 40 runs x 60 read-outs (random settings; row shifts 0, 15 and random; full-range 32-bit totals; ties after shifts; strength at T_REST - 1, T_REST, T_REST + 1; invalid read-outs). `tb/mutation_check.py head_decide`: 10 planted bugs, all caught | all pass |
| 2d | `tb/test_backend.py`: the whole back end (`tb/tb_backend.v`: emg_lda_mac + emg_chain_link per board, emg_head_decide on the head) on 1, 2, 3 boards, splits 8, 5, 8+4, 4+8, 6+6, 4+4+4, 8+8+8, 8+2+2, a 13-class model quantized by `quantize_rows`: every decision = `processor_predict` (the ML team's model), confirm-4 = `ConfirmState`; 320 decisions | all pass |
| 2 | `bash run_test_backend.sh`: all of the above in one run (~2-4 min) | all pass |
| 3a | `bash run_test_frontend.sh` (~20-40 min): the team's front-end tests on one 1 MHz clock and one ADS1299 (C = 1-8): Stage 2 and the filter alone; the whole chip with the Python ADS1299 model (9 settings sets, 3 tests each: chip, settings incl. C = 9 refused and 0x7F2 gone, link); the whole chip with the Verilog ADS1299 model (ADS1299 / -6 / -4, missing channels, stuck / quiet / frozen electrodes, lead-off, lost sample, no DRDY, late DRDY, bad C, filter on); conversion 517 us (clock 2.5 % slow) and 555 us pass, 565 us must fail; DOUT 1.1 us late must fail. `tb/mutation_check.py spi_adc`: 7 planted bugs in the ADS1299 link, all caught | all pass (laptop, 7 Dec 2026) |
| 3b | `tb/test_cfg_regs.py` (`emg_cfg_regs` alone): reset values; 40 rounds of random values to every new register (exact widths on the outputs and the read-back); all 520 weights and 13 biases read back over SPI and through Stage 3's ports; lock while running (writes ignored, memories read 0 over SPI, Stage 3 unaffected, the team's settings still written); K = 0, 14, 15, 255, 65541 refused; a 13-class model loaded with `golden_model.board_writes` on every board of the splits 8, 8+4, 4+4+4 = `chip_back_end_model` as Stage 3 and the head see it. `test_emg_top.py settings`: the new settings over the real SPI link, K = 14 refused, lock. `tb/mutation_check.py cfg_regs`: 9 planted bugs | all pass |

| 3c | `tb/test_emg_top.py` (one chip, head and tail): ADS1299 model -> features = golden model -> every decision on the pins = `chain_decide` = `processor_predict` (13-class model loaded with `board_writes`, 551 writes), confirm-2 = `ConfirmState`, none in the warm-up, 0x7E8 = last decision, 0x7E9 = head + tail, MISO driven only while CS is low; link test: no read-out skipped (D9), slow and mixed reads get inverted checksums; B = 1 refused | all pass |
| 3c | `tb/test_chip_chain.py` (`tb/tb_chip_chain.v`): 2 and 3 complete chips, each with its own Verilog ADS1299, one MCU with a CS per board; splits 8+4, 4+4+4, 8+8+8, 8+2+2: armed boards wait for the head, every board's START at the same instants, ADS1299 rules kept, places found, MISO shared without a clash, every decision of the head = `chain_decide` over all electrodes = `processor_predict` (strength gate on the summed strength), confirm-2 = `ConfirmState`, no decision from other boards; a board not armed: no decision, the head sets chain_stall. The same 12 electrodes split 8+4 and 4+4+4 give identical decisions | all pass |
| 3c | `tb/mutation_check.py top`, `spi_slave`, `top_chain`: 10 planted wiring bugs (strength not sent, warm-up decides, feature copy not written, Stage 3 not started, stall always, 0x7E8 order, board runs unarmed, no common run, chain position swapped, MISO driven while CS high) | all caught |

| 4 | `run_test_ninapro.sh dry` (synthetic DB2-format data, 3 s, 2 chips) and a 20.5 s synthetic case on 2 chips (8+4) and 3 chips (4+4+4): features of every chip = `ChipRef` ("target": filter on, B 50, N 3, warm-up 10), every decision = `chain_decide` = `processor_predict`, confirm-4 | all pass |
| 4 | **Real NinaPro DB2**, subject 1 repetition 3 (method C), 20.5 s on 2 chips (8+4) and 3 chips (4+4+4): 820 / 1,230 feature read-outs = `ChipRef`, 400 decisions = `processor_predict`, confirm-4 = `ConfirmState`, ADS1299 rules kept | all pass (bit-exact) |
| 4 | **Real FORS-EMG** (`tb/fors_v3.py`), subject 6 trial 1, 12 gestures (12 rows, no Rest row, gate off), 24.5 s on 1 chip (8) and 2 chips (4+4): 490 / 980 feature read-outs = `ChipRef`, 480 decisions = `processor_predict`, confirm-4 = `ConfirmState`. LOSO over 19 subjects with the chip's arithmetic: groups 70.6 % -> 90.7 % after one calibration trial (the team's slides: 71.5 % -> 91.9 %) | all pass (bit-exact) |

| 5a | **FPGA bench in simulation** (`fpga_v3/sim/test_fpga_v3.py`: the whole FPGA design, `emg_axi_v3` with 3 unmodified v3 chips, 3 ADS1299 emulators, the MCU SPI master, a 256-sample ring, driven over AXI by the same host code as the PYNQ): every chip configured over SPI (299-581 writes each, C and K read back), real EMG streamed, every decision read from 0x7E8 by the bench. FORS-EMG subject 6 trial 1, 3 s, splits 8 and 4+4: 2 x 50 decisions; NinaPro DB2 subject 1 rep. 3, 2 s, splits 8+4 and 4+4+4: 2 x 30 decisions. All = golden model (row, group, rest, confirmed group), pins = register, ADS1299 setup bytes received byte for byte, no underrun / overlap / chain stall. Negative control (one bias broken on the head): 20 of 20 decisions differ on 8 and 4+4, as predicted | all pass (bit-exact) |

| 5b | **Vivado build** (`fpga_v3/build.tcl`, Vivado 2026.2, XC7Z020-1): placed and routed, all timing met (setup +72.4 ns, hold +0.016 ns at 10 MHz; longest path in the filter, ~36 MHz possible). One chip: 3,491 LUTs, 3,014 FFs, 4 RAMB36 + 2 RAMB18, 1 DSP (head); the classifier (Stage 3, chain, head) 334 LUTs / 698 FFs. Laptop rerun of 5a (FORS 1.5 s, split 8) and the negative control: identical to here | pass |

| 5c | **On the PYNQ-Z2** (`run_v3.py`, 8 Dec 2026): FORS-EMG subject 6 trial 1 (24.5 s, share 0.8), splits 8 and 4+4, at 10 MHz and at 1 MHz (real time: 24.5 s of EMG in 25.6 s): 4 x 480 decisions, 0 mismatches, ADS1299 setup, pins, no underrun / overlap / stall; groups 90.4 %, confirmed 90.8 % on both splits and both clocks. Negative control: 457 of 480 decisions differ on 8 and 4+4 | pass (bit-exact on hardware) |

| 5c | **On the PYNQ-Z2, all 19 FORS-EMG subjects** (trial 1 slice, share 0.9, 10 MHz), splits 8 and 4+4: 19 of 19 PASS, 18,240 decisions, 0 mismatches, identical on 1 and 2 chips; groups 94.1 +/- 4.1 %, confirmed 91.5 +/- 4.3 % (slices). The board's serial console stopped answering afterwards (being investigated; not a chip result) | pass |

| 5c | **On the PYNQ-Z2, real time and NinaPro**: all 19 FORS-EMG subjects on 4+4 at 1 MHz: 19 of 19 PASS, 9,120 decisions, 0 mismatches, 24.5 s of EMG in 25.6 s each. NinaPro subjects 21-40 (rep. 3 slice, gate D17): 8+4 and 4+4+4 at 10 MHz (run twice, identical) and 4+4+4 at 1 MHz (20.5 s in 21.8 s each): 20 of 20 PASS on every run, 24,000 decisions, 0 mismatches. Hardware total 53,280 decisions, 0 mismatches. Subjects 1-20: done on 8 Dec 2026, see "Phase 5 complete" below | pass (bit-exact on hardware) |

| 5c | **Phase 5 complete** (9 Dec 2026): NinaPro subjects 1-20 on 8+4 and 4+4+4 at 10 MHz (with 21-40 again: 40 of 40 PASS, 32,000 decisions, 0 mismatches; groups on the slice 59.8 +/- 11.2 %) and on 4+4+4 at 1 MHz (20 of 20 PASS, 8,000). **Hardware total: 77,280 decisions (each subject, split and clock once), 0 mismatches**: FORS-EMG 19 subjects x {8 @ 10 MHz, 4+4 @ 10 MHz, 4+4 @ 1 MHz} + subject 6 (share 0.8); NinaPro 40 subjects x {8+4 @ 10 MHz, 4+4+4 @ 10 MHz, 4+4+4 @ 1 MHz} | pass (bit-exact on hardware) |

| 5d | **Raw read-out (D18)**: `test_emg_top.py link`: a raw frame (SPI 0x04) read right after data-ready = the 0x01 frame's counter and flags, 0x7FB and the golden model's strength sum (> 2^16, so the top byte is used) and all 40 window sums; a slow raw read over a new read-out and a raw read during Stage 2 get an inverted checksum. `test_chip_ninapro.py` (real EMG, a raw read of every board after every read-out): FORS-EMG 4+4 118 and NinaPro 4+4+4 177 raw frames = ChipRef, bit for bit. Planted bugs: 7 new (byte order, read address, strength top bits, checksum rule, checksum span, source of the sums, lowest bit), all caught. Front-end regression rerun: all pass (t3 after a test-setup fix: the 2^16 check applies only where the window can reach it) | all pass |

| 5d | **MCU firmware (D19)** `mcu_fw/test_calib.py`: the firmware's settings = the Python pipeline's for 19 of 19 FORS-EMG subjects, full (4.9 min) and short (1.6 min) calibration, splits 8 and 4+4 | all identical |

| 5d | **Calibration in the loop, FPGA bench in simulation** (`test_fpga_v3.py --calib`, FORS-EMG subject 6, 3 prompts, 2 chips): 90 raw frames read over the bench's SPI master, 0 lost, 24 labelled windows; the firmware (calib.c, compiled on the host) computed settings identical to the Python pipeline's; the test recording with them: 20 of 20 decisions = golden | pass (bit-exact) |

| 5d | **Calibration in the loop on the PYNQ-Z2** (`run_v3.py --calibrate --real`, FORS-EMG subject 6, 1 MHz): splits 8 and 4+4 PASS: 1,949 raw frames, 0 lost, 1,674 labelled windows, firmware settings = Python pipeline, 480 of 480 test decisions bit-exact. Two bench (not chip) bugs found and fixed on the way: (1) the host refilled the sample ring 2,048 samples at a time, ~0.25 s of AXI writes at 1 MHz, and missed 5 read-outs at every refill (diagnosed from the counter jumps; reproduced in simulation with full-size refills); it now refills 128 samples at a time between frame reads; (2) the calibration loop now stops at the recording's last read-out. The host also waits to see an SPI transfer busy before trusting 'done' (the ARM posts its writes); this was suspected first, was not the cause, and stays as a safeguard | pass (bit-exact on hardware) |
| 6 | **Hand command (D22)**: `tb/test_head_decide.py` now also checks `cmd_group` and `cmd_speed` against `CommandState` after every read-out and the PWM high count over 256 cycles (100 runs: reset values, the product values, direct switches with slow ramps, random settings; strengths at the speed limit and the full 31-bit range). `mutation_check.py head_decide`: 7 new planted bugs (switch counted from the output, command one decision early, ramp not restarted, saturation at 511, waiting group counted as moving, Rest not stopping the hand, PWM one cycle long); `cfg_regs`: 3 new (0x7E4 written while running, a speed-step bit, reset step); `top`: 2 new (speed missing from 0x7E8, start and switch swapped). `test_cfg_regs.py`, `test_emg_top.py` (command and speed on the pins and in 0x7E8 = golden), `test_backend.py`, both regressions (19 Dec 2026: all pass, all 9 mutation sets caught). `test_chip_ninapro.py` writes the product 0x7E4 and checks `cmd_group` / `cmd_speed` = `CommandState` on every decision: `run_test_ninapro.sh dry` pass (50 decisions, the hand moving on 26); with a planted bug (start delay = switch delay) it fails at decision 18. `CommandState` = the user-study rule (`apply_rules`) on 400 random streams | all pass, all caught |
| 6 | **Product calibration (D22)** `mcu_fw/test_calib.py --ninapro --product`: the firmware's settings, 0x7E4 included, = `make_case_v3.product_calibration` (synthetic DB2-format data, 3 subjects x 4 test repetitions, every other group and three of the four weight shifts picked); the Phase 5d path unchanged (identical). Real NinaPro: to run on the laptop | identical (synthetic) |

## Open items

1. ~~One clock~~ done in Phase 3a (D7): checked against the datasheet and measured, see "The ADS1299
   link at 1 MHz". Remaining condition: an external ADS1299 clock must be >= 1.85 MHz.
2. ~~Remove multi-device support~~ done in Phase 3a (D8).
3. **Dead-channel flags** are reported but do not change the decision (as in the golden model).
4. `tb/check_compat.py` imports `lda_golden_model_original.py`, which is not in the repository
   (inherited from `processor_flexibility`).
5. Optional: board-chain word width below 32 bits (see Board-chain traffic).
6. Frame format to the MCU keeps 3 dead-mask bytes although only 8 channels exist (the upper two are
   0), so the team's MCU tools still work. Could shrink to 1 byte later.
