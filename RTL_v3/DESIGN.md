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
| D12 | Decision pins `dec_valid`, `conf_group[2:0]`, `dec_rest`; the decision also in the frame and at 0x7E8 | A prosthesis can be driven straight from the head chip | 6 Dec 2026, team (Phase 3c) |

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
| 0x7E8 | last decision {conf_group, dec_rest, dec_group, dec_row}, read only | 11 | - (Phase 3c) | - |
| 0x7E9 | chain position {is_head, is_tail, id}, read only | 4 | - (Phase 3c) | - |

* Every board gets the head's settings too (rows, Rest, gate, M, T_REST): which board is the head is
  set by the wiring, not by the model.
* While the core runs (`cfg_lock` = `core_en` now, the chain's `run` in 3c) writes to 0x100-0x41C and
  0x7E0-0x7E3 are ignored, so one decision never mixes two models; weights and biases then read 0 over
  SPI because Stage 3 owns the memories' read port. The team's settings keep their old behaviour.
* A full model is 551 writes on an 8-electrode board (520 weights + 13 biases + 13 rows + 5
  registers): about 0.13 s at ~230 us per SPI write. Packing 4 weights per write is a possible later
  saving.
* The frame's rest flag (bit 0) compares this board's own 21-bit strength sum with the 32-bit T_REST,
  zero-extended: the same result as before for every T_REST below 2^21.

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
