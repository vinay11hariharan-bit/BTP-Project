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
| D3 | Front end = `processor_flexibility` (ADS1299 link, 5-biquad filter, N banks of B samples (150 ms every 50 ms), 24-bit mu', signed k, rest sum, dead and lead-off flags, warm-up, SPI link) | The agreed "target" design of the golden model, already verified (39 regression runs) | golden model, target preset |
| D4 | 13 classes (12 gestures + Rest), one INT8 row each, one power-of-2 scale per row, 6-group table, Rest gate, confirm-M | Slides 39-40, 56-60: the evaluated design ("as it would ship") | ML study |
| D5 | The board chain carries all K row sums (no K-1 differences) plus the rest sum: K + 1 words per decision | The chip then equals `processor_predict` bit for bit; K-1 would save 1 word in 13 (7 %) but round the difference rows differently | 6 Dec 2026, team |
| D6 | Confirm-M acts on the group (not the gesture); M = 4 by default, a setting 1-15 | Slides 40, 57-58 | 6 Dec 2026, team |

## The back end, block by block

```
 Board j (each)                         Board chain                     Head board
 q_j = its 5*C_j INT8 features   ──▶    D_c = Σ_j p_c(j)   (K words)   1. S_c = D_c << sh_c       per-row power-of-2 scale
 p_c(j) = Σ_f Wq[c,f] * q_f             R   = Σ_j R_j      (1 word)    2. row = argmax_c S_c      ties -> lower row
        (+ bq[c] on the head only)                                      3. if R < T_REST -> Rest     strength gate
 R_j = its rest sum (Σ SABS)                                            4. group = table[row]       12 gestures -> 6 groups + Rest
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

## Widths

| Quantity | Range | Bits |
|---|---|---|
| Feature q, weight Wq | -128 .. 127 (Wq may be -128) | 8 |
| One board's share, 8 electrodes, no bias | at most 40 x 128 x 128 = 655,360 | 21 |
| Board-chain word (3 full boards + bias) | 3 x 655,360 = 1,966,080 + bias; the bias must keep the sum inside 32 bits (checked at calibration) | 32 |
| Head score S_c = D_c << sh_c | sh_c <= 15 | 47 |
| Rest sum R (24 electrodes, 4 banks of 100) | far below 2^31 | 32 |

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

## Open items

1. **One clock (Phase 3).** The ADS1299 frame is 216 bits; at one 1 MHz clock (SCLK = 500 kHz) the read
   takes 432 µs after a ~504 µs single-shot conversion: 936 µs of the 1 ms sample period. To be checked
   against the ADS1299 timing in Phase 3 (alternative: continuous-conversion mode).
2. **Remove multi-device support** from `emg_spi_adc` (CMAX = 8, one device), per D2.
3. **Dead-channel flags** are reported but do not change the decision (as in the golden model).
4. `tb/check_compat.py` imports `lda_golden_model_original.py`, which is not in the repository
   (inherited from `processor_flexibility`).
5. Optional: board-chain word width below 32 bits (see Board-chain traffic).
