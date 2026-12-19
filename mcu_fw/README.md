# Calibration firmware for the microcontroller (Phase 5d, Phase 6)

The v3 chips classify on their own. The microcontroller only **calibrates** a new user (method C, the ML
team's method) and writes the result into the chips over SPI. This folder is that firmware, in portable C99
(no dynamic memory, no vendor library), plus its checks. Design record: `RTL_v3/DESIGN.md` D18, D19, D22,
"Calibration on the microcontroller" and "The hand command on the chip".

Since Phase 6 (D22) the chip also turns its decisions into the hand command (start and switch delays, speed
from the squeeze strength with a 0.3 s ramp, a PWM pin). The firmware still only calibrates: with
`pack.n_groups = 3` (the product calibration) `cal_finish` picks the user's 3 groups (grip, opening and the
other group recalled best), makes the model on their classes, picks the weight shift that agrees best with the
float model, raises T_REST by 1.5 and sets the hand command word 0x7E4 (speed shift from the user's median
gesture strength). With `n_groups = 0` it is the Phase 5d method C, unchanged.

Reference MCU: **Ambiq Apollo3 Blue** (Cortex-M4F, ~6 uA/MHz, 384 KB SRAM, 1 MB flash, BLE). Any MCU with an
SPI master (mode 0, at most 250 kHz) and a few tens of KB of RAM works; build with `-DCAL_DMAX=40` for one
chip (8 electrodes), 60 for two, 120 (default) for three.

| File | What it is |
|---|---|
| `calib.h`, `calib.c` | the firmware: `cal_begin`, `cal_add_window` (one per read-out, during the session), `cal_finish` (method C; with `n_groups` > 0 the product calibration), `cal_board_writes` (the settings of chip j, 0x7E4 included) |
| `calib_host.c` | flat-array entry points for the host tests and the FPGA's ARM core (not part of the MCU build): `cal_run_flat` (Phase 5d, the FPGA bench) and `cal_run_flat2` (the product calibration) |
| `test_calib.py` | the firmware against the evaluated Python pipeline, every subject: the settings must be identical |

## A session on the MCU

```c
static cal_state st;                       /* 35 KB for 8 electrodes (CAL_DMAX = 40) */
static uint8_t store[240 * 1024];          /* 124 bytes per window for 8 electrodes */
cal_begin(&st, &pack, store, sizeof store);          /* pack: the general model, in flash (49 KB for 8
                                                        electrodes: 7 group triangles); n_groups = 3,
                                                        fixed_groups = 0x3, cmd 4 / 8 / step 43 */
/* every 50 ms, after mcu_drdy: read every chip's raw frame (SPI 0x04), join the chips' sums,
   add the strength sums, label the window from the prompt (-1: not used) */
cal_add_window(&st, label, strength, F);
/* when the prompts are done */
cal_model m;
cal_finish(&st, &m);
/* stop the chips (0x7F1 = 0 on the head), then for every chip j: */
n = cal_board_writes(&m, split, nb, j, 4, addr, value, max);   /* SPI 0x02 each */
/* arm the chips again: the others first, the head last */
```

## Checks

```
python3 mcu_fw/test_calib.py --fors                          FORS-EMG, 19 subjects, full calibration trial
python3 mcu_fw/test_calib.py --fors --cal-orient rest        the short calibration (one orientation)
python3 test_calib.py --ninapro --data /content/db2 --cache /content/v3cache    NinaPro, 40 subjects (Colab)
python3 mcu_fw/test_calib.py --ninapro --product --data DB2 --cache v3cache      the product calibration (D22)
```
Each ends with `ALL IDENTICAL` when the firmware's settings equal the Python pipeline's for every subject.
On the FPGA, `fpga_v3/host/run_v3.py --calibrate` runs this same C code on the PYNQ's ARM with the chips'
raw frames (calibration in the loop).
