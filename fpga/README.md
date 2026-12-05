# FPGA test: 1-3 chained LDA boards on a PYNQ-Z1 / Z2, driven from Python

One to three copies of the chip (`RTL/emg_top.v`, **unmodified**) run on the FPGA as a chain
(head, middle, tail). The Zynq's ARM core (PYNQ, Python) loads a trial, decides how many boards
there are and which electrodes each board gets (the split), starts it and reads back every decision.
Everything in `fpga/` is test fixture; only `RTL/` is the chip.

```
Python on the PYNQ ──AXI──> emg_axi ─┬─ config memory   (up to 512 writes: per-board μ, k, W', b', settings)
                                     ├─ 3 sample memories (one per board, 16384 samples x 8 electrodes, 8-bit)
                                     ├─ emg_bench: config loader, 3 x fake ADC (SPI), 1-3 chained chips
                                     └─ decision memory  (class + sample index of every decision)
```

The chips run on a 10 MHz clock from the Zynq, gated down to their real 256.4 kHz
(or left at 10 MHz in fast mode; the chip only sees clock edges, so the results are the same).

**The split is a runtime choice.** `run_trial.py` puts electrodes `0..c0-1` in board 0's sample
memory, the next `c1` in board 1's, and so on (like plugging electrodes into boards), and writes each
board its channel count and its slice of the model. The bitstream is the same for every split.

## Files

| Path | Runs on | What it is |
|---|---|---|
| `rtl/emg_axi.v` | FPGA | AXI4-Lite registers and the memories (top of the PL design) |
| `rtl/emg_bench.v` | FPGA | config loader, the 1-3 chips in a chain, the sample streams, decision capture |
| `rtl/emg_clk_gate.v` | FPGA | 10 MHz → chip clock (BUFGCE) |
| `rtl/fpga_pod.v` | FPGA | fake 8-channel ADC with the same SPI timing as the testbench model |
| `constraints/pynq.xdc`, `build.tcl` | laptop (Vivado) | LED pins; project, block design and bitstream |
| `host/run_trial.py` | PYNQ | loads a trial with any split, runs it, compares with the golden model |
| `host/control.py` | PYNQ | negative control: a deliberately broken config must change the answers |
| `host/make_trial.py` | laptop | FORS-EMG trial (needs `archive/`) |
| `host/make_trial_ninapro.py` | where NinaPro is (e.g. Colab) | NinaPro DB2 trial, all 12 electrodes (uses `RTL/tb/ninapro_prepare.py`) |
| `host/term.py`, `host/send_serial.py` | lab server | serial console and file transfer to the PYNQ when it has no network |
| `host/trials/*.npz` | | trial files |
| `sim/tb_fpga.v`, `sim/make_sim.py` | laptop or lab server | simulation of the whole FPGA design through the AXI port, any trial and split |

The chip RTL is read from `../RTL`, so keep the whole repo, not just this folder.

## 1. Simulate first (Icarus Verilog)

From `fpga/`:
```
python3 sim/make_sim.py host/trials/trial_s6_t1.npz --split 4,4 --max-samples 3000
python3 sim/make_sim.py host/trials/ninapro_s1_r3.npz --split 4,4,4
```
It packs the trial exactly as `run_trial.py` does, builds `tb_fpga` and ends with
`FPGA_TOP PASS: n decisions equal to the golden model (k boards)`.

## 2. Build (Vivado GUI, 2020.x or newer)

**Tools → Run Tcl Script…** → `fpga/build.tcl` (or `cd fpga && vivado -mode batch -source build.tcl`).
Outputs in `fpga/out/`: `emg_fpga.bit` and `emg_fpga.hwh` (**both** go to the board, same name),
`timing.txt` (WNS / WHS must be ≥ 0) and `utilization.txt`.

## 3. Make a trial

```
python3 fpga/host/make_trial.py 6 1                                         # FORS-EMG, 8 electrodes
python3 fpga/host/make_trial_ninapro.py --data /content/db2 --test 1 --rep 3  # NinaPro DB2, 12 electrodes
python3 fpga/host/make_trial_ninapro.py --data /content/db2 --test 1 --rep 3 --calib 1   # + method C
```
Each trial is the most active 4096 samples of each of the 4 gestures (16384 samples), the model
(μ, k, W', b') and the golden decision of every stride.

## 4. Run on the PYNQ

Copy `emg_fpga.bit`, `emg_fpga.hwh`, `host/run_trial.py`, `host/control.py` and the trial files into
one folder on the board, then (add `sudo` if you are not root):
```
python3 run_trial.py ninapro_s1_r3.npz --split 8,4            # one split, every decision printed
python3 run_trial.py ninapro_s1_r3.npz --split all --quiet    # all 51 splits of 12 electrodes over 1-3 boards
python3 run_trial.py ninapro_s1_r3.npz --split 4,4,4 --real   # real time, 256 kHz
python3 control.py ninapro_s1_r3.npz --split 4,4,4            # must print AS PREDICTED
```
`BIT-EXACT` means the hardware gave exactly the golden model's answers.

## Registers (for writing your own Python)

| Address | Name | |
|---|---|---|
| 0x00000 | CTRL | [0] run (0 = reset, 1 = start), [1] fast |
| 0x00004 | STATUS | [0] config done, [1] done, [2] overrun, [25:16] decisions so far |
| 0x00008 | NSAMP | samples to play (≤ 16384) |
| 0x0000C | NCFG | config writes (≤ 512) |
| 0x00010 | NWANT | decisions to record before done (≤ 1023) |
| 0x00014 | NB | boards in the chain, 1-3 |
| 0x0001C | ID | reads 0x454D4702 |
| 0x01000 + 8i | CFG | write i: data, then +4: board << 12 \| addr |
| 0x02000 + 4i | DEC | decision i: sample count << 16 \| class |
| 0x20000 · (j+1) + 8i | SAMPLES | board j, sample i: electrodes 0-3, then +4: 4-7 (first in the top byte) |

The block is at 0x40000000 (512 KB). Change CFG, NB and SAMPLES only while run = 0.
