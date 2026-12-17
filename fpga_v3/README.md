# FPGA test of the v3 chip: 1-3 chained chips on a PYNQ-Z1 / Z2 (Phase 5)

One to three copies of the v3 chip (`RTL_v3/emg_top.v`, **unmodified**) run on the FPGA as a chain.
Around them, the FPGA holds what the real system has around the chip: one ADS1299 per chip, the
microcontroller's SPI and the electrodes' data. The Zynq's ARM core (PYNQ, Python) plays the
microcontroller: it configures every chip over SPI, exactly as the MCU will, streams real EMG into the
ADS1299 emulators and checks every decision against the golden model. Everything in `fpga_v3/` is test
fixture; only `RTL_v3/` is the chip.

```
Python on the PYNQ ──AXI──> emg_axi_v3 ─┬─ sample ring buffer (4096 samples x 24 slots, 16-bit codes)
  (= the MCU + the                      ├─ SPI master (the MCU's SPI, one CS per chip; same timing as
     electrodes)                        │  RTL_v3/tb/mcu_model.py)
                                        ├─ emg_bench_v3: 3 x ADS1299 emulator  <──SPI──>  3 x v3 chip, chained
                                        └─ decision log (1024 entries: every decision, read from 0x7E8
                                           over SPI by the bench after each dec_valid, plus the pins)
```

**One clock.** The whole bench and the chips run on FCLK0. `run_v3.py --real` sets it to 1 MHz, the
chip's real clock (real time: 1 s of EMG takes 1 s); the default is 10 MHz (10x faster). The chips only
see clock edges, so the decisions are the same; running both is a check of exactly that.

**The ADS1299 emulator** (`rtl/ads1299_emu.v`) answers the chip as the real ADS1299 does in single-shot
mode: START → conversion (504 clocks = 504 µs at 1 MHz, tSETTLE at the 8 kSPS setting) → DRDY low → RDATA → 24-bit status word C00000h and 8 x 24-bit channels on DOUT. It also logs
the command bytes the chip sends before the first START (SDATAC, the register writes, RDATAC), so the
test checks the chip's ADS1299 setup byte for byte.

**The split is a runtime choice** (8, 4+4, 8+4, 4+4+4, ...): the host puts board j's electrodes in board
j's slots and sends each board its own settings over its own chip select. The bitstream is the same.

## Files

| Path | Runs on | What it is |
|---|---|---|
| `rtl/emg_axi_v3.v` | FPGA | AXI4-Lite registers, ring buffer, decision log (top of the PL design) |
| `rtl/emg_bench_v3.v` | FPGA | the 3 chips, chained by the runtime board count; sample feed; SPI arbitration |
| `rtl/ads1299_emu.v` | FPGA | ADS1299 emulator (single-shot, RDATA, command log) |
| `rtl/mcu_spi_master.v` | FPGA | the microcontroller's SPI master |
| `constraints/pynq.xdc`, `build.tcl` | laptop (Vivado) | LED pins; project, block design, bitstream, reports |
| `host/make_fpga_trial.py` | laptop / Colab | case file → trial file (settings writes, samples, golden decisions) |
| `host/fpga_host_v3.py` | PYNQ and simulation | the "microcontroller": configure, arm, feed, collect, compare |
| `host/run_v3.py` | PYNQ | runs trial files, prints and logs the results (`results_v3.txt`) |
| `sim/test_fpga_v3.py` | laptop / lab server | the whole FPGA design in Icarus, driven by the same `fpga_host_v3.py` |
| `host/make_calib_trial.py` | laptop / Colab | (Phase 5d) a calibration-in-the-loop trial: calibration recording + prompts, the general model, the firmware's calibration pack, the test recording, the expected settings and decisions |
| `host/calib_fw.py` | PYNQ and simulation | (Phase 5d) the MCU firmware (`../mcu_fw/calib.c`), compiled with gcc where it runs, as a Python callable |

`../fpga/host/send_serial.py` and `../fpga/host/term.py` (serial transfer and console) are reused as is.

## 1. Simulate first (Icarus + cocotb, from the repository root)

```
python3 RTL_v3/tb/fors_v3.py --case 6 --trial 1
EMG_SECONDS=1.5 python3 fpga_v3/sim/test_fpga_v3.py RTL_v3/tb/cases/fors_s6_t1.npz 8
```
It ends with `ALL SPLITS BIT-EXACT through the FPGA bench`. The simulation uses a 256-sample ring so
the refill is exercised many times. More splits: add them (`8 4+4`); a NinaPro case: `8+4 4+4+4`.

## 2. Build (Vivado 2020.x or newer)

Tcl console: `cd C:/BTP/btp_fpga/BTP-Project/fpga_v3` then `source build.tcl`
(or `cd fpga_v3; vivado -mode batch -source build.tcl`). Outputs in `fpga_v3/out/`:
`emg_v3.bit` and `emg_v3.hwh` (**both** go to the board), `timing.txt` (WNS and WHS must be ≥ 0),
`utilization.txt`, `utilization_hier.txt` (one chip = `u_bench/brd[0].u_chip`).
Power estimate (after the build, no new build): `source power.tcl` in the Tcl console (or
`vivado -mode batch -source power.tcl`) writes `out/power_10MHz.txt` (the build clock, the worst case) and
`out/power_1MHz.txt` (the chip's real clock); the row of `u_bench/brd[0].u_chip` in "By Hierarchy" is one chip.
Vivado's default switching activity (12.5 %), so a rough number; the Zynq processor dominates the total.

## 3. Make trial files

```
python3 fpga_v3/host/make_fpga_trial.py RTL_v3/tb/cases/fors_s6_t1.npz --splits 8 4+4
python3 fpga_v3/host/make_fpga_trial.py ninapro_s1_r3.npz --splits 8+4 6+6 4+4+4     (in Colab; never commit it)
```

## 4. Copy to the board (serial, no network)

On vlsi126, while the board is claimed (`fpga-claim`) and its console shows a shell prompt:
```
python3 send_serial.py /dev/ttyUSB2 /home/xilinx/semg_v3 emg_v3.bit emg_v3.hwh run_v3.py fpga_host_v3.py fors_s6_t1_fpga.npz
```
About 8-11 kB/s. The files stay on the board's SD card between claims, so the bitstream is sent once;
later claims only send new trial files.

## 5. Run on the board (as root, in the PYNQ venv)

```
cd /home/xilinx/semg_v3
python3 run_v3.py fors_s6_t1_fpga.npz                   # 10 MHz, every split in the trial
python3 run_v3.py fors_s6_t1_fpga.npz --real            # 1 MHz: real time
python3 run_v3.py *_fpga.npz --quiet                    # one line per run
```
`PASS` means: every decision (row, group, rest, confirmed group) and the decision pins equal the golden
model's, the ADS1299 setup bytes arrived, no underrun, no decision overlap, no chain stall.
Every result line is appended to `results_v3.txt` (bring it back with `term.py` / `cat`).

## 6. Calibration in the loop (Phase 5d)

The chips run the calibration recording (the prompts the user would follow) with the general model loaded.
After every read-out the ARM, playing the microcontroller, reads every chip's raw frame (SPI 0x04: the window
sums before the 8-bit scaling), labels the window from the prompts and gives the windows to the MCU firmware
(`mcu_fw/calib.c`, compiled on the board with gcc); the firmware's settings are written to the chips and the
test recording runs with them. PASS = the firmware's settings equal the Python pipeline's, no raw frame lost,
and every test decision equals the golden model's with that model.

```
python3 fpga_v3/host/make_calib_trial.py fors RTL_v3/tb/cases/fors_s6_t1.npz --subject 6 --splits 8 4+4
python3 fpga_v3/sim/test_fpga_v3.py --calib <a short trial: --cal-prompts 3 --cal-seconds 1.5 --seconds 1.5> 4+4
```
On the board (copy `calib.c`, `calib.h`, `calib_host.c`, `calib_fw.py` and the `*_calib.npz` too):
```
python3 run_v3.py fors_s6_t1_calib.npz --calibrate --real
```

## Registers (byte offsets in the 512 KB block at 0x40000000)

| Address | Access | Contents |
|---|---|---|
| 0x00 | rw | CTRL: [0] run (0 = chips and bench in reset), [2:1] boards 1-3, [3] decision read-out on, [4] last sample written |
| 0x04 | r | STATUS: [0] underrun, [1] SPI busy, [2] run, [3] done, [4] decision overlap |
| 0x08 | rw | AVAIL: samples written so far |
| 0x0C | r | IDX: samples sent to the chips so far |
| 0x10 | r | NDEC: decisions logged |
| 0x14 | r | ID = 0x454D4733 ("EMG3") |
| 0x18 | rw | SPI: [7:0] bytes (1-255), [9:8] board, [16] start; read [0] busy |
| 0x20-0x2C | rw | SPI TX bytes 0-15 (first byte in bits 31:24 of 0x20); later bytes are 0 |
| 0x30-0x3C | r | SPI RX bytes |
| 0x40 | r | log2 of the ring size |
| 0x44 | r | DRDY: [2:0] the chips' data-ready pins (a read-out is published; a read on that chip clears it) |
| 0x3000 + 4 i | r | every byte received in the last host transfer, 4 per word, byte 4i in bits 31:24 (a raw frame) |
| 0x1000 + 0x100 j + 4 i | r | ADS1299 emulator j: command bytes received (4 per word) |
| 0x1080 + 0x100 j | r | emulator j: number of command bytes |
| 0x2000 + 4 i | r | decision i mod 1024: [31] valid, [30:28] conf pins, [27] rest pin, [26:24] confirmed group, [23] rest, [22:20] group, [19:16] row, [15:0] sample index |
| 0x40000 + 64 s + 4 w | w | ring slot s, word w (0-11): electrodes slot 2w (bits 31:16) and 2w+1 (15:0); board j's channel c is slot 8j + c |
