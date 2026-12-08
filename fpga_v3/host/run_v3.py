"""
run_v3.py - run FPGA trials on the PYNQ board with the v3 bench (Phase 5). Runs ON the board.

Put these in one folder on the board: emg_v3.bit, emg_v3.hwh, run_v3.py, fpga_host_v3.py and the trial
files (*_fpga.npz, made by make_fpga_trial.py). Then (as root, in the pynq-venv):

    python3 run_v3.py fors_s6_t1_fpga.npz                    every split stored in the trial, fast (10 MHz)
    python3 run_v3.py ninapro_s1_r3_fpga.npz --split 4+4+4   one split
    python3 run_v3.py *.npz --real                           real time: the chips at 1 MHz
    python3 run_v3.py *.npz --quiet                          one summary line per run
    python3 run_v3.py fors_s6_t1_fpga.npz --control          negative control: one bias broken, must FAIL

Every run: the chips are reset, every board is configured over its own SPI chip select (exactly the
writes a microcontroller would send), the samples are streamed into the ring buffer, the boards are armed
(the head last), and every decision of the head is read back (the bench reads 0x7E8 over SPI after each
decision) and compared with the golden model's. One line per run is also appended to results_v3.txt.
"""
import argparse
import asyncio
import time
from pathlib import Path

import numpy as np

import fpga_host_v3 as H


class PynqBus:
    """fpga_host_v3's bus on PYNQ's MMIO (the calls are synchronous; async only to share the host code)."""

    def __init__(self, bit, mhz):
        from pynq import MMIO, Overlay                          # only on the board
        self.ol = Overlay(bit)
        self.mhz = None
        try:
            from pynq import Clocks
            Clocks.fclk0_mhz = mhz
            self.mhz = float(Clocks.fclk0_mhz)
        except Exception as e:                                   # older PYNQ: keep what the overlay set
            print(f"could not set FCLK0 ({e}); using the bitstream's 10 MHz")
        base = self.ol.ip_dict["emg"]["phys_addr"] if "emg" in self.ol.ip_dict else 0x40000000
        self.mm = MMIO(base, 0x80000)
        ident = self.mm.read(0x14)
        assert ident == 0x454D4733, f"ID {ident:#x}: not the v3 bench; load emg_v3.bit (with emg_v3.hwh beside it)"

    async def read(self, addr):
        return int(self.mm.read(addr))

    async def write(self, addr, value):
        self.mm.write(addr, int(value) & 0xFFFFFFFF)

    async def write_block(self, addr, words):
        words = np.asarray(words, np.uint32)
        arr = getattr(self.mm, "array", None)                   # numpy view of the mapping (as run_trial.py)
        if arr is not None and arr.dtype == np.uint32:
            arr[addr // 4: addr // 4 + len(words)] = words
        else:
            for i, v in enumerate(words):
                self.mm.write(addr + 4 * i, int(v))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials", nargs="+")
    ap.add_argument("--split", default=None, help="e.g. 8+4; default: every split stored in the trial")
    ap.add_argument("--real", action="store_true", help="the chips at 1 MHz (real time) instead of 10 MHz")
    ap.add_argument("--bit", default="emg_v3.bit")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--control", action="store_true",
                    help="negative control: break one bias on the head; every run must then show mismatches")
    a = ap.parse_args()
    bus = PynqBus(a.bit, 1.0 if a.real else 10.0)
    mode = "real time" if a.real else "fast (10x)"
    print(f"FCLK0 = {bus.mhz} MHz ({mode}); the chips' decisions do not depend on the clock")
    bench = H.Bench(bus, log=(lambda *_: None) if a.quiet else print)
    all_ok = True
    tot = {}                                                    # split -> per-file results (for the TOTAL lines)
    with open("results_v3.txt", "a") as log:
        for path in a.trials:
            trial = dict(np.load(path))
            splits = [a.split] if a.split else [str(s) for s in trial["splits"]]
            for s in splits:
                split = tuple(int(c) for c in s.split("+"))
                t0 = time.time()
                if a.control:
                    bad, row = H.control_trial(trial, split)
                    res = await bench.run(bad, split)
                    ok = res["mismatches"] > 0
                    line = (f"{Path(path).name} split {s} CONTROL (bias of row {row} broken): {res['mismatches']} of "
                            f"{res['expected']} decisions differ from the golden model -> "
                            f"{'AS PREDICTED' if ok else 'NOT DETECTED (the comparison is blind!)'}")
                    all_ok &= ok
                    print(line)
                    log.write(time.strftime("%Y-%m-%d %H:%M ") + line + "\n")
                    continue
                res = await bench.run(trial, split)
                dt = time.time() - t0
                emg_s = len(trial["codes16"]) / 1000
                line = (f"{Path(path).name} split {s}: {'PASS' if res['ok'] else 'FAIL'} - {res['decisions']} decisions "
                        f"(golden {res['expected']}), {res['mismatches']} mismatches, groups {res['group_accuracy']:.1f} %, "
                        f"confirmed {res['confirmed_accuracy']:.1f} %; {emg_s:.1f} s of EMG in {dt:.1f} s ({mode}, "
                        f"FCLK0 {bus.mhz} MHz)")
                if not res["ok"]:
                    line += (f"; underrun {res['underrun']}, overlap {res['overlap']}, chain stall {res['chain_stall']}, "
                             f"ADS1299 setup {res['adc_setup_ok']}, pins {res['pins_mismatch']}, first {res['first_mismatch']}")
                    all_ok = False
                print(line)
                log.write(time.strftime("%Y-%m-%d %H:%M ") + line + "\n")
                tot.setdefault(s, []).append(res)
        for s, rs in tot.items():                               # one TOTAL line per split, over all the files
            g = np.array([r["group_accuracy"] for r in rs])
            c = np.array([r["confirmed_accuracy"] for r in rs])
            line = (f"TOTAL split {s} ({mode}): {sum(r['ok'] for r in rs)} of {len(rs)} runs PASS, "
                    f"{sum(r['decisions'] for r in rs)} decisions (golden {sum(r['expected'] for r in rs)}), "
                    f"{sum(r['mismatches'] for r in rs)} mismatches; groups {np.nanmean(g):.1f} +/- {np.nanstd(g):.1f} %, "
                    f"confirmed {np.nanmean(c):.1f} +/- {np.nanstd(c):.1f} % (mean +/- sd over {len(rs)} files)")
            print(line)
            log.write(time.strftime("%Y-%m-%d %H:%M ") + line + "\n")
    print(("CONTROL AS PREDICTED" if all_ok else "CONTROL FAILED") if a.control else
          ("ALL PASS" if all_ok else "SOME RUNS FAILED"))


if __name__ == "__main__":
    asyncio.run(main())
