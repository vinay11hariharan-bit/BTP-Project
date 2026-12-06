"""Run one trial on the FPGA and compare with the golden model (runs on the PYNQ).

Put emg_fpga.bit, emg_fpga.hwh, this file and the trial .npz in one folder on the board, then
    python3 run_trial.py trial.npz                    # default split, fast clock (10 MHz)
    python3 run_trial.py trial.npz --split 8,4        # 12 electrodes: board 0 gets 0-7, board 1 gets 8-11
    python3 run_trial.py trial.npz --split 4,4,4      # three boards
    python3 run_trial.py trial.npz --split all        # every split of the electrodes over 1-3 boards
    python3 run_trial.py trial.npz --real             # real time: the chips' 256 kHz clock
(add sudo if you are not root). --quiet prints only the summary line.

The split is decided here, like plugging electrodes into boards: board j's sample memory gets
the next split[j] electrodes, and its config gets its channel count, its slice of the
normaliser and of the K-1 difference weights (bias on the head only). The chips are the same
for every split; only the data and the config change.
Trial files: samples (N x C electrodes, int8), golden / true / mixed per decision, and either the
model (mu, k, Wq, bq: any split) or a fixed config list cfg (older files: only its own split).
"""
import argparse
import time
from itertools import product

import numpy as np

NAMES = ["Hand Close", "Hand Open", "Wrist Flex", "Wrist Ext"]
CTRL, STATUS, NSAMP, NCFG, NWANT, NB, ID = 0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x1C
CFG, DEC = 0x1000, 0x2000
SAMPLES = (0x20000, 0x40000, 0x60000)        # one sample memory per board
MAX_SAMPLES, MAX_CFG, MAX_DEC, MAX_CH = 16384, 512, 1023, 8


def config_writes(split, mu, k, Wq, bq):
    """(board, addr, data) for every write; bias on the head only, head core_en last."""
    nd, w, ch0 = len(Wq), [], 0
    for brd, c in enumerate(split):
        d = 5 * c
        w += [(brd, 0x7F0, c), (brd, 0x7F2, nd)]
        w += [(brd, f, (int(mu[5 * ch0 + f]) << 5) | int(k[5 * ch0 + f])) for f in range(d)]
        for r in range(nd):
            w += [(brd, 0x100 + r * d + f, int(Wq[r][5 * ch0 + f]) & 0xFF) for f in range(d)]
            w.append((brd, 0x400 + r, (int(bq[r]) if brd == 0 else 0) & 0xFFFFFFFF))
        ch0 += c
    w.append((0, 0x7F1, 1))
    return np.array(w, dtype=np.uint32)


def all_splits(C):
    """Every way to put C electrodes on 1-3 boards, at most 8 per board, in order."""
    out = []
    for nb in (1, 2, 3):
        for s in product(range(1, MAX_CH + 1), repeat=nb):
            if sum(s) == C:
                out.append(s)
    return out


def board_words(samples, split):
    """Per board: the 32-bit words of its sample memory (2 per sample), its electrodes first."""
    u = samples.astype(np.int8).view(np.uint8).astype(np.uint32)
    out, ch0 = [], 0
    for c in split:                              # board j gets electrodes ch0 .. ch0+c-1, first on top
        b = np.zeros((len(u), 8), dtype=np.uint32)
        b[:, :c] = u[:, ch0:ch0 + c]
        words = np.zeros(2 * len(u), dtype=np.uint32)
        words[0::2] = (b[:, 0] << 24) | (b[:, 1] << 16) | (b[:, 2] << 8) | b[:, 3]
        words[1::2] = (b[:, 4] << 24) | (b[:, 5] << 16) | (b[:, 6] << 8) | b[:, 7]
        out.append(words)
        ch0 += c
    return out


class EmgFpga:
    def __init__(self, bit="emg_fpga.bit"):
        from pynq import MMIO, Overlay           # only on the board
        self.ol = Overlay(bit)
        try:                                     # the .hwh asks for 10 MHz; set it explicitly and read it back
            from pynq import Clocks
            Clocks.fclk0_mhz = 10.0
            self.fclk_mhz = float(Clocks.fclk0_mhz)
        except Exception:                        # older PYNQ without Clocks: keep what the overlay set
            self.fclk_mhz = None
        base = self.ol.ip_dict["emg"]["phys_addr"] if "emg" in self.ol.ip_dict else 0x40000000
        self.mm = MMIO(base, 0x80000)
        ident = self.mm.read(ID)
        assert ident == 0x454D4702, (f"ID {ident:#x}: this run_trial.py needs the 1-3 board bitstream "
                                     "(ID 0x454D4702); rebuild with fpga/build.tcl")

    def _write_block(self, offset, words):
        """Write 32-bit words starting at offset (numpy view of the mapping if PYNQ offers one)."""
        words = np.asarray(words, dtype=np.uint32)
        arr = getattr(self.mm, "array", None)
        if arr is not None and arr.dtype == np.uint32:
            arr[offset // 4: offset // 4 + len(words)] = words
        else:
            for i, v in enumerate(words):
                self.mm.write(offset + 4 * i, int(v))

    def run(self, samples, cfg, split, nwant, fast=True, timeout=None):
        mm = self.mm
        assert len(samples) <= MAX_SAMPLES and len(cfg) <= MAX_CFG and nwant <= MAX_DEC
        mm.write(CTRL, 0)                        # hold the chips in reset while loading
        mm.write(NB, len(split))
        words = np.zeros(2 * len(cfg), dtype=np.uint32)
        words[0::2] = cfg[:, 2]
        words[1::2] = (cfg[:, 0] << 12) | cfg[:, 1]
        self._write_block(CFG, words)
        for brd, words in enumerate(board_words(samples, split)):
            self._write_block(SAMPLES[brd], words)
        mm.write(NSAMP, len(samples))
        mm.write(NCFG, len(cfg))
        mm.write(NWANT, nwant)

        t0 = time.time()
        mm.write(CTRL, 3 if fast else 1)
        if timeout is None:
            timeout = 5 + len(samples) / 984.6 * (0.1 if fast else 1.5)
        while True:
            st = mm.read(STATUS)
            if st & 2 or time.time() - t0 > timeout:
                break
            time.sleep(0.05)
        dt = time.time() - t0
        n = (st >> 16) & 0x3FF
        words = [mm.read(DEC + 4 * i) for i in range(n)]
        mm.write(CTRL, 0)
        cls = np.array([w & 7 for w in words], dtype=np.intp)
        at = np.array([w >> 16 for w in words], dtype=np.intp)
        return cls, at, {"done": bool(st & 2), "overrun": bool(st & 4), "config_done": bool(st & 1),
                         "seconds": dt}


def legacy_split(cfg):
    """Older trial files carry a fixed config: read the split back from its channel-count writes."""
    return tuple(int(d) for b, a, d in cfg if a == 0x7F0)


def main():
    ap = argparse.ArgumentParser(description="Run a trial on the FPGA and compare with the golden model")
    ap.add_argument("trial", help="trial .npz file")
    ap.add_argument("--split", help="electrodes per board, e.g. 8,4 or 4,4,4, or 'all'")
    ap.add_argument("--real", action="store_true", help="real time (256 kHz chip clock) instead of 10 MHz")
    ap.add_argument("--quiet", action="store_true", help="only the summary line per split")
    a = ap.parse_args()
    path, fast, quiet = a.trial, not a.real, a.quiet
    t = np.load(path)
    samples = t["samples"]
    C = samples.shape[1]
    has_model = "Wq" in t.files
    golden = t["golden"].astype(np.intp)
    true, mixed = t["true"].astype(np.intp), t["mixed"].astype(bool)
    last = t["last_sample"].astype(np.intp) if "last_sample" in t.files else None
    if len(samples) > MAX_SAMPLES:                # keep the decisions that fit in the sample memory
        samples = samples[:MAX_SAMPLES]
        keep = (last < MAX_SAMPLES) if last is not None else np.arange(len(golden)) < MAX_SAMPLES // 98 - 2
        golden, true, mixed = golden[keep], true[keep], mixed[keep]
        print(f"note: trial cut to the first {MAX_SAMPLES} samples ({len(golden)} decisions)")

    if a.split:
        splits = all_splits(C) if a.split == "all" else [tuple(int(v) for v in a.split.split(","))]
    elif has_model:
        splits = [(C,)] if C <= MAX_CH else [tuple([MAX_CH] * (C // MAX_CH) + ([C % MAX_CH] if C % MAX_CH else []))]
    else:
        splits = [legacy_split(t["cfg"])]
    for s in splits:
        assert sum(s) == C and 1 <= len(s) <= 3 and max(s) <= MAX_CH, \
            f"split {s}: {C} electrodes over 1-3 boards, at most {MAX_CH} per board"
        if not has_model:
            assert s == legacy_split(t["cfg"]), f"this trial file only has the config for split {legacy_split(t['cfg'])}"

    print(f"{path}: subject {int(t['subject'])} trial {int(t['trial'])}, {len(samples)} samples x {C} electrodes, "
          f"{len(golden)} decisions expected, {len(splits)} split(s), {'fast (10 MHz)' if fast else 'real time (256 kHz)'}")
    fpga = EmgFpga()
    if fpga.fclk_mhz is not None:
        print(f"fabric clock FCLK0 = {fpga.fclk_mhz:.3f} MHz -> chip clock {fpga.fclk_mhz * 1000 / 39:.1f} kHz in real-time mode "
              f"(target 10 MHz / 256.4 kHz)")
    summary = []
    for s in splits:
        cfg = config_writes(s, t["mu"], t["k"], t["Wq"], t["bq"]) if has_model else t["cfg"]
        t0 = time.time()
        cls, at, st = fpga.run(samples, cfg, s, len(golden), fast)
        n = min(len(cls), len(golden))
        same = int(np.sum(cls[:n] == golden[:n]))
        ok = same == n == len(golden) and not st["overrun"]
        full = ~mixed[:n]
        acc_f = np.mean(cls[:n][full] == true[:n][full]) * 100 if full.any() else float("nan")
        acc_g = np.mean(golden[:n][full] == true[:n][full]) * 100 if full.any() else float("nan")
        tag = "+".join(map(str, s))
        if not quiet and len(splits) == 1:
            print(f"loaded and ran in {time.time() - t0:.1f} s (run {st['seconds']:.1f} s): {st}")
            print("\n  #   sample  time_s  fpga         golden       true")
            for i in range(n):
                mark = "" if cls[i] == golden[i] else "   <-- differs"
                print(f"{i:3d} {at[i]:8d} {at[i] / 984.6:7.2f}  {NAMES[cls[i]]:12s} {NAMES[golden[i]]:12s} "
                      f"{NAMES[true[i]]:12s}{' (mixed)' if mixed[i] else ''}{mark}")
            print()
        print(f"split {tag:8s} ({len(s)} board{'s' if len(s) > 1 else ''}): {n}/{len(golden)} decisions read, "
              f"{same} equal to the golden model  -> {'BIT-EXACT' if ok else 'CHECK'}   "
              f"accuracy FPGA {acc_f:.1f}%, golden {acc_g:.1f}%   (run {st['seconds']:.1f} s"
              f"{'' if fast else f' for {len(samples) / 984.6:.1f} s of EMG'}"
              f"{', OVERRUN' if st['overrun'] else ''})")
        summary.append(ok)
    if len(splits) > 1:
        print(f"\n{sum(summary)} of {len(splits)} splits BIT-EXACT")


if __name__ == "__main__":
    main()
