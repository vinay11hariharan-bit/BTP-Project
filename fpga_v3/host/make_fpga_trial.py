"""
make_fpga_trial.py - a case file (RTL_v3/tb/make_case_v3.py for NinaPro, RTL_v3/tb/fors_v3.py for FORS-EMG)
-> an FPGA trial file for the v3 bench (Phase 5). Runs where the golden model is (laptop or Colab).

    python3 fpga_v3/host/make_fpga_trial.py RTL_v3/tb/cases/fors_s6_t1.npz --splits 8 4+4
    python3 fpga_v3/host/make_fpga_trial.py ninapro_s1_r3.npz --splits 8+4 6+6 4+4+4 [--seconds 5]

The trial file holds:
  codes16     (T, electrodes) int16: the top 16 bits of each 24-bit code (code >> 8). The chip's filter
              uses exactly these bits; the FPGA's ADS1299 emulators send {code16, 8'h00}, and the golden
              decisions below are computed on that same stream, so they must match bit for bit.
  w_<split>_<j>  (n, 2) uint32: every settings write for board j of that split, in order, as the
              microcontroller sends them over SPI: the front end (C, filter shift, B, N, warm-up, T_REST,
              filter on), the 5 C_j {k, mu'} words, the classifier (golden_model.board_writes), then the
              ADS1299 setup command bytes. (The same order as RTL_v3/tb/test_emg_top.py load_config.)
              Arming (core_en) is done by the host, the head last.
  expected    (n_dec, 4) int: (row, group, rest, confirmed group) of every decision after the warm-up,
              golden_model (ChipRef on every board -> board_partial -> chain_sum -> head_decide ->
              ConfirmState). The same for every split (the split never changes a decision).
  true        (n_dec,) int: the true label of each decision's window (-1 if it straddles two labels)
  true_group  (n_dec,) int: its group (golden_model.GROUP_OF), -1 likewise: the board reports accuracy
              without needing the golden model
  adc_setup   the ADS1299 setup bytes every emulator must have received, in order
Keep trial files made from NinaPro out of the repository (registration).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "RTL_v3" / "tb"))
import golden_model as GM                                       # noqa: E402

CFG = GM.make_config("target")
# the ADS1299 setup, as RTL_v3/tb/test_emg_top.py ADC_SETUP (one command per list, sent byte by byte
# through setting 0x7F4; bit 8 = last byte of the command)
ADC_SETUP = [
    [0x11],                                  # SDATAC
    [0x41, 0x00, 0xD1],                      # CONFIG1 = D1h: one device, clock output off, 8 kSPS
    [0x43, 0x00, 0xE0],                      # CONFIG3 = E0h: internal reference buffer on
    [0x45, 0x07] + [0x60] * 8,               # CH1SET..CH8SET = 60h: gain 24, normal input
    [0x4F, 0x01, 0xFF, 0xFF],                # LOFF_SENSP, LOFF_SENSN = FFh
    [0x57, 0x00, 0x0A],                      # CONFIG4 = 0Ah: single-shot, lead-off comparators on
    [0x10],                                  # RDATAC
]


def split_name(split):
    return "+".join(map(str, split))


def channels(split):
    out, c0 = [], 0
    for c in split:
        out.append((c0, c0 + c))
        c0 += c
    return out


def board_writes_all(case, split, j, gate):
    """Every settings write for board j, in the order the microcontroller sends them."""
    c0, c1 = channels(split)[j]
    C = c1 - c0
    w = [(0x7F0, C), (0x7F3, int(case["filt_shift"])), (0x7F5, CFG.bank_len), (0x7F6, CFG.n_banks),
         (0x7F7, CFG.warmup), (0x7F8, int(case["t_rest"])), (0x7FC, 1)]
    for f in range(5 * C):
        mu, k = int(case["mu"][5 * c0 + f]), int(case["k"][5 * c0 + f])
        assert 0 <= mu < (1 << 24) and -32 <= k <= 31
        w.append((f, ((k & 0x3F) << 24) | mu))
    w += GM.board_writes(case["be"], split, j, int(case["t_rest"]), rest_gate=gate)
    for cmd in ADC_SETUP:
        for i, b in enumerate(cmd):
            w.append((0x7F4, b | (int(i == len(cmd) - 1) << 8)))
    return np.array(w, dtype=np.uint32)


def golden(case, split, gate):
    """(row, group, rest, confirmed group) of every decision after the warm-up, and the true label."""
    codes = case["codes16"].astype(np.int64) << 8
    per = []
    for (c0, c1) in channels(split):
        ref = GM.ChipRef(CFG, c1 - c0, case["mu"][5 * c0:5 * c1], case["k"][5 * c0:5 * c1], int(case["filt_shift"]))
        per.append([o for row in codes[:, c0:c1] if (o := ref.step(row)[1]) is not None])
    be = case["be"]
    cs = GM.ConfirmState(GM.CONFIRM_M)
    exp, true = [], []
    B, N = CFG.bank_len, CFG.n_banks
    for r in range(len(per[0])):
        if not per[0][r]["valid"]:
            continue
        parts = [GM.board_partial(np.asarray(p[r]["q"], np.int64), be["Wq"][:, 5 * c0:5 * c1], be["bq"], j == 0)
                 for j, (p, (c0, c1)) in enumerate(zip(per, channels(split)))]
        D, R = GM.chain_sum(parts, [p[r]["rest_sum"] for p in per])
        row, grp, rest = GM.head_decide(D, R, be["sh"], int(case["t_rest"]), gate, be["rest_row"],
                                        be["group_of_row"], be["rest_group"])
        exp.append((15 if row is None else int(row), int(grp), int(rest), cs.step(int(grp))))
        a, b = (r - N + 1) * B, (r + 1) * B
        w = case["labels"][max(a, 0):b]
        true.append(int(w[0]) if a >= 0 and w[0] >= 0 and np.all(w == w[0]) else -1)
    return np.array(exp, np.int64), np.array(true, np.int64)


def load_case(path, seconds=None):
    z = np.load(path)
    codes = z["codes"].astype(np.int64)
    labels = z["labels"].astype(np.int64)
    if seconds:
        n = int(float(seconds) * 1000) // CFG.bank_len * CFG.bank_len
        codes, labels = codes[:n], labels[:n]
    mq = (z["Wq"], z["bq"], z["e"], z["cls"])
    gate_name = str(z["gate"]) if "gate" in z.files else ("team" if int(z["t_rest"]) > 0 else "off")
    case = dict(codes16=(codes >> 8).astype(np.int16), labels=labels, mu=z["mu"], k=z["k"],
                filt_shift=int(z["filt_shift"]), t_rest=int(z["t_rest"]), mq=mq, be=GM.chip_back_end_model(mq),
                gate=gate_name != "off", meta={k: z[k] for k in z.files if z[k].ndim == 0})
    return case


def make_trial(case, splits):
    """The trial as a dict of arrays (also what the simulation test uses directly)."""
    exp, true = golden(case, splits[0], case["gate"])
    tg = np.array([int(GM.GROUP_OF[t]) if t >= 0 else -1 for t in true], np.int64)
    out = dict(codes16=case["codes16"], labels=case["labels"], expected=exp, true=true, true_group=tg,
               splits=np.array([split_name(s) for s in splits]),
               adc_setup=np.array([b for cmd in ADC_SETUP for b in cmd], np.uint8))
    for s in splits:
        for j in range(len(s)):
            out[f"w_{split_name(s)}_{j}"] = board_writes_all(case, s, j, case["gate"])
    for k, v in case["meta"].items():
        out[f"meta_{k}"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--out")
    a = ap.parse_args()
    case = load_case(a.case, a.seconds)
    splits = [tuple(int(c) for c in s.split("+")) for s in a.splits]
    n_el = case["codes16"].shape[1]
    for s in splits:
        assert sum(s) == n_el and len(s) <= 3 and max(s) <= 8, f"split {s} for {n_el} electrodes"
    trial = make_trial(case, splits)
    out = Path(a.out) if a.out else Path(a.case).with_name(Path(a.case).stem + "_fpga.npz")
    np.savez_compressed(out, **trial)
    print(f"saved {out}: {len(trial['codes16']) / 1000:.1f} s, {n_el} electrodes, {len(trial['expected'])} decisions, "
          f"splits {', '.join(split_name(s) for s in splits)}, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
