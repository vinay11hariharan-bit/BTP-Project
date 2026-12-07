"""
fake_db2.py - synthetic files in the NinaPro DB2 exercise-B format, to dry-run make_case_v3.py and
test_chip_ninapro.py without the real dataset (which needs registration). NOT EMG science: every
movement is band-limited noise with its own amplitude pattern over the 12 electrodes, slightly
different per subject, so the pipeline has something learnable.

    python3 tb/fake_db2.py --out /tmp/fake_db2 --subjects 4

Writes S<n>_E1_A1.mat with emg (T x 12, volts, 2 kHz), restimulus and rerepetition, like DB2:
movements 1..17 of exercise B (here: the 10 used ones + 3 and 5, which make_case_v3.py must ignore),
6 repetitions each, 2 s movement + 1 s rest.
"""
import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfilt

MOVES = [1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16]
FS = 2000


def band_noise(n, rng, sos):
    return sosfilt(sos, rng.standard_normal((n, 12)), axis=0)


def subject(sid, rng, pattern):
    sos = butter(4, [30, 400], btype="bandpass", fs=FS, output="sos")
    mine = {mv: v * rng.uniform(0.8, 1.25, v.shape) for mv, v in pattern.items()}   # this subject's version
    emg, stim, rep = [], [], []
    rest = lambda n: (band_noise(n, rng, sos) * 8e-6, np.zeros(n, int), np.zeros(n, int))
    for r in range(1, 7):
        for mv in MOVES:
            n = 2 * FS
            x = band_noise(n, rng, sos) * mine[mv][None, :] * 1e-4
            emg.append(x); stim.append(np.full(n, mv)); rep.append(np.full(n, r))
            e, s_, p = rest(FS)
            emg.append(e); stim.append(s_); rep.append(p)
    e, s_, p = rest(FS)
    return np.vstack([e] + emg), np.concatenate([s_] + stim), np.concatenate([p] + rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", type=int, default=4)
    a = ap.parse_args()
    rng = np.random.default_rng(2026)
    pattern = {mv: rng.uniform(0.2, 3.0, 12) for mv in MOVES}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for sid in range(1, a.subjects + 1):
        emg, stim, rep = subject(sid, rng, pattern)
        sio.savemat(out / f"S{sid}_E1_A1.mat", dict(emg=emg, restimulus=stim[:, None], rerepetition=rep[:, None]))
        print(f"S{sid}_E1_A1.mat: {len(emg) / FS:.0f} s, 12 electrodes")


if __name__ == "__main__":
    main()
