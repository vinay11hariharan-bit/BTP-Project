"""Make a NinaPro DB2 trial for the FPGA, with all 12 electrodes (runs where the dataset is, e.g. Colab).

    python3 fpga/host/make_trial_ninapro.py --data /content/db2 --test 1 --rep 3
    python3 fpga/host/make_trial_ninapro.py --data /content/db2 --test 1 --rep 3 --calib 1   # method C

Same model and arithmetic as RTL/tb/ninapro_prepare.py (which it imports):
  1. trains the chip LDA on the other subjects (or calibrates it on N other repetitions of the
     test subject with --calib), K-1 difference form, INT8 - as the host would write it
  2. the test stream is repetition --rep of subject --test: the most active part (up to 4096
     samples, about 4.2 s) of each of the 4 gestures, joined into one 12-electrode 8-bit ADC
     stream that fits the FPGA's sample memory (16384 samples)
  3. the golden model gives the expected decision of every stride
The file stores the model (mu, k, W', b'), not a config list, so run_trial.py on the board can
put the electrodes on the boards in any split:  python3 run_trial.py <file> --split all
Saves fpga/host/trials/ninapro_s<S>_r<R>[_ch<C>][_c<N>].npz.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "RTL" / "tb"))
import ninapro_prepare as NP                              # noqa: E402

PER_GESTURE = 4096                                        # 4 x 4096 = the FPGA's 16384 samples


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="folder with the S<n>_E1_A1.mat files (searched recursively)")
    ap.add_argument("--test", type=int, default=1, help="held-out subject")
    ap.add_argument("--rep", type=int, default=3, help="repetition of the held-out subject that is played")
    ap.add_argument("--channels", type=int, default=12, help="DB2 electrodes 0..N-1 (default all 12)")
    ap.add_argument("--calib", type=int, default=0, metavar="N", help="method C with N other repetitions (0 = none)")
    ap.add_argument("--share", type=float, default=0.8, help="blend share for --calib")
    a = ap.parse_args()

    NP.CHANNELS[:] = list(range(a.channels))
    subj = NP.load_all(a.data)
    assert a.test in subj, f"subject {a.test} not found"
    if a.calib:
        f = NP.Fold(subj, a.test)
        reps = sorted(set(f.rep.tolist()))
        cal = [r for r in reps if r != a.rep][:a.calib]
        m = f.calibrated(cal, a.share)
        note = f"calibrated (method C) on repetitions {cal}, share {a.share}"
    else:
        m = NP.train(subj, a.test)
        note = "general model, no calibration"

    names = list(NP.GESTURES.values())
    seg, lab = [], []
    for g in range(len(names)):
        recs = [r for r in subj[a.test] if r[1] == g and r[2] == a.rep]
        assert recs, f"subject {a.test} has no repetition {a.rep} of {names[g]}"
        x = NP.G.to_adc_int8(recs[0][0], m["full_scale"]).astype(np.int64)
        n = min(PER_GESTURE, len(x))
        st = int(np.argmax(np.convolve(np.abs(x).sum(1), np.ones(n), "valid")))
        seg.append(x[st:st + n]); lab += [g] * n
        print(f"{names[g]:16s} samples {st}..{st + n - 1} of {len(x)}")
    stream, lab = np.vstack(seg), np.array(lab)

    C = len(NP.CHANNELS)
    ref = NP.G.LdaCoreRef(C, m["mu"], m["k"], m["W6"], m["b6"])
    golden, true, mixed, at = [], [], [], []
    for i, smp in enumerate(stream):
        r = ref.step(smp)
        if r is None:
            continue
        golden.append(int(NP.decide(r["q"][None], m["Wq"], m["bq"])[0]))
        win = lab[max(0, i - 195):i + 1]
        true.append(int(np.bincount(win).argmax())); mixed.append(len(set(win)) > 1); at.append(i)

    # the chip masks the first stride, so its decision i is stride i + 1
    golden, true, mixed, at = (np.array(v[1:]) for v in (golden, true, mixed, at))
    out = Path(__file__).resolve().parent / "trials" / f"ninapro_s{a.test}_r{a.rep}{f'_ch{C}' if C != 12 else ''}{f'_c{a.calib}' if a.calib else ''}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, samples=stream.astype(np.int8), mu=m["mu"], k=m["k"], Wq=m["Wq"], bq=m["bq"],
                        golden=golden, true=true, mixed=mixed, last_sample=at,
                        subject=a.test, trial=a.rep, note=note)
    full = ~mixed
    print(f"{note}; {len(stream)} samples x {C} electrodes, {len(golden)} decisions, "
          f"golden accuracy {np.mean(golden[full] == true[full]) * 100:.1f}% on single-gesture windows")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
