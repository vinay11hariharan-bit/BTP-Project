"""Negative control on the FPGA (runs on the PYNQ): a deliberately broken config must change the answers.

    python3 control.py trial.npz [--split 4,4,4]

Sets the LAST board's bias for one class (default Hand Open, class 1) to a huge value. Only that
board's partial sum carries it, so if the chain really adds the last board's sums into the head's
decision, every decision must become that class - and differ from the golden model wherever the
golden answer is another class. Prints the per-class counts and the predicted vs measured result.
"""
import argparse

import numpy as np

import run_trial as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("--split", help="electrodes per board (default: as run_trial.py)")
    ap.add_argument("--cls", type=int, default=1, choices=(1, 2, 3), help="class forced on (1 = Hand Open)")
    a = ap.parse_args()
    t = np.load(a.trial)
    samples, golden = t["samples"][:R.MAX_SAMPLES], t["golden"].astype(np.intp)
    if "last_sample" in t.files:
        golden = golden[t["last_sample"] < len(samples)]
    C = samples.shape[1]
    if a.split:
        split = tuple(int(v) for v in a.split.split(","))
    elif "Wq" in t.files:
        split = (C,) if C <= 8 else (8, C - 8) if C <= 16 else (8, 8, C - 16)
    else:
        split = R.legacy_split(t["cfg"])
    cfg = (R.config_writes(split, t["mu"], t["k"], t["Wq"], t["bq"]) if "Wq" in t.files else t["cfg"]).copy()
    last = len(split) - 1
    row = (cfg[:, 0] == last) & (cfg[:, 1] == 0x400 + a.cls - 1)
    assert row.sum() == 1
    cfg[row, 2] = 0x10000000
    cls, at, st = R.EmgFpga().run(samples, cfg, split, len(golden))
    print(st)
    print(f"split {'+'.join(map(str, split))}, bias of class {a.cls} ({R.NAMES[a.cls]}) made huge on board {last} (the tail)")
    print("FPGA   decisions per class [HC HO WF WE]:", np.bincount(cls, minlength=4))
    print("golden decisions per class [HC HO WF WE]:", np.bincount(golden, minlength=4))
    exp_same = int((golden == a.cls).sum())
    same = int((cls == golden[:len(cls)]).sum())
    print(f"expected: all {len(golden)} = {R.NAMES[a.cls]}, {exp_same} equal to golden; "
          f"measured: {int((cls == a.cls).sum())} = {R.NAMES[a.cls]}, {same} equal to golden  -> "
          f"{'AS PREDICTED' if (cls == a.cls).all() and len(cls) == len(golden) and same == exp_same else 'UNEXPECTED'}")


if __name__ == "__main__":
    main()
