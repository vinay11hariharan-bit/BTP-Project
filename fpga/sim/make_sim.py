"""Simulate the FPGA design on a trial file and a split, exactly as run_trial.py would load it.

From fpga/ (needs Icarus Verilog):
    python3 sim/make_sim.py host/trials/selftest_s6_t1_cut.npz --split 4,4
    python3 sim/make_sim.py host/trials/ninapro_s1_r3.npz --split 4,4,4
Writes cfg.mem, s0/s1/s2.mem, expected.mem into sim/run/, builds tb_fpga with the right
parameters and runs it; ends with FPGA_TOP PASS or FAIL. Use --max-samples N to simulate only
the first N samples (faster; the decisions that fit are checked).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "host"))
import run_trial as R                                     # noqa: E402  (same packing as on the board)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("--split", required=True, help="e.g. 4,4 or 8,4 or 4,4,4")
    ap.add_argument("--max-samples", type=int, default=None)
    a = ap.parse_args()
    t = np.load(a.trial)
    split = tuple(int(v) for v in a.split.split(","))
    samples = t["samples"]
    golden = t["golden"].astype(int)
    last = t["last_sample"].astype(int)
    limit = min(len(samples), R.MAX_SAMPLES, a.max_samples or 10**9)
    samples = samples[:limit]
    golden = golden[last < limit]
    cfg = R.config_writes(split, t["mu"], t["k"], t["Wq"], t["bq"]) if "Wq" in t.files else t["cfg"]
    assert sum(split) == samples.shape[1] and 1 <= len(split) <= 3 and max(split) <= 8

    out = HERE / "run"
    out.mkdir(exist_ok=True)
    words = R.board_words(samples, split)
    for j in range(3):
        w = words[j] if j < len(words) else np.zeros(2 * len(samples), np.uint32)
        with open(out / f"s{j}.mem", "w") as f:
            for i in range(len(samples)):
                f.write(f"{int(w[2 * i]):08x}{int(w[2 * i + 1]):08x}\n")
    with open(out / "cfg.mem", "w") as f:
        for b, ad, d in cfg:
            f.write(f"{(int(b) << 44) | (int(ad) << 32) | int(d):012x}\n")
    with open(out / "expected.mem", "w") as f:
        f.write("".join(f"{g}\n" for g in golden))

    root = HERE.parent.parent
    src = sorted(str(p) for p in (root / "RTL").glob("*.v")) + sorted(str(p) for p in (HERE.parent / "rtl").glob("*.v"))
    params = [f"-Ptb_fpga.NS={len(samples)}", f"-Ptb_fpga.NCFG={len(cfg)}", f"-Ptb_fpga.NDEC={len(golden)}",
              f"-Ptb_fpga.NB={len(split)}"]
    print(f"split {'+'.join(map(str, split))}: {len(samples)} samples x {samples.shape[1]} electrodes, "
          f"{len(cfg)} config writes, {len(golden)} decisions")
    subprocess.run(["iverilog", "-g2005", "-DSIM", "-s", "tb_fpga", "-o", str(out / "tb.vvp")] + params + src
                   + [str(HERE / "tb_fpga.v")], check=True)
    res = subprocess.run(["vvp", "-n", str(out / "tb.vvp")], cwd=out, capture_output=True, text=True).stdout
    print("\n".join(l for l in res.splitlines() if "FPGA_TOP" in l or "MISMATCH" in l or l.startswith("status"))[-3000:])


if __name__ == "__main__":
    main()
