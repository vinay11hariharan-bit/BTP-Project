#!/usr/bin/env python3
"""scale_saif.py - the same switching activity, played N times faster.

    python3 asic/power/scale_saif.py IN.saif OUT.saif N

Every toggle count (TC, IG) stays; the duration and every time-at-a-value (T0, T1, TX) are divided by N.
The result is the activity of the same netlist clocked N times faster on the same data played N times
faster: exactly what the FPGA bench does at 10 MHz (the chip only sees clock edges, so every toggle happens
in the same cycle, and the cycles are N times shorter). Toggle rates, and so dynamic power, go up N times.

The timescale stays 1 ns (some tools ignore other timescales). T0, T1 and TX are whole numbers, so after the
division they are rounded so that they still add up to the new duration exactly (largest remainder first).
"""
import re
import sys

T_RE = re.compile(r"\(T0 (\d+)\) \(T1 (\d+)\) \(TX (\d+)\)")
DUR_RE = re.compile(r"^\(DURATION (\d+)\)\s*$")


def split_exact(vals, n, total):
    """vals / n rounded to whole numbers that add up to total (largest remainder first)."""
    q = [v // n for v in vals]
    r = [v % n for v in vals]
    left = total - sum(q)
    for i in sorted(range(len(vals)), key=lambda i: -r[i])[:left]:
        q[i] += 1
    return q


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    dur = new_dur = None
    nets = 0
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            m = DUR_RE.match(line)
            if m:
                dur = int(m.group(1))
                assert dur % n == 0, f"duration {dur} is not a multiple of {n}"
                new_dur = dur // n
                g.write(f"(DURATION {new_dur})\n")
                continue
            m = T_RE.search(line)
            if m:
                assert new_dur is not None, "T0/T1/TX before DURATION"
                vals = [int(x) for x in m.groups()]
                assert sum(vals) == dur, f"T0 + T1 + TX != DURATION in: {line.strip()}"
                t0, t1, tx = split_exact(vals, n, new_dur)
                line = line[:m.start()] + f"(T0 {t0}) (T1 {t1}) (TX {tx})" + line[m.end():]
                nets += 1
            g.write(line)
    print(f"{dst}: duration {dur} -> {new_dur} ns ({n}x faster), {nets} nets, toggle counts unchanged")


if __name__ == "__main__":
    main()
