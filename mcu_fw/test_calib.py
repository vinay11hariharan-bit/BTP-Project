"""
test_calib.py - the MCU calibration firmware (mcu_fw/calib.c) against the evaluated Python pipeline
(method C in RTL_v3/tb/fors_v3.py and RTL_v3/tb/make_case_v3.py), subject by subject (Phase 5d).

For every held-out subject: the general model of the other subjects (the "calibration pack" the MCU keeps
in flash: k, class counts, class sums, the summed second moments), and the subject's calibration
windows in time order (window sums F, strength sums, labels: what the MCU reads from the chips' raw
frames during the session). The C code computes mu', the LDA rows and T_REST; its settings for every chip
(normalisation words + golden_model.board_writes) must equal the Python pipeline's, value for value.

    python3 mcu_fw/test_calib.py --fors                                  FORS-EMG, 19 subjects (laptop)
    python3 mcu_fw/test_calib.py --fors --cal-orient rest                the short calibration (1.6 min)
    python3 mcu_fw/test_calib.py --ninapro --data /content/db2 --cache /content/v3cache    (Colab, 40 subjects)
    python3 mcu_fw/test_calib.py --ninapro --product --data ... --cache ...     D22: the product calibration

--product (DESIGN.md D22): the firmware's product calibration (3 groups chosen by recall, method C on their
classes, the weight shift picked on the calibration windows, T_REST x 1.5, the hand command word 0x7E4) against
make_case_v3.product_calibration. The pack then keeps the general second moments per group (upper triangles).

Also prints the MCU budget per subject: windows stored, store bytes, double-precision operations,
integer multiply-adds, and the time on the reference MCU (Apollo3 Blue, Cortex-M4F at 48 MHz, doubles in
software: CYC_DOUBLE cycles each, an assumption to be replaced by a measurement on the board).
"""
import argparse
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TB = HERE.parent / "RTL_v3" / "tb"
sys.path.insert(0, str(TB))
import golden_model as GM                                                    # noqa: E402

CYC_DOUBLE = 60          # assumed cycles per software double operation on a Cortex-M4F (range ~30-100)
CYC_IMAC = 2             # integer multiply-add incl. loads
MCU_MHZ = 48             # Apollo3 Blue at its nominal clock
CONFIRM_M = 4


def build_lib():
    out = Path(tempfile.gettempdir()) / "libcalib_test.so"
    subprocess.run(["gcc", "-std=c99", "-O2", "-shared", "-fPIC", str(HERE / "calib.c"), str(HERE / "calib_host.c"),
                    "-o", str(out), "-lm"], check=True)
    lib = ctypes.CDLL(str(out))
    lib.cal_sizeof_state.restype = ctypes.c_size_t
    lib.cal_sizeof_pack.restype = ctypes.c_size_t
    return lib


def P(a, t):
    return np.ascontiguousarray(a, dtype=t).ctypes.data_as(ctypes.c_void_p)


N_GROUPS_C = 7                                             # calib.h CAL_GMAX
PRODUCT = (3, 0x3, GM.CMD_START, GM.CMD_SWITCH, GM.SPD_STEP)  # D22: n_groups, fixed G1 + G2, 0x7E4 settings


def group_triangles(Gq, D):
    """The D22 pack: the general sum(q q^T) of each group's classes, upper triangles (row i: columns i..D-1)."""
    iu = np.triu_indices(D)
    out = np.zeros((N_GROUPS_C, len(iu[0])))
    for g in range(N_GROUPS_C):
        cl = np.flatnonzero(GM.GROUP_OF == g)
        if len(cl):
            out[g] = Gq[cl].sum(0)[iu]
    return out


def run_c(lib, k, gen, share, rule, n_el, F, R, y, split, prod=None):
    """The firmware on these windows: settings per board, mu', T_REST, budget. prod: the D22 settings."""
    D, L = F.shape[1], GM.K_ALL
    Gn, Gs, Gq = (np.asarray(g, np.float64) for g in gen)
    nb, mx = len(split), 2000
    addr = np.zeros(nb * mx, np.uint16)
    val = np.zeros(nb * mx, np.uint32)
    cnt = np.zeros(nb, np.int32)
    mu = np.zeros(D, np.int32)
    info = np.zeros(12, np.int64)
    flops = np.zeros(3, np.uint64)
    bufs = [np.ascontiguousarray(x) for x in (addr, val, cnt, mu, info, flops)]
    common = (ctypes.c_double(share), P(GM.GROUP_OF, np.int8), ctypes.c_int(GM.REST), ctypes.c_int(int(GM.REST_GROUP)),
              ctypes.c_int(rule), ctypes.c_int(n_el), ctypes.c_int(GM.make_config("target").window_samples))
    if prod is None:
        GQ = Gq.sum(0)                                     # Phase 5d: the sum over the classes
        fn, head = lib.cal_run_flat, (P(GQ, np.float64),) + common
    else:
        fn, head = lib.cal_run_flat2, (P(group_triangles(Gq, D), np.float64),) + common + (P(prod, np.int32),)
    err = fn(
        ctypes.c_int(D), ctypes.c_int(L), P(k, np.int8), P(Gn, np.float64), P(Gs, np.float64), *head,
        ctypes.c_int(len(y)), P(y, np.int32), P(R, np.uint32), P(F, np.uint32),
        P(split, np.int32), ctypes.c_int(nb), ctypes.c_int(CONFIRM_M), ctypes.c_int(mx),
        *(b.ctypes.data_as(ctypes.c_void_p) for b in bufs))
    addr, val, cnt, mu, info, flops = bufs
    writes = [list(zip(addr[j * mx:j * mx + cnt[j]].tolist(), val[j * mx:j * mx + cnt[j]].tolist())) for j in range(nb)]
    return err, writes, mu, info, flops


def python_writes(m, split, gate, t_rest, cmd=None):
    """What the evaluated pipeline writes: normalisation words, then golden_model.board_writes."""
    be = GM.chip_back_end_model(m["mq"])
    out, c0 = [], 0
    for j, c in enumerate(split):
        w = [(f, ((int(m["k"][5 * c0 + f]) & 0x3F) << 24) | int(m["mu"][5 * c0 + f])) for f in range(5 * c)]
        w += GM.board_writes(be, split, j, t_rest, rest_gate=gate, m=CONFIRM_M, cmd=cmd)
        out.append([(int(a), int(v) & 0xFFFFFFFF) for a, v in w])
        c0 += c
    return out


def compare(tag, cw, pw):
    for j, (a, b) in enumerate(zip(cw, pw)):
        if a != b:
            if len(a) != len(b):
                return f"board {j}: {len(a)} writes, Python {len(b)}"
            i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            return f"board {j} write {i}: C {a[i][0]:#05x}={a[i][1]:#x}, Python {b[i][0]:#05x}={b[i][1]:#x}"
    return None


def budget(info, flops, D):
    imacs = int(flops[2]) if flops[2] else int(info[3]) * D * (D + 1) // 2     # flops[2]: cal_run_flat2 only
    t = (int(flops[0]) * CYC_DOUBLE + imacs * CYC_IMAC) / (MCU_MHZ * 1e6)
    return dict(windows=int(info[3]), store_kb=int(flops[1]) / 1024, dflops=int(flops[0]), seconds=t)


def report(results, lib, D, what):
    n_ok = sum(r["same"] for r in results)
    print(f"\n{what}: the firmware's settings = the Python pipeline's for {n_ok} of {len(results)} subjects "
          f"(every normalisation word, weight, bias, row, T_REST, on every chip of every split)")
    b = [r["budget"] for r in results]
    print(f"MCU budget per calibration (D = {D}): windows {min(x['windows'] for x in b)}-{max(x['windows'] for x in b)}, "
          f"window store {min(x['store_kb'] for x in b):.0f}-{max(x['store_kb'] for x in b):.0f} KB, "
          f"{np.mean([x['dflops'] for x in b]) / 1e6:.2f} M double operations, about "
          f"{np.mean([x['seconds'] for x in b]):.2f} s at {MCU_MHZ} MHz ({CYC_DOUBLE} cycles per double op assumed); "
          f"working RAM sizeof(cal_state) = {lib.cal_sizeof_state() / 1024:.0f} KB for up to {120 // 5} electrodes, "
          f"calibration pack {lib.cal_sizeof_pack() / 1024:.0f} KB (flash)")
    bad = [r for r in results if not r["same"]]
    for r in bad:
        print(f"  subject {r['subject']}: {r['diff']}")
    return n_ok == len(results)


def fors(args, lib):
    import fors_v3 as FV
    D = FV.Data(args.cache or FV.Path(FV.__file__).resolve().parent / "cases" / "fors_front.npz")
    share = args.share if args.share is not None else (0.9 if args.cal_orient is None else 0.6)
    results = []
    for u in D.subjects:
        f = FV.Fold(D, u)
        cal = (args.trial + 1) % 5 + 1
        m = f.calibrated(cal, share, args.cal_orient)
        sel = (D.sid == u) & (D.trial == cal)
        if args.cal_orient is not None:
            sel &= D.ori == FV.ORIENT.index(args.cal_orient)
        X, y = FV.flat(f.F, D.lab, sel)                           # the windows in recording order
        R = X[:, 0::5].sum(1)                                     # strength = sum of the SABS sums
        row = dict(subject=u)
        for split in ((8,), (4, 4)):
            err, cw, mu, info, flops = run_c(lib, f.k, f.gen, share, 0, FV.C, X, R, y, split)
            assert err == 0, f"subject {u}: firmware error {err}"
            pw = python_writes(m, split, False, 0)
            d = compare(u, cw, pw)
            row.setdefault("diff", d)
            row["same"] = row.get("same", True) and d is None and np.array_equal(mu, m["mu"])
        row["budget"] = budget(info, flops, X.shape[1])
        results.append(row)
        print(f"subject {u:2d}: {'IDENTICAL' if row['same'] else 'DIFFERENT: ' + str(row['diff'])}; "
              f"{row['budget']['windows']} windows, {row['budget']['store_kb']:.0f} KB stored, "
              f"{row['budget']['dflops'] / 1e6:.2f} M double ops, ~{row['budget']['seconds']:.2f} s on the MCU", flush=True)
    name = "FORS-EMG, 1 trial" + (f", {args.cal_orient} only" if args.cal_orient else ", all orientations")
    return report(results, lib, 40, f"{name}, share {share}")


def ninapro(args, lib):
    sys.argv = [sys.argv[0]]
    import make_case_v3 as NC
    D = NC.Data(args.data, args.cache or "v3cache")
    share = args.share if args.share is not None else 0.8
    results = []
    prod = np.array(PRODUCT, np.int32) if args.product else None
    for u in sorted(D.files):
        f = NC.Fold(D, u)
        cal = [f.reps[(f.reps.index(args.rep) + 1) % len(f.reps)]]
        if args.product:
            pc = NC.product_calibration(f, cal, share, PRODUCT[0])
            m, t_rest, cmd = pc, pc["t_rest"], pc["cmd"]
        else:
            m = f.calibrated(cal, share, "team")
            t_rest, cmd = m["t_rest"], None
        F, R, y = NC.labelled(*f.W[u], cal)
        row = dict(subject=u)
        for split in ((8, 4), (4, 4, 4)):
            err, cw, mu, info, flops = run_c(lib, f.k, f.gen, share, 1, NC.C, F, R, y, split, prod)
            assert err == 0, f"subject {u}: firmware error {err}"
            pw = python_writes(m, split, True, t_rest, cmd)
            d = compare(u, cw, pw)
            same = d is None and np.array_equal(mu, m["mu"]) and info[2] == t_rest
            if args.product:
                gm = sum(1 << g for g in pc["groups"] + [int(GM.REST_GROUP)])
                same &= (info[7] == gm and NC.QW_SHIFTS[info[8]] == pc["wshift"] and info[10] == pc["t_full"]
                         and info[11] == round(2 * pc["Rref"]) and info[6] == cmd)
                if d is None and not same:
                    d = (f"groups {int(info[7]):#x} (Python {gm:#x}), weight shift {NC.QW_SHIFTS[info[8]]} "
                         f"(Python {pc['wshift']}), 2 x median strength {int(info[11])} (Python {2 * pc['Rref']})")
            row.setdefault("diff", d)
            row["same"] = row.get("same", True) and same
        row["budget"] = budget(info, flops, F.shape[1])
        results.append(row)
        extra = (f"; groups {[g for g in range(7) if (int(info[7]) >> g) & 1]}, weight shift "
                 f"{NC.QW_SHIFTS[info[8]]}, 0x7E4 = {int(info[6]):#x}") if args.product else ""
        print(f"subject {u:2d}: {'IDENTICAL' if row['same'] else 'DIFFERENT: ' + str(row['diff'])}; T_REST {int(info[2])} "
              f"(Python {t_rest}); {row['budget']['windows']} windows ({int(info[4])} Rest), "
              f"{row['budget']['store_kb']:.0f} KB, ~{row['budget']['seconds']:.2f} s on the MCU{extra}", flush=True)
    what = "product calibration (D22)" if args.product else "method C"
    return report(results, lib, 60, f"NinaPro DB2, 1 repetition, share {share}, {what}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fors", action="store_true")
    ap.add_argument("--ninapro", action="store_true")
    ap.add_argument("--data")
    ap.add_argument("--cache")
    ap.add_argument("--share", type=float)
    ap.add_argument("--trial", type=int, default=1, help="FORS-EMG test trial (calibration = trial + 2)")
    ap.add_argument("--rep", type=int, default=3, help="NinaPro test repetition (calibration = the next one)")
    ap.add_argument("--cal-orient", choices=("pronation", "rest", "supination"))
    ap.add_argument("--product", action="store_true",
                    help="with --ninapro: the D22 product calibration (3 groups, weight shift, gate x 1.5, 0x7E4)")
    a = ap.parse_args()
    lib = build_lib()
    ok = True
    if a.fors:
        ok &= fors(a, lib)
    if a.ninapro:
        ok &= ninapro(a, lib)
    print("ALL IDENTICAL" if ok else "SOME SUBJECTS DIFFER")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
