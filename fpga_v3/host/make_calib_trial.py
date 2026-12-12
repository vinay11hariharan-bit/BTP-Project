"""
make_calib_trial.py - a trial file for CALIBRATION IN THE LOOP on the v3 FPGA bench (Phase 5d).

    python3 fpga_v3/host/make_calib_trial.py fors RTL_v3/tb/cases/fors_s6_t1.npz --subject 6 --splits 8 4+4
    python3 fpga_v3/host/make_calib_trial.py ninapro ninapro_s1_r3.npz --subject 1 --splits 8+4 4+4+4 \
            --data /content/db2 --cache /content/v3cache            (in Colab; never commit the result)

The trial has two recordings of the held-out subject:
  calibration  the prompts the user follows: FORS-EMG: the 12 gestures of the calibration trial (trial + 2),
               by default one orientation ('rest', 1.6 min, --cal-orient all for 4.9 min), the recordings
               one after the other, the first 1 s of each prompt not used (SETTLE); NinaPro: the
               calibration repetition (the one after the test repetition) of the 10 movements used, each
               movement with the rest after it, one after the other, the first 1 s of each not used
  test         the same test slice as the case file (make_fpga_trial.py), run after the calibration
and everything the microcontroller has before the session: the general model (made offline from the other
subjects) for the chips while calibrating, and the calibration pack for the firmware (k, class counts,
class sums, summed second moments, share, T_REST rule).

Expected results, from the Python pipeline on the golden model's window sums of the same calibration
stream (ChipRef: bit-exact to the chips): the settings of every chip (cal_expected_<split>_<j>), and the
decisions of the test recording with that model (expected, as make_fpga_trial). On the bench, the firmware
(mcu_fw/calib.c) computes the settings from the chips' raw frames: they must be identical, and so must
every test decision.

--cal-prompts N / --cal-seconds S: only the first N prompts, S seconds each (a short run for simulation).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "RTL_v3" / "tb")]
import golden_model as GM                                                    # noqa: E402
import make_fpga_trial as MT                                                 # noqa: E402
import fpga_host_v3 as FH                                                    # noqa: E402

CFG = GM.make_config("target")
SETTLE = 1000                    # FORS-EMG: the first 1 s of every prompt is not used for calibration


def chip_windows(codes24, shift):
    """Window sums F and strength sums R of every read-out, as the chips compute them (ChipRef)."""
    C = codes24.shape[1]
    ref = GM.ChipRef(CFG, C, np.zeros(5 * C, np.int64), np.ones(5 * C, np.int64), shift)
    F, R = [], []
    for row in codes24:
        o = ref.step(row)[1]
        if o is not None:
            F.append(np.asarray(o["F"], np.int64))
            R.append(int(o["rest_sum"]))
    return np.array(F), np.array(R, np.int64)


def method_c(F, R, y, k, gen, share, rule, n_el, centre):
    """The evaluated pipeline (Fold.calibrated) on these windows."""
    m = y >= 0
    Fl, Rl, yl = F[m], R[m], y[m]
    mu = centre(Fl, yl)
    user = GM.class_stats(GM.requant(Fl, mu, k), yl)
    mq = GM.quantize_rows(GM.lda(*GM.blend(gen, user, share)), 1.0)
    t_rest = GM.calibrate_t_rest(Rl[yl == GM.REST], n_el, CFG.window_samples)[0] if rule == 1 else 0
    return mu, mq, t_rest


def assemble(case, splits, cal_codes, cal_labels, k, gen, general, share, rule, n_el, centre):
    shift = case["filt_shift"]
    F, R = chip_windows(cal_codes.astype(np.int64), shift)
    y = FH.window_labels(cal_labels, len(F))
    mu, mq, t_rest = method_c(F, R, y, k, gen, share, rule, n_el, centre)
    gate = rule == 1
    # the test recording with the calibrated model: expected decisions and the reference settings
    cal_case = dict(case, mu=mu, k=k, t_rest=int(t_rest), mq=mq, be=GM.chip_back_end_model(mq), gate=gate)
    trial = MT.make_trial(cal_case, splits)
    # the general model, loaded while calibrating
    mu0, k0, mq0, t0 = general
    gen_case = dict(case, mu=mu0, k=k0, t_rest=int(t0), mq=mq0, be=GM.chip_back_end_model(mq0), gate=gate)
    for s in splits:
        name = MT.split_name(s)
        for j in range(len(s)):
            full = MT.board_writes_all(cal_case, s, j, gate)
            gen_w = MT.board_writes_all(gen_case, s, j, gate)
            n_fe, n_tail = 7, sum(len(c) for c in MT.ADC_SETUP)
            trial[f"fe_{name}_{j}"] = gen_w[:n_fe]                      # front end (T_REST: the firmware's later)
            trial[f"cal_expected_{name}_{j}"] = full[n_fe:len(full) - n_tail]   # what the firmware must write
            trial[f"tail_{name}_{j}"] = full[len(full) - n_tail:]       # ADS1299 setup
            trial[f"wc_{name}_{j}"] = gen_w                              # the general model, while calibrating
    trial.update(cal_codes16=(cal_codes >> 8).astype(np.int16), cal_labels=np.asarray(cal_labels, np.int16),
                 pack_k=np.asarray(k, np.int8), pack_Gn=np.asarray(gen[0], np.float64),
                 pack_Gs=np.asarray(gen[1], np.float64), pack_GQ=np.asarray(gen[2], np.float64).sum(0),
                 pack_share=share, pack_rule=rule, pack_nel=n_el, pack_window=CFG.window_samples,
                 pack_group_of=np.asarray(GM.GROUP_OF, np.int8),
                 cal_windows=int((y >= 0).sum()), cal_t_rest=int(t_rest),
                 cal_F=F.astype(np.int32), cal_R=R.astype(np.int32))          # golden, for diagnostics
    return trial


def fors(a):
    import fors_v3 as FV
    D = FV.Data(a.cache or ROOT / "RTL_v3" / "tb" / "cases" / "fors_front.npz")
    f = FV.Fold(D, a.subject)
    case = MT.load_case(a.case, a.seconds)
    assert int(case["filt_shift"]) == int(f.shift), "the case file was made with another filter shift"
    trial_no = int(case["meta"]["test_rep"])
    cal = (trial_no + 1) % 5 + 1
    codes_all, meta = FV.load()
    sid, ori, lab, tr = meta.T
    sel = (sid == a.subject) & (tr == cal)
    if a.cal_orient != "all":
        sel &= ori == FV.ORIENT.index(a.cal_orient)
    idx = [i for i in np.flatnonzero(sel)][:a.cal_prompts or None]
    n = int(a.cal_seconds * 1000) if a.cal_seconds else codes_all.shape[1]
    cal_codes = np.vstack([codes_all[i][:n] for i in idx])
    pieces = []
    for i in idx:                                              # each recording is one prompt; its first second
        p_ = np.full(min(n, codes_all.shape[1]), lab[i])       # is not used (the user settles into the gesture;
        p_[:SETTLE] = -1                                       # the joins between recordings stay out)
        pieces.append(p_)
    cal_labels = np.concatenate(pieces)
    share = a.share if a.share is not None else (0.9 if a.cal_orient == "all" else 0.6)
    return case, cal_codes, cal_labels, f.k, f.gen, (f.mu0, f.k0, f.mq0, 0), share, 0, FV.C, FV.centre


def ninapro(a):
    sys.argv = sys.argv[:1]
    import make_case_v3 as NC
    D = NC.Data(a.data, a.cache or "v3cache")
    f = NC.Fold(D, a.subject)
    case = MT.load_case(a.case, a.seconds)
    test_rep = int(case["meta"]["test_rep"])
    cal = f.reps[(f.reps.index(test_rep) + 1) % len(f.reps)]
    codes, lab, rep = NC.load_session(D.files[a.subject])
    # NinaPro records each movement's repetitions back to back, so the calibration repetition is one piece
    # per movement (the movement and the rest after it). The prompts are those pieces of the 10 movements
    # used, one after the other; the first 1 s after each join is not used (SETTLE), as for FORS-EMG.
    on = np.concatenate([[False], rep == cal, [False]]).astype(np.int8)
    starts, ends = np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)
    pc, pl = [], []
    for s0, s1 in zip(starts, ends):
        moving = lab[s0:s1][lab[s0:s1] != GM.REST]
        if not np.any(moving >= 0):                             # a movement the chip's model does not use
            continue
        l_ = lab[s0:s1].copy()
        l_[:SETTLE] = -1
        pc.append(codes[s0:s1])
        pl.append(l_)
    cal_codes, labels = np.vstack(pc), np.concatenate(pl)
    if a.cal_seconds:
        cal_codes, labels = cal_codes[:int(a.cal_seconds * 1000)], labels[:int(a.cal_seconds * 1000)]
    share = a.share if a.share is not None else 0.8
    return case, cal_codes, labels, f.k, f.gen, (f.mu0, f.k0, f.mq0, f.t0), share, 1, NC.C, NC.centre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("fors", "ninapro"))
    ap.add_argument("case", help="the test case file (fors_v3.py --case / make_case_v3.py --test)")
    ap.add_argument("--subject", type=int, required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--seconds", type=float, help="test recording: first seconds only")
    ap.add_argument("--cal-orient", default="rest", choices=("rest", "pronation", "supination", "all"))
    ap.add_argument("--cal-prompts", type=int, help="calibration: only the first N prompts (FORS-EMG)")
    ap.add_argument("--cal-seconds", type=float, help="calibration: S seconds per prompt (FORS) / in all (NinaPro)")
    ap.add_argument("--share", type=float)
    ap.add_argument("--data")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    a = ap.parse_args()
    case, cal_codes, cal_labels, k, gen, general, share, rule, n_el, centre = (fors if a.dataset == "fors" else ninapro)(a)
    splits = [tuple(int(c) for c in s.split("+")) for s in a.splits]
    for s in splits:
        assert sum(s) == cal_codes.shape[1] and len(s) <= 3 and max(s) <= 8, f"split {s}"
    trial = assemble(case, splits, cal_codes, cal_labels, k, gen, general, share, rule, n_el, centre)
    out = Path(a.out) if a.out else Path(a.case).with_name(Path(a.case).stem + "_calib.npz")
    np.savez_compressed(out, **trial)
    print(f"saved {out}: calibration {len(cal_codes) / 1000:.1f} s ({trial['cal_windows']} labelled windows, "
          f"share {share}, T_REST {trial['cal_t_rest']}), test {len(trial['codes16']) / 1000:.1f} s "
          f"({len(trial['expected'])} decisions), splits {', '.join(MT.split_name(s) for s in splits)}, "
          f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
