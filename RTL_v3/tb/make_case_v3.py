"""
make_case_v3.py - NinaPro DB2 through the v3 chip's arithmetic (Phase 4a; runs where the dataset is,
e.g. Colab). Only golden_model.py functions are used (the "target" design), so the numbers are the
ones the chip computes.

Data: NinaPro DB2, exercise B (files S<n>_E1_A1.mat: emg 12 Delsys electrodes at 2 kHz, restimulus,
rerepetition). The NinaPro data need registration: the cache and the case files this script writes
must NOT go into the public repository (RTL_v3/.gitignore keeps tb/cases/ out).

Gestures (DECISION 1a, 7 Dec 2026): the 10 DB2 exercise-B movements that match the team's FORS-EMG
gestures, + Rest. K = 11 class rows, the 6 groups + Rest of golden_model.GROUPS:
     DB2  1 thumb up                           -> Thumb Up
          2 index + middle extended            -> Peace
          4 thumb opposing base of little      -> Thumb Little
          6 fingers flexed together in fist    -> Hand Close
          7 pointing index                     -> Index
          8 adduction of extended fingers      -> Hand Open
         13 wrist flexion                      -> Wrist Flexion
         14 wrist extension                    -> Wrist Extension
         15 wrist radial deviation             -> Radial Deviation
         16 wrist ulnar deviation              -> Ulnar Deviation
          0 rest                               -> Rest
   The other movements (3, 5, 9-12, 17) are not used: their windows are left out of training and
   accuracy. (Check 2 and 4 against the NinaPro paper's exercise-B figure.)

The chip's path for every subject (golden_model, "target"): 2 kHz -> 1 kHz (resample_poly 1:2) ->
24-bit ADS1299 codes (volts_to_codes, gain 24) -> top 16 bits -> 5-biquad filter -> output shift ->
INT8 -> 5 features per electrode -> banks of 50, windows of 3 banks (150 ms every 50 ms) -> window
sums F. One filter output shift for everyone (a hardware constant, from the training subjects).

Model (DECISION 2: method C, 1 calibration repetition), for a held-out user u:
  1. every person's window sums are re-centred on their own centre mu' (the mean of their
     per-class means, every class equal), so the chip's mu' becomes the user's own; k is ONE
     shift per feature from the re-centred training subjects (golden rule_max on |F - mu'|)
  2. class summaries (golden_model.class_stats) of the INT8 features q = requant(F, mu', k):
     general = the other subjects, user = the calibration repetition
  3. golden_model.blend(general, user, share), LDA (golden_model.lda), quantize_rows(model, 1.0)
  4. T_REST from the user's calibration rest windows (golden_model.calibrate_t_rest)
  Without calibration: mu', k = calibrate_requant over all training windows, LDA on them, T_REST
  from the training subjects' rest windows.
Accuracy = the decision the chip makes (processor_predict on q with the strength gate) on every
window of the test repetition that lies inside one gesture or one rest period, against its label;
also per group (6 groups + Rest).

Commands (in Colab, after copying golden_model.py and this file next to each other):
  python3 make_case_v3.py --data /content/db2 --summary
        every subject held out in turn (LOSO), repetitions rotating as in the Calibration checkpoint
        (test r, validation r+1, calibration r+2): accuracy without calibration and with method C
        for every share; the share is chosen on the validation repetitions. Prints the table for
        the paper and saves summary_v3.json.
  python3 make_case_v3.py --data /content/db2 --gates
        the strength-gate threshold T_REST (computed by the microcontroller at calibration): every
        candidate rule below, on every subject and repetition rotation (method C, the share from
        summary_v3.json); the rule is chosen on the VALIDATION repetitions by balanced accuracy and
        reported on the test repetitions, with a confusion matrix. Saves gates_v3.json; --test then
        uses the chosen rule.
  python3 make_case_v3.py --data /content/db2 --rest
        what the prosthesis would do: the chip's decisions over each user's WHOLE session in time order,
        confirm-M on the group exactly as on the chip, measured on the test repetition's movements:
        gesture dropout (the confirmed output falls back to Rest during a held gesture), missed
        gestures, latency, false activation during rest. For the chip's own settings: gate off / team
        rule / mean x 0.5, and M = 4, 6, 8.
  python3 make_case_v3.py --data /content/db2 --test 1 --rep 3 [--share 0.6] [--gate mean*1.5]
        the simulation case for subject 1: model calibrated (method C) on the repetition after the
        test repetition (rep 4), 1.5 s of each gesture of repetition 3 with 0.5 s of rest before it,
        + 0.5 s warm-up; saves cases/ninapro_s1_r3.npz (codes, mu', k, filter shift, T_REST, the
        model, labels, and the golden accuracy on the whole test repetition)
  python3 make_case_v3.py --data /content/db2 --cal-study [--cal-k 0,1,2,3]
        (18 Dec 2026) the calibration budget: the general model (K = 0) and method C with K = 1, 2, 3
        calibration repetitions, all on the SAME test repetitions; the share is chosen on validation for
        each K. At the chip's settings (team T_REST rule, confirm-4): window and held accuracy, false
        activation, dropout, latency, false activations per minute, dropouts per minute, movements right;
        then the ERROR MAP: every test read-out by its distance to the nearest label change, so errors at
        onset / release can be told apart from steady-state errors. Saves cal_study_v3.json.
  python3 make_case_v3.py --data /content/db2 --rest-fix
        (19 Dec 2026) the Rest-or-gesture decision, 1 calibration repetition: who says Rest (the strength gate or
        the LDA's Rest row), every two-level strength gate (idea 3) and low-confidence rejection (idea 4), chosen
        on the validation repetitions by balanced held accuracy and reported on the test repetitions, then where
        the errors are now. Saves rest_fix_v3.json.
  python3 make_case_v3.py --data /content/db2 --clf-study
        (19 Dec 2026) what limits the classifier, same features, gate and confirm-4: the chip LDA, the same LDA
        with float weights and with float features, a two-stage rest/moving + gesture decision, stronger
        adaptation of means and covariance (MCU only), and a small neural network the MCU could run; chosen
        per family on validation, reported on test. Saves clf_study_v3.json.
  python3 make_case_v3.py --data /content/db2 --quant-feat
        (19 Dec 2026) part 1: the INT8 weight loss - a common row shift picked by the MCU, float bias vs float
        weights, 10/12/16-bit weights; part 2: the headroom of better features in float (log of the window
        sums, log moments of x, dx, ddx). Same gate, confirm-4 and rotations. Saves quant_feat_v3.json.
  python3 make_case_v3.py --data /content/db2 --user-sim
        (19 Dec 2026) what the user would feel: a simple hand model (limited speed) driven by the confirmed
        output; each user's 6, 4, 3 or 2 grips; Rest relaxes / holds / holds with strength-following speed;
        movements reached, time, lost after reaching, wrong motion, clean, hand moves per minute of rest;
        chip today, MCU-only fixes, and the future features. Saves user_sim_v3.json.
  python3 make_case_v3.py --data /content/db2 --switch-study
        (19 Dec 2026) when the wrong motion of --user-sim happens and which command causes it, then rules on the
        MCU between the chip and the hand: a switch must last longer, lock until Rest, a start must last longer.
        6, 4 and 3 grips, MCU fix + gate x1.5, smooth control. Saves switch_study_v3.json.
  python3 make_case_v3.py --data /content/db2 --switch-study2
        (19 Dec 2026) second round of MCU switch rules: switch +0.4 to +1 s, a longer delay for a command opposite to
        the last movement (e.g. opening after grip), start delay; scored as recorded and with the user relaxing
        0.5 s after the hand reached (an assumption), with the chance a relaxed hold is kept 10/30/60 s.
        4 and 3 grips. Saves switch_study2_v3.json.
  python3 make_case_v3.py --data /content/db2 --switch-study3
        (19 Dec 2026) third round, 3 grips: letting go after a grip (the opposite delay), why movements do not
        reach (Rest / wrong gesture / too slow / held by the rules / broken up), full speed at 1/3 instead of 1/2
        of the calibration strength, and 'hold +X' after 1 s of Rest. Saves switch_study3_v3.json.
  --cache DIR keeps every subject's window sums (default ./v3cache) so the filter runs only once.
"""
import argparse
import json
from collections import Counter
import re
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_model as GM                                       # noqa: E402

CFG = GM.make_config("target")
CFG_FEAT = GM.make_config("target", dead_rule="none")             # training does not need the dead flag
DESIGN = GM.design_filter(CFG)
B, N, WIN = CFG.bank_len, CFG.n_banks, CFG.window_samples
C = 12
DB2_TO_LABEL = {1: "Thumb Up", 2: "Peace", 4: "Thumb Little", 6: "Hand Close", 7: "Index", 8: "Hand Open",
                13: "Wrist Flexion", 14: "Wrist Extension", 15: "Radial Deviation", 16: "Ulnar Deviation",
                0: "Rest"}
LAB = {db2: GM.LABELS.index(name) for db2, name in DB2_TO_LABEL.items()}
USED = sorted(LAB.values())                                        # 11 class rows
SHARES = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)
SHIFT_PCT = 99.99                                                  # filter shift: loudest output, robust to spikes


# ------------------------------------------------------------------ loading and the chip's front end
def load_session(path):
    """One S<n>_E1_A1.mat -> codes (T x 12, 1 kHz), label per sample (FORS index, -1 = movement not
    used), repetition per sample (rest periods carry the repetition before them)."""
    import scipy.io as sio
    m = sio.loadmat(path)
    emg = m["emg"][:, :C].astype(np.float64)
    stim = m["restimulus"].ravel().astype(int)
    rep = m["rerepetition"].ravel().astype(int)
    v = resample_poly(emg, 1, 2, axis=0)                           # 2 kHz -> 1 kHz
    idx = np.minimum(np.arange(len(v)) * 2, len(stim) - 1)         # labels: the matching 2 kHz sample
    stim, rep = stim[idx], rep[idx]
    lab = np.array([LAB.get(s, -1) for s in stim])
    rep_ff = rep.copy()                                            # rest gets the repetition before it
    last = 0
    for t in range(len(rep_ff)):
        if rep_ff[t] > 0:
            last = rep_ff[t]
        elif lab[t] == LAB[0]:
            rep_ff[t] = last
    return GM.volts_to_codes(v, CFG), lab, rep_ff


def subject_files(data_dir):
    out = {}
    for p in sorted(Path(data_dir).rglob("S*_E1_A1.mat")):
        out[int(re.match(r"S(\d+)_E1_A1", p.name).group(1))] = p
    assert out, f"no S*_E1_A1.mat found under {data_dir}"
    return out


def front_end(codes):
    """The chip's filter on a whole session: the last section's output y (T x 12, int32)."""
    y = GM.filter_wide(GM.code_to_filter_input(codes, CFG), DESIGN)
    assert np.abs(y).max() < (1 << 31)
    return y.astype(np.int32)


def windows(y, shift, lab, rep):
    """Window sums F (nb x 60), strength sums (nb,), label / repetition per read-out (-1 = mixed or
    unused: the window does not lie inside one gesture or one rest period)."""
    x8 = GM.filter_out_int8(y.astype(np.int64), shift, DESIGN.S)
    f = GM.chip_features(x8, CFG_FEAT)
    F = GM.window_matrix(f["win"])[:, 0, :]
    nb = F.shape[0]
    wl, wr = np.full(nb, -1), np.full(nb, -1)
    for r in range(N - 1, nb):                                     # windows with all N banks filled
        a, b = (r - N + 1) * B, (r + 1) * B
        if lab[a] >= 0 and np.all(lab[a:b] == lab[a]) and np.all(rep[a:b] == rep[a]):
            wl[r], wr[r] = lab[a], rep[a]
    return F, f["rest_sum"][:, 0], wl, wr


class Data:
    """Every subject's filter output (cached), and window sums per filter shift (cached)."""

    def __init__(self, data_dir, cache):
        self.files = subject_files(data_dir)
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.y, self.lab, self.rep, self.ymax, self.codes = {}, {}, {}, {}, {}
        for sid, p in self.files.items():
            fn = self.cache / f"s{sid}_front.npz"
            if fn.exists():
                z = np.load(fn)
                self.y[sid], self.lab[sid], self.rep[sid] = z["y"], z["lab"], z["rep"]
            else:
                codes, lab, rep = load_session(p)
                self.y[sid], self.lab[sid], self.rep[sid] = front_end(codes), lab, rep
                np.savez_compressed(fn, y=self.y[sid], lab=lab, rep=rep)
            self.ymax[sid] = float(np.percentile(np.abs(self.y[sid][2000:]), SHIFT_PCT))
            n = np.bincount(self.lab[sid][self.lab[sid] >= 0], minlength=GM.K_ALL)[USED]
            print(f"subject {sid:2d}: {len(self.lab[sid]) / 1000:6.1f} s, samples per class {n.tolist()}", flush=True)
        self._w = {}

    def shift_for(self, sids):
        """The filter output shift (hardware constant) from these subjects' loudest output."""
        return GM.choose_filter_shift(max(self.ymax[s] for s in sids), DESIGN.S, CFG.filt_out_shift_max)

    def win(self, sid, shift):
        if (sid, shift) not in self._w:
            self._w[(sid, shift)] = windows(self.y[sid], shift, self.lab[sid], self.rep[sid])
        return self._w[(sid, shift)]


# ------------------------------------------------------------------ the model
def centre(F, y):
    """Re-centring offset: mean of the per-class means, every class equal (rounded, >= 0)."""
    return np.round(np.mean([F[y == c].mean(0) for c in np.unique(y)], axis=0)).astype(np.int64)


def k_rule(dev):
    """golden rule_max on the deviations |F - mu'|: smallest k with which nothing clips."""
    k = np.ceil(np.log2(np.maximum(dev, 1) / GM.INT8_MAX)).astype(np.int64)
    return np.clip(k, CFG.k_min, CFG.k_max)


def labelled(F, R, wl, wr, reps=None):
    m = wl >= 0
    if reps is not None:
        m &= np.isin(wr, reps)
    return F[m], R[m], wl[m]


def fit(stats):
    model = GM.lda(*stats)
    mq = GM.quantize_rows(model, 1.0)
    return mq


def accuracy(mq, q, R, y, t_rest):
    """Window accuracy of the chip's decision (gesture, and group) with the strength gate."""
    p = GM.processor_predict(mq, q, R < t_rest)
    return 100 * np.mean(p == y), 100 * np.mean(GM.GROUP_OF[p] == GM.GROUP_OF[y])


def balanced(p, y):
    """Balanced accuracy: the mean over the classes present of each class's accuracy (every class
    counts equally, so the long rest periods do not dominate)."""
    return 100 * np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])


# ------------------------------------------------------------------ strength-gate threshold rules
# All computed by the microcontroller at calibration from the user's calibration windows: strength
# sums R (rest windows Rr, gesture windows Rg). The chip only compares R < T_REST.
def t_rule(rule, Rr, Rg):
    Rr = np.asarray(Rr, np.float64)
    Rg = np.asarray(Rg, np.float64)
    if rule == "team":                                      # golden_model.calibrate_t_rest (OPEN-Q4)
        return GM.calibrate_t_rest(Rr, C, WIN)[0]
    if rule == "off":
        return 0
    if rule == "geo_nz":                                    # geometric mean of the non-zero rest windows
        nz = Rr[Rr > 0]
        return int(np.ceil(np.exp(np.mean(np.log(nz))))) if len(nz) else 0
    if rule.startswith("mean*"):
        return int(np.ceil(Rr.mean() * float(rule[5:])))
    if rule.startswith("median*"):
        return int(np.ceil(np.median(Rr) * float(rule[7:])))
    if rule.startswith("pct"):
        return int(np.ceil(np.percentile(Rr, float(rule[3:]))))
    if rule == "mid":                                       # between rest and the weak end of the gestures
        return int(np.ceil(np.sqrt(max(np.median(Rr), 1) * max(np.percentile(Rg, 10), 1))))
    raise ValueError(rule)


RULES = (["team", "off", "geo_nz"] + [f"mean*{m}" for m in (0.5, 1, 1.5, 2, 3)]
         + [f"median*{m}" for m in (1, 1.5, 2, 3)] + [f"pct{q}" for q in (90, 95, 99)] + ["mid"])


class Fold:
    """Everything for one held-out user that does not depend on the repetitions chosen."""

    def __init__(self, D, user):
        self.D, self.user = D, user
        self.tr = [s for s in D.files if s != user]
        self.shift = D.shift_for(self.tr)
        W = {s: D.win(s, self.shift) for s in D.files}
        self.W = W
        L = {s: labelled(*W[s]) for s in self.tr}                   # (F, R, y) per training subject
        cen = {s: centre(L[s][0], L[s][2]) for s in self.tr}
        self.k = k_rule(np.max([np.abs(L[s][0] - cen[s]).max(0) for s in self.tr], axis=0))
        self.gen = None
        for s in self.tr:
            st = GM.class_stats(GM.requant(L[s][0], cen[s], self.k), L[s][2])
            self.gen = st if self.gen is None else tuple(a + b for a, b in zip(self.gen, st))
        # without calibration
        Fa = np.vstack([L[s][0] for s in self.tr])
        ya = np.concatenate([L[s][2] for s in self.tr])
        Ra = np.concatenate([L[s][1] for s in self.tr])
        self.mu0, self.k0 = GM.calibrate_requant(Fa, CFG)
        self.mq0 = fit(GM.class_stats(GM.requant(Fa, self.mu0, self.k0), ya))
        self.t0, _ = GM.calibrate_t_rest(Ra[ya == GM.REST], C, WIN)
        self.reps = sorted(set(W[user][3][W[user][3] > 0].tolist()))

    def calibrated(self, cal_reps, share, gate="team"):
        F, R, y = labelled(*self.W[self.user], cal_reps)
        mu = centre(F, y)
        user = GM.class_stats(GM.requant(F, mu, self.k), y)
        stats = self.gen if share == 0 else GM.blend(self.gen, user, share)
        Rr, Rg = R[y == GM.REST], R[y != GM.REST]
        return dict(mq=fit(stats), mu=mu, k=self.k, t_rest=t_rule(gate, Rr, Rg), shift=self.shift,
                    Rr=Rr, Rg=Rg)

    def predict(self, m, reps):
        """Decisions WITHOUT the gate, the strength sums and the labels on these repetitions."""
        F, R, y = labelled(*self.W[self.user], reps)
        p = GM.processor_predict(m["mq"], GM.requant(F, m["mu"], m["k"]), None)
        return p, R, y

    def general(self):
        return dict(mq=self.mq0, mu=self.mu0, k=self.k0, t_rest=self.t0, shift=self.shift)

    def acc(self, m, reps):
        F, R, y = labelled(*self.W[self.user], reps)
        return accuracy(m["mq"], GM.requant(F, m["mu"], m["k"]), R, y, m["t_rest"])


# ------------------------------------------------------------------ LOSO summary
def summary(D):
    users = sorted(D.files)
    base, val, test = [], {s: [] for s in SHARES}, {s: [] for s in SHARES}
    gbase, gtest = [], {s: [] for s in SHARES}
    bbase, btest = [], {s: [] for s in SHARES}
    for u in users:
        f = Fold(D, u)
        reps = f.reps
        assert len(reps) >= 3, f"subject {u}: repetitions {reps}"
        b_u, v_u, t_u, gb_u, gt_u = [], {s: [] for s in SHARES}, {s: [] for s in SHARES}, [], {s: [] for s in SHARES}
        bb_u, bt_u = [], {s: [] for s in SHARES}
        for i in range(len(reps)):
            t, v, cal = reps[i], reps[(i + 1) % len(reps)], [reps[(i + 2) % len(reps)]]
            pg, Rg_, yg = f.predict(f.general(), [t])
            bb_u.append(balanced(np.where(Rg_ < f.general()["t_rest"], GM.REST, pg), yg))
            a, g = f.acc(f.general(), [t])
            b_u.append(a); gb_u.append(g)
            for s in SHARES:
                m = f.calibrated(cal, s)
                v_u[s].append(f.acc(m, [v])[0])
                a, g = f.acc(m, [t])
                t_u[s].append(a); gt_u[s].append(g)
                pt, Rt, yt = f.predict(m, [t])
                bt_u[s].append(balanced(np.where(Rt < m["t_rest"], GM.REST, pt), yt))
        base.append(np.mean(b_u)); gbase.append(np.mean(gb_u)); bbase.append(np.mean(bb_u))
        for s in SHARES:
            val[s].append(np.mean(v_u[s])); test[s].append(np.mean(t_u[s])); gtest[s].append(np.mean(gt_u[s]))
            btest[s].append(np.mean(bt_u[s]))
        print(f"user {u:2d} (filter shift {f.shift}): no calibration {base[-1]:5.1f} %   method C: "
              + "  ".join(f"s={s:.1f} {test[s][-1]:5.1f}" for s in SHARES), flush=True)
    best = max(SHARES, key=lambda s: np.mean(val[s]))
    ci = lambda x: 1.96 * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    a, b = np.array(test[best]), np.array(base)
    out = dict(subjects=len(users), share=best, classes=[GM.LABELS[c] for c in USED],
               no_calibration=[float(b.mean()), float(ci(b))],
               method_c=[float(a.mean()), float(ci(a))],
               no_calibration_group=[float(np.mean(gbase)), float(ci(gbase))],
               method_c_group=[float(np.mean(gtest[best])), float(ci(gtest[best]))],
               no_calibration_balanced=[float(np.mean(bbase)), float(ci(bbase))],
               method_c_balanced=[float(np.mean(btest[best])), float(ci(btest[best]))],
               per_share_validation={str(s): float(np.mean(val[s])) for s in SHARES})
    print(f"\nshare chosen on the validation repetitions: {best}")
    print(f"{len(users)} subjects, 11 classes (10 gestures + Rest), window accuracy of the chip's decision:")
    print(f"  no calibration      : {b.mean():5.2f} % +/- {ci(b):.2f}   groups {np.mean(gbase):5.2f} % +/- {ci(gbase):.2f}")
    print(f"  method C, 1 rep     : {a.mean():5.2f} % +/- {ci(a):.2f}   groups {np.mean(gtest[best]):5.2f} % +/- {ci(gtest[best]):.2f}")
    print(f"  balanced accuracy   : no calibration {np.mean(bbase):5.2f} % +/- {ci(bbase):.2f}, method C "
          f"{np.mean(btest[best]):5.2f} % +/- {ci(btest[best]):.2f}   (every class counts equally)")
    print(f"  gain {(a - b).mean():+.2f} points, {int((a > b).sum())} of {len(a)} users improve")
    Path("summary_v3.json").write_text(json.dumps(out, indent=1))
    print("saved summary_v3.json")


# ------------------------------------------------------------------ strength-gate rules
def gates(D, share):
    """Every T_REST rule on every subject and rotation (method C, this share); chosen on validation."""
    users = sorted(D.files)
    keys = ("acc", "bal", "grp", "rest_caught", "gest_forced")
    res = {r: {"val": [], **{k: [] for k in keys}} for r in RULES}
    conf = {r: np.zeros((len(USED), len(USED))) for r in RULES}
    pos = {c: i for i, c in enumerate(USED)}
    for u in users:
        f = Fold(D, u)
        reps = f.reps
        per = {r: {"val": [], **{k: [] for k in keys}} for r in RULES}
        for i in range(len(reps)):
            t, v, cal = reps[i], reps[(i + 1) % len(reps)], [reps[(i + 2) % len(reps)]]
            m = f.calibrated(cal, share)
            pv, Rv, yv = f.predict(m, [v])
            pt, Rt, yt = f.predict(m, [t])
            for r in RULES:
                T = t_rule(r, m["Rr"], m["Rg"])
                gv = np.where(Rv < T, GM.REST, pv)
                gt = np.where(Rt < T, GM.REST, pt)
                per[r]["val"].append(balanced(gv, yv))
                per[r]["acc"].append(100 * np.mean(gt == yt))
                per[r]["bal"].append(balanced(gt, yt))
                per[r]["grp"].append(100 * np.mean(GM.GROUP_OF[gt] == GM.GROUP_OF[yt]))
                rest, gest = yt == GM.REST, yt != GM.REST
                per[r]["rest_caught"].append(100 * np.mean(Rt[rest] < T) if rest.any() else 0)
                per[r]["gest_forced"].append(100 * np.mean(Rt[gest] < T) if gest.any() else 0)
                for a, b in zip(yt, gt):
                    conf[r][pos[a], pos[b]] += 1
        for r in RULES:
            for k in per[r]:
                res[r][k].append(np.mean(per[r][k]))
        print(f"user {u:2d}: balanced accuracy  " + "  ".join(f"{r} {res[r]['bal'][-1]:.1f}" for r in
                                                              ("team", "off", "mean*1.5", "median*2", "mid")), flush=True)
    ci = lambda x: 1.96 * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    best = max(RULES, key=lambda r: np.mean(res[r]["val"]))
    print(f"\n{len(users)} subjects, method C (share {share}), test repetitions; chosen on VALIDATION balanced accuracy: {best}")
    print(f"{'rule':10s} {'valid.bal':>9s} {'window acc':>14s} {'balanced acc':>14s} {'groups':>14s} "
          f"{'rest caught':>11s} {'gesture forced':>14s}")
    for r in RULES:
        z = res[r]
        print(f"{r:10s} {np.mean(z['val']):8.2f}% {np.mean(z['acc']):7.2f}% +/-{ci(z['acc']):4.2f} "
              f"{np.mean(z['bal']):7.2f}% +/-{ci(z['bal']):4.2f} {np.mean(z['grp']):7.2f}% +/-{ci(z['grp']):4.2f} "
              f"{np.mean(z['rest_caught']):10.1f}% {np.mean(z['gest_forced']):13.2f}%" + ("   <- chosen" if r == best else ""))
    names = [GM.LABELS[c][:12] for c in USED]
    for r in dict.fromkeys([best, "team", "off"]):
        cm = conf[r] / conf[r].sum(1, keepdims=True) * 100
        print(f"\nconfusion matrix, rule {r} (rows = true class, % of its test windows, all subjects):")
        print(" " * 13 + "".join(f"{n[:6]:>7s}" for n in names))
        for i, n in enumerate(names):
            print(f"{n:13s}" + "".join(f"{v:7.1f}" for v in cm[i]))
    out = dict(share=share, chosen=best, rules={r: {k: [float(np.mean(v)), float(ci(v))] for k, v in res[r].items()}
                                                 for r in RULES},
               confusion_chosen=conf[best].tolist(), classes=[GM.LABELS[c] for c in USED])
    Path("gates_v3.json").write_text(json.dumps(out, indent=1))
    print("saved gates_v3.json")


# ------------------------------------------------------------------ Rest at the confirmed output
# The chip's own settings only (no chip change): the strength-gate rule (T_REST, from the calibration
# windows) and M of confirm-M (setting 0x7E3). Hysteresis towards Rest (M_rest > M) was measured on
# 7 Dec 2026 and rejected: each point of dropout it removed cost ~2.5 points of false activation.
CONFIGS = [(g, m) for g in ("off", "team", "mean*0.5") for m in (4, 6, 8)]
# --confirm-sweep (13 Dec 2026): the latency side of confirm-M, M = 1 (no confirmation) .. 6, gate on and off
CONFIGS_SWEEP = [(g, m) for g in ("team", "off") for m in (1, 2, 3, 4, 6)]
RELEASE = 10                                   # read-outs (0.5 s) after a movement ends: the output may still
                                               # show the gesture while the user relaxes; not counted as false


def confirm_hyst(groups, M, M_rest):
    """confirm-M on the group (golden_model.ConfirmState), with hysteresis towards Rest: the output
    changes to Rest only after M_rest equal Rest decisions, to a gesture group after M. M_rest = M is
    exactly the chip (ConfirmState)."""
    out, state, run, last = np.empty(len(groups), int), GM.GROUP_NONE, 0, None
    for i, g in enumerate(groups):
        run = run + 1 if g == last else 1
        last = g
        need = M_rest if g == GM.REST_GROUP else M
        if g != state and run >= need:
            state = g
        out[i] = state
    return out


def segments(lab_end, rep_end):
    """Runs of read-outs with the same (label, repetition) at the window's last sample."""
    edges = np.flatnonzero((np.diff(lab_end) != 0) | (np.diff(rep_end) != 0)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(lab_end)]
    return [(a, b, int(lab_end[a]), int(rep_end[a])) for a, b in zip(starts, ends)]


def rest_study(D, share, sweep=False):
    CONFIGS = CONFIGS_SWEEP if sweep else globals()["CONFIGS"]
    users = sorted(D.files)
    keys = ("dropout", "missed", "latency", "false", "correct", "held", "lat_ok", "switches")
    res = {c: {k: [] for k in keys} for c in CONFIGS}
    for u in users:
        f = Fold(D, u)
        F, R, _, _ = f.W[u]
        nb = F.shape[0]
        ends = (np.arange(nb) + 1) * B - 1
        lab_end, rep_end = D.lab[u][ends], D.rep[u][ends]
        segs = segments(lab_end, rep_end)
        per = {c: {k: [] for k in keys} for c in CONFIGS}
        for i, t in enumerate(f.reps):
            cal = [f.reps[(i + 2) % len(f.reps)]]
            m = f.calibrated(cal, share)
            q = GM.requant(F, m["mu"], m["k"])
            p0 = GM.processor_predict(m["mq"], q, None)
            for gate, M in CONFIGS:
                T = t_rule(gate, m["Rr"], m["Rg"])
                grp = GM.GROUP_OF[np.where(R < T, GM.REST, p0)]
                c = confirm_hyst(grp, M, M)                            # exactly the chip's confirm-M
                drop, miss, lat, fals, corr, lat_ok = [], [], [], [], [], []
                n_sw, t_held = 0, 0                                    # output changes inside held periods
                held_ok, held_n = 0, 0                                 # slides' format: groups, confirmed,
                                                                       # once held (0.5 s into a movement or a rest)
                for a, b, lb, rp in segs:
                    if rp != t or lb < 0:
                        continue
                    cs = c[a:b]
                    if b - a > RELEASE:                                # spurious switches: changes of the output
                        h = cs[RELEASE:]                               # while one gesture or rest is held
                        n_sw += int(np.sum(h[1:] != h[:-1]))
                        t_held += len(h) * B / 1000
                    if lb != GM.REST:                                  # a held gesture
                        ok = np.flatnonzero(cs == GM.GROUP_OF[lb])
                        if len(ok):
                            lat_ok.append(ok[0] * B)                   # ms to the first CORRECT group
                        active = np.flatnonzero((cs != GM.REST_GROUP) & (cs != GM.GROUP_NONE))
                        if len(active) == 0:
                            miss.append(1)
                            continue
                        miss.append(0)
                        lat.append(active[0] * B)                       # ms (1 read-out = B ms)
                        drop.append(np.mean(cs[active[0]:] == GM.REST_GROUP))
                        corr.append(np.mean(cs == GM.GROUP_OF[lb]))
                        held_ok += int(np.sum(cs[RELEASE:] == GM.GROUP_OF[lb]))
                        held_n += max(0, len(cs) - RELEASE)
                    elif b - a > RELEASE:                              # rest, after the release time
                        rest_part = cs[RELEASE:]
                        fals.append(np.mean((rest_part != GM.REST_GROUP) & (rest_part != GM.GROUP_NONE)))
                        held_ok += int(np.sum(rest_part == GM.REST_GROUP))
                        held_n += len(rest_part)
                pr = per[(gate, M)]
                pr["dropout"].append(100 * np.mean(drop) if drop else 0)
                pr["missed"].append(100 * np.mean(miss) if miss else 0)
                pr["latency"].append(np.median(lat) if lat else np.nan)
                pr["false"].append(100 * np.mean(fals) if fals else 0)
                pr["correct"].append(100 * np.mean(corr) if corr else 0)
                pr["held"].append(100 * held_ok / held_n if held_n else 0)
                pr["lat_ok"].append(np.median(lat_ok) if lat_ok else np.nan)
                pr["switches"].append(n_sw / t_held if t_held else 0)
        for cfg in CONFIGS:
            for k in keys:
                res[cfg][k].append(np.nanmean(per[cfg][k]))
        show = (("team", 1), ("team", 3), ("team", 4)) if sweep else (("off", 4), ("team", 4), ("off", 8))
        print(f"user {u:2d}: " + "  ".join(f"{g}/M{M}: drop {res[(g, M)]['dropout'][-1]:4.1f} false {res[(g, M)]['false'][-1]:4.1f}"
                                         for g, M in show), flush=True)
    ci = lambda x: 1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x))) if len(x) > 1 else 0.0
    print(f"\n{len(users)} subjects, method C (share {share}); measured on the test repetitions (all rotations), at "
          f"the CONFIRMED output (confirm-M on the group, exactly as the chip):")
    print("  dropout         = time the output shows Rest during a held gesture, after it first showed a gesture")
    print("  missed          = held gestures for which the output never left Rest")
    print("  latency         = movement start -> first gesture group on the output (median, ms)")
    print(f"  false activation= time a gesture group is shown during rest ({RELEASE * B} ms release excluded)")
    print("  correct group   = time the output shows the RIGHT group during a held gesture (onset included)")
    print("  held accuracy   = the slides' format: the output's group is right, gestures and rest, from 0.5 s into each")
    print("  correct latency = movement start -> first CORRECT group on the output (median, ms)")
    print(f"  switches        = changes of the output per second while one gesture or rest is held ({RELEASE * B} ms in)")
    print(f"{'gate':>9s} {'M':>3s} {'dropout':>14s} {'missed':>14s} {'latency':>10s} {'false act.':>14s} {'correct grp':>14s} "
          f"{'held acc.':>14s} {'corr. lat':>10s} {'switches/s':>11s}")
    for cfg in CONFIGS:
        z = res[cfg]
        print(f"{cfg[0]:>9s} {cfg[1]:3d} {np.mean(z['dropout']):7.2f}% +/-{ci(z['dropout']):4.2f} "
              f"{np.mean(z['missed']):7.2f}% +/-{ci(z['missed']):4.2f} {np.nanmean(z['latency']):7.0f} ms "
              f"{np.mean(z['false']):7.2f}% +/-{ci(z['false']):4.2f} {np.mean(z['correct']):7.2f}% +/-{ci(z['correct']):4.2f} "
              f"{np.mean(z['held']):7.2f}% +/-{ci(z['held']):4.2f} {np.nanmean(z['lat_ok']):7.0f} ms "
              f"{np.mean(z['switches']):8.2f}"
              + ("   <- D17" if cfg == ("team", GM.CONFIRM_M) else ""))
    out = {f"{g}/M{M}": {k: [float(np.nanmean(v)), float(ci(v))] for k, v in res[(g, M)].items()} for g, M in CONFIGS}
    name = "rest_v3_confirm.json" if sweep else "rest_v3.json"
    Path(name).write_text(json.dumps(dict(share=share, results=out), indent=1))
    print(f"saved {name}")


# ------------------------------------------------------------------ window study (13 Dec 2026)
# Window length (B x N samples) and step (B) are chip settings (B 2-100, N 1-4: 0x7F5, 0x7F6); the model must be
# re-made for each window. For every (window, step) below, the whole LOSO pipeline is re-run (filter output
# from the cache, windows, general model, method C, the team's T_REST rule) and the decision stream is
# post-processed with confirm-M (the chip) or a majority vote over the last K decisions (a candidate change).
WINDOW_CONFIGS = [(25, 4), (50, 2), (30, 4), (50, 3), (38, 4), (50, 4), (63, 4), (75, 4), (100, 3)]
POST = [("M", m) for m in (1, 2, 3, 4, 6)] + [("vote", k) for k in (3, 5, 7)]
REF = ("150/50", "M4")                       # today: B 50, N 3, confirm-4 (D17)


def set_window(Bv, Nv, D=None):
    """Use banks of Bv samples, windows of Nv banks, everywhere in this module (and drop cached windows)."""
    global B, N, WIN, CFG_FEAT, RELEASE
    B, N, WIN = Bv, Nv, Bv * Nv
    CFG_FEAT = GM.make_config("target", dead_rule="none", bank_len=Bv, n_banks=Nv)
    RELEASE = int(round(500 / Bv))                                 # 0.5 s, whatever the step
    if D is not None:
        D._w = {}


def vote(groups, K):
    """Majority vote: the output changes to g when g is more than half of the last K decisions."""
    out, state = np.empty(len(groups), int), GM.GROUP_NONE
    for i in range(len(groups)):
        w = groups[max(0, i - K + 1):i + 1]
        vals, cnt = np.unique(w, return_counts=True)
        j = int(np.argmax(cnt))
        if cnt[j] * 2 > K and vals[j] != state:
            state = vals[j]
        out[i] = state
    return out


def post_process(groups, kind, k):
    return confirm_hyst(groups, k, k) if kind == "M" else vote(groups, k)


def controller_delay(Bv, Nv, kind, k):
    """Analytic controller delay (ms): half the window + half a step (waiting for the next decision) +
    processing (~1 ms) + the decisions the post-processing waits for."""
    extra = (k - 1) if kind == "M" else (k // 2)
    return Bv * Nv / 2 + Bv / 2 + 1 + extra * Bv


def held_metrics(c, segs, t, grp_raw):
    """Metrics of one test repetition at the post-processed output c (raw window groups grp_raw)."""
    drop, miss, lat, lat_ok, fals = [], [], [], [], []
    held_ok = held_n = n_sw = 0
    t_held, win_ok, win_n = 0.0, 0, 0
    for a, b, lb, rp in segs:
        if rp != t or lb < 0:
            continue
        cs = c[a:b]
        win_ok += int(np.sum(grp_raw[a:b] == GM.GROUP_OF[lb]))
        win_n += b - a
        if b - a > RELEASE:
            h = cs[RELEASE:]
            n_sw += int(np.sum(h[1:] != h[:-1]))
            t_held += len(h) * B / 1000
        if lb != GM.REST:
            ok = np.flatnonzero(cs == GM.GROUP_OF[lb])
            if len(ok):
                lat_ok.append(ok[0] * B)
            active = np.flatnonzero((cs != GM.REST_GROUP) & (cs != GM.GROUP_NONE))
            if len(active) == 0:
                miss.append(1)
                continue
            miss.append(0)
            lat.append(active[0] * B)
            drop.append(np.mean(cs[active[0]:] == GM.REST_GROUP))
            held_ok += int(np.sum(cs[RELEASE:] == GM.GROUP_OF[lb]))
            held_n += max(0, len(cs) - RELEASE)
        elif b - a > RELEASE:
            rest_part = cs[RELEASE:]
            fals.append(np.mean((rest_part != GM.REST_GROUP) & (rest_part != GM.GROUP_NONE)))
            held_ok += int(np.sum(rest_part == GM.REST_GROUP))
            held_n += len(rest_part)
    return dict(win_grp=100 * win_ok / win_n if win_n else np.nan,
                held=100 * held_ok / held_n if held_n else np.nan,
                latency=np.median(lat) if lat else np.nan, lat_ok=np.median(lat_ok) if lat_ok else np.nan,
                false=100 * np.mean(fals) if fals else 0.0, dropout=100 * np.mean(drop) if drop else 0.0,
                missed=100 * np.mean(miss) if miss else 0.0, switches=n_sw / t_held if t_held else 0.0)


def window_study(D, share, out_json):
    """Every (window, step) of WINDOW_CONFIGS x every post-processing of POST, 40 users, all rotations, gate on
    with the team's rule (D17). Results are saved after each window (resume: windows already in out_json are
    skipped), then the table and the choice by the rule fixed in advance."""
    out_json = Path(out_json)
    res = json.loads(out_json.read_text()) if out_json.exists() else {}
    keys = ("win_grp", "held", "latency", "lat_ok", "false", "dropout", "missed", "switches")
    for Bv, Nv in WINDOW_CONFIGS:
        wkey = f"{Bv * Nv}/{Bv}"
        if wkey in res:
            print(f"window {wkey}: already in {out_json}, skipped", flush=True)
            continue
        set_window(Bv, Nv, D)
        acc = {f"{kd}{k}": {m: [] for m in keys} for kd, k in POST}
        for u in sorted(D.files):
            f = Fold(D, u)
            F, R, _, _ = f.W[u]
            nb = F.shape[0]
            ends = (np.arange(nb) + 1) * B - 1
            segs = segments(D.lab[u][ends], D.rep[u][ends])
            per = {pk: {m: [] for m in keys} for pk in acc}
            for i, t in enumerate(f.reps):
                m = f.calibrated([f.reps[(i + 2) % len(f.reps)]], share, "team")
                p0 = GM.processor_predict(m["mq"], GM.requant(F, m["mu"], m["k"]), None)
                grp = GM.GROUP_OF[np.where(R < m["t_rest"], GM.REST, p0)]
                for kd, k in POST:
                    r = held_metrics(post_process(grp, kd, k), segs, t, grp)
                    for mk in keys:
                        per[f"{kd}{k}"][mk].append(r[mk])
            for pk in acc:
                for mk in keys:
                    acc[pk][mk].append(float(np.nanmean(per[pk][mk])))
            print(f"window {wkey} user {u:2d}: M4 held {acc['M4']['held'][-1]:5.1f} % corr.lat "
                  f"{acc['M4']['lat_ok'][-1]:5.0f} ms", flush=True)
        ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x))))
        res[wkey] = {pk: {mk: [float(np.nanmean(v)), ci(v)] for mk, v in d.items()} for pk, d in acc.items()}
        res[wkey]["_cfg"] = dict(B=Bv, N=Nv)
        out_json.write_text(json.dumps(res, indent=1))
        print(f"window {wkey}: saved to {out_json}", flush=True)
    window_table(res)


def window_table(res):
    print("\nWINDOW STUDY, NinaPro DB2, 40 subjects, LOSO, method C, gate on (team rule), at the post-processed output")
    print("  window/step in ms; ctrl delay = window/2 + step/2 + 1 ms + the decisions the post-processing waits for;")
    print("  corr.lat = movement start -> first correct group (median); switches = output changes per s while held")
    hdr = (f"{'window/step':>11s} {'post':>6s} {'win grp':>8s} {'held':>7s} {'false':>7s} {'dropout':>8s} {'switch/s':>9s} "
           f"{'latency':>8s} {'corr.lat':>9s} {'ctrl delay':>10s}")
    print(hdr)
    for wkey, d in res.items():
        cfg = d["_cfg"]
        for pk, z in d.items():
            if pk.startswith("_"):
                continue
            kd, k = ("M", int(pk[1:])) if pk.startswith("M") else ("vote", int(pk[4:]))
            print(f"{wkey:>11s} {pk:>6s} {z['win_grp'][0]:7.1f}% {z['held'][0]:6.1f}% {z['false'][0]:6.1f}% "
                  f"{z['dropout'][0]:7.1f}% {z['switches'][0]:9.2f} {z['latency'][0]:6.0f}ms {z['lat_ok'][0]:7.0f}ms "
                  f"{controller_delay(cfg['B'], cfg['N'], kd, k):8.0f}ms" + ("   <- today" if (wkey, pk) == REF else ""))
    if REF[0] in res:
        r = res[REF[0]][REF[1]]
        held0, false0, sw0 = r["held"][0], r["false"][0], r["switches"][0]
        ok = [(z["lat_ok"][0], w, pk) for w, d in res.items() for pk, z in d.items() if not pk.startswith("_")
              and z["held"][0] >= held0 - 1.0 and z["false"][0] <= false0 + 0.5 and z["switches"][0] <= sw0 + 0.05]
        print(f"\nRule (fixed in advance): held accuracy >= {held0 - 1:.1f} %, false activation <= {false0 + 0.5:.1f} %, "
              f"switches <= {sw0 + 0.05:.2f}/s; then the lowest latency to the correct group.")
        for lat, w, pk in sorted(ok)[:5]:
            print(f"  {w:>8s} {pk:>6s}: correct-group latency {lat:.0f} ms")


# ------------------------------------------------------------------ calibration budget + error map (18 Dec 2026)
# Two questions, both answered on the SAME test repetitions (every rotation), so the rows compare directly:
#  1. how much better is the user's model with K = 1, 2, 3 calibration repetitions (and none)?
#     rotation i: test reps[i], validation reps[i+1], calibration reps[i+2 .. i+1+K]; the share is chosen
#     on the validation repetitions for each K separately (more of the user's own data may want more weight).
#  2. WHERE in time are the remaining errors? Every read-out of the test repetition is placed by its
#     distance to the nearest label change (movement start or end, from the dataset's restimulus labels):
#     if most errors sit within ~0.5 s of a change, they are timing (onset / release) and not wrong
#     classification, and the fixes are different (latency and release rules instead of a better model).
# Chip settings: the team's T_REST rule and confirm-4 (D17); no chip change.
EDGE_BINS = (250, 500, 1000)                                       # ms: 0-250, 250-500, 500-1000, beyond
EDGE_ROWS = (["after start 0-250 ms", "after start 250-500 ms", "after start 500-1000 ms",
              "middle (> 1 s from both)", "before end 500-1000 ms", "before end 250-500 ms",
              "before end 0-250 ms"])
EDGE_KEYS = ("rest_n", "rest_false", "rest_false_raw", "gest_n", "gest_rest", "gest_wrong",
             "gest_rest_raw", "gest_wrong_raw")


def edge_rows(n):
    """Row of EDGE_ROWS for each read-out of a run of n read-outs with one label (read-out j is j*B ms after
    the label began and (n-j)*B ms before it ends)."""
    ds, de = np.arange(n) * B, (n - np.arange(n)) * B
    d = np.minimum(ds, de)
    k = np.searchsorted(EDGE_BINS, d, side="right")               # 0, 1, 2, 3 (3 = beyond the last bin)
    return np.where(k == 3, 3, np.where(ds <= de, k, 6 - k))


def edge_counts(c, grp_raw, segs, t, acc):
    """Add this test repetition's read-outs to the error map acc (EDGE_KEYS -> counts per row), at the
    confirmed output c and at the window decision grp_raw (before confirm-M)."""
    nr = len(EDGE_ROWS)
    for a, b, lb, rp in segs:
        if rp != t or lb < 0:
            continue
        rows, cs, gs = edge_rows(b - a), c[a:b], grp_raw[a:b]
        add = lambda key, mask: acc[key].__iadd__(np.bincount(rows[mask], minlength=nr))
        idle = (cs == GM.REST_GROUP) | (cs == GM.GROUP_NONE)
        if lb == GM.REST:
            add("rest_n", np.ones(b - a, bool))
            add("rest_false", ~idle)
            add("rest_false_raw", gs != GM.REST_GROUP)
        else:
            g = GM.GROUP_OF[lb]
            add("gest_n", np.ones(b - a, bool))
            add("gest_rest", idle)
            add("gest_wrong", ~idle & (cs != g))
            add("gest_rest_raw", gs == GM.REST_GROUP)
            add("gest_wrong_raw", (gs != GM.REST_GROUP) & (gs != g))


def episodes(c, segs, t):
    """Usability counts: false-activation episodes (a gesture group appears during rest, after the release
    time) per minute of rest, dropout episodes (the output falls to Rest during a held gesture, after it first
    showed a gesture) per minute of gestures, and per-movement success (the right group for at least half of
    the held part, from 0.5 s in)."""
    n_fa = n_do = 0
    t_rest = t_gest = 0.0
    ok = n_mov = 0
    for a, b, lb, rp in segs:
        if rp != t or lb < 0:
            continue
        cs = c[a:b]
        if lb == GM.REST:
            if b - a <= RELEASE:
                continue
            on = (cs[RELEASE:] != GM.REST_GROUP) & (cs[RELEASE:] != GM.GROUP_NONE)
            n_fa += int(on[0]) + int(np.sum(on[1:] & ~on[:-1]))
            t_rest += len(on) * B / 60000
        else:
            n_mov += 1
            ok += int(len(cs) > RELEASE and np.mean(cs[RELEASE:] == GM.GROUP_OF[lb]) >= 0.5)
            t_gest += len(cs) * B / 60000
            active = np.flatnonzero((cs != GM.REST_GROUP) & (cs != GM.GROUP_NONE))
            if len(active):
                r = cs[active[0]:] == GM.REST_GROUP
                n_do += int(np.sum(r[1:] & ~r[:-1]))
    return n_fa, t_rest, n_do, t_gest, ok, n_mov


def cal_study(D, Ks=(0, 1, 2, 3), out_json="cal_study_v3.json"):
    users = sorted(D.files)
    M = GM.CONFIRM_M
    std_keys = ("win_grp", "held", "latency", "lat_ok", "false", "dropout", "missed", "switches")
    win_keys = ("val", "acc", "grp", "bal")
    shares_of = {K: ((None,) if K == 0 else SHARES) for K in Ks}
    # per (K, share): per-user means of every metric; pooled error-map counts; pooled episode counts
    R_ = {(K, s): {k: [] for k in win_keys + std_keys} for K in Ks for s in shares_of[K]}
    EM = {(K, s): {k: np.zeros(len(EDGE_ROWS), np.int64) for k in EDGE_KEYS} for K in Ks for s in shares_of[K]}
    EP = {(K, s): np.zeros(6) for K in Ks for s in shares_of[K]}
    for u in users:
        f = Fold(D, u)
        reps, n = f.reps, len(f.reps)
        assert n - 2 >= max(Ks), f"subject {u}: {n} repetitions, at most {n - 2} can calibrate"
        F, R, wl, wr = f.W[u]
        nb = F.shape[0]
        ends = (np.arange(nb) + 1) * B - 1
        segs = segments(D.lab[u][ends], D.rep[u][ends])
        per = {key: {k: [] for k in win_keys + std_keys} for key in R_}
        for i in range(n):
            t, v = reps[i], reps[(i + 1) % n]
            mt, mv = (wl >= 0) & (wr == t), (wl >= 0) & (wr == v)
            for K in Ks:
                cal = [reps[(i + 2 + j) % n] for j in range(K)]
                for s in shares_of[K]:
                    m = f.general() if K == 0 else f.calibrated(cal, s, "team")
                    p0 = GM.processor_predict(m["mq"], GM.requant(F, m["mu"], m["k"]), None)
                    p = np.where(R < m["t_rest"], GM.REST, p0)
                    grp = GM.GROUP_OF[p]
                    c = confirm_hyst(grp, M, M)
                    pr = per[(K, s)]
                    pr["val"].append(100 * np.mean(p[mv] == wl[mv]))
                    pr["acc"].append(100 * np.mean(p[mt] == wl[mt]))
                    pr["grp"].append(100 * np.mean(grp[mt] == GM.GROUP_OF[wl[mt]]))
                    pr["bal"].append(balanced(p[mt], wl[mt]))
                    for k, x in held_metrics(c, segs, t, grp).items():
                        pr[k].append(x)
                    edge_counts(c, grp, segs, t, EM[(K, s)])
                    EP[(K, s)] += episodes(c, segs, t)
        for key in R_:
            for k in R_[key]:
                R_[key][k].append(float(np.nanmean(per[key][k])))
        best_now = {K: max(shares_of[K], key=lambda s: (np.mean(R_[(K, s)]["val"]) if s is not None else 0))
                    for K in Ks}
        print(f"user {u:2d}: held accuracy (groups, confirmed) " +
              "  ".join(f"K={K} {R_[(K, best_now[K])]['held'][-1]:5.1f} %" for K in Ks), flush=True)

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    best = {K: max(shares_of[K], key=lambda s: (np.mean(R_[(K, s)]["val"]) if s is not None else 0)) for K in Ks}
    print(f"\nCALIBRATION BUDGET, NinaPro DB2, {len(users)} subjects, LOSO, method C, team T_REST rule, confirm-{M}.")
    print("Same test repetitions for every K (all rotations); share chosen on the validation repetitions per K.")
    print("  K = 0 is the general model without calibration. One repetition is about 80 s of the user's time")
    print("  (10 movements x 5 s + 3 s rest each).")
    print(f"{'K':>2s} {'share':>5s} {'win 11-class':>13s} {'win groups':>13s} {'balanced':>13s} {'held':>13s} "
          f"{'false act.':>13s} {'dropout':>13s} {'missed':>7s} {'corr.lat':>9s} {'sw/s':>5s}")
    for K in Ks:
        z = R_[(K, best[K])]
        f2 = lambda k: f"{np.nanmean(z[k]):6.2f}+/-{ci(z[k]):4.2f}"
        print(f"{K:2d} {('-' if best[K] is None else f'{best[K]:.1f}'):>5s} {f2('acc'):>13s} {f2('grp'):>13s} "
              f"{f2('bal'):>13s} {f2('held'):>13s} {f2('false'):>13s} {f2('dropout'):>13s} "
              f"{np.nanmean(z['missed']):6.2f}% {np.nanmean(z['lat_ok']):6.0f} ms {np.nanmean(z['switches']):5.2f}")
    print("\nUSE COUNTS (pooled over subjects and rotations, confirmed output):")
    print(f"{'K':>2s} {'false activations / min of rest':>32s} {'dropouts / min of gesture':>26s} {'movements right':>16s}")
    for K in Ks:
        n_fa, tr, n_do, tg, ok, nm = EP[(K, best[K])]
        print(f"{K:2d} {n_fa / tr:32.2f} {n_do / tg:26.2f} {100 * ok / nm:15.1f}%")

    out = dict(subjects=len(users), confirm_M=M, gate="team", Ks=list(Ks),
               share={str(K): best[K] for K in Ks},
               results={str(K): {k: [float(np.nanmean(v)), ci(v)] for k, v in R_[(K, best[K])].items()} for K in Ks},
               per_share_validation={str(K): {str(s): float(np.mean(R_[(K, s)]["val"])) for s in shares_of[K]}
                                     for K in Ks},
               use_counts={str(K): dict(zip(("false_episodes", "rest_min", "dropout_episodes", "gesture_min",
                                             "movements_right", "movements"), map(float, EP[(K, best[K])])))
                           for K in Ks},
               error_map={str(K): {k: v.tolist() for k, v in EM[(K, best[K])].items()} for K in Ks},
               error_map_rows=EDGE_ROWS)
    for K in Ks:
        e = EM[(K, best[K])]
        print(f"\nERROR MAP, K = {K}: every read-out of the test repetitions, by its distance to the nearest label "
              f"change (pooled); 'raw' = the window decision before confirm-{M}.")
        print(f"  rest rows: false = a gesture group shown during rest (the first {RELEASE * B} ms after a movement "
              f"ends are the 'after start 0-500' rest rows; the false-activation number above leaves them out)")
        print(f"  gesture rows: shows Rest / wrong group = the output is not the movement's group")
        print(f"{'':26s} {'REST: n':>8s} {'false':>7s} {'raw':>6s} {'| GESTURE: n':>13s} {'shows Rest':>11s} "
              f"{'wrong grp':>10s} {'raw Rest':>9s} {'raw wrong':>10s}")
        pc = lambda a, b: 100 * a / b if b else float("nan")
        for r, name in enumerate(EDGE_ROWS):
            print(f"{name:26s} {e['rest_n'][r]:8d} {pc(e['rest_false'][r], e['rest_n'][r]):6.1f}% "
                  f"{pc(e['rest_false_raw'][r], e['rest_n'][r]):5.1f}% {e['gest_n'][r]:12d} "
                  f"{pc(e['gest_rest'][r], e['gest_n'][r]):10.1f}% {pc(e['gest_wrong'][r], e['gest_n'][r]):9.1f}% "
                  f"{pc(e['gest_rest_raw'][r], e['gest_n'][r]):8.1f}% {pc(e['gest_wrong_raw'][r], e['gest_n'][r]):9.1f}%")
        err = e["rest_false"] + e["gest_rest"] + e["gest_wrong"]
        tot = e["rest_n"] + e["gest_n"]
        near = np.array([r not in (2, 3, 4) for r in range(len(EDGE_ROWS))])    # within 500 ms of a change
        print(f"  within 0.5 s of a label change: {100 * tot[near].sum() / tot.sum():.1f} % of the time, "
              f"{100 * err[near].sum() / max(err.sum(), 1):.1f} % of all errors")
        print(f"  steady state (>= 0.5 s from both changes): output right {100 - pc(err[~near].sum(), tot[~near].sum()):.1f} %"
              f"   |   near a change: right {100 - pc(err[near].sum(), tot[near].sum()):.1f} %"
              f"   |   everything: right {100 - pc(err.sum(), tot.sum()):.1f} %")
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {out_json}")


# ------------------------------------------------------------------ Rest/gesture decision study (19 Dec 2026)
# The error map (--cal-study) showed that most errors are in the Rest-or-gesture decision, not in the choice of
# gesture group: Rest shown while a gesture is held, a gesture shown during steady rest, and a slow release
# (> 1 s) and onset. This study, 1 calibration repetition, method C, the same rotations as --cal-study:
#  1. WHO SAYS REST: on the test repetitions, how often the strength gate (R < T_REST) and how often the LDA's
#     Rest row make the decision, by distance to the nearest label change.
#  2. TWO-LEVEL STRENGTH GATE (idea 3): the gate turns on when R >= T_on and off when R < T_off (T_off <= T_on),
#     and optionally also off when R falls below 'drop' x the highest R of the last 1 s (a release detector).
#     'no Rest row' variant: while the gate is on the LDA chooses among the gestures only (the gate alone decides
#     Rest); the MCU can do this without a chip change by writing a very low bias into the Rest row.
#     T_on = on x the team's T_REST, T_off = off x T_on. on = 1, off = 1, drop = 0, Rest row kept = today's chip.
#  3. LOW-CONFIDENCE REJECTION (idea 4, after Scheme, Hudgins and Englehart, IEEE TBME 2013, who reject LDA
#     decisions with a low confidence): here the confidence is the gap between the two best LDA scores (integer,
#     what the chip can compute); a window whose gap is below the q-th percentile of the gaps of the user's own
#     calibration gesture windows is rejected. 'rest': a rejected window becomes Rest (as Scheme et al.);
#     'hold': a rejected window is skipped by confirm-M, so the output keeps what it shows.
# Choice rule, fixed in advance: on the VALIDATION repetitions, the highest balanced held accuracy = the mean of
# (right group while a gesture is held) and (Rest shown while resting), both from 0.5 s in. Reported on the test
# repetitions. The gate variants are chosen first; the rejection is then tried on today's gate and the chosen one.
GATE_ON = (0.75, 1.0, 1.5, 2.0, 3.0)
GATE_OFF = (1.0, 0.7, 0.5)
GATE_DROP = (0.0, 0.25, 0.4)
PEAK_WIN = 20                                                      # read-outs (1 s) for the release detector
REJ_Q = (10, 20, 30)
GATE_TODAY = (1.0, 1.0, 0.0, False)


def gate_name(g):
    on, off, drop, norest = g
    return f"on{on:g}/off{off:g}/drop{drop:g}/{'noRest' if norest else 'Rest'}"


def lda_scores(mq, q):
    """The chip's class-row scores (golden_model.processor_predict, before the argmax)."""
    Wq, bq, e, cls = mq
    return (np.asarray(q, np.int64) @ Wq.T + bq[None, :]) * (2 ** (e - e.min()))[None, :]


def top2(S, cls, norest):
    """Decision and gap between the two best scores; norest: the Rest row is left out."""
    if norest:
        S = np.where((cls == GM.REST)[None, :], np.iinfo(np.int64).min // 4, S)
    r = np.arange(len(S))
    best = np.argmax(S, 1)                                         # ties: the first row, as the chip's argmax
    S2 = S.copy()
    S2[r, best] = np.iinfo(np.int64).min // 4
    return cls[best], S[r, best] - S2.max(1)


def gate_active(R, T_on, T_off, drop):
    """Two-level gate with an optional release detector, vectorised (identical to a step-by-step state machine:
    on-event R >= T_on (and not releasing), off-event R < T_off or releasing; the state is the last event)."""
    R = np.asarray(R, np.int64)
    off = R < T_off
    if drop > 0:
        from scipy.ndimage import maximum_filter1d
        peak = maximum_filter1d(R, PEAK_WIN, origin=(PEAK_WIN - 1) // 2, mode="constant", cval=0)  # last 1 s
        off |= R < drop * peak
    on = (R >= T_on) & ~off
    ev = np.where(on, 1, np.where(off, 0, -1))
    idx = np.maximum.accumulate(np.where(ev >= 0, np.arange(len(R)), 0))
    st = ev[idx]
    return st == 1


def confirm_fast(groups, M, skip=None):
    """confirm-M exactly as confirm_hyst(groups, M, M), vectorised: the output is the group of the last read-out
    whose run of equal decisions is >= M (GROUP_NONE before). skip: read-outs left out (the output holds)."""
    g = np.asarray(groups)
    n = len(g)
    keep = np.arange(n) if skip is None else np.flatnonzero(~skip)
    out = np.full(n, GM.GROUP_NONE)
    if len(keep) == 0:
        return out
    h = g[keep]
    start = np.r_[True, h[1:] != h[:-1]]
    run = np.arange(len(h)) - np.maximum.accumulate(np.where(start, np.arange(len(h)), 0)) + 1
    ok = run >= M
    last = np.maximum.accumulate(np.where(ok, np.arange(len(h)), -1))
    st = np.where(last >= 0, h[np.maximum(last, 0)], GM.GROUP_NONE)
    pos = np.full(n, -1)
    pos[keep] = np.arange(len(h))
    pos = np.maximum.accumulate(pos)
    return np.where(pos >= 0, st[np.maximum(pos, 0)], GM.GROUP_NONE)


def held_split(c, segs, t):
    """Right group while a gesture is held, Rest while resting (both from RELEASE read-outs in), in %."""
    go = gn = ro = rn = 0
    for a, b, lb, rp in segs:
        if rp != t or lb < 0 or b - a <= RELEASE:
            continue
        cs = c[a + RELEASE:b]
        if lb == GM.REST:
            ro += int(np.sum(cs == GM.REST_GROUP)); rn += len(cs)
        else:
            go += int(np.sum(cs == GM.GROUP_OF[lb])); gn += len(cs)
    g = 100 * go / gn if gn else np.nan
    r = 100 * ro / rn if rn else np.nan
    return g, r


def stream_eval(c, grp, segs, t):
    r = held_metrics(c, segs, t, grp)
    n_fa, t_r, n_do, t_g, ok, nm = episodes(c, segs, t)
    g, rr = held_split(c, segs, t)
    r.update(fa_min=n_fa / t_r if t_r else 0.0, do_min=n_do / t_g if t_g else 0.0,
             moves=100 * ok / nm if nm else np.nan, gest_held=g, rest_held=rr, bal_held=(g + rr) / 2)
    return r


REST_KEYS = ("bal_held", "gest_held", "rest_held", "held", "false", "dropout", "lat_ok", "switches",
             "fa_min", "do_min", "moves")
WHO_KEYS = ("g_n", "g_gate", "g_lda", "r_n", "r_pass", "r_lda_gest")


def rest_fix(D, share, out_json="rest_fix_v3.json"):
    users = sorted(D.files)
    M = GM.CONFIRM_M
    gates_ = [(on, off, drop, nr) for on in GATE_ON for off in GATE_OFF for drop in GATE_DROP for nr in (False, True)]
    assert GATE_TODAY in gates_
    nr_ = len(EDGE_ROWS)
    WHO = {k: np.zeros(nr_, np.int64) for k in WHO_KEYS}

    def prepare(f, u, i):
        """Model (1 calibration repetition) and everything per read-out for rotation i."""
        reps, n = f.reps, len(f.reps)
        t, v, cal = reps[i], reps[(i + 1) % n], [reps[(i + 2) % n]]
        m = f.calibrated(cal, share, "team")
        F, R, wl, wr = f.W[u]
        S = lda_scores(m["mq"], GM.requant(F, m["mu"], m["k"]))
        Fc, Rc, yc = labelled(F, R, wl, wr, cal)
        Sc = lda_scores(m["mq"], GM.requant(Fc, m["mu"], m["k"]))
        out = dict(t=t, v=v, T=m["t_rest"], R=R, cls=m["mq"][3])
        for nr in (False, True):
            p, gap = top2(S, out["cls"], nr)
            _, gapc = top2(Sc, out["cls"], nr)
            out[nr] = (p, gap, gapc[yc != GM.REST])
        return out

    def run(P, g, q=0, mode="rest"):
        on, off, drop, nr = g
        T_on = int(np.ceil(on * P["T"]))
        T_off = int(np.ceil(off * T_on))
        act = gate_active(P["R"], T_on, T_off, drop)
        p, gap, gapc = P[nr]
        dec = np.where(act, p, GM.REST)
        skip = None
        if q > 0 and len(gapc):
            rej = act & (gap < np.percentile(gapc, q))
            if mode == "rest":
                dec = np.where(rej, GM.REST, dec)
            else:
                skip = rej
        grp = GM.GROUP_OF[dec]
        return confirm_fast(grp, M, skip), grp

    def collect(configs, runner, edge_for=()):
        res = {c: {"val": [], **{k: [] for k in REST_KEYS}} for c in configs}
        EM_ = {c: {k: np.zeros(nr_, np.int64) for k in EDGE_KEYS} for c in edge_for}
        for u in users:
            f = Fold(D, u)
            F = f.W[u][0]
            ends = (np.arange(F.shape[0]) + 1) * B - 1
            segs = segments(D.lab[u][ends], D.rep[u][ends])
            per = {c: {"val": [], **{k: [] for k in REST_KEYS}} for c in configs}
            for i in range(len(f.reps)):
                P = prepare(f, u, i)
                runner(P, segs, u, i)
                for cfg in configs:
                    c, grp = run(P, *cfg) if isinstance(cfg[0], tuple) else run(P, cfg)
                    per[cfg]["val"].append(stream_eval(c, grp, segs, P["v"])["bal_held"])
                    r = stream_eval(c, grp, segs, P["t"])
                    for k in REST_KEYS:
                        per[cfg][k].append(r[k])
                    if cfg in EM_:
                        edge_counts(c, grp, segs, P["t"], EM_[cfg])
            for cfg in configs:
                for k in per[cfg]:
                    res[cfg][k].append(float(np.nanmean(per[cfg][k])))
            yield u, res, EM_

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    mean = lambda x: float(np.nanmean(x))

    def who(P, segs, u, i):
        """Pass 1 extra: who makes the Rest decision with today's gate (test repetition)."""
        p, _, _ = P[False]
        gate = P["R"] < P["T"]
        for a, b, lb, rp in segs:
            if rp != P["t"] or lb < 0:
                continue
            rows = edge_rows(b - a)
            cnt = lambda m_: np.bincount(rows[m_], minlength=nr_)
            gs, ls = gate[a:b], p[a:b] == GM.REST
            if lb == GM.REST:
                WHO["r_n"] += cnt(np.ones(b - a, bool)); WHO["r_pass"] += cnt(~gs); WHO["r_lda_gest"] += cnt(~gs & ~ls)
            else:
                WHO["g_n"] += cnt(np.ones(b - a, bool)); WHO["g_gate"] += cnt(gs); WHO["g_lda"] += cnt(~gs & ls)

    # ---------------- pass 1: who says Rest + every gate variant
    for u, res1, EM1 in collect(gates_, who, edge_for=(GATE_TODAY,)):
        best_u = max(gates_, key=lambda g: mean(res1[g]["val"]))
        print(f"pass 1/2 user {u:2d}: balanced held  today {res1[GATE_TODAY]['bal_held'][-1]:5.1f} %   "
              f"best so far ({gate_name(best_u)}) {res1[best_u]['bal_held'][-1]:5.1f} %", flush=True)
    g_best = max(gates_, key=lambda g: mean(res1[g]["val"]))

    pc = lambda a, b: 100 * a / b if b else float("nan")
    print(f"\nREST/GESTURE DECISION STUDY, NinaPro DB2, {len(users)} subjects, LOSO, method C, 1 calibration repetition "
          f"(share {share}), confirm-{M}, test repetitions (all rotations).")
    print(f"\n1. WHO SAYS REST (today's gate: Rest when R < T_REST; window decisions, pooled)")
    print(f"{'':26s} {'GESTURE: n':>11s} {'gate->Rest':>11s} {'LDA->Rest':>10s} | {'REST: n':>8s} {'gate open':>10s} "
          f"{'LDA->gesture':>13s}")
    for r, name in enumerate(EDGE_ROWS):
        print(f"{name:26s} {WHO['g_n'][r]:11d} {pc(WHO['g_gate'][r], WHO['g_n'][r]):10.1f}% "
              f"{pc(WHO['g_lda'][r], WHO['g_n'][r]):9.1f}% | {WHO['r_n'][r]:8d} {pc(WHO['r_pass'][r], WHO['r_n'][r]):9.1f}% "
              f"{pc(WHO['r_lda_gest'][r], WHO['r_n'][r]):12.1f}%")
    print("  gesture rows: gate->Rest = the strength was below T_REST; LDA->Rest = the gate was open but the LDA chose Rest")
    print("  rest rows: gate open = the strength was above T_REST; LDA->gesture = and the LDA chose a gesture (a raw false)")

    def table(title, configs, res, mark):
        print(f"\n{title}")
        print(f"{'':34s} {'valid.':>6s} {'bal.held':>13s} {'gest.held':>9s} {'rest.held':>9s} {'held':>6s} "
              f"{'false':>6s} {'dropout':>7s} {'corr.lat':>8s} {'sw/s':>5s} {'FA/min':>6s} {'DO/min':>6s} {'moves':>6s}")
        for cfg in configs:
            z = res[cfg]
            name = gate_name(cfg) if not isinstance(cfg[0], tuple) else \
                f"{gate_name(cfg[0])[:22]} q{cfg[1]}{('/' + cfg[2]) if cfg[1] else ''}"
            print(f"{name:34s} {mean(z['val']):6.1f} {mean(z['bal_held']):6.2f}+/-{ci(z['bal_held']):4.2f} "
                  f"{mean(z['gest_held']):8.1f}% {mean(z['rest_held']):8.1f}% {mean(z['held']):5.1f}% "
                  f"{mean(z['false']):5.1f}% {mean(z['dropout']):6.1f}% {mean(z['lat_ok']):6.0f}ms {mean(z['switches']):5.2f} "
                  f"{mean(z['fa_min']):6.2f} {mean(z['do_min']):6.2f} {mean(z['moves']):5.1f}%" + mark.get(cfg, ""))

    order = sorted(gates_, key=lambda g: -mean(res1[g]["val"]))
    show = order[:15] + [g for g in (GATE_TODAY,) if g not in order[:15]]
    table("2. TWO-LEVEL STRENGTH GATE (idea 3): the 15 best on validation + today, reported on the test repetitions",
          show, res1, {GATE_TODAY: "   <- today (chip as built)", g_best: "   <- chosen on validation"})
    print("  on/off = T_on and T_off as multiples (T_on = on x T_REST, T_off = off x T_on); drop = release detector")
    print("  (off when R < drop x the highest R of the last 1 s); noRest = the gate alone decides Rest.")
    print("  bal.held = mean of gest.held (right group while holding) and rest.held (Rest while resting), from 0.5 s in")
    print("  FA/min = false activations per minute of rest, DO/min = dropouts per minute of gesture, moves = movements right")

    # ---------------- pass 2: low-confidence rejection on today's gate and on the chosen gate
    base = list(dict.fromkeys([GATE_TODAY, g_best]))
    rej_cfgs = [(g, 0, "rest") for g in base] + [(g, q, md) for g in base for q in REJ_Q for md in ("rest", "hold")]
    for u, res2, EM2 in collect(rej_cfgs, lambda *a: None, edge_for=rej_cfgs):
        print(f"pass 2/2 user {u:2d}", flush=True)
    r_best = max(rej_cfgs, key=lambda c: mean(res2[c]["val"]))
    table("3. LOW-CONFIDENCE REJECTION (idea 4) on today's gate and on the chosen gate, test repetitions",
          rej_cfgs, res2, {(GATE_TODAY, 0, "rest"): "   <- today", r_best: "   <- chosen on validation"})
    print("  q = reject a window when the gap between its two best LDA scores is below the q-th percentile of the gaps")
    print("  of the user's calibration gesture windows; rest = rejected -> Rest, hold = rejected -> output unchanged")

    # ---------------- where the errors are now
    def pieces(e):
        st = np.array([r in (2, 3, 4) for r in range(nr_)])
        err = e["rest_false"] + e["gest_rest"] + e["gest_wrong"]
        return dict(wrong=pc(e["gest_wrong"][st].sum(), e["gest_n"][st].sum()),
                    shows_rest=pc(e["gest_rest"][st].sum(), e["gest_n"][st].sum()),
                    false=pc(e["rest_false"][st].sum(), e["rest_n"][st].sum()),
                    near_right=100 - pc(err[~st].sum(), (e["rest_n"] + e["gest_n"])[~st].sum()),
                    errors=int(err.sum()))
    finals = list(dict.fromkeys([(GATE_TODAY, 0, "rest"), (g_best, 0, "rest"), r_best]))
    e0 = pieces(EM2[(GATE_TODAY, 0, "rest")])["errors"]
    print("\n4. WHERE THE ERRORS ARE (pooled test read-outs; steady = >= 0.5 s from both label changes)")
    print(f"{'':44s} {'steady: wrong grp':>17s} {'shows Rest':>11s} {'false (rest)':>13s} {'near a change: right':>21s} "
          f"{'all errors vs today':>20s}")
    summary_out = {}
    for c in finals:
        p_ = pieces(EM2[c])
        name = gate_name(c[0]) + (f" q{c[1]}/{c[2]}" if c[1] else "")
        print(f"{name:44s} {p_['wrong']:16.1f}% {p_['shows_rest']:10.1f}% {p_['false']:12.1f}% {p_['near_right']:20.1f}% "
              f"{100 * (p_['errors'] / e0 - 1):+19.1f}%")
        summary_out[name] = p_

    out = dict(subjects=len(users), share=share, confirm_M=M, chosen_gate=gate_name(g_best),
               chosen_rejection=[gate_name(r_best[0]), r_best[1], r_best[2]],
               who_says_rest={k: v.tolist() for k, v in WHO.items()}, rows=EDGE_ROWS,
               gates={gate_name(g): {k: [mean(v), ci(v)] for k, v in res1[g].items()} for g in gates_},
               rejection={f"{gate_name(c[0])} q{c[1]} {c[2]}": {k: [mean(v), ci(v)] for k, v in res2[c].items()}
                          for c in rej_cfgs},
               error_pieces=summary_out)
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {out_json}")


# ------------------------------------------------------------------ what limits the classifier (19 Dec 2026)
# --rest-fix showed that rules after the classifier only move errors between false activation and dropout. This
# study asks where the window decisions themselves can improve. Same features (the chip's 60 window sums), same
# 1 calibration repetition, same rotations, same team T_REST gate and confirm-4; only the classifier changes:
#   A  chip LDA (today): method C, INT8 weights, integer scores
#   B1 the same LDA with float weights on the chip's INT8 features    -> what the INT8 weights cost
#   B2 the same LDA in float on float features (no INT8 rounding/clip) -> what the INT8 features cost
#   C  two stages: a binary 'rest or moving' LDA row first (moving when its score > theta), then the best of the
#      10 gesture rows; theta in steps of the calibration windows' spread, chosen on validation
#   D  stronger adaptation (MCU only, the chip unchanged): class means = (1 - tau) general + tau user, covariance =
#      (1 - lam) general + lam user, each set separately (after Vidovic et al., IEEE TNSRE 2016, who adapt the
#      LDA's means and covariance towards a short calibration set); tau, lam chosen on validation
#   E  small neural network that the MCU could run on the chip's raw-frame features: 60 -> H (ReLU) -> 11, trained
#      on the other 39 subjects (re-centred INT8 features, every 3rd window, classes weighted equally), then
#      fine-tuned on the user's calibration repetition (with replay of general windows); H and the fine-tuning
#      length chosen on validation
# Choice rule (fixed in advance, as --rest-fix): balanced held accuracy on the VALIDATION repetitions; reported on
# the test repetitions.
CLF_TAU = (0.6, 0.8, 0.9, 1.0)
CLF_LAM = (0.0, 0.2, 0.5, 0.8)
CLF_THETA = (-1.0, -0.5, 0.0, 0.5, 1.0)
MLP_H = (32, 64)
MLP_FT = (0, 10, 30, 60)                  # fine-tuning epochs on the user's calibration repetition
MLP_PRE_EPOCHS = 6


def stats_ms(st):
    """Class means (classes present) and pooled within-class covariance from class summaries (n, s, q)."""
    n, s, q = st
    cls = np.flatnonzero(n > 0)
    mu = s[cls] / n[cls, None]
    sig = sum(q[c] - np.outer(s[c], s[c]) / n[c] for c in cls) / n[cls].sum()
    return cls, mu, sig


def lda_ms(cls, mu, sig):
    """LDA from means and covariance (as golden_model.lda: equal priors, tiny ridge)."""
    D = sig.shape[0]
    sig = sig + np.eye(D) * 1e-6 * np.trace(sig) / D
    W = np.linalg.solve(sig, mu.T).T
    return W, -0.5 * np.einsum("kd,kd->k", mu, W), cls


class TinyMLP:
    """60 -> H (ReLU) -> K, softmax cross-entropy with class weights, Adam. numpy only."""

    def __init__(self, D, H, K, seed):
        r = np.random.default_rng(seed)
        self.P = [r.normal(0, np.sqrt(2 / D), (D, H)), np.zeros(H), r.normal(0, np.sqrt(1 / H), (H, K)), np.zeros(K)]
        self.m = [np.zeros_like(p) for p in self.P]
        self.v = [np.zeros_like(p) for p in self.P]
        self.t = 0
        self.rng = r

    def copy(self):
        c = TinyMLP.__new__(TinyMLP)
        c.P = [p.copy() for p in self.P]
        c.m = [np.zeros_like(p) for p in self.P]
        c.v = [np.zeros_like(p) for p in self.P]
        c.t, c.rng = 0, np.random.default_rng(1)
        return c

    def logits(self, X):
        h = np.maximum(X @ self.P[0] + self.P[1], 0)
        return h @ self.P[2] + self.P[3]

    def epoch(self, X, y, w, lr=1e-3, batch=512):
        idx = self.rng.permutation(len(X))
        for a in range(0, len(X), batch):
            j = idx[a:a + batch]
            x, t = X[j], y[j]
            z1 = x @ self.P[0] + self.P[1]
            h = np.maximum(z1, 0)
            z = h @ self.P[2] + self.P[3]
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            ww = w[t] / w[t].sum()
            g = p.copy()
            g[np.arange(len(t)), t] -= 1
            g *= ww[:, None]
            gW2, gb2 = h.T @ g, g.sum(0)
            gh = (g @ self.P[2].T) * (z1 > 0)
            gW1, gb1 = x.T @ gh, gh.sum(0)
            self.t += 1
            for i, gr in enumerate((gW1, gb1, gW2, gb2)):
                self.m[i] = 0.9 * self.m[i] + 0.1 * gr
                self.v[i] = 0.999 * self.v[i] + 0.001 * gr * gr
                mh = self.m[i] / (1 - 0.9 ** self.t)
                vh = self.v[i] / (1 - 0.999 ** self.t)
                self.P[i] -= lr * mh / (np.sqrt(vh) + 1e-8)


def class_weights(y, K):
    c = np.bincount(y, minlength=K).astype(float)
    return np.where(c > 0, c.sum() / np.maximum(c, 1) / K, 0.0)


def clf_study(D, share, out_json="clf_study_v3.json"):
    users = sorted(D.files)
    M = GM.CONFIRM_M
    K = len(USED)
    lab2i = np.full(GM.K_ALL, -1)
    lab2i[USED] = np.arange(K)
    USED_A = np.array(USED)
    configs = (["A chip LDA (today)", "B1 float LDA, INT8 features", "B2 float LDA, float features"]
               + [f"C two-stage theta {th:+g}" for th in CLF_THETA]
               + [f"D adapt tau {t:g} lam {l:g}" for t in CLF_TAU for l in CLF_LAM]
               + [f"E MLP H{h} fine-tune {e}" for h in MLP_H for e in MLP_FT])
    fam = lambda c: c.split()[0]
    res = {c: {"val": [], **{k: [] for k in REST_KEYS + ("win11", "wingrp", "winbal")}} for c in configs}
    EMc = {c: {k: np.zeros(len(EDGE_ROWS), np.int64) for k in EDGE_KEYS} for c in configs}

    for u in users:
        f = Fold(D, u)
        F, R, wl, wr = f.W[u]
        ends = (np.arange(F.shape[0]) + 1) * B - 1
        segs = segments(D.lab[u][ends], D.rep[u][ends])
        sc = 2.0 ** f.k                                            # float features: (F - mu') / 2^k
        # training subjects: re-centred INT8 features (MLP) and float general summaries (B2)
        Xg, yg, gen_f = [], [], None
        for s in f.tr:
            Fs, _, ys = labelled(*f.W[s])
            cs = centre(Fs, ys)
            Xg.append(GM.requant(Fs, cs, f.k)[::3] / 64.0)
            yg.append(lab2i[ys[::3]])
            st = GM.class_stats((Fs - cs) / sc, ys)
            gen_f = st if gen_f is None else tuple(a + b for a, b in zip(gen_f, st))
        Xg, yg = np.vstack(Xg), np.concatenate(yg)
        wg = class_weights(yg, K)
        pre = {}
        for h in MLP_H:
            net = TinyMLP(F.shape[1], h, K, seed=u * 100 + h)
            for _ in range(MLP_PRE_EPOCHS):
                net.epoch(Xg, yg, wg)
            pre[h] = net
        g_cls, g_mu, g_sig = stats_ms(f.gen)
        per = {c: {k: [] for k in res[c]} for c in configs}
        n = len(f.reps)
        for i in range(n):
            t, v, cal = f.reps[i], f.reps[(i + 1) % n], [f.reps[(i + 2) % n]]
            m = f.calibrated(cal, share, "team")
            T = m["t_rest"]
            Fc, Rc, yc = labelled(F, R, wl, wr, cal)
            q = GM.requant(F, m["mu"], m["k"])
            qc = GM.requant(Fc, m["mu"], m["k"])
            z = (F - m["mu"]) / sc
            ust = GM.class_stats(qc, yc)
            stats = GM.blend(f.gen, ust, share)
            model = GM.lda(*stats)
            P = {}
            P["A chip LDA (today)"] = GM.processor_predict(m["mq"], q, None)
            P["B1 float LDA, INT8 features"] = GM.predict_float(model, q.astype(float))
            P["B2 float LDA, float features"] = GM.predict_float(
                GM.lda(*GM.blend(gen_f, GM.class_stats((Fc - m["mu"]) / sc, yc), share)), z)
            # C: binary rest / moving row, then the best gesture row of the chip's model
            nb_, sb_, qb_ = stats
            mv = np.array([c for c in np.flatnonzero(nb_ > 0) if c != GM.REST])
            st2 = (np.array([nb_[GM.REST], nb_[mv].sum()]), np.vstack([sb_[GM.REST], sb_[mv].sum(0)]),
                   np.stack([qb_[GM.REST], qb_[mv].sum(0)]))
            mq2 = GM.quantize_rows(GM.lda(*st2), 1.0)
            S2 = lda_scores(mq2, q)
            dmv = S2[:, 1] - S2[:, 0]
            S2c = lda_scores(mq2, qc)
            spread = float(np.std(S2c[:, 1] - S2c[:, 0])) or 1.0
            pg, _ = top2(lda_scores(m["mq"], q), m["mq"][3], True)
            for th in CLF_THETA:
                P[f"C two-stage theta {th:+g}"] = np.where(dmv > th * spread, pg, GM.REST)
            # D: means and covariance adapted separately (integer chip path)
            u_cls, u_mu, u_sig = stats_ms(ust)
            assert np.array_equal(u_cls, g_cls)
            for tau in CLF_TAU:
                for lam in CLF_LAM:
                    mdl = lda_ms(g_cls, (1 - tau) * g_mu + tau * u_mu, (1 - lam) * g_sig + lam * u_sig)
                    P[f"D adapt tau {tau:g} lam {lam:g}"] = GM.processor_predict(GM.quantize_rows(mdl, 1.0), q, None)
            # E: small network, fine-tuned on the calibration repetition with replay of general windows
            Xc, ycc = qc / 64.0, lab2i[yc]
            Xf = q / 64.0
            for h in MLP_H:
                net = pre[h].copy()
                done = 0
                for ep in MLP_FT:
                    while done < ep:
                        j = net.rng.choice(len(Xg), len(Xc), replace=False)
                        Xm, ym = np.vstack([Xc, Xg[j]]), np.concatenate([ycc, yg[j]])
                        net.epoch(Xm, ym, class_weights(ym, K), lr=5e-4, batch=128)
                        done += 1
                    P[f"E MLP H{h} fine-tune {ep}"] = USED_A[np.argmax(net.logits(Xf), 1)]
            mt = (wl >= 0) & (wr == t)
            for c in configs:
                p = P[c]
                dec = np.where(R < T, GM.REST, p)
                grp = GM.GROUP_OF[dec]
                cs = confirm_fast(grp, M)
                pr = per[c]
                pr["val"].append(stream_eval(cs, grp, segs, v)["bal_held"])
                r = stream_eval(cs, grp, segs, t)
                for k in REST_KEYS:
                    pr[k].append(r[k])
                pr["win11"].append(100 * np.mean(dec[mt] == wl[mt]))
                pr["wingrp"].append(100 * np.mean(grp[mt] == GM.GROUP_OF[wl[mt]]))
                pr["winbal"].append(balanced(dec[mt], wl[mt]))
                edge_counts(cs, grp, segs, t, EMc[c])
        for c in configs:
            for k in per[c]:
                res[c][k].append(float(np.nanmean(per[c][k])))
        z_ = res
        print(f"user {u:2d}: balanced held  A {z_['A chip LDA (today)']['bal_held'][-1]:5.1f}  "
              f"B2 {z_['B2 float LDA, float features']['bal_held'][-1]:5.1f}  "
              f"D(0.8/0.2) {z_['D adapt tau 0.8 lam 0.2']['bal_held'][-1]:5.1f}  "
              f"E(H32 ft10) {z_['E MLP H32 fine-tune 10']['bal_held'][-1]:5.1f}", flush=True)

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    mean = lambda x: float(np.nanmean(x))
    chosen = {}
    for c in configs:
        fm = fam(c)
        if fm not in chosen or mean(res[c]["val"]) > mean(res[chosen[fm]]["val"]):
            chosen[fm] = c
    base = res["A chip LDA (today)"]
    print(f"\nCLASSIFIER STUDY, NinaPro DB2, {len(users)} subjects, LOSO, 1 calibration repetition (share {share}), "
          f"team T_REST gate, confirm-{M}, test repetitions (all rotations). Chosen per family on validation.")
    print(f"{'':30s} {'valid.':>6s} {'win 11-cl':>9s} {'win grp':>8s} {'win bal':>8s} {'bal.held':>13s} {'gest.held':>9s} "
          f"{'rest.held':>9s} {'false':>6s} {'dropout':>7s} {'corr.lat':>8s} {'FA/min':>6s} {'DO/min':>6s} {'moves':>6s} "
          f"{'better users':>12s}")
    for c in configs:
        zz = res[c]
        better = int(np.sum(np.array(zz["bal_held"]) > np.array(base["bal_held"])))
        print(f"{c:30s} {mean(zz['val']):6.1f} {mean(zz['win11']):8.1f}% {mean(zz['wingrp']):7.1f}% "
              f"{mean(zz['winbal']):7.1f}% {mean(zz['bal_held']):6.2f}+/-{ci(zz['bal_held']):4.2f} "
              f"{mean(zz['gest_held']):8.1f}% {mean(zz['rest_held']):8.1f}% {mean(zz['false']):5.1f}% "
              f"{mean(zz['dropout']):6.1f}% {mean(zz['lat_ok']):6.0f}ms {mean(zz['fa_min']):6.2f} {mean(zz['do_min']):6.2f} "
              f"{mean(zz['moves']):5.1f}% {better:7d}/{len(users)}" + ("   <- chosen" if c in chosen.values() else ""))
    print("  win = window decisions with the gate (before confirm-4); bal.held = mean of gest.held and rest.held from")
    print("  0.5 s in; better users = users whose balanced held accuracy is higher than with A")
    pc = lambda a, b: 100 * a / b if b else float("nan")
    st_ = np.array([r in (2, 3, 4) for r in range(len(EDGE_ROWS))])
    e0 = None
    print("\nWHERE THE ERRORS ARE, chosen of each family (steady = >= 0.5 s from both label changes)")
    print(f"{'':30s} {'steady: wrong grp':>17s} {'shows Rest':>11s} {'false (rest)':>13s} {'near a change: right':>21s} "
          f"{'all errors vs A':>16s}")
    pieces_out = {}
    for fm, c in chosen.items():
        e = EMc[c]
        err = e["rest_false"] + e["gest_rest"] + e["gest_wrong"]
        e0 = err.sum() if e0 is None else e0
        p_ = dict(wrong=pc(e["gest_wrong"][st_].sum(), e["gest_n"][st_].sum()),
                  shows_rest=pc(e["gest_rest"][st_].sum(), e["gest_n"][st_].sum()),
                  false=pc(e["rest_false"][st_].sum(), e["rest_n"][st_].sum()),
                  near_right=100 - pc(err[~st_].sum(), (e["rest_n"] + e["gest_n"])[~st_].sum()),
                  errors_vs_A=100 * (err.sum() / e0 - 1))
        pieces_out[c] = p_
        print(f"{c:30s} {p_['wrong']:16.1f}% {p_['shows_rest']:10.1f}% {p_['false']:12.1f}% {p_['near_right']:20.1f}% "
              f"{p_['errors_vs_A']:+15.1f}%")
    print(f"\nMCU cost of E per decision (every 50 ms): 60 x H + H x 11 multiply-adds "
          + ", ".join(f"H{h}: {60 * h + h * 11}" for h in MLP_H) + "; the MCU reads the 126-byte raw frame (4 ms of SPI).")
    out = dict(subjects=len(users), share=share, confirm_M=M, chosen=chosen,
               results={c: {k: [mean(v_), ci(v_)] for k, v_ in res[c].items()} for c in configs},
               error_pieces=pieces_out)
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"saved {out_json}")


# ------------------------------------------------------------------ INT8 weight loss + feature headroom (19 Dec 2026)
# --clf-study: float weights beat the chip's INT8 weights by ~1.5 points (36 of 40 users), INT8 features cost
# nothing, and no classifier type on today's features got past ~77 % balanced held. Two parts, same 1 calibration
# repetition, method C, team T_REST gate, confirm-4, rotations and test repetitions as before.
# PART 1, the weights. The class rows can all be shifted by one common vector (W_k - w0, b_k - b0) without changing
# which row wins, so the MCU can pick w0 to make the rows smaller before rounding (more precision per row):
#   midrange: w0 = (max + min) / 2 over the rows, per feature; mean: w0 = the mean row; rest: w0 = the Rest row
#   (Rest becomes all zeros); MCU picks: of none / midrange / mean / rest, the one whose decisions on the user's own
#   calibration windows agree most with the float model's (the MCU has these windows from the raw frames).
#   Also: INT8 weights with float biases and float weights with rounded biases (which part loses), and 10, 12,
#   16-bit weights (a chip change: wider weight memory). Chip limits checked: per-row shift <= 15 (4 bits).
# PART 2, the features (software, float, to measure the headroom before any chip change): LDA, method C (share
# chosen on validation), on
#   chip5      the chip's 5 window sums per electrode (as B2 of --clf-study)
#   chip5 log  log(1 + each window sum): LDA assumes bell-shaped classes, and the log makes the sums closer to that
#   moments    log(1 + sum x^2), log(1 + sum dx^2), log(1 + sum ddx^2) per electrode, x = the chip's INT8 filter
#              output, dx and ddx its first and second differences: differences of these logs are ratios that
#              follow the signal's frequency content rather than how hard the user squeezes (Hjorth's mobility
#              and complexity, Hjorth 1970; the same idea as the spectral-moment features of Khushaba et al., 2017)
#   chip5 log + moments
QW_SHIFTS = ("none", "midrange", "mean", "rest")
QW_BITS = (8, 10, 12, 16)
FEAT_SETS = ("chip5", "chip5 log", "moments", "chip5 log + moments")
FEAT_SHARES = (0.6, 0.8, 0.9)


def quant_rows_bits(model, bits=8, shift="none"):
    """quantize_rows with a common row shift and a weight width; returns the model and whether it fits the chip's
    4-bit per-row shift."""
    W, b, cls = model
    W, b = np.asarray(W, float), np.asarray(b, float)
    if shift == "midrange":
        w0, b0 = (W.max(0) + W.min(0)) / 2, (b.max() + b.min()) / 2
    elif shift == "mean":
        w0, b0 = W.mean(0), b.mean()
    elif shift == "rest":
        r = int(np.flatnonzero(np.asarray(cls) == GM.REST)[0])
        w0, b0 = W[r].copy(), b[r]
    else:
        w0, b0 = 0.0, 0.0
    W, b = W - w0, b - b0
    qmax = 2 ** (bits - 1) - 1
    mx = np.abs(W).max(1)
    e = np.where(mx > 0, np.ceil(np.log2(np.maximum(mx, 1e-300) / qmax)), np.nan)
    e = np.where(np.isnan(e), np.nanmin(e), e).astype(int)              # an all-zero row: any shift, take the smallest
    Wq = np.clip(np.round(W / 2.0 ** e[:, None]), -qmax - 1, qmax).astype(np.int64)
    bq = np.round(b / 2.0 ** e).astype(np.int64)
    return (Wq, bq, e, cls), int(e.max() - e.min()) <= GM.SH_MAX


def feature_windows(D, sid, shift):
    """Window features for one subject (cached): the chip's window sums F and the moment sums of x, dx, ddx."""
    key = ("xf", sid, shift)
    if key not in D._w:
        F = D.win(sid, shift)[0].astype(float)
        nb = F.shape[0]
        x = GM.filter_out_int8(D.y[sid].astype(np.int64), shift, DESIGN.S)[:nb * B].astype(float)
        assert len(x) == nb * B, "fewer samples than read-outs"
        dx = np.diff(x, axis=0, prepend=x[:1])
        ddx = np.diff(dx, axis=0, prepend=dx[:1])
        mom = []
        for s_ in (x, dx, ddx):
            bank = (s_ * s_).reshape(nb, B, -1).sum(1)
            cs = np.cumsum(np.vstack([np.zeros((1, bank.shape[1])), bank]), 0)
            win = cs[1:] - cs[np.maximum(np.arange(1, nb + 1) - N, 0)]
            mom.append(win)
        mom = np.log1p(np.stack(mom, 2).reshape(nb, -1)).astype(np.float32)
        D._w[key] = (np.log1p(np.maximum(F, 0)).astype(np.float32), mom)      # float32: ~7 MB per subject
    lg, mom = D._w[key]
    F = D.win(sid, shift)[0]
    return {"chip5": F, "chip5 log": lg, "moments": mom, "chip5 log + moments": np.hstack([lg, mom])}


def quant_feat_study(D, share, out_json="quant_feat_v3.json"):
    users = sorted(D.files)
    M = GM.CONFIRM_M
    p1 = (["float weights (reference)", "W8 today", "W8 weights, float bias", "float weights, rounded bias"]
          + [f"W8 shift {s}" for s in QW_SHIFTS[1:]] + ["W8 shift: MCU picks"]
          + [f"W{b} {s}" for b in QW_BITS[1:] for s in ("no shift", "MCU picks")])
    p2 = [f"{fs} | share {sh:g}" for fs in FEAT_SETS for sh in FEAT_SHARES]
    configs = p1 + p2
    keys = REST_KEYS + ("win11", "wingrp", "winbal", "same_float")
    res = {c: {"val": [], **{k: [] for k in keys}} for c in configs}
    EMq = {c: {k: np.zeros(len(EDGE_ROWS), np.int64) for k in EDGE_KEYS} for c in configs}
    nofit = {c: 0 for c in p1}
    picks = {b: {s: 0 for s in QW_SHIFTS} for b in QW_BITS}

    for u in users:
        f = Fold(D, u)
        F, R, wl, wr = f.W[u]
        ends = (np.arange(F.shape[0]) + 1) * B - 1
        segs = segments(D.lab[u][ends], D.rep[u][ends])
        # part 2: general (other subjects) summaries per feature set, each subject re-centred on its own centre
        gen2, scale2 = {}, {}
        for fs in FEAT_SETS:
            parts = []
            for s in f.tr:
                Ws_ = D.win(s, f.shift)
                msk = Ws_[2] >= 0
                Z, ys = feature_windows(D, s, f.shift)[fs][msk].astype(float), Ws_[2][msk]
                parts.append((Z - np.mean([Z[ys == c].mean(0) for c in np.unique(ys)], 0), ys))
            scale2[fs] = np.sqrt(np.mean([np.mean(z * z, 0) for z, _ in parts], 0)) + 1e-12
            st = None
            for z, ys in parts:
                s2 = GM.class_stats(z / scale2[fs], ys)
                st = s2 if st is None else tuple(a + b for a, b in zip(st, s2))
            gen2[fs] = st
        per = {c: {k: [] for k in res[c]} for c in configs}
        n = len(f.reps)
        for i in range(n):
            t, v, cal = f.reps[i], f.reps[(i + 1) % n], [f.reps[(i + 2) % n]]
            m = f.calibrated(cal, share, "team")
            T = m["t_rest"]
            Fc, Rc, yc = labelled(F, R, wl, wr, cal)
            q = GM.requant(F, m["mu"], m["k"]).astype(np.int64)
            qc = GM.requant(Fc, m["mu"], m["k"]).astype(np.int64)
            model = GM.lda(*GM.blend(f.gen, GM.class_stats(qc, yc), share))
            W, b, cls = model
            pf = GM.predict_float(model, q.astype(float))
            pfc = GM.predict_float(model, qc.astype(float))
            P = {"float weights (reference)": pf}
            mq8, ok = quant_rows_bits(model, 8, "none")
            P["W8 today"] = GM.processor_predict(mq8, q, None)
            assert np.array_equal(P["W8 today"], GM.processor_predict(m["mq"], q, None))
            nofit["W8 today"] += not ok
            Wq, bq, e, _ = mq8
            P["W8 weights, float bias"] = cls[np.argmax((q @ Wq.T) * 2.0 ** e[None, :] + b[None, :], 1)]
            P["float weights, rounded bias"] = cls[np.argmax(q @ np.asarray(W).T + (bq * 2.0 ** e)[None, :], 1)]
            for bits in QW_BITS:
                cand = {}
                for s in QW_SHIFTS:
                    mq, ok = quant_rows_bits(model, bits, s)
                    agree = np.mean(GM.processor_predict(mq, qc, None) == pfc) if ok else -1
                    cand[s] = (agree, mq, ok)
                best = max(QW_SHIFTS, key=lambda s: cand[s][0])            # ties: the first (none)
                picks[bits][best] += 1
                pick_pred = GM.processor_predict(cand[best][1], q, None)
                if bits == 8:
                    for s in QW_SHIFTS[1:]:
                        P[f"W8 shift {s}"] = GM.processor_predict(cand[s][1], q, None)
                        nofit[f"W8 shift {s}"] += not cand[s][2]
                    P["W8 shift: MCU picks"] = pick_pred
                else:
                    P[f"W{bits} no shift"] = GM.processor_predict(cand["none"][1], q, None)
                    nofit[f"W{bits} no shift"] += not cand["none"][2]
                    P[f"W{bits} MCU picks"] = pick_pred
            # part 2
            for fs in FEAT_SETS:
                Xu = feature_windows(D, u, f.shift)[fs].astype(float)
                msk_c = (wl >= 0) & np.isin(wr, cal)
                Zc, yz = Xu[msk_c], wl[msk_c]
                cu = np.mean([Zc[yz == c].mean(0) for c in np.unique(yz)], 0)
                Zall = (Xu - cu) / scale2[fs]
                ust = GM.class_stats((Zc - cu) / scale2[fs], yz)
                for sh in FEAT_SHARES:
                    P[f"{fs} | share {sh:g}"] = GM.predict_float(GM.lda(*GM.blend(gen2[fs], ust, sh)), Zall)
            mt = (wl >= 0) & (wr == t)
            for c in configs:
                p = P[c]
                dec = np.where(R < T, GM.REST, p)
                grp = GM.GROUP_OF[dec]
                cs = confirm_fast(grp, M)
                pr = per[c]
                pr["val"].append(stream_eval(cs, grp, segs, v)["bal_held"])
                r = stream_eval(cs, grp, segs, t)
                for k in REST_KEYS:
                    pr[k].append(r[k])
                pr["win11"].append(100 * np.mean(dec[mt] == wl[mt]))
                pr["wingrp"].append(100 * np.mean(grp[mt] == GM.GROUP_OF[wl[mt]]))
                pr["winbal"].append(balanced(dec[mt], wl[mt]))
                pr["same_float"].append(100 * np.mean(p[mt] == pf[mt]))
                edge_counts(cs, grp, segs, t, EMq[c])
        for c in configs:
            for k in per[c]:
                res[c][k].append(float(np.nanmean(per[c][k])))
        print(f"user {u:2d}: balanced held  W8 today {res['W8 today']['bal_held'][-1]:5.1f}  "
              f"W8 MCU picks {res['W8 shift: MCU picks']['bal_held'][-1]:5.1f}  "
              f"float {res['float weights (reference)']['bal_held'][-1]:5.1f}  "
              f"chip5 log+moments {res['chip5 log + moments | share 0.8']['bal_held'][-1]:5.1f}", flush=True)

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    mean = lambda x: float(np.nanmean(x))
    base = np.array(res["W8 today"]["bal_held"])

    def table(title, rows, mark):
        print(f"\n{title}")
        print(f"{'':34s} {'valid.':>6s} {'same as float':>13s} {'win 11-cl':>9s} {'win grp':>8s} {'bal.held':>13s} "
              f"{'gest.held':>9s} {'rest.held':>9s} {'false':>6s} {'dropout':>7s} {'corr.lat':>8s} {'FA/min':>6s} "
              f"{'moves':>6s} {'better users':>12s}")
        for c in rows:
            z = res[c]
            better = int(np.sum(np.array(z["bal_held"]) > base))
            sf = f"{mean(z['same_float']):12.1f}%" if c in p1 else f"{'-':>13s}"
            print(f"{c:34s} {mean(z['val']):6.1f} {sf} {mean(z['win11']):8.1f}% "
                  f"{mean(z['wingrp']):7.1f}% {mean(z['bal_held']):6.2f}+/-{ci(z['bal_held']):4.2f} "
                  f"{mean(z['gest_held']):8.1f}% {mean(z['rest_held']):8.1f}% {mean(z['false']):5.1f}% "
                  f"{mean(z['dropout']):6.1f}% {mean(z['lat_ok']):6.0f}ms {mean(z['fa_min']):6.2f} {mean(z['moves']):5.1f}% "
                  f"{better:7d}/{len(users)}" + mark.get(c, ""))

    print(f"\nINT8 WEIGHTS AND FEATURE HEADROOM, NinaPro DB2, {len(users)} subjects, LOSO, 1 calibration repetition, "
          f"team T_REST gate, confirm-{M}, test repetitions (all rotations).")
    table("PART 1, THE WEIGHTS (method C, share %g; features = the chip's INT8 features)" % share, p1,
          {"W8 today": "   <- chip as built"})
    print("  same as float = test windows where the decision (before the gate) equals the float model's")
    print("  better users = users whose balanced held accuracy is higher than with 'W8 today'")
    print("  rotations where the model does NOT fit the chip's 4-bit per-row shift: " +
          ", ".join(f"{c}: {nofit[c]}" for c in p1 if nofit.get(c)) if any(nofit.values()) else
          "  every model fits the chip's 4-bit per-row shift")
    print("  MCU picks (count of rotations): " + "; ".join(
        f"W{b}: " + ", ".join(f"{s} {picks[b][s]}" for s in QW_SHIFTS) for b in QW_BITS))
    chosen2 = {}
    for fs in FEAT_SETS:
        chosen2[fs] = max((c for c in p2 if c.startswith(fs + " |")), key=lambda c: mean(res[c]["val"]))
    table("PART 2, THE FEATURES (float LDA, method C; share chosen on validation per set)", p2,
          {c: "   <- chosen" for c in chosen2.values()})
    pc = lambda a, b_: 100 * a / b_ if b_ else float("nan")
    st_ = np.array([r in (2, 3, 4) for r in range(len(EDGE_ROWS))])
    print("\nWHERE THE ERRORS ARE (steady = >= 0.5 s from both label changes)")
    print(f"{'':34s} {'steady: wrong grp':>17s} {'shows Rest':>11s} {'false (rest)':>13s} {'near a change: right':>21s} "
          f"{'all errors vs W8 today':>23s}")
    e0 = None
    pieces_out = {}
    for c in ["W8 today", "float weights (reference)", "W8 shift: MCU picks", "W12 MCU picks"] + list(chosen2.values()):
        e = EMq[c]
        err = e["rest_false"] + e["gest_rest"] + e["gest_wrong"]
        e0 = err.sum() if e0 is None else e0
        p_ = dict(wrong=pc(e["gest_wrong"][st_].sum(), e["gest_n"][st_].sum()),
                  shows_rest=pc(e["gest_rest"][st_].sum(), e["gest_n"][st_].sum()),
                  false=pc(e["rest_false"][st_].sum(), e["rest_n"][st_].sum()),
                  near_right=100 - pc(err[~st_].sum(), (e["rest_n"] + e["gest_n"])[~st_].sum()),
                  errors_vs_today=100 * (err.sum() / e0 - 1))
        pieces_out[c] = p_
        print(f"{c:34s} {p_['wrong']:16.1f}% {p_['shows_rest']:10.1f}% {p_['false']:12.1f}% {p_['near_right']:20.1f}% "
              f"{p_['errors_vs_today']:+22.1f}%")
    out = dict(subjects=len(users), share=share, confirm_M=M, chosen_features=chosen2, picks=picks, nofit=nofit,
               results={c: {k: [mean(v_), ci(v_)] for k, v_ in res[c].items()} for c in configs},
               error_pieces=pieces_out)
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {out_json}")


# ------------------------------------------------------------------ what the user would feel (19 Dec 2026)
# Window accuracy counts every 50 ms decision as if it moved the hand. A prosthesis does not work like that: the
# hand moves at a limited speed, so a short wrong decision moves it a little, and what Rest does matters. This run
# drives a simple hand model with the chip's confirmed output and counts what a user would notice, for every test
# movement of every user (1 calibration repetition, all rotations, test repetitions).
# The hand (positions from 0 to 1 of the full range):
#   hand closure c: G1 grip closes (c up), G2 opening opens (c down); wrist deviation d (-1..1): G3 radial (d up),
#   G5 ulnar (d down); G4 thumb-little and G6 flexion: one position each (up). Full range in 1 s at full speed.
# Controllers (all on the MCU, the chip unchanged):
#   relax : Rest lets every position fall back to 0 at full speed (hand opens when the user relaxes); fixed speed
#   hold  : Rest holds every position where it is; fixed speed
#   smooth: Rest holds; speed follows the user's strength (full speed at half the user's median calibration
#           gesture strength) and builds up over 0.3 s each time the command changes, so a brief wrong command
#           moves the hand little
# Grips per user: all 6 groups, or 4, 3 or 2: G1 grip and G2 opening always (closing and opening the hand), plus
# the user's best other groups by their own calibration windows (what the MCU can see); the model is then made
# with only those groups + Rest. Movements of groups the user does not use are left out.
# Classifiers: chip today; MCU only (the row shift picked by the MCU + T_REST x 1.5); a future chip with the
# log + moments features of --quant-feat (float, share 0.9, T_REST x 1.5) to see what a feature change would bring.
# Per movement (from its start to the end of the rest after it, the hand starting from neutral, or closed for an
# opening movement; G2 opening includes Wrist Extension, which here counts as opening the hand):
#   reached       the right position got to 80 % of its range before the movement ended; time to reach
#   lost          after reaching, it fell back by 20 % of the range from its furthest point before the movement
#                 ended (an object dropped)
#   wrong motion  another position moved (or the right one the wrong way) by 10 % of the range during the movement
#   clean         reached, not lost, no wrong motion
#   rest moves    during the rest after the movement (after the 0.5 s release), each run of gesture commands that
#                 moves the hand by 10 % of its range or more; counted per minute of rest
US_GRIPS = (6, 4, 3, 2)
US_CTRL = ("relax", "hold", "smooth")
US_CLF = ("chip today", "MCU fix + gate x1.5", "future features + gate x1.5")
US_V0 = 1.0 / 20                                                   # full range in 20 read-outs = 1 s
US_RAMP = 6                                                        # read-outs to full speed (0.3 s)
US_MOVE = 0.10
US_GOAL, US_LOST = 0.80, 0.20
_G = {name: i for i, (name, _) in enumerate(GM.GROUPS)}
US_ACT = {_G["G1 grip"]: (0, +1), _G["G2 opening"]: (0, -1), _G["G3 radial"]: (1, +1), _G["G5 ulnar"]: (1, -1),
          _G["G4 thumb-little"]: (2, +1), _G["G6 flexion"]: (3, +1)}
US_LO = np.array([0.0, -1.0, 0.0, 0.0])


def hand_trial(cs, R, s0, a, b, e1, target, ctrl, Rref, detail=None, score_ms=None):
    """Simulate one movement; returns (reach_ms or None, lost, wrong_travel, rest_events, rest_minutes).
    ctrl "chip": cs is the chip's cmd_group and R its cmd_speed (D22); the hand moves cmd_speed / 255 of full speed.
    detail (a dict) gets when the wrong motion reached 10 % and from which command, and when the hand slipped.
    score_ms: if given, the movement is scored only until score_ms after the right position was reached."""
    x = np.zeros(4)
    ai, sg = US_ACT[target]
    if sg < 0 and ai == 0:
        x[0] = 1.0                                                 # an opening movement starts from a closed hand
    goal = (lambda v: v >= US_GOAL) if sg > 0 else ((lambda v: v <= 1 - US_GOAL) if ai == 0 else (lambda v: v <= -US_GOAL))
    peak = None                                                    # furthest position along the movement after reaching
    cap, prev = 0.0, None
    reach, lost, wrong = None, False, 0.0
    ev, ep = 0, 0.0
    for i in range(s0, e1):
        g = int(cs[i])
        cmd = None if g in (GM.REST_GROUP, GM.GROUP_NONE) or g not in US_ACT else g
        travel = 0.0
        if cmd is None:
            if ctrl == "relax":
                x = np.where(x > 0, np.maximum(x - US_V0, 0), np.minimum(x + US_V0, 0))
            cap = 0.0
        else:
            if ctrl == "smooth":
                cap = min(US_V0, cap + US_V0 / US_RAMP) if cmd == prev else US_V0 / US_RAMP
                v = min(cap, US_V0 * min(1.0, R[i] / max(0.5 * Rref, 1)))
            elif ctrl == "chip":
                v = US_V0 * R[i] / 255.0                         # R = the chip's cmd_speed (0..255)
            else:
                v = US_V0
            j, s_ = US_ACT[cmd]
            hi = 1.0
            new = float(np.clip(x[j] + s_ * v, US_LO[j], hi))
            travel = abs(new - x[j])
            x[j] = new
        prev = cmd
        if detail is not None and a <= i < b and "first_ms" not in detail and cmd == target and travel > 0:
            detail["first_ms"] = (i - a) * B                     # the right part first moved the right way
        if a <= i < b and (score_ms is None or reach is None or (i - a) * B < reach + score_ms):
            if cmd is not None and cmd != target:
                wrong += travel
                if detail is not None and "wrong_ms" not in detail and wrong >= US_MOVE - 1e-9:
                    detail["wrong_ms"], detail["wrong_cmd"], detail["wrong_reached"] = (i - a) * B, cmd, reach is not None
            if reach is None:
                if goal(x[ai]):
                    reach, peak = (i - a) * B, sg * x[ai]
            else:
                peak = max(peak, sg * x[ai])
                if not lost and peak - sg * x[ai] >= US_LOST - 1e-9:
                    lost = True
                    if detail is not None:
                        detail["lost_ms"] = (i - a) * B - reach
        elif i >= b + RELEASE:
            if cmd is not None:
                ep += travel
            else:
                ev += ep >= US_MOVE
                ep = 0.0
    ev += ep >= US_MOVE
    rest_min = max(0, e1 - (b + RELEASE)) * B / 60000
    return reach, lost, wrong, ev, rest_min


def restrict(st, keep):
    """Class summaries with only the classes in keep (the others emptied)."""
    n, s, q = (a.copy() for a in st)
    drop = np.setdiff1d(np.arange(len(n)), keep)
    n[drop], s[drop], q[drop] = 0, 0, 0
    return n, s, q


def user_sim(D, share, out_json="user_sim_v3.json"):
    users = sorted(D.files)
    M = GM.CONFIRM_M
    fs_future, share_future = "chip5 log + moments", 0.9
    others = [_G[k] for k in ("G3 radial", "G4 thumb-little", "G5 ulnar", "G6 flexion")]
    combos = [(cl, gp, ct) for cl in US_CLF for gp in US_GRIPS for ct in US_CTRL]
    keys = ("reached", "reach_ms", "lost", "wrong", "clean", "rest_ev_min")
    res = {c: {k: [] for k in keys} for c in combos}
    for u in users:
        f = Fold(D, u)
        F, R, wl, wr = f.W[u]
        ends = (np.arange(F.shape[0]) + 1) * B - 1
        segs = segments(D.lab[u][ends], D.rep[u][ends])
        # future features: general summaries (all classes) and scale, as --quant-feat
        parts = []
        for s in f.tr:
            Ws_ = D.win(s, f.shift)
            msk = Ws_[2] >= 0
            Z, ys = feature_windows(D, s, f.shift)[fs_future][msk].astype(float), Ws_[2][msk]
            parts.append((Z - np.mean([Z[ys == c].mean(0) for c in np.unique(ys)], 0), ys))
        scale = np.sqrt(np.mean([np.mean(z * z, 0) for z, _ in parts], 0)) + 1e-12
        genF = None
        for z, ys in parts:
            s2 = GM.class_stats(z / scale, ys)
            genF = s2 if genF is None else tuple(a_ + b_ for a_, b_ in zip(genF, s2))
        Xu = feature_windows(D, u, f.shift)[fs_future].astype(float)
        per = {c: {k: [] for k in keys} for c in combos}
        n = len(f.reps)
        for i in range(n):
            t, cal = f.reps[i], [f.reps[(i + 2) % n]]
            m = f.calibrated(cal, share, "team")
            Fc, Rc, yc = labelled(F, R, wl, wr, cal)
            q = GM.requant(F, m["mu"], m["k"]).astype(np.int64)
            qc = GM.requant(Fc, m["mu"], m["k"]).astype(np.int64)
            ust = GM.class_stats(qc, yc)
            msk_c = (wl >= 0) & np.isin(wr, cal)
            Zc = Xu[msk_c]
            cu = np.mean([Zc[yc == c].mean(0) for c in np.unique(yc)], 0)
            ustF = GM.class_stats((Zc - cu) / scale, yc)
            ZF = (Xu - cu) / scale
            Rref = float(np.median(m["Rg"])) if len(m["Rg"]) else 1.0
            # the user's own groups, best first, from the full model on the calibration windows (gate on)
            dc = GM.GROUP_OF[np.where(Rc < m["t_rest"], GM.REST, GM.processor_predict(m["mq"], qc, None))]
            yg = GM.GROUP_OF[yc]
            rec = {g: np.mean(dc[yg == g] == g) if np.any(yg == g) else 0 for g in others}
            order = sorted(others, key=lambda g: -rec[g])
            for gp in US_GRIPS:
                groups = [_G["G1 grip"], _G["G2 opening"]] + (order if gp == 6 else order[:gp - 2])
                keep = np.flatnonzero(np.isin(GM.GROUP_OF, groups + [GM.REST_GROUP]))
                stats = GM.blend(restrict(f.gen, keep), restrict(ust, keep), share)
                model = GM.lda(*stats)
                preds = {}
                mq0 = GM.quantize_rows(model, 1.0)
                preds["chip today"] = (GM.processor_predict(mq0, q, None), m["t_rest"])
                if gp == 6:
                    assert np.array_equal(preds["chip today"][0], GM.processor_predict(m["mq"], q, None))
                pfc = GM.predict_float(model, qc.astype(float))
                best, bestv = None, -1.0
                for sname in QW_SHIFTS:
                    mq, ok = quant_rows_bits(model, 8, sname)
                    agr = np.mean(GM.processor_predict(mq, qc, None) == pfc) if ok else -1
                    if agr > bestv:
                        best, bestv = mq, agr
                T15 = int(np.ceil(1.5 * m["t_rest"]))
                preds["MCU fix + gate x1.5"] = (GM.processor_predict(best, q, None), T15)
                mF = GM.lda(*GM.blend(restrict(genF, keep), restrict(ustF, keep), share_future))
                preds["future features + gate x1.5"] = (GM.predict_float(mF, ZF), T15)
                for cl, (p, T) in preds.items():
                    cs = confirm_fast(GM.GROUP_OF[np.where(R < T, GM.REST, p)], M)
                    out = {ct: {k: [] for k in ("reach", "lost", "wrong", "ev", "rmin")} for ct in US_CTRL}
                    for j, (a, b, lb, rp) in enumerate(segs):
                        if rp != t or lb < 0 or lb == GM.REST or GM.GROUP_OF[lb] not in groups:
                            continue
                        s0 = a                             # the hand starts at the movement start (neutral, or closed for opening)
                        e1 = segs[j + 1][1] if j + 1 < len(segs) and segs[j + 1][2] == GM.REST else b
                        for ct in US_CTRL:
                            r_, lo_, w_, ev_, rm_ = hand_trial(cs, R, s0, a, b, e1, int(GM.GROUP_OF[lb]), ct, Rref)
                            o = out[ct]
                            o["reach"].append(r_); o["lost"].append(lo_); o["wrong"].append(w_)
                            o["ev"].append(ev_); o["rmin"].append(rm_)
                    for ct in US_CTRL:
                        o = out[ct]
                        if not o["reach"]:
                            continue
                        rd = [r_ is not None for r_ in o["reach"]]
                        pr = per[(cl, gp, ct)]
                        pr["reached"].append(100 * np.mean(rd))
                        pr["reach_ms"].append(np.median([r_ for r_ in o["reach"] if r_ is not None]) if any(rd) else np.nan)
                        pr["lost"].append(100 * np.mean([lo_ for lo_, r_ in zip(o["lost"], rd) if r_]) if any(rd) else np.nan)
                        pr["wrong"].append(100 * np.mean(np.array(o["wrong"]) >= US_MOVE))
                        pr["clean"].append(100 * np.mean([r_ and not lo_ and w_ < US_MOVE for r_, lo_, w_ in
                                                          zip(rd, o["lost"], o["wrong"])]))
                        pr["rest_ev_min"].append(sum(o["ev"]) / sum(o["rmin"]) if sum(o["rmin"]) else np.nan)
        for c in combos:
            for k in keys:
                res[c][k].append(float(np.nanmean(per[c][k])) if per[c][k] else np.nan)
        z0, z1 = res[("chip today", 6, "relax")], res[("MCU fix + gate x1.5", 3, "smooth")]
        print(f"user {u:2d}: clean movements  today/6 grips/relax {z0['clean'][-1]:5.1f} %   "
              f"MCU fix/3 grips/smooth {z1['clean'][-1]:5.1f} %   rest moves/min {z0['rest_ev_min'][-1]:5.2f} -> "
              f"{z1['rest_ev_min'][-1]:5.2f}", flush=True)

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    mean = lambda x: float(np.nanmean(x))
    print(f"\nWHAT THE USER WOULD FEEL, NinaPro DB2, {len(users)} subjects, LOSO, 1 calibration repetition, confirm-{M}, "
          f"every test movement (all rotations). Mean over users (+/- 95 % range of the mean).")
    print("  reached = the right position got to 80 % before the movement ended; time = median time to get there")
    print("  lost = after reaching, fell back by 20 % from its furthest point before the end (an object dropped), % of reached movements")
    print("  wrong motion = another position moved 10 % during the movement; clean = reached, not lost, no wrong motion")
    print("  rest moves = hand moved 10 % or more by itself during rest (after the 0.5 s release), per minute of rest")
    for cl in US_CLF:
        print(f"\n{cl}")
        print(f"{'grips':>5s} {'control':>7s} {'reached':>8s} {'time':>7s} {'lost':>6s} {'wrong motion':>12s} "
              f"{'clean':>13s} {'rest moves/min':>15s}")
        for gp in US_GRIPS:
            for ct in US_CTRL:
                z = res[(cl, gp, ct)]
                print(f"{gp:5d} {ct:>7s} {mean(z['reached']):7.1f}% {mean(z['reach_ms']):5.0f}ms {mean(z['lost']):5.1f}% "
                      f"{mean(z['wrong']):11.1f}% {mean(z['clean']):6.1f}+/-{ci(z['clean']):4.1f}% "
                      f"{mean(z['rest_ev_min']):8.2f}+/-{ci(z['rest_ev_min']):4.2f}")
    out = dict(subjects=len(users), share=share, confirm_M=M, speed_full_range_s=1 / (US_V0 * 1000 / B),
               results={f"{cl} | {gp} grips | {ct}": {k: [mean(v_), ci(v_)] for k, v_ in res[(cl, gp, ct)].items()}
                        for cl, gp, ct in combos})
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {out_json}")


# ------------------------------------------------------------------ switch rules on the MCU (19 Dec 2026)
# --user-sim found that, with the best setup that needs no chip change (MCU fix + gate x1.5, the user's 3 best
# groups, Rest holds, speed follows strength), about 1 movement in 3 still has a problem: another part of the hand
# moves (about 30 %) or the hand slips back (about 10 %). Both come from a wrong gesture command while the user is
# doing a movement. This run first shows WHEN that happens (how long after the movement starts) and WHICH command
# does it, then tries simple rules on the MCU between the chip's confirmed output and the hand:
#   switch +X  : a command different from the one moving the hand must last X longer before the hand follows it
#                (the hand holds meanwhile); a command after Rest needs no extra time
#   lock       : once a command moves the hand, other commands are ignored (the hand holds) until the chip says Rest
#                for a while (one read-out, or 0.25 s)
#   start +X   : a command after Rest must last X longer before the hand moves (fewer moves during rest)
# The hand model, metrics, grips choice and classifier are those of --user-sim (MCU fix + gate x1.5, smooth control).
# What this data cannot show: NinaPro always has a rest between movements, so a user who goes straight from one
# movement to another (grip -> turn the wrist without relaxing) is never tested. With "lock" that user would have
# to relax first; with "switch +X" the change would be X slower. The cost here is only on the tested movements:
# a lock that starts on a wrong command holds the hand there, which shows up as a movement not reached.
SW_RULES = (("none", 0, None, 0), ("switch +0.1 s", 2, None, 0), ("switch +0.2 s", 4, None, 0),
            ("switch +0.4 s", 8, None, 0), ("lock, Rest unlocks", 0, 1, 0), ("lock, Rest 0.25 s unlocks", 0, 5, 0),
            ("lock + start +0.1 s", 0, 1, 2), ("lock + start +0.2 s", 0, 1, 4))
SW_GRIPS = (6, 4, 3)
SW_WRONG_BINS = (500, 1000, 2000)
_GNAME = [name for name, _ in GM.GROUPS]


def apply_rules(cs, S, K, S0):
    """MCU rules on the confirmed group stream; returns the command stream for the hand (Rest = no command).
    S: extra read-outs for a switch; K: None = no lock, else Rest read-outs that unlock; S0: extra read-outs to start."""
    out = np.full(len(cs), GM.REST_GROUP, dtype=np.int64)
    active, rc, pend, pc = None, 0, None, 0
    for i, g in enumerate(cs.tolist()):
        if g not in US_ACT:
            rc += 1
            pend, pc = None, 0
            if K is None or rc >= K:
                active = None
            continue
        rc = 0
        if g == active:
            out[i] = g
            pend, pc = None, 0
            continue
        pc = pc + 1 if g == pend else 1
        pend = g
        if active is None:
            if pc > S0:
                active, out[i], pend, pc = g, g, None, 0
        elif K is None and pc > S:
            active, out[i], pend, pc = g, g, None, 0
    return out


PC_GROUPS = 3                       # D22: grip, opening and the user's best other group
PC_GATE = 1.5                       # D22: T_REST x 1.5


def product_calibration(f, cal, share, gp=PC_GROUPS):
    """D22, what the MCU firmware computes in one calibration (mcu_fw/calib.c, checked value for value by
    mcu_fw/test_calib.py --ninapro --product):
      1. method C with every class (Fold.calibrated): mu', k, the full model and T_REST (the team's rule);
      2. the full model on the calibration windows, gate at T_REST: each other group's recall;
      3. the groups: G1 grip, G2 opening + the gp - 2 other groups with the highest recall (ties: group order);
      4. method C again with only the classes of these groups and Rest; rows quantized with the weight shift
         (QW_SHIFTS) whose chip decisions agree most often with the float model on the calibration windows;
      5. T_REST x 1.5; the speed shift from the median calibration gesture strength; the 0x7E4 command word."""
    others = [_G[k] for k in ("G3 radial", "G4 thumb-little", "G5 ulnar", "G6 flexion")]
    F, R, wl, wr = f.W[f.user]
    m = f.calibrated(cal, share, "team")
    Fc, Rc, yc = labelled(F, R, wl, wr, cal)
    qc = GM.requant(Fc, m["mu"], m["k"]).astype(np.int64)
    ust = GM.class_stats(qc, yc)
    Rref = float(np.median(m["Rg"])) if len(m["Rg"]) else 1.0
    dc = GM.GROUP_OF[np.where(Rc < m["t_rest"], GM.REST, GM.processor_predict(m["mq"], qc, None))]
    yg = GM.GROUP_OF[yc]
    rec = {g: np.mean(dc[yg == g] == g) if np.any(yg == g) else 0 for g in others}
    order = sorted(others, key=lambda g: -rec[g])
    groups = [_G["G1 grip"], _G["G2 opening"]] + (order if gp == 6 else order[:gp - 2])
    keep = np.flatnonzero(np.isin(GM.GROUP_OF, groups + [GM.REST_GROUP]))
    model = GM.lda(*GM.blend(restrict(f.gen, keep), restrict(ust, keep), share))
    pfc = GM.predict_float(model, qc.astype(float))
    best, bestv, bname = None, -1.0, None
    for sname in QW_SHIFTS:
        mq, ok = quant_rows_bits(model, 8, sname)
        agr = np.mean(GM.processor_predict(mq, qc, None) == pfc) if ok else -1
        if agr > bestv:
            best, bestv, bname = mq, agr, sname
    spd_sh = GM.speed_shift(Rref)
    return dict(groups=groups, mq=best, wshift=bname, mu=m["mu"], k=m["k"], t_full=m["t_rest"],
                t_rest=int(np.ceil(PC_GATE * m["t_rest"])), Rref=Rref, spd_sh=spd_sh,
                cmd=GM.cmd_word(GM.CMD_START, GM.CMD_SWITCH, spd_sh, GM.SPD_STEP), full=m)


def us_streams(D, share, grips):
    """Per user, test repetition and number of grips: the user's groups and the MCU-fix confirmed output
    (the same steps as --user-sim, MCU fix + gate x1.5 only: product_calibration)."""
    for u in sorted(D.files):
        f = Fold(D, u)
        F, R, wl, wr = f.W[u]
        ends = (np.arange(F.shape[0]) + 1) * B - 1
        segs = segments(D.lab[u][ends], D.rep[u][ends])
        n = len(f.reps)
        items = []
        for i in range(n):
            t, cal = f.reps[i], [f.reps[(i + 2) % n]]
            for gp in grips:
                pc = product_calibration(f, cal, share, gp)
                q = GM.requant(F, pc["mu"], pc["k"]).astype(np.int64)
                cs = confirm_fast(GM.GROUP_OF[np.where(R < pc["t_rest"], GM.REST,
                                                       GM.processor_predict(pc["mq"], q, None))], GM.CONFIRM_M)
                items.append((t, gp, pc["groups"], cs, pc["Rref"]))
        yield u, R, segs, items


def switch_study(D, share, out_json="switch_study_v3.json"):
    users = sorted(D.files)
    keys = ("reached", "reach_ms", "lost", "wrong", "clean", "rest_ev_min")
    res = {(gp, rn): {k: [] for k in keys} for gp in SW_GRIPS for rn, *_ in SW_RULES}
    when = {gp: Counter() for gp in SW_GRIPS}                     # rule "none": when and what the wrong motion was
    pairs = {gp: Counter() for gp in SW_GRIPS}
    lost_when = {gp: Counter() for gp in SW_GRIPS}
    n_mov = Counter()
    for u, R, segs, items in us_streams(D, share, SW_GRIPS):
        per = {c: {k: [] for k in keys} for c in res}
        for t, gp, groups, cs, Rref in items:
            trials = []
            for j, (a, b, lb, rp) in enumerate(segs):
                if rp != t or lb < 0 or lb == GM.REST or GM.GROUP_OF[lb] not in groups:
                    continue
                e1 = segs[j + 1][1] if j + 1 < len(segs) and segs[j + 1][2] == GM.REST else b
                trials.append((a, b, e1, int(GM.GROUP_OF[lb])))
            if not trials:
                continue
            for rn, S, K, S0 in SW_RULES:
                cmd = apply_rules(cs, S, K, S0)
                if rn == "none":
                    assert np.array_equal(cmd, np.where(np.isin(cs, list(US_ACT)), cs, GM.REST_GROUP))
                o = {k: [] for k in ("reach", "lost", "wrong", "ev", "rmin")}
                for a, b, e1, tg in trials:
                    det = {} if rn == "none" else None
                    r_, lo_, w_, ev_, rm_ = hand_trial(cmd, R, a, a, b, e1, tg, "smooth", Rref, det)
                    for k_, v_ in zip(("reach", "lost", "wrong", "ev", "rmin"), (r_, lo_, w_, ev_, rm_)):
                        o[k_].append(v_)
                    if det is not None:
                        n_mov[gp] += 1
                        if "wrong_ms" in det:
                            edges = (0,) + SW_WRONG_BINS
                            k = sum(det["wrong_ms"] >= e for e in SW_WRONG_BINS)
                            lab = (f"{edges[k] / 1000:.1f}-{SW_WRONG_BINS[k] / 1000:.1f} s" if k < len(SW_WRONG_BINS)
                                   else f"after {SW_WRONG_BINS[-1] / 1000:.1f} s")
                            when[gp][lab] += 1
                            when[gp]["after reaching" if det["wrong_reached"] else "before reaching"] += 1
                            same = US_ACT[det["wrong_cmd"]][0] == US_ACT[tg][0]
                            when[gp]["same part, other way" if same else "another part"] += 1
                            pairs[gp][(_GNAME[tg], _GNAME[det["wrong_cmd"]])] += 1
                        if "lost_ms" in det:
                            k = sum(det["lost_ms"] >= e for e in SW_WRONG_BINS)
                            lost_when[gp][k] += 1
                rd = [r_ is not None for r_ in o["reach"]]
                pr = per[(gp, rn)]
                pr["reached"].append(100 * np.mean(rd))
                pr["reach_ms"].append(np.median([r_ for r_ in o["reach"] if r_ is not None]) if any(rd) else np.nan)
                pr["lost"].append(100 * np.mean([lo_ for lo_, r_ in zip(o["lost"], rd) if r_]) if any(rd) else np.nan)
                pr["wrong"].append(100 * np.mean(np.array(o["wrong"]) >= US_MOVE))
                pr["clean"].append(100 * np.mean([r_ and not lo_ and w_ < US_MOVE for r_, lo_, w_ in
                                                  zip(rd, o["lost"], o["wrong"])]))
                pr["rest_ev_min"].append(sum(o["ev"]) / sum(o["rmin"]) if sum(o["rmin"]) else np.nan)
        for c in res:
            for k in keys:
                res[c][k].append(float(np.nanmean(per[c][k])) if per[c][k] else np.nan)
        z0, z1 = res[(3, "none")], res[(3, "lock, Rest unlocks")]
        print(f"user {u:2d}: 3 grips, clean movements  no rule {z0['clean'][-1]:5.1f} %   lock {z1['clean'][-1]:5.1f} %   "
              f"rest moves/min {z0['rest_ev_min'][-1]:5.2f} -> {z1['rest_ev_min'][-1]:5.2f}", flush=True)

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    mean = lambda x: float(np.nanmean(x))
    print(f"\nSWITCH RULES ON THE MCU, NinaPro DB2, {len(users)} subjects, LOSO, 1 calibration repetition, MCU fix + "
          f"gate x1.5, confirm-{GM.CONFIRM_M}, smooth control (Rest holds, speed follows strength). Same hand and "
          f"measures as --user-sim; the 'none' rows repeat its 'MCU fix + gate x1.5 / smooth' rows.")
    for gp in SW_GRIPS:
        nw = sum(when[gp][k] for k in when[gp] if k in ("before reaching", "after reaching"))
        print(f"\n{gp} grips, no rule: {n_mov[gp]} movements, {nw} with wrong motion ({100 * nw / max(n_mov[gp], 1):.1f} %)")
        edges = (0,) + SW_WRONG_BINS
        labs = [f"{edges[k] / 1000:.1f}-{SW_WRONG_BINS[k] / 1000:.1f} s" for k in range(len(SW_WRONG_BINS))] + \
            [f"after {SW_WRONG_BINS[-1] / 1000:.1f} s"]
        print("  wrong motion reached 10 % at (after the movement start): " +
              "   ".join(f"{l} {100 * when[gp][l] / max(nw, 1):4.1f} %" for l in labs))
        print(f"  ... before the right position was reached {100 * when[gp]['before reaching'] / max(nw, 1):4.1f} %, "
              f"after {100 * when[gp]['after reaching'] / max(nw, 1):4.1f} %;   by the same part the other way "
              f"{100 * when[gp]['same part, other way'] / max(nw, 1):4.1f} %, by another part "
              f"{100 * when[gp]['another part'] / max(nw, 1):4.1f} %")
        print("  most frequent (movement -> wrong command): " +
              ";  ".join(f"{a} -> {b} {100 * c / max(nw, 1):.1f} %" for (a, b), c in pairs[gp].most_common(6)))
        nl = sum(lost_when[gp].values())
        print(f"  hand slipped back: {nl} movements; time after reaching " +
              "   ".join(f"{l} {100 * lost_when[gp][k] / max(nl, 1):4.1f} %" for k, l in enumerate(labs)))
    for gp in SW_GRIPS:
        print(f"\n{gp} grips")
        print(f"{'rule':>26s} {'reached':>8s} {'time':>7s} {'lost':>6s} {'wrong motion':>12s} {'clean':>13s} "
              f"{'rest moves/min':>15s} {'users clean >=80 %':>19s} {'>=90 %':>7s} {'<60 %':>6s}")
        for rn, *_ in SW_RULES:
            z = res[(gp, rn)]
            cl = np.array(z["clean"])
            print(f"{rn:>26s} {mean(z['reached']):7.1f}% {mean(z['reach_ms']):5.0f}ms {mean(z['lost']):5.1f}% "
                  f"{mean(z['wrong']):11.1f}% {mean(cl):6.1f}+/-{ci(cl):4.1f}% {mean(z['rest_ev_min']):8.2f}+/-"
                  f"{ci(z['rest_ev_min']):4.2f} {int(np.sum(cl >= 80)):19d} {int(np.sum(cl >= 90)):7d} "
                  f"{int(np.sum(cl < 60)):6d}")
    out = dict(subjects=len(users), share=share, confirm_M=GM.CONFIRM_M,
               results={f"{gp} grips | {rn}": {k: [mean(v_), ci(v_)] for k, v_ in res[(gp, rn)].items()}
                        for gp in SW_GRIPS for rn, *_ in SW_RULES},
               wrong_motion={str(gp): dict(when[gp]) for gp in SW_GRIPS})
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {out_json}")


# ------------------------------------------------------------------ switch rules, second round (19 Dec 2026)
# --switch-study found: with 3 grips, "switch +0.4 s" (a different command must last 0.4 s longer before the hand
# follows it) gave 80 % clean movements; most remaining problems come more than 2 s into a long squeeze, and half are
# grip <-> opening (the same part of the hand going the other way). This run tries:
#   switch +X        : longer switch delays (0.4 to 1 s)
#   opposite +Y      : a command that moves a part the other way from its last movement (grip after opening, opening
#                      after grip, radial after ulnar ...) must last Y longer, also after a Rest: opening a closed
#                      hand (letting go of an object) always needs Y of opening command. It slows every intended
#                      release by Y; the 'open time' column shows it (median time for opening movements to reach).
#   start +Z         : a command after Rest (that is not an opposite one) must last Z longer (fewer moves at rest)
# Two ways of scoring each movement:
#   as recorded      : the NinaPro subject keeps squeezing for the whole movement (about 5 s), scored to the end
#   relax after 0.5 s: scored only until 0.5 s after the hand reached the right position. This assumes the user
#                      relaxes then (Rest holds the hand, so there is no need to keep squeezing); it is NOT measured in
#                      the recordings, whose subjects kept squeezing. While the user is relaxed the hand can still move
#                      by itself at the 'rest moves' rate measured during the real rests; 'hold kept 10/30/60 s' is the
#                      chance of no such move during a hold that long, exp(-rate x time), taking the moves as random.
# Classifier, hand, grips choice and measures as --switch-study (MCU fix + gate x1.5, smooth control).
SW2_RULES = (("none", 0, None, 0), ("switch +0.4 s", 8, None, 0), ("switch +0.6 s", 12, None, 0),
             ("switch +0.8 s", 16, None, 0), ("switch +1.0 s", 20, None, 0),
             ("switch +0.4, opposite +0.6", 8, 12, 0), ("switch +0.4, opposite +0.8", 8, 16, 0),
             ("switch +0.4, opposite +1.0", 8, 20, 0), ("switch +0.4, start +0.1", 8, None, 2),
             ("switch +0.4, start +0.2", 8, None, 4), ("sw +0.4, opp +0.8, start +0.2", 8, 16, 4),
             ("sw +0.6, opp +1.0, start +0.2", 12, 20, 4))
SW2_GRIPS = (4, 3)
SW2_SCORE = (("as recorded", None), ("relax after 0.5 s", 500))
SW2_HOLD_S = (10, 30, 60)


def apply_rules2(cs, S, S_opp, S0):
    """MCU rules on the confirmed group stream; returns the command stream for the hand (Rest = no command).
    S: extra read-outs for a switch; S_opp: None, or extra read-outs for a command opposite to the last movement
    (kept across Rest); S0: extra read-outs for a start after Rest."""
    out = np.full(len(cs), GM.REST_GROUP, dtype=np.int64)
    active, last, pend, pc = None, None, None, 0
    for i, g in enumerate(cs.tolist()):
        if g not in US_ACT:
            active, pend, pc = None, None, 0
            continue
        if g == active:
            out[i] = g
            pend, pc = None, 0
            continue
        pc = pc + 1 if g == pend else 1
        pend = g
        opp = S_opp is not None and last is not None and US_ACT[g][0] == US_ACT[last][0] and US_ACT[g][1] != US_ACT[last][1]
        need = S_opp if opp else (S0 if active is None else S)
        if pc > need:
            active = last = out[i] = g
            pend, pc = None, 0
    return out


def switch_study2(D, share, out_json="switch_study2_v3.json"):
    users = sorted(D.files)
    keys = ("reached", "reach_ms", "open_ms", "lost", "wrong", "clean", "rest_ev_min")
    combos = [(gp, rn, sn) for gp in SW2_GRIPS for rn, *_ in SW2_RULES for sn, _ in SW2_SCORE]
    res = {c: {k: [] for k in keys} for c in combos}
    opening = _G["G2 opening"]
    for u, R, segs, items in us_streams(D, share, SW2_GRIPS):
        per = {c: {k: [] for k in keys} for c in combos}
        for t, gp, groups, cs, Rref in items:
            trials = []
            for j, (a, b, lb, rp) in enumerate(segs):
                if rp != t or lb < 0 or lb == GM.REST or GM.GROUP_OF[lb] not in groups:
                    continue
                e1 = segs[j + 1][1] if j + 1 < len(segs) and segs[j + 1][2] == GM.REST else b
                trials.append((a, b, e1, int(GM.GROUP_OF[lb])))
            if not trials:
                continue
            for rn, S, So, S0 in SW2_RULES:
                cmd = apply_rules2(cs, S, So, S0)
                if rn == "none":
                    assert np.array_equal(cmd, np.where(np.isin(cs, list(US_ACT)), cs, GM.REST_GROUP))
                if rn == "switch +0.4 s":
                    assert np.array_equal(cmd, apply_rules(cs, 8, None, 0))
                for sn, sms in SW2_SCORE:
                    o = {k: [] for k in ("reach", "lost", "wrong", "ev", "rmin", "tg")}
                    for a, b, e1, tg in trials:
                        r_, lo_, w_, ev_, rm_ = hand_trial(cmd, R, a, a, b, e1, tg, "smooth", Rref, None, sms)
                        for k_, v_ in zip(("reach", "lost", "wrong", "ev", "rmin", "tg"), (r_, lo_, w_, ev_, rm_, tg)):
                            o[k_].append(v_)
                    rd = [r_ is not None for r_ in o["reach"]]
                    ro = [r_ for r_, tg in zip(o["reach"], o["tg"]) if r_ is not None and tg == opening]
                    pr = per[(gp, rn, sn)]
                    pr["reached"].append(100 * np.mean(rd))
                    pr["reach_ms"].append(np.median([r_ for r_ in o["reach"] if r_ is not None]) if any(rd) else np.nan)
                    pr["open_ms"].append(np.median(ro) if ro else np.nan)
                    pr["lost"].append(100 * np.mean([lo_ for lo_, r_ in zip(o["lost"], rd) if r_]) if any(rd) else np.nan)
                    pr["wrong"].append(100 * np.mean(np.array(o["wrong"]) >= US_MOVE))
                    pr["clean"].append(100 * np.mean([r_ and not lo_ and w_ < US_MOVE for r_, lo_, w_ in
                                                      zip(rd, o["lost"], o["wrong"])]))
                    pr["rest_ev_min"].append(sum(o["ev"]) / sum(o["rmin"]) if sum(o["rmin"]) else np.nan)
        for c in combos:
            for k in keys:
                res[c][k].append(float(np.nanmean(per[c][k])) if per[c][k] else np.nan)
        z0 = res[(3, "switch +0.4 s", "as recorded")]
        z1 = res[(3, "sw +0.4, opp +0.8, start +0.2", "as recorded")]
        print(f"user {u:2d}: 3 grips, clean movements  switch +0.4 s {z0['clean'][-1]:5.1f} %   + opposite +0.8, start +0.2 "
              f"{z1['clean'][-1]:5.1f} %   rest moves/min {z0['rest_ev_min'][-1]:5.2f} -> {z1['rest_ev_min'][-1]:5.2f}",
              flush=True)

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    mean = lambda x: float(np.nanmean(x))
    print(f"\nSWITCH RULES, SECOND ROUND, NinaPro DB2, {len(users)} subjects, LOSO, 1 calibration repetition, MCU fix + "
          f"gate x1.5, confirm-{GM.CONFIRM_M}, smooth control. 'none' and 'switch +0.4 s' as recorded repeat "
          f"--switch-study.")
    print("  open time = median time for opening movements to reach (the cost of 'opposite' on letting go)")
    print("  hold kept = chance the hand does not move by itself during a relaxed hold of 10 / 30 / 60 s")
    for gp in SW2_GRIPS:
        for sn, _ in SW2_SCORE:
            print(f"\n{gp} grips, {sn}")
            print(f"{'rule':>30s} {'reached':>8s} {'time':>7s} {'open time':>9s} {'lost':>6s} {'wrong':>6s} "
                  f"{'clean':>13s} {'>=80%':>6s} {'>=90%':>6s} {'<60%':>5s} {'rest moves/min':>15s} "
                  f"{'hold kept 10/30/60 s':>21s}")
            for rn, *_ in SW2_RULES:
                z = res[(gp, rn, sn)]
                cl, rt = np.array(z["clean"]), np.array(z["rest_ev_min"])
                keep = [100 * float(np.nanmean(np.exp(-rt * h / 60))) for h in SW2_HOLD_S]
                print(f"{rn:>30s} {mean(z['reached']):7.1f}% {mean(z['reach_ms']):5.0f}ms {mean(z['open_ms']):7.0f}ms "
                      f"{mean(z['lost']):5.1f}% {mean(z['wrong']):5.1f}% {mean(cl):6.1f}+/-{ci(cl):4.1f}% "
                      f"{int(np.sum(cl >= 80)):6d} {int(np.sum(cl >= 90)):6d} {int(np.sum(cl < 60)):5d} "
                      f"{mean(rt):8.2f}+/-{ci(rt):4.2f}   " + " / ".join(f"{k_:4.1f}%" for k_ in keep))
    out = dict(subjects=len(users), share=share, confirm_M=GM.CONFIRM_M,
               results={f"{gp} grips | {rn} | {sn}": {k: [mean(v_), ci(v_)] for k, v_ in res[(gp, rn, sn)].items()}
                        for gp, rn, sn in combos})
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {out_json}")


# ------------------------------------------------------------------ switch rules, third round (19 Dec 2026)
# --switch-study2 picked, for 3 grips: switch +0.4 s, opposite +0.8 s, start +0.2 s (85 % clean movements as recorded).
# Three things were left open; this run looks at them (3 grips, MCU fix + gate x1.5, smooth control):
# 1. Letting go. In NinaPro each movement is done 6 times in a row, so before a test opening movement the last
#    movement was usually opening too and the 'opposite' delay never applied. Here every movement is simulated on its
#    own, starting from rest, and an opening movement starts with the hand closed by a grip (the MCU remembers grip as
#    the last movement), so letting go pays the opposite delay. 'let-go delay' = median time from the start of an
#    opening movement until the hand starts to open; 'open time' = until it is 80 % open. 'first move' = the same for
#    all movements. (Because every movement now starts from rest, the rows can differ a little from --switch-study2.)
# 2. Why movements do not reach. For each movement that never got to 80 % of its position, the cause:
#      chip said Rest       the chip's confirmed output was mostly Rest (the squeeze stayed under the gate)
#      chip: wrong gesture  the output was mostly another gesture
#      too slow             mostly the right gesture, and the hand would have got there at full fixed speed (a weak
#                           squeeze or the 0.3 s speed build-up kept it slow)
#      held by the rules    mostly right, not too slow, and without the rules it would have got there
#      broken up            mostly right, but switching too often to get there either way
#    And full speed reached at a third of the user's median calibration gesture strength instead of half.
# 3. Holding. 'hold +X': once the hand has not moved for 1 s, any new command must last X longer before the hand
#    moves. It protects a relaxed hold; it also slows every movement started from rest (first move / time columns).
#    The NinaPro rests after a movement are only about 2.5 s long (after the 0.5 s release), so this protection
#    is on for only part of each measured rest.
SW3_RULES = (("none", 0, None, 0, None), ("sw +0.4, start +0.2", 8, None, 4, None),
             ("sw +0.4, opp +0.6, start +0.2", 8, 12, 4, None), ("sw +0.4, opp +0.8, start +0.2", 8, 16, 4, None),
             ("sw +0.4, opp +0.6, st +0.2, hold +0.4", 8, 12, 4, 8),
             ("sw +0.4, opp +0.8, st +0.2, hold +0.4", 8, 16, 4, 8),
             ("sw +0.4, opp +0.8, st +0.2, hold +0.6", 8, 16, 4, 12))
SW3_SPEED = (("full speed at 1/2 strength", 0.5), ("full speed at 1/3 strength", 1 / 3))
SW3_SCORE = (("as recorded", None), ("relax after 0.5 s", 500))
SW3_HOLD_AFTER = 20                                                # read-outs (1 s) the hand is still before 'hold'
SW3_CAUSES = ("chip said Rest", "chip: wrong gesture", "too slow", "held by the rules", "broken up")


def apply_rules3(cs, S, S_opp, S0, S_hold, last0=None, rest0=10 ** 6):
    """apply_rules2 plus 'hold': once the hand has not moved for SW3_HOLD_AFTER read-outs, a start needs S_hold
    extra read-outs. The stream starts with the hand still for rest0 read-outs and last0 as the last movement."""
    out = np.full(len(cs), GM.REST_GROUP, dtype=np.int64)
    active, last, pend, pc, idle = None, last0, None, 0, rest0
    for i, g in enumerate(cs.tolist()):
        if g not in US_ACT:
            active, pend, pc = None, None, 0
            idle += 1
            continue
        if g == active:
            out[i] = g
            pend, pc, idle = None, 0, 0
            continue
        pc = pc + 1 if g == pend else 1
        pend = g
        opp = S_opp is not None and last is not None and US_ACT[g][0] == US_ACT[last][0] and US_ACT[g][1] != US_ACT[last][1]
        if active is None:
            need = S_opp if opp else S0
            if S_hold is not None and idle - (pc - 1) >= SW3_HOLD_AFTER:   # hand still for 1 s before this command
                need = max(need, S_hold)
        else:
            need = S_opp if opp else S
        if pc > need:
            active = last = out[i] = g
            pend, pc, idle = None, 0, 0
        else:
            idle += 1
    return out


def switch_study3(D, share, out_json="switch_study3_v3.json"):
    users = sorted(D.files)
    gp = 3
    keys = ("reached", "reach_ms", "first_ms", "letgo_ms", "open_ms", "lost", "wrong", "clean", "rest_ev_min")
    combos = [(rn, vn, sn) for rn, *_ in SW3_RULES for vn, _ in SW3_SPEED for sn, _ in SW3_SCORE]
    res = {c: {k: [] for k in keys} for c in combos}
    causes = {(rn, vn): Counter() for rn, *_ in SW3_RULES for vn, _ in SW3_SPEED}
    grip, opening = _G["G1 grip"], _G["G2 opening"]
    acts = list(US_ACT)
    for u, R, segs, items in us_streams(D, share, (gp,)):
        per = {c: {k: [] for k in keys} for c in combos}
        for t, gp_, groups, cs, Rref in items:
            trials = []
            for j, (a, b, lb, rp) in enumerate(segs):
                if rp != t or lb < 0 or lb == GM.REST or GM.GROUP_OF[lb] not in groups:
                    continue
                e1 = segs[j + 1][1] if j + 1 < len(segs) and segs[j + 1][2] == GM.REST else b
                trials.append((a, b, e1, int(GM.GROUP_OF[lb])))
            if not trials:
                continue
            for rn, S, So, S0, Sh in SW3_RULES:
                cmds = []
                for a, b, e1, tg in trials:
                    c_ = cs[a:e1]
                    cm = apply_rules3(c_, S, So, S0, Sh, grip if tg == opening else None)
                    if rn == "none":
                        assert np.array_equal(cm, np.where(np.isin(c_, acts), c_, GM.REST_GROUP))
                    cmds.append(cm)
                for vn, vf in SW3_SPEED:
                    Rv = Rref * vf / 0.5                           # hand_trial reaches full speed at 0.5 x Rref
                    for sn, sms in SW3_SCORE:
                        o = {k: [] for k in ("reach", "lost", "wrong", "ev", "rmin", "tg", "first")}
                        for (a, b, e1, tg), cm in zip(trials, cmds):
                            det = {}
                            r_, lo_, w_, ev_, rm_ = hand_trial(cm, R[a:e1], 0, 0, b - a, e1 - a, tg, "smooth", Rv,
                                                               det, sms)
                            for k_, v_ in zip(("reach", "lost", "wrong", "ev", "rmin", "tg", "first"),
                                              (r_, lo_, w_, ev_, rm_, tg, det.get("first_ms"))):
                                o[k_].append(v_)
                            if sn == "as recorded" and r_ is None:
                                c_ = cs[a:b]
                                f_right, f_rest = np.mean(c_ == tg), np.mean(~np.isin(c_, acts))
                                f_wrong = 1 - f_right - f_rest
                                if f_right >= max(f_rest, f_wrong):
                                    if hand_trial(cm, R[a:e1], 0, 0, b - a, e1 - a, tg, "hold", Rv)[0] is not None:
                                        cause = "too slow"
                                    elif hand_trial(np.where(np.isin(c_, acts), c_, GM.REST_GROUP), R[a:b], 0, 0,
                                                    b - a, b - a, tg, "smooth", Rv)[0] is not None:
                                        cause = "held by the rules"
                                    else:
                                        cause = "broken up"
                                else:
                                    cause = "chip said Rest" if f_rest >= f_wrong else "chip: wrong gesture"
                                causes[(rn, vn)][cause] += 1
                            if sn == "as recorded":
                                causes[(rn, vn)]["movements"] += 1
                        rd = [r_ is not None for r_ in o["reach"]]
                        pr = per[(rn, vn, sn)]
                        med = lambda v: float(np.median(v)) if len(v) else np.nan
                        pr["reached"].append(100 * np.mean(rd))
                        pr["reach_ms"].append(med([r_ for r_ in o["reach"] if r_ is not None]))
                        pr["first_ms"].append(med([f_ for f_ in o["first"] if f_ is not None]))
                        pr["letgo_ms"].append(med([f_ for f_, tg in zip(o["first"], o["tg"])
                                                   if f_ is not None and tg == opening]))
                        pr["open_ms"].append(med([r_ for r_, tg in zip(o["reach"], o["tg"])
                                                  if r_ is not None and tg == opening]))
                        pr["lost"].append(100 * np.mean([lo_ for lo_, r_ in zip(o["lost"], rd) if r_]) if any(rd)
                                          else np.nan)
                        pr["wrong"].append(100 * np.mean(np.array(o["wrong"]) >= US_MOVE))
                        pr["clean"].append(100 * np.mean([r_ and not lo_ and w_ < US_MOVE for r_, lo_, w_ in
                                                          zip(rd, o["lost"], o["wrong"])]))
                        pr["rest_ev_min"].append(sum(o["ev"]) / sum(o["rmin"]) if sum(o["rmin"]) else np.nan)
        for c in combos:
            for k in keys:
                res[c][k].append(float(np.nanmean(per[c][k])) if per[c][k] else np.nan)
        z0 = res[("sw +0.4, opp +0.8, start +0.2", SW3_SPEED[0][0], "as recorded")]
        z1 = res[("sw +0.4, opp +0.8, st +0.2, hold +0.4", SW3_SPEED[0][0], "as recorded")]
        print(f"user {u:2d}: 3 grips, clean movements  sw/opp/start {z0['clean'][-1]:5.1f} %   + hold +0.4 "
              f"{z1['clean'][-1]:5.1f} %   rest moves/min {z0['rest_ev_min'][-1]:5.2f} -> {z1['rest_ev_min'][-1]:5.2f}   "
              f"let-go delay {z0['letgo_ms'][-1]:5.0f} ms", flush=True)

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    mean = lambda x: float(np.nanmean(x))
    print(f"\nSWITCH RULES, THIRD ROUND, NinaPro DB2, {len(users)} subjects, LOSO, 1 calibration repetition, 3 grips, "
          f"MCU fix + gate x1.5, confirm-{GM.CONFIRM_M}, smooth control. Every movement starts from rest; opening "
          f"movements start from a hand closed by a grip.")
    print("  first move / let-go delay = median time from the movement start until the right part starts to move "
          "(all movements / opening movements)")
    print("  time / open time = median time until 80 % of the position (all movements / opening movements)")
    print("  hold kept = chance the hand does not move by itself during a relaxed hold of 10 / 30 / 60 s")
    for vn, _ in SW3_SPEED:
        for sn, _ in SW3_SCORE:
            print(f"\n{vn}, {sn}")
            print(f"{'rule':>38s} {'reached':>8s} {'first move':>10s} {'time':>7s} {'let-go delay':>12s} "
                  f"{'open time':>9s} {'lost':>6s} {'wrong':>6s} {'clean':>13s} {'>=80%':>6s} {'>=90%':>6s} "
                  f"{'<60%':>5s} {'rest moves/min':>15s} {'hold kept 10/30/60 s':>21s}")
            for rn, *_ in SW3_RULES:
                z = res[(rn, vn, sn)]
                cl, rt = np.array(z["clean"]), np.array(z["rest_ev_min"])
                keep = [100 * float(np.nanmean(np.exp(-rt * h / 60))) for h in SW2_HOLD_S]
                print(f"{rn:>38s} {mean(z['reached']):7.1f}% {mean(z['first_ms']):8.0f}ms {mean(z['reach_ms']):5.0f}ms "
                      f"{mean(z['letgo_ms']):10.0f}ms {mean(z['open_ms']):7.0f}ms {mean(z['lost']):5.1f}% "
                      f"{mean(z['wrong']):5.1f}% {mean(cl):6.1f}+/-{ci(cl):4.1f}% {int(np.sum(cl >= 80)):6d} "
                      f"{int(np.sum(cl >= 90)):6d} {int(np.sum(cl < 60)):5d} {mean(rt):8.2f}+/-{ci(rt):4.2f}   "
                      + " / ".join(f"{k_:4.1f}%" for k_ in keep))
    print("\nWHY MOVEMENTS DID NOT REACH (as recorded; % of all movements)")
    print(f"{'rule':>38s} {'speed':>27s} {'not reached':>11s} " + " ".join(f"{c:>19s}" for c in SW3_CAUSES))
    for rn, *_ in SW3_RULES:
        for vn, _ in SW3_SPEED:
            cc = causes[(rn, vn)]
            nm = max(cc["movements"], 1)
            print(f"{rn:>38s} {vn:>27s} {100 * sum(cc[c] for c in SW3_CAUSES) / nm:10.1f}% " +
                  " ".join(f"{100 * cc[c] / nm:18.1f}%" for c in SW3_CAUSES))
    out = dict(subjects=len(users), share=share, confirm_M=GM.CONFIRM_M, grips=gp,
               results={f"{rn} | {vn} | {sn}": {k: [mean(v_), ci(v_)] for k, v_ in res[(rn, vn, sn)].items()}
                        for rn, vn, sn in combos},
               not_reached={f"{rn} | {vn}": dict(causes[(rn, vn)]) for rn, *_ in SW3_RULES for vn, _ in SW3_SPEED})
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {out_json}")


# ------------------------------------------------------------------ the chip's own hand command (D22)
# The hand command is now made on the chip (emg_head_decide steps 6-8, register 0x7E4) and the MCU only
# calibrates (product_calibration). This run drives the simulated hand with the chip's outputs exactly:
# golden_model.CommandState (checked against the RTL by test_head_decide.py) on the confirmed group and the strength
# sum of every read-out, over the whole recording (the chip does not restart at each movement); the hand moves at
# cmd_speed / 255 of full speed. Next to it, the float simulation of --switch-study3 for the same rule
# (switch +0.4 s, start +0.2 s, smooth control at 1/2 strength, rules restarted at each movement): the number
# reported so far (83.0 % clean movements as recorded on NinaPro).
CC_ROWS = ("float model (--switch-study3)", "chip (cmd_group, cmd_speed)")


def chip_control(D, share, out_json="chip_control_v3.json"):
    users = sorted(D.files)
    keys = ("reached", "reach_ms", "first_ms", "letgo_ms", "lost", "wrong", "clean", "rest_ev_min", "speed")
    res = {r: {k: [] for k in keys} for r in CC_ROWS}
    grip, opening = _G["G1 grip"], _G["G2 opening"]
    acts = list(US_ACT)
    picks, shifts = Counter(), Counter()
    for u in users:
        f = Fold(D, u)
        F, R, wl, wr = f.W[u]
        ends = (np.arange(F.shape[0]) + 1) * B - 1
        segs = segments(D.lab[u][ends], D.rep[u][ends])
        n = len(f.reps)
        per = {r: {k: [] for k in keys} for r in CC_ROWS}
        for i in range(n):
            t, cal = f.reps[i], [f.reps[(i + 2) % n]]
            pc = product_calibration(f, cal, share)
            picks[pc["wshift"]] += 1
            shifts[pc["spd_sh"]] += 1
            q = GM.requant(F, pc["mu"], pc["k"]).astype(np.int64)
            cs = confirm_fast(GM.GROUP_OF[np.where(R < pc["t_rest"], GM.REST, GM.processor_predict(pc["mq"], q, None))],
                              GM.CONFIRM_M)
            st = GM.CommandState(GM.CMD_START, GM.CMD_SWITCH, pc["spd_sh"], GM.SPD_STEP)
            cmd, spd = np.array([st.step(g, r) for g, r in zip(cs.tolist(), R.tolist())], np.int64).T
            assert np.array_equal(cmd, apply_rules(cs, GM.CMD_SWITCH, None, GM.CMD_START)), "chip command != MCU rule"
            trials = []
            for j, (a, b, lb, rp) in enumerate(segs):
                if rp != t or lb < 0 or lb == GM.REST or GM.GROUP_OF[lb] not in pc["groups"]:
                    continue
                e1 = segs[j + 1][1] if j + 1 < len(segs) and segs[j + 1][2] == GM.REST else b
                trials.append((a, b, e1, int(GM.GROUP_OF[lb])))
            if not trials:
                continue
            for rn in CC_ROWS:
                o = {k: [] for k in ("reach", "lost", "wrong", "ev", "rmin", "tg", "first")}
                for a, b, e1, tg in trials:
                    det = {}
                    if rn == CC_ROWS[0]:
                        cm = apply_rules3(cs[a:e1], GM.CMD_SWITCH, None, GM.CMD_START, None,
                                          grip if tg == opening else None)
                        out = hand_trial(cm, R[a:e1], 0, 0, b - a, e1 - a, tg, "smooth", pc["Rref"], det)
                    else:
                        out = hand_trial(cmd[a:e1], spd[a:e1], 0, 0, b - a, e1 - a, tg, "chip", None, det)
                    for k_, v_ in zip(("reach", "lost", "wrong", "ev", "rmin", "tg", "first"),
                                      out + (tg, det.get("first_ms"))):
                        o[k_].append(v_)
                rd = [r_ is not None for r_ in o["reach"]]
                pr = per[rn]
                med = lambda v: float(np.median(v)) if len(v) else np.nan
                pr["reached"].append(100 * np.mean(rd))
                pr["reach_ms"].append(med([r_ for r_ in o["reach"] if r_ is not None]))
                pr["first_ms"].append(med([f_ for f_ in o["first"] if f_ is not None]))
                pr["letgo_ms"].append(med([f_ for f_, tg in zip(o["first"], o["tg"]) if f_ is not None and tg == opening]))
                pr["lost"].append(100 * np.mean([lo_ for lo_, r_ in zip(o["lost"], rd) if r_]) if any(rd) else np.nan)
                pr["wrong"].append(100 * np.mean(np.array(o["wrong"]) >= US_MOVE))
                pr["clean"].append(100 * np.mean([r_ and not lo_ and w_ < US_MOVE for r_, lo_, w_ in
                                                  zip(rd, o["lost"], o["wrong"])]))
                pr["rest_ev_min"].append(sum(o["ev"]) / sum(o["rmin"]) if sum(o["rmin"]) else np.nan)
                on = np.concatenate([spd[a:b][cmd[a:b] == tg] for a, b, e1, tg in trials])
                if rn == CC_ROWS[1]:
                    pr["speed"].append(100 * float(np.mean(on)) / 255 if len(on) else np.nan)
        for rn in CC_ROWS:
            for k in keys:
                res[rn][k].append(float(np.nanmean(per[rn][k])) if per[rn][k] else np.nan)
        z0, z1 = res[CC_ROWS[0]], res[CC_ROWS[1]]
        print(f"user {u:2d}: 3 grips, clean movements  float {z0['clean'][-1]:5.1f} %   chip {z1['clean'][-1]:5.1f} %   "
              f"rest moves/min {z0['rest_ev_min'][-1]:5.2f} -> {z1['rest_ev_min'][-1]:5.2f}", flush=True)

    ci = lambda x: float(1.96 * np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))) if len(x) > 1 else 0.0
    mean = lambda x: float(np.nanmean(x))
    print(f"\nHAND COMMAND ON THE CHIP (D22), NinaPro DB2, {len(users)} subjects, LOSO, 1 calibration repetition, "
          f"{PC_GROUPS} grips, product calibration (MCU), confirm-{GM.CONFIRM_M}, switch +0.4 s, start +0.2 s, "
          f"ramp 0.3 s, full speed at about 1/2 of the median calibration gesture strength. As recorded.")
    print(f"{'':>31s} {'reached':>8s} {'first move':>10s} {'time':>7s} {'let-go delay':>12s} {'lost':>6s} "
          f"{'wrong':>6s} {'clean':>13s} {'>=80%':>6s} {'>=90%':>6s} {'<60%':>5s} {'rest moves/min':>15s} "
          f"{'hold kept 10/30/60 s':>21s} {'mean speed':>10s}")
    for rn in CC_ROWS:
        z = res[rn]
        cl, rt = np.array(z["clean"]), np.array(z["rest_ev_min"])
        keep = [100 * float(np.nanmean(np.exp(-rt * h / 60))) for h in SW2_HOLD_S]
        sp = f"{mean(z['speed']):9.0f}%" if rn == CC_ROWS[1] else f"{'-':>10s}"
        print(f"{rn:>31s} {mean(z['reached']):7.1f}% {mean(z['first_ms']):8.0f}ms {mean(z['reach_ms']):5.0f}ms "
              f"{mean(z['letgo_ms']):10.0f}ms {mean(z['lost']):5.1f}% {mean(z['wrong']):5.1f}% "
              f"{mean(cl):6.1f}+/-{ci(cl):4.1f}% {int(np.sum(cl >= 80)):6d} {int(np.sum(cl >= 90)):6d} "
              f"{int(np.sum(cl < 60)):5d} {mean(rt):8.2f}+/-{ci(rt):4.2f}   " + " / ".join(f"{k_:4.1f}%" for k_ in keep)
              + " " + sp)
    tot = sum(picks.values())
    print("weight shift picked by the MCU: " + ", ".join(f"{k} {100 * v / tot:.0f} %" for k, v in picks.most_common()))
    print("speed shift (0x7E4): " + ", ".join(f"{k}: {v}" for k, v in sorted(shifts.items())))
    print("mean speed = average cmd_speed / 255 while the right part is commanded during the movement")
    out = dict(subjects=len(users), share=share, confirm_M=GM.CONFIRM_M, grips=PC_GROUPS,
               results={rn: {k: [mean(v_), ci(v_)] for k, v_ in res[rn].items() if rn == CC_ROWS[1] or k != "speed"}
                        for rn in CC_ROWS},
               weight_shift=dict(picks), speed_shift={str(k): v for k, v in shifts.items()})
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {out_json}")


# ------------------------------------------------------------------ the simulation case
def case(D, user, test_rep, share, out_dir, gate="team"):
    f = Fold(D, user)
    assert test_rep in f.reps, f"subject {user} has repetitions {f.reps}"
    cal = [f.reps[(f.reps.index(test_rep) + 1) % len(f.reps)]]
    m = f.calibrated(cal, share, gate)
    acc_c, grp_c = f.acc(m, [test_rep])
    acc_0, grp_0 = f.acc(f.general(), [test_rep])
    print(f"subject {user}, test repetition {test_rep}, calibration repetition {cal}, share {share}, gate rule "
          f"{gate} (T_REST {m['t_rest']}), filter shift "
          f"{m['shift']}: whole test repetition {acc_c:.1f} % (groups {grp_c:.1f} %); without calibration "
          f"{acc_0:.1f} % (groups {grp_0:.1f} %)")
    # the slice: 0.5 s warm-up rest, then for every gesture 0.5 s rest + its first 1.5 s
    codes, lab, rep = load_session(D.files[user])
    pieces, plab = [], []
    rest = np.flatnonzero((lab == GM.REST) & (rep == test_rep))
    assert len(rest) >= 500, "no rest in the test repetition"
    pieces.append(codes[rest[:500]]); plab.append(lab[rest[:500]])
    for db2, name in DB2_TO_LABEL.items():
        if db2 == 0:
            continue
        idx = np.flatnonzero((lab == LAB[db2]) & (rep == test_rep))
        assert len(idx) >= 1500, f"{name}: only {len(idx)} samples in repetition {test_rep}"
        s0 = idx[0]
        pieces.append(codes[s0 - 500:s0 + 1500]); plab.append(lab[s0 - 500:s0 + 1500])
    codes_s, lab_s = np.vstack(pieces), np.concatenate(plab)
    Wq, bq, e, cls = m["mq"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fn = out / f"ninapro_s{user}_r{test_rep}.npz"
    np.savez_compressed(fn, codes=codes_s.astype(np.int32), labels=lab_s.astype(np.int16), mu=m["mu"], k=m["k"],
                        filt_shift=m["shift"], t_rest=m["t_rest"], Wq=Wq, bq=bq, e=e, cls=cls,
                        subject=user, test_rep=test_rep, cal_reps=np.array(cal), share=share, gate=gate,
                        acc_whole_rep=acc_c, grp_whole_rep=grp_c, acc_whole_rep_nocal=acc_0,
                        grp_whole_rep_nocal=grp_0)
    print(f"saved {fn}: {len(codes_s) / 1000:.1f} s of EMG ({len(codes_s) // B} read-outs), 12 electrodes, "
          f"K = {len(cls)} class rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default="v3cache")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--test", type=int)
    ap.add_argument("--rep", type=int, default=3)
    ap.add_argument("--share", type=float, default=None)
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--rest", action="store_true")
    ap.add_argument("--window-study", action="store_true",
                    help="every window / step of WINDOW_CONFIGS with confirm-M and majority votes (long; resumable)")
    ap.add_argument("--study-json", default="window_study_v3.json", help="where --window-study keeps its results")
    ap.add_argument("--confirm-sweep", action="store_true",
                    help="with --rest: confirm-M for M = 1, 2, 3, 4, 6 (latency, false activation, switches per second)")
    ap.add_argument("--cal-study", action="store_true",
                    help="calibration with 0, 1, 2, 3 repetitions on the same test repetitions + the error map "
                         "by distance to the nearest label change (saves cal_study_v3.json)")
    ap.add_argument("--cal-k", default="0,1,2,3", help="with --cal-study: the numbers of calibration repetitions")
    ap.add_argument("--rest-fix", action="store_true",
                    help="who says Rest, the two-level strength gate (idea 3) and low-confidence rejection (idea 4); "
                         "saves rest_fix_v3.json")
    ap.add_argument("--clf-study", action="store_true",
                    help="what limits the classifier: INT8 vs float LDA, two-stage, stronger adaptation, small "
                         "network (saves clf_study_v3.json)")
    ap.add_argument("--quant-feat", action="store_true",
                    help="recovering the INT8 weight loss on the MCU, wider weights, and the headroom of better "
                         "features (saves quant_feat_v3.json)")
    ap.add_argument("--user-sim", action="store_true",
                    help="what the user would feel: a hand model driven by the confirmed output, 6/4/3/2 grips, "
                         "relax / hold / smooth control (saves user_sim_v3.json)")
    ap.add_argument("--switch-study", action="store_true",
                    help="when the wrong motion of --user-sim happens, and MCU switch rules (switch delay, lock until "
                         "Rest, start delay) on the hand model (saves switch_study_v3.json)")
    ap.add_argument("--switch-study2", action="store_true",
                    help="second round of MCU switch rules: longer switch delays, a longer delay for the opposite "
                         "direction, start delay; scored as recorded and with the user relaxing after reaching "
                         "(saves switch_study2_v3.json)")
    ap.add_argument("--switch-study3", action="store_true",
                    help="third round for 3 grips: the cost of letting go, why movements do not reach, full speed at "
                         "a lower strength, hold protection after 1 s of Rest (saves switch_study3_v3.json)")
    ap.add_argument("--chip-control", action="store_true",
                    help="the hand driven by the chip's own command and speed (D22), 3 grips, product calibration")
    ap.add_argument("--gate", default=None, help="T_REST rule for --test (default: team, decision D17)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "cases"))
    a = ap.parse_args()
    D = Data(a.data, a.cache)
    if a.summary:
        summary(D)
    share = a.share
    if share is None:
        js = Path("summary_v3.json")
        share = json.loads(js.read_text())["share"] if js.exists() else 0.8
        print(f"share {share} ({'from summary_v3.json' if js.exists() else 'default; run --summary to choose it'})")
    if a.gates:
        gates(D, share)
    if a.rest:
        rest_study(D, share, a.confirm_sweep)
    if a.window_study:
        window_study(D, share, a.study_json)
    if a.cal_study:
        cal_study(D, tuple(int(k) for k in a.cal_k.split(",")))
    if a.rest_fix:
        rest_fix(D, share)
    if a.clf_study:
        clf_study(D, share)
    if a.quant_feat:
        quant_feat_study(D, share)
    if a.user_sim:
        user_sim(D, share)
    if a.switch_study:
        switch_study(D, share)
    if a.switch_study2:
        switch_study2(D, share)
    if a.switch_study3:
        switch_study3(D, share)
    if a.chip_control:
        chip_control(D, share)
    if a.test is not None:
        gate = a.gate or "team"                      # D17 (DESIGN.md): the team's rule, gate on
        print(f"gate rule {gate}" + ("" if a.gate else " (D17 default)"))
        case(D, a.test, a.rep, share, a.out, gate)


if __name__ == "__main__":
    main()
