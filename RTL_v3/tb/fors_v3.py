"""
fors_v3.py - FORS-EMG (the team's main dataset) through the v3 chip's arithmetic, and a simulation case
(Phase 4, 7 Dec 2026). Only golden_model.py functions are used (the "target" design: 1 kHz, filter on,
banks of 50, windows of 3 banks, 24-bit mu', signed k, INT8 rows with per-row scales).

Data: archive/FORS-EMG Dataset/FORS-EMG Dataset/FORS-EMG/Subject<i>/<pronation|rest|supination>/
<Gesture>-<trial>.mat, 'value' 8 x 8000 at 985 Hz, 19 subjects, 12 gestures, 5 trials, 3 forearm
orientations (3,420 recordings). No Rest recordings: the model has 12 rows (no Rest row) and the
strength gate is off (T_REST = 0); Rest was studied by the team on GRABMyo / Effort / TMR (slides) and on
NinaPro DB2 here (D17).
ASSUMPTION: the recordings are in millivolts (RMS 0.06-0.14, typical surface EMG; the dataset says only
"physical units"). The scale matters little: the filter output shift is calibrated on the data.

Chip path per recording (golden_model "target"): 985 Hz -> 1 kHz (resample_poly 200:197) -> 24-bit
ADS1299 codes (gain 24) -> top 16 bits -> 5-biquad filter (from reset, first-sample start) -> output
shift -> INT8 -> features -> windows; read-outs from the warm-up on (r >= 10) are used.

Protocol (the team's, slides "Testing on a new person" and "How much does a short calibration help"):
leave one subject out (19 folds); the 5 trials rotate: test t, tuning t+1, calibration t+2 (all 12
gestures x 3 orientations of that trial: 36 recordings of 8.1 s, about 4.9 min of EMG; with
--cal-orient only the 12 recordings of one orientation, about 1.6 min); method C as for NinaPro: every person
re-centred on their own mu', one k, golden_model.blend of the class summaries, LDA, quantize_rows; the
share chosen on the tuning trials. Reported: gesture accuracy (12) and group accuracy (6 groups), no
calibration vs method C, and the group accuracy at the CONFIRMED output (confirm-4) once the first
decision is out.

    python3 tb/fors_v3.py --summary                 the table (about 5-10 min)
    python3 tb/fors_v3.py --summary --cal-orient rest   the same with a short calibration: one orientation
                                                    of the calibration trial (12 recordings, ~1.6 min)
    python3 tb/fors_v3.py --case 6 --trial 1        a simulation case: subject 6, trial 1, orientation
                                                    'rest', 2 s of each of the 12 gestures + 0.5 s warm-up
                                                    -> tb/cases/fors_s6_t1.npz (same format as the
                                                    NinaPro cases: tb/test_chip_ninapro.py runs it)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_model as GM                                       # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "archive" / "FORS-EMG Dataset" / "FORS-EMG Dataset" / "FORS-EMG"
CFG = GM.make_config("target")
CFG_FEAT = GM.make_config("target", dead_rule="none")
WARM = CFG.warmup                                                 # read-outs dropped at the start of a recording
DESIGN = GM.design_filter(CFG)
C = 8
FILES = {"Hand_Close": "Hand Close", "Hand_Open": "Hand Open", "Index": "Index", "Index_Little": "Index Little",
         "Peace": "Peace", "Radial_Deviation": "Radial Deviation", "Right_Angle": "Right Angle",
         "Thumb_Little": "Thumb Little", "Thumb_UP": "Thumb Up", "Ulner_Deviation": "Ulnar Deviation",
         "Wrist_Extension": "Wrist Extension", "Wrist_Flexion": "Wrist Flexion"}
ORIENT = ("pronation", "rest", "supination")
SHARES = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)
SHIFT_PCT = 99.99
MV = 1e-3                                                         # the recordings are in mV (assumption)


def load():
    """All recordings: codes (R, T, 8) at 1 kHz and their (subject, orientation, label, trial)."""
    codes, meta = [], []
    for sdir in sorted(ROOT.glob("Subject*"), key=lambda p: int(p.name[7:])):
        sid = int(sdir.name[7:])
        dirs = {d.name.lower(): d for d in sdir.iterdir() if d.is_dir()}       # 'rest' or 'Rest' (both occur)
        for o in ORIENT:
            files = {f.name.lower(): f for f in dirs[o].glob("*.mat")}
            for fn, name in FILES.items():
                for t in range(1, 6):
                    m = sio.loadmat(files[f"{fn}-{t}.mat".lower()])
                    v = m["value"].astype(np.float64)
                    v = v.T if v.shape[0] == 8 else v
                    v = resample_poly(v * MV, 200, 197, axis=0)                 # 985 Hz -> 1 kHz
                    codes.append(GM.volts_to_codes(v, CFG))
                    meta.append((sid, ORIENT.index(o), GM.LABELS.index(name), t))
    n = min(len(c) for c in codes)
    return np.stack([c[:n] for c in codes]), np.array(meta)


def front_end(codes, batch=400):
    """The chip's filter on every recording (from reset): y (R, T, 8) int32."""
    R, T, _ = codes.shape
    y = np.empty((R, T, C), np.int32)
    for a in range(0, R, batch):
        b = min(R, a + batch)
        x16 = GM.code_to_filter_input(codes[a:b], CFG).transpose(1, 0, 2).reshape(T, (b - a) * C)
        y[a:b] = GM.filter_wide(x16, DESIGN).reshape(T, b - a, C).transpose(1, 0, 2)
        print(f"  filter: {b} of {R} recordings", flush=True)
    return y


def windows(y, shift, batch=300):
    """Window sums F (R, nb, 40) and strength sums (R, nb) for read-outs r >= warm-up (in batches of
    recordings, to keep the memory small)."""
    Fs, Rs = [], []
    for a in range(0, len(y), batch):
        x8 = GM.filter_out_int8(y[a:a + batch].astype(np.int64), shift, DESIGN.S).transpose(1, 0, 2)
        f = GM.chip_features(x8, CFG_FEAT)
        Fs.append(GM.window_matrix(f["win"]).transpose(1, 0, 2)[:, WARM:])
        Rs.append(f["rest_sum"].T[:, WARM:])
    return np.concatenate(Fs), np.concatenate(Rs)


def centre(F, y):
    return np.round(np.mean([F[y == c].mean(0) for c in np.unique(y)], axis=0)).astype(np.int64)


def k_rule(dev):
    return np.clip(np.ceil(np.log2(np.maximum(dev, 1) / GM.INT8_MAX)).astype(np.int64), CFG.k_min, CFG.k_max)


def fit(stats):
    return GM.quantize_rows(GM.lda(*stats), 1.0)


class Data:
    def __init__(self, cache):
        cache = Path(cache)
        if cache.exists():
            z = np.load(cache)
            self.y, self.meta = z["y"], z["meta"]
        else:
            codes, self.meta = load()
            print(f"loaded {len(self.meta)} recordings, {codes.shape[1] / 1000:.1f} s each at 1 kHz; codes "
                  f"range {codes.min()} .. {codes.max()}", flush=True)
            self.y = front_end(codes)
            np.savez(cache, y=self.y, meta=self.meta)
        self.sid, self.ori, self.lab, self.trial = self.meta.T
        self.subjects = sorted(set(self.sid.tolist()))
        self.ymax = {s: float(np.percentile(np.abs(self.y[self.sid == s][:, 2000:]), SHIFT_PCT)) for s in self.subjects}
        self._w = {}

    def shift_for(self, sids):
        return GM.choose_filter_shift(max(self.ymax[s] for s in sids), DESIGN.S, CFG.filt_out_shift_max)

    def win(self, shift):
        if shift not in self._w:
            self._w[shift] = windows(self.y, shift)
        return self._w[shift]


def flat(F, lab, sel):
    """Rows of the selected recordings: features (n, 40) and labels (n,)."""
    Fs = F[sel]
    return Fs.reshape(-1, Fs.shape[-1]), np.repeat(lab[sel], Fs.shape[1])


class Fold:
    def __init__(self, D, user):
        self.D, self.user = D, user
        self.tr = [s for s in D.subjects if s != user]
        self.shift = D.shift_for(self.tr)
        self.F, _ = D.win(self.shift)
        cen, dev, self.gen = {}, [], None
        for s in self.tr:
            X, y = flat(self.F, D.lab, D.sid == s)
            cen[s] = centre(X, y)
            dev.append(np.abs(X - cen[s]).max(0))
        self.k = k_rule(np.max(dev, axis=0))
        for s in self.tr:
            X, y = flat(self.F, D.lab, D.sid == s)
            st = GM.class_stats(GM.requant(X, cen[s], self.k), y)
            self.gen = st if self.gen is None else tuple(a + b for a, b in zip(self.gen, st))
        Xa, ya = flat(self.F, D.lab, D.sid != user)
        self.mu0, self.k0 = GM.calibrate_requant(Xa, CFG)
        self.mq0 = fit(GM.class_stats(GM.requant(Xa, self.mu0, self.k0), ya))

    def calibrated(self, cal_trial, share, orient=None):
        sel = (self.D.sid == self.user) & (self.D.trial == cal_trial)
        if orient is not None:                                  # a short calibration: one orientation only
            sel &= self.D.ori == ORIENT.index(orient)
        X, y = flat(self.F, self.D.lab, sel)
        mu = centre(X, y)
        stats = self.gen if share == 0 else GM.blend(self.gen, GM.class_stats(GM.requant(X, mu, self.k), y), share)
        return dict(mq=fit(stats), mu=mu, k=self.k, shift=self.shift)

    def general(self):
        return dict(mq=self.mq0, mu=self.mu0, k=self.k0, shift=self.shift)

    def scores(self, m, trial):
        """Per recording of this trial: decisions (n_rec, nb) and labels (n_rec,)."""
        sel = (self.D.sid == self.user) & (self.D.trial == trial)
        Fs = self.F[sel]
        p = GM.processor_predict(m["mq"], GM.requant(Fs.reshape(-1, Fs.shape[-1]), m["mu"], m["k"]), None)
        return p.reshape(Fs.shape[0], Fs.shape[1]), self.D.lab[sel]


def metrics(p, lab):
    """Gesture and group accuracy per window, and group accuracy at the confirmed output (confirm-4)."""
    y = np.repeat(lab[:, None], p.shape[1], 1)
    acc = 100 * np.mean(p == y)
    grp = 100 * np.mean(GM.GROUP_OF[p] == GM.GROUP_OF[y])
    conf = []
    for row, l in zip(p, lab):
        cs = GM.ConfirmState(GM.CONFIRM_M)
        c = np.array([cs.step(int(GM.GROUP_OF[v])) for v in row])
        out = c[c != GM.GROUP_NONE]
        conf.append(np.mean(out == GM.GROUP_OF[l]) if len(out) else 0.0)
    return acc, grp, 100 * np.mean(conf)


def summary(D, orient=None):
    keys = ("acc", "grp", "conf")
    base = {k: [] for k in keys}
    val = {s: [] for s in SHARES}
    test = {s: {k: [] for k in keys} for s in SHARES}
    for u in D.subjects:
        f = Fold(D, u)
        b_u = {k: [] for k in keys}
        v_u = {s: [] for s in SHARES}
        t_u = {s: {k: [] for k in keys} for s in SHARES}
        for t in range(1, 6):
            v, cal = t % 5 + 1, (t + 1) % 5 + 1
            for k_, x in zip(keys, metrics(*f.scores(f.general(), t))):
                b_u[k_].append(x)
            for s in SHARES:
                m = f.calibrated(cal, s, orient)
                v_u[s].append(metrics(*f.scores(m, v))[0])
                for k_, x in zip(keys, metrics(*f.scores(m, t))):
                    t_u[s][k_].append(x)
        for k_ in keys:
            base[k_].append(np.mean(b_u[k_]))
        for s in SHARES:
            val[s].append(np.mean(v_u[s]))
            for k_ in keys:
                test[s][k_].append(np.mean(t_u[s][k_]))
        print(f"subject {u:2d} (filter shift {f.shift}): no calibration {base['acc'][-1]:5.1f} % (groups "
              f"{base['grp'][-1]:5.1f} %)   method C: " + "  ".join(f"s={s:.1f} {test[s]['acc'][-1]:5.1f}" for s in SHARES),
              flush=True)
    best = max(SHARES, key=lambda s: np.mean(val[s]))
    ci = lambda x: 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))
    a, b = test[best], base
    print(f"\nshare chosen on the tuning trials: {best}")
    print(f"{len(D.subjects)} subjects (leave one out), 12 gestures, 3 orientations, the v3 chip's arithmetic:")
    print(f"{'':28s}{'gestures (12)':>18s}{'groups (6)':>18s}{'groups, confirmed':>20s}")
    cal_name = "method C, 1 trial" if orient is None else f"method C, 1 trial, {orient} only"
    for name, z in (("no calibration", b), (cal_name, a)):
        print(f"{name:28s}" + "".join(f"{np.mean(z[k_]):10.2f} % +/-{ci(z[k_]):4.2f}" for k_ in keys))
    gain = np.array(a["grp"]) - np.array(b["grp"])
    print(f"group gain {gain.mean():+.2f} points, {int((gain > 0).sum())} of {len(gain)} subjects improve; "
          f"team's slides (LDA, groups): 71.5 % -> 91.9 %")
    out = dict(share=best, subjects=len(D.subjects), cal_orient=orient or "all",
               cal_minutes=round((12 if orient else 36) * 8000 / 985 / 60, 2),
               no_calibration={k_: [float(np.mean(b[k_])), float(ci(b[k_]))] for k_ in keys},
               method_c={k_: [float(np.mean(a[k_])), float(ci(a[k_]))] for k_ in keys})
    name = "fors_summary_v3.json" if orient is None else f"fors_summary_v3_{orient}.json"
    Path(Path(__file__).resolve().parent / name).write_text(json.dumps(out, indent=1))
    print(f"saved tb/{name}")


# ------------------------------------------------------------------ window study (13 Dec 2026)
# The same (window, step) settings and post-processing as make_case_v3.py --window-study, on FORS-EMG. Each
# recording is one held gesture (no movement onset), so this measures accuracy and steadiness, not latency.
def fors_window_study(D, share, out_json):
    import make_case_v3 as NC
    global CFG_FEAT, WARM
    out_json = Path(out_json)
    res = json.loads(out_json.read_text()) if out_json.exists() else {}
    for Bv, Nv in NC.WINDOW_CONFIGS:
        wkey = f"{Bv * Nv}/{Bv}"
        if wkey in res:
            continue
        CFG_FEAT = GM.make_config("target", dead_rule="none", bank_len=Bv, n_banks=Nv)
        WARM = max(Nv - 1, int(np.ceil(500 / Bv)))                     # 0.5 s, and every bank filled
        rel = int(round(500 / Bv))                                     # steadiness measured from 0.5 s in
        D._w = {}
        keys = ("acc", "grp", "conf", "switches")
        acc = {f"{kd}{k}": {m: [] for m in keys} for kd, k in NC.POST}
        for u in D.subjects:
            f = Fold(D, u)
            per = {pk: {m: [] for m in keys} for pk in acc}
            for t in range(1, 6):
                m = f.calibrated((t + 1) % 5 + 1, share)
                p, lab = f.scores(m, t)                                # (recordings, read-outs)
                y = np.repeat(lab[:, None], p.shape[1], 1)
                g, gy = GM.GROUP_OF[p], GM.GROUP_OF[y]
                for kd, k in NC.POST:
                    conf, n_sw, t_held = [], 0, 0.0
                    for row, l in zip(g, lab):
                        c = NC.post_process(row, kd, k)
                        out = c[c != GM.GROUP_NONE]
                        conf.append(np.mean(out == GM.GROUP_OF[l]) if len(out) else 0.0)
                        h = c[rel:]
                        n_sw += int(np.sum(h[1:] != h[:-1]))
                        t_held += len(h) * Bv / 1000
                    pk = f"{kd}{k}"
                    per[pk]["acc"].append(100 * np.mean(p == y))
                    per[pk]["grp"].append(100 * np.mean(g == gy))
                    per[pk]["conf"].append(100 * np.mean(conf))
                    per[pk]["switches"].append(n_sw / t_held)
            for pk in acc:
                for mk in keys:
                    acc[pk][mk].append(float(np.mean(per[pk][mk])))
            print(f"window {wkey} subject {u:2d}: groups {acc['M4']['grp'][-1]:5.1f} %, confirmed (M4) "
                  f"{acc['M4']['conf'][-1]:5.1f} %", flush=True)
        ci = lambda x: float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x)))
        res[wkey] = {pk: {mk: [float(np.mean(v)), ci(v)] for mk, v in d.items()} for pk, d in acc.items()}
        res[wkey]["_cfg"] = dict(B=Bv, N=Nv)
        out_json.write_text(json.dumps(res, indent=1))
    print(f"\nWINDOW STUDY, FORS-EMG, {len(D.subjects)} subjects, LOSO, 12 gestures, 3 orientations, method C "
          f"(1 trial, share {share}); each recording one held gesture")
    print(f"{'window/step':>11s} {'post':>6s} {'gestures':>9s} {'groups':>7s} {'confirmed':>10s} {'switch/s':>9s} {'ctrl delay':>10s}")
    for wkey, d in res.items():
        cfg = d["_cfg"]
        for pk, z in d.items():
            if pk.startswith("_"):
                continue
            kd, k = ("M", int(pk[1:])) if pk.startswith("M") else ("vote", int(pk[4:]))
            print(f"{wkey:>11s} {pk:>6s} {z['acc'][0]:8.1f}% {z['grp'][0]:6.1f}% {z['conf'][0]:9.1f}% {z['switches'][0]:9.2f} "
                  f"{NC.controller_delay(cfg['B'], cfg['N'], kd, k):8.0f}ms" + ("   <- today" if (wkey, pk) == NC.REF else ""))


def case(D, user, trial, share, out_dir):
    f = Fold(D, user)
    cal = (trial + 1) % 5 + 1
    m = f.calibrated(cal, share)
    acc, grp, conf = metrics(*f.scores(m, trial))
    print(f"subject {user}, test trial {trial}, calibration trial {cal}, share {share}, filter shift {m['shift']}: "
          f"whole trial {acc:.1f} % (groups {grp:.1f} %, confirmed {conf:.1f} %)")
    codes_all, meta = load()
    sid, ori, lab, tr = meta.T
    pieces, plab = [], []
    for g in sorted(set(lab.tolist())):                       # 2 s from the middle of each recording;
        idx = np.flatnonzero((sid == user) & (tr == trial) & (ori == ORIENT.index("rest")) & (lab == g))[0]
        a = 2500 if not pieces else 3000                      # the first piece also carries the 0.5 s warm-up
        pieces.append(codes_all[idx][a:5000])
        plab.append(np.full(len(pieces[-1]), g))
    codes, labels = np.vstack(pieces), np.concatenate(plab)
    Wq, bq, e, cls = m["mq"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fn = out / f"fors_s{user}_t{trial}.npz"
    np.savez_compressed(fn, codes=codes.astype(np.int32), labels=labels.astype(np.int16), mu=m["mu"], k=m["k"],
                        filt_shift=m["shift"], t_rest=0, Wq=Wq, bq=bq, e=e, cls=cls, subject=user, test_rep=trial,
                        cal_reps=np.array([cal]), share=share, gate="off", acc_whole_rep=acc, grp_whole_rep=grp,
                        acc_whole_rep_nocal=metrics(*f.scores(f.general(), trial))[0],
                        grp_whole_rep_nocal=metrics(*f.scores(f.general(), trial))[1])
    print(f"saved {fn}: {len(codes) / 1000:.1f} s of EMG, 8 electrodes, K = {len(cls)} rows (no Rest row)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path(__file__).resolve().parent / "cases" / "fors_front.npz"))
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--case", type=int)
    ap.add_argument("--trial", type=int, default=1)
    ap.add_argument("--share", type=float)
    ap.add_argument("--cal-orient", choices=ORIENT, help="calibrate on one orientation only (short calibration)")
    ap.add_argument("--window-study", action="store_true", help="windows / steps / post-processing (make_case_v3 lists)")
    ap.add_argument("--study-json", default=str(Path(__file__).resolve().parent / "fors_window_study_v3.json"))
    a = ap.parse_args()
    Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
    D = Data(a.cache)
    if a.summary:
        summary(D, a.cal_orient)
    if a.window_study:
        fors_window_study(D, a.share if a.share is not None else 0.9, a.study_json)
    if a.case is not None:
        js = Path(__file__).resolve().parent / "fors_summary_v3.json"
        share = a.share if a.share is not None else (json.loads(js.read_text())["share"] if js.exists() else 0.8)
        case(D, a.case, a.trial, share, Path(__file__).resolve().parent / "cases")


if __name__ == "__main__":
    main()
