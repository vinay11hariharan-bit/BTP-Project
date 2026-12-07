"""
Phase 1 tests: the board-chain back end in golden_model.py (Python only, no simulator, ~20 s).

    python3 tb/test_backend_model.py          (from RTL_v3/)

What each test proves:
  T1 equivalence   For 8, 12 and 24 electrodes and EVERY split over 1-3 boards (at most 8 per board),
                   the chained boards (board_partial -> chain_sum -> head_decide) give exactly the
                   label of processor_predict, the ML team's processor model, on every window.
  T2 rest gate     R = T_REST - 1 is Rest, R = T_REST is not ("below", as on the chip), gate off = never.
  T3 model shapes  A model without Rest, and a model with fewer classes, still match processor_predict.
  T4 ties          Two rows with the same scaled score: the lower row wins, as numpy argmax.
  T5 confirm-M     ConfirmState (one decision at a time, as the head does it) = confirm() for M = 1..6.
  T6 widths        Worst-case INT8 weights and features on 3 full boards fit a 32-bit chain word, and
                   the head's shifted score fits 32 + 15 = 47 bits.
  T7 shift range   A model whose row scales differ by more than 15 is refused (4-bit shift register).
Prints PASS / FAIL per test and "ALL PASS" at the end.
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_model as G                                  # noqa: E402

RNG = np.random.default_rng(7)


def all_splits(C):
    return [s for nb in (1, 2, 3) for s in product(range(1, 9), repeat=nb) if sum(s) == C]


def make_model(C, labels, n_per_class=120, sep=6.0):
    """A trained, quantized model on synthetic INT8 features: one Gaussian cluster per class."""
    D = G.N_TYPES * C
    centres = RNG.normal(0, sep, (len(labels), D))
    X = np.vstack([centres[i] + RNG.normal(0, 8.0, (n_per_class, D)) for i in range(len(labels))])
    y = np.repeat(labels, n_per_class)
    Xq = np.clip(np.round(X), -128, 127)
    model = G.lda(*G.class_stats(Xq, y))
    return model, centres


def windows(centres, n, spread=12.0):
    i = RNG.integers(0, len(centres), n)
    return np.clip(np.round(centres[i] + RNG.normal(0, spread, (n, centres.shape[1]))), -128, 127).astype(np.int64)


def rest_split(total, nb):
    """Split one strength sum over nb boards (any split; only the total matters)."""
    cuts = sorted(RNG.integers(0, total + 1, nb - 1).tolist())
    parts = np.diff([0] + cuts + [total])
    return [int(v) for v in parts]


results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('   ' + detail) if detail else ''}")


# ---------------------------------------------------------------------------------- T1
def t1():
    n_cmp = 0
    for C, n_win in ((8, 60), (12, 60), (24, 120)):
        model, centres = make_model(C, list(range(G.K_ALL)))
        mq = G.quantize_rows(model, 1.0)
        be = G.chip_back_end_model(mq)
        Q = windows(centres, n_win)
        rest_tot = RNG.integers(0, 4000, n_win)
        t_rest = 2000
        ref = G.processor_predict(mq, Q, rest_tot < t_rest)
        for split in all_splits(C):
            for w in range(n_win):
                label, group, rest = G.chain_decide(Q[w], be, split, rest_split(int(rest_tot[w]), len(split)), t_rest)
                if label != ref[w] or group != G.GROUP_OF[ref[w]]:
                    check(f"T1 equivalence C={C} split {split} window {w}", False, f"chip {label} ref {ref[w]}")
                    return
                n_cmp += 1
        print(f"      C={C}: {len(all_splits(C))} splits x {n_win} windows equal processor_predict "
              f"(per-row shifts used: {sorted(set(be['sh'].tolist()))})")
    check("T1 equivalence: chained boards = processor_predict", True, f"{n_cmp} decisions")


# ---------------------------------------------------------------------------------- T2
def t2():
    model, centres = make_model(8, list(range(G.K_ALL)))
    be = G.chip_back_end_model(G.quantize_rows(model, 1.0))
    q = windows(centres, 1)[0]
    t = 1500
    below = G.chain_decide(q, be, (4, 4), [700, t - 1 - 700], t)
    equal = G.chain_decide(q, be, (4, 4), [700, t - 700], t)
    off = G.chain_decide(q, be, (4, 4), [0, 0], t, rest_gate=False)
    ok = below[2] and below[0] == G.REST and below[1] == G.REST_GROUP and not equal[2] and not off[2]
    check("T2 rest gate: R = T-1 is Rest, R = T is not, gate off never", ok)


# ---------------------------------------------------------------------------------- T3
def t3():
    ok = True
    for labels, name in ((list(range(12)), "no Rest class"), ([0, 1, 10, 11, 12], "5 classes")):
        model, centres = make_model(12, labels)
        mq = G.quantize_rows(model, 1.0)
        be = G.chip_back_end_model(mq)
        Q = windows(centres, 80)
        rest_tot = RNG.integers(0, 4000, 80)
        ref = G.processor_predict(mq, Q, rest_tot < 2000)
        for split in ((8, 4), (4, 4, 4)):
            for w in range(80):
                lab, grp, _ = G.chain_decide(Q[w], be, split, rest_split(int(rest_tot[w]), len(split)), 2000)
                ok &= (lab == ref[w]) and (grp == G.GROUP_OF[ref[w]])
        print(f"      {name}: {len(be['cls'])} rows, rest_row = {be['rest_row']}")
    check("T3 model without Rest / with 5 classes = processor_predict", bool(ok))


# ---------------------------------------------------------------------------------- T4
def t4():
    D = [5, 7, 7, 3]                       # rows 1 and 2 tie
    row, _, _ = G.head_decide(D, 10**6, [0, 0, 0, 0], 0, False, None, [0, 1, 2, 3], 6)
    D2 = [12, 3, 6, 0]                     # 3 << 2 = 12 ties with row 0; 6 << 1 = 12 too
    row2, _, _ = G.head_decide(D2, 10**6, [0, 2, 1, 0], 0, False, None, [0, 1, 2, 3], 6)
    check("T4 ties go to the lower row (after the per-row shifts)", row == 1 and row2 == 0, f"rows {row}, {row2}")


# ---------------------------------------------------------------------------------- T5
def t5():
    ok = True
    for M in range(1, 7):
        for _ in range(20):
            g = RNG.choice([0, 1, 1, 2, 2, 2, 6], size=200)
            ref = G.confirm(g, M)
            cs = G.ConfirmState(M)
            got = np.array([cs.step(int(x)) for x in g])
            ok &= np.array_equal(np.where(ref == -1, G.GROUP_NONE, ref), got)
    check("T5 ConfirmState = confirm() for M = 1..6", bool(ok))


# ---------------------------------------------------------------------------------- T6
def t6():
    D_board = G.N_TYPES * 8
    worst_board = D_board * 128 * 128                      # |Wq| <= 128, |q| <= 128
    worst_chain = 3 * worst_board
    head_bits = G.WORD_BITS + G.SH_MAX
    q = np.full(D_board, -128, np.int64)
    W = np.full((G.K_MAX, D_board), -128, np.int64)
    parts = [G.board_partial(q, W, np.zeros(G.K_MAX, np.int64), j == 0) for j in range(3)]
    D, R = G.chain_sum(parts, [0, 0, 0])
    s_max = max(abs(d) for d in D) << G.SH_MAX
    ok = worst_chain < G.WORD_MAX and D[0] == worst_chain and s_max < (1 << (head_bits - 1))
    check("T6 widths: 3 full boards fit a 32-bit word; head score fits 47 bits", ok,
          f"worst board {worst_board:,}, chain {worst_chain:,} (< 2^31 = {G.WORD_MAX + 1:,}); "
          f"room left for the bias {G.WORD_MAX - worst_chain:,}")


# ---------------------------------------------------------------------------------- T7
def t7():
    Wq = np.ones((3, 40), np.int64)
    try:
        G.chip_back_end_model((Wq, np.zeros(3, np.int64), np.array([0, 3, 16]), np.array([0, 1, 12])))
        refused = False
    except AssertionError:
        refused = True
    check("T7 a model with row scales 16 apart is refused", refused)


if __name__ == "__main__":
    for t in (t1, t2, t3, t4, t5, t6, t7):
        t()
    print("\nALL PASS" if all(results) else f"\n{results.count(False)} FAILED")
    sys.exit(0 if all(results) else 1)
