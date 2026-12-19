"""
Phase 4b: real NinaPro EMG (or a FORS-EMG case from tb/fors_v3.py, 8 electrodes) through 1, 2 or 3 complete v3 chips wired as a board chain (tb/tb_chip_chain.v),
in the target configuration: filter on, banks of 50, windows of 3 banks (150 ms every 50 ms), warm-up
10, the strength gate, confirm-4, an 11-row model (10 gestures + Rest) calibrated by method C.

Input: a case file from tb/make_case_v3.py (made where the dataset is, e.g. Colab): 24-bit ADS1299
codes of 12 electrodes, the labels, mu', k, the filter shift, T_REST and the model. NinaPro data need
registration: keep the case files out of the repository (tb/cases/ is in .gitignore).

Every board gets its electrodes (split, e.g. 8+4: electrodes 0-7 on board 0, the head, and 8-11 on
board 1) from its own ADS1299 model, and its settings over its own CS line (load_config of
test_emg_top.py with golden_model.board_writes). Then it checks, for EVERY read-out:
  features    every chip's 5 C_j INT8 features written by Stage 2 = golden_model.ChipRef ("target")
              on that board's electrodes (filter, banks, windows, requantizer, all bit for bit)
  decision    the head's decision = golden_model.chain_decide over all boards = processor_predict
              (the ML team's model) on all 12 electrodes, with the strength gate on the summed
              strength; confirm-4 = ConfirmState; none in the warm-up; no decision on other boards
  raw frame   (v3 Phase 5d, D18; EMG_RAW=0 turns it off) after every read-out the microcontroller model
              reads every board's raw frame (SPI 0x04): checksum good, counter in order, the strength sum
              and all 5 C_j window sums = ChipRef's rest_sum and F, bit for bit
  command     (v3 Phase 6, D22) the head's hand command cmd_group and cmd_speed = golden_model.CommandState
              with the product settings in 0x7E4 (start 4, switch 8, step 43; the speed shift from the median
              strength of this slice's gesture read-outs: the case file has no calibration windows)
and reports the accuracy of the chip's decisions against the true gestures on the windows that lie
inside one gesture or one rest period (gesture level and group level), and the golden accuracy on
the whole test repetition saved in the case file.

Run (from RTL_v3/; one run is ~25 min for 2 chips and ~45 min for 3 chips for the 20.5 s case):
  python3 tb/test_chip_ninapro.py tb/cases/ninapro_s1_r3.npz 2 8+4
  python3 tb/test_chip_ninapro.py tb/cases/ninapro_s1_r3.npz 3 4+4+4
  EMG_SECONDS=3 python3 tb/test_chip_ninapro.py ...      first 3 s only (a quick check, ~4 min)
"""
import os
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, Timer, ValueChange

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_model as GM                                                       # noqa: E402
from mcu_model import Mcu, STATUS_ADDR                                          # noqa: E402
from test_emg_top import CLK_SYS_NS, load_config                                # noqa: E402
from test_chip_chain import (reset, channels, feeder, start_watch, board_start_count,  # noqa: E402
                             dec_watch)

CFG = GM.make_config("target")
M = GM.CONFIRM_M                                     # confirm-4 (D6)


def load_case():
    z = np.load(os.environ["EMG_CASE"])
    codes = z["codes"].astype(np.int64)
    labels = z["labels"].astype(np.int64)
    secs = os.environ.get("EMG_SECONDS")
    if secs:
        n = int(float(secs) * 1000) // CFG.bank_len * CFG.bank_len
        codes, labels = codes[:n], labels[:n]
    mq = (z["Wq"], z["bq"], z["e"], z["cls"])
    return dict(codes=codes, labels=labels, mu=z["mu"], k=z["k"], shift=int(z["filt_shift"]),
                t_rest=int(z["t_rest"]), mq=mq, be=GM.chip_back_end_model(mq), meta={k: z[k] for k in z.files
                                                                                      if z[k].ndim == 0})


def golden(case, split):
    """Per board: ChipRef on its electrodes; per read-out: features, strength, valid; the decisions."""
    per = []
    for (c0, c1) in channels(split):
        ref = GM.ChipRef(CFG, c1 - c0, case["mu"][5 * c0:5 * c1], case["k"][5 * c0:5 * c1], case["shift"])
        outs = []
        for row in case["codes"][:, c0:c1]:
            _, o = ref.step(row)
            if o is not None:
                outs.append(o)
        per.append(outs)
    n_ro = len(per[0])
    cs = GM.ConfirmState(M)
    dec, Q, R = [], [], []
    B, N = CFG.bank_len, CFG.n_banks
    for r in range(n_ro):
        if not per[0][r]["valid"]:
            continue
        q = np.concatenate([np.asarray(p[r]["q"], np.int64) for p in per])
        st = [p[r]["rest_sum"] for p in per]
        lab, grp, rst = GM.chain_decide(q, case["be"], split, st, case["t_rest"])
        a, b = (r - N + 1) * B, (r + 1) * B
        w = case["labels"][max(a, 0):b]
        true = int(w[0]) if a >= 0 and w[0] >= 0 and np.all(w == w[0]) else -1
        dec.append(dict(r=r, label=lab, group=grp, rest=int(rst), conf=cs.step(grp), true=true, S=int(sum(st))))
        Q.append(q)
        R.append(sum(st))
    pp = GM.processor_predict(case["mq"], np.array(Q), np.array(R) < case["t_rest"])
    assert [d["label"] for d in dec] == [int(v) for v in pp], "chain_decide != processor_predict"
    # the hand command (D22) with the product settings
    g_s = [d["S"] for d in dec if d["true"] >= 0 and d["true"] != GM.REST]
    sh = GM.speed_shift(float(np.median(g_s)) if g_s else 1.0)
    case["cmd"] = GM.cmd_word(GM.CMD_START, GM.CMD_SWITCH, sh, GM.SPD_STEP)
    cst = GM.CommandState(GM.CMD_START, GM.CMD_SWITCH, sh, GM.SPD_STEP)
    for d in dec:
        d["cmd"] = cst.step(d["conf"], d["S"])
    return per, dec


async def cmd_watch(dut, cmds):
    """The head's hand command (cmd_group, cmd_speed) at each of its decisions (v3 Phase 6)."""
    while True:
        await RisingEdge(dut.clk_sys)
        await ReadOnly()
        v = int(dut.dec_valid.value) if dut.dec_valid.value.is_resolvable else 0
        if v & 1:
            cmds.append((int(dut.cmd_group.value) & 7, int(dut.head_cmd_speed.value)))


async def feature_watch(dut, nb, feats):
    """Every chip's Stage 2 writes, one list per read-out (a write to address 0 starts a read-out)."""
    while True:
        await RisingEdge(dut.clk_sys)
        await ReadOnly()
        we = dut.xq_we.value
        if not we.is_resolvable or int(we) == 0:
            continue
        we, ad, da = int(we), str(dut.xq_addr.value), str(dut.xq_data.value)   # MSB first; read each board's
        for j in range(nb):                                                    # own bits (another may be X)
            if (we >> j) & 1:
                a = int(ad[len(ad) - 7 * (j + 1):len(ad) - 7 * j], 2)
                bits = da[len(da) - 8 * (j + 1):len(da) - 8 * j]
                v = int(bits, 2) if set(bits) <= {"0", "1"} else None
                if a == 0:
                    feats[j].append([])
                feats[j][-1].append(None if v is None else v - 256 * (v >> 7))


async def raw_reader(dut, mcus, split, raws):
    """Phase 5d: after every read-out (all boards' data-ready high), read each board's raw frame."""
    nb = len(mcus)
    full = (1 << nb) - 1
    while True:
        await ValueChange(dut.mcu_drdy)
        v = dut.mcu_drdy.value
        if not v.is_resolvable or int(v) != full:
            continue
        await Timer(5, unit="us")
        for j, c in enumerate(split):
            rx = await mcus[j].raw_frame(c)
            raws[j].append(GM.raw_frame_parse(rx, c))


@cocotb.test()
async def ninapro(dut):
    nb = int(os.environ["EMG_NB"])
    split = tuple(int(c) for c in os.environ["EMG_SPLIT"].split("+"))
    case = load_case()
    n_el = case["codes"].shape[1]
    assert len(split) == nb and sum(split) == n_el, f"split {split} for {n_el} electrodes"
    name = "FORS-EMG" if Path(os.environ["EMG_CASE"]).name.startswith("fors") else "NinaPro"
    tag = (f"{name} subject {case['meta']['subject']} {'trial' if name == 'FORS-EMG' else 'rep'} "
           f"{case['meta']['test_rep']}, {nb} chips, split {'+'.join(map(str, split))}")
    per, want = golden(case, split)
    cocotb.start_soon(Clock(dut.clk_sys, CLK_SYS_NS, unit="ns").start())
    await reset(dut)
    mcus = Mcu.bus(dut, nb)
    for j, (c0, c1) in enumerate(channels(split)):
        model = GM.board_writes(case["be"], split, j, case["t_rest"], m=M, cmd=case["cmd"])
        await load_config(mcus[j], c1 - c0, case["mu"][5 * c0:5 * c1], case["k"][5 * c0:5 * c1], shift=case["shift"],
                          t_rest=case["t_rest"], filt_on=True, verify=False, start=False, model=model)
    dut._log.info(f"{tag}: every board configured over its CS line (filter on, shift {case['shift']}, B "
                  f"{CFG.bank_len}, N {CFG.n_banks}, warm-up {CFG.warmup}, T_REST {case['t_rest']}, "
                  f"K = {len(case['be']['cls'])} rows, confirm-{M}); running {len(case['codes']) / 1000:.1f} s of EMG")
    starts, own, decs, others, sent = dict(split=[], pulses=0), [0] * nb, [], [], []
    feats = [[] for _ in range(nb)]
    cocotb.start_soon(start_watch(dut, nb, starts))
    for j in range(nb):
        cocotb.start_soon(board_start_count(dut, j, own))
    cocotb.start_soon(dec_watch(dut, nb, decs, others))
    cmds = []
    cocotb.start_soon(cmd_watch(dut, cmds))
    cocotb.start_soon(feature_watch(dut, nb, feats))
    for j in range(nb - 1, 0, -1):
        await mcus[j].write(0x7F1, 1)
    cocotb.start_soon(feeder(dut, case["codes"], split, sent))
    await mcus[0].write(0x7F1, 1)
    raws = [[] for _ in range(nb)]
    if os.environ.get("EMG_RAW", "1") == "1":
        cocotb.start_soon(raw_reader(dut, mcus, split, raws))
    T = len(case["codes"])
    while len(sent) < T:
        await RisingEdge(dut.convst0)
        if len(sent) % 2000 == 0:
            dut._log.info(f"{tag}: {len(sent) / 1000:.0f} of {T / 1000:.1f} s of EMG, {len(decs)} decisions so far")
    await Timer(3, unit="ms")

    # features, every read-out of every board
    for j in range(nb):
        n_ro = min(len(feats[j]), len(per[j]))
        assert n_ro >= len(per[j]) - 1, f"{tag}: board {j} wrote {len(feats[j])} read-outs, golden {len(per[j])}"
        for r in range(n_ro):
            g = [int(v) for v in per[j][r]["q"]]
            assert feats[j][r] == g, (f"{tag}: board {j} read-out {r}: FEATURES differ from ChipRef; first at "
                                      f"{next(i for i, (a, b) in enumerate(zip(feats[j][r], g)) if a != b)}")
    # raw frames (Phase 5d): every one read = ChipRef's window sums and strength sum
    n_raw = 0
    for j in range(nb):
        r = 0
        for i, (cnt, fl, R, F, ok) in enumerate(raws[j]):
            assert ok, f"{tag}: board {j} raw frame {i}: checksum wrong (a clean read right after data-ready)"
            while (r & 0xFF) != cnt:
                r += 1
            assert r < len(per[j]), f"{tag}: board {j} raw frame {i}: counter {cnt} beyond the golden read-outs"
            g = per[j][r]
            assert R == g["rest_sum"], f"{tag}: board {j} read-out {r}: RAW strength sum {R}, ChipRef {g['rest_sum']}"
            gF = [int(v) for v in g["F"]]
            assert F == gF, (f"{tag}: board {j} read-out {r}: RAW window sums differ from ChipRef; first at f = "
                             f"{next(f for f, (a, b) in enumerate(zip(F, gF)) if a != b)}")
            r += 1
            n_raw += 1
    if os.environ.get("EMG_RAW", "1") == "1":
        assert n_raw >= nb * (len(per[0]) - 3), f"{tag}: only {n_raw} raw frames read"
    # decisions
    assert not starts["split"], f"{tag}: the boards' START pins differed"
    assert not others, f"{tag}: a board other than the head gave a decision"
    n = min(len(decs), len(want))
    assert n >= len(want) - 1, f"{tag}: {len(decs)} decisions, golden {len(want)}"
    for i in range(n):
        row, grp, rst, cg = decs[i]
        lab = GM.REST if rst else int(case["be"]["cls"][row])
        w = want[i]
        assert (lab, grp, rst, cg) == (w["label"], w["group"], w["rest"], w["conf"]), (
            f"{tag} decision {i} (read-out {w['r']}): chip {(lab, grp, rst, cg)}, golden "
            f"{(w['label'], w['group'], w['rest'], w['conf'])}")
    # the hand command (D22)
    assert len(cmds) >= n, f"{tag}: {len(cmds)} hand commands for {n} decisions"
    for i in range(n):
        assert cmds[i] == want[i]["cmd"], (f"{tag} decision {i} (read-out {want[i]['r']}): hand command "
                                           f"(group, speed) chip {cmds[i]}, golden {want[i]['cmd']}")
    moving = [c for c in cmds[:n] if c[0] != GM.HOLD]
    viol = [int(dut.pod_viol.value) >> (32 * j) & 0xFFFFFFFF for j in range(nb)]
    assert not any(viol), f"{tag}: ADS1299 rules broken {viol}"
    st = [await mcus[j].read(STATUS_ADDR) for j in range(nb)]
    assert not any(s & 0x80 for s in st), f"{tag}: chain stall {st}"
    # accuracy of the chip's decisions on this slice
    scored = [w for w in want[:n] if w["true"] >= 0]
    acc = 100 * np.mean([w["label"] == w["true"] for w in scored])
    gacc = 100 * np.mean([w["group"] == GM.GROUP_OF[w["true"]] for w in scored])
    names = [GM.LABELS[w["true"]] for w in scored]
    per_cls = {nm: f"{100 * np.mean([w['label'] == w['true'] for w in scored if GM.LABELS[w['true']] == nm]):.0f}%"
               for nm in dict.fromkeys(names)}
    m = case["meta"]
    dut._log.info(f"{tag}: BIT-EXACT: {sum(len(f) for f in feats)} feature read-outs on {nb} chips = ChipRef, "
                  f"{n} decisions on the head = chain_decide = processor_predict, confirm-{M} = ConfirmState; "
                  f"ADS1299 rules kept, all boards started together, no stall; {n_raw} raw frames (SPI 0x04) = "
                  f"ChipRef window sums and strength sums, all checksums good; hand command (cmd_group, cmd_speed) "
                  f"= CommandState on all {n} decisions (0x7E4 = {case['cmd']:#x}; the hand moves on {len(moving)}, "
                  f"mean speed {np.mean([c[1] for c in moving]) / 2.55 if moving else 0:.0f} %)")
    dut._log.info(f"{tag}: ACCURACY on this slice ({len(scored)} windows inside one gesture or rest): gestures "
                  f"{acc:.1f} %, groups {gacc:.1f} %; per class {per_cls}")
    dut._log.info(f"{tag}: golden model on the WHOLE test {'trial' if name == 'FORS-EMG' else 'repetition'} (from the case file): gestures "
                  f"{float(m['acc_whole_rep']):.1f} %, groups {float(m['grp_whole_rep']):.1f} % (method C, share "
                  f"{float(m['share'])}); without calibration {float(m['acc_whole_rep_nocal']):.1f} %")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus, get_results
    tb = Path(__file__).resolve().parent
    rtl = tb.parent
    case_path, nb, split = Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3]
    build = tb / "sim_build_ninapro" / f"nb{nb}"
    runner = Icarus()
    runner.build(sources=sorted(rtl.glob("emg_*.v")) + [rtl / "rst_sync.v", tb / "ads1299_model.v",
                                                         tb / "tb_chip_chain.v"],
                 hdl_toplevel="tb", build_dir=build, always=True, timescale=("1ns", "1ps"), parameters={"NB": nb})
    env = {"EMG_CASE": str(case_path), "EMG_NB": str(nb), "EMG_SPLIT": split, "EMG_SPLITS": split,
           "EMG_BANK_LEN": str(CFG.bank_len), "EMG_N_BANKS": str(CFG.n_banks), "EMG_WARMUP": str(CFG.warmup)}
    for k in ("EMG_SECONDS", "EMG_RAW"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    results = runner.test(hdl_toplevel="tb", test_module="test_chip_ninapro", test_dir=tb, build_dir=build,
                          extra_env=env)
    sys.exit(1 if get_results(Path(results))[1] else 0)
