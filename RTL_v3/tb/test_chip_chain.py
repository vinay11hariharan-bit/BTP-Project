"""
The v3 board chain at chip level (Phase 3c): 2 or 3 complete chips (emg_top), each with its own
ADS1299 model, wired as the boards are (tb/tb_chip_chain.v), one microcontroller with one CS line per
board. This is the whole system: electrodes -> ADS1299s -> filters / features on every chip ->
Stage 3 on every chip -> board chain -> decision on the head's pins.

Test "decisions", for every split in EMG_SPLITS (default: 8+4 for 2 boards, 4+4+4 and 8+8+8 for 3):
  1. Synthetic EMG on all C electrodes; mu', k calibrated on all of them (lda_golden_model); a 13-class
     model (quantize_rows, as the ML pipeline). Each board j gets, over its own CS line: its C_j, the
     ADC settings, B N W, T_REST, the 5 C_j {k, mu'} words of its electrodes, the ADS1299 setup, and
     golden_model.board_writes(be, split, j) (its weight columns, the biases on the head only, ...).
  2. Arming (point 1 of the 3c walkthrough): every non-head board gets core_en = 1 first and must NOT
     start (no START pulse while the head is off); then the head gets core_en = 1.
  3. Checked: every board's START pulses at the same instants (one common start); every ADS1299
     followed the datasheet rules and is in RDATAC; the chips found their place (0x7E9 of board j:
     head = j == 0, tail = j == NB - 1, id = j); MISO driven by one board at a time; no chain stall;
     only the head gives decisions; and EVERY decision of the head = golden_model.chain_decide over
     the golden features of all boards (each board's features from its own LdaCoreRef) =
     processor_predict (the ML team's model) on all electrodes, with the strength gate on the SUM of
     the boards' strength sums, and confirm-M = ConfirmState. No decision in the warm-up.
Test "stall" (2 or 3 boards): board 1 is NOT armed. The head runs alone and must give no decision,
  board 1 must never start, and the head's status bit 7 (chain_stall) must turn on.
Settings: EMG_BANK_LEN=10 EMG_N_BANKS=3 EMG_WARMUP=2 (a decision every 10 ms, to keep the run
  short), EMG_VALID=10 read-outs after the warm-up, M = 2.
Run (from RTL_v3/):   python3 tb/test_chip_chain.py            2 boards (8+4) and 3 boards (4+4+4, 8+8+8)
                      python3 tb/test_chip_chain.py 3 8+2+2    3 boards, split 8+2+2
"""
import os
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, Timer, ValueChange

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lda_golden_model as G                                                    # noqa: E402
import golden_model as GM                                                       # noqa: E402
from mcu_model import Mcu, STATUS_ADDR                                          # noqa: E402
from test_emg_top import (CLK_SYS_NS, SHIFT, ADC_SETUP, build_case, int8_to_codes,  # noqa: E402
                          load_config, train_model)

VALID = int(os.environ.get("EMG_VALID", 10))
M = 2


def splits():
    return [tuple(int(c) for c in s.split("+")) for s in os.environ["EMG_SPLITS"].split(",")]


async def reset(dut):
    dut.arst_n.value = 0
    dut.codes.value = 0
    await Timer(5, unit="us")
    dut.arst_n.value = 1
    await Timer(5, unit="us")


def channels(split):
    """(first, last + 1) electrode of each board."""
    out, c0 = [], 0
    for c in split:
        out.append((c0, c0 + c))
        c0 += c
    return out


async def feeder(dut, codes, split, sent):
    """Before each START, every board's electrode codes (board j's channels at its slots 0..C_j-1)."""
    for i in range(len(codes)):
        v = 0
        for j, (c0, c1) in enumerate(channels(split)):
            for s, c in enumerate(range(c0, c1)):
                v |= (int(codes[i, c]) & 0xFFFFFF) << (24 * (8 * j + s))
        dut.codes.value = v
        await RisingEdge(dut.convst0)
        sent.append(i)


async def start_watch(dut, nb, box):
    """Every change of the START pins: all boards together (0 or all 1), count the pulses."""
    all_hi = (1 << nb) - 1
    while True:
        await ValueChange(dut.adc_convst)
        await ReadOnly()
        v = dut.adc_convst.value
        if not v.is_resolvable or int(v) not in (0, all_hi):
            box["split"].append(str(v))
        elif int(v) == all_hi:
            box["pulses"] += 1


async def board_start_count(dut, j, box):
    """START pulses of board j alone (to see that an armed board waits for the head)."""
    while True:
        await ValueChange(dut.adc_convst)
        await ReadOnly()
        v = dut.adc_convst.value
        if v.is_resolvable and (int(v) >> j) & 1:
            box[j] += 1
            await ValueChange(dut.adc_convst)


async def dec_watch(dut, nb, decs, others):
    """The head's decisions (row, group, rest, confirmed group); any dec_valid of another board."""
    while True:
        await RisingEdge(dut.clk_sys)
        await ReadOnly()
        v = int(dut.dec_valid.value) if dut.dec_valid.value.is_resolvable else 0
        if v & 1:
            decs.append((int(dut.head_dec_row.value), int(dut.head_dec_group.value),
                         int(dut.dec_rest.value) & 1, int(dut.conf_group.value) & 7))
        if v >> 1:
            others.append(v)


def golden_case(split, seed):
    """Stream, codes, the per-board golden read-outs, T_REST, the model and the golden decisions."""
    C = sum(split)
    S = G.WARMUP + VALID
    mu, k, stream = build_case(C, seed, n_strides=S)
    codes = int8_to_codes(stream, SHIFT, np.random.default_rng(seed + 1000))
    n = S * G.SUB_WIN
    per_board = []
    for (c0, c1) in channels(split):
        ref = G.LdaCoreRef(c1 - c0, mu[5 * c0:5 * c1], k[5 * c0:5 * c1])
        per_board.append([d for s, c in zip(stream[:n, c0:c1], codes[:n, c0:c1]) if (d := ref.step(s, c)) is not None])
    n_ro = min(len(p) for p in per_board)
    totals = [sum(p[r]["rest_sum"] for p in per_board) for r in range(n_ro)]
    t_rest = sorted(totals[G.WARMUP:])[len(totals[G.WARMUP:]) // 2]         # middle of the valid ones
    mq, be = train_model(np.random.default_rng(seed + 7), C)
    cs = GM.ConfirmState(M)
    want, Q, R = [], [], []
    for r in range(n_ro):
        if not per_board[0][r]["valid"]:
            continue
        q = np.concatenate([np.asarray(p[r]["q"], np.int64) for p in per_board])
        strengths = [p[r]["rest_sum"] for p in per_board]
        lab, grp, rst = GM.chain_decide(q, be, split, strengths, t_rest)
        want.append((lab, grp, int(rst), cs.step(grp)))
        Q.append(q)
        R.append(sum(strengths))
    pp = GM.processor_predict(mq, np.array(Q), np.array(R) < t_rest)
    assert [w[0] for w in want] == [int(v) for v in pp], "test setup: chain_decide != processor_predict"
    return dict(C=C, mu=mu, k=k, stream=stream, codes=codes, t_rest=t_rest, mq=mq, be=be, want=want)


async def load_boards(dut, mcus, split, case):
    for j, (c0, c1) in enumerate(channels(split)):
        model = GM.board_writes(case["be"], split, j, case["t_rest"], m=M)
        await load_config(mcus[j], c1 - c0, case["mu"][5 * c0:5 * c1], case["k"][5 * c0:5 * c1],
                          t_rest=case["t_rest"], verify=False, start=False, model=model)


@cocotb.test()
async def decisions(dut):
    nb = int(os.environ["EMG_NB"])
    cocotb.start_soon(Clock(dut.clk_sys, CLK_SYS_NS, unit="ns").start())
    for si, split in enumerate(splits()):
        assert len(split) == nb
        tag = f"{nb} boards, split {'+'.join(map(str, split))}"
        case = golden_case(split, seed=31 + si)
        await reset(dut)
        mcus = Mcu.bus(dut, nb)
        await load_boards(dut, mcus, split, case)
        tasks = []
        starts = dict(split=[], pulses=0)
        own = [0] * nb
        decs, others, sent = [], [], []
        tasks.append(cocotb.start_soon(start_watch(dut, nb, starts)))
        tasks += [cocotb.start_soon(board_start_count(dut, j, own)) for j in range(nb)]
        tasks.append(cocotb.start_soon(dec_watch(dut, nb, decs, others)))
        # arming: the others first; they must wait for the head
        for j in range(nb - 1, 0, -1):
            await mcus[j].write(0x7F1, 1)
            assert await mcus[j].read(0x7F1) == 1, f"{tag}: board {j} refused core_en (settings error?)"
        await Timer(3, unit="ms")
        assert sum(own) == 0, f"{tag}: an armed board started before the head ({own} START pulses)"
        tasks.append(cocotb.start_soon(feeder(dut, case["codes"], split, sent)))
        await mcus[0].write(0x7F1, 1)
        n_ro = G.WARMUP + VALID
        while len(sent) < n_ro * G.SUB_WIN:
            await RisingEdge(dut.convst0)
        await Timer(3, unit="ms")
        # checks
        assert not starts["split"], f"{tag}: the boards' START pins differed: {starts['split'][:3]}"
        assert own == [own[0]] * nb and own[0] >= n_ro * G.SUB_WIN, f"{tag}: START pulses per board {own}"
        viol = [int(dut.pod_viol.value) >> (32 * j) & 0xFFFFFFFF for j in range(nb)]
        assert not any(viol), f"{tag}: ADS1299 rules broken, violations per board {viol}"
        assert int(dut.pod_rdatac.value) == (1 << nb) - 1, f"{tag}: an ADS1299 is not in RDATAC mode"
        assert not others, f"{tag}: a board other than the head gave a decision"
        got = [(GM.REST if r else int(case["be"]["cls"][row]), grp, r, cg) for row, grp, r, cg in decs[:len(case["want"])]]
        assert len(decs) >= len(case["want"]), f"{tag}: {len(decs)} decisions, expected {len(case['want'])}"
        for i, (g, w) in enumerate(zip(got, case["want"])):
            assert g == w, (f"{tag} decision {i}: chip (label, group, rest, confirmed) = {g}, golden {w} "
                            f"(chain_decide over all boards = processor_predict; ConfirmState M={M})")
        for t in tasks:
            t.cancel()
        await mcus[0].write(0x7F1, 0)                          # stop the chain (run falls)
        for j in range(nb):
            pos = await mcus[j].read(GM.ADDR_CHAIN_POS)
            want_pos = (int(j == 0) << 3) | (int(j == nb - 1) << 2) | j
            assert pos == want_pos, f"{tag}: board {j} chain position {pos:#06b}, expected {want_pos:#06b}"
        st = [await mcus[j].read(STATUS_ADDR) for j in range(nb)]
        assert int(dut.miso_clash.value) == 0, f"{tag}: two boards drove MISO at once"
        assert all(m.x_bits == 0 for m in mcus), f"{tag}: MISO was X or Z during a read"
        labels = [g[0] for g in got]
        dut._log.info(f"{tag}: armed boards waited for the head; {own[0]} START pulses on every board at the same "
                      f"instants; ADS1299 rules kept; places found (0x7E9); MISO shared without a clash; "
                      f"{len(got)} decisions on the head = chain_decide over all {case['C']} electrodes = "
                      f"processor_predict (labels {labels}, Rest by the strength gate on the summed strength "
                      f"{sum(g[2] for g in got)}), confirm-{M} = ConfirmState; no decision from the other boards, "
                      f"none in the warm-up; status {[hex(s) for s in st]}")


@cocotb.test()
async def stall(dut):
    nb = int(os.environ["EMG_NB"])
    if nb < 2:
        return
    cocotb.start_soon(Clock(dut.clk_sys, CLK_SYS_NS, unit="ns").start())
    split = splits()[0]
    tag = f"{nb} boards, split {'+'.join(map(str, split))}, board 1 NOT armed"
    case = golden_case(split, seed=97)
    await reset(dut)
    mcus = Mcu.bus(dut, nb)
    await load_boards(dut, mcus, split, case)
    own, decs, others, sent = [0] * nb, [], [], []
    tasks = [cocotb.start_soon(board_start_count(dut, j, own)) for j in range(nb)]
    tasks.append(cocotb.start_soon(dec_watch(dut, nb, decs, others)))
    tasks.append(cocotb.start_soon(feeder(dut, case["codes"], split, sent)))
    for j in range(nb - 1, 1, -1):                             # arm every board except board 1
        await mcus[j].write(0x7F1, 1)
    await mcus[0].write(0x7F1, 1)
    while len(sent) < (G.WARMUP + 3) * G.SUB_WIN:
        await RisingEdge(dut.convst0)
    await Timer(3, unit="ms")
    st = await mcus[0].read(STATUS_ADDR)
    for t in tasks:
        t.cancel()
    assert own[1] == 0, f"{tag}: board 1 started although it was not armed ({own[1]} START pulses)"
    assert own[0] > 0, f"{tag}: the head did not run"
    assert not decs, f"{tag}: {len(decs)} decisions although board 1 never sent its row sums"
    assert st & 0x80, f"{tag}: head status {st:#04x}: chain_stall (bit 7) is not set"
    dut._log.info(f"{tag}: board 1 never started, the head ran ({own[0]} START pulses) but gave no decision, and "
                  f"its status shows chain_stall ({st:#04x})")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus, get_results
    tb = Path(__file__).resolve().parent
    rtl = tb.parent
    if len(sys.argv) > 2:
        runs = [(int(sys.argv[1]), sys.argv[2])]
    elif len(sys.argv) > 1 and not sys.argv[1].isdigit():
        rtl = Path(sys.argv[1]).resolve()                       # mutation check: other RTL
        runs = [(2, "8+4"), (3, "4+4+4")]
    else:
        runs = [(2, "8+4"), (3, "4+4+4,8+8+8")]
    failed = 0
    for nb, sp in runs:
        build = tb / ("sim_build_chip_chain" if rtl == tb.parent else "sim_build_chip_chain_mut") / f"nb{nb}"
        runner = Icarus()
        runner.build(sources=sorted(rtl.glob("emg_*.v")) + [rtl / "rst_sync.v", tb / "ads1299_model.v",
                                                             tb / "tb_chip_chain.v"],
                     hdl_toplevel="tb", build_dir=build, always=True, timescale=("1ns", "1ps"),
                     parameters={"NB": nb})
        env = {"EMG_NB": str(nb), "EMG_SPLITS": sp, "EMG_BANK_LEN": "10", "EMG_N_BANKS": "3", "EMG_WARMUP": "2",
               "EMG_VALID": os.environ.get("EMG_VALID", "10")}
        results = runner.test(hdl_toplevel="tb", test_module="test_chip_chain", test_dir=tb, build_dir=build,
                              extra_env=env)
        failed += get_results(Path(results))[1]
    sys.exit(1 if failed else 0)
