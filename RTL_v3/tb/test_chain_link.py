"""
Unit test for emg_chain_link (the board chain, v3) against golden_model.chain_sum(). Phase 2c.

tb/tb_chain_link.v wires NB copies into a chain (board 0 = head, wired-AND ready). The test runs for
NB = 1, 2, 3 and 4 boards. Per board count:
  start     after reset: ids 0..NB-1, exactly one head (board 0) and one tail (board NB-1); core_en on
            the head reaches every board's run in the same cycle
  strides   EMG_TRIALS decisions, each with a random K (1..13; some K = 0, treated as 1), random row
            sums and strength sums per board (every running sum fits 32 bits, signs mixed, some at
            the 32-bit limits), and each board finishing at its own random time
For EVERY stride it checks:
  totals    the head outputs K + 1 totals, indices 0..K in order, tot_last only on the last; totals
            0..K-1 = chain_sum's D, total K = chain_sum's strength sum S
  ready     every board's rdy rises with its own mac_done and all fall together on the common edge
  timing    the last total comes exactly (K + 1) * 32 + NB - 1 clock edges after that common edge
Run (from RTL_v3/):   python3 tb/test_chain_link.py            [folder]: run on other RTL (mutation check)
"""
import os
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, FallingEdge, ReadOnly, Timer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_model as GM                                   # noqa: E402

TRIALS = int(os.environ.get("EMG_TRIALS", 150))
LIM = (1 << 31) - 1


def make_stride(rng, NB, t):
    """K and, per board, K row sums and one strength sum; every running sum (tail first) fits 32 bits."""
    K = int(rng.integers(1, 14)) if t % 10 else 0
    Ke = max(K, 1)
    per = LIM // NB
    if t % 7 == 3:                                   # at the limits: every board at +per or -per
        parts = [[int(rng.choice([per, -per])) for _ in range(Ke)] for _ in range(NB)]
        rests = [per] * NB
    else:
        parts = [rng.integers(-per, per + 1, Ke).tolist() for _ in range(NB)]
        rests = rng.integers(0, per + 1, NB).tolist()
    return K, Ke, [[int(v) for v in p] for p in parts], [int(v) for v in rests]


SHADOW = {}          # the flat input vectors as Python ints: several boards' coroutines write slices of the
                     # same vector in the same cycle, so each write updates this copy and drives all of it


def set_board(vec_sig, j, width, value, NB):
    """Write one board's slice of a flat input vector."""
    name = vec_sig._name
    mask = ((1 << width) - 1) << (width * j)
    SHADOW[name] = (SHADOW.get(name, 0) & ~mask) | ((value & ((1 << width) - 1)) << (width * j))
    vec_sig.value = SHADOW[name]


async def feed_board(dut, j, NB, rows, strength, delay):
    """One board's Stage 3: after `delay` cycles, one row sum per cycle, then mac_done with the strength."""
    for _ in range(delay):
        await FallingEdge(dut.clk)
    for r, v in enumerate(rows):
        await FallingEdge(dut.clk)
        set_board(dut.score_row, j, 4, r, NB)
        set_board(dut.score, j, 32, v, NB)
        set_board(dut.score_valid, j, 1, 1, NB)
        await FallingEdge(dut.clk)
        set_board(dut.score_valid, j, 1, 0, NB)
    set_board(dut.strength, j, 32, strength, NB)
    set_board(dut.mac_done, j, 1, 1, NB)
    await FallingEdge(dut.clk)
    set_board(dut.mac_done, j, 1, 0, NB)


@cocotb.test()
async def chain_link(dut):
    NB = int(os.environ["EMG_NB"])
    cocotb.start_soon(Clock(dut.clk, 1000, unit="ns").start())
    rng = np.random.default_rng(int(os.environ.get("EMG_SEED", 5)) + NB)
    for s in ("score_valid", "score_row", "score", "mac_done", "strength"):
        getattr(dut, s).value = 0
    dut.core_en.value = 0
    dut.cfg_k.value = 1
    dut.rst_n.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1

    # ---- start: ids, head / tail, run
    await FallingEdge(dut.clk)
    ids = [(int(dut.ids.value) >> (2 * j)) & 3 for j in range(NB)]
    assert ids == list(range(NB)), f"NB={NB}: ids {ids}"
    assert int(dut.is_head_v.value) == 1, f"NB={NB}: head flags {int(dut.is_head_v.value):b}"
    assert int(dut.is_tail_v.value) == 1 << (NB - 1), f"NB={NB}: tail flags {int(dut.is_tail_v.value):b}"
    dut.core_en.value = 1
    seen_run = None
    for c in range(4):
        await RisingEdge(dut.clk)
        await ReadOnly()
        rv = int(dut.run_v.value)
        assert rv in (0, (1 << NB) - 1), f"NB={NB}: run reached only some boards ({rv:b})"
        if rv and seen_run is None:
            seen_run = c
    assert seen_run is not None, f"NB={NB}: run never rose"

    # ---- strides
    for t in range(TRIALS):
        K, Ke, parts, rests = make_stride(rng, NB, t)
        D, S = GM.chain_sum(parts, rests)
        await FallingEdge(dut.clk)
        dut.cfg_k.value = K
        for j in range(NB):
            cocotb.start_soon(feed_board(dut, j, NB, parts[j], rests[j], int(rng.integers(0, 40))))
        got, cycles, go_cycle, prev_all, last = [], 0, None, False, None
        while last is None:
            await RisingEdge(dut.clk)
            await ReadOnly()
            cycles += 1
            assert cycles < 2000, f"NB={NB} stride {t}: no last total"
            rdy = int(dut.rdy.value)
            if prev_all and go_cycle is None:
                assert rdy == 0, f"NB={NB} stride {t}: rdy not cleared together on the common edge ({rdy:b})"
                go_cycle = cycles
            prev_all = rdy == (1 << NB) - 1
            if int(dut.tot_valid.value):
                got.append((int(dut.tot_idx.value), dut.tot_val.value.to_signed(), int(dut.tot_last.value)))
                if got[-1][2]:
                    last = cycles
        want = D + [S]
        idx = [i for i, _, _ in got]
        assert idx == list(range(Ke + 1)), f"NB={NB} stride {t} (K={K}): total indices {idx}"
        assert [l for _, _, l in got] == [0] * Ke + [1], f"NB={NB} stride {t}: tot_last flags"
        for i, v, _ in got:
            assert v == want[i], f"NB={NB} stride {t} (K={K}): total {i} = {v}, expected {want[i]}"
        assert last - go_cycle == (Ke + 1) * 32 + NB - 1, (
            f"NB={NB} stride {t} (K={K}): last total {last - go_cycle} edges after go, "
            f"expected (K+1)*32 + NB - 1 = {(Ke + 1) * 32 + NB - 1}")
        await Timer(1, unit="ns")
    dut._log.info(f"NB={NB}: {TRIALS} strides, every total = chain_sum(); last total (K+1)*32 + NB - 1 edges after go")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus
    rtl = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    tb = Path(__file__).resolve().parent
    tag = "" if len(sys.argv) == 1 else "_mut"
    for nb in (1, 2, 3, 4):
        runner = Icarus()
        build = tb / f"sim_build_link{tag}_{nb}"
        runner.build(sources=[rtl / "emg_chain_link.v", tb / "tb_chain_link.v"], hdl_toplevel="tb_chain_link",
                     build_dir=build, always=True, timescale=("1ns", "1ps"), parameters={"NB": nb})
        os.environ["EMG_NB"] = str(nb)
        runner.test(hdl_toplevel="tb_chain_link", test_module="test_chain_link", test_dir=tb, build_dir=build,
                    extra_env={"EMG_NB": str(nb)})
