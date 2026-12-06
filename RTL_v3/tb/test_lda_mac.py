"""
Unit test for emg_lda_mac (Stage 3 of one board, v3) alone, against golden_model.board_partial().
Phase 2b (DESIGN.md).

Each trial: random channel count C (1..8), random number of rows K (1..13), random INT8 features and
weights (-128..127, both ends included), random 32-bit biases (head board) or all-zero biases (other
boards), plus hand-picked edge cases (every value -128: the largest product sum; 8 channels x 13 rows;
1 channel x 1 row; K = 0, which the chip treats as 1). For EVERY trial it checks:
  rows     score_valid pulses exactly K times, rows 0, 1, .., K-1 in order
  values   every row sum = board_partial(q, W, b, head=True) with the biases as written
  done     one pulse, together with the last row's score_valid; busy falls with it
  timing   done comes exactly K * (D + 1) + 1 clock edges after the edge that accepts start
  memory   the weight address never leaves 0 .. K*D-1, and walks it once in order
and one trial pulses start again in the middle of a run: it must be ignored (results unchanged).

Run (from RTL_v3/):        python3 tb/test_lda_mac.py
Run on other RTL:          python3 tb/test_lda_mac.py <folder with emg_lda_mac.v>   (mutation check)
"""
import os
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, FallingEdge, ReadOnly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_model as GM                                   # noqa: E402

TRIALS = int(os.environ.get("EMG_TRIALS", 300))


def make_trial(rng, t):
    """(C, K, q, W, b, is_head, restart_at) for trial t. The first trials are the edge cases;
    C and K are fixed first, then the data is drawn for that size."""
    C, K, is_head, restart_at = int(rng.integers(1, 9)), int(rng.integers(1, 14)), bool(rng.integers(0, 2)), None
    if t in (0, 1, 4):
        C, K = 8, 13
    elif t == 2:
        C, K = 1, 1
    elif t == 3:                                  # K = 0 behaves as K = 1
        K = 0
    if t == 4:                                    # start pulsed again during the run: ignored
        restart_at = 100
    D = 5 * C
    q = rng.integers(-128, 128, D)
    W = rng.integers(-128, 128, (13, D))
    if t == 0:                                    # largest positive sums: -128 * -128 everywhere, no bias
        is_head, q, W = True, np.full(D, -128), np.full((13, D), -128)
    elif t == 1:                                  # largest negative sums
        q, W = np.full(D, -128), np.full((13, D), 127)
    b = rng.integers(-(1 << 30), 1 << 30, 13) if is_head else np.zeros(13, np.int64)
    if t == 0:
        b = np.zeros(13, np.int64)
    return C, K, q.astype(np.int64), W.astype(np.int64), b.astype(np.int64), is_head, restart_at


async def mem_model(dut, re, addr, data, table):
    """A memory with 1-cycle read latency: data appears in the cycle after re + address."""
    while True:
        await RisingEdge(dut.clk)
        if int(re.value):
            a = int(addr.value)
            data.value = int(table[a]) if a < len(table) else 0


async def pulse_start_later(dut, n):
    """Pulse start for one cycle, n cycles into a run (the run is busy: the pulse must be ignored)."""
    for _ in range(n):
        await FallingEdge(dut.clk)
    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0


@cocotb.test()
async def lda_mac(dut):
    cocotb.start_soon(Clock(dut.clk, 1000, unit="ns").start())
    rng = np.random.default_rng(int(os.environ.get("EMG_SEED", 3)))
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.cfg_n_ch.value = 1
    dut.cfg_k.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1

    xq_tab, w_tab, b_tab = [0], [0], [0]
    cocotb.start_soon(mem_model(dut, dut.xq_re, dut.xq_addr, dut.xq_data, xq_tab))
    cocotb.start_soon(mem_model(dut, dut.w_re, dut.w_addr, dut.w_data, w_tab))
    cocotb.start_soon(mem_model(dut, dut.b_re, dut.b_addr, dut.b_data, b_tab))

    n_rows = 0
    for t in range(TRIALS):
        C, K, q, W, b, is_head, restart_at = make_trial(rng, t)
        Keff = max(K, 1)
        D = 5 * C
        xq_tab[:] = q.tolist()
        w_tab[:] = W[:Keff].reshape(-1).tolist()             # W[c][f] at c*D + f
        b_tab[:] = b[:Keff].tolist()
        want = GM.board_partial(q, W[:Keff], b, True)        # biases as written (zeros off the head)

        await FallingEdge(dut.clk)
        dut.cfg_n_ch.value = C
        dut.cfg_k.value = K
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        if restart_at is not None:
            cocotb.start_soon(pulse_start_later(dut, restart_at))   # must be ignored: busy
        got, w_seen, cycles, done_cycle = [], [], 0, None
        limit = Keff * (D + 1) + 50
        while done_cycle is None:
            await RisingEdge(dut.clk)
            await ReadOnly()
            cycles += 1
            assert cycles <= limit, f"trial {t} (C={C}, K={K}): no done after {limit} cycles"
            if int(dut.w_re.value):
                w_seen.append(int(dut.w_addr.value))
            if int(dut.score_valid.value):
                got.append((int(dut.score_row.value), dut.score.value.to_signed()))
            if int(dut.done.value):
                done_cycle = cycles
                assert int(dut.score_valid.value), f"trial {t}: done without the last row's score_valid"
        await RisingEdge(dut.clk)
        await ReadOnly()
        assert not int(dut.busy.value), f"trial {t}: busy still high after done"

        rows = [r for r, _ in got]
        assert rows == list(range(Keff)), f"trial {t} (C={C}, K={K}): rows {rows}, expected 0..{Keff - 1}"
        for r, s in got:
            assert s == want[r], f"trial {t} (C={C}, K={K}, head={is_head}): row {r} = {s}, expected {want[r]}"
        assert w_seen == list(range(Keff * D)), f"trial {t}: weight addresses not 0..{Keff * D - 1} in order"
        assert done_cycle == Keff * (D + 1) + 1, (f"trial {t} (C={C}, K={K}): done after {done_cycle} cycles, "
                                                  f"expected K*(D+1)+1 = {Keff * (D + 1) + 1}")
        n_rows += Keff
    dut._log.info(f"{TRIALS} trials, {n_rows} row sums match board_partial(); timing K*(D+1)+1 cycles in every "
                  f"trial; largest sum {max(GM.board_partial(np.full(40, -128), np.full((1, 40), -128), [0], True))}")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus
    rtl = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    runner = Icarus()
    build = Path(__file__).resolve().parent / ("sim_build_mac" if len(sys.argv) == 1 else "sim_build_mac_mut")
    runner.build(sources=[rtl / "emg_lda_mac.v"], hdl_toplevel="emg_lda_mac", build_dir=build,
                 always=True, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="emg_lda_mac", test_module="test_lda_mac", test_dir=Path(__file__).parent,
                build_dir=build)
