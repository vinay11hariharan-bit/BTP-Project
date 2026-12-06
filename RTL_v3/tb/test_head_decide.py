"""
Unit test for emg_head_decide (the head's decision unit, v3) against golden_model.head_decide() and
golden_model.ConfirmState. Phase 2d (DESIGN.md).

The test plays the board chain's totals into the block (tot_valid / tot_idx / tot_val / tot_last) and
checks every decision. EMG_RUNS runs (default 40), each with fresh random settings and a reset:
  settings  K 1..13; row shifts 0..15 (some runs all 0, some all 15, the rest random); a random group
            table; a Rest row (or none: 15); the strength gate on or off; T_REST; M 0..15 (0 acts as 1)
  decisions 60 per run. The winning row "sticks" from one decision to the next with probability 0.7,
            so confirm-M sees runs of equal groups. Some decisions use full-range 32-bit totals (the
            47-bit comparison), some have two rows tied after their shifts, some have the strength
            exactly at T_REST - 1, T_REST or T_REST + 1. About 10 % of read-outs are not valid (warm-up).
For EVERY read-out it checks:
  valid      dec_valid pulses once, one cycle after the strength word, if and only if the read-out is valid
  decision   (row, group, rest) = head_decide()  (row 15 when the gate fires and the model has no Rest row)
  confirm    conf_group after the decision = ConfirmState.step(group) (7 before the first confirmed group);
             an invalid read-out leaves it unchanged
Run (from RTL_v3/):   python3 tb/test_head_decide.py        [folder]: run on other RTL (mutation check)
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

RUNS = int(os.environ.get("EMG_RUNS", os.environ.get("EMG_TRIALS", 40)))
DEC_PER_RUN = 60
LIM = (1 << 31) - 1


def make_settings(rng, r):
    K = int(rng.integers(1, 14))
    if r % 5 == 0:
        sh = np.zeros(13, np.int64)
    elif r % 5 == 1:
        sh = np.full(13, 15, np.int64)
    else:
        sh = rng.integers(0, 16, 13)
    group = rng.integers(0, 7, 13)
    rest_row = int(rng.integers(0, K)) if rng.random() < 0.7 else None
    gate = bool(rng.random() < 0.8)
    t_rest = int(rng.integers(0, 1 << 22))
    M = int(rng.integers(0, 16))
    return dict(K=K, sh=sh, group=group, rest_row=rest_row, rest_group=6, gate=gate, t_rest=t_rest, M=M)


def make_totals(rng, s, target, d):
    """K row totals and a strength sum for one read-out."""
    K, sh = s["K"], s["sh"]
    kind = d % 6
    if kind == 0:                                      # full 32-bit range: the 47-bit comparison
        D = rng.integers(-LIM - 1, LIM + 1, K)
    else:                                              # target row wins clearly
        D = rng.integers(-1000, 1001, K)
        D[target] = 1 << 30
    if kind == 1 and K >= 2:                           # a tie after the shifts, between two rows
        a, b = sorted(rng.choice(K, 2, replace=False).tolist())
        v = int(rng.integers(1, 1 << 5))
        # make D_a << sh_a == D_b << sh_b (both at most 2^20) and larger than everything else
        if sh[a] >= sh[b]:
            D[a], D[b] = v, v << int(sh[a] - sh[b])
        else:
            D[a], D[b] = v << int(sh[b] - sh[a]), v
        for c in range(K):
            if c not in (a, b):
                D[c] = -(1 << 20)
    T = s["t_rest"]
    R = int(rng.choice([T - 1, T, T + 1, 0, int(rng.integers(0, 1 << 23))])) if kind == 2 else int(rng.integers(0, 1 << 23))
    return [int(v) for v in D], max(R, 0)


@cocotb.test()
async def head_decide(dut):
    cocotb.start_soon(Clock(dut.clk, 1000, unit="ns").start())
    rng = np.random.default_rng(int(os.environ.get("EMG_SEED", 11)))
    n_dec = n_rest = n_conf_changes = n_ties = 0
    for r in range(RUNS):
        s = make_settings(rng, r)
        await FallingEdge(dut.clk)                    # leave the read-only phase of the last check
        dut.rst_n.value = 0
        dut.tot_valid.value = 0
        dut.tot_last.value = 0
        dut.in_valid.value = 0
        dut.cfg_sh.value = sum(int(v) << (4 * c) for c, v in enumerate(s["sh"]))
        dut.cfg_group.value = sum(int(v) << (3 * c) for c, v in enumerate(s["group"]))
        dut.cfg_rest_row.value = 15 if s["rest_row"] is None else s["rest_row"]
        dut.cfg_rest_group.value = s["rest_group"]
        dut.cfg_gate_en.value = int(s["gate"])
        dut.cfg_t_rest.value = s["t_rest"]
        dut.cfg_confirm_m.value = s["M"]
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        cs = GM.ConfirmState(max(s["M"], 1))
        conf = GM.GROUP_NONE
        target = int(rng.integers(0, s["K"]))
        for d in range(DEC_PER_RUN):
            if rng.random() > 0.7:
                target = int(rng.integers(0, s["K"]))
            D, R = make_totals(rng, s, target, d)
            valid = bool(rng.random() < 0.9)
            row, group, rest = GM.head_decide(D, R, s["sh"], s["t_rest"], s["gate"], s["rest_row"],
                                              s["group"], s["rest_group"])
            row = 15 if row is None else row
            words = [(c, v, 0) for c, v in enumerate(D)] + [(s["K"], R, 1)]
            got = None
            for idx, val, last in words:
                for _ in range(int(rng.integers(0, 4))):               # gaps between words
                    await FallingEdge(dut.clk)
                await FallingEdge(dut.clk)
                dut.tot_valid.value = 1
                dut.tot_idx.value = idx
                dut.tot_val.value = val & 0xFFFFFFFF
                dut.tot_last.value = last
                dut.in_valid.value = int(valid)
                await FallingEdge(dut.clk)
                dut.tot_valid.value = 0
                dut.tot_last.value = 0
                await ReadOnly()
                if int(dut.dec_valid.value):
                    got = (int(dut.dec_row.value), int(dut.dec_group.value), bool(int(dut.dec_rest.value)))
                    assert last, f"run {r} decision {d}: dec_valid before the strength word"
            if valid:
                assert got is not None, f"run {r} decision {d}: no dec_valid for a valid read-out"
                assert got == (row, group, rest), (f"run {r} decision {d}: chip (row, group, rest) = {got}, "
                                                   f"golden {(row, group, rest)}; D={D} sh={s['sh'][:s['K']].tolist()} "
                                                   f"R={R} T={s['t_rest']} gate={s['gate']}")
                new = cs.step(group)
                n_conf_changes += int(new != conf)
                conf = new
                n_dec += 1
                n_rest += int(rest)
                n_ties += int(d % 6 == 1)
            else:
                assert got is None, f"run {r} decision {d}: dec_valid for an invalid read-out"
            assert int(dut.conf_group.value) == conf, (f"run {r} decision {d}: conf_group {int(dut.conf_group.value)}, "
                                                      f"golden {conf} (M={s['M']}, valid={valid})")
    dut._log.info(f"{RUNS} runs, {n_dec} decisions = head_decide() ({n_rest} on the strength gate, {n_ties} with a "
                  f"tie); confirm-M = ConfirmState ({n_conf_changes} changes of the confirmed group)")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus
    rtl = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    runner = Icarus()
    build = Path(__file__).resolve().parent / ("sim_build_head" if len(sys.argv) == 1 else "sim_build_head_mut")
    runner.build(sources=[rtl / "emg_head_decide.v"], hdl_toplevel="emg_head_decide", build_dir=build,
                 always=True, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="emg_head_decide", test_module="test_head_decide", test_dir=Path(__file__).parent,
                build_dir=build)
