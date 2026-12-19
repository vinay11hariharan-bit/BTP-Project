"""
Unit test for emg_head_decide (the head's decision unit, v3) against golden_model.head_decide() and
golden_model.ConfirmState. Phase 2d (DESIGN.md).

The test plays the board chain's totals into the block (tot_valid / tot_idx / tot_val / tot_last) and
checks every decision. EMG_RUNS runs (default 100), each with fresh random settings and a reset:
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
  command    (v3 Phase 6) (cmd_group, cmd_speed) = CommandState.step(conf_group, S), with random start /
             switch counts (0..15), speed shift (0..31) and step (0..255; some runs the reset values, some
             the product values); an invalid read-out leaves them unchanged. Strengths near the speed
             shift's saturation point are played on purpose.
  PWM        between decisions, cmd_pwm is high for exactly cmd_speed of 256 consecutive cycles (checked on
             some decisions)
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

RUNS = int(os.environ.get("EMG_RUNS", 100))             # (not EMG_TRIALS: the command needs about 100 runs)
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
    if r % 4 == 0:
        cmd = dict(GM.CMD_RESET)
    elif r % 4 == 1:
        cmd = dict(start=GM.CMD_START, switch=GM.CMD_SWITCH, spd_sh=int(rng.integers(8, 16)), spd_step=GM.SPD_STEP)
    elif r % 4 == 2:                                   # switch 0: direct changes of the moving group, slow ramp
        cmd = dict(start=int(rng.integers(0, 4)), switch=0, spd_sh=int(rng.integers(0, 5)),
                   spd_step=int(rng.integers(10, 61)))
    else:
        cmd = dict(start=int(rng.integers(0, 16)), switch=int(rng.integers(0, 16)), spd_sh=int(rng.integers(0, 32)),
                   spd_step=int(rng.integers(0, 256)))
    return dict(K=K, sh=sh, group=group, rest_row=rest_row, rest_group=6, gate=gate, t_rest=t_rest, M=M, cmd=cmd)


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
    if kind == 3:                                      # around the speed's saturation point (255 << spd_sh)
        R = max(0, min(LIM, (255 << s["cmd"]["spd_sh"]) + int(rng.integers(-300, 300))))
    elif kind == 4 and rng.random() < 0.5:             # the full 31-bit range
        R = int(rng.integers(0, LIM + 1))
    return [int(v) for v in D], max(R, 0)


@cocotb.test()
async def head_decide(dut):
    cocotb.start_soon(Clock(dut.clk, 1000, unit="ns").start())
    rng = np.random.default_rng(int(os.environ.get("EMG_SEED", 11)))
    n_dec = n_rest = n_conf_changes = n_ties = n_cmd_changes = n_speed_mid = n_pwm = 0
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
        dut.cfg_cmd_start.value = s["cmd"]["start"]
        dut.cfg_cmd_switch.value = s["cmd"]["switch"]
        dut.cfg_spd_sh.value = s["cmd"]["spd_sh"]
        dut.cfg_spd_step.value = s["cmd"]["spd_step"]
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        cs = GM.ConfirmState(max(s["M"], 1))
        cm = GM.CommandState(**s["cmd"])
        conf = GM.GROUP_NONE
        cmd = (GM.HOLD, 0)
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
                newc = cm.step(conf, R)
                n_cmd_changes += int(newc[0] != cmd[0])
                n_speed_mid += int(0 < newc[1] < 255)
                cmd = newc
                n_dec += 1
                n_rest += int(rest)
                n_ties += int(d % 6 == 1)
            else:
                assert got is None, f"run {r} decision {d}: dec_valid for an invalid read-out"
            assert int(dut.conf_group.value) == conf, (f"run {r} decision {d}: conf_group {int(dut.conf_group.value)}, "
                                                      f"golden {conf} (M={s['M']}, valid={valid})")
            got_c = (int(dut.cmd_group.value), int(dut.cmd_speed.value))
            assert got_c == cmd, (f"run {r} decision {d}: (cmd_group, cmd_speed) {got_c}, golden {cmd} "
                                  f"(conf {conf}, S={R}, settings {s['cmd']}, valid={valid})")
            if d % 7 == 3:                                             # the PWM over one full period
                await FallingEdge(dut.clk)
                high = 0
                for _ in range(256):
                    await ReadOnly()
                    high += int(dut.cmd_pwm.value)
                    await FallingEdge(dut.clk)
                assert high == cmd[1], f"run {r} decision {d}: cmd_pwm high {high} of 256 cycles, cmd_speed {cmd[1]}"
                n_pwm += 1
    dut._log.info(f"{RUNS} runs, {n_dec} decisions = head_decide() ({n_rest} on the strength gate, {n_ties} with a "
                  f"tie); confirm-M = ConfirmState ({n_conf_changes} changes of the confirmed group); command = "
                  f"CommandState ({n_cmd_changes} changes of cmd_group, {n_speed_mid} speeds between 0 and 255); "
                  f"cmd_pwm duty = cmd_speed on {n_pwm} periods")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus
    rtl = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    runner = Icarus()
    build = Path(__file__).resolve().parent / ("sim_build_head" if len(sys.argv) == 1 else "sim_build_head_mut")
    runner.build(sources=[rtl / "emg_head_decide.v"], hdl_toplevel="emg_head_decide", build_dir=build,
                 always=True, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="emg_head_decide", test_module="test_head_decide", test_dir=Path(__file__).parent,
                build_dir=build)
