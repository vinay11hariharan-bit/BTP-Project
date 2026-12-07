"""
Back-end integration test (Phase 2d): emg_lda_mac + emg_chain_link on every board + emg_head_decide on
the head, wired as in tb/tb_backend.v, on 1, 2 and 3 boards, against the ML team's processor model.

For each board count, a model is trained on synthetic INT8 features with all 13 classes (12 gestures +
Rest) and quantized by quantize_rows() exactly as the ML pipeline does. The microcontroller's job is
played by the test: every board gets its columns of the weights, the head gets the biases (the others
zeros), the head gets the row shifts, the group table, the Rest row and group, T_REST and M = 4.
Then, for every split of the electrodes listed below, EMG_TRIALS read-outs (default 40):
  - each board gets its features and its strength sum, and starts at its own random time
  - the head's decision must equal processor_predict() (the ML team's model: label, and its group)
    and chain_decide() (the Phase 1 model); confirm-M must equal ConfirmState
Splits: 1 board: 8, 5. 2 boards: 8+4, 4+8, 6+6. 3 boards: 4+4+4, 8+8+8, 8+2+2.
Run (from RTL_v3/):   python3 tb/test_backend.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, FallingEdge, ReadOnly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_model as G                                    # noqa: E402

TRIALS = int(os.environ.get("EMG_TRIALS", 40))
SPLITS = {1: [(8,), (5,)], 2: [(8, 4), (4, 8), (6, 6)], 3: [(4, 4, 4), (8, 8, 8), (8, 2, 2)]}


def train(rng, C):
    """A 13-class model on synthetic INT8 features (one cluster per class), quantized as the ML pipeline."""
    D = 5 * C
    centres = rng.normal(0, 6.0, (G.K_ALL, D))
    X = np.vstack([centres[i] + rng.normal(0, 8.0, (120, D)) for i in range(G.K_ALL)])
    y = np.repeat(np.arange(G.K_ALL), 120)
    mq = G.quantize_rows(G.lda(*G.class_stats(np.clip(np.round(X), -128, 127), y)), 1.0)
    return mq, centres


async def mem_write(dut, board, sel, addr, data):
    await FallingEdge(dut.clk)
    dut.mem_we.value, dut.mem_board.value, dut.mem_sel.value = 1, board, sel
    dut.mem_addr.value, dut.mem_data.value = addr, int(data) & 0xFFFFFFFF
    await FallingEdge(dut.clk)
    dut.mem_we.value = 0


async def start_board(dut, j, delay, shadow):
    for _ in range(delay):
        await FallingEdge(dut.clk)
    shadow[0] |= 1 << j
    dut.start.value = shadow[0]
    await FallingEdge(dut.clk)
    shadow[0] &= ~(1 << j)
    dut.start.value = shadow[0]


@cocotb.test()
async def backend(dut):
    NB = int(os.environ["EMG_NB"])
    cocotb.start_soon(Clock(dut.clk, 1000, unit="ns").start())
    rng = np.random.default_rng(int(os.environ.get("EMG_SEED", 13)) + NB)
    for sig in ("start", "strength", "mem_we", "core_en", "in_valid"):
        getattr(dut, sig).value = 0
    n_dec = 0
    for split in SPLITS[NB]:
        C = sum(split)
        mq, centres = train(rng, C)
        be = G.chip_back_end_model(mq)
        K = len(be["cls"])
        T = 900 * C
        # reset, then the microcontroller's writes
        dut.rst_n.value = 0
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        dut.cfg_k.value = K
        dut.cfg_n_ch.value = sum(c << (5 * j) for j, c in enumerate(split))
        dut.cfg_sh.value = sum(int(v) << (4 * r) for r, v in enumerate(be["sh"]))
        dut.cfg_group.value = sum(int(v) << (3 * r) for r, v in enumerate(be["group_of_row"]))
        dut.cfg_rest_row.value = 15 if be["rest_row"] is None else be["rest_row"]
        dut.cfg_rest_group.value = be["rest_group"]
        dut.cfg_gate_en.value = 1
        dut.cfg_t_rest.value = T
        dut.cfg_confirm_m.value = G.CONFIRM_M
        for j, (f0, f1) in enumerate(G.split_features(5 * C, split)):
            Dj = f1 - f0
            for r in range(K):
                for f in range(Dj):
                    await mem_write(dut, j, 1, r * Dj + f, be["Wq"][r, f0 + f])      # W[r][f] at r*D_j + f
                await mem_write(dut, j, 2, r, be["bq"][r] if j == 0 else 0)
        cs = G.ConfirmState(G.CONFIRM_M)
        # read-outs: a class sticks for a few read-outs, so confirm-4 has something to confirm
        cls_now = int(rng.integers(0, G.K_ALL))
        Q, R = [], []
        for t in range(TRIALS):
            if rng.random() > 0.75:
                cls_now = int(rng.integers(0, G.K_ALL))
            Q.append(np.clip(np.round(centres[cls_now] + rng.normal(0, 6.0, 5 * C)), -128, 127).astype(np.int64))
            R.append(int(rng.integers(0, 2 * T)))
        ref = G.processor_predict(mq, np.array(Q), np.array(R) < T)
        for t in range(TRIALS):
            strengths = [int(v) for v in np.diff([0] + sorted(rng.integers(0, R[t] + 1, NB - 1).tolist()) + [R[t]])]
            label_g, group_g, rest_g = G.chain_decide(Q[t], be, split, strengths, T)
            assert label_g == ref[t], f"split {split} read-out {t}: Phase 1 model {label_g}, processor_predict {ref[t]}"
            for j, (f0, f1) in enumerate(G.split_features(5 * C, split)):
                for f in range(f1 - f0):
                    await mem_write(dut, j, 0, f, Q[t][f0 + f])
            await FallingEdge(dut.clk)
            dut.strength.value = sum((v & 0xFFFFFFFF) << (32 * j) for j, v in enumerate(strengths))
            dut.in_valid.value = 1
            shadow = [0]
            for j in range(NB):
                cocotb.start_soon(start_board(dut, j, int(rng.integers(0, 30)), shadow))
            got, cycles = None, 0
            while got is None:
                await RisingEdge(dut.clk)
                await ReadOnly()
                cycles += 1
                assert cycles < 3000, f"split {split} read-out {t}: no decision"
                if int(dut.dec_valid.value):
                    got = (int(dut.dec_row.value), int(dut.dec_group.value), bool(int(dut.dec_rest.value)))
            row, group, rest = got
            label = G.REST if rest else int(be["cls"][row])
            assert (label, group) == (int(ref[t]), int(G.GROUP_OF[ref[t]])), (
                f"{NB} boards, split {split}, read-out {t}: chip label {label} group {group}, "
                f"processor_predict {ref[t]} group {G.GROUP_OF[ref[t]]}")
            want_conf = cs.step(group)
            assert int(dut.conf_group.value) == want_conf, (f"split {split} read-out {t}: conf_group "
                                                            f"{int(dut.conf_group.value)}, ConfirmState {want_conf}")
            n_dec += 1
            await FallingEdge(dut.clk)
        dut._log.info(f"split {'+'.join(map(str, split))}: {TRIALS} decisions = processor_predict, confirm-4 = ConfirmState")
    dut._log.info(f"{NB} board(s): {n_dec} decisions, chip = processor_predict on every one")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus
    tb = Path(__file__).resolve().parent
    rtl = tb.parent
    for nb in (1, 2, 3):
        runner = Icarus()
        build = tb / f"sim_build_backend_{nb}"
        runner.build(sources=[rtl / "emg_lda_mac.v", rtl / "emg_chain_link.v", rtl / "emg_head_decide.v",
                              tb / "tb_backend.v"], hdl_toplevel="tb_backend", build_dir=build, always=True,
                     timescale=("1ns", "1ps"), parameters={"NB": nb})
        os.environ["EMG_NB"] = str(nb)
        runner.test(hdl_toplevel="tb_backend", test_module="test_backend", test_dir=tb, build_dir=build,
                    extra_env={"EMG_NB": str(nb)})
