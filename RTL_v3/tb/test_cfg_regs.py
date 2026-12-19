"""
Unit test for emg_cfg_regs alone: the classifier's settings (v3, Phase 3b, DESIGN.md D11).

The test plays the SPI slave's side: one write = a cfg_we pulse with cfg_addr / cfg_wdata, one read =
an rd_req pulse with rd_addr, and rd_data is taken one cycle later, exactly as emg_spi_slave does.
It also plays Stage 3's side: w_re / w_addr and b_re / b_addr, data one cycle later.

Tests:
  reset       reset values: K 13, row table all 0, Rest group 6 row 15, gate off, M 4, T_REST 0, command
              (0x7E4, v3 Phase 6) start 0 switch 0 speed shift 0 step 255, no settings error; the outputs
              (cfg_k, cfg_sh, cfg_group, ..., cfg_cmd_*, cfg_spd_*) and the read-back agree
  registers   EMG_TRIALS rounds (default 40) of random 32-bit values to K, Rest, gate, M, T_REST, the
              command word and the 13 rows: every output and every read-back = the written value cut to its
              width (K 4 bits, Rest 7, gate 1, M 4, T_REST 32, command 21, row 7 = {group 3, shift 4});
              decision (0x7E8, 22 bits) and chain position (0x7E9) read back their inputs; unused addresses
              next to the new ones (0x308, 0x40D, 0x41D, 0x7E5, 0x7EA) read 0 and writing them changes nothing
  memories    all 520 weights and 13 biases written with random values (twice), then read back over the
              settings read AND through Stage 3's ports (w_*, b_*), in random order: bit-exact
  lock        with cfg_lock = 1 (core running), writes to every new setting are ignored (outputs and
              memories unchanged), weight / bias reads over SPI give 0, Stage 3's ports still work;
              the team's settings (T_REST, C) are still written; cfg_lock = 0 and the writes work again
  k_range     K = 0, 14, 15, 255, 2^16 + 5: settings error, core_en off and the start refused; K = 1 or
              13 clears it; a bad K while running is ignored (locked) and leaves the core on
  models      a 13-class model (quantize_rows of the ML pipeline) for the splits 8, 8+4, 4+4+4: for every
              board j the writes of golden_model.board_writes(be, split, j) are applied after a reset;
              then K, the row shifts, the group table, Rest, gate, M, T_REST on the outputs and EVERY
              weight and bias Stage 3 reads = chip_back_end_model (bias 0 on every board but the head)
Run (from RTL_v3/):   python3 tb/test_cfg_regs.py        [folder]: run on other RTL (mutation check)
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
KMAX, NW = 13, 520
RESET = {G.ADDR_K: 13, G.ADDR_REST: (6 << 4) | 15, G.ADDR_GATE: 0, G.ADDR_M: 4, G.ADDR_T_REST: 0,
         G.ADDR_CMD: G.cmd_word(**G.CMD_RESET)}
WIDTH = {G.ADDR_K: 4, G.ADDR_REST: 7, G.ADDR_GATE: 1, G.ADDR_M: 4, G.ADDR_T_REST: 32, G.ADDR_CMD: 21}
CFG_ERR_FLAG_ADDR = 0x7F1                                    # core_en reads here


async def setup(dut):
    """Clock, inputs idle, reset."""
    cocotb.start_soon(Clock(dut.clk, 1000, unit="ns").start())
    for sig in ("cfg_we", "rd_req", "norm_re", "w_re", "b_re", "cfg_lock"):
        getattr(dut, sig).value = 0
    for sig in ("cfg_addr", "cfg_wdata", "rd_addr", "norm_addr", "w_addr", "b_addr", "status", "rest_sum",
                "dec_info", "chain_pos"):
        getattr(dut, sig).value = 0
    dut.rst_n.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def write(dut, addr, val):
    """One settings write (one cfg_we pulse), driven between clock edges."""
    await FallingEdge(dut.clk)
    dut.cfg_we.value, dut.cfg_addr.value, dut.cfg_wdata.value = 1, addr, int(val) & 0xFFFFFFFF
    await FallingEdge(dut.clk)
    dut.cfg_we.value = 0


async def read(dut, addr):
    """One settings read: rd_req pulse, rd_data one cycle later."""
    await FallingEdge(dut.clk)
    dut.rd_req.value, dut.rd_addr.value = 1, addr
    await FallingEdge(dut.clk)
    dut.rd_req.value = 0
    await ReadOnly()
    v = int(dut.rd_data.value)
    await FallingEdge(dut.clk)
    return v


async def mac_read(dut, mem, addr):
    """Stage 3's read of the weight ('w') or bias ('b') memory: data one cycle later."""
    await FallingEdge(dut.clk)
    getattr(dut, mem + "_re").value, getattr(dut, mem + "_addr").value = 1, addr
    await FallingEdge(dut.clk)
    getattr(dut, mem + "_re").value = 0
    await ReadOnly()
    v = int(getattr(dut, mem + "_data").value)
    await FallingEdge(dut.clk)
    return v


def outputs(dut):
    """Everything emg_head_decide / emg_chain_link / emg_lda_mac see, as plain ints and lists."""
    sh, gr = int(dut.cfg_sh.value), int(dut.cfg_group.value)
    return dict(k=int(dut.cfg_k.value), sh=[(sh >> 4 * r) & 15 for r in range(KMAX)],
                group=[(gr >> 3 * r) & 7 for r in range(KMAX)], rest_row=int(dut.cfg_rest_row.value),
                rest_group=int(dut.cfg_rest_group.value), gate=int(dut.cfg_gate_en.value),
                m=int(dut.cfg_confirm_m.value), t_rest=int(dut.cfg_t_rest.value),
                cmd=dict(start=int(dut.cfg_cmd_start.value), switch=int(dut.cfg_cmd_switch.value),
                         spd_sh=int(dut.cfg_spd_sh.value), spd_step=int(dut.cfg_spd_step.value)))


def want_outputs(regs, rows):
    return dict(k=regs[G.ADDR_K] & 15, sh=[v & 15 for v in rows], group=[(v >> 4) & 7 for v in rows],
                rest_row=regs[G.ADDR_REST] & 15, rest_group=(regs[G.ADDR_REST] >> 4) & 7,
                gate=regs[G.ADDR_GATE] & 1, m=regs[G.ADDR_M] & 15, t_rest=regs[G.ADDR_T_REST],
                cmd=dict(start=regs[G.ADDR_CMD] & 15, switch=(regs[G.ADDR_CMD] >> 4) & 15,
                         spd_sh=(regs[G.ADDR_CMD] >> 8) & 31, spd_step=(regs[G.ADDR_CMD] >> 13) & 255))


async def check_all(dut, regs, rows, tag):
    """Outputs and read-back of every new register agree with what was written."""
    got, want = outputs(dut), want_outputs(regs, rows)
    assert got == want, f"{tag}: outputs {got}, expected {want}"
    for a, v in regs.items():
        r = await read(dut, a)
        assert r == v & ((1 << WIDTH[a]) - 1), f"{tag}: read {a:#x} = {r:#x}, wrote {v:#x} (width {WIDTH[a]})"
    for r_i, v in enumerate(rows):
        r = await read(dut, G.ADDR_ROW + r_i)
        assert r == v & 0x7F, f"{tag}: read row {r_i} ({G.ADDR_ROW + r_i:#x}) = {r:#x}, wrote {v:#x}"


@cocotb.test()
async def reset(dut):
    await setup(dut)
    await check_all(dut, dict(RESET), [0] * KMAX, "reset")
    assert int(dut.cfg_err.value) == 0, "reset: settings error set"
    dut._log.info("reset values: K 13, rows 0, Rest group 6 row 15 (none), gate off, M 4, T_REST 0, command start 0 "
                  "switch 0 shift 0 step 255, no error")


@cocotb.test()
async def registers(dut):
    await setup(dut)
    rng = np.random.default_rng(int(os.environ.get("EMG_SEED", 3)))
    regs, rows = dict(RESET), [0] * KMAX
    for t in range(TRIALS):
        for a in regs:
            v = int(rng.integers(0, 1 << 32))
            if a == G.ADDR_K:                                 # keep K valid here (k_range tests the rest)
                v = (v & ~0xF) | int(rng.integers(1, 14))
                v = v if v <= 13 else int(rng.integers(1, 14))
            await write(dut, a, v)
            regs[a] = v
        for r in rng.permutation(KMAX):
            v = int(rng.integers(0, 1 << 32))
            await write(dut, G.ADDR_ROW + int(r), v)
            rows[int(r)] = v
        dec, pos = int(rng.integers(0, 1 << 22)), int(rng.integers(0, 16))
        dut.dec_info.value, dut.chain_pos.value = dec, pos
        await check_all(dut, regs, rows, f"round {t}")
        assert await read(dut, G.ADDR_DECISION) == dec, f"round {t}: decision register (0x7E8)"
        assert await read(dut, G.ADDR_CHAIN_POS) == pos, f"round {t}: chain position register (0x7E9)"
        assert int(dut.cfg_err.value) == 0, f"round {t}: settings error with a valid K"
    before = outputs(dut)
    for a in (0x308, 0x40D, 0x41D, 0x7E5, 0x7EA):
        await write(dut, a, 0x7F)
        assert await read(dut, a) == 0, f"unused address {a:#x} does not read 0"
    assert outputs(dut) == before, "writing unused addresses changed a setting"
    dut._log.info(f"{TRIALS} rounds of random values: K, Rest, gate, M, T_REST (32 bits), command and the 13 rows keep "
                  f"exactly their widths on the outputs and the read-back; 0x7E8 / 0x7E9 read their inputs; "
                  f"neighbouring unused addresses read 0 and change nothing")


async def fill_memories(dut, rng):
    w = rng.integers(0, 256, NW).tolist()
    b = rng.integers(0, 1 << 32, KMAX).tolist()
    for i in rng.permutation(NW):
        await write(dut, G.ADDR_W + int(i), w[int(i)] | (int(rng.integers(0, 1 << 24)) << 8))   # high bits ignored
    for i in rng.permutation(KMAX):
        await write(dut, G.ADDR_B + int(i), b[int(i)])
    return w, b


async def check_memories(dut, w, b, rng, tag, spi=True):
    for i in rng.permutation(NW):
        i = int(i)
        assert await mac_read(dut, "w", i) == w[i], f"{tag}: Stage 3 reads W[{i}] wrong"
        if spi:
            assert await read(dut, G.ADDR_W + i) == w[i], f"{tag}: settings read of W[{i}] ({G.ADDR_W + i:#x}) wrong"
    for i in rng.permutation(KMAX):
        i = int(i)
        assert await mac_read(dut, "b", i) == b[i], f"{tag}: Stage 3 reads b[{i}] wrong"
        if spi:
            assert await read(dut, G.ADDR_B + i) == b[i], f"{tag}: settings read of b[{i}] ({G.ADDR_B + i:#x}) wrong"


@cocotb.test()
async def memories(dut):
    await setup(dut)
    rng = np.random.default_rng(5)
    for rnd in range(2):
        w, b = await fill_memories(dut, rng)
        await check_memories(dut, w, b, rng, f"fill {rnd}")
    dut._log.info("520 weights and 13 biases, written twice in random order: read back bit-exact over SPI and "
                  "through Stage 3's ports (bits above 8 of a weight write ignored)")


@cocotb.test()
async def lock(dut):
    await setup(dut)
    rng = np.random.default_rng(7)
    w, b = await fill_memories(dut, rng)
    regs = {G.ADDR_K: 9, G.ADDR_REST: 0x35, G.ADDR_GATE: 1, G.ADDR_M: 7, G.ADDR_T_REST: 12345,
            G.ADDR_CMD: G.cmd_word(4, 8, 11, 43)}
    rows = [int(v) for v in rng.integers(0, 128, KMAX)]
    for a, v in regs.items():
        await write(dut, a, v)
    for r, v in enumerate(rows):
        await write(dut, G.ADDR_ROW + r, v)
    await FallingEdge(dut.clk)
    dut.cfg_lock.value = 1                                    # the core runs
    for a in (G.ADDR_K, G.ADDR_REST, G.ADDR_GATE, G.ADDR_M, G.ADDR_CMD):
        await write(dut, a, 0)
    for r in range(KMAX):
        await write(dut, G.ADDR_ROW + r, 0x7F)
    for i in range(0, NW, 7):
        await write(dut, G.ADDR_W + i, w[i] ^ 0xFF)
    for i in range(KMAX):
        await write(dut, G.ADDR_B + i, b[i] ^ 0xFFFFFFFF)
    await write(dut, G.ADDR_T_REST, 777)                      # the team's settings: not locked
    regs[G.ADDR_T_REST] = 777
    await write(dut, 0x7F0, 5)
    assert await read(dut, 0x7F0) == 5, "lock: C (0x7F0) not written while running (it is not locked)"
    got, want = outputs(dut), want_outputs(regs, rows)
    assert got == want, f"lock: a write while running changed a setting: {got}, expected {want}"
    for i in range(0, NW, 7):
        assert await read(dut, G.ADDR_W + i) == 0, f"lock: settings read of W[{i}] while running is not 0"
    assert await read(dut, G.ADDR_B) == 0, "lock: settings read of b[0] while running is not 0"
    await check_memories(dut, w, b, rng, "lock", spi=False)  # Stage 3 still reads the old model
    await FallingEdge(dut.clk)
    dut.cfg_lock.value = 0
    await write(dut, G.ADDR_M, 2)
    regs[G.ADDR_M] = 2
    await write(dut, G.ADDR_W + 3, 0x5A)
    w[3] = 0x5A
    await check_all(dut, regs, rows, "after unlock")
    await check_memories(dut, w, b, rng, "after unlock")
    dut._log.info("while running every new setting, weight and bias write is ignored and the memories read 0 over "
                  "SPI (Stage 3 still reads the model unchanged); T_REST and C are still written; unlocked, "
                  "writes work again")


@cocotb.test()
async def k_range(dut):
    await setup(dut)
    for bad in (0, 14, 15, 255, (1 << 16) + 5):
        await write(dut, 0x7F1, 1)
        assert int(dut.core_en.value) == 1
        await write(dut, G.ADDR_K, bad)
        assert int(dut.cfg_err.value) == 1, f"K = {bad} did not set the settings error"
        assert int(dut.core_en.value) == 0, f"K = {bad} did not stop the core"
        await write(dut, 0x7F1, 1)
        assert int(dut.core_en.value) == 0, f"K = {bad}: start accepted"
        good = 1 if bad % 2 else 13
        await write(dut, G.ADDR_K, good)
        assert int(dut.cfg_err.value) == 0, f"K = {good} did not clear the settings error"
    await write(dut, 0x7F1, 1)
    await FallingEdge(dut.clk)
    dut.cfg_lock.value = 1
    await write(dut, G.ADDR_K, 0)
    assert int(dut.cfg_err.value) == 0 and int(dut.core_en.value) == 1 and int(dut.cfg_k.value) == good, \
        f"a bad K written while running was not ignored (K = {int(dut.cfg_k.value)}, expected {good})"
    dut._log.info("K = 0, 14, 15, 255, 65541: settings error, core stopped, start refused; K = 1 / 13 clear it; "
                  "a bad K while running is ignored")


def train(rng, C):
    """A 13-class model on synthetic INT8 features, quantized as the ML pipeline does (as test_backend.py)."""
    D = 5 * C
    centres = rng.normal(0, 6.0, (G.K_ALL, D))
    X = np.vstack([centres[i] + rng.normal(0, 8.0, (120, D)) for i in range(G.K_ALL)])
    y = np.repeat(np.arange(G.K_ALL), 120)
    return G.quantize_rows(G.lda(*G.class_stats(np.clip(np.round(X), -128, 127), y)), 1.0)


@cocotb.test()
async def models(dut):
    cocotb.start_soon(Clock(dut.clk, 1000, unit="ns").start())
    rng = np.random.default_rng(11)
    n_boards = 0
    for split in ((8,), (8, 4), (4, 4, 4)):
        be = G.chip_back_end_model(train(rng, sum(split)))
        K, t_rest = len(be["cls"]), 900 * sum(split)
        for j, (f0, f1) in enumerate(G.split_features(5 * sum(split), split)):
            for sig in ("cfg_we", "rd_req", "norm_re", "w_re", "b_re", "cfg_lock"):
                getattr(dut, sig).value = 0
            dut.rst_n.value = 0
            await RisingEdge(dut.clk)
            await RisingEdge(dut.clk)
            await FallingEdge(dut.clk)
            dut.rst_n.value = 1
            cw = G.cmd_word(G.CMD_START, G.CMD_SWITCH, 9 + j, G.SPD_STEP)
            writes = G.board_writes(be, split, j, t_rest, cmd=cw)
            for a, v in writes:
                await write(dut, a, v)
            o = outputs(dut)
            tag = f"split {'+'.join(map(str, split))} board {j}"
            assert o["k"] == K, f"{tag}: K {o['k']}, expected {K}"
            assert o["sh"][:K] == [int(v) for v in be["sh"]], f"{tag}: row shifts {o['sh'][:K]}, expected {list(be['sh'])}"
            assert o["group"][:K] == [int(v) for v in be["group_of_row"]], f"{tag}: group table {o['group'][:K]}"
            assert o["rest_row"] == (15 if be["rest_row"] is None else be["rest_row"]), f"{tag}: Rest row {o['rest_row']}"
            assert o["rest_group"] == be["rest_group"] and o["gate"] == 1 and o["m"] == G.CONFIRM_M, f"{tag}: {o}"
            assert o["cmd"] == dict(start=G.CMD_START, switch=G.CMD_SWITCH, spd_sh=9 + j, spd_step=G.SPD_STEP), \
                f"{tag}: command settings {o['cmd']}"
            assert o["t_rest"] == t_rest, f"{tag}: T_REST {o['t_rest']}, expected {t_rest}"
            Dj = f1 - f0
            for r in range(K):
                for f in range(Dj):
                    got = await mac_read(dut, "w", r * Dj + f)
                    want = int(be["Wq"][r, f0 + f])
                    assert got - 256 * (got >> 7) == want, f"{tag}: Stage 3 reads W[{r}][{f}] = {got}, expected {want}"
                got = await mac_read(dut, "b", r)
                want = int(be["bq"][r]) if j == 0 else 0
                assert got - (1 << 32) * (got >> 31) == want, f"{tag}: Stage 3 reads b[{r}] = {got}, expected {want}"
            assert int(dut.cfg_err.value) == 0, f"{tag}: settings error"
            n_boards += 1
            dut._log.info(f"{tag}: {len(writes)} writes from board_writes(); K = {K}, shifts {o['sh'][:K]}, groups "
                          f"{o['group'][:K]}, Rest row {o['rest_row']}, and all {K * Dj} weights and {K} biases "
                          f"as Stage 3 reads them = chip_back_end_model")
    dut._log.info(f"{n_boards} boards over 3 splits loaded with golden_model.board_writes(): chip = model")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus, get_results
    rtl = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    build = Path(__file__).resolve().parent / ("sim_build_cfg" if len(sys.argv) == 1 else "sim_build_cfg_mut")
    runner = Icarus()
    runner.build(sources=[rtl / "emg_cfg_regs.v", rtl / "emg_tp_ram.v", rtl / "emg_clk_gate.v"], hdl_toplevel="emg_cfg_regs",
                 build_dir=build, always=True, timescale=("1ns", "1ps"))
    results = runner.test(hdl_toplevel="emg_cfg_regs", test_module="test_cfg_regs",
                          test_dir=Path(__file__).parent, build_dir=build)
    _, failed = get_results(Path(results))
    sys.exit(1 if failed else 0)
