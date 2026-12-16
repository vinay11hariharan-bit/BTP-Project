"""
Phase 5a: the v3 FPGA bench in simulation, driven through its AXI port by the SAME host code that runs on
the PYNQ (fpga_v3/host/fpga_host_v3.py), with a cocotb AXI4-Lite master in place of PYNQ's MMIO.

The bench (fpga_v3/rtl/emg_axi_v3.v) holds 1-3 UNMODIFIED v3 chips (RTL_v3/emg_top.v), each with a
synthesizable ADS1299 emulator, the microcontroller's SPI master, the sample ring buffer and the decision
log. It is built here with a 256-sample ring (the FPGA build uses 4096), so a few seconds of EMG wrap the
ring many times and the refill logic is really tested.

For every split in EMG_SPLITS it runs a whole trial and checks:
  * every decision of the head (row, group, rest, confirmed group, read from 0x7E8 by the bench's SPI master
    after each decision) = the golden model's (make_fpga_trial.golden: ChipRef -> chain -> head_decide ->
    ConfirmState), and the decision pins (conf_group, dec_rest) = the register
  * every ADS1299 emulator received exactly the ADS1299 setup bytes
  * no underrun, no decision overlap, no chain stall on any chip; C and K read back from every chip

Input: a case file (RTL_v3/tb/cases/..., e.g. made by RTL_v3/tb/fors_v3.py --case 6 --trial 1).
Run (from the repository root):
    python3 fpga_v3/sim/test_fpga_v3.py RTL_v3/tb/cases/fors_s6_t1.npz 8 4+4        (~10 min)
    EMG_SECONDS=2 python3 fpga_v3/sim/test_fpga_v3.py <case> 8+4 4+4+4
    EMG_CONTROL=1 EMG_SECONDS=1.5 python3 fpga_v3/sim/test_fpga_v3.py <case> 8     (negative control)
    python3 fpga_v3/sim/test_fpga_v3.py --calib <calib trial> 4+4     calibration in the loop (Phase 5d):
        the chips run the calibration recording; after every read-out the host reads each chip's raw frame
        (SPI 0x04); the MCU firmware (mcu_fw/calib.c, compiled here) computes method C from them; its
        settings must equal the Python pipeline's (cal_expected), and the test recording run with them must
        give every expected decision (make_calib_trial.py makes the trial)
"""
import os
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, FallingEdge, ClockCycles, Timer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "fpga_v3" / "host"), str(ROOT / "RTL_v3" / "tb")]
import fpga_host_v3 as H                                          # noqa: E402
import make_fpga_trial as MT                                      # noqa: E402
import calib_fw as CF                                             # noqa: E402

RING_LOG2_SIM = int(os.environ.get("EMG_RING_LOG2", 8))


class AxiLite:
    """A minimal AXI4-Lite master on the dut's s_axi_* pins (drives on falling edges)."""

    def __init__(self, dut):
        self.d = dut
        self.clk = dut.s_axi_aclk
        for s in ("awvalid", "wvalid", "bready", "arvalid", "rready"):
            getattr(dut, "s_axi_" + s).value = 0
        dut.s_axi_awprot.value = dut.s_axi_arprot.value = 0
        dut.s_axi_wstrb.value = 0xF
        self.n = 0
        self.posted = os.environ.get("EMG_POSTED", "1") == "1"   # posted writes, as the PYNQ's ARM does

    async def write(self, addr, value):
        d = self.d
        await FallingEdge(self.clk)
        if self.posted:                                   # the previous write's response may still be pending
            while int(d.s_axi_bvalid.value):
                await FallingEdge(self.clk)
        d.s_axi_awaddr.value, d.s_axi_awvalid.value = addr, 1
        d.s_axi_wdata.value, d.s_axi_wvalid.value = int(value) & 0xFFFFFFFF, 1
        d.s_axi_bready.value = 1
        aw = w = False
        while not (aw and w):
            aw_now = not aw and int(d.s_axi_awready.value)
            w_now = not w and int(d.s_axi_wready.value)
            await RisingEdge(self.clk)
            aw, w = aw or aw_now, w or w_now
            await FallingEdge(self.clk)
            if aw:
                d.s_axi_awvalid.value = 0
            if w:
                d.s_axi_wvalid.value = 0
        self.n += 1
        if self.posted:                                   # like the Zynq: the CPU goes on at once (bready stays 1)
            return
        while not int(d.s_axi_bvalid.value):
            await FallingEdge(self.clk)
        await RisingEdge(self.clk)
        await FallingEdge(self.clk)
        d.s_axi_bready.value = 0

    async def read(self, addr):
        d = self.d
        await FallingEdge(self.clk)
        d.s_axi_araddr.value, d.s_axi_arvalid.value = addr, 1
        d.s_axi_rready.value = 1
        while True:
            ok = int(d.s_axi_arready.value)
            await RisingEdge(self.clk)
            if ok:
                break
            await FallingEdge(self.clk)
        await FallingEdge(self.clk)
        d.s_axi_arvalid.value = 0
        while not int(d.s_axi_rvalid.value):
            await FallingEdge(self.clk)
        v = int(d.s_axi_rdata.value)
        await RisingEdge(self.clk)
        await FallingEdge(self.clk)
        d.s_axi_rready.value = 0
        self.n += 1
        return v

    async def write_block(self, addr, words):
        """The ring buffer's 16-word rows carry 12 used words; the 4 padding words are skipped here (on the
        PYNQ the whole block is one fast memory copy)."""
        full = os.environ.get("EMG_FULL_BLOCK") == "1"            # all 16 words per sample, as the PYNQ writes
        for i, v in enumerate(words):
            if full or (i % 16) < 12:
                await self.write(addr + 4 * i, int(v))


async def start(dut):
    cocotb.start_soon(Clock(dut.s_axi_aclk, 1000, unit="ns").start())       # 1 MHz: the chips' real time
    dut.s_axi_aresetn.value = 0
    await ClockCycles(dut.s_axi_aclk, 5)
    dut.s_axi_aresetn.value = 1
    await ClockCycles(dut.s_axi_aclk, 2)
    return AxiLite(dut)


def calib_test_trial(trial, split, writes):
    """The test run's settings: front end + the firmware's settings + the ADS1299 setup."""
    name = "+".join(map(str, split))
    t = dict(trial)
    for j in range(len(split)):
        t[f"w_{name}_{j}"] = np.concatenate([trial[f"fe_{name}_{j}"], writes[j], trial[f"tail_{name}_{j}"]])
    return t


@cocotb.test(skip=os.environ.get("EMG_CALIB") is None)
async def calib_v3(dut):
    """Phase 5d: calibration in the loop through the whole FPGA design."""
    bus = await start(dut)
    bench = H.Bench(bus, log=dut._log.info)
    bench.race_safe = os.environ.get("EMG_RACE_SAFE", "1") == "1"
    bench.refill_chunk = int(os.environ.get("EMG_REFILL_CHUNK", 128))
    trial = dict(np.load(os.environ["EMG_CALIB"]))
    fw = CF.firmware(trial)

    async def poll():
        await ClockCycles(dut.s_axi_aclk, 300)

    for s in os.environ["EMG_SPLITS"].split(","):
        split = tuple(int(c) for c in s.split("+"))
        name = "+".join(map(str, split))
        c = await bench.calibrate(trial, split, fw, poll=poll)
        same = [np.array_equal(c["writes"][j], trial[f"cal_expected_{name}_{j}"]) for j in range(len(split))]
        dut._log.info(f"split {name}: calibration: {c['frames']} raw frames read ({c['lost']} lost), "
                      f"{sum(l >= 0 for l in c['labels'])} labelled windows; the firmware's settings = the "
                      f"Python pipeline's: {same} ({[len(w) for w in c['writes']]} writes); {fw.info}")
        assert not c["underrun"] and c["lost"] == 0, f"calibration run: underrun {c['underrun']}, lost {c['lost']}"
        n_lab = sum(l >= 0 for l in c["labels"])
        assert n_lab == int(trial["cal_windows"]), f"{n_lab} labelled windows read, the trial has {int(trial['cal_windows'])}"
        assert all(same), "the firmware's settings differ from the Python pipeline's"
        res = await bench.run(calib_test_trial(trial, split, c["writes"]), split, poll=poll)
        dut._log.info(f"split {name}: test with the calibrated model: {res['decisions']} decisions (golden "
                      f"{res['expected']}), {res['mismatches']} mismatches; groups {res['group_accuracy']:.1f} %")
        assert res["ok"], f"test run after calibration: {res}"
    dut._log.info("CALIBRATION IN THE LOOP BIT-EXACT: raw frames -> MCU firmware -> chips -> decisions")


@cocotb.test(skip=os.environ.get("EMG_CASE") is None)
async def bench_v3(dut):
    cocotb.start_soon(Clock(dut.s_axi_aclk, 1000, unit="ns").start())       # 1 MHz: the chips' real time
    dut.s_axi_aresetn.value = 0
    await ClockCycles(dut.s_axi_aclk, 5)
    dut.s_axi_aresetn.value = 1
    await ClockCycles(dut.s_axi_aclk, 2)
    bus = AxiLite(dut)
    bench = H.Bench(bus, log=dut._log.info)
    splits = [tuple(int(c) for c in s.split("+")) for s in os.environ["EMG_SPLITS"].split(",")]
    case = MT.load_case(os.environ["EMG_CASE"], float(os.environ.get("EMG_SECONDS", 3)))
    trial = MT.make_trial(case, splits)
    dut._log.info(f"trial: {len(trial['codes16']) / 1000:.1f} s of EMG, {trial['codes16'].shape[1]} electrodes, "
                  f"{len(trial['expected'])} golden decisions; ring {1 << RING_LOG2_SIM} samples")

    async def poll():
        await ClockCycles(dut.s_axi_aclk, 300)

    if os.environ.get("EMG_CONTROL"):                       # negative control: must show mismatches
        for split in splits:
            bad, row = H.control_trial(trial, split)
            res = await bench.run(bad, split, poll=poll)
            dut._log.info(f"CONTROL split {res['split']} (bias of row {row} broken): {res['mismatches']} of "
                          f"{res['expected']} decisions differ")
            assert res["mismatches"] > 0, "the broken setting was NOT detected"
        dut._log.info("CONTROL AS PREDICTED")
        return
    failed = []
    for split in splits:
        t0 = cocotb.utils.get_sim_time("ms")
        res = await bench.run(trial, split, poll=poll)
        dt = cocotb.utils.get_sim_time("ms") - t0
        dut._log.info(f"split {res['split']}: {res['decisions']} decisions (golden {res['expected']}), "
                      f"{res['mismatches']} mismatches, pins mismatches {res['pins_mismatch']}, underrun "
                      f"{res['underrun']}, overlap {res['overlap']}, chain stall {res['chain_stall']}, ADS1299 "
                      f"setup bytes received {res['adc_setup_ok']}; group accuracy {res['group_accuracy']:.1f} %, "
                      f"confirmed {res['confirmed_accuracy']:.1f} %; {dt:.0f} ms of chip time, {bus.n} AXI accesses")
        if not res["ok"]:
            failed.append((res["split"], res))
    assert not failed, f"FAILED: {failed}"
    dut._log.info(f"ALL SPLITS BIT-EXACT through the FPGA bench: {', '.join('+'.join(map(str, s)) for s in splits)}")


if __name__ == "__main__":
    from cocotb_tools.runner import Icarus, get_results
    calib = sys.argv[1] == "--calib"
    if calib:
        sys.argv.pop(1)
    case = Path(sys.argv[1]).resolve()
    splits = ",".join(sys.argv[2:])
    srcs = sorted((ROOT / "RTL_v3").glob("emg_*.v")) + [ROOT / "RTL_v3" / "rst_sync.v"] + \
        sorted((ROOT / "fpga_v3" / "rtl").glob("*.v"))
    build = Path(__file__).resolve().parent / "sim_build"
    runner = Icarus()
    runner.build(sources=srcs, hdl_toplevel="emg_axi_v3", build_dir=build, always=True, timescale=("1ns", "1ps"),
                 parameters={"RING_LOG2": RING_LOG2_SIM}, defines={"EMG_FPGA": 1})
    env = {"EMG_CALIB" if calib else "EMG_CASE": str(case), "EMG_SPLITS": splits}
    for k in ("EMG_SECONDS", "EMG_CONTROL", "EMG_POSTED", "EMG_RACE_SAFE", "EMG_RING_LOG2", "EMG_REFILL_CHUNK",
              "EMG_FULL_BLOCK"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    results = runner.test(hdl_toplevel="emg_axi_v3", test_module="test_fpga_v3", test_dir=Path(__file__).parent,
                          build_dir=build, extra_env=env)
    sys.exit(1 if get_results(Path(results))[1] else 0)
