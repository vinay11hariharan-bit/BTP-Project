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

RING_LOG2_SIM = 8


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

    async def write(self, addr, value):
        d = self.d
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
        while not int(d.s_axi_bvalid.value):
            await FallingEdge(self.clk)
        await RisingEdge(self.clk)
        await FallingEdge(self.clk)
        d.s_axi_bready.value = 0
        self.n += 1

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
        for i, v in enumerate(words):
            if (i % 16) < 12:
                await self.write(addr + 4 * i, int(v))


@cocotb.test()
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
    case = Path(sys.argv[1]).resolve()
    splits = ",".join(sys.argv[2:])
    srcs = sorted((ROOT / "RTL_v3").glob("emg_*.v")) + [ROOT / "RTL_v3" / "rst_sync.v"] + \
        sorted((ROOT / "fpga_v3" / "rtl").glob("*.v"))
    build = Path(__file__).resolve().parent / "sim_build"
    runner = Icarus()
    runner.build(sources=srcs, hdl_toplevel="emg_axi_v3", build_dir=build, always=True, timescale=("1ns", "1ps"),
                 parameters={"RING_LOG2": RING_LOG2_SIM})
    env = {"EMG_CASE": str(case), "EMG_SPLITS": splits}
    for k in ("EMG_SECONDS", "EMG_CONTROL"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    results = runner.test(hdl_toplevel="emg_axi_v3", test_module="test_fpga_v3", test_dir=Path(__file__).parent,
                          build_dir=build, extra_env=env)
    sys.exit(1 if get_results(Path(results))[1] else 0)
