"""
activity_v3.py - switching activity of one v3 chip on real EMG, for the power analysis (Phase 6).

Runs tb/test_chip_ninapro.py on ONE chip (8 electrodes) with a FORS-EMG case file, the microcontroller
silent after arming (EMG_RAW=0: in use the chip runs on its own), and records every signal of the chip
between two moments of the EMG (in ms after arming, i.e. after the configuration and past the warm-up).
The decisions are still checked bit for bit against the model, as in Phase 4.

  python3 tb/activity_v3.py tb/cases/fors_s1_t1.npz 2000 4000 out.vcd
  python3 tb/vcd2saif.py out.vcd out.saif            -> the SAIF file Genus reads (asic/syn)
"""
import os
import shutil
import sys
from pathlib import Path

from cocotb_tools.runner import Icarus, get_results

tb = Path(__file__).resolve().parent
rtl = tb.parent
sys.path.insert(0, str(tb))
import golden_model as GM                                                       # noqa: E402

CFG = GM.make_config("target")
case, t0, t1, out = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]).resolve()
build = tb / "sim_build_activity"


class IcarusVcd(Icarus):
    """The cocotb runner passes -none to vvp (no waveforms) unless waves=True, and then forces FST. Here the
    recorder module (tb/dump_activity.v) chooses the moments, so ask for plain VCD output instead."""
    def _test_command(self):
        cmd = super()._test_command()
        return [[("-vcd" if a == "-none" else a) for a in c] for c in cmd]


runner = IcarusVcd()
runner.build(sources=sorted(rtl.glob("emg_*.v")) + [rtl / "rst_sync.v", tb / "ads1299_model.v",
                                                     tb / "tb_chip_chain.v", tb / "dump_activity.v"],
             hdl_toplevel="tb", build_args=["-s", "dump_activity"], build_dir=build, always=True,
             timescale=("1ns", "1ps"), parameters={"NB": 1})
secs = (t1 + CFG.bank_len) / 1000
env = {"EMG_CASE": str(case), "EMG_NB": "1", "EMG_SPLIT": "8", "EMG_SPLITS": "8", "EMG_RAW": "0",
       "EMG_SECONDS": f"{secs}", "EMG_BANK_LEN": str(CFG.bank_len), "EMG_N_BANKS": str(CFG.n_banks),
       "EMG_WARMUP": str(CFG.warmup)}
results = runner.test(hdl_toplevel="tb", test_module="test_chip_ninapro", test_dir=tb, build_dir=build,
                      extra_env=env, plusargs=[f"+dump_from={t0}", f"+dump_to={t1}"])
failed = get_results(Path(results))[1]
vcd = build / "activity.vcd"
if not vcd.exists():
    vcd = tb / "activity.vcd"
shutil.move(str(vcd), str(out))
print(f"activity of chip 0 from {t0} to {t1} ms of EMG -> {out} ({out.stat().st_size / 1e6:.0f} MB); "
      f"test {'FAILED' if failed else 'passed (decisions bit-exact)'}")
sys.exit(1 if failed else 0)
