"""
gate_level_v3.py - the bit-exact real-EMG test (tb/test_chip_ninapro.py) on the PLACED-AND-ROUTED netlist of one
chip (Phase 6), instead of the RTL: the same checks of every feature, every decision and every raw frame against
the golden model.

The netlist (asic/pnr/out/<run>/emg_top_pnr.v, made by Innovus) is built from SkyWater sky130_fd_sc_hd cells; the
cell models come with the library package (libs/sky130_fd_sc_hd/verilog). They are compiled with FUNCTIONAL and
UNIT_DELAY=#1: every flip-flop and latch output changes 1 ns after its clock edge, all logic and clock-tree buffers
are instantaneous, so the clock tree cannot race the data (the usual set-up for sky130 gate-level simulation).

  python3 tb/gate_level_v3.py <emg_top_pnr.v> <cell models dir> tb/cases/fors_s1_t1.npz
  EMG_SECONDS=0.9 ...        a short slice (the warm-up is 0.5 s)
"""
import os
import sys
from pathlib import Path

from cocotb_tools.runner import Icarus, get_results

tb = Path(__file__).resolve().parent
sys.path.insert(0, str(tb))
import golden_model as GM                                                       # noqa: E402

CFG = GM.make_config("target")
netlist, models, case = (Path(a).resolve() for a in sys.argv[1:4])
build = tb / "sim_build_gate_level"
build.mkdir(parents=True, exist_ok=True)

# the testbench with the parameter override removed (the netlist's emg_top has no parameters)
src = (tb / "tb_chip_chain.v").read_text()
old = """        emg_top #(
            .CMAX       (CMAX),
            .SAMPLE_DIV (SAMPLE_DIV)
        ) u_top ("""
assert old in src, "tb_chip_chain.v changed: update gate_level_v3.py"
gl_tb = build / "tb_chip_chain_gl.v"
gl_tb.write_text(src.replace(old, "        emg_top u_top (           // gate level: the netlist has no parameters"))

runner = Icarus()
runner.build(sources=[models / "primitives.v", models / "sky130_fd_sc_hd.v", netlist, tb / "ads1299_model.v", gl_tb],
             hdl_toplevel="tb", build_dir=build, always=True, timescale=("1ns", "1ps"),
             defines={"FUNCTIONAL": 1, "UNIT_DELAY": "#1"}, parameters={"NB": 1})
env = {"EMG_CASE": str(case), "EMG_NB": "1", "EMG_SPLIT": "8", "EMG_SPLITS": "8",
       "EMG_BANK_LEN": str(CFG.bank_len), "EMG_N_BANKS": str(CFG.n_banks), "EMG_WARMUP": str(CFG.warmup)}
for k in ("EMG_SECONDS", "EMG_RAW"):
    if os.environ.get(k):
        env[k] = os.environ[k]
results = runner.test(hdl_toplevel="tb", test_module="test_chip_ninapro", test_dir=tb, build_dir=build, extra_env=env)
failed = get_results(Path(results))[1]
print("GATE-LEVEL (placed and routed netlist):", "FAILED" if failed else "PASSED - bit-exact with the model")
sys.exit(1 if failed else 0)
