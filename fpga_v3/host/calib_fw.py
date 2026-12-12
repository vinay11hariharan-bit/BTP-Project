"""
calib_fw.py - the MCU calibration firmware (mcu_fw/calib.c) as a Python callable, for calibration in the
loop (Phase 5d): fpga_host_v3.Bench.calibrate(trial, split, firmware(trial)).

The C files are compiled here with gcc into a shared library: on the laptop (simulation) and on the PYNQ's
ARM core (the board), so the same code the microcontroller will run computes the model. The calibration
pack (the general model, made offline from the other subjects: k, class counts, class sums, summed second
moments, share, T_REST rule) comes from the trial file (make_calib_trial.py).

Looks for calib.c, calib.h and calib_host.c next to this file, else in ../../mcu_fw.
"""
import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
L_ALL, REST, REST_GROUP = 13, 12, 6                     # golden_model: 13 labels, Rest = 12, its group 6
                                                        # (the group table itself comes from the trial file)


def _sources():
    for d in (HERE, HERE.parents[1] / "mcu_fw"):
        if (d / "calib.c").exists():
            return d
    raise FileNotFoundError("calib.c not found next to calib_fw.py nor in ../../mcu_fw")


def load_lib():
    src = _sources()
    out = Path(tempfile.gettempdir()) / "libcalib_fw.so"
    subprocess.run(["gcc", "-std=c99", "-O2", "-shared", "-fPIC", str(src / "calib.c"), str(src / "calib_host.c"),
                    "-o", str(out), "-lm"], check=True)
    return ctypes.CDLL(str(out))


def _p(a, t):
    return np.ascontiguousarray(a, dtype=t).ctypes.data_as(ctypes.c_void_p)


def firmware(trial, lib=None, confirm_m=4):
    """A callable firmware(F, R, y, split) -> [list of (address, value) per board], with the trial's pack."""
    lib = lib or load_lib()
    k = np.asarray(trial["pack_k"], np.int8)
    Gn = np.asarray(trial["pack_Gn"], np.float64)
    Gs = np.asarray(trial["pack_Gs"], np.float64)
    GQ = np.asarray(trial["pack_GQ"], np.float64)
    share, rule = float(trial["pack_share"]), int(trial["pack_rule"])
    n_el, win = int(trial["pack_nel"]), int(trial["pack_window"])
    group_of = np.asarray(trial["pack_group_of"], np.int8)
    D = len(k)

    def run(F, R, y, split):
        nb, mx = len(split), 2000
        bufs = [np.zeros(nb * mx, np.uint16), np.zeros(nb * mx, np.uint32), np.zeros(nb, np.int32),
                np.zeros(D, np.int32), np.zeros(5, np.int64), np.zeros(2, np.uint64)]
        err = lib.cal_run_flat(
            ctypes.c_int(D), ctypes.c_int(L_ALL), _p(k, np.int8), _p(Gn, np.float64), _p(Gs, np.float64),
            _p(GQ, np.float64), ctypes.c_double(share), _p(group_of, np.int8), ctypes.c_int(REST),
            ctypes.c_int(REST_GROUP), ctypes.c_int(rule), ctypes.c_int(n_el), ctypes.c_int(win),
            ctypes.c_int(len(y)), _p(y, np.int32), _p(R, np.uint32), _p(F, np.uint32),
            _p(np.asarray(split), np.int32), ctypes.c_int(nb), ctypes.c_int(confirm_m), ctypes.c_int(mx),
            *(b.ctypes.data_as(ctypes.c_void_p) for b in bufs))
        if err:
            raise RuntimeError(f"calibration firmware error {err} (calib.h CAL_E_*)")
        addr, val, cnt, mu, info, flops = bufs
        run.info = dict(K=int(info[1]), t_rest=int(info[2]), windows=int(info[3]), rest_windows=int(info[4]),
                        double_ops=int(flops[0]), store_bytes=int(flops[1]))
        return [np.stack([addr[j * mx:j * mx + cnt[j]], val[j * mx:j * mx + cnt[j]]], 1).astype(np.uint32)
                for j in range(nb)]
    run.info = {}
    return run
