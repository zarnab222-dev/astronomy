"""Run a module (or a .py script path) at idle priority so it yields to anything else on the machine.

    python scripts/lowprio.py planet9.mining control 90377 --out results/mining/control_90377.json

Thread caps (OMP/OpenBLAS/MKL) are set before numpy is imported. Override the cap with
LOWPRIO_THREADS. On Windows the process drops to the idle priority class; elsewhere it uses nice 19.
"""
from __future__ import annotations

import os
import runpy
import sys

threads = os.environ.get("LOWPRIO_THREADS", "2")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, threads)

if os.name == "nt":
    import ctypes

    IDLE_PRIORITY_CLASS = 0x00000040
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Without explicit types the 64-bit pseudo-handle is truncated and the call fails silently.
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.SetPriorityClass.restype = ctypes.c_int
    kernel32.GetPriorityClass.argtypes = [ctypes.c_void_p]
    kernel32.GetPriorityClass.restype = ctypes.c_uint32
    handle = kernel32.GetCurrentProcess()
    if not kernel32.SetPriorityClass(handle, IDLE_PRIORITY_CLASS) \
            or kernel32.GetPriorityClass(handle) != IDLE_PRIORITY_CLASS:
        sys.exit(f"lowprio: could not set idle priority (error {ctypes.get_last_error()})")
else:
    os.nice(19)

if len(sys.argv) < 2:
    sys.exit("usage: lowprio.py <module> [args...]")
module = sys.argv[1]
sys.argv = sys.argv[1:]
if module.endswith(".py"):
    runpy.run_path(module, run_name="__main__")
else:
    runpy.run_module(module, run_name="__main__", alter_sys=True)
