"""Execution wrapper for the frozen WL126D Stage C1 script: GPU share control for interactive use.

Runs experiments/ecro_dft126d/learn126d.py unchanged (runpy, as __main__, same argv), so the run
identity (script, protocol, module and C0 hashes) is identical to a direct launch.

Usage: python c1_throttle.py <control.json> <learn126d arguments...>

Control file (JSON, re-read at most once per second, applied on change):
  {"duty": 0.5, "torch_memory_fraction": 0.4}
duty: after every optimizer step the process waits (1/duty - 1) x the synchronised wall time of
  the step cycle, so during training the GPU is busy at most about duty of the wall time;
  1.0 = no wait. Evaluation phases between runs are not throttled.
torch_memory_fraction: PyTorch caching-allocator cap (fraction of total VRAM), applied with
  empty_cache; Mitsuba / Dr.Jit allocations are outside it. null = unchanged.
Numerics are unchanged: only waits and allocator limits.
"""
import json
import runpy
import sys
import time
import types
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments" / "ecro_dft126d" / "learn126d.py"
CONTROL = Path(sys.argv[1])
ARGS = sys.argv[2:]
S = dict(duty=1.0, frac=None, mtime=None, checked=0.0, last=None, busy=0.0, waited=0.0, report=time.perf_counter())


def log(msg):
    print(f"[throttle {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def control():
    now = time.perf_counter()
    if now - S["checked"] < 1.0:
        return
    S["checked"] = now
    try:
        m = CONTROL.stat().st_mtime
    except FileNotFoundError:
        return
    if m == S["mtime"]:
        return
    S["mtime"] = m
    try:
        c = json.loads(CONTROL.read_text())
        duty = min(max(float(c.get("duty", 1.0)), 0.05), 1.0)
        frac = c.get("torch_memory_fraction")
        frac = None if frac is None else min(max(float(frac), 0.05), 1.0)
    except Exception as e:                      # keep the current setting
        log(f"control file unreadable, unchanged: {e}")
        return
    if frac is not None and frac != S["frac"]:
        torch.cuda.set_per_process_memory_fraction(frac)
        torch.cuda.empty_cache()
    S.update(duty=duty, frac=frac if frac is not None else S["frac"], last=None)
    log(f"applied duty={duty} torch_memory_fraction={S['frac']}")


def hook(opt, args, kwargs):
    control()
    now = time.perf_counter()
    if now - S["report"] > 600 and S["busy"] > 0:
        log(f"last 10 min: training busy share {S['busy'] / (S['busy'] + S['waited']):.2f}, "
            f"torch reserved {torch.cuda.memory_reserved() / 2 ** 30:.2f} GB")
        S.update(busy=0.0, waited=0.0, report=now)
    if S["duty"] >= 1.0:
        return
    torch.cuda.synchronize()
    now = time.perf_counter()
    if S["last"] is not None and now - S["last"] < 2.0:     # a step cycle (not a gap between runs)
        busy = now - S["last"]
        wait = busy * (1.0 / S["duty"] - 1.0)
        time.sleep(wait)
        S["busy"] += busy
        S["waited"] += wait
    S["last"] = time.perf_counter()


register_optimizer_step_post_hook(hook)
control()
# A direct launch also registers the script module as __mp_main__ (multiprocessing alias), which the
# run identity hashes; give the alias the script's file so the identity is unchanged.
stub = types.ModuleType("__mp_main__")
stub.__file__ = str(SCRIPT)
sys.modules["__mp_main__"] = stub
sys.argv = [str(SCRIPT)] + ARGS
runpy.run_path(str(SCRIPT), run_name="__main__")
