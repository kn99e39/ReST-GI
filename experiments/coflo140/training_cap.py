"""training_cap.py CAP_GB SCRIPT ARGS...: runs a script with an upper limit on torch's device memory, so that torch frees its cache or
raises instead of filling the card for the other process (Dr.Jit hangs without a word when the card is full); prints the peaks."""

import atexit
import runpy
import sys
from pathlib import Path

import torch

cap, script = float(sys.argv[1]), str(Path(sys.argv[2]).resolve())
sys.argv = [script, *sys.argv[3:]]
torch.cuda.set_per_process_memory_fraction(min(1., cap * 1e9 / torch.cuda.get_device_properties(0).total_memory))
atexit.register(lambda: print(f"torch peak allocated / reserved GB {torch.cuda.max_memory_allocated() / 1e9:.2f} / "
                              f"{torch.cuda.max_memory_reserved() / 1e9:.2f}", flush=True))
sys.path.insert(0, str(Path(script).parent))
runpy.run_path(script, run_name="__main__")
