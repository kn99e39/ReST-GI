"""first.py: imported before anything else by the scripts of this folder: the package coflo comes from COFLO174_ROOT (by default the checkout that this folder lies in), whatever the helpers of other
folders put on the path afterwards; the device memory of the process is bounded (13.6 GB of 16)."""
import os, sys
from pathlib import Path
ROOT = Path(os.environ.get("COFLO174_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(ROOT))
import coflo                                                            # noqa: E402  (first: sets the environment of Dr.Jit)
assert Path(coflo.__file__).resolve().is_relative_to(ROOT), f"coflo comes from {coflo.__file__}, not from {ROOT}"
import torch                                                            # noqa: E402
torch.cuda.set_per_process_memory_fraction(.85)
print("coflo from", Path(coflo.__file__).resolve().parent, flush=True)
OUT = Path("C:/Projects/ReST-GI/results/coflo174")
