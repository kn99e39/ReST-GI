"""first.py: the first lines of every script of worklogs 179 and 166A: the package coflo of THIS working tree before any helper (several helpers put C:/Projects/ReST-GI on the path), said in the log; the device's memory bound
(13.6 GB of the RTX 5080, which is also the display card)."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
os.environ.setdefault("COFLO159_DEVICE", ".85"); os.environ.setdefault("COFLO140C_DEVICE", ".85"); os.environ.setdefault("COFLO150_DEVICE", ".85")
import coflo                                                            # noqa: E402  (first)
assert Path(coflo.__file__).resolve().is_relative_to(ROOT), f"coflo of {coflo.__file__}, not of {ROOT}"
import torch                                                            # noqa: E402
torch.cuda.set_per_process_memory_fraction(.85)
print("coflo of", coflo.__file__, "| torch", torch.__version__, "| device bound .85", flush=True)


def helper(*folders):
    """Folders of this working tree's experiments/ on the path, behind the root."""
    for f in folders:
        sys.path.insert(1, str(ROOT / "experiments" / f))


def device_gb():
    """(in use on the whole card, torch's largest allocation, torch's largest reservation), GB (1e9)."""
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1e9, torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9
