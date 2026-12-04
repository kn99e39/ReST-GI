"""WL117 (Denoise_Reconstructor) shared definitions: current Main ECRO runtime compatibility and experimental integration.

Current runtime = Main WL117's shared runtime (experiments/ecro_rt117, imported unchanged from ecro_lr3_adapter d00221f2):
Mitsuba 3.9.1 / Dr.Jit 1.5.0 frozen programs, gen117 exact generator, GPU readout-table assembly; representations WL115 ECRO-CAR
(CAR1 / CAR2, SSS fixture) and WL114C VDEN F_10202 (LR3). Historical runtime = the WL116 / WL116A stacks (SSS Mitsuba 3.5.1 /
Dr.Jit 0.4.6, LR3 Mitsuba 3.6.4).

This module only sets paths and constants (numpy only). A scene adapter imports the current runtime FIRST (rt117_rep / rt117_lr3 select
the Mitsuba build), then the Denoising modules (reconstruction, descriptor statements), which then bind to the same Mitsuba build.
Outputs: REPO/results/ecro_rep117 (REP117_OUT). WL116A / WL116 / WL115 / WL114 outputs are read-only inputs.
"""
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
RT117 = EXP / "ecro_rt117"
for d in (RT117, EXP / "ecro_rep116a", EXP / "ecro_rep116", EXP / "ecro_rep115", EXP / "ecro_rep114"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common_r116a as C6A  # noqa: E402,F401  (numpy only: WL116A / WL116 / WL115 / WL114 path chain incl. ecro_rep113)

OUT = Path(os.environ.get("REP117_OUT", str(REPO / "results" / "ecro_rep117")))
PROTOCOL = HERE / "protocol" / "rep117.json"

# WL117 seed families (disjoint from WL113-WL116A families: base 1,17x,000,000)
FAMILIES = {"dev": 1_177_000_000, "ref": 1_178_000_000, "eval": 1_179_000_000, "timing": 1_180_000_000, "test": 1_181_000_000}


def seed(family, i0, i1, i2):
    assert 0 <= i0 < 10 and 0 <= i1 < 100 and 0 <= i2 < 1000, (family, i0, i1, i2)
    return FAMILIES[family] + i0 * 100_000 + i1 * 1_000 + i2


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


M64 = (1 << 64) - 1


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def launch_seed_splitmix(seed_, launch):
    """core113.launch_seed(seed, launch, 'splitmix'): the WL113-WL116 SSS evaluation launch rule."""
    return splitmix64(((int(seed_) << 16) + launch) & M64)
