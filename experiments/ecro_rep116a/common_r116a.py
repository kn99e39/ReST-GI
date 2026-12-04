"""WL116A (Denoise_Reconstructor) shared definitions: TCK execution and information-acquisition optimization.

Suffix batch of WL116 (Denoise_Reconstructor). The TCK mechanism, the trained U / G / T / D checkpoints, the descriptor contract
and every WL116 result are frozen inputs. WL116A changes only the execution of the existing statements (and, conditionally, one
declared acquisition approximation, kept separate).

Host: the Main RTX 5080 (as WL114-WL116). Code at C:\\Projects\\rep116a\\repo (git archive of this branch), outputs at
REPO/results/ecro_rep116a (REP116A_OUT). WL116's, WL115's and WL114's outputs (models, views, references, eval items) are
read-only inputs (REP116_OUT, REP115_OUT, REP114_OUT).

Imports WL116's shared layer unchanged (common_r116 -> common_r115 -> common_r114). numpy only at import (no renderer).
"""
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
for d in (EXP / "ecro_rep116", EXP / "ecro_rep115", EXP / "ecro_rep114"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common_r116 as C6  # noqa: E402

OUT = Path(os.environ.get("REP116A_OUT", str(REPO / "results" / "ecro_rep116a")))
OUT116 = C6.OUT                                  # REP116_OUT: WL116 evidence, read-only
OUT115 = C6.OUT115
MODELS116 = OUT116 / "models"
MODELS115 = C6.MODELS115
LUMA = C6.LUMA
PROTOCOL116 = C6.PROTOCOL
PROTOCOL116_SHA = "52b9b7279c9f747c98e86629041c62d72cf518faec340502b4772d9a2308eae3"
FROZEN116_COMMIT = "a6d8b441"

sha, array_sha, read, write = C6.sha, C6.array_sha, C6.read, C6.write
seed116 = C6.seed

# WL116A seed family (timing / profiling / fresh sealed workloads); disjoint from every WL116 family (1,16x,000,000 bases) and
# from WL113-WL115 families.
FAMILIES = {"timing": 1_171_000_000, "prof": 1_172_000_000, "sealedA": 1_175_000_000, "devA": 1_176_000_000}


def seed(family, i0, i1, i2):
    assert 0 <= i0 < 10 and 0 <= i1 < 100 and 0 <= i2 < 1000, (family, i0, i1, i2)
    return FAMILIES[family] + i0 * 100_000 + i1 * 1_000 + i2


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def protocol116_sha():
    """sha256 of WL116's frozen protocol file as committed (LF). The deployed copy is a git-archive (LF) export."""
    return file_sha(PROTOCOL116)
