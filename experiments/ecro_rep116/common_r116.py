"""WL116 (Denoise_Reconstructor) shared definitions: ECRO-aware transport correspondence for boundary reconstruction.
Host: the Main RTX 5080 (as WL114 / WL115). Code at C:\\Projects\\rep116\\repo (git archive of this branch), outputs at
REPO/results/ecro_rep116 (REP116_OUT). WL115's and WL114's outputs (training data, references, models, eval items) are
read-only inputs (REP115_OUT, REP114_OUT).

Imports WL115's shared layer unchanged (common_r115 -> common_r114) and adds WL116 seed families and paths.
numpy only at import (no renderer).
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
for d in (EXP / "ecro_rep115", EXP / "ecro_rep114"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common_r115 as C5  # noqa: E402
import common_r114 as C4  # noqa: E402

PROTOCOL = HERE / "protocol" / "rep116.json"
P = json.loads(PROTOCOL.read_text(encoding="utf-8")) if PROTOCOL.exists() else {}
OUT = Path(os.environ.get("REP116_OUT", str(REPO / "results" / "ecro_rep116")))
OUT115 = C5.OUT                                  # REP115_OUT: WL115 evidence, read-only
OUT114 = C4.OUT                                  # REP114_OUT: WL114 evidence, read-only
MODELS = OUT / os.environ.get("REP116_MODELS", "models")
MODELS115 = C5.MODELS
MODELS114 = C5.MODELS114
RES = C4.RES
LUMA = C4.LUMA

sha, array_sha, read, write = C4.sha, C4.array_sha, C4.read, C4.write
splitmix64 = C4.splitmix64
tstat_interval, welch_interval = C4.tstat_interval, C4.welch_interval

# ------------------------------------------------------------------------------------------------ seeds (WL116 families)
# 'stageB' / 'stageD' were executed with these bases (development diagnostics / correctness tests). The evidence families below
# are 1,000,000 apart, so that base + i0 * 100000 + i1 * 1000 + i2 (< 1,000,000) never reaches another family (WL115's bases were
# 100,000 apart, so its families could overlap by construction; see the WL116 worklog's seed audit).
FAMILIES = {"stageB": 116_100_000, "stageD": 116_800_000,
            "dev": 1_162_000_000, "ref": 1_164_000_000, "eval": 1_165_000_000, "timing": 1_166_000_000, "smoke": 1_169_000_000}
CORRUPT_SEED = 116_990_001                       # D: within-shape patch derangement of the transport tables (core113 rule)


def seed(family, i0, i1, i2):
    """base(family) + i0 * 100000 + i1 * 1000 + i2 (i0 < 10, i1 < 100, i2 < 1000). Evidence families (dev, ref, eval, timing) are
    1,000,000 apart and disjoint from each other, from the executed stageB / stageD ranges and from WL113 / WL114 / WL115 families."""
    assert 0 <= i0 < 10 and 0 <= i1 < 100 and 0 <= i2 < 1000, (family, i0, i1, i2)
    return FAMILIES[family] + i0 * 100_000 + i1 * 1_000 + i2


DEV_SSS = ("F1_W0", "F1_W1", "F1_W2", "F2_W0", "F2_W1", "F2_W2", "F3_W0", "F3_W1", "F3_W2",
           "SEQ_C_independent_1_W0", "SEQ_C_independent_3_W2")      # WL114 / WL115 development views (never decision views)
DEV_LR3 = ("LD00", "LD01", "LD02", "LD03", "LD04", "LD05")


def shape_permutation(group, seed):
    """Permutation that only exchanges elements of the same group id (fixed seed; one cycle through a shuffled order inside
    every group with more than one element, i.e. a derangement within the group). numpy copy of core113.shape_permutation
    (importable in the LR3 environment)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    perm = np.arange(len(group))
    for s_ in np.unique(group):
        idx = np.flatnonzero(group == s_)
        if len(idx) > 1:
            q = idx[rng.permutation(len(idx))]
            perm[q] = np.roll(q, -1)
    return perm
