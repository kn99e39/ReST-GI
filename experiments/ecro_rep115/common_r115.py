"""WL115 (Denoise_Reconstructor) shared definitions: scene-independent reconstruction contract (SCF-9) and practical-scene
validation. Host: the Main RTX 5080 (as WL114). Code at C:\\Projects\\rep115\\repo (git archive of this branch), outputs at
REPO/results/ecro_rep115 (REP115_OUT). WL114's outputs (training data, references, models, eval items) are read-only inputs
(REP114_OUT).

Imports WL114's shared layer unchanged (common_r114: paths of the imported stack, ROIs, statistics) and adds WL115 seeds,
paths and the LR3 scene constants. numpy only at import (no renderer).
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
for d in (EXP / "ecro_rep114",):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common_r114 as C4  # noqa: E402

PROTOCOL = HERE / "protocol" / "rep115.json"
P = json.loads(PROTOCOL.read_text(encoding="utf-8")) if PROTOCOL.exists() else {}
OUT = Path(os.environ.get("REP115_OUT", str(REPO / "results" / "ecro_rep115")))
OUT114 = C4.OUT                                  # REP114_OUT: WL114 evidence, read-only
MODELS = OUT / os.environ.get("REP115_MODELS", "models")
MODELS114 = OUT114 / "models"
RES = C4.RES
LUMA = C4.LUMA

sha, array_sha, read, write = C4.sha, C4.array_sha, C4.read, C4.write
splitmix64 = C4.splitmix64
tstat_interval, welch_interval = C4.tstat_interval, C4.welch_interval

# ------------------------------------------------------------------------------------------------ seeds (WL115 families)
FAMILIES = {"lr3_ladder": 115_100_000, "lr3_r3data": 115_200_000, "lr3_target": 115_300_000, "ref": 115_400_000,
            "eval": 115_500_000, "timing": 115_600_000, "audit": 115_700_000, "stageC": 115_800_000, "smoke": 119_500_000}
TRAIN_SEEDS = {"U": [114_900_001 + k for k in range(6)],          # = WL114 A_k / M_k seeds: identical init + data stream
               "U_LR3": [115_900_001 + k for k in range(6)], "R3U_LR3": [115_910_001 + k for k in range(6)]}
CAMERA_SEEDS = {"sealed115": 115_950_001, "lr3": 115_950_002}
BOOT_SEED = 115_990_001


def seed(family, i0, i1, i2):
    """Structured evidence seed base(family) + i0 * 100000 + i1 * 1000 + i2 (i0 < 10, i1 < 100, i2 < 1000); families are
    >= 1,000,000 apart and disjoint from WL114's (1141xxxxx-1149xxxxx) and WL113's."""
    assert 0 <= i0 < 10 and 0 <= i1 < 100 and 0 <= i2 < 1000, (family, i0, i1, i2)
    return FAMILIES[family] + i0 * 100_000 + i1 * 1_000 + i2


# ------------------------------------------------------------------------------------------------ LR3 constants
LR3_XML = os.environ.get("REP115_LR3_XML", r"C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml")
LR3_DATA = Path(os.environ.get("REP115_LR3_DATA", r"C:\Projects\ReST-GI\results\ecro_lr3_114a\primary\data"))
LR3_VDEN = Path(os.environ.get("REP115_LR3_VDEN", r"C:\Projects\ReST-GI\results\ecro_lr3_114c\server\VDEN"))
LR3_EVAL114C = Path(os.environ.get("REP115_LR3_EVAL114C", r"C:\Projects\ReST-GI\results\ecro_lr3_114c\eval"))
LR3_PRIMARY = "F_10202"                         # pre-declared primary LR3 transport checkpoint (first WL114C F seed)
LR3_RES = (640, 360)                            # primary LR3 resolution (WL114C's)
LR3_RES_SHARED = (512, 512)                     # resolution shared with the controlled fixture (engineering continuity)
LR3_RES_HD = (1280, 720)                        # representative practical resolution (the scene file's own)
