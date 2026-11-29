"""WL112 shared definitions. Reuses the frozen WL111 / WL111A code unchanged through sys.path. Outputs go to OUT
(REP112_OUT, default ~/rest_sss101a/results/ecro_rep112).

Seeds: WL112 families are 40,000,000 and above (WL111: 18-26 M, WL111A: 30-39 M), structured base + i0 * 100000 +
i1 * 1000 + i2 and launched through WL111's splitmix64 launch_seed. The derived launch seeds are audited against the
earlier batches' families (seeds_r112.py), not assumed disjoint by name.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "ecro_recon111a"))
sys.path.insert(0, str(EXP / "ecro_recon111"))
import common_r111 as C  # noqa: E402
import common_r111a as A  # noqa: E402

OUT = Path(os.environ.get("REP112_OUT", str(Path.home() / "rest_sss101a" / "results" / "ecro_rep112")))
FAMILIES = {"ladder": 40_000_000, "devset": 41_000_000, "eval_static": 42_000_000, "eval_edit": 43_000_000,
            "ref_new": 44_000_000, "timing": 45_000_000, "test": 48_000_000, "smoke": 49_000_000}


def seed(family, i0, i1, i2):
    assert 0 <= i0 < 10 and 0 <= i1 < 100 and 0 <= i2 < 1000, (family, i0, i1, i2)
    return FAMILIES[family] + i0 * 100_000 + i1 * 1_000 + i2
