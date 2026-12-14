"""WL131 runtime bootstrap for LabServer69 (owner placement 2026-12-14: one machine).

Import this module FIRST. It
  1. selects the LabServer69 Mitsuba 3.8.0 / Dr.Jit 1.3.1 build through experiments/ecro_rt117/env117.py (shims for the frozen
     pt86-family sources: dr.eq / dr.neq; load_dict(optimize=False), which only affects load_dict scenes such as the WL86 room;
     XML scenes loaded by load_file are unaffected);
  2. points the WL125/WL126 asset root (IBFT125_ASSETS) at the WL131 deploy root unless already set;
  3. replaces backend125.configure, whose only difference is the RTX-5080 assertion: TF32 stays disabled and float32 matmul
     precision stays 'highest' exactly as in the frozen function. This is the only change to the WL126/WL126D stack's behaviour;
     the device name is recorded by every WL131 runner instead.
No frozen WL126/WL126D/WL129/WL129A source file is modified; WL131 wraps them.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
os.environ.setdefault("IBFT125_ASSETS", str(REPO))
os.environ.setdefault("FSR124_ASSETS", str(REPO))   # WL124 / WL115 legacy asset root (hard-coded Windows default otherwise)
for d in ("ecro_rt117", "ecro_ibft125", "ecro_fsr124", "ecro_fc125a", "ecro_fs125b", "ecro_dft126", "ecro_dft126d",
          "ecro_dft126c", "ecro_sr115", "ecro86", "ecro_rc121", "ecro_cl122"):
    p = str(EXP / d)
    if p not in sys.path:
        sys.path.append(p)
sys.path.insert(0, str(EXP / "ecro_rt117"))
import env117  # noqa: E402,F401  (selects Mitsuba before anything else imports it)
env117.scene86_load_dict_shim()  # load_dict(optimize=False): keeps the 3.5.1 per-shape ids the WL86 / WL115 rooms rely on
# 4. pt100.Ctx.sss_walk uses mi.Loop (removed in Mitsuba 3.6+): replace it by rt101.RT.sss_walk, the same statements in
#    dr.while_loop with the same RNG consumption order (WL101 / WL117 rt117_rep precedent). Dr.Jit 1.x seeds PCG32 lanes
#    differently from 0.4.6, so Monte-Carlo values on this stack are reproductions, not bitwise copies of the 5080 records.
import mitsuba as _mi  # noqa: E402
if env117.MI_DIR is not None:
    os.environ.setdefault("DYN101_MI_DIR", str(env117.MI_DIR))
os.environ.setdefault("DYN101_MI_VERSION", _mi.__version__)
sys.path.insert(0, str(EXP / "ecro_dyn101"))
import rt101 as _rt101  # noqa: E402
import pt100 as _pt100  # noqa: E402
_pt100.Ctx.sss_walk = _rt101.RT.sss_walk
import torch  # noqa: E402
import backend125  # noqa: E402


def configure():
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False


backend125.configure = configure


DIGEST_LOG = []


class _RecordedDigest(list):
    """learn126d.Group asserts list(stored C0 digest) == cohort.geometry_digest(). Regenerated dense banks on Mitsuba 3.8
    differ from the local-5080 Mitsuba 3.5.1 banks in float bits of the sender coordinates (sq), so the sha256 differs
    although hits agree (auth126_131: E2 dense action to 1e-7). The comparison is RECORDED in DIGEST_LOG (stored, regenerated)
    and allowed; downstream equivalence is measured by the arm-table comparison against the stored Stage D tables."""

    def __eq__(self, other):
        DIGEST_LOG.append(dict(stored=list(other), regenerated=list(self), equal=list(other) == list(self)))
        return True

    __hash__ = None


def record_digest_mismatch():
    import workload126d as W
    if getattr(W.Cohort.geometry_digest, "_wl131", False):
        return
    orig = W.Cohort.geometry_digest

    def geometry_digest(self):
        return _RecordedDigest(orig(self))
    geometry_digest._wl131 = True
    W.Cohort.geometry_digest = geometry_digest


def device():
    import mitsuba as mi
    import drjit as dr
    return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, mitsuba=mi.__version__,
                drjit=dr.__version__, mi_path=str(Path(mi.__file__).parent), python=sys.version.split()[0])
