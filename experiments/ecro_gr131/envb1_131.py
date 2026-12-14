"""WL131 runtime bootstrap for the B1-Q lineage (WL129 / WL129A cases) on LabServer69. Import FIRST in B1 processes.
Uses the unchanged WL129 stack (common129.gpu_stack -> env117 -> pt114a) and the WL129A B1-Q modules; nothing is modified.
Amendment 1: the default addressing is B1-QP (b1qp131.CtxQP, isolated subclass); b1q129a is unchanged."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
for d in (EXP / "ecro_cq129a", EXP / "ecro_apf129", EXP / "ecro_rt117"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
import common129 as CM  # noqa: E402
P = CM.gpu_stack()
import numpy as np  # noqa: E402
import b1q129a as BQ  # noqa: E402
import carrier129 as C  # noqa: E402
import coincide129a as CO  # noqa: E402
import ctx129 as X  # noqa: E402
import diagI_129a as DI  # noqa: E402
import moduleG129 as MG  # noqa: E402
import eval129a as E9A  # noqa: E402
import eval129 as E9  # noqa: E402

mi, dr = P.mi, P.dr


def build(case, addressing=None):
    """B1-Q context of a WL129 / WL129A case at the identity pose, exactly as eval129a.run builds it.
    addressing "QP" (WL131 Amendment 1, default): b1qp131.CtxQP, the piece-owned canonical address; "Q": the unchanged
    WL129A b1q129a.CtxQ (historical B1-Q, kept for comparisons). None: environment GR131_ADDRESSING, default "QP"
    (the "Q" setting exists only for attribution controls)."""
    import os
    addressing = addressing or os.environ.get("GR131_ADDRESSING", "QP")
    sc, objs = DI.load_objs(case)
    b1 = C.B1(objs)
    poses0 = C.identity_poses(len(objs))
    delta, _ = CO.delta_for(CO.renderer_vertices(objs, poses0))
    pairs0 = BQ.detect_full(objs, poses0, delta)
    co0 = BQ.Coincidence(objs, poses0, pairs0, delta)
    if addressing == "QP":
        import b1qp131 as QP
        ctxQ = QP.CtxQP(sc, objs, b1, co0)
    elif addressing == "Q":
        ctxQ = BQ.CtxQ(sc, objs, b1, co0)
    else:
        raise ValueError(addressing)
    return dict(sc=sc, objs=objs, b1=b1, tab=b1.tab, delta=delta, pairs0=pairs0, ctx=ctxQ, poses0=poses0, addressing=addressing)


def set_pose(st, poses):
    """Pose a B1-Q context: Ctx129.set_poses + coincidence tables at the new pose (WL129A full detection)."""
    ctx = st["ctx"]
    ctx.set_poses(poses)
    pairs = BQ.detect_full(st["objs"], poses, st["delta"])
    ctx.set_coincidence(BQ.Coincidence(st["objs"], poses, pairs, st["delta"]))
    return pairs


def device():
    import torch
    return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, mitsuba=mi.__version__, drjit=dr.__version__,
                python=sys.version.split()[0])
