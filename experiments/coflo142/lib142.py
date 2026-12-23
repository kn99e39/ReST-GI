"""WL142 harness library: the WL141 transport fixture under graded rigid edits, states built from joint endpoint records
(coflo.transport.records) and the comparisons of the declared protocol (worklog 142, section 4).

Import after nothing else of Mitsuba: this module sets the variant.
"""
import gc
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "coflo141")]
import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402
import drjit as dr                                                              # noqa: E402
import mitsuba as mi                                                            # noqa: E402
mi.set_variant("cuda_ad_rgb")
import scene141 as S                                                            # noqa: E402  (frozen WL141 fixture)
from fixtures141 import rotation                                                # noqa: E402
from coflo.transport.compose import coflo_response                              # noqa: E402
from coflo.transport.field import FunctionalField                               # noqa: E402
from coflo.transport.operator import apply_response                             # noqa: E402
from coflo.transport.records import CouplingRecords, SourceRecords, compare    # noqa: E402

DEV = "cuda"
ARMS = {    # name -> (fixture arm, patch sizes, canonical arm of WL141 with the same carrier, readout of the criterion)
    "P": ("primitive", dict(sphere=0.27, cube=0.35), "P0", "A"),
    "C": ("candidate", dict(sphere=0.25, cube=0.35), "C", "R"),
}
LEVEL = 5
CAMERA_SEED = 141100
OPERATOR_SEED = 142900
REST, BOTH = S.POSES["rest"], S.POSES["edit"]


def _shift(m, d):
    out = m.copy()
    out[:3, 3] += np.asarray(d, float)
    return out


POSES = {   # name -> {object: rest-to-world pose}; "both" is the edit pose of WL141
    "rest": REST,
    "nudge": dict(sphere=_shift(REST["sphere"], (0.10, 0.05, 0.0)), cube=REST["cube"]),
    "sphere_far": dict(sphere=BOTH["sphere"], cube=REST["cube"]),
    "cube_turn": dict(sphere=REST["sphere"], cube=S.pose(rotation((0, 0, 1), 1.1), REST["cube"][:3, 3])),
    "both": BOTH,
}
EDITS = ("nudge", "sphere_far", "cube_turn", "both")
MOVED = dict(nudge=("sphere",), sphere_far=("sphere",), cube_turn=("cube",), both=("sphere", "cube"))


def fixture(arm, pose, resolution=256):
    """The fixture of one arm at one pose. A mesh carrier is the one constructed at rest, moved by set_pose; the
    analytic carrier is object-local by construction. The fixture compiles its Lambert operator from unseeded draws
    of torch's global stream, so the stream is seeded here: two fixtures then differ in their compiled response only
    if the response depends on the pose."""
    kind, sizes, _, _ = ARMS[arm]
    carry = "rest" if (kind != "primitive" and pose != "rest") else None
    fx = S.Fixture(kind, pose, sizes=sizes, level=LEVEL, resolution=resolution, poses=POSES, carry=carry)
    torch.manual_seed(OPERATOR_SEED)
    torch.cuda.manual_seed_all(OPERATOR_SEED)
    fx.operators()
    fx.pose_update_s = fx.move() if carry else 0.0
    return fx


def sync():
    torch.cuda.synchronize()
    return time.time()


def release():
    """Hands cached GPU blocks of torch and of Dr.Jit back to the driver (they count against the system's commit limit)."""
    gc.collect()
    torch.cuda.empty_cache()
    dr.flush_malloc_cache()


# ------------------------------------------------------------------------------------------------ host copies
class Park:
    """Host copies of tables and states kept as read-only memory maps of files in ``folder``.

    On Windows both host allocations and GPU allocations are charged to the commit limit of the system; pages of a
    mapped file are not. The harness holds several copies of the record tables and of the states at once, so it parks
    them here. A parked tensor behaves as a host tensor that must not be written."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def tensor(self, name, values):
        self.count += 1
        path = self.folder / f"{self.count:04d}_{name}.npy"
        np.save(path, values.detach().cpu().numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                    # torch warns that the map is not writable
            return torch.from_numpy(np.load(path, mmap_mode="r"))

    def table(self, name, table):
        return table.snapshot(store=lambda column, values: self.tensor(f"{name}_{column}", values))

    def sink(self, name, into):
        """A sink for ``stages`` that parks every stage in the dict ``into``."""
        return lambda stage, host: into.__setitem__(stage, self.tensor(f"{name}_{stage}", host))

    def clear(self):
        """Removes the files whose tensors are gone (a file that is still mapped stays)."""
        gc.collect()
        for path in self.folder.glob("*.npy"):
            try:
                path.unlink()
            except OSError:
                pass


# ------------------------------------------------------------------------------------------------ states
def stages(fx, src, cpl, depth, sink=None):
    """Explicit states from the records: s (incident), b1 = S s, b2 = S C b1, ..., R = b2 + ... + b_(depth - 1).
    Each stage is handed to sink(name, host values) as soon as it exists (names s, b1, b2, R; default: kept).
    Returns (kept, per-order totals, seconds without the time spent in the sink)."""
    car = fx.carrier
    kept, orders, outside = {}, {}, [0.0]
    inner = sink or kept.__setitem__

    def sink(name, host):
        t = sync()
        inner(name, host)
        outside[0] += sync() - t
    t0 = sync()
    s = src.apply(FunctionalField(car, 7, 7))
    sink("s", s.values.cpu())
    b = apply_response(s, fx.ops, fx.spatial)
    del s
    orders[1] = float(b.values.sum())
    sink("b1", b.values.cpu())
    total = None
    for k in range(2, depth):
        e = cpl.apply(b, FunctionalField(car, 7, 7))
        del b
        b = apply_response(e, fx.ops, fx.spatial)
        del e
        orders[k] = float(b.values.sum())
        host = b.values.cpu()
        if k == 2:
            sink("b2", host)
            total = host.clone()
        else:
            total += host
    del b
    torch.cuda.empty_cache()
    sink("R", total)
    return kept, orders, sync() - t0 - outside[0]


def canonical_single(fx, launches, packets, seed):
    """b2 of the canonical state-sampled coupling (coflo_response without a generator): host values and seconds."""
    kept = {}

    def sink(name, field):
        if name == "single":
            kept[name] = field.values.cpu()
    t0 = sync()
    coflo_response(fx.adapter, fx.carrier, fx.ops, fx.spatial, sink, launches=launches, packets=packets, seed=seed)
    seconds = sync() - t0
    release()
    return kept["single"], seconds


def read(fx, values, spp, passes, readouts):
    """Camera bands {EMIT, L1, L2, H_<readout>} [pixels, 3] float32: the mean of ``passes`` passes."""
    bands = None
    for k in range(passes):
        one = S.read_bands(fx, values, spp=spp, seed=CAMERA_SEED + k, readouts=readouts)
        bands = one if bands is None else {n: bands[n] + one[n] for n in one}
    return {n: (v / passes).astype(np.float32) for n, v in bands.items()}


# ------------------------------------------------------------------------------------------------ comparisons
def relative_l2(a, b):
    """|a - b| / |b| over all moments (host float32 tensors), accumulated in float64."""
    num = den = 0.0
    step = 1 << 24
    fa, fb = a.view(-1), b.view(-1)
    for s in range(0, fa.numel(), step):
        x, y = fa[s:s + step].double(), fb[s:s + step].double()
        num += float(((x - y) ** 2).sum())
        den += float((y ** 2).sum())
    return (num / max(den, 1e-300)) ** 0.5


def patch_change(a, b, patches):
    """Per patch: L1 difference of two states over the patch's moments / mean patch L1 of a. [patches] float64."""
    d = (b - a).abs().view(patches, -1).sum(1, dtype=torch.float64)
    ref = a.abs().view(patches, -1).sum(1, dtype=torch.float64)
    return (d / ref.mean().clamp_min(1e-300)).numpy(), float(d.sum() / ref.sum().clamp_min(1e-300))


def change_summary(change, moved):
    """Shares of patches above thresholds of the relative change, for the edited surfaces' patches and the others."""
    out = {}
    for name, sel in (("moved", moved), ("stationary", ~moved)):
        c = change[sel]
        out[name] = dict(patches=int(sel.sum()), median=float(np.median(c)) if len(c) else 0.0, p90=float(np.quantile(c, .9)) if len(c) else 0.0,
                         max=float(c.max()) if len(c) else 0.0,
                         **{f"above_{t:g}": float((c > t).mean()) if len(c) else 0.0 for t in (0.0, 1e-4, 1e-3, 1e-2, 1e-1)})
    return out


def moved_patches(fx, edit):
    car = fx.carrier
    m = torch.zeros(car.NP, dtype=torch.bool, device=car.device)
    for name in MOVED[edit]:
        m |= car.patch_surface == car.index[name]
    return m.cpu().numpy()


def table_counts(cmp):
    return {k: int(v) for k, v in cmp.items() if k != "rows"}


def per_patch_share(mask, block, patches):
    """Share of each sender patch's coupling records selected by mask ([records] bool on the device)."""
    return (mask.view(patches, block).sum(1, dtype=torch.float64) / block).cpu().numpy()


def operator_difference(a, b):
    """Largest absolute difference of the compiled response tensors of two fixtures (angular operators, spatial
    weights): the intrinsic response does not depend on the pose when this is zero."""
    worst = 0.0
    for g in a.ops:
        worst = max(worst, float((a.ops[g] - b.ops[g]).abs().max()))
    for g, (patches, W) in a.spatial.groups.items():
        pb, Wb = b.spatial.groups[g]
        if not torch.equal(patches, pb):
            return float("inf")
        worst = max(worst, float((W - Wb).abs().max()))
    return worst
