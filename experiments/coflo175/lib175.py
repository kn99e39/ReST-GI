"""lib175.py: worklog 175: what the scripts of this folder share. Nothing of coflo/ is changed: the arms are set at run time, in a subclass of KeptFactors that is told which patches hold.

  setup(scene)        the scene (lr3; pillars, floor: experiments/coflo162/three.py) with its generator and a FirstHitRenderer as it is by default but for reconstructor=None; place(v), the placements, the patches that move
  Bank                c, Q, P, a of ALL patches at one geometry (GlobalGenerator's own heads, 32 bit products), and E's mode coefficients from any mix of two banks
  ArmFactors          KeptFactors whose choice of the patches that hold can be given from outside (``plan``); without a plan it is KeptFactors to the bit
"""
import gc, json, math, os, sys, time
import numpy as np

SCENE = os.environ.get("REUSE_SCENE", "lr3")
REPO = "C:/Projects/ReST-GI"
if SCENE == "lr3":
    sys.path[:0] = [REPO + "/experiments/coflo140c"]
    from scene import *                                                 # noqa: F401,F403  (first)
    import generators as G
    import torch
    s = Scene("lr3").compile(); s.place({}); car = s.carrier
    GENERATOR = os.environ.get("REUSE_GENERATOR", REPO + "/results/coflo140d/shelf/generator.pt")
    model = G.load(GENERATOR)[0].requires_grad_(False)
    moving = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
    for on in s.objects.values(): moving |= on
    THINGS = {g: on for g, on in s.objects.items()}
    REST = {}

    def place(v, mitsuba=False):
        """v: {group: (shift, turn in degrees)}; groups not named stand at rest."""
        s.place(v, mitsuba=mitsuba)

    def renderer(**how):
        return FirstHitRenderer(s.adapter, car, s.operators, s.spatial, model, (s.features, s.frame), **dict(dict(clusters=True, reconstructor=None), **how))
    T = lambda x=0., z=0., turn=0.: {"table": ([x, 0., z], turn)}
    SOFA = lambda z: {"sofa": ([0., 0., z], 0.)}
    # the edits of the E study (all inside the trained ranges of experiments/coflo140c/moves.json): name -> (placement, size, what kind)
    EDITS = {"sofa -2 cm": SOFA(-.02), "sofa -5 cm": SOFA(-.05), "sofa +5 cm": SOFA(.05), "sofa -10 cm": SOFA(-.1), "sofa +10 cm": SOFA(.1), "sofa -20 cm": SOFA(-.2), "sofa -40 cm": SOFA(-.4),
             "table -5 cm": T(-.05), "table +5 cm": T(.05), "table -20 cm": T(-.2), "table +20 cm": T(.2), "table -50 cm": T(-.5), "table +50 cm": T(.5),
             "table -15 deg": T(turn=-15.), "table +15 deg": T(turn=15.), "table -30 deg": T(turn=-30.), "table +30 deg": T(turn=30.)}
    PAIRS = [("sofa -5 cm", "sofa +5 cm"), ("sofa -10 cm", "sofa +10 cm"), ("table -5 cm", "table +5 cm"), ("table -20 cm", "table +20 cm"), ("table -50 cm", "table +50 cm"), ("table -15 deg", "table +15 deg"),
             ("table -30 deg", "table +30 deg")]
    PICTURES = {"sofa -40 cm": None, "table +30 deg": None}            # the edits whose image is made (None: the reference is path traced here, with Mitsuba on the adapter's camera rays)

    def motion(k):
        """The placement of frame k of the motion that the times are taken in: sofa and table at once, inside their trained ranges, 96 frames a round."""
        a = 2 * math.pi * k / 96
        return {"sofa": ([0., 0., -.175 + .27 * math.sin(a)], 0.), "table": ([.55 * math.cos(a), 0., -.25 + .24 * math.sin(2 * a)], 40. * math.sin(a))}
    ROUND = 96
elif SCENE == "dining":                                                 # the Dining Room as experiments/coflo152/frame.py and coflo155a/default.py load it, with the weights of its present partition (worklog 141B: 4,107 patches)
    sys.path[:0] = [f"{REPO}/experiments/coflo{k}" for k in ("150b", "150a", "150")]
    os.environ.setdefault("COFLO150_RESPONSES", REPO + "/results/coflo150/responses"); os.environ.setdefault("COFLO150_DEVICE", ".8")
    import dining                                                       # first
    import mitsuba as mi, torch
    from profile_moving import path_of
    from coflo.training.global_training import load

    def say(*a): print(*a, f"| torch {torch.cuda.memory_allocated() / 2 ** 30:.1f} now, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB at most", flush=True)
    GENERATOR = os.environ.get("REUSE_GENERATOR", REPO + "/results/coflo141b/dining_nofit_1/generator.pt")
    model, meta = load(GENERATOR); model.requires_grad_(False); SET = meta["settings"]
    s = dining.Room(512, 512, SET["patch_size"], SET["budget"], log=lambda x: None).compile(); car = s.carrier
    if int(car.NP) != 4107: raise SystemExit(f"the Dining Room has {car.NP} patches here, its present partition 4,107 (worklog 141B)")
    GROUPS = dining.moves(); names = [x.shape_id for x in car.specs]
    THINGS = {label: torch.tensor([n in GROUPS[i][0] for n in names], device="cuda")[car.patch_surface] for label, i in (("ceramics", 0), ("artwork", 2), ("lamp 1", 3), ("lamp 2", 4))}
    moving = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
    for on in THINGS.values(): moving |= on
    REST = tuple(path_of(0, 48))                                        # the five numbers of frame 0 of the measured motion (profile_moving.path_of): ceramics along z, ceramics along x, artwork, lamp 1, lamp 2 (each 0 .. 1 of its run)

    def place(v, mitsuba=False):
        s.adapter.place(car, dining.placement(v), mitsuba=mitsuba)

    def renderer(**how):
        return s.renderer(model, links=SET["links"], rays=SET["rays"], **dict(dict(reconstructor=None), **how))

    def by(i, d):
        v = list(REST); v[i] = min(1., max(0., v[i] + d)); return tuple(v)
    EDITS = {"ceramics z -6 cm": by(0, -.1), "ceramics z +6 cm": by(0, .1), "ceramics z -18 cm": by(0, -.3), "ceramics z +18 cm": by(0, .3), "ceramics x -12 cm": by(1, -.1), "ceramics x -60 cm": by(1, -.5),
             "artwork -16 cm": by(2, -.2), "artwork +16 cm": by(2, .2), "lamp 1 -16 cm": by(3, -.2), "lamp 1 +16 cm": by(3, .2), "lamp 2 -16 cm": by(4, -.2), "lamp 2 +16 cm": by(4, .2),
             "frame 16": tuple(path_of(16, 48)), "frame 32": tuple(path_of(32, 48))}
    PAIRS = [("ceramics z -6 cm", "ceramics z +6 cm"), ("ceramics z -18 cm", "ceramics z +18 cm"), ("artwork -16 cm", "artwork +16 cm"), ("lamp 1 -16 cm", "lamp 1 +16 cm"), ("lamp 2 -16 cm", "lamp 2 +16 cm")]
    PICTURES = {"frame 16": 1, "frame 32": 2}                           # the frames of the measured motion that have a path-traced reference (C:/Projects/NRC_DiningRoom: frame_1, frame_2; 8,192 samples, the scene's pixel filter)
    motion = lambda k: tuple(path_of(k % 48, 48))
    ROUND = 48

    def reference_of(i):
        return np.load(os.environ.get("COFLO153_REFERENCE", "C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz"))[f"frame_{i}"].astype(np.float32)
else:
    sys.path[:0] = [REPO + "/experiments/coflo162"]
    import three as T3, torch
    S3 = T3.S; say = S3.say; mi = T3.mi
    s = T3.Three(SCENE).compile(); d = s.canopy(); car = s.carrier
    GENERATOR = os.environ.get("REUSE_GENERATOR") or open(f"{REPO}/results/coflo162/three/{SCENE}.generator").read().strip()
    model = S3.GT.load(GENERATOR)[0].requires_grad_(False)
    names = [x.shape_id for x in car.specs]
    moving = torch.tensor([n in s.moving for n in names], device="cuda")[car.patch_surface]
    THINGS = {"ship": moving}
    frame = lambda k: (0., .3 * S3.path_of(k)[0], 0., 30. * S3.path_of(k)[1])         # (dx, rise, dz, turn) of frame k of the measured motion (Ship.pose)
    REST = frame(0)

    def place(v, mitsuba=False):
        """v: (dx, rise, dz, turn in degrees) of the ship, absolute (experiments/coflo167/subspaces.py)."""
        dx, rise, dz, turn = v; a = math.radians(turn); R_, M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]), np.eye(4)
        M[:3, :3], M[:3, 3] = R_, s.middle - R_ @ s.middle + np.array([dx, rise, dz]); s.adapter.place(car, {n: M for n in s.moving}, mitsuba=mitsuba)

    def renderer(**how):
        return s.renderer(model, **dict(dict(medium=d, chains=dict(count=1 << 20), reconstructor=None), **how))
    by = lambda dx=0., rise=0., dz=0., turn=0.: (REST[0] + dx, REST[1] + rise, REST[2] + dz, REST[3] + turn)
    EDITS = {"ship -5 cm": by(dx=-.05), "ship +5 cm": by(dx=.05), "ship -20 cm": by(dx=-.2), "ship +20 cm": by(dx=.2), "ship -50 cm": by(dx=-.5), "ship +50 cm": by(dx=.5),
             "ship z -20 cm": by(dz=-.2), "ship z +20 cm": by(dz=.2), "ship up 10 cm": by(rise=.1), "ship down 10 cm": by(rise=-.1),
             "ship -5 deg": by(turn=-5.), "ship +5 deg": by(turn=5.), "ship -15 deg": by(turn=-15.), "ship +15 deg": by(turn=15.), "ship -45 deg": by(turn=-45.), "ship +45 deg": by(turn=45.),
             "frame 16": frame(16), "frame 32": frame(32)}
    PAIRS = [("ship -5 cm", "ship +5 cm"), ("ship -20 cm", "ship +20 cm"), ("ship -50 cm", "ship +50 cm"), ("ship z -20 cm", "ship z +20 cm"), ("ship -5 deg", "ship +5 deg"), ("ship -15 deg", "ship +15 deg"),
             ("ship -45 deg", "ship +45 deg")]
    PICTURES = {"frame 16": 16, "frame 32": 32}                        # the edits whose image is made: the frames of the measured motion that have a path-traced reference (three.references)
    motion = lambda k: frame(k % 48)
    ROUND = 48
import torch.nn.functional as Fn                                       # noqa: E402
from coflo.transport.kept_factors import KeptFactors, _by_tensor_cores, AXES      # noqa: E402
from coflo.physical.stages import Stages                               # noqa: E402
from coflo.physical.cuda_kernel import Told                            # noqa: E402

NP, NB = int(car.NP), int(car.NB)


def moved_by(name):
    """[P] bool: the patches of the things that the edit ``name`` moves (LR3: the groups it names; the Dining Room: the groups whose number differs from the rest pose; the Spaceship: the ship)."""
    if SCENE == "lr3":
        on = torch.zeros(NP, dtype=torch.bool, device="cuda")
        for g in EDITS[name]: on |= THINGS[g]
        return on
    if SCENE == "dining":
        on = torch.zeros(NP, dtype=torch.bool, device="cuda")
        for i, label in enumerate(("ceramics", "ceramics", "artwork", "lamp 1", "lamp 2")):
            if EDITS[name][i] != REST[i]: on |= THINGS[label]
        return on
    return moving
TOLERANCES = (.025, .05, .1, .2, .4)
wait, now = torch.cuda.synchronize, time.perf_counter
ZERO = getattr(model, "zero_patches", None)


def free():
    gc.collect(); torch.cuda.empty_cache()


def inputs_now(r, builds=1, seed=None):
    """(PatchGeometry, the source state) at the present poses, after ``builds`` builds (the light that stands gathers over them)."""
    for _ in range(builds): r.update()
    geo = r.coupling.patch_geometry(*r.local)
    return geo, r.points.add(r.adapter, r.states.incident(moments=True), r.seed if seed is None else seed, None if r.chains is None else r.chains.patches)


def moments_of(source):
    return source.moments.view(NP, NB, 5, 3).to(torch.float32)


class Bank:
    """c [P, NB, 3, K, 5], Q [P, 3, RHO, K], P [P, 3, K, RHO], a [P, NB, 3, R, K] (without the output scale) of all patches at a geometry, the tokens and the frames they were made from."""

    def __init__(self, geo, fast=False):
        m = model; rows = torch.arange(NP, device="cuda").split(256)
        with (_by_tensor_cores() if fast else torch.no_grad()), torch.no_grad():
            t = self.token = m.tokens(geo); self.axes = geo.x[:, AXES].clone()
            self.Q = Fn.softplus(m.head_Q(t)).view(NP, 3, m.RHO, m.K); self.P = Fn.softplus(m.head_P(t)).view(NP, 3, m.K, m.RHO)
            self.c, self.a = torch.empty((NP, NB, 3, m.K, 5), device="cuda"), torch.empty((NP, NB, 3, m.R_out, m.K), device="cuda")
            for p in rows:
                tb = m._tb(t, geo, p)
                self.c[p], self.a[p] = Fn.softplus(m.head_c(tb)).view(len(p), NB, 3, m.K, 5), Fn.softplus(m.head_a(tb)).view(len(p), NB, 3, m.R_out, m.K)
            if ZERO is not None: self.a *= (~ZERO).to(self.a.dtype).view(-1, 1, 1, 1, 1)


def change_of(new, old):
    """KeptFactors' measure of how far every patch is from where its c and a were made: the larger of the token's relative distance and the turn of the frame."""
    moved = torch.linalg.vector_norm(new.token - old.token, dim=1) / torch.linalg.vector_norm(old.token, dim=1)
    turned = torch.linalg.vector_norm((new.axes - old.axes).view(NP, 2, 3), dim=2).amax(1)
    return torch.maximum(moved, turned), moved, turned


class Light:
    """E's mode coefficients [P, NB, 3, R] at one placement from a mix of the factors made there (``new``) and those of the rest pose (``old``), under the placement's moments."""

    def __init__(self, new, old, moments):
        self.new, self.old, self.scale, self.moments = new, old, torch.exp(model.log_scale), moments
        self.u = {k: torch.einsum("pbckr,pbrc->pck", f.c, moments) for k, f in (("new", new), ("old", old))}          # what the senders take in with c new and c kept

    def __call__(self, c=None, Q=None, P=None, a=None):
        """Each of c, Q, P, a: [P] bool, the patches on which that factor is the old one (None: new everywhere)."""
        mix = lambda keep, x, y: x if keep is None else torch.where(keep.view(-1, *[1] * (x.dim() - 1)), y, x)
        u = mix(c, self.u["new"], self.u["old"])
        g = torch.einsum("pcrk,pck->cr", mix(Q, self.new.Q, self.old.Q), u)
        z = torch.einsum("pckr,cr->pck", mix(P, self.new.P, self.old.P), g) * self.scale
        E = torch.einsum("pbcrk,pck->pbcr", self.new.a, z)
        if a is not None and bool(a.any()):
            at = torch.nonzero(a)[:, 0]
            E[at] = torch.einsum("pbcrk,pck->pbcr", self.old.a[at], z[at])
        return E

    def singly(self, gram):
        """[P]: the squared deviation of E over all patches (metric of the modes) that keeping c and a of one patch alone causes, with everything else new: the oracle's measure. Also its part on the patch itself through a
        alone ([P], what worklog 149A's oracle ordered by), and the share of the whole that comes through c."""
        new, old = self.new, self.old
        g = torch.einsum("pcrk,pck->cr", new.Q, self.u["new"]); z = torch.einsum("pckr,cr->pck", new.P, g) * self.scale            # all new
        dg = torch.einsum("pcrk,pck->pcr", new.Q, self.u["old"] - self.u["new"]) * self.scale                                    # [P, 3, RHO]: what the latent is off by when c of this patch alone is kept
        M = torch.zeros((3, model.RHO, model.RHO), dtype=torch.float64, device="cuda"); own, both, through = [], [], []
        for p in torch.arange(NP, device="cuda").split(128):
            AP = torch.einsum("pbcrk,pckh->pbcrh", new.a[p], new.P[p]).double()                                                 # [n, NB, 3, R, RHO]
            GAP = torch.einsum("rs,pbcsh->pbcrh", gram, AP)
            M += torch.einsum("pbcrh,pbcri->chi", AP, GAP)
            da = (torch.einsum("pbcrk,pck->pbcr", old.a[p], z[p]) - torch.einsum("pbcrk,pck->pbcr", new.a[p], z[p])).double()     # its own E through a alone
            dc = torch.einsum("pbcrh,pch->pbcr", AP, dg[p].double())                                                            # .. and through c, on itself
            n2 = lambda v: torch.einsum("pbcr,rs,pbcs->p", v, gram, v)
            own.append(n2(da)); both.append(n2(da + dc)); through.append(n2(dc))
        own, both, through = torch.cat(own), torch.cat(both), torch.cat(through)
        everywhere = torch.einsum("pch,chi,pci->p", dg.double(), M, dg.double())
        whole = (both + everywhere - through).clamp_min(0)
        return whole, own, float(everywhere.sum() / whole.sum().clamp_min(1e-300))


def kept_geometry(geo):
    """The fields of a PatchGeometry on the host (the renderer's own object changes with the next edit, and a Bank beside the renderer does not fit the card)."""
    return {k: (None if getattr(geo, k, None) is None else getattr(geo, k).detach().cpu()) for k in type(geo).FIELDS}


def geometry_of(fields):
    from coflo.transport.generator import PatchGeometry
    return PatchGeometry.from_dict(fields, device="cuda")


@torch.no_grad()
def light_lean(geo, geo_old, moments, hold=None, small=None, chunk=256):
    """E's mode coefficients [P, NB, 3, R] as Light gives them, without a Bank: the factors are made chunk by chunk (beside the renderer). hold [P] bool: c and a of the old geometry; small: Q and P of it as well."""
    m, rows = model, torch.arange(NP, device="cuda").split(chunk); t, t_old = m.tokens(geo), m.tokens(geo_old); scale = torch.exp(m.log_scale)
    none = torch.zeros(NP, dtype=torch.bool, device="cuda"); hold = none if hold is None else hold; small = none if small is None else small
    tb = lambda p: torch.where(hold[p].view(-1, 1, 1), m._tb(t_old, geo_old, p), m._tb(t, geo, p))
    u = torch.cat([torch.einsum("pbckr,pbrc->pck", Fn.softplus(m.head_c(tb(p))).view(len(p), NB, 3, m.K, 5), moments[p]) for p in rows])
    ts = torch.where(small.view(-1, 1), t_old, t)
    g = torch.einsum("pcrk,pck->cr", Fn.softplus(m.head_Q(ts)).view(NP, 3, m.RHO, m.K), u)
    z = torch.einsum("pckr,cr->pck", Fn.softplus(m.head_P(ts)).view(NP, 3, m.K, m.RHO), g) * scale
    E = torch.cat([torch.einsum("pbcrk,pck->pbcr", Fn.softplus(m.head_a(tb(p))).view(len(p), NB, 3, m.R_out, m.K), z[p]) for p in rows])
    return E if ZERO is None else E * (~ZERO).to(E.dtype).view(-1, 1, 1, 1)


def against_kept(kf, E, geo, source):
    """How far what KeptFactors puts into the state is from E [P, NB, 3, R] (relative L2): on the flat patches (the sum over the bins) and on those with directions."""
    rel = lambda x, y: float((x.double() - y.double()).norm() / y.double().norm().clamp_min(1e-300))
    flat, full = kf._numbers(geo, source)
    return rel(flat, E.sum(1)[kf.split.flat_patches]), (rel(full, E[kf.directed]) if len(kf.directed) else 0.)


def operator_change(light, gram):
    """([P], [P]): how far the receiver's operator a P of every patch is off when its a of the rest pose is kept (P new): relative to the operator, and absolute, in the metric of the modes. No light enters: what a
    kept a costs under whatever light may come (added 19:57, after the first numbers of LR3, to tell an oracle that knows the present light from one that does not)."""
    new, old, rel, ab = light.new, light.old, [], []
    n2 = lambda v: torch.einsum("pbcrh,rs,pbcsh->p", v, gram, v)
    for p in torch.arange(NP, device="cuda").split(128):
        AP = torch.einsum("pbcrk,pckh->pbcrh", new.a[p], new.P[p]).double(); D = torch.einsum("pbcrk,pckh->pbcrh", old.a[p] - new.a[p], new.P[p]).double()
        d, size = n2(D).clamp_min(0), n2(AP); ab.append(d.sqrt()); rel.append((d / size.clamp_min(1e-300)).sqrt())
    return torch.cat(rel), torch.cat(ab)


def deviation(x, ref, gram):
    """Of E against a reference (worklog 149A's measures): flux (sum of |difference of the patch fluxes| over the flux), l2 over all patches in the metric of the modes, and of the single patches (those with at least a
    thousandth of the mean flux): median, ninth decile, largest. All relative. ``field`` (added 20:21, after one large patch was seen to carry the l2 of the Spaceship): the same l2 with every patch's square divided
    by its area, which is the L2 of the light as a field over the surfaces (the coefficients are fluxes of a patch; l2 weighs a patch by the square of its area)."""
    fx, fr = x.double().sum((1, 3)), ref.double().sum((1, 3)); dx = (x - ref).double()
    n2 = lambda v: torch.einsum("pbcr,rs,pbcs->p", v, gram, v).clamp_min(0)
    each, size = n2(dx), n2(ref.double()); lit = fr.sum(1) > 1e-3 * fr.sum(1).mean(); own = (each / size.clamp_min(1e-300)).sqrt()[lit]; A = car.patch_area.double()
    return dict(flux=float((fx - fr).abs().sum() / fr.sum()), l2=float((each.sum() / size.sum()).sqrt()), field=float(((each / A).sum() / (size / A).sum()).sqrt()), median=float(own.median()), ninth=float(own.quantile(.9)),
                largest=float(own.max()))


def gram_of_modes():
    B = model.modes().detach().double()
    return B @ B.T


def spearman(x, y):
    rank = lambda v: torch.argsort(torch.argsort(v)).double()
    a, b = rank(x), rank(y); a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-300))


class ArmFactors(KeptFactors):
    """KeptFactors that can be told which patches hold. ``plan``: None (the rule of KeptFactors with ``tolerance``, to the bit), or a dict: hold [P] bool, the patches whose c and a are kept (the others are made
    again), and optionally small [P] bool, the patches whose Q and P are kept as well (KeptFactors makes these two anew on every patch). ``snapshot`` and ``restore`` take the factors back to a making."""

    plan = None

    def _ask(self, geometry):
        if self.plan is None or self.geometry is None:
            return super()._ask(geometry)
        with _by_tensor_cores():
            token, axes = self.model.tokens(geometry), geometry.x[:, AXES]
        asked = self._asked = dict(geometry=geometry, token=token, axes=axes)
        change = torch.linalg.vector_norm(token - self.token, dim=1) / torch.linalg.vector_norm(self.token, dim=1)
        turn = torch.linalg.vector_norm((axes - self.axes).view(self.P, 2, 3), dim=2).amax(1)
        change = torch.maximum(change, turn)
        hold, flat = self.plan["hold"], len(self.split.flat_patches)
        asked["change"] = torch.where(hold, change, torch.zeros_like(change))
        gone = ~hold[self._all]
        asked["order"] = torch.argsort(self._sets + (~gone).to(torch.uint8), stable=True)
        asked["many"] = self._answer = Told(torch.stack((gone[:flat].sum(), gone[flat:].sum())).to(torch.int32), self._answer)
        return self

    def follow(self, geometry):
        same = geometry is self.geometry
        small = None if self.plan is None or same else self.plan.get("small")
        old = (self.Q, self.receive) if small is not None else None
        super().follow(geometry)
        if old is not None:
            at = small.view(-1, 1, 1, 1)
            self.Q, self.receive = torch.where(at, old[0], self.Q), torch.where(at, old[1], self.receive)
        return self

    NAMES = ("token", "axes", "c", "Q", "receive", "flat", "full")

    def snapshot(self):
        return dict(geometry=self.geometry, **{n: getattr(self, n).clone() for n in self.NAMES})

    def restore(self, kept):
        wait()
        for n in self.NAMES: setattr(self, n, kept[n].clone())
        self.geometry, self._asked, self._source = kept["geometry"], None, None
        self.change = torch.zeros_like(self.change)


def armed(r):
    """The renderer's KeptFactors replaced by an ArmFactors of the same generator, states and tolerance."""
    old = r.factors
    r.factors = ArmFactors(old.model, old.states, old.tolerance, old.chunk)
    del old; free()
    return r.factors


def compose(r, source):
    """The state at the present poses from this source state (FirstHitRenderer._composed, with the source given in place of asked), held for image()."""
    def points(adapter, incident, unread=None): return source
    points.own = True
    R = r._composed(points, Stages())
    r.state, r._state_revision, r._with_chains = R, r.carrier.pose_revision, r.chains is not None
    return R


def picture(r, seed=1000, images=16, spp=16):
    """[H, W, 3] float32: the held state's image without the camera's noise, the same numbers of the camera for the same seed. LR3: images x spp samples of a pixel as image() gives them; the Spaceship: the scene's pixel
    filter (experiments/coflo158/ship.py, filtered: 16 sub-pixels x ``images`` samples), as its references have it."""
    if SCENE == "dining":
        return filtered(r, seed, images)
    if SCENE != "lr3":
        return S3.filtered(r, seed, each=images).astype(np.float32)
    W, H = r.adapter.resolution
    return np.mean([r.image(spp, seed + 7 * j, reconstructor=None)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for j in range(images)], 0).astype(np.float32)


FINE = 4


def tent(x):
    """[H, W, C] with the scene's pixel filter from an image of FINE x FINE sub-pixels (experiments/coflo158/ship.py, tent; experiments/coflo155/data.py)."""
    k = torch.arange(-FINE, FINE, device=x.device)
    w = (1 - (k + .5).abs() / FINE).to(x.dtype)
    for _ in range(2):
        n = x.shape[0] // FINE
        at = torch.arange(n, device=x.device)[:, None] * FINE + FINE // 2 + k
        v = w * ((at >= 0) & (at < n * FINE))
        x = torch.einsum("pk,pkwc->pwc", v / v.sum(1, keepdim=True), x[at.clamp(0, n * FINE - 1)]).transpose(0, 1)
    return x


def filtered(r, seed, each=16):
    """[H, W, 3] float32 on the host: the held state's image with the scene's pixel filter, by FINE^2 x ``each`` samples a pixel (experiments/coflo158/ship.py, filtered)."""
    import copy
    view = copy.copy(r.adapter); W, H = view.resolution; view.resolution, x = (W * FINE, H * FINE), 0
    for j in range(each):
        x = x + r.image(1, seed + j, adapter=view, reconstructor=None)[0].float() / each
    return tent(x.view(H * FINE, W * FINE, 3)).cpu().numpy().astype(np.float32)


def path_traced(spp, seed=77001, batch=8):
    """LR3: [2, H, W, 3] float32, two halves of ``spp`` samples a pixel each: Mitsuba's path tracer on the adapter's camera rays at the poses that Mitsuba's scene stands at (experiments/coflo140/reference.py, all depths at once)."""
    import drjit as dr
    ad = s.adapter; W, H = ad.resolution; depth = s.P["depth"]; out = []
    for h in (0, 1):
        acc, done = np.zeros((W * H, 3), np.float64), 0
        while done < spp:
            b = min(batch, spp - done); ray, pixel = ad.rays((seed + 1000 * h) * 7919 + done, b); pix = np.array(pixel).astype(np.int64)
            integrator, sampler = mi.load_dict(dict(type="path", max_depth=depth + 1, rr_depth=depth + 100)), mi.load_dict(dict(type="independent"))
            sampler.seed(((seed + 1000 * h) * 104729 + done + 1) & 0xffffffff, W * H * b)
            value, _, _ = integrator.sample(ad.scene, sampler, mi.RayDifferential3f(ray), None, mi.Bool(True))
            rgb = np.stack([np.asarray(value[c], np.float64) for c in range(3)], -1); rgb[~np.isfinite(rgb).all(-1)] = 0.
            np.add.at(acc, pix, rgb); del integrator, sampler, value; done += b
        out.append((acc / spp).reshape(H, W, 3).astype(np.float32))
    return np.stack(out)


show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)


def blocks(v, n=8):
    H, W, _ = v.shape
    return v[:H // n * n, :W // n * n].reshape(H // n, n, W // n, n, 3).mean((1, 3))


def apart(x, y):
    """The image x against y: light % (sum over sum, less one), relative L2 % of the pixels and of means over 8 x 8 pixels, PSNR of the shown (sRGB) images, mean absolute difference of the shown images."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64); rel = lambda a, b: 100 * float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return dict(light=100 * float(x.sum() / y.sum() - 1), l2=rel(x, y), blocks=rel(blocks(x), blocks(y)), psnr=float(-10 * np.log10(((show(x) - show(y)) ** 2).mean() + 1e-30)), mae=float(np.abs(show(x) - show(y)).mean()))
