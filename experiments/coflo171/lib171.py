"""lib171.py: worklog 171: what the rule of the states' forms (coflo.transport.split_states.worth) counts as error. Nothing of coflo/ is changed: the other measures are put in at run time.

  by_direction(operator)     every form that coflo.transport.lobes.shorter makes of a compiled response, before it leaves any out, with what strays of it for light from every single incident node
  shorter_by(statistic)      a stand-in for lobes.shorter inside split_states: the forms ordered by the mean (the present rule, to the bit), by a quantile ("q95") or by the worst case ("worst") over the incident nodes
  measure(statistic, area)   context: split_states chooses by that statistic, and with area=False every patch counts as one of the nominal area (worth and within see a carrier whose areas are all equal)
  Recorder                   context: what worth and within were asked and what they answered
  load(scene)                lr3 | pillars | dining as worklog 170 loads them (experiments/coflo170/arms.py): the partition in force, the scene's generator

What strays, by incident direction. lobes.shorter takes, for light that arrives evenly, the flux that a form sends into another outgoing direction bin than the response itself, as a share of all the flux the
response sends: a mean over the incident nodes i of one azimuth sector with their projected solid angles m_i as weights. Here the same flux is kept node by node,

    s_i = 1/2 sum over outgoing bins |flux that the form sends there less what the response sends there, for a unit of flux arriving at node i| / mean albedo        (mean over the colours)

so that sum_i m_i s_i / sum_i m_i is the number of lobes.shorter. q95: the least s that nodes with 0.95 of the projected solid angle stay below. worst: the largest s_i. A node is a hat of the response's own
incident lattice, no single direction: what is narrower than the lattice is not seen here either."""
import contextlib, gc, json, math, os, sys, time
ROOT = "C:/Projects/ReST-GI"; E = ROOT + "/experiments/"; OUT = ROOT + "/results/coflo171/"
if ROOT not in sys.path: sys.path.insert(0, ROOT)
SCENE = os.environ.get("COFLO171_SCENE", "")
if SCENE == "dining":
    sys.path[1:1] = [E + q for q in ("coflo152", "coflo150b", "coflo150a", "coflo150")]
    import dining                                                       # first (experiments/coflo150)
    from profile_moving import path_of
elif SCENE == "lr3":
    sys.path[1:1] = [E + "coflo140c", E + "coflo140"]
    import scene as LR                                                  # first (experiments/coflo140c)
    import generators as G
elif SCENE:
    sys.path[1:1] = [E + "coflo162"]
    os.environ.setdefault("COFLO158_GENERATOR", open(f"{ROOT}/results/coflo162/three/{SCENE}.generator").read().strip()); os.environ.setdefault("COFLO158_DEVICE", ".85"); os.environ["THREE_SCENE"] = SCENE
    import three as T
import numpy as np, torch
if SCENE: torch.cuda.set_per_process_memory_fraction(.85)
from coflo.transport import lobes as L
from coflo.transport import split_states as SS
QUANTILE = .95                                                          # (the task's: "a high quantile (0.95)")
STATISTICS = "mean", "q95", "worst"


def by_direction(operator, tolerances=L.STEPS, hats=L.HATS):
    """[(Columns, mean, s [incident nodes] float64)] of every form of lobes.shorter, none left out, in the order in which it makes them; and m_in [incident nodes], the nodes' projected solid angles, and
    the albedo for light from every node over the mean albedo [incident nodes]. The lines are those of lobes.shorter; ``mean`` is its own expression, so that it is the same to the bit."""
    nz, nphi = operator.nz, operator.nphi
    m_out, m_in = (L.node_shares(nz, nphi, round(math.sqrt(n // (nz * nphi))), operator.device) for n in operator.shape[1:])
    K = operator.spectrum.to(torch.complex128)                                  # [3, frequencies, nz ao, nz ai]
    rho = (K[:, 0].real.sum(1) * m_in).sum(1) / m_in.sum()
    rest = K.clone()
    rest[:, 0] -= nphi * rho[:, None, None] * m_out[None, :, None]
    L2 = lambda x: x * m_in.sqrt() / m_out.sqrt()[:, None]
    B, R, top = L2(K), L2(rest), float(rho.max())

    def strayed(held, basis):
        gone = (held - held @ basis @ basis.mH) * m_out.sqrt()[:, None] / m_in.sqrt()
        by_bin = torch.fft.irfft(gone, n=nphi, dim=1).view(3, nphi, nz, -1, gone.shape[-1]).sum(3)
        mean = float((.5 * (by_bin.abs().sum((1, 2)) * m_in).sum(1) / (rho * m_in.sum()).clamp_min(1e-12)).mean())
        return mean, (.5 * by_bin.abs().sum((1, 2)) / rho.clamp_min(1e-12)[:, None]).mean(0)
    size, V = torch.linalg.eigh((R.mH @ R).sum(0) / 3)
    size, incident = size.clamp_min(0).sqrt(), round(math.sqrt(len(m_in) // nz))
    flux = L.Columns.uniform(nz, nphi, round(math.sqrt(len(m_out) // nz)), incident, operator.device)
    flux._sent = flux._sent * rho[:, None, None]
    forms = [(flux, *strayed(R, torch.zeros_like(V[..., :1])))]
    for t in tolerances:
        keep = size > t * top
        bases = [V[m][:, keep[m]] for m in range(len(V))]
        bases[0] = torch.linalg.qr(torch.cat((m_in.sqrt()[:, None].to(V.dtype), bases[0]), 1)).Q
        op = object.__new__(L.Columns)
        op._set(nz, nphi, *L._in_waves(B, m_out, m_in, nz, nphi, bases), m_out)
        wide = torch.zeros((len(V), len(m_in), max(v.shape[1] for v in bases)), dtype=V.dtype, device=V.device)
        for m, v in enumerate(bases):
            wide[m, :, :v.shape[1]] = v
        forms.append((op, *strayed(B, wide)))
    axis = torch.linspace(0, 1, incident, dtype=L.DT, device=operator.device)
    for a in hats:
        h = torch.ones_like(axis)[:, None] if a == 1 else (1 - (axis[:, None] * (a - 1) - torch.arange(a, dtype=L.DT, device=axis.device)).abs()).clamp_min(0)
        h = (h[:, None, :, None] * h[None, :, None, :]).reshape(len(axis) ** 2, a * a)
        rings = [torch.linalg.qr(m[:, None].sqrt() * h).Q for m in m_in.view(nz, -1)]
        basis = torch.block_diag(*rings).to(K.dtype).expand(len(V), -1, -1)     # (the same in every sector: for all frequencies)
        op = object.__new__(L.Columns)
        op._set(nz, nphi, *L._in_waves(B, m_out, m_in, nz, nphi, basis), m_out)
        op.shares = "bin by bin", a, len(m_in), len(m_out)
        forms.append((op, *strayed(B, basis)))
    return forms, m_in, (K[:, 0].real.sum(1) / rho.clamp_min(1e-12)[:, None]).mean(0)


def statistic(name, mean, s, m):
    """One number of what strays by incident node: the mean as lobes.shorter has it, the QUANTILE by projected solid angle, or the largest."""
    if name == "mean":
        return mean
    if name == "worst":
        return float(s.max())
    order = torch.argsort(s)
    share = torch.cumsum(m[order], 0) / m.sum()
    return float(s[order][int(torch.searchsorted(share, torch.tensor(QUANTILE - 1e-12, dtype=share.dtype, device=share.device)).clamp_max(len(s) - 1))])


def ordered(forms, m, name):
    """lobes.shorter's last lines with another number: the fewest numbers first, and a form that strays no less than one of fewer numbers is left out."""
    out = []
    for op, wrong in sorted(((op, statistic(name, mean, s, m)) for op, mean, s in forms), key=lambda f: (f[0].numbers, f[1])):
        if not out or wrong < out[-1][1]:
            out.append((op, wrong))
    return out


def shorter_by(name):
    def shorter(operator, tolerances=L.STEPS, hats=L.HATS):
        forms, m, _ = by_direction(operator, tolerances, hats)
        return ordered(forms, m, name)
    return shorter


class Even:
    """A carrier as the rule sees it when the area does not count: every patch has the nominal area (a square of the least patch size). At an equal count of floats the value itself does not matter."""

    def __init__(self, carrier):
        self._carrier = carrier
        self.patch_area = torch.full_like(carrier.patch_area, min(float(s.patch_size) for s in carrier.specs) ** 2)

    def __getattr__(self, name):
        return getattr(self._carrier, name)


@contextlib.contextmanager
def measure(name="mean", area=True):
    """split_states chooses the forms by this statistic of what strays, with or without the patch's area. measure("mean", True) changes nothing."""
    kept, even = (SS.shorter, SS.worth, SS.within), {}
    if name != "mean":
        SS.shorter = shorter_by(name)
    if not area:
        worth, within = SS.worth, SS.within
        flat = lambda car: car if isinstance(car, Even) else even.setdefault(id(car), Even(car))
        SS.worth = lambda carrier, *a, **k: worth(flat(carrier), *a, **k)
        SS.within = lambda carrier, *a, **k: within(flat(carrier), *a, **k)
    try:
        yield
    finally:
        SS.shorter, SS.worth, SS.within = kept


class Recorder:
    """What worth (by a price) or within (by a budget) was asked while it is open: groups [(patches, albedo, strayed, numbers)], picks (a patch's form in its group, before what is pinned by a price), said (within's)."""

    def __enter__(self):
        self.groups, self.picks, self.said, self._kept = [], [], None, (SS.worth, SS.within)
        worth, within = self._kept
        inner = [0]

        def worth_(carrier, patches, albedo, strayed, numbers, price, **k):
            pick = worth(carrier, patches, albedo, strayed, numbers, price, **k)
            if not inner[0]:
                self.groups.append((patches.cpu().numpy(), float(albedo), [float(x) for x in strayed], [int(x) for x in numbers])); self.picks.append(pick.cpu().numpy())
            return pick

        def within_(carrier, budget, groups, rows, holds=None):
            inner[0] += 1
            try:
                picks, said = within(carrier, budget, groups, rows, holds)
            finally:
                inner[0] -= 1
            self.groups = [(p.cpu().numpy(), float(a), [float(x) for x in s], [int(x) for x in n]) for p, a, s, n, _ in groups]
            self.picks, self.said = [p.cpu().numpy() for p in picks], {q: said[q] for q in ("budget", "holds", "price", "at_price", "counted", "refused")} | dict(dealt=len(said["dealt"]))
            return picks, said
        SS.worth, SS.within = worth_, within_
        return self

    def __exit__(self, *a):
        SS.worth, SS.within = self._kept


def numbers_held(split, NP):
    """[NP] int32: the numbers a patch holds of its response (1: the flux alone, or a patch that is flat; 0 is not used)."""
    held = np.ones(NP, np.int32)
    for part in split.parts:
        at = part.patches.cpu().numpy()
        held[at] = np.maximum(held[at], part.op.numbers)
    return held


def load(scene=None):
    """The scene as worklog 170 loaded it: (car, adapter, model, make(**how) -> renderer without Reconstructor, place(k, mitsuba=False), truth {frame: image or None}, warm, domains, s)."""
    from types import SimpleNamespace
    scene = scene or SCENE
    if scene == "dining":
        from coflo.training.global_training import load as get
        model, meta = get(os.environ["COFLO153_MODEL"]); P = meta["settings"]
        room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile(); room.place(path_of(0, 48)); car, adapter = room.carrier, room.adapter
        make = lambda **how: room.renderer(model, links=P["links"], rays=P["rays"], reconstructor=None, **how)
        place = lambda k, mitsuba=False: adapter.place(car, dining.placement(path_of(k % 48, 48)), mitsuba=mitsuba)
        M = np.load(os.environ["COFLO153_REFERENCE"]); truth = {k: M[f"frame_{i}"].astype(np.float64) for i, k in enumerate((0, 16, 32))}; warm, domains, s = 8, (), room
    elif scene == "lr3":
        s = LR.Scene("lr3").compile(); s.place({}); G.bodies(s.objects); car, adapter = s.carrier, s.adapter
        model = G.load(os.environ["COFLO140C_KEPT"] + "/generator.pt")[0].requires_grad_(False)
        make = lambda **how: LR.FirstHitRenderer(adapter, car, s.operators, s.spatial, model, (s.features, s.frame), reconstructor=None, **how)
        make0 = lambda **how: LR.FirstHitRenderer(adapter, car, s.operators, s.spatial, None, (s.features, s.frame), reconstructor=None, **how)       # (no generator: the light scattered twice, as worklog 158A looked at the armrest)
        place = lambda k, mitsuba=False: s.place({} if k < 0 else {"sofa": ([0, 0, -.01 * (1 + k % 12)], 0.)}, mitsuba=mitsuba)      # (frame -1: at rest; frame 11: the sofa 12 cm from its place)
        truth, warm, domains = {-1: None, 11: None}, 80, ()
    else:
        S = T.S; s = T.Three(scene).compile(); d = s.canopy(); model = s.learned(); car, adapter = s.carrier, s.adapter
        assert model is not None, "no generator: COFLO158_GENERATOR"
        make = lambda **how: s.renderer(model, medium=d, chains=dict(count=1 << 20), reconstructor=None, **how)
        place = lambda k, mitsuba=False: s.place(S.path_of(k % 48), mitsuba=mitsuba)
        truth, warm, domains = T.references(scene), 70, d
    H, W = next(v for v in [*truth.values(), np.zeros((adapter.resolution[1], adapter.resolution[0], 3))] if v is not None).shape[:2]
    print(f"{scene}: {car.NP} patches on {len(car.specs)} surfaces, image {W} x {H}; generator {type(model).__name__}", flush=True)
    return SimpleNamespace(scene=scene, car=car, adapter=adapter, model=model, make=make, make0=make0 if scene == "lr3" else None, place=place, truth=truth, warm=warm, domains=domains, s=s, H=H, W=W)


def patch_map(r, adapter, H, W):
    """[H, W] int32: the patch that the middle of every pixel shows first (-1: none), by the renderer's own scene for kernels (experiments/coflo170/arms.py)."""
    eye, ahead, right, up = (np.asarray(x, np.float64).reshape(3) for x in adapter.pinhole())
    x, y = np.meshgrid((np.arange(W) + .5) / W * 2 - 1, 1 - (np.arange(H) + .5) / H * 2)
    dirs = ahead + x[..., None] * right + y[..., None] * up; dirs = (dirs / np.linalg.norm(dirs, axis=2, keepdims=True)).reshape(-1, 3)
    q = torch.tensor(dirs, dtype=torch.float32, device="cuda").contiguous()
    return r.tracer.addressed(torch.tensor(eye, dtype=torch.float32, device="cuda").expand(len(q), 3).contiguous(), q)[0].cpu().numpy().reshape(H, W).astype(np.int32)


def free():
    gc.collect(); torch.cuda.empty_cache()


FINE = 4


def tent(x):
    """[H, W, C] with the scene's pixel filter from an image of FINE x FINE sub-pixels (experiments/coflo158/ship.py, tent)."""
    k = torch.arange(-FINE, FINE, device=x.device)
    w = (1 - (k + .5).abs() / FINE).to(x.dtype)
    for _ in range(2):
        n = x.shape[0] // FINE
        at = torch.arange(n, device=x.device)[:, None] * FINE + FINE // 2 + k
        v = w * ((at >= 0) & (at < n * FINE))
        x = torch.einsum("pk,pkwc->pwc", v / v.sum(1, keepdim=True), x[at.clamp(0, n * FINE - 1)]).transpose(0, 1)
    return x


def picture(r, scene, seed=1000, images=16, spp=16, parts=False):
    """[H, W, 3] float64: the held state's image without the camera's noise, the same numbers of the camera for the same seed, as the scene's reference has its pixels (experiments/coflo175/lib175.py, picture): LR3
    images x spp samples of a pixel as image() gives them (its reference is traced on the same camera rays); the Dining Room and the Spaceship the scene's pixel filter, FINE^2 sub-pixels x ``images`` samples."""
    W, H = r.adapter.resolution
    if scene == "lr3":                                                  # parts: also the part that is read from the state (H: without a generator the light scattered twice, worklog 158A section 4)
        got = [r.image(spp, seed + 7 * j, reconstructor=None) for j in range(images)]
        whole = np.mean([g[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for g in got], 0)
        return (whole, np.mean([g[1]["H"].cpu().numpy().reshape(H, W, 3).astype(np.float64) for g in got], 0)) if parts else whole
    import copy
    view = copy.copy(r.adapter); view.resolution, x = (W * FINE, H * FINE), 0
    for j in range(images):
        x = x + r.image(1, seed + j, adapter=view, reconstructor=None)[0].float() / images
    return tent(x.view(H * FINE, W * FINE, 3)).double().cpu().numpy()


def path_traced(s, spp, seed=77001, batch=8, max_depth=None):
    """LR3: [2, H, W, 3] float32, two halves of ``spp`` samples a pixel each: Mitsuba's path tracer on the adapter's camera rays at the poses that Mitsuba's scene stands at (experiments/coflo175/lib175.py, path_traced).
    max_depth: Mitsuba's (2: the light of the sources scattered once; 3: and twice); None: the scene's depth, as the renderer with its generator has it. The same seed gives the same rays and the same random
    numbers whatever the depth, so that the difference of two depths holds the noise of the deeper part alone."""
    import mitsuba as mi
    ad = s.adapter; W, H = ad.resolution; depth = s.P["depth"] if max_depth is None else max_depth - 1; out = []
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


def scattered_twice(s, spp, seed=77001):
    """LR3: [2, H, W, 3] float32, two halves: the light that was scattered exactly twice on its way from a source to the camera, path traced (depth 3 less depth 2 with the same random numbers): what the renderer
    without a generator reads from its state (worklog 158A section 4 measured the armrest in this light; results/lr3_bands/bands.py made its reference so)."""
    return path_traced(s, spp, seed, max_depth=3) - path_traced(s, spp, seed, max_depth=2)
