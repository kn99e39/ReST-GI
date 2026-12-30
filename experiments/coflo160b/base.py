"""base.py: shared by the trials on a Global generator without positions: the scene, its inputs at a pose (F, source moments), the traced light, what every patch sends back of the light of each bin."""
import gc
from placements import *                                                # noqa: F403
from moved import DATA, off

def setup(name):
    small = .04 if name == "bmw27" else None
    scene = Scene(name).compile(); P = scene.carrier.NP
    traced = dict(np.load(DATA / f"{name}.npz")); traced.update(np.load(DATA / f"{name}_more.npz"))
    truth = lambda n: torch.as_tensor(traced["rest_traced" if n == "rest" else f"{n}|traced"], device="cuda")
    scene.place({})
    model = GT.load(Path(os.environ["COFLO140B_TRAINED"]) / name / "many_1" / "generator.pt")[0].requires_grad_(False)
    fast = Lean(scene, model, small=small, quick=False)
    gc.collect(); torch.cuda.empty_cache()
    hold = [torch.empty((P, P), dtype=torch.float32, device="cuda") for _ in range(2)]
    def inputs(moves, state=False):
        scene.place(moves); fast.r.coupling._tables.pop("geometry", None)
        r = fast.r; rel = r.coupling.rel; r._follow(); r.coupling.update()
        s = r.points.add(r.adapter, r.states.incident(moments=True), r.seed, None); m = s.moments.view(P, -1, 5, 3).float()
        if rel._far is None:
            rel._far = hold[0].zero_(); rel.program.far_factors(rel.stood, rel._given[1], rel._stood_links, rel._far)
        rel._blank = hold[1].copy_(rel._far)
        import generators as G
        g = r.coupling.patch_geometry(*r.local)
        return (g, m, s) if state else (g, m)
    names = ["rest"] + [t["name"] for t in MOVES[name]["tests"] if f"{t['name']}|traced" in traced]
    return SimpleNamespace(scene=scene, car=scene.carrier, P=P, truth=truth, inputs=inputs, names=names, model=model, fast=fast)

def albedo(b):
    """[P, NB, 3]: the share of the flux that arrives in a bin, evenly over it and over the patch, that the patch sends back."""
    car = b.car; out = torch.zeros(b.P, car.NB, 3, device="cuda")
    for g, (p, W) in b.scene.spatial.groups.items():
        if g < 0: continue
        K = b.scene.operators[g]; K = K.dense() if isinstance(K, RotationOperator) else K
        n_in = K.shape[2]; col = K.view(3, -1, n_in).sum(1).view(3, car.NB, -1).mean(2)                  # [3, NB]
        s = math.isqrt(W.shape[3]); h = torch.ones(s, device="cuda"); h[0] = h[-1] = .5; h = (h[:, None] * h / (h.sum() ** 2)).flatten()
        out[p] = torch.einsum("cb,pc->pbc", col.cuda().float(), torch.einsum("pcs,s->pc", W.sum(2).cuda().float(), h))
    return out

def bare(b):
    """[P]: the share of a patch on which nothing lies; and [partial rows] for its nodes."""
    ex, x = b.fast.r.coupling.exposure, torch.ones(b.P, device="cuda")
    if ex is None: return x
    code = ex.code[:b.P].long(); x[code == -2] = 0.; on = torch.nonzero(code >= 0)[:, 0]
    for q in on.split(1024): x[q] = ex.e[code[q]].float().mean((1, 2))
    return x

def sent(b, flux):
    """An outgoing state of the patches (all flat) with this flux [P, 3], even over the bare part of each patch."""
    out = b.fast.r.states.outgoing(); s = out.nodes[0]; ex = b.fast.r.coupling.exposure; h = torch.ones(s, device="cuda"); h[0] = h[-1] = .5
    w = (h[:, None] * h).flatten().expand(b.P, -1).clone()
    if ex is not None and len(ex.partial):
        code = ex.code[:b.P].long(); rows = torch.nonzero(code >= 0)[:, 0]; w[rows] *= ex.pushed(7, s)[code[rows]].float()
    out.flat[:] = ((w / w.sum(1, keepdim=True).clamp_min(1e-20))[:, :, None] * flux[:, None])[b.fast.r.states.split.flat_patches]
    return out
