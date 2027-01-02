"""subspaces.py GENERATOR.pt OUT.json: worklog 167: what the factors of the present Global generator do over placements (its generator as it is; nothing is trained, no image is made). SUB_SCENE: lr3 (default: the table moves
and turns within its trained range, +-45 degrees), or original / pillars / floor: a Spaceship scene of experiments/coflo162/three.py (the ship within its trained range: +-1 in x and z, rise 0 to 0.6, any turn).

The generator gives a patch, per colour, the incident Global light E = B (a P g): a [64 bins x 16 node modes, 16], P [16, 24], g [24] the latent of the scene. Over PLACES placements of the table inside its trained range
(with turns), and for three groups of patches (of the table; standing, near it; standing, far):

  held      a of the rest pose kept, P and g of the placement:   |a_0 P_i g_i - a_i P_i g_i| / |a_i P_i g_i|          (what the present rule leaves where it keeps a: token and frame within 0.1)
  adapted   the best P' for the kept a:                          |(1 - Pi_0) a_i P_i g_i| / |a_i P_i g_i|             (Pi_0: the projection onto the columns of a_0; free least squares, an upper limit of what
                                                                                                                       adapting P can recover), also with P' g' kept non-negative (nnls)
  the same for the operator a P in place of the light a P g (Frobenius), and for a alone
  spectra   singular values of [a_1 .. a_n], [a_1 P_1 .. a_n P_n] and [a_1 P_1 g_1 .. a_n P_n g_n] of a patch: how many directions they fill (16 would do for a fixed a)
  turned    the table turned by 22.5 and 45 degrees, its patches that face up: a against a of the rest pose as it is (fixed to the patch), and with its sectors shifted by the turn (fixed to the world)
  rank      singular values of the receivers' side [a_p P_p]_p and of the senders' side [Q_p c_p]_p at rest, and of g over the placements: how many of the 24 directions of the latent are used

Only subspaces and the light are compared: c and Q, P and a are each fixed only up to an invertible 16 x 16 matrix."""
import json, sys
import os
SCENE = os.environ.get("SUB_SCENE", "lr3")
lean = None
if SCENE in ("lr3", "bmw27"):
    sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo140c"]
    from scene import *                                                 # noqa: F401,F403  (first)
    import generators as G
    THING = dict(lr3="table", bmw27="car")[SCENE]
    s = Scene(SCENE).compile(); s.place({}); model = G.load(sys.argv[1])[0].requires_grad_(False); car = s.carrier
    if SCENE == "lr3" or not os.environ.get("SUB_LEAN"):               # (BMW27: 14 GB of states at the default price; it needs a card of 24 GB)
        r = FirstHitRenderer(s.adapter, car, s.operators, s.spatial, model, (s.features, s.frame), clusters=True, reconstructor=None)
    else:                                                               # the relation and the source state alone, as the training made them (scene.Lean; it does not run on the relation of the present code)
        lean = Lean(s); r = lean.r
    body, others = s.objects[THING], [on for on in s.objects.values()]; middle = s.middle[THING]; centre = s.centres(); NAME = "the " + THING
    place = lambda v: s.place({} if v is None else {THING: ([v[0], 0., v[2]], v[3])}, mitsuba=False)
    lo = lambda q: MOVES[SCENE]["ranges"][THING][q]; draw = lambda rng: [rng.uniform(*lo("x")), 0., rng.uniform(*lo("z")), float(rng.uniform(*lo("turn")))]
else:
    sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo162"]
    import gc, math, time
    import three as T3, torch, numpy as np
    S3 = T3.S; say = S3.say
    s = T3.Three(SCENE).compile(); d = s.canopy(); s.place(S3.path_of(0), mitsuba=True); model = S3.GT.load(sys.argv[1])[0].requires_grad_(False); car = s.carrier
    r = s.renderer(model, medium=d, chains=dict(count=1 << 20), reconstructor=None)
    names = [x.shape_id for x in car.specs]; on = torch.tensor([n in s.moving for n in names], device="cuda")[car.patch_surface]
    body, others, middle, NAME = on & ~r.chains.unread, [on], s.middle, "the ship, read"       # (the patches of the ship whose state a camera reads; its metal and glass are a group of their own below)
    centre = car.rays(torch.arange(car.NP, device="cuda"), torch.zeros(car.NP, dtype=torch.long, device="cuda"), torch.full((car.NP, 4), .5, dtype=torch.float64, device="cuda"))[0]
    def place(v):
        dx, rise, dz, turn = (0., 0., 0., 0.) if v is None else v; a = math.radians(turn); R_, M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]), np.eye(4)
        M[:3, :3], M[:3, 3] = R_, s.middle - R_ @ s.middle + np.array([dx, rise, dz]); s.adapter.place(car, {n: M for n in s.moving}, mitsuba=False)
    draw = lambda rng: [rng.uniform(-1, 1), rng.uniform(0, .6), rng.uniform(-1, 1), float(rng.uniform(-180, 180))]
import torch.nn.functional as Fn                                       # noqa: E402  (after coflo, which sets the environment of Dr.Jit)
from scipy.optimize import nnls                                       # noqa: E402
PLACES, EACH, D = int(os.environ.get("SUB_PLACES", 48)), int(os.environ.get("SUB_EACH", 64)), torch.float64
NP, NB = int(car.NP), int(car.NB); place(None); LIGHT = bool(os.environ.get("SUB_LIGHT"))     # SUB_LIGHT: no state is composed, only the relation and the source state are brought to the poses (BMW27: its composition does not fit 18 GB)
if lean is None and not LIGHT: r.update()


def inputs_now():
    """(PatchGeometry, bin moments of the source state [NP, NB, 5, 3]) at the present poses."""
    if lean is not None:
        geo, src = lean.inputs(); return geo, src.moments.view(NP, NB, 5, 3)
    if LIGHT:
        r._follow(); r.coupling.update()
    else:
        r.update()
    geo = r.coupling.patch_geometry(*r.local)
    return geo, r.points.add(r.adapter, r.states.incident(moments=True), r.seed, None if r.chains is None else r.chains.patches).moments.view(NP, NB, 5, 3)

K, RHO, R = model.K, model.RHO, model.R_out
table = body; moving = torch.zeros(NP, dtype=torch.bool, device="cuda")
for on in others: moving |= on
away = (centre - torch.as_tensor(middle, device="cuda")).norm(dim=1)
gen = torch.Generator(device="cuda").manual_seed(167)
def some(mask, n=EACH): k = torch.nonzero(mask)[:, 0]; return k[torch.randperm(len(k), generator=gen, device="cuda")[:n]].sort().values
near = ~moving & (away < torch.quantile(away[~moving], .08)); far = ~moving & (away > torch.quantile(away[~moving], .5))
GROUPS = {NAME: some(table), "stands, near": some(near), "stands, far": some(far)}
if lean is None and SCENE != "lr3" and r.chains is not None:      # (the Spaceship: the ship's patches that no camera reads; BMW27: those of the car, which are also among "the car")
    GROUPS = {NAME: GROUPS[NAME], ("the car's metal and glass" if SCENE == "bmw27" else "the ship, metal and glass"): some(moving & r.chains.unread), **{k: v for k, v in GROUPS.items() if k != NAME}}
patches = torch.cat(list(GROUPS.values())); part = np.cumsum([0] + [len(v) for v in GROUPS.values()])


def at(moves):
    """Of the patches chosen: a [n, 3, NB * R, K], P [n, 3, K, RHO]; g [3, RHO]; their tokens and axes."""
    place(moves); geo, m = inputs_now(); inputs = model.factor_inputs(geo); t = inputs["token"]
    _, _, Pm, a = model.factors(inputs, geo, patches)
    g = torch.einsum("pcrk,pck->cr", Fn.softplus(model.head_Q(t)).view(NP, 3, RHO, K), model.sender_latent(t, geo, m))
    return a.permute(0, 2, 1, 3, 4).reshape(len(patches), 3, NB * R, K).to(D).cpu(), Pm.to(D).cpu(), g.to(D).cpu(), t[patches].cpu(), geo.x[patches, 3:9].cpu(), geo, inputs


rng = np.random.default_rng(167); places = [None] + [draw(rng) for _ in range(PLACES)]
A, Pm, Gs, T, X = [], [], [], [], []
for k, moves in enumerate(places):
    a, p, g, t, x, geo, inputs = at(moves); A.append(a); Pm.append(p); Gs.append(g); T.append(t); X.append(x)
    if k == 0:                                                         # the rank of the latent, over all patches at rest
        rec, send = torch.zeros((3, RHO, RHO), dtype=D, device="cuda"), torch.zeros((3, RHO, RHO), dtype=D, device="cuda")
        for q in torch.arange(NP, device="cuda").split(256):
            c, Q, P_, a_ = model.factors(inputs, geo, q); M = torch.einsum("pbcrk,pckh->pcbrh", a_.to(D), P_.to(D)).reshape(len(q), 3, NB * R, RHO)
            rec += torch.einsum("pcnh,pcni->chi", M, M); S = torch.einsum("pchk,pbckm->pchbm", Q.to(D), c.to(D)).reshape(len(q), 3, RHO, NB * 5); send += torch.einsum("pchn,pcin->chi", S, S)
        rank = dict(receivers=torch.linalg.eigvalsh(rec).clamp_min(0).sqrt().flip(1).cpu(), senders=torch.linalg.eigvalsh(send).clamp_min(0).sqrt().flip(1).cpu())
say("factors at", len(places), "placements of", len(patches), "patches")
A, Pm, Gs, T, X = torch.stack(A), torch.stack(Pm), torch.stack(Gs), torch.stack(T), torch.stack(X)      # [places, n, 3, 1024, K], [places, n, 3, K, RHO], [places, 3, RHO], ..
norm = lambda x, dims: x.pow(2).sum(dims).sqrt()


def of(a0, a1):
    """(a, a P, a P g, the residuals) of the patches a0 .. a1: one group at a time, for the memory."""
    a, p = A[:, a0:a1], Pm[:, a0:a1]; M = torch.matmul(a, p); E = torch.einsum("incdr,icr->incd", M, Gs)           # [places, n, 3, 1024, RHO], [places, n, 3, 1024]
    Qa = torch.linalg.qr(a[0]).Q                                                                             # [n, 3, 1024, K]: the columns of the kept a
    out = lambda x: x - torch.matmul(Qa, torch.matmul(Qa.transpose(-1, -2), x))                              # (1 - Pi_0) x
    res = dict(a=norm(out(a[1:]), (-1, -2)) / norm(a[1:], (-1, -2)), aP=norm(out(M[1:]), (-1, -2)) / norm(M[1:], (-1, -2)), light=norm(out(E[1:, ..., None]), (-1, -2)) / norm(E[1:], -1),
               held=norm(torch.einsum("ncdk,inckr,icr->incd", a[0], p[1:], Gs[1:]) - E[1:], -1) / norm(E[1:], -1), held_aP=norm(torch.matmul(a[0], p[1:]) - M[1:], (-1, -2)) / norm(M[1:], (-1, -2)),
               a_apart=norm(a[1:] - a[0], (-1, -2)) / norm(a[1:], (-1, -2)))                               # each [places - 1, n, 3]
    return a, M, E, res


# the table turned, its patches that face up
up = torch.nonzero(table[patches.cpu()].cpu() & (X[0][:, 1].abs() > .99))[:, 0]; turns = {}
for deg, shift in ((22.5, 1), (45., 2), (-22.5, -1)):
    a = at([0., 0., 0., deg])[0][up].reshape(len(up), 3, NB // car.nphi, car.nphi, R, K); a0 = A[0][up].reshape(len(up), 3, NB // car.nphi, car.nphi, R, K)
    off = lambda y: float((norm((a - y).reshape(len(up), 3, -1), -1) / norm(a.reshape(len(up), 3, -1), -1)).median())
    turns[str(deg)] = dict(patches=len(up), to_the_patch=off(a0), **{f"sectors_{k:+d}": off(torch.roll(a0, k, 3)) for k in (shift, -shift)})
say("turned", turns)
del r, lean; gc.collect(); torch.cuda.empty_cache()
moved = (T[1:] - T[0]).norm(dim=-1) / T[0].norm(dim=-1); turned = (X[1:] - X[0]).reshape(len(places) - 1, len(patches), 2, 3).norm(dim=-1).amax(-1); keeps = (torch.maximum(moved, turned) <= .1)      # [places - 1, n]: KeptFactors' rule
rows = {}
for (name, _), a0, a1 in zip(GROUPS.items(), part[:-1], part[1:]):
    Ag, M, E, res = of(a0, a1); k = keeps[:, a0:a1]; row = dict(patches=int(a1 - a0), kept_by_the_rule=float(k.double().mean()), token_moved=float(moved[:, a0:a1].median()), frame_turned=float(turned[:, a0:a1].median()))
    for q, v in res.items():
        v = v.mean(-1); row[q] = dict(median=float(v.median()), ninth=float(v.quantile(.9)), where_kept=float(v[k].median()) if bool(k.any()) else None, where_made_again=float(v[~k].median()) if bool((~k).any()) else None)
    rule = torch.where(k, res["held"].mean(-1), 0.); row["rule"] = dict(median=float(rule.median()), ninth=float(rule.quantile(.9)), mean=float(rule.mean())); row["adapted_mean"] = float(res["light"].mean())
    # non-negative: P' g' >= 0 with the kept a, on a few patches and placements
    nn = []
    for i in range(1, len(places), max(1, (len(places) - 1) // 6)):
        for n in range(0, a1 - a0, max(1, (a1 - a0) // 8)):
            for c in range(3):
                scale = float(E[i, n, c].norm()); z, e = nnls((Ag[0, n, c] / Ag[0, n, c].norm()).numpy(), (E[i, n, c] / scale).numpy()); nn.append(e)      # (scaled to 1: scipy 1.14 returns zero for small numbers as they are)
    row["adapted_nonnegative"] = dict(median=float(np.median(nn)), ninth=float(np.quantile(nn, .9)), count=len(nn))
    # spectra of a patch over the placements
    sp = {}
    for q, stack in (("a", Ag.permute(1, 2, 3, 0, 4).reshape(a1 - a0, 3, NB * R, -1)), ("aP", M.permute(1, 2, 3, 0, 4).reshape(a1 - a0, 3, NB * R, -1)), ("light", E.permute(1, 2, 3, 0))):
        e = torch.cat([torch.linalg.eigvalsh(torch.matmul(x.cuda(), x.cuda().transpose(-1, -2))).flip(-1).clamp_min(0).cpu() for x in stack.split(8)])      # the squares of the singular values, from the Gram matrix [1024, 1024]
        share = e.cumsum(-1) / e.sum(-1, keepdim=True)
        sp[q] = dict(columns=int(stack.shape[-1]), **{f"within_{j}": float(share[..., j - 1].median()) for j in (1, 4, 8, 16, 24, 32) if j <= min(stack.shape[-2:])},
                     **{f"for_{name_}": float(((share < level).sum(-1) + 1).double().median()) for name_, level in (("99", .99), ("999", .999), ("9999", .9999))})
    row["spectra"] = sp; rows[name] = row; del Ag, M, E, res; gc.collect()
    say(name, {q: (round(v["median"], 4) if isinstance(v, dict) and "median" in v else v) for q, v in row.items() if q != "spectra"}); say("   spectra", sp)
    json.dump(dict(places=len(places) - 1, groups=rows, turned=turns), open(sys.argv[2], "w"), indent=1)
gs = torch.linalg.svdvals(Gs.permute(1, 0, 2)); used = lambda sv: dict(values=[round(float(v), 5) for v in (sv / sv[..., :1]).mean(0)[:24]], for_99=float(((sv.pow(2).cumsum(-1) / sv.pow(2).sum(-1, keepdim=True) < .99).sum(-1) + 1).double().mean()),
                                                                        for_999=float(((sv.pow(2).cumsum(-1) / sv.pow(2).sum(-1, keepdim=True) < .999).sum(-1) + 1).double().mean()), share_ratio=float((sv.pow(2).sum(-1) ** 2 / sv.pow(4).sum(-1)).mean()))
ranks = dict(receivers=used(rank["receivers"]), senders=used(rank["senders"]), latent_over_placements=used(gs)); say("rank", {k: (v["for_99"], v["for_999"], round(v["share_ratio"], 2)) for k, v in ranks.items()})
json.dump(dict(scene=SCENE, patches=NP, places=len(places) - 1, groups=rows, turned=turns, rank=ranks), open(sys.argv[2], "w"), indent=1); sys.stdout.flush(); os._exit(0)
